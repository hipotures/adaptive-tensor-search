// Host only. FMM and the Rust kernels all enqueue on the default stream.
// Device buffers are reused across candidates. The FMM walk state is fresh.
#include "walk_layout.hpp"
#include <memory>
#include <new>

using fmm_gpu::Handle;
using fmm_gpu::Counters;

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return cudaGetErrorString(e); } while (0)

struct Module {
  cudaLibrary_t lib{};
  cudaKernel_t plan{}, copy{};
  cudaEvent_t begin{}, end{};
  void* genomes{};
  uint32_t* plans{};
  uint32_t groups{}, ticks{};
  std::unique_ptr<Counters[]> counters;
  ~Module() {
    if (plans) cudaFree(plans);
    if (genomes) cudaFree(genomes);
    if (begin) cudaEventDestroy(begin);
    if (end) cudaEventDestroy(end);
    if (lib) cudaLibraryUnload(lib);
  }
};

extern "C" const char* atse_open(const void* image, uint32_t groups, uint32_t ticks, Module** out) {
  if (!groups || groups > 65536 || !ticks || ticks > 256) return "invalid ATS-E capacity";
  std::unique_ptr<Module> m(new (std::nothrow) Module);
  if (!m) return "ATS-E allocation failed";
  m->groups = groups;
  m->ticks = ticks;
  m->counters.reset(new (std::nothrow) Counters[groups * 8]);
  if (!m->counters) return "ATS-E counter allocation failed";
  CHECK(cudaLibraryLoadData(&m->lib, image, nullptr, nullptr, 0, nullptr, nullptr, 0));
  CHECK(cudaLibraryGetKernel(&m->plan, m->lib, "atse_plan"));
  CHECK(cudaLibraryGetKernel(&m->copy, m->lib, "atse_copy"));
  CHECK(cudaEventCreate(&m->begin));
  CHECK(cudaEventCreateWithFlags(&m->end, cudaEventBlockingSync));
  CHECK(cudaMalloc(&m->genomes, groups * 8));
  CHECK(cudaMalloc(&m->plans, groups * ticks * sizeof(uint32_t)));
  *out = m.release();
  return nullptr;
}

extern "C" void atse_close(Module* m) { delete m; }

// genomes holds groups eight-byte genomes. log has groups * ticks words, zero
// on entry. Only the first used words receive packed plans for eligible ticks.
extern "C" const char* atse_run(Module* m, Handle* h, const void* genomes,
    uint32_t groups, uint32_t chunk, uint32_t ticks, uint32_t mask, uint32_t* log,
    uint64_t* totals, float* ms) {
  if (!groups || groups > m->groups || !ticks || ticks > m->ticks || !chunk || chunk >= (1u << 31))
    return "bad ATS-E launch dimensions";
  if (h->p.ring || h->p.wide || h->p.target || h->p.flags != 199791u || h->S != 2 ||
      h->p.walks != groups * 8 || h->cells != h->p.walks * 2 * 3 * 32)
    return "expected fresh narrow SS4 F2 walker with two slots";
  uint32_t words = h->S * 3 * 32;
  uint32_t used = 0;
  if (mask != UINT32_MAX)
    CHECK(cudaMemcpy(m->genomes, genomes, groups * 8, cudaMemcpyHostToDevice));
  CHECK(cudaEventRecord(m->begin));
  for (uint32_t tick = 1; tick <= ticks; ++tick) {
    if (!fmm_gpu::dispatch_f2(h, chunk)) return "no FMM binary32 kernel";
    CHECK(cudaGetLastError());
    if (tick == ticks || (tick & mask)) continue;
    auto* out = m->plans + used;
    void* a[] = {&m->genomes, &h->best_rank, &out, &groups, &tick};
    CHECK(cudaLaunchKernel(static_cast<const void*>(m->plan), dim3((groups+127)/128), dim3(128), a, 0, nullptr));
    void* b[] = {&out, &h->terms, &h->best_terms, &h->rank, &h->best_rank, &h->best_nnz, &h->since, &words};
    CHECK(cudaLaunchKernel(static_cast<const void*>(m->copy), dim3(2*groups), dim3(128), b, 0, nullptr));
    used += groups;
  }
  CHECK(cudaEventRecord(m->end));
  CHECK(cudaEventSynchronize(m->end));
  CHECK(cudaEventElapsedTime(ms, m->begin, m->end));
  if (used) CHECK(cudaMemcpy(log, m->plans, used * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(m->counters.get(), h->counters, h->p.walks * sizeof(Counters), cudaMemcpyDeviceToHost));
  for (uint32_t w = 0; w < h->p.walks; ++w) {
    const auto& c = m->counters[w];
    totals[0] += c.flips;
    totals[1] += c.misses;
    totals[2] += c.plus;
    totals[3] += c.groups;
  }
  return nullptr;
}
