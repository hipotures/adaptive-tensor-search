// CPU test of the actual adapter, with CUDA calls intercepted in this translation unit.
#include "walk_layout.hpp"
#include <cassert>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

using namespace fmm_gpu;
static int ticks, plans, copies, syncs;
static Handle* expected;
static uint32_t* pending;
static int plan_id, copy_id;
static cudaError_t launch(const void* kernel, dim3 grid, dim3 block, void** args,
                          size_t bytes, cudaStream_t stream) {
  assert(!syncs && stream == nullptr && bytes == 0 && block.x == 128);
  const uint32_t groups = expected->p.walks / 8;
  if (kernel == &plan_id) {
    assert(plans == copies && grid.x == (groups+127)/128);
    assert(*static_cast<int**>(args[1]) == expected->best_rank);
    assert(*static_cast<uint32_t*>(args[3]) == groups);
    assert(*static_cast<uint32_t*>(args[4]) == uint32_t(ticks));
    pending = *static_cast<uint32_t**>(args[2]);
    for (unsigned i=0; i<groups; ++i) pending[i] = ticks;
    ++plans;
  } else {
    assert(kernel == &copy_id && grid.x == 2*groups && plans == copies + 1);
    assert(*static_cast<uint32_t**>(args[0]) == pending);
    assert(args[1] == &expected->terms && args[2] == &expected->best_terms);
    assert(args[3] == &expected->rank && args[4] == &expected->best_rank);
    assert(args[5] == &expected->best_nnz && args[6] == &expected->since);
    assert(*static_cast<uint32_t*>(args[7]) == 192);
    ++copies;
  }
  return cudaSuccess;
}
bool fmm_gpu::dispatch_f2(const Handle* h, unsigned long long chunk) {
  assert(!syncs && chunk == 512 && h == expected && copies == plans);
  ++ticks;
  for (uint32_t i=0;i<h->p.walks;i++) {
    auto& c = h->counters[i];
    c.flips += chunk - 3;
    c.misses += 2;
    ++c.groups;
    c.plus += 7; // Plus moves do not consume separate loop iterations.
  }
  return true;
}
#define cudaLibraryLoadData(...) cudaSuccess
#define cudaLibraryGetKernel(k,l,s) (*(k) = reinterpret_cast<cudaKernel_t>(strcmp((s),"atse_plan") ? &copy_id : &plan_id),cudaSuccess)
#define cudaLibraryUnload(...) cudaSuccess
#define cudaEventCreate(...) cudaSuccess
#define cudaEventCreateWithFlags(...) cudaSuccess
#define cudaEventRecord(...) cudaSuccess
#define cudaEventSynchronize(...) (++syncs,cudaSuccess)
#define cudaEventElapsedTime(p,...) (*(p)=1.0f,cudaSuccess)
#define cudaEventDestroy(...) cudaSuccess
#define cudaGetLastError() cudaSuccess
#define cudaGetErrorString(e) "stub"
#define cudaMalloc(p,n) (*(p)=static_cast<std::remove_reference_t<decltype(*(p))>>(malloc(n)),cudaSuccess)
#define cudaFree(p) free(p)
#define cudaMemcpy(a,b,n,dir) (assert(syncs == (dir==cudaMemcpyDeviceToHost)),memcpy(a,b,n),cudaSuccess)
#define cudaLaunchKernel launch
#include "bridge.cc"

int main() {
  Module* m = nullptr;
  assert(!atse_open(nullptr,256,16,&m));
  int cases=0;
  for (uint32_t n : {8u,129u,256u}) for (auto mask:{0u,1u,3u,UINT32_MAX}) for(auto t:{1u,4u,8u,16u}) {
    ticks = plans = copies = syncs = 0;
    Handle h{};
    expected=&h;
    h.S=2; h.p.walks=n*8; h.p.flags=199791u; h.cells=h.p.walks*192;
    std::vector<Counters> counters(n*8);
    h.counters=counters.data();
    std::vector<uint64_t> genomes(n);
    std::vector<uint32_t> log(n*t);
    uint64_t totals[4]={}; float ms=0;
    auto run=[&]{return atse_run(m,&h,genomes.data(),n,512,t,mask,log.data(),totals,&ms);};
    h.p.wide=1;
    assert(run() && !ticks);
    h.p.wide=0;
    assert(!run());
    const uint64_t chunks = n*8*t;
    assert(ticks==int(t) && syncs==1 && ms==1.0f);
    assert(totals[0]==chunks*509 && totals[1]==chunks*2);
    assert(totals[2]==chunks*7 && totals[3]==chunks);
    assert(totals[0]+totals[1]+totals[3]==chunks*512);
    int j=0;
    for(uint32_t i=1;i<t;++i) if(!(i & mask)) {
      for(uint32_t k=0;k<n;++k) assert(log[j*n+k]==i);
      ++j;
    }
    assert(j==plans && j==copies);
    ++cases;
  }
  atse_close(m);
  printf("PASS %d CPU adapter cases. CUDA calls intercepted. No device execution.\n",cases);
}
