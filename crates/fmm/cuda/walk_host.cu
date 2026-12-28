#include "walk_common.cuh"

namespace fmm_gpu {

namespace {

template <typename F>
__global__ void copy_walks_kernel(DevState<F> st, int S, const int2* pairs, int n) {
  const int i = blockIdx.x;
  if (i >= n) return;
  const int dst = pairs[i].x, src = pairs[i].y;
  const size_t per = static_cast<size_t>(S) * 3 * 32;
  for (size_t c = threadIdx.x; c < per; c += blockDim.x) {
    const F v = st.best_terms[src * per + c];
    st.terms[dst * per + c] = v;
    st.best_terms[dst * per + c] = v;
  }
  if (threadIdx.x == 0) {
    st.rank[dst] = st.best_rank[src];
    st.best_rank[dst] = st.best_rank[src];
    st.best_nnz[dst] = st.best_nnz[src];
    st.since[dst] = 0;
  }
}

thread_local char g_err[512];

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      snprintf(g_err, sizeof g_err, "%s:%d %s: %s", __FILE__, __LINE__, #x,                \
               cudaGetErrorString(e_));                                                    \
      return 1;                                                                            \
    }                                                                                      \
  } while (0)

unsigned long long splitmix(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return x ? x : 0x1234567ULL;
}

bool dispatch(const Handle* h, unsigned long long steps) {
  const bool tabu = (h->p.flags & kTabu) != 0;
  if (h->p.ring == 3) {
    if (h->p.wide) return tabu ? dispatch_f5_wide_tabu(h, steps) : dispatch_f5_wide(h, steps);
    return tabu ? dispatch_f5_tabu(h, steps) : dispatch_f5(h, steps);
  }
  if (h->p.ring == 1) {
    if (h->p.wide == 1) return tabu ? dispatch_zt_wide_tabu(h, steps) : dispatch_zt_wide(h, steps);
    return tabu ? dispatch_zt_tabu(h, steps) : dispatch_zt(h, steps);
  }
  if (h->p.ring == 2) {
    if (h->p.wide == 1) return tabu ? dispatch_f3_wide_tabu(h, steps) : dispatch_f3_wide(h, steps);
    return tabu ? dispatch_f3_tabu(h, steps) : dispatch_f3(h, steps);
  }
  if (h->p.wide == 2) return tabu ? dispatch_f2_tabu(h, steps) : dispatch_f2_mid(h, steps);
  if (h->p.wide == 1) {
    if (h->S <= 9) return tabu ? dispatch_f2_wide_tabu_lo(h, steps) : dispatch_f2_wide_lo(h, steps);
    return tabu ? dispatch_f2_wide_tabu_hi(h, steps) : dispatch_f2_wide_hi(h, steps);
  }
  if (tabu) return dispatch_f2_tabu(h, steps);
  if (h->S <= 2 || (h->S <= 4 && (h->p.flags & kSmem))) return dispatch_f2(h, steps);
  return dispatch_f2_mid(h, steps);
}

int fg_slots_for(const FgParams& p, uint32_t need) {
  if (p.wide == 2) return need <= 32 * kSlots128 ? kSlots128 : -1;
  for (int s = (p.wide || p.ring == 3) ? 2 : 1; s <= max_slots(p); ++s)
    if (32u * s >= need) return s;
  return -1;
}

}  // namespace

}  // namespace fmm_gpu

using namespace fmm_gpu;

extern "C" {

const char* fg_last_error() { return g_err; }

int fg_create(const FgParams* params, const uint64_t* starts, const uint32_t* start_ranks,
              const uint32_t* start_offsets, uint32_t n_starts, void** out) {
  if (params->wide > 2 || params->ring > 3 || (params->wide == 2 && params->ring == 3)) {
    snprintf(g_err, sizeof g_err, "unsupported CUDA width/ring combination");
    return 1;
  }
  if (params->walks == 0) {
    snprintf(g_err, sizeof g_err, "fg_create requires at least one walk");
    return 1;
  }
  if (n_starts == 0) {
    snprintf(g_err, sizeof g_err, "fg_create requires at least one start scheme");
    return 1;
  }
  cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  cudaGetLastError();
  uint32_t max_rank = 0;
  for (uint32_t k = 0; k < n_starts; ++k)
    if (start_ranks[k] > max_rank) max_rank = start_ranks[k];
  Handle* h = new Handle{};
  h->p = *params;
  const uint64_t need = uint64_t(max_rank) + h->p.slack + 1;
  h->S = need > UINT32_MAX ? -1 : fg_slots_for(h->p, static_cast<uint32_t>(need));
  if (h->S < 0) {
    snprintf(g_err, sizeof g_err, "rank %u + slack %u exceeds the largest build capacity", max_rank, h->p.slack);
    delete h;
    return 1;
  }
  if (h->p.ring == 1 && ((h->p.flags & kSettle) == 0 || (h->p.wide != 2 && (h->p.flags & kGroupReduce) && !(h->p.flags & kSmem)))) {
    snprintf(g_err, sizeof g_err, "ZT kernels require kSettle (bit 0); ZT group reductions (bit 1) also require kSmem (bit 3)");
    delete h;
    return 1;
  }
  if (h->p.ring == 2 && ((h->p.flags & kSettle) == 0 || (h->p.wide != 2 && (h->p.flags & kGroupReduce) && !(h->p.flags & kSmem)))) {
    snprintf(g_err, sizeof g_err, "F3 kernels require kSettle (bit 0); F3 group reductions (bit 1) also require kSmem (bit 3)");
    delete h;
    return 1;
  }
  if (h->p.ring == 3 && ((h->p.flags & kSettle) == 0 || (h->p.flags & kSmem) == 0)) {
    snprintf(g_err, sizeof g_err, "F5 kernels require kSettle (bit 0) and kSmem (bit 3)");
    delete h;
    return 1;
  }
  if (h->p.wide == 1 && h->p.ring && (h->p.flags & kSmem) == 0) {
    snprintf(g_err, sizeof g_err, "wide signed kernels require kSmem (bit 3)");
    delete h;
    return 1;
  }
  if (h->p.plateau >= (1ULL << 32)) {
    snprintf(g_err, sizeof g_err, "--plateau must be < 2^32 (32-bit in-kernel counter)");
    delete h;
    return 1;
  }
  const size_t W = h->p.walks, S = h->S, word = word_bytes(h->p);
  h->cells = W * S * 3 * 32;
  CK(cudaMalloc(&h->terms, h->cells * word));
  CK(cudaMalloc(&h->best_terms, h->cells * word));
  CK(cudaMalloc(&h->rank, W * sizeof(int)));
  CK(cudaMalloc(&h->best_rank, W * sizeof(int)));
  CK(cudaMalloc(&h->best_nnz, W * sizeof(int)));
  CK(cudaMalloc(&h->found, sizeof(int)));
  CK(cudaMalloc(&h->since, W * 8));
  CK(cudaMalloc(&h->lane_rng, W * 32 * 8));
  CK(cudaMalloc(&h->warp_rng, W * 8));
  CK(cudaMalloc(&h->counters, W * sizeof(Counters)));
  if ((h->p.flags & kReturnSample) != 0) {
    CK(cudaMalloc(&h->ret_terms, static_cast<size_t>(kRetCap) * S * 3 * 32 * word));
    CK(cudaMalloc(&h->ret_walks, static_cast<size_t>(kRetCap) * sizeof(int)));
    CK(cudaMalloc(&h->ret_ranks, static_cast<size_t>(kRetCap) * sizeof(int)));
    CK(cudaMalloc(&h->ret_count, sizeof(int)));
    CK(cudaMemset(h->ret_count, 0, sizeof(int)));
    h->ret_cap = kRetCap;
  } else {
    h->ret_terms = nullptr;
    h->ret_walks = nullptr;
    h->ret_ranks = nullptr;
    h->ret_count = nullptr;
    h->ret_cap = 0;
  }

  unsigned char* host = new unsigned char[h->cells * word]();
  const size_t limbs = word >= 8 ? (word / 8) : 1;
  int* start_nnz = new int[n_starts]();
  auto pop64 = [](uint64_t x) -> int {
    int c = 0;
    while (x) { x &= x - 1; ++c; }
    return c;
  };
  for (uint32_t si = 0; si < n_starts; ++si) {
    const uint64_t* start = starts + start_offsets[si];
    const size_t words_cnt = static_cast<size_t>(start_ranks[si]) * 3 * limbs;
    int nnz = 0;
    for (size_t k = 0; k < words_cnt; ++k) nnz += pop64(start[k]);
    start_nnz[si] = nnz;
  }
  const bool seeded_place = (h->p.flags & kSeededPlace) != 0;
  uint32_t* perm = seeded_place ? new uint32_t[max_rank ? max_rank : 1] : nullptr;
  for (size_t w = 0; w < W; ++w) {
    const uint32_t si = static_cast<uint32_t>(w % n_starts);
    const uint32_t sr = start_ranks[si];
    const uint64_t* start = starts + start_offsets[si];
    if (seeded_place) {
      for (uint32_t i = 0; i < sr; ++i) perm[i] = i;
      unsigned long long ps =
          splitmix(h->p.seed ^ (static_cast<unsigned long long>(w) * 0x9E3779B97F4A7C15ULL) ^ 0x5EED1234ULL);
      for (uint32_t i = sr; i > 1; --i) {
        ps = splitmix(ps);
        const uint32_t j = static_cast<uint32_t>(ps % i);
        const uint32_t tmp = perm[i - 1];
        perm[i - 1] = perm[j];
        perm[j] = tmp;
      }
    }
    for (uint32_t i = 0; i < sr; ++i) {
      const uint32_t src_i = seeded_place ? perm[i] : i;
      for (int c = 0; c < 3; ++c) {
        const size_t lane = i % 32, slot = i / 32;
        const size_t idx = w * S * 3 * 32 + (slot * 3 + c) * 32 + lane;
        if (word >= 8) {
          std::memcpy(host + idx * word, start + limbs * (3 * src_i + c), word);
        } else {
          reinterpret_cast<uint32_t*>(host)[idx] = static_cast<uint32_t>(start[3 * src_i + c]);
        }
      }
    }
  }
  delete[] perm;
  CK(cudaMemcpy(h->terms, host, h->cells * word, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->best_terms, host, h->cells * word, cudaMemcpyHostToDevice));
  delete[] host;

  int* ranks = new int[W];
  int* nnzs = new int[W];
  unsigned long long* lr = new unsigned long long[W * 32];
  unsigned long long* wr = new unsigned long long[W];
  for (size_t w = 0; w < W; ++w) {
    const uint32_t si = static_cast<uint32_t>(w % n_starts);
    ranks[w] = static_cast<int>(start_ranks[si]);
    nnzs[w] = ((h->p.flags & kDupBest) != 0) ? 0 : start_nnz[si];
    wr[w] = splitmix(h->p.seed * 0x100000001B3ULL ^ (w << 1) ^ 1);
    for (int l = 0; l < 32; ++l) lr[w * 32 + l] = splitmix(h->p.seed ^ splitmix(w * 32 + l + 0x51ED));
  }
  CK(cudaMemcpy(h->rank, ranks, W * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->best_rank, ranks, W * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->best_nnz, nnzs, W * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->lane_rng, lr, W * 32 * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->warp_rng, wr, W * 8, cudaMemcpyHostToDevice));
  delete[] start_nnz;
  delete[] ranks;
  delete[] nnzs;
  delete[] lr;
  delete[] wr;
  CK(cudaMemset(h->since, 0, W * 8));
  CK(cudaMemset(h->counters, 0, W * sizeof(Counters)));
  CK(cudaMemset(h->found, 0, sizeof(int)));
  *out = h;
  return 0;
}

int fg_slots(void* handle) { return static_cast<Handle*>(handle)->S; }

int fg_build_flags() {
  int f = 0;
#ifdef FMM_COMPACT
  f |= 1;
#endif
#ifdef FMM_LEAN_WARP
  f |= 2;
#endif
#ifdef FMM_LEAN_LANE
  f |= 4;
#endif
#ifdef FMM_SPEC_RNG
  f |= 8;
#endif
#ifdef FMM_SPLITMIX
  f |= 16;
#endif
  return f;
}

void fg_kernel_info(void* handle, int* out) {
  const Handle* h = static_cast<Handle*>(handle);
  out[0] = h->regs;
  out[1] = h->blocks_per_sm;
  out[2] = kWarpsPerBlock;
  out[3] = h->sms;
  out[4] = h->smem_per_block;
}

int fg_step(void* handle, unsigned long long steps, int* best_rank, int* best_walk, FgCounters* total,
            float* ms) {
  Handle* h = static_cast<Handle*>(handle);
  if (steps >= (1ULL << 31)) {
    snprintf(g_err, sizeof g_err, "steps per launch must be < 2^31 (32-bit in-kernel counters)");
    return 1;
  }
  if (h->ret_count != nullptr) {
    CK(cudaMemset(h->ret_count, 0, sizeof(int)));
  }
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreateWithFlags(&b, cudaEventBlockingSync));
  CK(cudaEventRecord(a));
  if (!dispatch(h, steps)) {
    snprintf(g_err, sizeof g_err, "no kernel instantiation for wide=%u slots=%d", h->p.wide, h->S);
    return 1;
  }
  CK(cudaGetLastError());
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  CK(cudaEventElapsedTime(ms, a, b));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  const size_t W = h->p.walks;
  int* br = new int[W];
  Counters* cs = new Counters[W];
  CK(cudaMemcpy(br, h->best_rank, W * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(cs, h->counters, W * sizeof(Counters), cudaMemcpyDeviceToHost));
  *best_rank = br[0];
  *best_walk = 0;
  *total = FgCounters{0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (size_t w = 0; w < W; ++w) {
    if (br[w] < *best_rank) {
      *best_rank = br[w];
      *best_walk = static_cast<int>(w);
    }
    total->flips += cs[w].flips;
    total->misses += cs[w].misses;
    total->plus += cs[w].plus;
    total->resets += cs[w].resets;
    total->reductions += cs[w].reductions;
    total->groups += cs[w].groups;
    total->dup_hits += cs[w].dup_hits;
    if (cs[w].dup_max > total->dup_max) total->dup_max = cs[w].dup_max;
    total->red_best += cs[w].red_best;
  }
  delete[] br;
  delete[] cs;
  return 0;
}

int fg_get_best(void* handle, int walk, uint64_t* out, uint32_t cap, uint32_t* n) {
  Handle* h = static_cast<Handle*>(handle);
  const size_t S = h->S, word = word_bytes(h->p), per = S * 3 * 32;
  unsigned char* buf = new unsigned char[per * word];
  const unsigned char* src = static_cast<const unsigned char*>(h->best_terms) + walk * per * word;
  CK(cudaMemcpy(buf, src, per * word, cudaMemcpyDeviceToHost));
  uint32_t k = 0;
  for (size_t slot = 0; slot < S; ++slot)
    for (size_t lane = 0; lane < 32; ++lane) {
      if (word >= 8) {
        uint64_t v[12];
        const size_t limbs = word / sizeof(uint64_t);
        bool nz = false;
        for (int c = 0; c < 3; ++c) {
          std::memcpy(v + c * limbs, buf + ((slot * 3 + c) * 32 + lane) * word, word);
          for (size_t j = 0; j < limbs; ++j) nz |= v[c * limbs + j] != 0;
        }
        if (!nz) continue;
        if (k < cap) std::memcpy(out + 3 * k * limbs, v, 3 * word);
        ++k;
      } else {
        uint64_t v[3];
        for (int c = 0; c < 3; ++c) {
          v[c] = reinterpret_cast<uint32_t*>(buf)[(slot * 3 + c) * 32 + lane];
        }
        if ((v[0] | v[1] | v[2]) == 0) continue;
        if (k < cap) {
          out[3 * k] = v[0];
          out[3 * k + 1] = v[1];
          out[3 * k + 2] = v[2];
        }
        ++k;
      }
    }
  delete[] buf;
  *n = k;
  return 0;
}

int fg_word_bytes(void* handle) { return static_cast<int>(word_bytes(static_cast<Handle*>(handle)->p)); }

int fg_get_all(void* handle, int which, void* out, int* ranks) {
  Handle* h = static_cast<Handle*>(handle);
  const size_t word = word_bytes(h->p);
  CK(cudaMemcpy(out, which ? h->best_terms : h->terms, h->cells * word, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ranks, which ? h->best_rank : h->rank, h->p.walks * sizeof(int), cudaMemcpyDeviceToHost));
  return 0;
}

int fg_best_ranks(void* handle, int* out) {
  Handle* h = static_cast<Handle*>(handle);
  CK(cudaMemcpy(out, h->best_rank, h->p.walks * sizeof(int), cudaMemcpyDeviceToHost));
  return 0;
}

int fg_best_scores(void* handle, int* out) {
  Handle* h = static_cast<Handle*>(handle);
  CK(cudaMemcpy(out, h->best_nnz, h->p.walks * sizeof(int), cudaMemcpyDeviceToHost));
  return 0;
}

int fg_copy_walks(void* handle, const int* pairs, int n) {
  Handle* h = static_cast<Handle*>(handle);
  if (n <= 0) return 0;
  int2* d = nullptr;
  CK(cudaMalloc(&d, n * sizeof(int2)));
  CK(cudaMemcpy(d, pairs, n * sizeof(int2), cudaMemcpyHostToDevice));
  const size_t word = word_bytes(h->p);
  if (h->p.wide == 2 && h->p.ring == 0) copy_walks_kernel<U128><<<n, 128>>>(dev_state<U128>(h), h->S, d, n);
  else if (h->p.wide == 2) copy_walks_kernel<S128><<<n, 128>>>(dev_state<S128>(h), h->S, d, n);
  else if (h->p.ring == 3 && h->p.wide) copy_walks_kernel<F5V64><<<n, 128>>>(dev_state<F5V64>(h), h->S, d, n);
  else if (h->p.ring == 3) copy_walks_kernel<F5V32><<<n, 128>>>(dev_state<F5V32>(h), h->S, d, n);
  else if (word == 16) copy_walks_kernel<S64><<<n, 128>>>(dev_state<S64>(h), h->S, d, n);
  else if (word == 8) copy_walks_kernel<uint64_t><<<n, 128>>>(dev_state<uint64_t>(h), h->S, d, n);
  else copy_walks_kernel<uint32_t><<<n, 128>>>(dev_state<uint32_t>(h), h->S, d, n);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaFree(d));
  return 0;
}

int fg_take_returns(void* handle, void* out_terms, int* out_walks, int* out_ranks, int cap,
                    int* total_events, int* captured) {
  Handle* h = static_cast<Handle*>(handle);
  if (!h->ret_count || h->ret_cap <= 0) {
    *total_events = 0;
    *captured = 0;
    return 0;
  }
  int ev = 0;
  CK(cudaMemcpy(&ev, h->ret_count, sizeof(int), cudaMemcpyDeviceToHost));
  *total_events = ev;
  int n = ev < h->ret_cap ? ev : h->ret_cap;
  if (n > cap) n = cap;
  if (n < 0) n = 0;
  *captured = n;
  if (n > 0) {
    const size_t word = word_bytes(h->p);
    const size_t per = static_cast<size_t>(h->S) * 3 * 32;
    CK(cudaMemcpy(out_terms, h->ret_terms, static_cast<size_t>(n) * per * word, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_walks, h->ret_walks, static_cast<size_t>(n) * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_ranks, h->ret_ranks, static_cast<size_t>(n) * sizeof(int), cudaMemcpyDeviceToHost));
  }
  return 0;
}

void fg_destroy(void* handle) {
  Handle* h = static_cast<Handle*>(handle);
  if (!h) return;
  cudaFree(h->terms);
  cudaFree(h->best_terms);
  cudaFree(h->rank);
  cudaFree(h->best_rank);
  cudaFree(h->best_nnz);
  cudaFree(h->found);
  cudaFree(h->since);
  cudaFree(h->lane_rng);
  cudaFree(h->warp_rng);
  cudaFree(h->counters);
  if (h->ret_terms) cudaFree(h->ret_terms);
  if (h->ret_walks) cudaFree(h->ret_walks);
  if (h->ret_ranks) cudaFree(h->ret_ranks);
  if (h->ret_count) cudaFree(h->ret_count);
  delete h;
}

}  // extern "C"
