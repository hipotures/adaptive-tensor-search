#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <type_traits>

// Build-time variants (code/fmm/build.rs passes FMM_NVCC_DEFS): FMM_WPB warps per block,
// FMM_MINBLOCKS second __launch_bounds__ argument, FMM_LEAN_RNG one warp draw for x, o and y and a
// 32-bit xorshift for the lane slot choice, FMM_COMPACT live slots of each lane kept packed at
// 0..cnt-1 in the shared-memory kernels (a removal moves the lane's last term into the hole),
// FMM_ZT_FAST one-shuffle ZT flip with a settle fast path (bit-identical walk), FMM_SKIP_EMPTY skip
// empty slots in the settle scans of shared-memory kernels (bit-identical, measured slower),
// FMM_F2_EXACT exact two-mode test in the F2 settle fast path (bit-identical walk),
// FMM_SPLITMIX splitmix64 instead of xorshift64* for the warp and lane generators (RNG test),
// FMM_SPEC_RNG draw x's random number before __match_any_sync, FMM_GROUP_SUBSETS(_ONLY) subset
// group reduction for g <= 5 (ONLY: no Gaussian elimination, groups of 6..8 skipped).
// FMM_LEAN_RNG = FMM_LEAN_WARP (x, o, y from one warp draw) + FMM_LEAN_LANE (32-bit lane RNG).
#ifdef FMM_LEAN_RNG
#define FMM_LEAN_WARP
#define FMM_LEAN_LANE
#endif
#ifndef FMM_WPB
#define FMM_WPB 4
#endif
#ifdef FMM_MINBLOCKS
#define FMM_BOUNDS __launch_bounds__(32 * kWarpsPerBlock, FMM_MINBLOCKS)
#else
#define FMM_BOUNDS __launch_bounds__(32 * kWarpsPerBlock)
#endif
#ifdef FMM_GROUP_SUBSETS_ONLY
#define FMM_GROUP_SUBSETS
#endif

extern "C" {
struct FgParams {
  uint32_t walks, wide, probes, slack, target, plus_denom, flags, ring;  // ring: 0 = F2, 1 = ZT, 2 = F3, 3 = F5
  uint64_t plateau, seed;
};
struct FgCounters {
  unsigned long long flips, misses, plus, resets, reductions, groups, dup_hits, dup_max, red_best;
};
}

namespace fmm_gpu {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kWarpsPerBlock = FMM_WPB;
#ifdef FMM_GROUP_SUBSETS_ONLY
constexpr int kMaxGroup = 5;  // groups of 6..8 are skipped; no Gaussian arrays
#else
constexpr int kMaxGroup = 8;
#endif

constexpr uint32_t kSettle = 1u, kGroupReduce = 2u;
constexpr uint32_t kCyclic = 4u, kSmem = 8u;
constexpr uint32_t kShuffle = 16u, kBurstPlus = 32u, kAutoProbe = 64u, kSparseLam = 128u, kAnnealLam = 256u,
                   kSparsePlus = 512u, kOverlapPlus = 1024u, kAdaptiveOverlap = 2048u, kSplitPlus = 4096u,
                   kMinModeOverlap = 8192u, kDualOrient = 16384u, kTrueSplit = 32768u, kBigBurst = 65536u,
                   kAnchorDrift = 131072u, kTabu = 262144u, kDupBest = 524288u, kDelayedReduce = 1048576u,
                   kDupProtect = 2097152u;
constexpr uint32_t kSeededPlace = 1u << 22;     // 4194304
constexpr uint32_t kAllSlotGroup = 1u << 23;    // 8388608
constexpr uint32_t kExtWitnessPlus = 1u << 24;  // 16777216
constexpr uint32_t kReturnSample = 1u << 25;    // 33554432
constexpr int kRetCap = 1024;

constexpr int kSlots128 = 32;

struct Counters {
  unsigned long long flips, misses, plus, resets, reductions, groups, dup_hits, dup_max, red_best;
};

template <typename F>
struct DevState {
  F* terms;       // [walk][slot][comp][lane]
  F* best_terms;  // same layout
  int* rank;
  int* best_rank;
  int* best_nnz;
  unsigned long long* since;
  unsigned long long* lane_rng;  // [walk][lane]
  unsigned long long* warp_rng;  // [walk]
  Counters* counters;            // [walk]
  int* found;
  F* ret_terms;    // [ret_cap][S][3][32] or nullptr
  int* ret_walks;  // [ret_cap] or nullptr
  int* ret_ranks;  // [ret_cap] or nullptr
  int* ret_count;  // [1] atomic counter or nullptr
  int ret_cap;
};

struct Handle {
  FgParams p;
  int S;
  size_t cells;  // walks * S * 3 * 32
  void* terms;
  void* best_terms;
  int *rank, *best_rank, *best_nnz, *found;
  unsigned long long *since, *lane_rng, *warp_rng;
  Counters* counters;
  void* ret_terms;
  int *ret_walks, *ret_ranks, *ret_count;
  int ret_cap;
  // occupancy of the kernel actually launched (filled on the first launch)
  mutable int regs, blocks_per_sm, sms, smem_per_block;
};

template <typename F>
inline DevState<F> dev_state(const Handle* h) {
  return DevState<F>{static_cast<F*>(h->terms), static_cast<F*>(h->best_terms), h->rank, h->best_rank,
                     h->best_nnz, h->since, h->lane_rng, h->warp_rng, h->counters, h->found,
                     static_cast<F*>(h->ret_terms), h->ret_walks, h->ret_ranks, h->ret_count, h->ret_cap};
}

// 128-bit signed factor (up to 64 entries per mode: separate pos and neg bitmasks).
struct alignas(16) S64 {
  uint64_t p, n;
};

template <typename F>
__device__ __forceinline__ F zero_f() { return F{}; }

__device__ __forceinline__ bool is_zero(uint32_t v) { return v == 0; }
__device__ __forceinline__ bool is_zero(uint64_t v) { return v == 0; }
__device__ __forceinline__ bool is_zero(S64 v) { return (v.p | v.n) == 0; }

__device__ __forceinline__ bool any_nz(uint32_t a, uint32_t b, uint32_t c) { return (a | b | c) != 0; }
__device__ __forceinline__ bool any_nz(uint64_t a, uint64_t b, uint64_t c) { return (a | b | c) != 0; }
__device__ __forceinline__ bool any_nz(S64 a, S64 b, S64 c) { return (a.p | a.n | b.p | b.n | c.p | c.n) != 0; }

__device__ __forceinline__ uint32_t shfl_f(uint32_t mask, uint32_t v, int lane) { return __shfl_sync(mask, v, lane); }
__device__ __forceinline__ uint64_t shfl_f(uint32_t mask, uint64_t v, int lane) { return __shfl_sync(mask, v, lane); }
__device__ __forceinline__ S64 shfl_f(uint32_t mask, S64 v, int lane) {
  return S64{__shfl_sync(mask, v.p, lane), __shfl_sync(mask, v.n, lane)};
}

__device__ __forceinline__ uint32_t shfl_xor_f(uint32_t mask, uint32_t v, int m) { return __shfl_xor_sync(mask, v, m); }
__device__ __forceinline__ uint64_t shfl_xor_f(uint32_t mask, uint64_t v, int m) { return __shfl_xor_sync(mask, v, m); }
__device__ __forceinline__ S64 shfl_xor_f(uint32_t mask, S64 v, int m) {
  return S64{__shfl_xor_sync(mask, v.p, m), __shfl_xor_sync(mask, v.n, m)};
}

__device__ __forceinline__ uint32_t match_f(uint32_t mask, uint32_t v) { return __match_any_sync(mask, v); }
__device__ __forceinline__ uint32_t match_f(uint32_t mask, uint64_t v) { return __match_any_sync(mask, v); }
__device__ __forceinline__ uint32_t match_f(uint32_t mask, S64 v) {
  return __match_any_sync(mask, v.p) & __match_any_sync(mask, v.n);
}

// ABI order is low, high for F2 and positive low/high, negative low/high for signed rings.
struct alignas(16) U128 {
  uint64_t lo, hi;
  __host__ __device__ constexpr U128(uint64_t lo = 0, uint64_t hi = 0) : lo(lo), hi(hi) {}
  __device__ bool operator==(U128 v) const { return lo == v.lo && hi == v.hi; }
  __device__ bool operator!=(U128 v) const { return !(*this == v); }
  __device__ U128 operator^(U128 v) const { return {lo ^ v.lo, hi ^ v.hi}; }
  __device__ U128& operator^=(U128 v) { lo ^= v.lo; hi ^= v.hi; return *this; }
};

struct alignas(16) S128 {
  U128 p, n;
};

static_assert(sizeof(U128) == 2 * sizeof(uint64_t));
static_assert(sizeof(S128) == 4 * sizeof(uint64_t));

__device__ __forceinline__ bool is_zero(U128 v) { return (v.lo | v.hi) == 0; }
__device__ __forceinline__ bool is_zero(S128 v) { return is_zero(v.p) && is_zero(v.n); }

__device__ __forceinline__ bool any_nz(U128 a, U128 b, U128 c) {
  return (a.lo | a.hi | b.lo | b.hi | c.lo | c.hi) != 0;
}
__device__ __forceinline__ bool any_nz(S128 a, S128 b, S128 c) {
  return any_nz(a.p, b.p, c.p) || any_nz(a.n, b.n, c.n);
}
__device__ __forceinline__ U128 shfl_f(uint32_t mask, U128 v, int lane) {
  return {shfl_f(mask, v.lo, lane), shfl_f(mask, v.hi, lane)};
}
__device__ __forceinline__ S128 shfl_f(uint32_t mask, S128 v, int lane) {
  return {shfl_f(mask, v.p, lane), shfl_f(mask, v.n, lane)};
}
__device__ __forceinline__ U128 shfl_xor_f(uint32_t mask, U128 v, int lane) {
  return {shfl_xor_f(mask, v.lo, lane), shfl_xor_f(mask, v.hi, lane)};
}
__device__ __forceinline__ S128 shfl_xor_f(uint32_t mask, S128 v, int lane) {
  return {shfl_xor_f(mask, v.p, lane), shfl_xor_f(mask, v.n, lane)};
}
__device__ __forceinline__ uint32_t match_f(uint32_t mask, U128 v) {
  return match_f(mask, v.lo) & match_f(mask, v.hi);
}
__device__ __forceinline__ uint32_t match_f(uint32_t mask, S128 v) {
  return match_f(mask, v.p) & match_f(mask, v.n);
}

template <typename F>
__device__ __forceinline__ bool factor_bit(F v, int bit) { return (v >> bit) & 1; }
__device__ __forceinline__ bool factor_bit(U128 v, int bit) {
  return bit < 64 ? factor_bit(v.lo, bit) : factor_bit(v.hi, bit - 64);
}

__device__ __forceinline__ int high_bit(uint32_t v) { return 31 - __clz(v); }
__device__ __forceinline__ int high_bit(uint64_t v) { return 63 - __clzll(v); }
__device__ __forceinline__ int high_bit(U128 v) {
  return v.hi ? 64 + high_bit(v.hi) : high_bit(v.lo);
}

template <typename F>
struct Tri {
  F a, b, c;
  __device__ __forceinline__ F get(int i) const { return i == 0 ? a : (i == 1 ? b : c); }
};

#ifdef FMM_SPLITMIX
// Test generator: splitmix64 (Weyl sequence + strong output mixer), top 32 bits.
__device__ __forceinline__ uint32_t xs(unsigned long long& s) {
  s += 0x9E3779B97F4A7C15ULL;
  unsigned long long z = s;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
}
#else
__device__ __forceinline__ uint32_t xs(unsigned long long& s) {
  s ^= s >> 12;
  s ^= s << 25;
  s ^= s >> 27;
  return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
}
#endif

__device__ __forceinline__ uint32_t xs32(uint32_t& x) {
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return x * 0x9E3779B1u;
}

__device__ __forceinline__ uint32_t below(unsigned long long& s, uint32_t n) {
  return static_cast<uint32_t>((static_cast<unsigned long long>(xs(s)) * n) >> 32);
}

// n-th (0-based) set bit of m; requires n < popc(m).
__device__ __forceinline__ int nth_bit(uint32_t m, int n) {
  int lo = 0, p;
  p = __popc(m & 0xFFFFu); if (n >= p) { n -= p; lo += 16; m >>= 16; }
  p = __popc(m & 0xFFu);   if (n >= p) { n -= p; lo += 8;  m >>= 8; }
  p = __popc(m & 0xFu);    if (n >= p) { n -= p; lo += 4;  m >>= 4; }
  p = __popc(m & 0x3u);    if (n >= p) { n -= p; lo += 2;  m >>= 2; }
  p = static_cast<int>(m & 1u); if (n >= p) { lo += 1; }
  return lo;
}

__device__ __forceinline__ int pick(uint32_t m, unsigned long long& ws) {
  return nth_bit(m, static_cast<int>(below(ws, __popc(m))));
}

// Register-array access with a runtime index, unrolled into predicated selects
// (a dynamic index would force the array into local memory).
template <typename F, int S>
__device__ __forceinline__ F getc(const F (&t)[S][3], int s, int c) {
  F r = zero_f<F>();
#pragma unroll
  for (int i = 0; i < S; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      if (i == s && j == c) r = t[i][j];
  return r;
}

template <typename F, int S>
__device__ __forceinline__ void xorc(F (&t)[S][3], int s, int c, F v) {
  if constexpr (std::is_integral_v<F> || std::is_same_v<F, U128>) {
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
      for (int j = 0; j < 3; ++j)
        if (i == s && j == c) t[i][j] ^= v;
  }
}

template <typename F, int S>
__device__ __forceinline__ Tri<F> get_term(const F (&t)[S][3], int s) {
  Tri<F> r{zero_f<F>(), zero_f<F>(), zero_f<F>()};
#pragma unroll
  for (int i = 0; i < S; ++i)
    if (i == s) r = Tri<F>{t[i][0], t[i][1], t[i][2]};
  return r;
}

template <typename F, int S>
__device__ __forceinline__ void set_term(F (&t)[S][3], int s, Tri<F> v) {
#pragma unroll
  for (int i = 0; i < S; ++i)
    if (i == s) { t[i][0] = v.a; t[i][1] = v.b; t[i][2] = v.c; }
}

template <typename F, class T>
__device__ __forceinline__ Tri<F> bcast_term(const T& t, int s, int L) {
  const Tri<F> x = t.term(s);
  return Tri<F>{shfl_f(kFull, x.a, L), shfl_f(kFull, x.b, L), shfl_f(kFull, x.c, L)};
}

// ---- packed ternary factors (narrow u64: pos | neg << 32; wide S64: {pos, neg}) ----
__device__ __forceinline__ uint64_t zneg(uint64_t u) { return (u >> 32) | (u << 32); }
__device__ __forceinline__ S64 zneg(S64 u) { return S64{u.n, u.p}; }
__device__ __forceinline__ int znnz(uint32_t u) { return __popc(u); }
__device__ __forceinline__ int znnz(uint64_t u) { return __popcll(u); }
__device__ __forceinline__ int znnz(U128 u) { return __popcll(u.lo) + __popcll(u.hi); }
__device__ __forceinline__ int znnz(S64 u) { return __popcll(u.p) + __popcll(u.n); }

// r = u + v if every coefficient stays in {-1,0,1}.
__device__ __forceinline__ bool zadd(uint64_t u, uint64_t v, uint64_t& r) {
  const uint32_t up = static_cast<uint32_t>(u), un = static_cast<uint32_t>(u >> 32);
  const uint32_t vp = static_cast<uint32_t>(v), vn = static_cast<uint32_t>(v >> 32);
  if ((up & vp) | (un & vn)) return false;
  const uint32_t cancel = (up & vn) | (un & vp);
  r = static_cast<uint64_t>((up | vp) & ~cancel) | (static_cast<uint64_t>((un | vn) & ~cancel) << 32);
  return true;
}

__device__ __forceinline__ bool zadd(S64 u, S64 v, S64& r) {
  if ((u.p & v.p) | (u.n & v.n)) return false;
  const uint64_t cancel = (u.p & v.n) | (u.n & v.p);
  r = S64{(u.p | v.p) & ~cancel, (u.n | v.n) & ~cancel};
  return true;
}

// r = u + v mod 3 (1+1 = -1, (-1)+(-1) = +1); always valid.
__device__ __forceinline__ uint64_t f3add(uint64_t u, uint64_t v) {
  const uint32_t up = static_cast<uint32_t>(u), un = static_cast<uint32_t>(u >> 32);
  const uint32_t vp = static_cast<uint32_t>(v), vn = static_cast<uint32_t>(v >> 32);
  const uint32_t cancel = (up & vn) | (un & vp);
  const uint32_t pp = up & vp, nn = un & vn;
  const uint32_t rp = ((up | vp) & ~(cancel | pp)) | nn;
  const uint32_t rn = ((un | vn) & ~(cancel | nn)) | pp;
  return static_cast<uint64_t>(rp) | (static_cast<uint64_t>(rn) << 32);
}

__device__ __forceinline__ S64 f3add(S64 u, S64 v) {
  const uint64_t cancel = (u.p & v.n) | (u.n & v.p);
  const uint64_t pp = u.p & v.p, nn = u.n & v.n;
  return S64{((u.p | v.p) & ~(cancel | pp)) | nn, ((u.n | v.n) & ~(cancel | nn)) | pp};
}

__device__ __forceinline__ S128 zneg(S128 u) { return {u.n, u.p}; }
__device__ __forceinline__ int znnz(S128 u) {
  return __popcll(u.p.lo) + __popcll(u.p.hi) + __popcll(u.n.lo) + __popcll(u.n.hi);
}
__device__ __forceinline__ bool zadd(S128 u, S128 v, S128& r) {
  S64 lo, hi;
  if (!zadd(S64{u.p.lo, u.n.lo}, S64{v.p.lo, v.n.lo}, lo) ||
      !zadd(S64{u.p.hi, u.n.hi}, S64{v.p.hi, v.n.hi}, hi)) return false;
  r = {{lo.p, hi.p}, {lo.n, hi.n}};
  return true;
}
__device__ __forceinline__ S128 f3add(S128 u, S128 v) {
  const S64 lo = f3add(S64{u.p.lo, u.n.lo}, S64{v.p.lo, v.n.lo});
  const S64 hi = f3add(S64{u.p.hi, u.n.hi}, S64{v.p.hi, v.n.hi});
  return {{lo.p, hi.p}, {lo.n, hi.n}};
}

template <bool kF3, typename F>
__device__ __forceinline__ bool sadd(F u, F v, F& r) {
  if constexpr (kF3) {
    r = f3add(u, v);
    return true;
  } else {
    return zadd(u, v, r);
  }
}

__device__ __forceinline__ int f2dist(uint32_t a, uint32_t b) { return __popc(a ^ b); }
__device__ __forceinline__ int f2dist(uint64_t a, uint64_t b) { return __popcll(a ^ b); }
__device__ __forceinline__ int f2dist(U128 a, U128 b) {
  return f2dist(a.lo, b.lo) + f2dist(a.hi, b.hi);
}

template <bool kF3, typename F>
__device__ __forceinline__ int zdist(F a, F b) {
  int best = 999;
  F r;
  if (sadd<kF3>(a, b, r)) best = znnz(r);
  if (sadd<kF3>(a, zneg(b), r)) { const int w = znnz(r); if (w < best) best = w; }
  return best;
}

__device__ __forceinline__ bool zsplit(uint64_t a, uint64_t b, uint64_t& u, uint64_t& v) {
  const uint64_t mp = a & b, mn = a & zneg(b);
  u = (__popcll(mp) >= __popcll(mn)) ? mp : mn;
  v = a & ~u;
  return u != 0 && v != 0;
}

__device__ __forceinline__ bool zsplit(S64 a, S64 b, S64& u, S64& v) {
  const S64 mp{a.p & b.p, a.n & b.n}, mn{a.p & b.n, a.n & b.p};
  u = (znnz(mp) >= znnz(mn)) ? mp : mn;
  v = S64{a.p & ~u.p, a.n & ~u.n};
  return !is_zero(u) && !is_zero(v);
}

__device__ __forceinline__ bool zsplit(uint32_t a, uint32_t b, uint32_t& u, uint32_t& v) {
  u = a & b;
  v = a & ~u;
  return u != 0 && v != 0;
}

__device__ __forceinline__ bool zsplit(S128 a, S128 b, S128& u, S128& v) {
  const S128 mp{{a.p.lo & b.p.lo, a.p.hi & b.p.hi}, {a.n.lo & b.n.lo, a.n.hi & b.n.hi}};
  const S128 mn{{a.p.lo & b.n.lo, a.p.hi & b.n.hi}, {a.n.lo & b.p.lo, a.n.hi & b.p.hi}};
  u = znnz(mp) >= znnz(mn) ? mp : mn;
  v = {a.p ^ u.p, a.n ^ u.n};
  return !is_zero(u) && !is_zero(v);
}

__device__ __forceinline__ bool zsplit(U128 a, U128 b, U128& u, U128& v) {
  u = {a.lo & b.lo, a.hi & b.hi};
  v = a ^ u;
  return !is_zero(u) && !is_zero(v);
}

__device__ __forceinline__ uint64_t zcanon(uint64_t u, int& sgn) {
  const uint32_t pp = static_cast<uint32_t>(u), nn = static_cast<uint32_t>(u >> 32);
  const uint32_t nz = pp | nn, low = nz & (0u - nz);
  const bool fl = (nn & low) != 0;
  sgn = fl ? -1 : 1;
  return fl ? zneg(u) : u;
}

__device__ __forceinline__ S64 zcanon(S64 u, int& sgn) {
  const uint64_t nz = u.p | u.n, low = nz & (0ULL - nz);
  const bool fl = (u.n & low) != 0;
  sgn = fl ? -1 : 1;
  return fl ? zneg(u) : u;
}

__device__ __forceinline__ int zeq(uint64_t u, uint64_t v) { return u == v ? 1 : (u == zneg(v) ? -1 : 0); }
__device__ __forceinline__ int zeq(S64 u, S64 v) {
  return (u.p == v.p && u.n == v.n) ? 1 : ((u.p == v.n && u.n == v.p) ? -1 : 0);
}

__device__ __forceinline__ S128 zcanon(S128 u, int& sgn) {
  if (u.p.lo | u.n.lo) zcanon(S64{u.p.lo, u.n.lo}, sgn);
  else zcanon(S64{u.p.hi, u.n.hi}, sgn);
  return sgn < 0 ? zneg(u) : u;
}

__device__ __forceinline__ int zeq(S128 u, S128 v) {
  return u.p == v.p && u.n == v.n ? 1 : (u.p == v.n && u.n == v.p ? -1 : 0);
}

template <typename F>
__device__ __forceinline__ F zmul(F u, int k) { return k > 0 ? u : zneg(u); }

__device__ __forceinline__ int zinv(int k) {
  switch (((k % 5) + 5) % 5) {
    case 1: return 1;
    case 4: return -1;
    case 2: return -2;
    default: return 2;
  }
}

// ---- F5 factors (ring = 3, v23 full projective) ----
template <typename U>
struct alignas(16) F5Vec {
  U p, n, p2, n2;
};
using F5V32 = F5Vec<uint32_t>;
using F5V64 = F5Vec<uint64_t>;
static_assert(sizeof(F5V32) == 16);
static_assert(sizeof(F5V64) == 32);

template <typename F>
struct is_f5 : std::false_type {};
template <typename U>
struct is_f5<F5Vec<U>> : std::true_type {};
template <typename F>
constexpr bool is_f5_v = is_f5<F>::value;

template <typename U>
__device__ __forceinline__ bool is_zero(F5Vec<U> v) { return (v.p | v.n | v.p2 | v.n2) == 0; }
template <typename U>
__device__ __forceinline__ bool any_nz(F5Vec<U> a, F5Vec<U> b, F5Vec<U> c) {
  return !is_zero(a) || !is_zero(b) || !is_zero(c);
}
template <typename U>
__device__ __forceinline__ F5Vec<U> shfl_f(uint32_t mask, F5Vec<U> v, int lane) {
  return F5Vec<U>{__shfl_sync(mask, v.p, lane), __shfl_sync(mask, v.n, lane), __shfl_sync(mask, v.p2, lane),
                  __shfl_sync(mask, v.n2, lane)};
}
template <typename U>
__device__ __forceinline__ F5Vec<U> shfl_xor_f(uint32_t mask, F5Vec<U> v, int m) {
  return F5Vec<U>{__shfl_xor_sync(mask, v.p, m), __shfl_xor_sync(mask, v.n, m), __shfl_xor_sync(mask, v.p2, m),
                  __shfl_xor_sync(mask, v.n2, m)};
}
template <typename U>
__device__ __forceinline__ uint32_t match_f(uint32_t mask, F5Vec<U> v) {
  return __match_any_sync(mask, v.p) & __match_any_sync(mask, v.n) & __match_any_sync(mask, v.p2) &
         __match_any_sync(mask, v.n2);
}
template <typename U>
__device__ __forceinline__ F5Vec<U> zneg(F5Vec<U> u) { return F5Vec<U>{u.n, u.p, u.n2, u.p2}; }
template <typename U>
__device__ __forceinline__ int znnz(F5Vec<U> u) {
  if constexpr (sizeof(U) == 4) return __popc(u.p) + __popc(u.n) + __popc(u.p2) + __popc(u.n2);
  else return __popcll(u.p) + __popcll(u.n) + __popcll(u.p2) + __popcll(u.n2);
}
template <typename U>
__device__ __forceinline__ bool f5eq(F5Vec<U> u, F5Vec<U> v) {
  return u.p == v.p && u.n == v.n && u.p2 == v.p2 && u.n2 == v.n2;
}
template <typename U>
__device__ __forceinline__ F5Vec<U> f5mul2(F5Vec<U> u) { return F5Vec<U>{u.n2, u.p2, u.p, u.n}; }
template <typename U>
__device__ __forceinline__ int zeq(F5Vec<U> u, F5Vec<U> v) {
  if (f5eq(u, v)) return 1;
  if (f5eq(u, zneg(v))) return -1;
  const F5Vec<U> v2 = f5mul2(v);
  if (f5eq(u, v2)) return 2;
  if (f5eq(u, zneg(v2))) return -2;
  return 0;
}
template <typename U>
__device__ __forceinline__ F5Vec<U> zmul(F5Vec<U> u, int k) {
  switch (((k % 5) + 5) % 5) {
    case 1: return u;
    case 4: return zneg(u);
    case 2: return f5mul2(u);
    default: return zneg(f5mul2(u));
  }
}
template <typename U>
__device__ __forceinline__ F5Vec<U> zcanon(F5Vec<U> u, int& sgn) {
  const U nz = u.p | u.n | u.p2 | u.n2, low = nz & (U(0) - nz);
  sgn = (u.p & low) ? 1 : (u.n & low) ? -1 : (u.p2 & low) ? -2 : 2;
  return zmul(u, sgn);
}
template <typename U>
__device__ __forceinline__ bool zsplit(F5Vec<U> a, F5Vec<U> b, F5Vec<U>& u, F5Vec<U>& v) {
  const F5Vec<U> mp{a.p & b.p, a.n & b.n, a.p2 & b.p2, a.n2 & b.n2};
  const F5Vec<U> mn{a.p & b.n, a.n & b.p, a.p2 & b.n2, a.n2 & b.p2};
  const F5Vec<U> b2 = f5mul2(b);
  const F5Vec<U> m2{a.p & b2.p, a.n & b2.n, a.p2 & b2.p2, a.n2 & b2.n2};
  const F5Vec<U> mn2{a.p & b2.n, a.n & b2.p, a.p2 & b2.n2, a.n2 & b2.p2};
  u = mp;
  int best = znnz(mp);
  int c = znnz(mn);
  if (c > best) { best = c; u = mn; }
  c = znnz(m2);
  if (c > best) { best = c; u = m2; }
  if (znnz(mn2) > best) u = mn2;
  v = F5Vec<U>{a.p & ~u.p, a.n & ~u.n, a.p2 & ~u.p2, a.n2 & ~u.n2};
  return !is_zero(u) && !is_zero(v);
}
template <typename U>
__device__ __forceinline__ F5Vec<U> f3add(F5Vec<U> u, F5Vec<U> v) {
  const U zu = ~(u.p | u.n | u.p2 | u.n2), zv = ~(v.p | v.n | v.p2 | v.n2);
  F5Vec<U> r;
  r.p = (u.p & zv) | (zu & v.p) | (u.n & v.p2) | (u.p2 & v.n) | (u.n2 & v.n2);
  r.n = (u.n & zv) | (zu & v.n) | (u.p & v.n2) | (u.n2 & v.p) | (u.p2 & v.p2);
  r.p2 = (u.p2 & zv) | (zu & v.p2) | (u.p & v.p) | (u.n & v.n2) | (u.n2 & v.n);
  r.n2 = (u.n2 & zv) | (zu & v.n2) | (u.n & v.n) | (u.p & v.p2) | (u.p2 & v.p);
  return r;
}
template <bool kF3, typename U>
__device__ __forceinline__ int zdist(F5Vec<U> a, F5Vec<U> b) {
  int best = znnz(f3add(a, b));
  int w = znnz(f3add(a, zneg(b)));
  if (w < best) best = w;
  const F5Vec<U> b2 = f5mul2(b);
  w = znnz(f3add(a, b2));
  if (w < best) best = w;
  w = znnz(f3add(a, zneg(b2)));
  if (w < best) best = w;
  return best;
}
__device__ __forceinline__ int f5unit(uint32_t i) {
  switch (i & 3u) {
    case 0: return 1;
    case 1: return -1;
    case 2: return 2;
    default: return -2;
  }
}

__device__ __forceinline__ uint32_t fhash(uint32_t v) { return v; }
__device__ __forceinline__ uint32_t fhash(uint64_t v) {
  return static_cast<uint32_t>(v ^ ((v >> 32) * 0x9e3779b1ULL));
}
__device__ __forceinline__ uint32_t fhash(S64 v) { return fhash(v.p) ^ (fhash(v.n) * 0x85ebca6bu); }
__device__ __forceinline__ uint32_t fhash(U128 v) { return fhash(v.lo) ^ (fhash(v.hi) * 0x85ebca6bu); }
__device__ __forceinline__ uint32_t fhash(S128 v) { return fhash(v.p) ^ (fhash(v.n) * 0x85ebca6bu); }
template <typename U>
__device__ __forceinline__ uint32_t fhash(F5Vec<U> v) {
  return fhash(v.p) ^ (fhash(v.n) * 0x85ebca6bu) ^ (fhash(v.p2) * 0xc2b2ae35u) ^ (fhash(v.n2) * 0x27d4eb2fu);
}

template <typename F, int S>
__device__ __forceinline__ void setc(F (&t)[S][3], int s, int c, F v) {
#pragma unroll
  for (int i = 0; i < S; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      if (i == s && j == c) t[i][j] = v;
}

template <typename F>
__device__ __forceinline__ F col3(F c0, F c1, F c2, int c) { return c == 0 ? c0 : (c == 1 ? c1 : c2); }

template <typename F, int S, class T>
__device__ __forceinline__ uint32_t live_mask(const T& t) {
  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < S; ++i)
    if (any_nz(t.at(i, 0), t.at(i, 1), t.at(i, 2))) m |= 1u << i;
  return m;
}

template <typename F, int S>
struct RegStore {
  F t[S][3];
  __device__ __forceinline__ F at(int i, int c) const { return t[i][c]; }
  __device__ __forceinline__ void put(int i, int c, F v) { t[i][c] = v; }
  __device__ __forceinline__ F col(int i, int c) const { return c == 0 ? t[i][0] : (c == 1 ? t[i][1] : t[i][2]); }
  __device__ __forceinline__ F get(int s, int c) const { return getc(t, s, c); }
  __device__ __forceinline__ void xr(int s, int c, F v) { xorc(t, s, c, v); }
  __device__ __forceinline__ void set(int s, int c, F v) { setc(t, s, c, v); }
  __device__ __forceinline__ Tri<F> term(int s) const { return get_term(t, s); }
  __device__ __forceinline__ void put_term(int s, Tri<F> v) { set_term(t, s, v); }
};

template <typename F, int S>
struct SmemStore {
  F* p;  // this warp's planes, offset by lane
  __device__ __forceinline__ F& r(int s, int c) const { return p[(s * 3 + c) * 32]; }
  __device__ __forceinline__ F at(int i, int c) const { return r(i, c); }
  __device__ __forceinline__ void put(int i, int c, F v) { r(i, c) = v; }
  __device__ __forceinline__ F col(int i, int c) const { return r(i, c); }
  __device__ __forceinline__ F get(int s, int c) const { return r(s, c); }
  __device__ __forceinline__ void xr(int s, int c, F v) {
    if constexpr (std::is_integral_v<F> || std::is_same_v<F, U128>) r(s, c) ^= v;
  }
  __device__ __forceinline__ void set(int s, int c, F v) { r(s, c) = v; }
  __device__ __forceinline__ Tri<F> term(int s) const { return Tri<F>{r(s, 0), r(s, 1), r(s, 2)}; }
  __device__ __forceinline__ void put_term(int s, Tri<F> v) { r(s, 0) = v.a; r(s, 1) = v.b; r(s, 2) = v.c; }
};

template <typename F>
constexpr bool kGlobalTerms = std::is_same_v<F, U128> || std::is_same_v<F, S128>;

#define FMM_SLOTS_U32(X) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8)
#define FMM_SLOTS_U64_LO(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9)
#define FMM_SLOTS_U64_HI(X) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17)
#define FMM_SLOTS_S64(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14)
#define FMM_SLOTS_F5(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8)

inline int max_slots(const FgParams& p) { return p.ring == 3 ? 8 : (p.wide ? (p.ring ? 14 : 17) : 8); }
inline size_t word_bytes(const FgParams& p) {
  if (p.wide == 2) return p.ring == 0 ? sizeof(U128) : sizeof(S128);
  if (p.ring == 3) return p.wide ? sizeof(F5V64) : sizeof(F5V32);
  return (p.wide && p.ring) ? 16 : ((p.wide || p.ring) ? 8 : 4);
}

bool dispatch_f2(const Handle* h, unsigned long long steps);
bool dispatch_f2_mid(const Handle* h, unsigned long long steps);
bool dispatch_f2_wide_lo(const Handle* h, unsigned long long steps);
bool dispatch_f2_wide_hi(const Handle* h, unsigned long long steps);
bool dispatch_f2_tabu(const Handle* h, unsigned long long steps);
bool dispatch_f2_wide_tabu_lo(const Handle* h, unsigned long long steps);
bool dispatch_f2_wide_tabu_hi(const Handle* h, unsigned long long steps);
bool dispatch_zt(const Handle* h, unsigned long long steps);
bool dispatch_zt_wide(const Handle* h, unsigned long long steps);
bool dispatch_f3(const Handle* h, unsigned long long steps);
bool dispatch_f3_wide(const Handle* h, unsigned long long steps);
bool dispatch_zt_tabu(const Handle* h, unsigned long long steps);
bool dispatch_zt_wide_tabu(const Handle* h, unsigned long long steps);
bool dispatch_f3_tabu(const Handle* h, unsigned long long steps);
bool dispatch_f3_wide_tabu(const Handle* h, unsigned long long steps);
bool dispatch_f5(const Handle* h, unsigned long long steps);
bool dispatch_f5_wide(const Handle* h, unsigned long long steps);
bool dispatch_f5_tabu(const Handle* h, unsigned long long steps);
bool dispatch_f5_wide_tabu(const Handle* h, unsigned long long steps);

}  // namespace fmm_gpu
