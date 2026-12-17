// Warp-per-walk flip-graph search over F2 (Stage 1 of the GPU engine).
//
// One warp holds one scheme: lane l keeps S "slots" (rank-one terms (a,b,c) of bitmasks) in
// registers, so the capacity is 32*S terms; an all-zero slot is empty. The kernel is
// format-agnostic: flips, reductions and plus transitions act on bitmasks only; the host
// (Rust, rs/gpu.rs) chooses F = uint32_t when every matrix has <= 32 entries, else uint64_t.
//
// Moves (all decisions are warp-uniform; the warp RNG state is identical in every lane):
//  * probe: every lane takes a random live slot s; the warp takes a random mode d (or, with
//    kCyclic, a random mode per step and then the next mode on each further probe); __match_any_sync
//    on the mode-d factor finds lanes whose probed terms share it. A random lane x of a group of
//    size >= 2 flips with a random partner y of that group:
//      x = (a,b,c), y = (a,b',c')  ->  x = (a, b+b', c), y = (a, b', c+c')   (orientation random)
//  * group reduction (flag kGroupReduce): before flipping, the chosen probe group G (lanes whose
//    probed terms share the mode-d factor a, 2 <= |G| <= 8) is tested for a linear dependency
//    over F2 among its mode-e components (then mode f). If sum_{i in D} b_i = 0 with k in D, then
//    a(x)b_k(x)c_k = sum_{i in D\k} a(x)b_i(x)c_k, so c_i += c_k for i in D\k and term k is
//    dropped (rank - 1). |D| = 2 is the ordinary pairwise reduction; |D| > 2 corresponds to the
//    "generalized flips" (group reductions) of Medley et al.
//  * settle (flag kSettle): after every change the touched term is checked against the whole warp;
//    a term that agrees with another one in two modes is merged into it. Without the flag only
//    zero factors are removed after a move (cheaper; dependencies are then found by the group
//    test when the terms meet in a probe group).
//  * plus: (a,b,c)+(a',b',c') -> (a+a',b,c) + (a',b+b',c) + (a',b',c+c') (modes rotated at
//    random), triggered after `plateau` steps without a reduction (Kauers-Moosbauer style) and/or
//    with probability 1/plus_denom after a step without a flip (ALENEX style).
//  * reset: if a plus would exceed best+slack, the walk reloads its own best scheme instead.
//
// Ring ZT (kZT = true): coefficients in {-1,0,1}, schemes valid over Z. A factor is packed in a
// uint64_t as pos | neg << 32 (at most 32 entries per matrix). Probes match the sign-canonical
// factor (lowest non-zero coefficient +1), so u and -u meet. With y = (sigma*a, b', c') sharing x's
// factor a up to sign sigma and lambda = +-1:
//    x = (a, b, c) -> (a, b + lambda*sigma*b', c),   y -> (sigma*a, b', c' - lambda*c)
// (the lambda*sigma*a(x)b'(x)c terms cancel); allowed only if both new factors stay ternary.
// Reductions merge terms agreeing in two modes up to sign when the merged factor is ternary.
// Plus: x + y' = (xP-y'P, xQ, xR) + (y'P, xQ-y'Q, xR) + (y'P, y'Q, xR+y'R), where y' is y with
// two factor signs flipped (one of four representations), again only if ternary.
//
// Walk state lives in device memory between launches, so the host can run long searches as a
// sequence of short launches and collect improvements in between.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <type_traits>

namespace {

constexpr unsigned kFull = 0xffffffffu;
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
constexpr int kWarpsPerBlock = FMM_WPB;
#ifdef FMM_MINBLOCKS
#define FMM_BOUNDS __launch_bounds__(32 * kWarpsPerBlock, FMM_MINBLOCKS)
#else
#define FMM_BOUNDS __launch_bounds__(32 * kWarpsPerBlock)
#endif
#ifdef FMM_GROUP_SUBSETS_ONLY
#define FMM_GROUP_SUBSETS
constexpr int kMaxGroup = 5;  // groups of 6..8 are skipped; no Gaussian arrays
#else
constexpr int kMaxGroup = 8;
#endif
constexpr uint32_t kSettle = 1u, kGroupReduce = 2u;
// kCyclic: probe modes d, d+1, d+2, ... within a step (one random d per step) instead of a random
// mode per probe. kSmem: term planes in shared memory instead of registers.
constexpr uint32_t kCyclic = 4u, kSmem = 8u;
// kShuffle: every 1024 steps one random slot is exchanged between lanes l and l^m (m random), so
// terms that share a lane (and therefore never meet in a probe) get separated.
// kBurstPlus: on a plateau at rank == best, apply 1..4 consecutive plus transitions (up to
// best+slack) instead of 1, escaping local minima where single pluses immediately collapse back.
// kAutoProbe: per-warp adaptive probe count targeting 1..3 misses per 512 steps (~0.2-0.6%),
// keeping miss-triggered plus active across all ranks and factor densities automatically.
// kSparseLam (128) & kAnnealLam (256): in F3, use the already-computed c0/c1 registers to bias
// lambda by Hamming weight diff = nnz(c1) - nnz(c0):
//   128 only: always sparse (diff < 0)
//   256 only: tempered (rank > best -> sparse diff < 0; rank == best -> unbiased)
//   128+256 : full tempering (rank > best -> sparse diff < 0; rank == best -> heat diff > 0)
// kSparsePlus: in ZT/F3 do_plus(), search all 12 (P, nP, nQ) mode/sign combinations (starting from
// a random one for tie-breaking) and pick the valid one minimizing exact 3-term output nnz.
// kOverlapPlus: in do_plus(), after picking term x, all 32 lanes inspect a random live slot in
// parallel and pick partner y minimizing 3-mode Hamming/projective distance to x (all 3 rings).
// kAdaptiveOverlap: with kOverlapPlus, 25% of walks (walk_id % 4 == 0) always run unbiased random
// do_plus() (basin escape / cross-block mixing); the other 75% alternate every 16 pluses between
// kOverlapPlus (fast greedy descent) and random do_plus(). (Before v18 this keyed on cnt.resets,
// which is zeroed per launch, so it was effectively always greedy.)
// kSplitPlus (4096): half of do_plus() calls (or ZT fallback) perform a zero-overflow single-term
// factor split x[P] = u + v aligned with a live term y[P] (preferring exact u == +-y[P]).
// kMinModeOverlap (8192): with kOverlapPlus, rank candidate pairs lexicographically by
// min(da, db, dc) first, then da + db + dc.
// kDualOrient (16384): on ZT/F3 flips, test both orientations (e,f) and (f,e); rescues single-
// orientation ZT overflows and picks the strictly sparser orientation (or tempered with
// kAnnealLam 256 / kSparseLam 128) when both orientations are valid.
// kTrueSplit (32768): non-self-merging aligned split (fixes kSplitPlus instant re-merge in settle):
// exact containment u == +-y[P] immediately fuses split + min-nnz flip with y (never self-merges);
// partial overlap splits x=(u+v,xQ,xR) without calling settle between L1 and E.
// kBigBurst (65536): on plateau at rank == best, burst 2..8 pluses (up to best+slack) instead of 1..4.
// kAnchorDrift (131072): when rank == best, update best_terms on saddle crossings (rank drops from >best
// to best) and before plus excursions, preventing reload() from collapsing all walks back to a single seed.
constexpr uint32_t kShuffle = 16u, kBurstPlus = 32u, kAutoProbe = 64u, kSparseLam = 128u, kAnnealLam = 256u, kSparsePlus = 512u, kOverlapPlus = 1024u, kAdaptiveOverlap = 2048u, kSplitPlus = 4096u, kMinModeOverlap = 8192u, kDualOrient = 16384u, kTrueSplit = 32768u, kBigBurst = 65536u, kAnchorDrift = 131072u;

struct Counters {
  unsigned long long flips, misses, plus, resets, reductions, groups;
};

}  // namespace

extern "C" {
struct FgParams {
  uint32_t walks, wide, probes, slack, target, plus_denom, flags, ring;  // ring: 0 = F2, 1 = ZT, 2 = F3, 3 = F5
  uint64_t plateau, seed;
};
struct FgCounters {
  unsigned long long flips, misses, plus, resets, reductions, groups;
};
}

namespace {

template <typename F>
struct DevState {
  F* terms;       // [walk][slot][comp][lane]
  F* best_terms;  // same layout
  int* rank;
  int* best_rank;
  unsigned long long* since;
  unsigned long long* lane_rng;  // [walk][lane]
  unsigned long long* warp_rng;  // [walk]
  Counters* counters;            // [walk]
  int* found;
};

// 128-bit signed factor (up to 64 entries per mode: separate pos and neg bitmasks).
struct alignas(16) S64 {
  uint64_t p, n;
};

template <typename F>
__device__ __forceinline__ F zero_f() { return F(0); }
template <>
__device__ __forceinline__ S64 zero_f<S64>() { return S64{0, 0}; }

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

template <>
__device__ __forceinline__ S128 zero_f<S128>() { return {}; }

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
  // Finalizing multiply: the caller takes the top bits ((r * n) >> 32), and the top bit of a raw
  // xorshift32 output is linearly correlated with earlier states (measured: lean RNG without it
  // needed ~33% more flips to reach <4,4,4>:49 over ZT).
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
  if constexpr (!std::is_same_v<F, S64> && !std::is_same_v<F, S128>) {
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

// Term in slot s (warp-uniform) of lane L, broadcast to all lanes.
template <typename F, class T>
__device__ __forceinline__ Tri<F> bcast_term(const T& t, int s, int L) {
  const Tri<F> x = t.term(s);
  return Tri<F>{shfl_f(kFull, x.a, L), shfl_f(kFull, x.b, L), shfl_f(kFull, x.c, L)};
}

// ---- packed ternary factors (narrow u64: pos | neg << 32; wide S64: {pos, neg}) ----
__device__ __forceinline__ uint64_t zneg(uint64_t u) { return (u >> 32) | (u << 32); }
__device__ __forceinline__ S64 zneg(S64 u) { return S64{u.n, u.p}; }
__device__ __forceinline__ int znnz(uint64_t u) { return __popcll(u); }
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

// Disjoint support split of ternary factor `a = u + v` aligned with `b` (+b or -b).
// Always stays strictly ternary (zero overflow) and reduces nnz of both halves.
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

// Sign-canonical form (lowest non-zero coefficient +1); sgn = +1/-1 with u = sgn * key.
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

// +1 if u == v, -1 if u == -v, else 0 (u, v non-zero).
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

// v19.1: u * k for the +-1 rings (k = +-1); the F5V overload above reduces k mod 5.
template <typename F>
__device__ __forceinline__ F zmul(F u, int k) { return k > 0 ? u : zneg(u); }
// Inverse of a non-zero balanced unit mod 5 (arbitrary product of +-1, +-2 reduced mod 5).
__device__ __forceinline__ int zinv(int k) {
  switch (((k % 5) + 5) % 5) {
    case 1: return 1;
    case 4: return -1;
    case 2: return -2;
    default: return 2;
  }
}

// ---- F5 factors (ring = 3, v23 full projective): balanced coefficients {-2,-1,0,1,2}, one-hot bit planes ----
// p: +1, n: -1, p2: +2, n2: -2 (up to 64 entries per mode). Full projective matching over F5* = {+-1, +-2}
// in zcanon, zeq, zsplit, settle, true_split, flips, and group_reduce.
struct alignas(16) F5V {
  uint64_t p, n, p2, n2;
};
template <>
__device__ __forceinline__ F5V zero_f<F5V>() { return F5V{0, 0, 0, 0}; }
__device__ __forceinline__ bool is_zero(F5V v) { return (v.p | v.n | v.p2 | v.n2) == 0; }
__device__ __forceinline__ bool any_nz(F5V a, F5V b, F5V c) { return !is_zero(a) || !is_zero(b) || !is_zero(c); }
__device__ __forceinline__ F5V shfl_f(uint32_t mask, F5V v, int lane) {
  return F5V{__shfl_sync(mask, v.p, lane), __shfl_sync(mask, v.n, lane), __shfl_sync(mask, v.p2, lane),
             __shfl_sync(mask, v.n2, lane)};
}
__device__ __forceinline__ F5V shfl_xor_f(uint32_t mask, F5V v, int m) {
  return F5V{__shfl_xor_sync(mask, v.p, m), __shfl_xor_sync(mask, v.n, m), __shfl_xor_sync(mask, v.p2, m),
             __shfl_xor_sync(mask, v.n2, m)};
}
__device__ __forceinline__ uint32_t match_f(uint32_t mask, F5V v) {
  return __match_any_sync(mask, v.p) & __match_any_sync(mask, v.n) & __match_any_sync(mask, v.p2) &
         __match_any_sync(mask, v.n2);
}
__device__ __forceinline__ F5V zneg(F5V u) { return F5V{u.n, u.p, u.n2, u.p2}; }
__device__ __forceinline__ int znnz(F5V u) { return __popcll(u.p) + __popcll(u.n) + __popcll(u.p2) + __popcll(u.n2); }
__device__ __forceinline__ bool f5eq(F5V u, F5V v) { return u.p == v.p && u.n == v.n && u.p2 == v.p2 && u.n2 == v.n2; }
// v19.1 (C141): scalar multiples mod 5. mul2 maps +1 -> +2, +2 -> -1, -1 -> -2, -2 -> +1.
__device__ __forceinline__ F5V f5mul2(F5V u) { return F5V{u.n2, u.p2, u.p, u.n}; }
// v23 full projective equality over F5*: returns s in {1, -1, 2, -2} iff u == s * v, else 0.
__device__ __forceinline__ int zeq(F5V u, F5V v) {
  if (f5eq(u, v)) return 1;
  if (f5eq(u, zneg(v))) return -1;
  const F5V v2 = f5mul2(v);
  if (f5eq(u, v2)) return 2;
  if (f5eq(u, zneg(v2))) return -2;
  return 0;
}
// u * k for k in balanced {+-1, +-2} or any int (reduced mod 5); k = 0 mod 5 never occurs.
__device__ __forceinline__ F5V zmul(F5V u, int k) {
  switch (((k % 5) + 5) % 5) {
    case 1: return u;
    case 4: return zneg(u);
    case 2: return f5mul2(u);
    default: return zneg(f5mul2(u));
  }
}
// v19.1 projective canonical form: scale so that the lowest non-zero entry is +1 (u ~ 2u ~ -u ~ -2u).
// canon = sgn * u with sgn in balanced {+-1, +-2}: +1 -> 1, -1 -> -1, +2 -> 3 = -2, -2 -> 2.
__device__ __forceinline__ F5V zcanon(F5V u, int& sgn) {
  const uint64_t nz = u.p | u.n | u.p2 | u.n2, low = nz & (0ULL - nz);
  sgn = (u.p & low) ? 1 : (u.n & low) ? -1 : (u.p2 & low) ? -2 : 2;
  return zmul(u, sgn);
}
// v23 full projective disjoint support split a = u + v: u is the largest part of a matching k*b for k in {+-1, +-2}.
__device__ __forceinline__ bool zsplit(F5V a, F5V b, F5V& u, F5V& v) {
  const F5V mp{a.p & b.p, a.n & b.n, a.p2 & b.p2, a.n2 & b.n2};
  const F5V mn{a.p & b.n, a.n & b.p, a.p2 & b.n2, a.n2 & b.p2};
  const F5V b2 = f5mul2(b);
  const F5V m2{a.p & b2.p, a.n & b2.n, a.p2 & b2.p2, a.n2 & b2.n2};
  const F5V mn2{a.p & b2.n, a.n & b2.p, a.p2 & b2.n2, a.n2 & b2.p2};
  u = mp;
  int best = znnz(mp);
  int c = znnz(mn);
  if (c > best) { best = c; u = mn; }
  c = znnz(m2);
  if (c > best) { best = c; u = m2; }
  if (znnz(mn2) > best) u = mn2;
  v = F5V{a.p & ~u.p, a.n & ~u.n, a.p2 & ~u.p2, a.n2 & ~u.n2};
  return !is_zero(u) && !is_zero(v);
}
// r = u + v mod 5 in balanced form (always valid; the F3 code path calls f3add).
__device__ __forceinline__ F5V f3add(F5V u, F5V v) {
  const uint64_t zu = ~(u.p | u.n | u.p2 | u.n2), zv = ~(v.p | v.n | v.p2 | v.n2);
  F5V r;
  r.p = (u.p & zv) | (zu & v.p) | (u.n & v.p2) | (u.p2 & v.n) | (u.n2 & v.n2);
  r.n = (u.n & zv) | (zu & v.n) | (u.p & v.n2) | (u.n2 & v.p) | (u.p2 & v.p2);
  r.p2 = (u.p2 & zv) | (zu & v.p2) | (u.p & v.p) | (u.n & v.n2) | (u.n2 & v.n);
  r.n2 = (u.n2 & zv) | (zu & v.n2) | (u.n & v.n) | (u.p & v.p2) | (u.p2 & v.p);
  return r;
}
// v25 full projective F5 distance: minimum nnz(a + k*b) over all k in {+1, -1, +2, -2}.
template <bool kF3>
__device__ __forceinline__ int zdist(F5V a, F5V b) {
  int best = znnz(f3add(a, b));
  int w = znnz(f3add(a, zneg(b)));
  if (w < best) best = w;
  const F5V b2 = f5mul2(b);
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

// Bit i set iff slot i holds a term.
template <typename F, int S, class T>
__device__ __forceinline__ uint32_t live_mask(const T& t) {
  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < S; ++i)
    if (any_nz(t.at(i, 0), t.at(i, 1), t.at(i, 2))) m |= 1u << i;
  return m;
}

// Term storage of one lane: S slots x 3 components.
// RegStore: registers; a runtime slot index becomes a chain of predicated selects.
// SmemStore: shared-memory planes, element (s, c) of lane l at warp_base[(s * 3 + c) * 32 + l],
// so lanes always hit distinct banks (u32) or bank pairs (u64), whatever slot each lane uses.
template <typename F, int S>
struct RegStore {
  F t[S][3];
  __device__ __forceinline__ F at(int i, int c) const { return t[i][c]; }  // i, c unrolled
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
  __device__ __forceinline__ void xr(int s, int c, F v) { if constexpr (!std::is_same_v<F, S64> && !std::is_same_v<F, S128>) r(s, c) ^= v; }
  __device__ __forceinline__ void set(int s, int c, F v) { r(s, c) = v; }
  __device__ __forceinline__ Tri<F> term(int s) const { return Tri<F>{r(s, 0), r(s, 1), r(s, 2)}; }
  __device__ __forceinline__ void put_term(int s, Tri<F> v) { r(s, 0) = v.a; r(s, 1) = v.b; r(s, 2) = v.c; }
};

// The two-limb kernels keep the same warp-planar layout in global memory.
// At 1024 terms, a signed walk alone needs 96 KiB before accounting for other warps.
template <typename F>
constexpr bool kGlobalTerms = std::is_same_v<F, U128> || std::is_same_v<F, S128>;

template <typename F, int S, bool kFullSettle, bool kUseGroups, bool kZT = false, bool kSm = false, bool kF3 = false>
__global__ void FMM_BOUNDS
walk_kernel(FgParams p, DevState<F> st, unsigned long long steps) {
  extern __shared__ __align__(16) unsigned char fg_smem[];
  const int lane = threadIdx.x & 31;
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (w >= static_cast<int>(p.walks)) return;  // whole warp exits together
  const int walk_id = w;  // kAdaptiveOverlap walk split (a later local `w` shadows the walk index)

  const size_t base = static_cast<size_t>(w) * S * 3 * 32;
#ifdef FMM_COMPACT
  constexpr bool kCompact = kSm && !kUseGroups;
#else
  constexpr bool kCompact = false;
#endif
  using Store = typename std::conditional<kSm, SmemStore<F, S>, RegStore<F, S>>::type;
  Store t;
  if constexpr (kGlobalTerms<F>) {
    static_assert(kSm);
    t.p = st.terms + base + lane;
  } else {
    if constexpr (kSm) t.p = reinterpret_cast<F*>(fg_smem) + (threadIdx.x >> 5) * (S * 3 * 32) + lane;
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int c = 0; c < 3; ++c) t.put(s, c, st.terms[base + (s * 3 + c) * 32 + lane]);
  }
  // Live-slot mask: probes and plus transitions only sample occupied slots.
  uint32_t live = live_mask<F, S>(t);
  if constexpr (kCompact) {
    // pack this lane's terms at 0..cnt-1 (the host layout already is; this only guards it)
    while (live & (live + 1)) {
      const int hole = __ffs(~live) - 1, last = 31 - __clz(live);
      t.put_term(hole, t.term(last));
      t.put_term(last, Tri<F>{zero_f<F>(), zero_f<F>(), zero_f<F>()});
      live = (live | (1u << hole)) & ~(1u << last);
    }
  }
  constexpr uint32_t kAllSlots = 0xffffffffu >> (32 - S);

  unsigned long long ls = st.lane_rng[w * 32 + lane];
#ifdef FMM_LEAN_LANE
  uint32_t ls32 = static_cast<uint32_t>(ls ^ (ls >> 32));
  if (!ls32) ls32 = 0x9E3779B9u;
#endif
  unsigned long long ws = st.warp_rng[w];
  int rank = st.rank[w];
  int best = st.best_rank[w];
  // 32-bit locals (fewer registers); a launch has < 2^32 steps, enforced by the host.
  uint32_t since = static_cast<uint32_t>(st.since[w]);
  struct { uint32_t flips, misses, plus, resets, reductions, groups; } cnt = {0, 0, 0, 0, 0, 0};
  const int target = static_cast<int>(p.target);
  const int slack = static_cast<int>(p.slack);

  // Slots of terms still to be settled after the current one; with compaction a removal can move
  // them, so removals update these watches. Unused (constant) without compaction.
  int wL0 = -1, wS0 = 0, wL1 = -1, wS1 = 0;
  // Remove term (L, s) (warp-uniform). With compaction, lane L's last term moves into slot s;
  // returns the slot it came from (-1 without compaction).
  auto kill = [&](int L, int s) -> int {
    if constexpr (kCompact) {
      const int last = 31 - __clz(__shfl_sync(kFull, live, L));
      if (lane == L) {
        if (last != s) t.put_term(s, t.term(last));
        t.put_term(last, Tri<F>{zero_f<F>(), zero_f<F>(), zero_f<F>()});
        live &= ~(1u << last);
      }
      if (wL0 == L && wS0 == last) wS0 = s;
      if (wL1 == L && wS1 == last) wS1 = s;
      return last;
    } else {
      if (lane == L) { t.put_term(s, Tri<F>{zero_f<F>(), zero_f<F>(), zero_f<F>()}); live &= ~(1u << s); }
      return -1;
    }
  };

  // Re-establish the reduced invariant starting from term (L, s); follows merge chains.
  auto settle = [&](int L, int s) {
    for (int guard = 0; guard < 4 * S * 32; ++guard) {
      const Tri<F> q = bcast_term<F>(t, s, L);
      if (!any_nz(q.a, q.b, q.c)) return;  // empty slot
      if (is_zero(q.a) || is_zero(q.b) || is_zero(q.c)) {
        kill(L, s);
        --rank;
        ++cnt.reductions;
        return;
      }
      int h = -1, g = 0;
      F val = zero_f<F>();  // ZT: merged factor for slot h, mode g
#pragma unroll
      for (int i = 0; i < S; ++i) {
#ifdef FMM_SKIP_EMPTY
        if (kSm && !((live >> i) & 1u)) continue;  // empty slot: no load (neutral: it never matches)
#endif
        const bool self = (lane == L) && (i == s);
        if constexpr (kZT) {
          if (h < 0 && !self && !is_zero(t.at(i, 0))) {
            const int s0 = zeq(t.at(i, 0), q.a), s1 = zeq(t.at(i, 1), q.b), s2 = zeq(t.at(i, 2), q.c);
            if ((s0 != 0) + (s1 != 0) + (s2 != 0) >= 2) {
              // u = (s_i q_i) (x) (s_j q_j) (x) u_k  ->  q + u = (s_i q_i) (x) (s_j q_j) (x) (u_k + (s_i s_j)^{-1} q_k)
              const int k = s0 == 0 ? 0 : (s1 == 0 ? 1 : 2);
              const int sig = k == 0 ? s1 * s2 : (k == 1 ? s0 * s2 : s0 * s1);
              const F uk = col3(t.at(i, 0), t.at(i, 1), t.at(i, 2), k), qk = q.get(k);
              F r;
              if (sadd<kF3>(uk, zmul(qk, zinv(sig)), r)) { h = i; g = k; val = r; }
            }
          }
        } else {
          const bool e0 = t.at(i, 0) == q.a, e1 = t.at(i, 1) == q.b, e2 = t.at(i, 2) == q.c;
          if (h < 0 && !self && !is_zero(t.at(i, 0)) && (int(e0) + int(e1) + int(e2) >= 2)) {
            h = i;
            g = !e0 ? 0 : (!e1 ? 1 : 2);
          }
        }
      }
      const uint32_t hb = __ballot_sync(kFull, h >= 0);
      if (!hb) return;
      const int z = __ffs(hb) - 1;
      int hz = __shfl_sync(kFull, h, z);
      const int gz = __shfl_sync(kFull, g, z);
      const int moved = kill(L, s);
      if (kCompact && z == L && hz == moved) hz = s;
      if constexpr (kZT) {
        if (lane == z) t.set(hz, gz, val);
      } else {
        if (lane == z) t.xr(hz, gz, q.get(gz));
      }
      --rank;
      ++cnt.reductions;
      L = z;
      s = hz;
    }
  };


  // Drop term (L, s) if one of its factors became zero (warp-uniform L, s).
  auto zero_fix = [&](int L, int s) {
    const Tri<F> q = bcast_term<F>(t, s, L);
    if (any_nz(q.a, q.b, q.c) && (is_zero(q.a) || is_zero(q.b) || is_zero(q.c))) {
      kill(L, s);
      --rank;
      ++cnt.reductions;
    }
  };
  auto touch = [&](int L, int s) {
    if constexpr (kFullSettle) settle(L, s);
    else zero_fix(L, s);
  };

  // Group reduction on probe group G (each member lane uses its own probed slot s_own),
  // shared mode d. Returns true if a term was eliminated.
  auto group_reduce = [&](uint32_t G, int s_own, int d, int sg_own) -> bool {
    if constexpr (!kUseGroups) return false;
    else {
    const int g = __popc(G);
    // With full settle no two terms agree in two modes, so a pair is never dependent.
    if (g < (kFullSettle ? 3 : 2)) return false;
    if constexpr (kZT) {
      const int m = g < 4 ? g : 4;
      int Ls[4];
      uint32_t rem0 = G;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < m) {
          Ls[i] = __ffs(rem0) - 1;
          rem0 &= rem0 - 1;
        } else {
          Ls[i] = 0;
        }
      }
      // Decode lane index z in 0..24 -> weights w[0..4] in {-1, 0, +1} covering all
      // weight-3 (z = 0..15) and weight-4 (z = 16..23) dependencies up to overall sign.
      auto weights = [](int z, int w[4]) {
        const int s1 = (z & 2) ? -1 : 1, s2 = (z & 1) ? -1 : 1;
        if (z < 4) { w[0] = 1; w[1] = s1; w[2] = s2; w[3] = 0; }
        else if (z < 8) { w[0] = 1; w[1] = s1; w[2] = 0; w[3] = s2; }
        else if (z < 12) { w[0] = 1; w[1] = 0; w[2] = s1; w[3] = s2; }
        else if (z < 16) { w[0] = 0; w[1] = 1; w[2] = s1; w[3] = s2; }
        else {
          const int b = z - 16;
          w[0] = 1; w[1] = (b & 4) ? -1 : 1; w[2] = (b & 2) ? -1 : 1; w[3] = (b & 1) ? -1 : 1;
        }
      };
      const int axis0 = static_cast<int>(xs(ws) & 1u);
      if constexpr (!kF3) {
        // Exact 3-way ZT reduction: for ternary b_i, b_a + w_b*b_b + w_c*b_c == 0 over Z
        // iff zadd(b_a, w_b*b_b) succeeds without overflow and equals -w_c*b_c.
        const bool active = lane < (m == 3 ? 4 : 16);
        int lw[4] = {0, 0, 0, 0};
        if (active) weights(lane, lw);
        int i0 = 0, i1 = 1, i2 = 2;
        if (active) {
          if (lane < 4) { i0 = 0; i1 = 1; i2 = 2; }
          else if (lane < 8) { i0 = 0; i1 = 1; i2 = 3; }
          else if (lane < 12) { i0 = 0; i1 = 2; i2 = 3; }
          else { i0 = 1; i1 = 2; i2 = 3; }
        }
#pragma unroll
        for (int ax = 0; ax < 2; ++ax) {
          const int axis = axis0 ^ ax;
          const int e = (d + 1 + axis) % 3, f = (d + 2 - axis) % 3;
          const F mine = sg_own > 0 ? t.get(s_own, e) : zneg(t.get(s_own, e));
          const F mine_f = t.get(s_own, f);
          F b[4], cf[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            b[i] = shfl_f(kFull, mine, Ls[i]);
            cf[i] = shfl_f(kFull, mine_f, Ls[i]);
          }
          int my_k = -1;
          if (active) {
            F s01 = zero_f<F>();
            const F b1s = lw[i1] > 0 ? b[i1] : zneg(b[i1]);
            const F want = lw[i2] > 0 ? zneg(b[i2]) : b[i2];
            if (zadd(b[i0], b1s, s01) && zeq(s01, want) == 1) {
              const int idx3[3] = {i0, i1, i2};
              for (int tki = 0; tki < 3; ++tki) {
                const int kk = idx3[tki];
                const int j1 = idx3[(tki + 1) % 3], j2 = idx3[(tki + 2) % 3];
                const F ck = cf[kk];
                const F a1 = (-lw[kk] * lw[j1] > 0) ? ck : zneg(ck);
                const F a2 = (-lw[kk] * lw[j2] > 0) ? ck : zneg(ck);
                F r1 = zero_f<F>(), r2 = zero_f<F>();
                if (zadd(cf[j1], a1, r1) && zadd(cf[j2], a2, r2)) { my_k = kk; break; }
              }
            }
          }
          const uint32_t zb = __ballot_sync(kFull, my_k >= 0);
          if (zb) {
            const int z = __ffs(zb) - 1;
            const int kdep = __shfl_sync(kFull, my_k, z);
            int w[4];
            weights(z, w);
            const int lk = Ls[kdep], wk_sgn = w[kdep];
            const F ck = shfl_f(kFull, mine_f, lk);
            bool upd = false;
            for (int i = 0; i < m; ++i) {
              if (i != kdep && w[i] != 0 && lane == Ls[i]) {
                const F addv = (-wk_sgn * w[i] > 0) ? ck : zneg(ck);
                F nv = zero_f<F>();
                zadd(t.get(s_own, f), addv, nv);
                t.set(s_own, f, nv);
                upd = true;
              }
            }
            if (lane == lk) { t.put_term(s_own, Tri<F>{zero_f<F>(), zero_f<F>(), zero_f<F>()}); live &= ~(1u << s_own); }
            --rank;
            ++cnt.groups;
            uint32_t todo = __ballot_sync(kFull, upd);
            while (todo) {
              const int L = __ffs(todo) - 1;
              todo &= todo - 1;
              touch(L, __shfl_sync(kFull, s_own, L));
            }
            return true;
          }
        }
        return false;
      } else {
      const bool active = lane < (m == 3 ? 4 : 24);
      int lw[4] = {0, 0, 0, 0};
      if (active) weights(lane, lw);
#pragma unroll
      for (int ax = 0; ax < 2; ++ax) {
        const int axis = axis0 ^ ax;
        const int e = (d + 1 + axis) % 3, f = (d + 2 - axis) % 3;
        // canon = sg_own * t[d] => t[d] (x) t[e] (x) t[f] = canon (x) (zinv(sg_own) * t[e]) (x) t[f].
        const F mine = zmul(t.get(s_own, e), zinv(sg_own));
        F b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = shfl_f(kFull, mine, Ls[i]);
        F acc = zero_f<F>();
        if (active) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (lw[i] > 0) acc = f3add(acc, b[i]);
            else if (lw[i] < 0) acc = f3add(acc, zneg(b[i]));
          }
        }
        const uint32_t zb = __ballot_sync(kFull, active && is_zero(acc));
        if (zb) {
          const int z = __ffs(zb) - 1;
          int w[4];
          weights(z, w);
          int kdep = 3;
          while (kdep > 0 && w[kdep] == 0) --kdep;
          const int lk = Ls[kdep], wk_sgn = w[kdep];
          const F ck = shfl_f(kFull, t.get(s_own, f), lk);
          bool upd = false;
          for (int i = 0; i < m; ++i) {
            if (i != kdep && w[i] != 0 && lane == Ls[i]) {
              const F addv = (-wk_sgn * w[i] > 0) ? ck : zneg(ck);
              t.set(s_own, f, f3add(t.get(s_own, f), addv));
              upd = true;
            }
          }
          if (lane == lk) { t.put_term(s_own, Tri<F>{zero_f<F>(), zero_f<F>(), zero_f<F>()}); live &= ~(1u << s_own); }
          --rank;
          ++cnt.groups;
          uint32_t todo = __ballot_sync(kFull, upd);
          while (todo) {
            const int L = __ffs(todo) - 1;
            todo &= todo - 1;
            touch(L, __shfl_sync(kFull, s_own, L));
          }
          return true;
        }
      }
      return false;
      }
    } else {
    if (g > kMaxGroup) return false;
    const int axis0 = static_cast<int>(xs(ws) & 1u);
#pragma unroll
    for (int ax = 0; ax < 2; ++ax) {
      const int axis = axis0 ^ ax;
      const int e = (d + 1 + axis) % 3, f = (d + 2 - axis) % 3;
      const F mine = t.get(s_own, e);
      int kdep = -1;
      uint32_t dep = 0;
#ifdef FMM_GROUP_SUBSETS
      if (g <= 5) {
        // Lane j tests subset j of the members (bit i = i-th member in lane order). The Gaussian
        // elimination below finds the first member k in the span of the earlier ones and its
        // unique representation; that is the zero-sum subset with the smallest index.
        F acc = 0;
        uint32_t rem2 = G;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
          if (k < g) {
            const int l = __ffs(rem2) - 1;
            rem2 &= rem2 - 1;
            const F v = shfl_f(kFull, mine, l);
            if ((lane >> k) & 1) acc ^= v;
          }
        }
        const uint32_t zb = __ballot_sync(kFull, lane > 0 && lane < (1 << g) && acc == 0);
        if (zb) {
          dep = static_cast<uint32_t>(__ffs(zb) - 1);
          kdep = 31 - __clz(static_cast<int>(dep));
        }
      }
#endif
#ifndef FMM_GROUP_SUBSETS_ONLY
#ifdef FMM_GROUP_SUBSETS
      else
#endif
      {
      F bv[kMaxGroup];
      uint32_t bm[kMaxGroup];
      int piv[kMaxGroup];
      int nb = 0;
      uint32_t rem = G;
#pragma unroll
      for (int k = 0; k < kMaxGroup; ++k) {
        if (k < g && kdep < 0) {
          const int l = __ffs(rem) - 1;
          rem &= rem - 1;
          F v = shfl_f(kFull, mine, l);
          uint32_t mk = 1u << k;
#pragma unroll
          for (int j = 0; j < kMaxGroup; ++j)
            if (j < nb && factor_bit(v, piv[j])) { v ^= bv[j]; mk ^= bm[j]; }
          if (v == 0) {
            dep = mk;
            kdep = k;
          } else {
            const int pv = high_bit(v);
#pragma unroll
            for (int j = 0; j < kMaxGroup; ++j)
              if (j == nb) { bv[j] = v; bm[j] = mk; piv[j] = pv; }
            ++nb;
          }
        }
      }
      }
#endif
      if (kdep >= 0) {
        const int lk = nth_bit(G, kdep);
        const F wk = shfl_f(kFull, t.get(s_own, f), lk);
        const bool in_g = (G >> lane) & 1u;
        const int my_idx = __popc(G & ((1u << lane) - 1u));
        const bool upd = in_g && lane != lk && ((dep >> my_idx) & 1u);
        if (upd) t.xr(s_own, f, wk);
        if (lane == lk) { t.put_term(s_own, Tri<F>{0, 0, 0}); live &= ~(1u << s_own); }
        --rank;
        ++cnt.groups;
        // members whose f-component changed may now have a zero factor or new coincidences
        uint32_t todo = __ballot_sync(kFull, upd);
        while (todo) {
          const int L = __ffs(todo) - 1;
          todo &= todo - 1;
          touch(L, __shfl_sync(kFull, s_own, L));
        }
        return true;
      }
    }
    return false;
    }
    }
  };

  auto save_best = [&]() {
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int c = 0; c < 3; ++c) st.best_terms[base + (s * 3 + c) * 32 + lane] = t.at(s, c);
  };

  auto improve = [&]() {
    if (rank < best) {
      best = rank;
      save_best();
      if (lane == 0 && rank <= target) atomicExch(st.found, 1);
    }
  };

  auto reload = [&]() {
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int c = 0; c < 3; ++c) t.put(s, c, st.best_terms[base + (s * 3 + c) * 32 + lane]);
    live = live_mask<F, S>(t);
    rank = best;
    ++cnt.resets;
  };

  const bool sparse_plus = (p.flags & kSparsePlus) != 0;
  const bool overlap_plus = (p.flags & kOverlapPlus) != 0;
  const bool adapt_ov = (p.flags & kAdaptiveOverlap) != 0;
  const bool split_plus = (p.flags & kSplitPlus) != 0;
  const bool min_mode_ov = (p.flags & kMinModeOverlap) != 0;
  const bool true_split = (p.flags & kTrueSplit) != 0;
  auto do_split = [&]() -> bool {
    if constexpr (!kZT) { return false; } else {
    if (rank + 1 > best + slack) return false;
    const int nl = __popc(live);
    const uint32_t has_empty = __ballot_sync(kFull, nl < S);
    const uint32_t nonempty = __ballot_sync(kFull, nl > 0);
    if (!has_empty || !nonempty) return false;
    for (int tries = 0; tries < 8; ++tries) {
      const int L1 = pick(nonempty, ws);
      const uint32_t m1 = __shfl_sync(kFull, live, L1);
      const int s1 = kCompact ? static_cast<int>(below(ws, __popc(m1))) : nth_bit(m1, static_cast<int>(below(ws, __popc(m1))));
      const Tri<F> x = bcast_term<F>(t, s1, L1);
      const int P = static_cast<int>(below(ws, 3));
      const F xP = x.get(P);
      if (znnz(xP) < 2) continue;
      // All 32 lanes sample a random live term y and test aligned split xP = u + v.
#ifdef FMM_LEAN_LANE
      const int my_ks = nl ? static_cast<int>((static_cast<unsigned long long>(xs32(ls32)) * nl) >> 32) : 0;
#else
      const int my_ks = nl ? static_cast<int>(below(ls, nl)) : 0;
#endif
      const int my_s = nl ? (kCompact ? my_ks : nth_bit(live, my_ks)) : 0;
      int sc = -1;
      F my_u = zero_f<F>(), my_v = zero_f<F>();
      if (nl && !(lane == L1 && my_s == s1)) {
        const F yP = t.get(my_s, P);
        if (zsplit(xP, yP, my_u, my_v)) {
          // Exact containment (u == +-yP) gets top bonus (+1000) -> immediate flip with y!
          const int exact = zeq(my_u, yP) != 0 ? 1000 : 0;
          sc = exact + znnz(my_u);
        }
      }
      const int max_sc = __reduce_max_sync(kFull, sc);
      if (max_sc < 0) continue;
      const int L2 = pick(__ballot_sync(kFull, sc == max_sc), ws);
      const F u = shfl_f(kFull, my_u, L2);
      const F v = shfl_f(kFull, my_v, L2);
      const int s2 = __shfl_sync(kFull, my_s, L2);
      int fused_cfg = -1, fe = 0, ff = 0;
      F nxe = zero_f<F>(), nyf = zero_f<F>();
      if (true_split && max_sc >= 1000) {
        const Tri<F> y = bcast_term<F>(t, s2, L2);
        const int sig = zeq(u, y.get(P));
        const int Q = (P + 1) % 3, R = (P + 2) % 3;
        int best_w = 1 << 20;
        const int c0 = static_cast<int>(xs(ws) & 3u);
#pragma unroll 1
        for (int ci = 0; ci < 4; ++ci) {
          const int cfg = (c0 + ci) & 3;
          const int o = (cfg >> 1) & 1, lam = (cfg & 1) ? -1 : 1;
          const int ce = o ? R : Q, cf = o ? Q : R;
          F txe = zero_f<F>(), tyf = zero_f<F>();
          if (sadd<kF3>(x.get(ce), zmul(y.get(ce), zinv(sig) * lam), txe) &&
              sadd<kF3>(y.get(cf), zmul(x.get(cf), -lam), tyf)) {
            const int w = znnz(txe) + znnz(tyf);
            if (w < best_w) { best_w = w; fused_cfg = cfg; fe = ce; ff = cf; nxe = txe; nyf = tyf; }
          }
        }
      }
      uint32_t cand = has_empty & ~((1u << L1) | (fused_cfg >= 0 ? (1u << L2) : 0u));
      if (!cand) cand = has_empty;
      const int load = ((cand >> lane) & 1u) ? nl : 99;
      const int min_load = __reduce_min_sync(kFull, load);
      const int E = pick(__ballot_sync(kFull, load == min_load), ws);
      const int hE = __shfl_sync(kFull, __ffs(~live & kAllSlots) - 1, E);
      Tri<F> xnew = x;
      if (P == 0) xnew.a = v; else if (P == 1) xnew.b = v; else xnew.c = v;
      if (lane == L1) {
        t.set(s1, P, u);
        if (fused_cfg >= 0) t.set(s1, fe, nxe);
      }
      if (fused_cfg >= 0 && lane == L2) t.set(s2, ff, nyf);
      if (lane == E) { t.put_term(hE, xnew); live |= 1u << hE; }
      ++rank;
      ++cnt.plus;
      if (fused_cfg >= 0 || !true_split) {
        wL0 = E; wS0 = hE;
        if (fused_cfg >= 0) { wL1 = L2; wS1 = s2; }
        touch(L1, s1);
        touch(E, wS0);
        if (fused_cfg >= 0) touch(L2, wS1);
        wL0 = wL1 = -1;
      }
      return true;
    }
    return false;
    }
  };
  auto do_plus = [&]() -> bool {
    if constexpr (kZT) {
      if ((split_plus || true_split) && ((xs(ws) & 1u) == 0)) {
        if (do_split()) return true;
      }
    }
    if (rank + 1 > best + slack) return false;
    const int nl = __popc(live);
    const uint32_t has_empty = __ballot_sync(kFull, nl < S);
    const uint32_t nonempty = __ballot_sync(kFull, nl > 0);
    if (!has_empty || !nonempty) return false;
    for (int tries = 0; tries < 8; ++tries) {
      // two live terms (only occupied slots are sampled)
      const int L1 = pick(nonempty, ws);
      const uint32_t m1 = __shfl_sync(kFull, live, L1);
      const int s1 = kCompact ? static_cast<int>(below(ws, __popc(m1))) : nth_bit(m1, static_cast<int>(below(ws, __popc(m1))));
      Tri<F> x = bcast_term<F>(t, s1, L1);
      int L2, s2;
      // v18: cnt.resets is zeroed per launch and rarely odd, so kAdaptiveOverlap was dead (~100% greedy).
      // Now 25% of walks (walk_id % 4 == 0) always run unbiased random do_plus(); the other 75% alternate
      // between kOverlapPlus and random every 16 pluses.
      if (overlap_plus && (!adapt_ov || (((walk_id & 3) != 0) && (((cnt.plus >> 4) & 1u) == 0)))) {
#ifdef FMM_LEAN_LANE
        const int my_ks = nl ? static_cast<int>((static_cast<unsigned long long>(xs32(ls32)) * nl) >> 32) : 0;
#else
        const int my_ks = nl ? static_cast<int>(below(ls, nl)) : 0;
#endif
        const int my_s = nl ? (kCompact ? my_ks : nth_bit(live, my_ks)) : 0;
        int sc = 1 << 20;
        if (nl && !(lane == L1 && my_s == s1)) {
          const Tri<F> cy = t.term(my_s);
          if constexpr (kZT) {
            if (!zeq(x.a, cy.a) && !zeq(x.b, cy.b) && !zeq(x.c, cy.c)) {
              const int da = zdist<kF3>(x.a, cy.a);
              const int db = zdist<kF3>(x.b, cy.b);
              const int dc = zdist<kF3>(x.c, cy.c);
              if (da < 999 && db < 999 && dc < 999) {
                if (min_mode_ov) {
                  const int mn = da < db ? (da < dc ? da : dc) : (db < dc ? db : dc);
                  sc = (mn << 6) + da + db + dc;
                } else {
                  sc = da + db + dc;
                }
              }
            }
          } else {
            if (x.a != cy.a && x.b != cy.b && x.c != cy.c) {
              const int da = f2dist(x.a, cy.a), db = f2dist(x.b, cy.b), dc = f2dist(x.c, cy.c);
              if (min_mode_ov) {
                const int mn = da < db ? (da < dc ? da : dc) : (db < dc ? db : dc);
                sc = (mn << 6) + da + db + dc;
              } else {
                sc = da + db + dc;
              }
            }
          }
        }
        const int min_sc = __reduce_min_sync(kFull, sc);
        if (min_sc >= (1 << 20)) continue;
        L2 = pick(__ballot_sync(kFull, sc == min_sc), ws);
        s2 = __shfl_sync(kFull, my_s, L2);
      } else {
        L2 = pick(nonempty, ws);
        const uint32_t m2 = __shfl_sync(kFull, live, L2);
        s2 = kCompact ? static_cast<int>(below(ws, __popc(m2))) : nth_bit(m2, static_cast<int>(below(ws, __popc(m2))));
        if (L1 == L2 && s1 == s2) continue;
      }
      Tri<F> y = bcast_term<F>(t, s2, L2);
      // Randomize x <-> y roles and mode permutation parity (all 6 permutations of {0,1,2}) so
      // do_plus() has zero chiral bias between modes (fixes even-only (P, P+1, P+2) asymmetry).
      const uint32_t sym_r = xs(ws);
      int pL1 = L1, pS1 = s1, pL2 = L2, pS2 = s2;
      if ((sym_r & 1u) != 0) {
        const Tri<F> tmp = x; x = y; y = tmp;
        const int tL = pL1, tS = pS1; pL1 = pL2; pS1 = pS2; pL2 = tL; pS2 = tS;
      }
      int P = static_cast<int>(below(ws, 3));
      const bool odd_perm = ((sym_r >> 1) & 1u) != 0;
      int Q = odd_perm ? (P + 2) % 3 : (P + 1) % 3;
      int R = odd_perm ? (P + 1) % 3 : (P + 2) % 3;
      Tri<F> mid, ynew;
      F xP = zero_f<F>();
      if constexpr (kZT) {
        if (zeq(x.a, y.a) || zeq(x.b, y.b) || zeq(x.c, y.c)) continue;
        const uint32_t r = xs(ws);
        if constexpr (std::is_same<F, F5V>::value) {
          // v25 full projective F5 plus-move: scale y by (aP, aQ, aR) in (F5*)^3 with aP*aQ*aR = 1 mod 5.
          int aP = f5unit(r), aQ = f5unit(r >> 2);
          if (sparse_plus) {
            int best_w = 1 << 20;
            const int p0 = P, s0 = static_cast<int>(r & 15u), o0 = odd_perm ? 1 : 0;
#pragma unroll 1
            for (int k = 0; k < 96; ++k) {
              const int o = o0 ^ (k >= 48 ? 1 : 0);
              const int k48 = k >= 48 ? (k - 48) : k;
              const int pc = (p0 + (k48 >> 4)) % 3;
              const int qc = o ? (pc + 2) % 3 : (pc + 1) % 3;
              const int rc = o ? (pc + 1) % 3 : (pc + 2) % 3;
              const int sc = (s0 + (k48 & 15)) & 15;
              const int ap = f5unit(sc), aq = f5unit(sc >> 2), ar = zinv(ap * aq);
              const F tyP = zmul(y.get(pc), ap), tyQ = zmul(y.get(qc), aq), tyR = zmul(y.get(rc), ar);
              const F txP = f3add(x.get(pc), zneg(tyP));
              const F tmQ = f3add(x.get(qc), zneg(tyQ));
              const F tyRn = f3add(x.get(rc), tyR);
              const int w = znnz(txP) + znnz(tmQ) + znnz(tyRn) + znnz(x.get(rc)) - znnz(x.get(pc)) + znnz(y.get(pc)) - znnz(y.get(rc));
              if (w < best_w) { best_w = w; P = pc; Q = qc; R = rc; aP = ap; aQ = aq; }
            }
          }
          const int aR = zinv(aP * aQ);
          const F yP = zmul(y.get(P), aP), yQ = zmul(y.get(Q), aQ), yR = zmul(y.get(R), aR);
          xP = f3add(x.get(P), zneg(yP));
          const F mQ = f3add(x.get(Q), zneg(yQ));
          const F yRn = f3add(x.get(R), yR);
          mid = Tri<F>{col3(yP, mQ, x.get(R), P == 0 ? 0 : (Q == 0 ? 1 : 2)),
                       col3(yP, mQ, x.get(R), P == 1 ? 0 : (Q == 1 ? 1 : 2)),
                       col3(yP, mQ, x.get(R), P == 2 ? 0 : (Q == 2 ? 1 : 2))};
          ynew = Tri<F>{col3(yP, yQ, yRn, P == 0 ? 0 : (Q == 0 ? 1 : 2)),
                        col3(yP, yQ, yRn, P == 1 ? 0 : (Q == 1 ? 1 : 2)),
                        col3(yP, yQ, yRn, P == 2 ? 0 : (Q == 2 ? 1 : 2))};
        } else {
        bool nP = (r & 1u) != 0, nQ = ((r >> 1) & 1u) != 0;  // y' flips the signs of modes P, Q (and R if odd)
        if (sparse_plus) {
          int best_w = 1 << 20;
          const int p0 = P, s0 = static_cast<int>(r & 3u), o0 = odd_perm ? 1 : 0;
#pragma unroll 1
          for (int k = 0; k < 24; ++k) {
            const int o = o0 ^ (k >= 12 ? 1 : 0);
            const int k12 = k >= 12 ? (k - 12) : k;
            const int pc = (p0 + (k12 >> 2)) % 3;
            const int qc = o ? (pc + 2) % 3 : (pc + 1) % 3;
            const int rc = o ? (pc + 1) % 3 : (pc + 2) % 3;
            const int sc = (s0 + (k12 & 3)) & 3;
            const bool bp = (sc & 1) != 0, bq = (sc & 2) != 0;
            const F tyP = bp ? zneg(y.get(pc)) : y.get(pc);
            const F tyQ = bq ? zneg(y.get(qc)) : y.get(qc);
            const F tyR = (bp != bq) ? zneg(y.get(rc)) : y.get(rc);
            F txP, tmQ, tyRn;
            if (!sadd<kF3>(x.get(pc), zneg(tyP), txP) || !sadd<kF3>(x.get(qc), zneg(tyQ), tmQ) || !sadd<kF3>(x.get(rc), tyR, tyRn)) continue;
            const int w = znnz(txP) + znnz(tmQ) + znnz(tyRn) + znnz(x.get(rc)) - znnz(x.get(pc)) + znnz(y.get(pc)) - znnz(y.get(rc));
            if (w < best_w) { best_w = w; P = pc; Q = qc; R = rc; nP = bp; nQ = bq; }
          }
          if (best_w == (1 << 20)) continue;
        }
        const F yP = nP ? zneg(y.get(P)) : y.get(P), yQ = nQ ? zneg(y.get(Q)) : y.get(Q);
        const F yR = (nP != nQ) ? zneg(y.get(R)) : y.get(R);
        F mQ, yRn;
        if (!sadd<kF3>(x.get(P), zneg(yP), xP) || !sadd<kF3>(x.get(Q), zneg(yQ), mQ) || !sadd<kF3>(x.get(R), yR, yRn)) continue;
        mid = Tri<F>{col3(yP, mQ, x.get(R), P == 0 ? 0 : (Q == 0 ? 1 : 2)),
                     col3(yP, mQ, x.get(R), P == 1 ? 0 : (Q == 1 ? 1 : 2)),
                     col3(yP, mQ, x.get(R), P == 2 ? 0 : (Q == 2 ? 1 : 2))};
        ynew = Tri<F>{col3(yP, yQ, yRn, P == 0 ? 0 : (Q == 0 ? 1 : 2)),
                      col3(yP, yQ, yRn, P == 1 ? 0 : (Q == 1 ? 1 : 2)),
                      col3(yP, yQ, yRn, P == 2 ? 0 : (Q == 2 ? 1 : 2))};
        }
      } else {
        if (x.a == y.a || x.b == y.b || x.c == y.c) continue;
        // mid[P] = y[P], mid[Q] = x[Q]+y[Q], mid[R] = x[R]
        auto midc = [&](int c) { return c == P ? y.get(c) : (c == Q ? (x.get(c) ^ y.get(c)) : x.get(c)); };
        mid = Tri<F>{midc(0), midc(1), midc(2)};
      }
      // Destination: an empty slot in a least-loaded lane, avoiding pL1 and pL2 when possible
      // (terms in the same lane never meet in a probe, and mid shares factors with x and y).
      uint32_t cand = has_empty & ~((1u << pL1) | (1u << pL2));
      if (!cand) cand = has_empty;
      const int load = ((cand >> lane) & 1u) ? nl : 99;
      const int min_load = __reduce_min_sync(kFull, load);
      const int E = pick(__ballot_sync(kFull, load == min_load), ws);
      const int hE = __shfl_sync(kFull, __ffs(~live & kAllSlots) - 1, E);
      if constexpr (kZT) {
        if (lane == pL1) t.set(pS1, P, xP);  // x[P] -= y'[P]
        if (lane == pL2) t.put_term(pS2, ynew);
      } else {
        if (lane == pL1) t.xr(pS1, P, y.get(P));  // x[P] += y[P]
        if (lane == pL2) t.xr(pS2, R, x.get(R));  // y[R] += x[R]
      }
      if (lane == E) { t.put_term(hE, mid); live |= 1u << hE; }
      ++rank;
      ++cnt.plus;
      wL0 = pL2; wS0 = pS2; wL1 = E; wS1 = hE;
      touch(pL1, pS1);
      touch(pL2, wS0);
      touch(E, wS1);
      wL0 = wL1 = -1;
      return true;
    }
    if constexpr (kZT) {
      if (split_plus || true_split) return do_split();
    }
    return false;
  };

  const bool check_found = target > 0;
  const bool cyclic = (p.flags & kCyclic) != 0;
  const bool shuffle = (p.flags & kShuffle) != 0;
  const bool burst_plus = (p.flags & kBurstPlus) != 0;
  const bool auto_probe = (p.flags & kAutoProbe) != 0;
  const bool sparse_lam = (p.flags & kSparseLam) != 0;
  const bool anneal_lam = (p.flags & kAnnealLam) != 0;
  const bool dual_orient = (p.flags & kDualOrient) != 0;
  const bool big_burst = (p.flags & kBigBurst) != 0;
  const bool anchor_drift = (p.flags & kAnchorDrift) != 0;
  uint32_t eff_probes = p.probes;
  uint32_t win_misses = 0;
  for (unsigned long long step = 0; step < steps; ++step) {
    const int step_rank0 = rank;
    if (check_found && (step & 255u) == 0) {
      // one lane reads, the warp agrees (all lanes must leave together before collectives)
      int f = 0;
      if (lane == 0) f = *reinterpret_cast<volatile int*>(st.found);
      if (__shfl_sync(kFull, f, 0)) break;
    }
    constexpr uint32_t kShufMask = (S >= 6) ? 127u : 1023u;
    if (shuffle && (step & kShufMask) == kShufMask) {
      const uint32_t r = xs(ws);
      const int m = 1 + static_cast<int>(((r >> 16) * 31u) >> 16);
      if constexpr (kCompact) {
        const int nl = __popc(live);
        const int nlp = __shfl_xor_sync(kFull, nl, m);
        const int mn = nl < nlp ? nl : nlp;
        const int ss = mn > 0 ? static_cast<int>((static_cast<unsigned long long>(r & 0xffffu) * mn) >> 16) : 0;
        const Tri<F> v = mn > 0 ? t.term(ss) : Tri<F>{zero_f<F>(), zero_f<F>(), zero_f<F>()};
        const Tri<F> u{shfl_xor_f(kFull, v.a, m), shfl_xor_f(kFull, v.b, m), shfl_xor_f(kFull, v.c, m)};
        if (mn > 0) t.put_term(ss, u);
      } else {
        const int ss = static_cast<int>((static_cast<unsigned long long>(r & 0xffffu) * S) >> 16);
        const Tri<F> v = t.term(ss);
        const Tri<F> u{shfl_xor_f(kFull, v.a, m), shfl_xor_f(kFull, v.b, m), shfl_xor_f(kFull, v.c, m)};
        t.put_term(ss, u);
        live = (live & ~(1u << ss)) | (static_cast<uint32_t>(any_nz(u.a, u.b, u.c)) << ss);
      }
    }
    bool flipped = false;
    int dc = cyclic ? static_cast<int>(below(ws, 3)) : 0;
    for (uint32_t k = 0; k < eff_probes; ++k) {
      if (cyclic && k) dc = dc == 2 ? 0 : dc + 1;
      const int d = cyclic ? dc : static_cast<int>(below(ws, 3));
      const int nl = __popc(live);
#ifdef FMM_LEAN_LANE
      const int ks = static_cast<int>((static_cast<unsigned long long>(xs32(ls32)) * nl) >> 32);
      const int s = nl ? (kCompact ? ks : nth_bit(live, ks)) : 0;
#else
      const int ks = static_cast<int>(below(ls, nl));
      const int s = nl ? (kCompact ? ks : nth_bit(live, ks)) : 0;
#endif
      F v = nl ? t.get(s, d) : zero_f<F>();
      int sg = 1;
      if constexpr (kZT) v = zcanon(v, sg);  // match u and -u
      // every member of a match class with v != 0 has the same non-zero v: no zero filter needed
#ifdef FMM_SPEC_RNG
      // Draw x's random number before the match so the draw overlaps the MATCH latency (one draw
      // per probe, also on a miss; changes the walk).
      const uint32_t rpre = xs(ws);
#endif
      const uint32_t m = match_f(kFull, v);
      const uint32_t cand = __ballot_sync(kFull, !is_zero(v) && (m & (m - 1)) != 0);
      if (!cand) continue;
#if defined(FMM_SPEC_RNG) && !defined(FMM_LEAN_WARP)
      const int x = nth_bit(cand, static_cast<int>((static_cast<unsigned long long>(rpre) * __popc(cand)) >> 32));
#elif defined(FMM_LEAN_WARP)
      const uint32_t rr = xs(ws);  // bits 0-15: x, bit 16: orientation, bits 17-31: y
      const int x = nth_bit(cand, static_cast<int>(((rr & 0xffffu) * static_cast<uint32_t>(__popc(cand))) >> 16));
#else
      const int x = pick(cand, ws);
#endif
      if constexpr (kUseGroups) {
        const int before = rank;
        if (group_reduce(__shfl_sync(kFull, m, x), s, d, sg)) {
          if (rank < before) since = 0;
          flipped = true;
          break;
        }
      }
      const uint32_t mx = __shfl_sync(kFull, m, x) & ~(1u << x);
      // pair fast path: a match class of two (the common case) needs no random choice
#ifdef FMM_LEAN_WARP
      const int y = (mx & (mx - 1)) == 0 ? __ffs(mx) - 1
                                         : nth_bit(mx, static_cast<int>(((rr >> 17) * static_cast<uint32_t>(__popc(mx))) >> 15));
#else
      const int y = (mx & (mx - 1)) == 0 ? __ffs(mx) - 1 : pick(mx, ws);
#endif
      const int sx = __shfl_sync(kFull, s, x), sy = __shfl_sync(kFull, s, y);
#ifdef FMM_LEAN_WARP
      const int o = static_cast<int>((rr >> 16) & 1u);
#else
      const int o = static_cast<int>(xs(ws) & 1u);
#endif
      int e = (d + 1 + o) % 3, f = (d + 2 - o) % 3;
      if constexpr (kZT) {
        // canon = sg * u, so u_x = (sg_y / sg_x) u_y and the flip x[e] += lam * (sg_x / sg_y) * y[e] keeps
        // the sum (v19.1; for +-1 rings zinv is the identity and this is the old sg_x * sg_y).
        const int sigma = __shfl_sync(kFull, sg, x) * zinv(__shfl_sync(kFull, sg, y));
#ifdef FMM_ZT_FAST
        // One shuffle per orientation: x receives y[e], y receives x[f]. With kDualOrient (16384),
        // also evaluate the swapped orientation (f,e) to rescue single-orientation ZT overflows
        // and select the strictly sparser (or tempered) orientation when both are valid.
        const bool is_x = lane == x, is_y = lane == y;
        const F me = t.get(s, e), mf = t.get(s, f), md = t.get(s, d);
        const uint32_t rl = xs(ws);
        int lam = (rl & 1u) ? 1 : -1;
        if constexpr (std::is_same<F, F5V>::value) {
          if (rl & 2u) lam *= 2;  // v19.1: F5 flips use lam in {+-1, +-2}
        }
        const uint32_t both = (1u << x) | (1u << y);
        F best_nv = zero_f<F>(), best_got = zero_f<F>();
        int best_oi = -1, best_d = 1 << 20;
        // v25: in F3/F5 (sadd always succeeds), skip the unused second orientation at rank == best
        // when anneal_lam && !sparse_lam (pure unbiased diffusion at rank == best).
        const bool opt_mode = !anneal_lam ? sparse_lam : (rank > best || sparse_lam);
        const bool want_sparse = !anneal_lam ? sparse_lam : (rank > best);
        const int n_orients = (dual_orient && (!kF3 || !anneal_lam || sparse_lam || rank > best)) ? 2 : 1;
#pragma unroll 1
        for (int oi = 0; oi < n_orients; ++oi) {
          const F a_x = oi ? mf : me, a_y = oi ? me : mf;
          const F g = shfl_f(kFull, (is_x ^ (oi != 0)) ? mf : me, is_x ? y : x);
          F cand_nv = zero_f<F>();
          if constexpr (std::is_same<F, F5V>::value) {
            if (opt_mode) {
              // v25: evaluate all 4 nonzero F5 scalars {+lam, -lam, +2*lam, -2*lam} with zero extra shuffles.
              int best_sc_w = want_sparse ? (1 << 20) : -(1 << 20);
              const int lams[4] = {lam, -lam, 2 * lam, -2 * lam};
#pragma unroll
              for (int li = 0; li < 4; ++li) {
                const int lv = lams[li];
                F cl = zero_f<F>();
                if (is_x) cl = f3add(a_x, zmul(g, sigma * lv));
                else if (is_y) cl = f3add(a_y, zmul(g, -lv));
                const int w_me = (is_x || is_y) ? znnz(cl) : 0;
                const int w_tot = __shfl_sync(kFull, w_me, x) + __shfl_sync(kFull, w_me, y);
                if (want_sparse ? (w_tot < best_sc_w) : (w_tot > best_sc_w)) {
                  best_sc_w = w_tot;
                  cand_nv = cl;
                }
              }
            } else {
              if (is_x) cand_nv = f3add(a_x, zmul(g, sigma * lam));
              else if (is_y) cand_nv = f3add(a_y, zmul(g, -lam));
            }
          } else {
          F c0 = zero_f<F>(), c1 = zero_f<F>();
          bool o0 = false, o1 = false;
          if (is_x) {  // x[e] += lam*sigma*y[e]
            o0 = sadd<kF3>(a_x, zmul(g, sigma * lam), c0);
            o1 = sadd<kF3>(a_x, zmul(g, -sigma * lam), c1);
          } else if (is_y) {  // y[f] -= lam*x[f]
            o0 = sadd<kF3>(a_y, zmul(g, -lam), c0);
            o1 = sadd<kF3>(a_y, zmul(g, lam), c1);
          }
          const bool ok0 = (__ballot_sync(kFull, o0) & both) == both;
          const bool ok1 = (__ballot_sync(kFull, o1) & both) == both;
          if (!ok0 && !ok1) continue;
          bool use1 = !ok0;
          if constexpr (kF3) {
            if ((sparse_lam || anneal_lam) && ok0 && ok1) {
              const int d_me = (is_x || is_y) ? (znnz(c1) - znnz(c0)) : 0;
              const int diff = __shfl_sync(kFull, d_me, x) + __shfl_sync(kFull, d_me, y);
              if (!anneal_lam) {
                if (diff < 0) use1 = true;
              } else if (rank > best) {
                if (diff < 0) use1 = true;
              } else if (sparse_lam) {
                if (diff > 0) use1 = true;
              }
            }
          }
          cand_nv = use1 ? c1 : c0;
          }
          if (n_orients == 1) {
            best_oi = 0; best_nv = cand_nv; best_got = g;
            break;
          }
          const int dm = is_x ? (znnz(cand_nv) - znnz(a_x)) : (is_y ? (znnz(cand_nv) - znnz(a_y)) : 0);
          const int dd = __shfl_sync(kFull, dm, x) + __shfl_sync(kFull, dm, y);
          bool take = best_oi < 0;
          if (!take) {
            if (!anneal_lam) take = dd < best_d;
            else if (rank > best) take = dd < best_d;
            else if (sparse_lam) take = dd > best_d;
          }
          if (take) { best_oi = oi; best_d = dd; best_nv = cand_nv; best_got = g; }
        }
        if (best_oi < 0) continue;  // not ternary for either orientation/lambda: probe again
        if (best_oi == 1) { const int tmp = e; e = f; f = tmp; }
        const F nv = best_nv, got = best_got;
        if (is_x) t.set(s, e, nv);
        if (is_y) t.set(s, f, nv);
        ++cnt.flips;
        const int before = rank;
        // Fast path. Before the move no pair was mergeable. x changed only in mode e, y only in f;
        // a pair (x, u) can become mergeable only if u agrees (up to sign) with x in two of the
        // modes d, e (new), f, and likewise for y with d, e, f (new). (x, y) themselves agree only
        // in d (two agreements would force a zero or a coefficient of size 2). Without a hit and
        // without a zero factor, both settles would do nothing.
        const F qx = shfl_f(kFull, nv, x), qy = shfl_f(kFull, nv, y);
        const F xd = shfl_f(kFull, md, x);  // y[d] = +-x[d]: one agreement test serves both
        const F xf = shfl_f(kFull, got, y), ye = shfl_f(kFull, got, x);
        bool hit = false;
#pragma unroll
        for (int i = 0; i < S; ++i) {
#ifdef FMM_SKIP_EMPTY
          if (kSm && !((live >> i) & 1u)) continue;
#endif
          const bool self = (is_x || is_y) && i == s;
          const F td = t.col(i, d), te = t.col(i, e), tf = t.col(i, f);
          const int ad = zeq(td, xd) != 0;
          const int ax = ad + (zeq(te, qx) != 0) + (zeq(tf, xf) != 0);
          const int ay = ad + (zeq(te, ye) != 0) + (zeq(tf, qy) != 0);
          hit |= !self && !is_zero(td) && (ax >= 2 || ay >= 2);
        }
        if (is_zero(qx) || is_zero(qy) || __ballot_sync(kFull, hit)) {
          wL0 = y; wS0 = sy;
          settle(x, sx);
          settle(y, wS0);
          wL0 = -1;
        }
#else
        const Tri<F> tx = bcast_term<F>(t, sx, x), ty = bcast_term<F>(t, sy, y);
        const uint32_t rlam = xs(ws);
        int lam = (rlam & 1u) ? 1 : -1;
        if constexpr (std::is_same<F, F5V>::value) {
          if (rlam & 2u) lam *= 2;  // v19.1: F5 flips use lam in {+-1, +-2} (other rings: same draw, bit-identical)
        }
        bool ok = false;
        F nxe = zero_f<F>(), nyf = zero_f<F>();
        for (int tl = 0; tl < 2 && !ok; ++tl, lam = -lam) {
          // x[e] += lam*sigma*y[e];  y[f] -= lam*x[f]
          ok = sadd<kF3>(tx.get(e), zmul(ty.get(e), sigma * lam), nxe) &&
               sadd<kF3>(ty.get(f), zmul(tx.get(f), -lam), nyf);
        }
        if (!ok) continue;  // not ternary for either lambda: probe again
        if (lane == x) t.set(s, e, nxe);
        if (lane == y) t.set(s, f, nyf);
        ++cnt.flips;
        const int before = rank;
        wL0 = y; wS0 = sy;
        settle(x, sx);
        settle(y, wS0);
        wL0 = -1;
#endif
        if (rank < before) since = 0;
        else ++since;
        flipped = true;
        break;
      } else {
      // One shuffle serves both sides: x needs y[e], y needs x[f].
      const bool is_x = lane == x;
      const F got = shfl_f(kFull, t.get(s, is_x ? f : e), is_x ? y : x);
      if (is_x) t.xr(s, e, got);
      if (lane == y) t.xr(s, f, got);
      ++cnt.flips;
      const int before = rank;
      if constexpr (kFullSettle) {
        // Fast path. Before the move no two terms agreed in two modes; x changed only in mode e
        // and y only in mode f, so a new reducible pair needs a term equal to x in mode e or to
        // y in mode f. Without such a hit (and with no zero factor) settle would do nothing.
        const F nv = t.get(s, is_x ? e : f);
        const F qx = shfl_f(kFull, nv, x), qy = shfl_f(kFull, nv, y);
#ifdef FMM_F2_EXACT
        // Exact test: a pair (x, u) is reducible only if u agrees with x in two modes; y[d] = x[d],
        // x[f] and y[e] are unchanged (y received x[f], x received y[e]). (x, y) agree only in d.
        const F xd = shfl_f(kFull, t.get(s, d), x);
        const F xf = shfl_f(kFull, got, y), ye = shfl_f(kFull, got, x);
#endif
        bool hit = false;
#pragma unroll
        for (int i = 0; i < S; ++i) {
#ifdef FMM_SKIP_EMPTY
          if (kSm && !((live >> i) & 1u)) continue;  // empty slot: te = tf = 0 never equals qx, qy != 0
#endif
          const bool self = (is_x && i == s) || (lane == y && i == s);
          // select columns without a runtime index (keeps t in registers)
          const F te = t.col(i, e);
          const F tf = t.col(i, f);
#ifdef FMM_F2_EXACT
          const F td = t.col(i, d);
          const int ad = td == xd;
          hit |= !self && (ad + int(te == qx) + int(tf == xf) >= 2 || ad + int(te == ye) + int(tf == qy) >= 2);
#else
          hit |= !self && (te == qx || tf == qy);
#endif
        }
        if (qx == 0 || qy == 0 || __ballot_sync(kFull, hit)) {
          wL0 = y; wS0 = sy;
          settle(x, sx);
          settle(y, wS0);
          wL0 = -1;
        }
      } else {
        touch(x, sx);
        touch(y, sy);
      }
      if (rank < before) since = 0;
      else ++since;
      flipped = true;
      break;
      }  // F2
    }
    if (!flipped) {
      ++cnt.misses;
      ++win_misses;
      ++since;
      if (p.plus_denom && below(ws, p.plus_denom) == 0) {
        if (anchor_drift && rank == best) save_best();
        do_plus();
      }
    }
    if (auto_probe && (step & 511u) == 511u) {
      if (win_misses == 0 && eff_probes > 2u) --eff_probes;
      else if (win_misses >= 4u && eff_probes < 32u) ++eff_probes;
      win_misses = 0;
    }
    if (p.plateau && since >= p.plateau) {
      since = 0;
      if (rank + 1 > best + slack) {
        reload();
      } else {
        if (anchor_drift && rank == best) save_best();
        const int burst = (big_burst && rank == best)
                              ? (2 + static_cast<int>(below(ws, 7)))
                              : ((burst_plus && rank == best) ? (1 + static_cast<int>(below(ws, 4))) : 1);
        bool ok = false;
        for (int b = 0; b < burst && rank + 1 <= best + slack; ++b) {
          if (do_plus()) ok = true;
          else break;
        }
        if (!ok) reload();
      }
    }
    if (rank < best) improve();  // reductions can also happen inside a plus transition
    else if (anchor_drift && rank == best && step_rank0 > best) save_best();
    if (best <= target) break;
  }

  if constexpr (!kGlobalTerms<F>) {
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int c = 0; c < 3; ++c) st.terms[base + (s * 3 + c) * 32 + lane] = t.at(s, c);
  }
#ifdef FMM_LEAN_LANE
  ls = (ls & 0xFFFFFFFF00000000ULL) | ls32;
#endif
  st.lane_rng[w * 32 + lane] = ls;
  if (lane == 0) {
    st.warp_rng[w] = ws;
    st.rank[w] = rank;
    st.best_rank[w] = best;
    st.since[w] = since;
    Counters c = st.counters[w];
    c.flips += cnt.flips;
    c.misses += cnt.misses;
    c.plus += cnt.plus;
    c.resets += cnt.resets;
    c.reductions += cnt.reductions;
    c.groups += cnt.groups;
    st.counters[w] = c;
  }
}

// Elite pool support: walk pairs[i].x becomes a copy of walk pairs[i].y's best scheme
// (current and best state, rank, plateau counter reset). Destinations and sources are disjoint.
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
    st.since[dst] = 0;
  }
}

// ---------------------------------------------------------------------------------------------
// Host side (C ABI for Rust).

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

struct Handle {
  FgParams p;
  int S;
  size_t cells;  // walks * S * 3 * 32
  void* terms;
  void* best_terms;
  int *rank, *best_rank, *found;
  unsigned long long *since, *lane_rng, *warp_rng;
  Counters* counters;
  // occupancy of the kernel actually launched (filled on the first launch)
  mutable int regs, blocks_per_sm, sms, smem_per_block;
};

unsigned long long splitmix(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return x ? x : 0x1234567ULL;
}

template <typename F>
DevState<F> dev_state(const Handle* h) {
  return DevState<F>{static_cast<F*>(h->terms), static_cast<F*>(h->best_terms), h->rank, h->best_rank,
                     h->since, h->lane_rng, h->warp_rng, h->counters, h->found};
}

template <typename F, int S, bool A, bool B, bool Z, bool M, bool F3 = false>
void run(const Handle* h, unsigned long long steps) {
  const int threads = 32 * kWarpsPerBlock;
  const int blocks = (h->p.walks + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const size_t sm = (M && !kGlobalTerms<F>) ? size_t(kWarpsPerBlock) * S * 3 * 32 * sizeof(F) : 0;
  if constexpr (M && !kGlobalTerms<F>) {
    cudaFuncSetAttribute(walk_kernel<F, S, A, B, Z, M, F3>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm));
    cudaFuncSetAttribute(walk_kernel<F, S, A, B, Z, M, F3>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
  }
  if (!h->regs) {
    cudaFuncAttributes a{};
    cudaFuncGetAttributes(&a, walk_kernel<F, S, A, B, Z, M, F3>);
    int b = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, walk_kernel<F, S, A, B, Z, M, F3>, threads, sm);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    h->regs = a.numRegs;
    h->blocks_per_sm = b;
    h->sms = sms;
    h->smem_per_block = static_cast<int>(sm);
  }
  walk_kernel<F, S, A, B, Z, M, F3><<<blocks, threads, sm>>>(h->p, dev_state<F>(h), steps);
}

template <typename F, int S>
void launch(const Handle* h, unsigned long long steps) {
  const uint32_t f = h->p.flags;
  if (f & kSmem) {
    switch (f & 3u) {
      case kSettle: return run<F, S, true, false, false, true>(h, steps);
      case kGroupReduce: return run<F, S, false, true, false, true>(h, steps);
      case kSettle | kGroupReduce: return run<F, S, true, true, false, true>(h, steps);
      default: return run<F, S, false, false, false, true>(h, steps);
    }
  }
  switch (f & 3u) {
    case kSettle: return run<F, S, true, false, false, false>(h, steps);
    case kGroupReduce: return run<F, S, false, true, false, false>(h, steps);
    case kSettle | kGroupReduce: return run<F, S, true, true, false, false>(h, steps);
    default: return run<F, S, false, false, false, false>(h, steps);
  }
}

#define FMM_SLOTS_U32(X) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8)
#define FMM_SLOTS_U64(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17)
#define FMM_SLOTS_S64(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14)
// F5V is 32 bytes: 4 warps x S x 3 x 32 x 32 B = 12 KiB x S of shared memory per block (S <= 8).
#define FMM_SLOTS_F5(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8)

template <int S>
void launch_zt(const Handle* h, unsigned long long steps) {
  if (h->p.flags & kSmem) {
    if (h->p.flags & kGroupReduce) return run<uint64_t, S, true, true, true, true, false>(h, steps);
    return run<uint64_t, S, true, false, true, true, false>(h, steps);
  }
  run<uint64_t, S, true, false, true, false, false>(h, steps);
}

template <int S>
void launch_f3(const Handle* h, unsigned long long steps) {
  if (h->p.flags & kSmem) {
    if (h->p.flags & kGroupReduce) return run<uint64_t, S, true, true, true, true, true>(h, steps);
    return run<uint64_t, S, true, false, true, true, true>(h, steps);
  }
  run<uint64_t, S, true, false, true, false, true>(h, steps);
}

// F5 (ring 3, v23): F5V words, shared memory, full settle, optional group reductions (bit 1).
template <int S>
void launch_f5(const Handle* h, unsigned long long steps) {
  if (h->p.flags & kGroupReduce) return run<F5V, S, true, true, true, true, true>(h, steps);
  run<F5V, S, true, false, true, true, true>(h, steps);
}

template <int S>
void launch_zt_wide(const Handle* h, unsigned long long steps) {
  if (h->p.flags & kGroupReduce) return run<S64, S, true, true, true, true, false>(h, steps);
  run<S64, S, true, false, true, true, false>(h, steps);
}

template <int S>
void launch_f3_wide(const Handle* h, unsigned long long steps) {
  if (h->p.flags & kGroupReduce) return run<S64, S, true, true, true, true, true>(h, steps);
  run<S64, S, true, false, true, true, true>(h, steps);
}

constexpr int kSlots128 = 32;

template <bool kF3>
void launch_signed128(const Handle* h, unsigned long long steps) {
  if (h->p.flags & kGroupReduce) return run<S128, kSlots128, true, true, true, true, kF3>(h, steps);
  run<S128, kSlots128, true, false, true, true, kF3>(h, steps);
}

void launch128(const Handle* h, unsigned long long steps) {
  if (h->p.ring == 1) return launch_signed128<false>(h, steps);
  if (h->p.ring == 2) return launch_signed128<true>(h, steps);
  switch (h->p.flags & (kSettle | kGroupReduce)) {
    case kSettle: return run<U128, kSlots128, true, false, false, true>(h, steps);
    case kGroupReduce: return run<U128, kSlots128, false, true, false, true>(h, steps);
    case kSettle | kGroupReduce: return run<U128, kSlots128, true, true, false, true>(h, steps);
    default: return run<U128, kSlots128, false, false, false, true>(h, steps);
  }
}

bool dispatch(const Handle* h, unsigned long long steps) {
  if (h->p.wide == 2) {
    launch128(h, steps);
    return true;
  }
  if (h->p.ring == 3) {
    switch (h->S) {
#define CASE(n) case n: launch_f5<n>(h, steps); return true;
      FMM_SLOTS_F5(CASE)
#undef CASE
    }
    return false;
  }
  if (h->p.ring == 1) {
    if (h->p.wide) {
      switch (h->S) {
#define CASE(n) case n: launch_zt_wide<n>(h, steps); return true;
        FMM_SLOTS_S64(CASE)
#undef CASE
      }
      return false;
    }
    switch (h->S) {
#define CASE(n) case n: launch_zt<n>(h, steps); return true;
      FMM_SLOTS_U32(CASE)
#undef CASE
    }
    return false;
  }
  if (h->p.ring == 2) {
    if (h->p.wide) {
      switch (h->S) {
#define CASE(n) case n: launch_f3_wide<n>(h, steps); return true;
        FMM_SLOTS_S64(CASE)
#undef CASE
      }
      return false;
    }
    switch (h->S) {
#define CASE(n) case n: launch_f3<n>(h, steps); return true;
      FMM_SLOTS_U32(CASE)
#undef CASE
    }
    return false;
  }
  if (!h->p.wide) {
    switch (h->S) {
#define CASE(n) case n: launch<uint32_t, n>(h, steps); return true;
      FMM_SLOTS_U32(CASE)
#undef CASE
    }
  } else {
    switch (h->S) {
#define CASE(n) case n: launch<uint64_t, n>(h, steps); return true;
      FMM_SLOTS_U64(CASE)
#undef CASE
    }
  }
  return false;
}

int max_slots(const FgParams& p) { return p.ring == 3 ? 8 : (p.wide ? (p.ring ? 14 : 17) : 8); }
size_t word_bytes(const FgParams& p) {
  if (p.wide == 2) return p.ring == 0 ? sizeof(U128) : sizeof(S128);
  if (p.ring == 3) return 32;
  return (p.wide && p.ring) ? 16 : ((p.wide || p.ring) ? 8 : 4);
}

}  // namespace

extern "C" {

const char* fg_last_error() { return g_err; }

// Smallest supported slot count with 32*S >= need, or -1.
int fg_slots_for(const FgParams& p, uint32_t need) {
  if (p.wide == 2) return need <= 32 * kSlots128 ? kSlots128 : -1;
  for (int s = (p.wide || p.ring == 3) ? 2 : 1; s <= max_slots(p); ++s)
    if (32u * s >= need) return s;
  return -1;
}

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
  // Sleep instead of spinning while waiting for kernels: the host CPU is shared.
  cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  cudaGetLastError();  // the flag cannot be changed once a context exists; not fatal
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
  CK(cudaMalloc(&h->found, sizeof(int)));
  CK(cudaMalloc(&h->since, W * 8));
  CK(cudaMalloc(&h->lane_rng, W * 32 * 8));
  CK(cudaMalloc(&h->warp_rng, W * 8));
  CK(cudaMalloc(&h->counters, W * sizeof(Counters)));

  // term i -> lane i % 32, slot i / 32 (round-robin across n_starts initial schemes)
  unsigned char* host = new unsigned char[h->cells * word]();
  for (size_t w = 0; w < W; ++w) {
    const uint32_t si = static_cast<uint32_t>(w % n_starts);
    const uint32_t sr = start_ranks[si];
    const uint64_t* start = starts + start_offsets[si];
    for (uint32_t i = 0; i < sr; ++i)
      for (int c = 0; c < 3; ++c) {
        const size_t lane = i % 32, slot = i / 32;
        const size_t idx = w * S * 3 * 32 + (slot * 3 + c) * 32 + lane;
        if (h->p.wide == 2) {
          std::memcpy(host + idx * word, start + (word / 8) * (3 * i + c), word);
        } else if (word == 32) {
          const uint64_t* q = start + 4 * (3 * i + c);
          reinterpret_cast<F5V*>(host)[idx] = F5V{q[0], q[1], q[2], q[3]};
        } else if (word == 16) {
          reinterpret_cast<S64*>(host)[idx] = S64{start[2 * (3 * i + c)], start[2 * (3 * i + c) + 1]};
        } else if (word == 8) {
          reinterpret_cast<uint64_t*>(host)[idx] = start[3 * i + c];
        } else {
          reinterpret_cast<uint32_t*>(host)[idx] = static_cast<uint32_t>(start[3 * i + c]);
        }
      }
  }
  CK(cudaMemcpy(h->terms, host, h->cells * word, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->best_terms, host, h->cells * word, cudaMemcpyHostToDevice));
  delete[] host;

  int* ranks = new int[W];
  unsigned long long* lr = new unsigned long long[W * 32];
  unsigned long long* wr = new unsigned long long[W];
  for (size_t w = 0; w < W; ++w) {
    ranks[w] = static_cast<int>(start_ranks[w % n_starts]);
    wr[w] = splitmix(h->p.seed * 0x100000001B3ULL ^ (w << 1) ^ 1);
    for (int l = 0; l < 32; ++l) lr[w * 32 + l] = splitmix(h->p.seed ^ splitmix(w * 32 + l + 0x51ED));
  }
  CK(cudaMemcpy(h->rank, ranks, W * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->best_rank, ranks, W * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->lane_rng, lr, W * 32 * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h->warp_rng, wr, W * 8, cudaMemcpyHostToDevice));
  delete[] ranks;
  delete[] lr;
  delete[] wr;
  CK(cudaMemset(h->since, 0, W * 8));
  CK(cudaMemset(h->counters, 0, W * sizeof(Counters)));
  CK(cudaMemset(h->found, 0, sizeof(int)));
  *out = h;
  return 0;
}

int fg_slots(void* handle) { return static_cast<Handle*>(handle)->S; }

// Build-time macros that change the walk or the slot layout: bit 0 FMM_COMPACT, bit 1 lean warp
// draw, bit 2 lean lane RNG, bit 3 FMM_SPEC_RNG, bit 4 FMM_SPLITMIX.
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

// out[0..5]: registers per thread, resident blocks per SM, warps per block, SM count,
// dynamic shared memory per block (bytes). Zero before the first launch.
void fg_kernel_info(void* handle, int* out) {
  const Handle* h = static_cast<Handle*>(handle);
  out[0] = h->regs;
  out[1] = h->blocks_per_sm;
  out[2] = kWarpsPerBlock;
  out[3] = h->sms;
  out[4] = h->smem_per_block;
}

// One launch of `steps` steps per walk. Returns the minimum best rank over walks, the walk
// holding it, summed counters and the kernel time in ms.
int fg_step(void* handle, unsigned long long steps, int* best_rank, int* best_walk, FgCounters* total,
            float* ms) {
  Handle* h = static_cast<Handle*>(handle);
  if (steps >= (1ULL << 31)) {
    snprintf(g_err, sizeof g_err, "steps per launch must be < 2^31 (32-bit in-kernel counters)");
    return 1;
  }
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreateWithFlags(&b, cudaEventBlockingSync));  // sleep, do not spin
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
  *total = FgCounters{0, 0, 0, 0, 0, 0};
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
  }
  delete[] br;
  delete[] cs;
  return 0;
}

// Copies non-empty terms into 3*cap factors, each using max(1,word/8) ABI u64s.
int fg_get_best(void* handle, int walk, uint64_t* out, uint32_t cap, uint32_t* n) {
  Handle* h = static_cast<Handle*>(handle);
  const size_t S = h->S, word = word_bytes(h->p), per = S * 3 * 32;
  unsigned char* buf = new unsigned char[per * word];
  const unsigned char* src = static_cast<const unsigned char*>(h->best_terms) + walk * per * word;
  CK(cudaMemcpy(buf, src, per * word, cudaMemcpyDeviceToHost));
  uint32_t k = 0;
  for (size_t slot = 0; slot < S; ++slot)
    for (size_t lane = 0; lane < 32; ++lane) {
      if (h->p.wide == 2) {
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
      } else if (word == 32) {
        F5V v[3];
        for (int c = 0; c < 3; ++c) v[c] = reinterpret_cast<F5V*>(buf)[(slot * 3 + c) * 32 + lane];
        bool nz = false;
        for (int c = 0; c < 3; ++c) nz = nz || (v[c].p | v[c].n | v[c].p2 | v[c].n2) != 0;
        if (!nz) continue;
        if (k < cap) {
          for (int c = 0; c < 3; ++c) {
            uint64_t* o = out + 4 * (3 * k + c);
            o[0] = v[c].p; o[1] = v[c].n; o[2] = v[c].p2; o[3] = v[c].n2;
          }
        }
        ++k;
      } else if (word == 16) {
        S64 v[3];
        for (int c = 0; c < 3; ++c) v[c] = reinterpret_cast<S64*>(buf)[(slot * 3 + c) * 32 + lane];
        if ((v[0].p | v[0].n | v[1].p | v[1].n | v[2].p | v[2].n) == 0) continue;
        if (k < cap) {
          for (int c = 0; c < 3; ++c) {
            out[2 * (3 * k + c)] = v[c].p;
            out[2 * (3 * k + c) + 1] = v[c].n;
          }
        }
        ++k;
      } else {
        uint64_t v[3];
        for (int c = 0; c < 3; ++c) {
          const size_t idx = (slot * 3 + c) * 32 + lane;
          v[c] = word == 8 ? reinterpret_cast<uint64_t*>(buf)[idx] : reinterpret_cast<uint32_t*>(buf)[idx];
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

// Raw copy of every walk's state: which = 0 current terms and ranks, 1 best terms and ranks.
// out holds walks * S * 3 * 32 words (4, 8 or 16 bytes, see fg_word_bytes); ranks holds walks ints.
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

// pairs: n (dst, src) walk index pairs, flattened.
int fg_copy_walks(void* handle, const int* pairs, int n) {
  Handle* h = static_cast<Handle*>(handle);
  if (n <= 0) return 0;
  int2* d = nullptr;
  CK(cudaMalloc(&d, n * sizeof(int2)));
  CK(cudaMemcpy(d, pairs, n * sizeof(int2), cudaMemcpyHostToDevice));
  const size_t word = word_bytes(h->p);
  if (h->p.wide == 2 && h->p.ring == 0) copy_walks_kernel<U128><<<n, 128>>>(dev_state<U128>(h), h->S, d, n);
  else if (h->p.wide == 2) copy_walks_kernel<S128><<<n, 128>>>(dev_state<S128>(h), h->S, d, n);
  else if (word == 32) copy_walks_kernel<F5V><<<n, 128>>>(dev_state<F5V>(h), h->S, d, n);
  else if (word == 16) copy_walks_kernel<S64><<<n, 128>>>(dev_state<S64>(h), h->S, d, n);
  else if (word == 8) copy_walks_kernel<uint64_t><<<n, 128>>>(dev_state<uint64_t>(h), h->S, d, n);
  else copy_walks_kernel<uint32_t><<<n, 128>>>(dev_state<uint32_t>(h), h->S, d, n);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaFree(d));
  return 0;
}

void fg_destroy(void* handle) {
  Handle* h = static_cast<Handle*>(handle);
  if (!h) return;
  cudaFree(h->terms);
  cudaFree(h->best_terms);
  cudaFree(h->rank);
  cudaFree(h->best_rank);
  cudaFree(h->found);
  cudaFree(h->since);
  cudaFree(h->lane_rng);
  cudaFree(h->warp_rng);
  cudaFree(h->counters);
  delete h;
}

}  // extern "C"
