#pragma once

#include "walk_common.cuh"

namespace fmm_gpu {

template <typename F, int S, bool kFullSettle, bool kUseGroups, bool kZT = false, bool kSm = false,
          bool kF3 = false, bool kUseTabu = false>
__global__ void FMM_BOUNDS
walk_kernel(FgParams p, DevState<F> st, unsigned long long steps) {
  extern __shared__ __align__(16) unsigned char fg_smem[];
  const int lane = threadIdx.x & 31;
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (w >= static_cast<int>(p.walks)) return;  // whole warp exits together
  const int walk_id = w;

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
  uint32_t live = live_mask<F, S>(t);
  if constexpr (kCompact) {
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
  uint32_t stag = static_cast<uint32_t>(st.since[w] >> 32);
  // For F2 (!kZT), seed cnt.plus with (st.counters[w].plus & 31) when kAdaptiveOverlap is active
  // so persistent alternating phase costs zero extra persistent registers.
  struct { uint32_t flips, misses, plus, resets, reductions, groups, dup_hits, dup_max, red_best; } cnt = {
      0, 0,
      (!kZT && (p.flags & (kOverlapPlus | kAdaptiveOverlap)) == (kOverlapPlus | kAdaptiveOverlap))
          ? (static_cast<uint32_t>(st.counters[w].plus) & 31u)
          : 0u,
      0, 0, 0, 0, 0, 0};
  const int target = static_cast<int>(p.target);
  const int slack = static_cast<int>(p.slack);

  auto warp_nnz = [&]() -> int {
    int n = 0;
    if constexpr (kSm) {
#pragma unroll 1
      for (int s = 0; s < S; ++s) {
        if ((live >> s) & 1u) n += znnz(t.at(s, 0)) + znnz(t.at(s, 1)) + znnz(t.at(s, 2));
      }
    } else {
#pragma unroll
      for (int s = 0; s < S; ++s) {
        if ((live >> s) & 1u) n += znnz(t.at(s, 0)) + znnz(t.at(s, 1)) + znnz(t.at(s, 2));
      }
    }
    return __reduce_add_sync(kFull, n);
  };

  auto mix_term = [](Tri<F> v) -> uint32_t {
    uint32_t h = fhash(v.a) * 0x9e3779b1u ^ fhash(v.b) * 0x85ebca77u ^ fhash(v.c) * 0xc2b2ae3du;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h;
  };

  auto warp_hash = [&]() -> uint32_t {
    uint32_t h = 0;
    if constexpr (kSm) {
#pragma unroll 1
      for (int s = 0; s < S; ++s) {
        if ((live >> s) & 1u) h ^= mix_term(t.term(s));
      }
    } else {
#pragma unroll
      for (int s = 0; s < S; ++s) {
        if ((live >> s) & 1u) h ^= mix_term(t.term(s));
      }
    }
    return __reduce_xor_sync(kFull, h);
  };

  int wL0 = -1, wS0 = 0, wL1 = -1, wS1 = 0;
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

  auto settle = [&](int L, int s) {
    for (int guard = 0; guard < 4 * S * 32; ++guard) {
      const Tri<F> q = bcast_term<F>(t, s, L);
      if (!any_nz(q.a, q.b, q.c)) return;
      if (is_zero(q.a) || is_zero(q.b) || is_zero(q.c)) {
        kill(L, s);
        --rank;
        ++cnt.reductions;
        return;
      }
      int h = -1, g = 0;
      F val = zero_f<F>();
#pragma unroll (kGlobalTerms<F> ? 1 : 32)
      for (int i = 0; i < S; ++i) {
#ifdef FMM_SKIP_EMPTY
        if (kSm && !((live >> i) & 1u)) continue;
#endif
        const bool self = (lane == L) && (i == s);
        if constexpr (kZT) {
          if (h < 0 && !self && !is_zero(t.at(i, 0))) {
            const int s0 = zeq(t.at(i, 0), q.a), s1 = zeq(t.at(i, 1), q.b), s2 = zeq(t.at(i, 2), q.c);
            if ((s0 != 0) + (s1 != 0) + (s2 != 0) >= 2) {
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

  auto group_reduce = [&](uint32_t G, int s_own, int d, int sg_own) -> bool {
    if constexpr (!kUseGroups) return false;
    else {
    int g = __popc(G);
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
      const uint32_t gr = xs(ws);
      const int axis0 = static_cast<int>(gr & 1u);
      auto weights = [m, gr](int z, int w[4]) {
        if constexpr (is_f5_v<F>) {
          if (m == 3) {
            w[0] = 1; w[1] = f5unit(z); w[2] = f5unit(z >> 2); w[3] = 0;
            return;
          }
          if (z >= 24) {
            const int j = z - 24;
            const int trip = (gr >> 1) & 3;
            const int ia = (trip == 3) ? 1 : 0;
            const int ib = (trip >= 2) ? 2 : 1;
            const int ic = (trip == 0) ? 2 : 3;
            w[0] = w[1] = w[2] = w[3] = 0;
            w[ia] = 1;
            if (j < 4) {
              w[ib] = (j & 2) ? -2 : 2;
              w[ic] = (j & 1) ? -1 : 1;
            } else if ((gr & 8u) == 0) {
              w[ib] = (j & 2) ? -1 : 1;
              w[ic] = (j & 1) ? -2 : 2;
            } else {
              w[ib] = (j & 2) ? -2 : 2;
              w[ic] = (j & 1) ? -2 : 2;
            }
            return;
          }
        }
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
      if constexpr (!kF3) {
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
      const bool active = is_f5_v<F> ? (m == 3 ? (lane < 16) : true) : (lane < (m == 3 ? 4 : 24));
      int lw[4] = {0, 0, 0, 0};
      if (active) weights(lane, lw);
#pragma unroll
      for (int ax = 0; ax < 2; ++ax) {
        const int axis = axis0 ^ ax;
        const int e = (d + 1 + axis) % 3, f = (d + 2 - axis) % 3;
        const F mine = zmul(t.get(s_own, e), zinv(sg_own));
        F b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = shfl_f(kFull, mine, Ls[i]);
        F acc = zero_f<F>();
        if (active) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (lw[i] != 0) acc = f3add(acc, zmul(b[i], lw[i]));
          }
        }
        const uint32_t zb = __ballot_sync(kFull, active && is_zero(acc));
        if (zb) {
          const int z = __ffs(zb) - 1;
          int w[4];
          weights(z, w);
          int kdep = 3;
          while (kdep > 0 && w[kdep] == 0) --kdep;
          const int lk = Ls[kdep], wk_inv = zinv(w[kdep]);
          const F ck = shfl_f(kFull, t.get(s_own, f), lk);
          bool upd = false;
          for (int i = 0; i < m; ++i) {
            if (i != kdep && w[i] != 0 && lane == Ls[i]) {
              const F addv = zmul(ck, -w[i] * wk_inv);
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
    if (g > kMaxGroup) {
      const uint32_t r0 = xs(ws) & 31u;
      const uint32_t rot = __funnelshift_r(G, G, r0);
      const uint32_t keep = rot & ((1u << nth_bit(rot, kMaxGroup)) - 1u);
      G = __funnelshift_l(keep, keep, r0);
      g = kMaxGroup;
    }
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
    if constexpr (kSm) {
#pragma unroll 1
      for (int s = 0; s < S; ++s)
#pragma unroll
        for (int c = 0; c < 3; ++c) st.best_terms[base + (s * 3 + c) * 32 + lane] = t.at(s, c);
    } else {
#pragma unroll
      for (int s = 0; s < S; ++s)
#pragma unroll
        for (int c = 0; c < 3; ++c) st.best_terms[base + (s * 3 + c) * 32 + lane] = t.at(s, c);
    }
  };

  // Walk_id % 8 == 0 stays pinned to S_0 (anchor_drift disabled); remaining walks only drift
  // best_terms at rank == best when nnz <= best_nnz so sparse liftable anchors are preserved.
  const bool dup_mode = kZT && ((p.flags & kDupBest) != 0);
  const bool delayed_reduce = kZT && ((p.flags & kDelayedReduce) != 0);
  const bool dup_protect = kZT && !kF3 && ((p.flags & kDupProtect) != 0);
  uint32_t flips_above = 0u;
  const bool anchor_drift = !dup_mode && ((p.flags & kAnchorDrift) != 0) && ((walk_id & 7) != 0);
  auto dup_profile = [&](int& dup0, int& dup1, int& dup2) {
    uint32_t m0 = 0u, m1 = 0u, m2 = 0u;
    if constexpr (kZT) {
      for (int s = 0; s < S; ++s) {
        const bool live_s = ((live >> s) & 1u) != 0;
        const F a0 = t.at(s, 0), a1 = t.at(s, 1), a2 = t.at(s, 2);
        bool d0 = false, d1 = false, d2 = false;
        for (int src_s = 0; src_s <= s; ++src_s) {
          const bool src_live_s = ((live >> src_s) & 1u) != 0;
          const F b0 = t.at(src_s, 0), b1 = t.at(src_s, 1), b2 = t.at(src_s, 2);
          const uint32_t b_nz = __ballot_sync(kFull, src_live_s);
          uint32_t m = b_nz;
          while (m) {
            const int l = __ffs(m) - 1;
            m &= m - 1;
            const F p0 = shfl_f(kFull, b0, l);
            const F p1 = shfl_f(kFull, b1, l);
            const F p2 = shfl_f(kFull, b2, l);
            if (live_s && (src_s < s || l < lane)) {
              if (!d0 && zeq(a0, p0) != 0) d0 = true;
              if (!d1 && zeq(a1, p1) != 0) d1 = true;
              if (!d2 && zeq(a2, p2) != 0) d2 = true;
            }
          }
        }
        if (live_s) {
          m0 += uint32_t(d0);
          m1 += uint32_t(d1);
          m2 += uint32_t(d2);
        }
      }
    }
    dup0 = static_cast<int>(__reduce_add_sync(kFull, m0));
    dup1 = static_cast<int>(__reduce_add_sync(kFull, m1));
    dup2 = static_cast<int>(__reduce_add_sync(kFull, m2));
  };
  auto dup_protect_reject = [&](F old_x, F old_y, F qx, F qy, int e_c, int f_c, int x_l, int y_l, int sx_s, int sy_s, uint32_t probe_k, uint32_t max_probes) -> bool {
    if constexpr (kZT && !kF3) {
      if (!dup_protect || rank != best || is_zero(qx) || is_zero(qy)) return false;
      bool old_dx = false, old_dy = false, new_dx = false, new_dy = false, near_h = false;
      const bool chk_old_x = !is_zero(old_x), chk_old_y = !is_zero(old_y);
      for (int i = 0; i < S; ++i) {
        const bool live_i = ((live >> i) & 1u) != 0;
        if (!live_i) continue;
        const bool self_x = (lane == x_l && i == sx_s);
        const bool self_y = (lane == y_l && i == sy_s);
        const F te = t.col(i, e_c), tf = t.col(i, f_c);
        if (!self_x && !is_zero(te)) {
          if (chk_old_x && zeq(te, old_x) != 0) old_dx = true;
          if (zeq(te, qx) != 0) new_dx = true;
          else if (!near_h && zdist<kF3>(te, qx) <= 1) near_h = true;
        }
        if (!self_y && !is_zero(tf)) {
          if (chk_old_y && zeq(tf, old_y) != 0) old_dy = true;
          if (zeq(tf, qy) != 0) new_dy = true;
          else if (!near_h && zdist<kF3>(tf, qy) <= 1) near_h = true;
        }
      }
      const int d_dup = int(__ballot_sync(kFull, new_dx) != 0) + int(__ballot_sync(kFull, new_dy) != 0)
                      - int(__ballot_sync(kFull, old_dx) != 0) - int(__ballot_sync(kFull, old_dy) != 0);
      if (d_dup < 0) {
        return (xs(ws) & 15u) != 0u;
      }
      if (d_dup == 0 && (__ballot_sync(kFull, near_h) == 0) && probe_k + 2u < max_probes) {
        return (xs(ws) & 1u) != 0u;
      }
    }
    return false;
  };
  auto dup_pack = [&](int d0, int d1, int d2, int nnz) -> int {
    const int dsum = d0 + d1 + d2;
    const int legs = int(d0 > 0) + int(d1 > 0) + int(d2 > 0);
    int dmin = d0 < d1 ? d0 : d1;
    if (d2 < dmin) dmin = d2;
    const int ds = dsum > 255 ? 255 : dsum;
    const int inv_nnz = 4095 - (nnz > 4095 ? 4095 : nnz);
    if ((walk_id & 3) != 0) {
      // 75% of walks target (legs_with_dup, min_dup_leg, dup_sum, -nnz) -> C=3 -> C=2.
      const int dm = dmin > 63 ? 63 : dmin;
      return (legs << 26) | (dm << 20) | (ds << 12) | inv_nnz;
    }
    // 25% of walks target (dup_sum, -nnz) -> square d=16 floor (<132).
    return (ds << 12) | inv_nnz;
  };
  auto improve = [&]() {
    if (rank < best) {
      best = rank;
      stag = 0;
      save_best();
      if (dup_mode) {
        int d0, d1, d2;
        dup_profile(d0, d1, d2);
        const int nnz = warp_nnz();
        const int sc = dup_pack(d0, d1, d2, nnz);
        if (lane == 0) st.best_nnz[w] = sc;
      } else if (anchor_drift) {
        if constexpr (!kZT) {
          if (lane == 0) st.best_nnz[w] = -1;
        } else {
          const int nnz = warp_nnz();
          if (lane == 0) st.best_nnz[w] = nnz;
        }
      }
      if (lane == 0 && rank <= target) atomicExch(st.found, 1);
    }
  };

  auto maybe_drift = [&]() {
    if (rank != best) return;
    if (dup_mode) {
      int bn = 0;
      if (lane == 0) bn = st.best_nnz[w];
      bn = __shfl_sync(kFull, bn, 0);
      int d0, d1, d2;
      dup_profile(d0, d1, d2);
      const int nnz = warp_nnz();
      const int sc = dup_pack(d0, d1, d2, nnz);
      if (sc > bn) {
        if (lane == 0) st.best_nnz[w] = sc;
        save_best();
      }
      return;
    }
    if (!anchor_drift) return;
    int bn = 0;
    if (lane == 0) bn = st.best_nnz[w];
    bn = __shfl_sync(kFull, bn, 0);
    if constexpr (!kZT) {
      if (bn < 0) {
        int n = 0;
#pragma unroll 1
        for (int s = 0; s < S; ++s) {
          n += znnz(st.best_terms[base + (s * 3 + 0) * 32 + lane]) +
               znnz(st.best_terms[base + (s * 3 + 1) * 32 + lane]) +
               znnz(st.best_terms[base + (s * 3 + 2) * 32 + lane]);
        }
        bn = __reduce_add_sync(kFull, n);
      }
    }
    const int nnz = warp_nnz();
    if (nnz <= bn) {
      if (lane == 0) st.best_nnz[w] = nnz;
      save_best();
    } else if constexpr (!kZT) {
      if (lane == 0) st.best_nnz[w] = bn;
    }
  };

  bool reloaded_this_step = false;
  auto reload = [&]() {
    reloaded_this_step = true;
    if constexpr (kSm) {
#pragma unroll 1
      for (int s = 0; s < S; ++s)
#pragma unroll
        for (int c = 0; c < 3; ++c) t.put(s, c, st.best_terms[base + (s * 3 + c) * 32 + lane]);
    } else {
#pragma unroll
      for (int s = 0; s < S; ++s)
#pragma unroll
        for (int c = 0; c < 3; ++c) t.put(s, c, st.best_terms[base + (s * 3 + c) * 32 + lane]);
    }
    live = live_mask<F, S>(t);
    rank = best;
    stag = 0;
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
        constexpr int n_cfgs = is_f5_v<F> ? 8 : 4;
        const int c0 = static_cast<int>(xs(ws) & static_cast<uint32_t>(n_cfgs - 1));
#pragma unroll 1
        for (int ci = 0; ci < n_cfgs; ++ci) {
          const int cfg = (c0 + ci) & (n_cfgs - 1);
          const int o = is_f5_v<F> ? ((cfg >> 2) & 1) : ((cfg >> 1) & 1);
          const int lam = is_f5_v<F> ? f5unit(cfg) : ((cfg & 1) ? -1 : 1);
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
      int L1 = pick(nonempty, ws);
      const uint32_t m1 = __shfl_sync(kFull, live, L1);
      int s1 = kCompact ? static_cast<int>(below(ws, __popc(m1))) : nth_bit(m1, static_cast<int>(below(ws, __popc(m1))));
      Tri<F> x = bcast_term<F>(t, s1, L1);
      int L2, s2;
      const uint32_t tot_plus = !kZT ? cnt.plus
                                     : ((overlap_plus && adapt_ov)
                                            ? (static_cast<uint32_t>(st.counters[w].plus) + cnt.plus)
                                            : 0u);
      if (overlap_plus && (!adapt_ov || (((walk_id & 3) != 0) && (((tot_plus >> 4) & 1u) == 0)))) {
#ifdef FMM_LEAN_LANE
        const int my_ks = nl ? static_cast<int>((static_cast<unsigned long long>(xs32(ls32)) * nl) >> 32) : 0;
#else
        const int my_ks = nl ? static_cast<int>(below(ls, nl)) : 0;
#endif
        const int my_s = nl ? (kCompact ? my_ks : nth_bit(live, my_ks)) : 0;
        int sc = 1 << 20;
        if (nl && !(lane == L1 && my_s == s1)) {
          const Tri<F> cy = t.term(my_s);
          auto score_ov = [&](int da, int db, int dc) {
            if (da >= 999 || db >= 999 || dc >= 999) return;
            int s_val;
            if (min_mode_ov) {
              const int mn = da < db ? (da < dc ? da : dc) : (db < dc ? db : dc);
              s_val = (mn << 6) + da + db + dc;
            } else {
              s_val = da + db + dc;
            }
            if (s_val < sc) sc = s_val;
          };
          if constexpr (kZT) {
            if (!zeq(x.a, cy.a) && !zeq(x.b, cy.b) && !zeq(x.c, cy.c)) {
              if constexpr (kF3) {
                score_ov(zdist<true>(x.a, cy.a), zdist<true>(x.b, cy.b), zdist<true>(x.c, cy.c));
              } else {
                auto z_add_w = [](F u, F v) -> int {
                  F r = zero_f<F>();
                  return zadd(u, v, r) ? znnz(r) : 999;
                };
                const int dap = z_add_w(x.a, cy.a), dan = z_add_w(x.a, zneg(cy.a));
                const int dbp = z_add_w(x.b, cy.b), dbn = z_add_w(x.b, zneg(cy.b));
                const int dcp = z_add_w(x.c, cy.c), dcn = z_add_w(x.c, zneg(cy.c));
                score_ov(dap, dbp, dcp);
                score_ov(dap, dbn, dcn);
                score_ov(dan, dbp, dcn);
                score_ov(dan, dbn, dcp);
              }
            }
          } else {
            if (x.a != cy.a && x.b != cy.b && x.c != cy.c) {
              score_ov(f2dist(x.a, cy.a), f2dist(x.b, cy.b), f2dist(x.c, cy.c));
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
      const uint32_t sym_r = xs(ws);
      if ((sym_r & 1u) != 0) {
        const Tri<F> tmp = x; x = y; y = tmp;
        const int tL = L1, tS = s1; L1 = L2; s1 = s2; L2 = tL; s2 = tS;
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
        if constexpr (is_f5_v<F>) {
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
        bool nP = (r & 1u) != 0, nQ = ((r >> 1) & 1u) != 0;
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
        auto midc = [&](int c) { return c == P ? y.get(c) : (c == Q ? (x.get(c) ^ y.get(c)) : x.get(c)); };
        mid = Tri<F>{midc(0), midc(1), midc(2)};
      }
      uint32_t cand = has_empty & ~((1u << L1) | (1u << L2));
      if (!cand) cand = has_empty;
      const int load = ((cand >> lane) & 1u) ? nl : 99;
      const int min_load = __reduce_min_sync(kFull, load);
      const int E = pick(__ballot_sync(kFull, load == min_load), ws);
      const int hE = __shfl_sync(kFull, __ffs(~live & kAllSlots) - 1, E);
      if constexpr (kZT) {
        if (lane == L1) t.set(s1, P, xP);
        if (lane == L2) t.put_term(s2, ynew);
      } else {
        if (lane == L1) t.xr(s1, P, y.get(P));
        if (lane == L2) t.xr(s2, R, x.get(R));
      }
      if (lane == E) { t.put_term(hE, mid); live |= 1u << hE; }
      ++rank;
      ++cnt.plus;
      wL0 = L2; wS0 = s2; wL1 = E; wS1 = hE;
      touch(L1, s1);
      touch(L2, wS0);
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
  [[maybe_unused]] const bool sparse_lam = (p.flags & kSparseLam) != 0;
  [[maybe_unused]] const bool anneal_lam = (p.flags & kAnnealLam) != 0;
  [[maybe_unused]] const bool dual_orient = (p.flags & kDualOrient) != 0;
  const bool big_burst = (p.flags & kBigBurst) != 0;
  uint32_t eff_probes = p.probes;
  uint32_t win_misses = 0;
  uint32_t tabu_sig = 0, lahc_cost = 0xffffffffu, tabu_ptr = 0;
  uint32_t cur_hash = 0u;
  int cur_nnz = 0;
  if constexpr (kUseTabu) {
    cur_hash = warp_hash();
    cur_nnz = warp_nnz();
  }
  auto replace_comp = [](Tri<F> v, int comp, F nf) -> Tri<F> {
    if (comp == 0) v.a = nf;
    else if (comp == 1) v.b = nf;
    else v.c = nf;
    return v;
  };
  auto tabu_reject = [&](Tri<F> old_t, Tri<F> new_t, int d_nnz, bool active_xy) -> bool {
    const uint32_t dh = active_xy ? (mix_term(old_t) ^ mix_term(new_t)) : 0u;
    const uint32_t cand_hash = cur_hash ^ __reduce_xor_sync(kFull, dh);
    if (__any_sync(kFull, cand_hash != 0 && tabu_sig == cand_hash)) return true;
    const int tot_d = __reduce_add_sync(kFull, active_xy ? d_nnz : 0);
    if (tot_d > 0) {
      const uint32_t cand_cost = (static_cast<uint32_t>(rank) << 16) | static_cast<uint32_t>(cur_nnz + tot_d);
      const uint32_t bound = __shfl_sync(kFull, lahc_cost, tabu_ptr & 31u);
      if (cand_cost > bound) return true;
    }
    return false;
  };
  for (unsigned long long step = 0; step < steps; ++step) {
    reloaded_this_step = false;
    const int step_rank0 = rank;
    const int step_best0 = anchor_drift ? best : 0;
    bool step_changed = false;
    if (check_found && (step & 255u) == 0) {
      int f = 0;
      if (lane == 0) f = *reinterpret_cast<volatile int*>(st.found);
      if (__shfl_sync(kFull, f, 0)) break;
    }
    constexpr uint32_t kShufMask = (S >= 6) ? 127u : 1023u;
    if (shuffle && (step & kShufMask) == kShufMask) {
      const uint32_t r = xs(ws);
      const int m = 1 + static_cast<int>(((r >> 16) * 31u) >> 16);
      const int nl = __popc(live);
      const int nlp = __shfl_xor_sync(kFull, nl, m);
      if constexpr (kCompact) {
        const int mn = nl < nlp ? nl : nlp;
        const int ss = mn > 0 ? static_cast<int>((static_cast<unsigned long long>(r & 0xffffu) * mn) >> 16) : 0;
        const Tri<F> v = mn > 0 ? t.term(ss) : Tri<F>{zero_f<F>(), zero_f<F>(), zero_f<F>()};
        const Tri<F> u{shfl_xor_f(kFull, v.a, m), shfl_xor_f(kFull, v.b, m), shfl_xor_f(kFull, v.c, m)};
        if (mn > 0) t.put_term(ss, u);
      } else {
        const uint32_t rl = ((r & 0xffffu) ^ (static_cast<uint32_t>(lane) * 0x45d9u)) & 0xffffu;
        const int ks = nl > 0 ? static_cast<int>((static_cast<unsigned long long>(rl) * nl) >> 16) : 0;
        const int ss = nl > 0 ? nth_bit(live, ks) : 0;
        const Tri<F> v = nl > 0 ? t.term(ss) : Tri<F>{zero_f<F>(), zero_f<F>(), zero_f<F>()};
        const Tri<F> u{shfl_xor_f(kFull, v.a, m), shfl_xor_f(kFull, v.b, m), shfl_xor_f(kFull, v.c, m)};
        if (nl > 0 || nlp > 0) {
          t.put_term(ss, u);
          live = (live & ~(1u << ss)) | (static_cast<uint32_t>(any_nz(u.a, u.b, u.c)) << ss);
        }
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
      if constexpr (kZT) v = zcanon(v, sg);
#ifdef FMM_SPEC_RNG
      const uint32_t rpre = xs(ws);
#endif
      const uint32_t m = match_f(kFull, v);
      const uint32_t cand = __ballot_sync(kFull, !is_zero(v) && (m & (m - 1)) != 0);
      if (!cand) continue;
#if defined(FMM_SPEC_RNG) && !defined(FMM_LEAN_WARP)
      const int x = nth_bit(cand, static_cast<int>((static_cast<unsigned long long>(rpre) * __popc(cand)) >> 32));
#elif defined(FMM_LEAN_WARP)
      const uint32_t rr = xs(ws);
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
        const int sigma = __shfl_sync(kFull, sg, x) * zinv(__shfl_sync(kFull, sg, y));
#ifdef FMM_ZT_FAST
        const bool is_x = lane == x, is_y = lane == y;
        const F me = t.get(s, e), mf = t.get(s, f), md = t.get(s, d);
        const uint32_t rl = xs(ws);
        int lam = (rl & 1u) ? 1 : -1;
        if constexpr (is_f5_v<F>) {
          if (rl & 2u) lam *= 2;
        }
        const uint32_t both = (1u << x) | (1u << y);
        F best_nv = zero_f<F>(), best_got = zero_f<F>();
        int best_oi = -1, best_d = 1 << 20;
        const bool opt_mode = !anneal_lam ? sparse_lam : (rank > best || sparse_lam);
        const bool want_sparse = !anneal_lam ? sparse_lam : (rank > best);
        const int n_orients = (dual_orient && (!kF3 || !anneal_lam || sparse_lam || rank > best)) ? 2 : 1;
#pragma unroll 1
        for (int oi = 0; oi < n_orients; ++oi) {
          const F a_x = oi ? mf : me, a_y = oi ? me : mf;
          const F g = shfl_f(kFull, (is_x ^ (oi != 0)) ? mf : me, is_x ? y : x);
          F cand_nv = zero_f<F>();
          if constexpr (is_f5_v<F>) {
            if (opt_mode) {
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
          if (is_x) {
            o0 = sadd<kF3>(a_x, zmul(g, sigma * lam), c0);
            o1 = sadd<kF3>(a_x, zmul(g, -sigma * lam), c1);
          } else if (is_y) {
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
        if (best_oi < 0) continue;
        if (best_oi == 1) { const int tmp = e; e = f; f = tmp; }
        const F nv = best_nv, got = best_got;
        const F qx = shfl_f(kFull, nv, x), qy = shfl_f(kFull, nv, y);
        const F xd = shfl_f(kFull, md, x);
        const F xf = shfl_f(kFull, got, y), ye = shfl_f(kFull, got, x);
        bool hit = false;
#pragma unroll (kGlobalTerms<F> ? 1 : 32)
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
        const bool would_reduce = is_zero(qx) || is_zero(qy) || (__ballot_sync(kFull, hit) != 0);
        if constexpr (kZT && !kF3) {
          if (dup_protect && !would_reduce && k + 1 < eff_probes) {
            const F old_x_v = shfl_f(kFull, (best_oi == 1) ? mf : me, x);
            const F old_y_v = shfl_f(kFull, (best_oi == 1) ? me : mf, y);
            if (dup_protect_reject(old_x_v, old_y_v, qx, qy, e, f, x, y, sx, sy, k, eff_probes)) continue;
          }
        }
        if constexpr (kUseTabu) {
          if (!would_reduce && k + 1 < eff_probes) {
            const Tri<F> old_t = (is_x || is_y) ? t.term(s) : Tri<F>{};
            const int mod_c = is_x ? e : f;
            const Tri<F> new_t = (is_x || is_y) ? replace_comp(old_t, mod_c, nv) : Tri<F>{};
            const int d_nnz = (is_x || is_y) ? (znnz(nv) - znnz(old_t.get(mod_c))) : 0;
            if (tabu_reject(old_t, new_t, d_nnz, is_x || is_y)) continue;
          }
        }
        if (is_x) t.set(s, e, nv);
        if (is_y) t.set(s, f, nv);
        ++cnt.flips;
        const int before = rank;
        const bool block_red = delayed_reduce && rank > best && flips_above < 40u && !is_zero(qx) && !is_zero(qy);
        if (would_reduce && !block_red) {
          wL0 = y; wS0 = sy;
          settle(x, sx);
          settle(y, wS0);
          wL0 = -1;
        }
        if (delayed_reduce) {
          if (rank > best) ++flips_above;
          else flips_above = 0u;
        }
#else
        const Tri<F> tx = bcast_term<F>(t, sx, x), ty = bcast_term<F>(t, sy, y);
        const uint32_t rlam = xs(ws);
        int lam = (rlam & 1u) ? 1 : -1;
        if constexpr (is_f5_v<F>) {
          if (rlam & 2u) lam *= 2;
        }
        bool ok = false;
        F nxe = zero_f<F>(), nyf = zero_f<F>();
        for (int tl = 0; tl < 2 && !ok; ++tl, lam = -lam) {
          ok = sadd<kF3>(tx.get(e), zmul(ty.get(e), sigma * lam), nxe) &&
               sadd<kF3>(ty.get(f), zmul(tx.get(f), -lam), nyf);
        }
        if (!ok) continue;
        if constexpr (kZT && !kF3) {
          if (dup_protect && rank == best && k + 1 < eff_probes) {
            const F qx_v = shfl_f(kFull, nxe, x), qy_v = shfl_f(kFull, nyf, y);
            if (dup_protect_reject(tx.get(e), ty.get(f), qx_v, qy_v, e, f, x, y, sx, sy, k, eff_probes)) continue;
          }
        }
        if constexpr (kUseTabu) {
          if (!is_zero(nxe) && !is_zero(nyf) && k + 1 < eff_probes) {
            const bool is_x = lane == x, is_y = lane == y;
            const Tri<F> old_t = is_x ? tx : (is_y ? ty : Tri<F>{});
            const Tri<F> new_t = is_x ? replace_comp(tx, e, nxe) : (is_y ? replace_comp(ty, f, nyf) : Tri<F>{});
            const int d_nnz = is_x ? (znnz(nxe) - znnz(tx.get(e))) : (is_y ? (znnz(nyf) - znnz(ty.get(f))) : 0);
            if (tabu_reject(old_t, new_t, d_nnz, is_x || is_y)) continue;
          }
        }
        if (lane == x) t.set(s, e, nxe);
        if (lane == y) t.set(s, f, nyf);
        ++cnt.flips;
        const int before = rank;
        const bool block_red = delayed_reduce && rank > best && flips_above < 40u && !is_zero(nxe) && !is_zero(nyf);
        if (!block_red) {
          wL0 = y; wS0 = sy;
          settle(x, sx);
          settle(y, wS0);
          wL0 = -1;
        }
        if (delayed_reduce) {
          if (rank > best) ++flips_above;
          else flips_above = 0u;
        }
#endif
        if (rank < before) since = 0;
        else ++since;
        flipped = true;
        break;
      } else {
      const bool is_x = lane == x, is_y = lane == y;
      const F got = shfl_f(kFull, t.get(s, is_x ? f : e), is_x ? y : x);
      if constexpr (kUseTabu) {
        const F old_v = (is_x || is_y) ? t.get(s, is_x ? e : f) : zero_f<F>();
        const F nv = (is_x || is_y) ? (old_v ^ got) : zero_f<F>();
        const F qx = shfl_f(kFull, nv, x), qy = shfl_f(kFull, nv, y);
        bool would_reduce = (qx == 0 || qy == 0);
        if constexpr (kFullSettle) {
#ifdef FMM_F2_EXACT
          const F xd = shfl_f(kFull, t.get(s, d), x);
          const F xf = shfl_f(kFull, got, y), ye = shfl_f(kFull, got, x);
#endif
          bool hit = false;
#pragma unroll (kGlobalTerms<F> ? 1 : 32)
          for (int i = 0; i < S; ++i) {
#ifdef FMM_SKIP_EMPTY
            if (kSm && !((live >> i) & 1u)) continue;
#endif
            const bool self = (is_x && i == s) || (is_y && i == s);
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
          would_reduce |= (__ballot_sync(kFull, hit) != 0);
        }
        if (!would_reduce && k + 1 < eff_probes) {
          const Tri<F> old_t = (is_x || is_y) ? t.term(s) : Tri<F>{};
          const int mod_c = is_x ? e : f;
          const Tri<F> new_t = (is_x || is_y) ? replace_comp(old_t, mod_c, nv) : Tri<F>{};
          const int d_nnz = (is_x || is_y) ? (znnz(nv) - znnz(old_v)) : 0;
          if (tabu_reject(old_t, new_t, d_nnz, is_x || is_y)) continue;
        }
        if (is_x) t.xr(s, e, got);
        if (is_y) t.xr(s, f, got);
        ++cnt.flips;
        const int before = rank;
        if constexpr (kFullSettle) {
          if (would_reduce) {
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
      } else {
        if (is_x) t.xr(s, e, got);
        if (is_y) t.xr(s, f, got);
        ++cnt.flips;
        const int before = rank;
        if constexpr (kFullSettle) {
          const F nv = t.get(s, is_x ? e : f);
          const F qx = shfl_f(kFull, nv, x), qy = shfl_f(kFull, nv, y);
#ifdef FMM_F2_EXACT
          const F xd = shfl_f(kFull, t.get(s, d), x);
          const F xf = shfl_f(kFull, got, y), ye = shfl_f(kFull, got, x);
#endif
          bool hit = false;
#pragma unroll (kGlobalTerms<F> ? 1 : 32)
          for (int i = 0; i < S; ++i) {
#ifdef FMM_SKIP_EMPTY
            if (kSm && !((live >> i) & 1u)) continue;
#endif
            const bool self = (is_x && i == s) || (is_y && i == s);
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
      }
      flipped = true;
      break;
      }  // F2
    }
    if constexpr (kUseTabu) step_changed = flipped;
    if constexpr (!kZT) {
      int plus_burst = 0;
      bool reload_on_fail = false;
      if (!flipped) {
        ++cnt.misses;
        ++win_misses;
        ++since;
        if (p.plus_denom && below(ws, p.plus_denom) == 0) plus_burst = 1;
      }
      if (auto_probe && (step & 511u) == 511u) {
        if (win_misses == 0 && eff_probes > 2u) --eff_probes;
        else if (win_misses >= 4u && eff_probes < 32u) ++eff_probes;
        win_misses = 0;
      }
      if (p.plateau && since >= p.plateau) {
        since = 0;
        ++stag;
        const uint64_t p_steps = p.plateau;
        const uint64_t stag_ceil = (320000ULL + p_steps - 1ULL) / p_steps;
        const uint32_t stag_above_lim = stag_ceil > 16ULL ? static_cast<uint32_t>(stag_ceil) : 16u;
        const uint32_t stag_best_lim = 2u * stag_above_lim;
        if (rank + 1 > best + slack || (rank > best && stag >= stag_above_lim) || stag >= stag_best_lim) {
          reload_on_fail = true;
        } else {
          const bool do_burst = (rank == best) || ((burst_plus || big_burst) && stag >= 4u);
          plus_burst = (big_burst && do_burst)
                           ? (2 + static_cast<int>(below(ws, 7)))
                           : ((burst_plus && do_burst) ? (1 + static_cast<int>(below(ws, 4))) : 1);
          reload_on_fail = true;
        }
      }
      if (plus_burst > 0 || reload_on_fail) {
        bool ok = false;
        if (plus_burst > 0) {
          maybe_drift();
          for (int b = 0; b < plus_burst && rank + 1 <= best + slack; ++b) {
            if (do_plus()) {
              ok = true;
              if constexpr (kUseTabu) step_changed = true;
              if (rank < best) break;
            } else {
              break;
            }
          }
        }
        if (!ok && reload_on_fail) {
          reload();
          if constexpr (kUseTabu) step_changed = true;
        }
      }
    } else {
      if (!flipped) {
        ++cnt.misses;
        ++win_misses;
        ++since;
        if (p.plus_denom && below(ws, p.plus_denom) == 0) {
          maybe_drift();
          const int n_plus = (delayed_reduce && rank == best) ? 3 : 1;
          for (int bp = 0; bp < n_plus && rank + 1 <= best + slack; ++bp) {
            const bool did_p = do_plus();
            if constexpr (kUseTabu) step_changed |= did_p;
            if (!did_p || rank < best) break;
          }
          if (delayed_reduce && rank > best) flips_above = 0u;
        }
      }
      if (auto_probe && (step & 511u) == 511u) {
        if (win_misses == 0 && eff_probes > 2u) --eff_probes;
        else if (win_misses >= 4u && eff_probes < 32u) ++eff_probes;
        win_misses = 0;
      }
      if (p.plateau && since >= p.plateau) {
        since = 0;
        ++stag;
        const uint64_t p_steps = p.plateau;
        const uint64_t stag_ceil = (320000ULL + p_steps - 1ULL) / p_steps;
        const uint32_t stag_above_lim = stag_ceil > 16ULL ? static_cast<uint32_t>(stag_ceil) : 16u;
        const uint32_t stag_best_lim = 2u * stag_above_lim;
        if (rank + 1 > best + slack || (rank > best && stag >= stag_above_lim) || stag >= stag_best_lim) {
          reload();
          if constexpr (kUseTabu) step_changed = true;
        } else {
          maybe_drift();
          const bool do_burst = (rank == best) || ((burst_plus || big_burst) && stag >= 4u);
          const int burst = (big_burst && do_burst)
                                ? (2 + static_cast<int>(below(ws, 7)))
                                : ((burst_plus && do_burst) ? (1 + static_cast<int>(below(ws, 4))) : 1);
          bool ok = false;
          for (int b = 0; b < burst && rank + 1 <= best + slack; ++b) {
            if (do_plus()) {
              ok = true;
              if constexpr (kUseTabu) step_changed = true;
              if (rank < best) {
                improve();
                break;
              }
            } else {
              break;
            }
          }
          if (!ok) {
            reload();
            if constexpr (kUseTabu) step_changed = true;
          }
        }
      }
    }
    if (rank < best) improve();
    else if (!reloaded_this_step && step_rank0 > rank && rank == best) {
      if constexpr (kZT) {
        ++cnt.red_best;
        int d0, d1, d2;
        dup_profile(d0, d1, d2);
        const uint32_t total_dups = static_cast<uint32_t>(d0 + d1 + d2);
        if (total_dups > 0u) {
          ++cnt.dup_hits;
          if (total_dups > cnt.dup_max) cnt.dup_max = total_dups;
        }
        if (dup_mode) {
          int bn = 0;
          if (lane == 0) bn = st.best_nnz[w];
          bn = __shfl_sync(kFull, bn, 0);
          const int nnz = warp_nnz();
          const int sc = dup_pack(d0, d1, d2, nnz);
          if (sc > bn) {
            if (lane == 0) st.best_nnz[w] = sc;
            save_best();
          } else if (delayed_reduce && total_dups == 0u && bn < 4096) {
            save_best();
          }
        }
      }
      if (anchor_drift && best == step_best0) maybe_drift();
    }
    if constexpr (kUseTabu) {
      if (step_changed) {
        cur_hash = warp_hash();
        cur_nnz = warp_nnz();
        const uint32_t cur_cost = (static_cast<uint32_t>(rank) << 16) | static_cast<uint32_t>(cur_nnz);
        if (lane == static_cast<int>(tabu_ptr & 31u)) {
          tabu_sig = cur_hash;
          lahc_cost = cur_cost;
        }
        ++tabu_ptr;
      }
    }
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
    st.since[w] = static_cast<unsigned long long>(since) | (static_cast<unsigned long long>(stag) << 32);
    Counters c = st.counters[w];
    c.flips += cnt.flips;
    c.misses += cnt.misses;
    c.plus += (!kZT && (p.flags & (kOverlapPlus | kAdaptiveOverlap)) == (kOverlapPlus | kAdaptiveOverlap))
                  ? (cnt.plus - (static_cast<uint32_t>(c.plus) & 31u))
                  : cnt.plus;
    c.resets += cnt.resets;
    c.reductions += cnt.reductions;
    c.groups += cnt.groups;
    c.dup_hits += cnt.dup_hits;
    if (cnt.dup_max > c.dup_max) c.dup_max = cnt.dup_max;
    c.red_best += cnt.red_best;
    st.counters[w] = c;
  }
}

template <typename F, int S, bool A, bool B, bool Z, bool M, bool F3 = false, bool T = false>
inline void run(const Handle* h, unsigned long long steps) {
  const int threads = 32 * kWarpsPerBlock;
  const int blocks = (h->p.walks + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const size_t sm = (M && !kGlobalTerms<F>) ? size_t(kWarpsPerBlock) * S * 3 * 32 * sizeof(F) : 0;
  if constexpr (M && !kGlobalTerms<F>) {
    cudaFuncSetAttribute(walk_kernel<F, S, A, B, Z, M, F3, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm));
    cudaFuncSetAttribute(walk_kernel<F, S, A, B, Z, M, F3, T>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
  }
  if (!h->regs) {
    cudaFuncAttributes a{};
    cudaFuncGetAttributes(&a, walk_kernel<F, S, A, B, Z, M, F3, T>);
    int b = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, walk_kernel<F, S, A, B, Z, M, F3, T>, threads, sm);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    h->regs = a.numRegs;
    h->blocks_per_sm = b;
    h->sms = sms;
    h->smem_per_block = static_cast<int>(sm);
  }
  walk_kernel<F, S, A, B, Z, M, F3, T><<<blocks, threads, sm>>>(h->p, dev_state<F>(h), steps);
}

template <typename F, int S, bool T>
inline void launch_f2(const Handle* h, unsigned long long steps) {
  const uint32_t f = h->p.flags;
  if (f & kSmem) {
    switch (f & 3u) {
      case kSettle: return run<F, S, true, false, false, true, false, T>(h, steps);
      case kGroupReduce: return run<F, S, false, true, false, true, false, T>(h, steps);
      case kSettle | kGroupReduce: return run<F, S, true, true, false, true, false, T>(h, steps);
      default: return run<F, S, false, false, false, true, false, T>(h, steps);
    }
  }
  switch (f & 3u) {
    case kSettle: return run<F, S, true, false, false, false, false, T>(h, steps);
    case kGroupReduce: return run<F, S, false, true, false, false, false, T>(h, steps);
    case kSettle | kGroupReduce: return run<F, S, true, true, false, false, false, T>(h, steps);
    default: return run<F, S, false, false, false, false, false, T>(h, steps);
  }
}

template <typename F, int S, bool T>
inline void launch_f2_smem_only(const Handle* h, unsigned long long steps) {
  switch (h->p.flags & 3u) {
    case kSettle: return run<F, S, true, false, false, true, false, T>(h, steps);
    case kGroupReduce: return run<F, S, false, true, false, true, false, T>(h, steps);
    case kSettle | kGroupReduce: return run<F, S, true, true, false, true, false, T>(h, steps);
    default: return run<F, S, false, false, false, true, false, T>(h, steps);
  }
}

template <typename F, int S, bool T>
inline void launch_f2_reg_only(const Handle* h, unsigned long long steps) {
  switch (h->p.flags & 3u) {
    case kSettle: return run<F, S, true, false, false, false, false, T>(h, steps);
    case kGroupReduce: return run<F, S, false, true, false, false, false, T>(h, steps);
    case kSettle | kGroupReduce: return run<F, S, true, true, false, false, false, T>(h, steps);
    default: return run<F, S, false, false, false, false, false, T>(h, steps);
  }
}

template <bool T>
inline void launch_f2_128(const Handle* h, unsigned long long steps) {
  switch (h->p.flags & (kSettle | kGroupReduce)) {
    case kSettle: return run<U128, kSlots128, true, false, false, true, false, T>(h, steps);
    case kGroupReduce: return run<U128, kSlots128, false, true, false, true, false, T>(h, steps);
    case kSettle | kGroupReduce: return run<U128, kSlots128, true, true, false, true, false, T>(h, steps);
    default: return run<U128, kSlots128, false, false, false, true, false, T>(h, steps);
  }
}

template <int S, bool T>
inline void launch_signed_u32(const Handle* h, unsigned long long steps, bool f3) {
  if (f3) {
    if (h->p.flags & kSmem) {
      if (h->p.flags & kGroupReduce) return run<uint64_t, S, true, true, true, true, true, T>(h, steps);
      return run<uint64_t, S, true, false, true, true, true, T>(h, steps);
    }
    run<uint64_t, S, true, false, true, false, true, T>(h, steps);
  } else {
    if (h->p.flags & kSmem) {
      if (h->p.flags & kGroupReduce) return run<uint64_t, S, true, true, true, true, false, T>(h, steps);
      return run<uint64_t, S, true, false, true, true, false, T>(h, steps);
    }
    run<uint64_t, S, true, false, true, false, false, T>(h, steps);
  }
}

template <int S, bool T>
inline void launch_signed_wide(const Handle* h, unsigned long long steps, bool f3) {
  if (f3) {
    if (h->p.flags & kGroupReduce) return run<S64, S, true, true, true, true, true, T>(h, steps);
    run<S64, S, true, false, true, true, true, T>(h, steps);
  } else {
    if (h->p.flags & kGroupReduce) return run<S64, S, true, true, true, true, false, T>(h, steps);
    run<S64, S, true, false, true, true, false, T>(h, steps);
  }
}

}  // namespace fmm_gpu
