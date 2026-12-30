// Dedicated SS4-over-F2 algebraic escape CUDA engine.
// Lives in its own translation unit so the 20 existing FMM walk kernels and
// walk_common.cuh Handle layout remain 100% unchanged (zero regression).

#include "walk_common.cuh"

namespace fmm_gpu {

// Exact 1024-byte GL(4, F2) quadratic-form orbit lookup table on Sym_4(F2)* (F2^10):
//   0 (size   1, wt  0/16): zero
//   1 (size  15, wt  8/16): diagonal / pure linear
//   2 (size 105, wt  4/16): split rank-2 (u^T A v)
//   3 (size  35, wt 12/16): elliptic rank-2 (Arf 1)
//   4 (size 420, wt  8/16): rank-2 + independent linear
//   5 (size 280, wt  6/16): hyperbolic rank-4 (Arf 0)
//   6 (size 168, wt 10/16): elliptic rank-4 (Arf 1)
__constant__ uint8_t kSs4OrbitLut[1024] = {
  0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
  2, 4, 2, 4, 2, 4, 4, 2, 5, 5, 5, 5, 5, 5, 5, 5, 2, 4, 2, 4, 4, 2, 2, 4, 5, 5, 5, 5, 5, 5, 5, 5,
  2, 4, 2, 4, 5, 5, 5, 5, 2, 4, 4, 2, 5, 5, 5, 5, 2, 4, 2, 4, 5, 5, 5, 5, 4, 2, 2, 4, 5, 5, 5, 5,
  2, 4, 2, 4, 5, 5, 5, 5, 5, 5, 5, 5, 2, 4, 4, 2, 2, 4, 2, 4, 5, 5, 5, 5, 5, 5, 5, 5, 4, 2, 2, 4,
  1, 1, 4, 4, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1, 4, 4, 4, 4, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4,
  2, 4, 4, 2, 2, 4, 2, 4, 5, 5, 5, 5, 5, 5, 5, 5, 3, 4, 4, 3, 4, 3, 4, 3, 6, 6, 6, 6, 6, 6, 6, 6,
  4, 4, 4, 4, 5, 6, 5, 6, 4, 4, 4, 4, 5, 6, 6, 5, 4, 4, 4, 4, 5, 6, 5, 6, 4, 4, 4, 4, 6, 5, 5, 6,
  4, 4, 4, 4, 5, 6, 5, 6, 5, 6, 6, 5, 4, 4, 4, 4, 4, 4, 4, 4, 5, 6, 5, 6, 6, 5, 5, 6, 4, 4, 4, 4,
  2, 4, 5, 5, 2, 4, 5, 5, 2, 4, 5, 5, 4, 2, 5, 5, 4, 4, 5, 6, 4, 4, 5, 6, 4, 4, 5, 6, 4, 4, 6, 5,
  2, 4, 5, 5, 2, 4, 5, 5, 5, 5, 2, 4, 5, 5, 4, 2, 4, 4, 5, 6, 4, 4, 5, 6, 5, 6, 4, 4, 6, 5, 4, 4,
  2, 4, 5, 5, 5, 5, 2, 4, 2, 4, 5, 5, 5, 5, 4, 2, 4, 4, 5, 6, 5, 6, 4, 4, 4, 4, 5, 6, 6, 5, 4, 4,
  4, 4, 5, 6, 5, 6, 4, 4, 5, 6, 4, 4, 4, 4, 6, 5, 2, 4, 5, 5, 5, 5, 2, 4, 5, 5, 2, 4, 4, 2, 5, 5,
  2, 4, 5, 5, 2, 4, 5, 5, 4, 2, 5, 5, 2, 4, 5, 5, 4, 4, 5, 6, 4, 4, 5, 6, 4, 4, 6, 5, 4, 4, 5, 6,
  2, 4, 5, 5, 2, 4, 5, 5, 5, 5, 4, 2, 5, 5, 2, 4, 4, 4, 5, 6, 4, 4, 5, 6, 6, 5, 4, 4, 5, 6, 4, 4,
  4, 4, 5, 6, 5, 6, 4, 4, 4, 4, 6, 5, 5, 6, 4, 4, 2, 4, 5, 5, 5, 5, 2, 4, 4, 2, 5, 5, 5, 5, 2, 4,
  2, 4, 5, 5, 5, 5, 2, 4, 5, 5, 4, 2, 2, 4, 5, 5, 4, 4, 5, 6, 5, 6, 4, 4, 6, 5, 4, 4, 4, 4, 5, 6,
  1, 1, 4, 4, 4, 4, 4, 4, 2, 3, 4, 4, 4, 4, 4, 4, 1, 1, 4, 4, 4, 4, 4, 4, 4, 4, 2, 3, 4, 4, 4, 4,
  4, 4, 4, 4, 4, 4, 4, 4, 5, 6, 5, 6, 5, 6, 6, 5, 4, 4, 4, 4, 4, 4, 4, 4, 5, 6, 5, 6, 6, 5, 5, 6,
  2, 4, 4, 2, 5, 5, 5, 5, 2, 4, 2, 4, 5, 5, 5, 5, 3, 4, 4, 3, 6, 6, 6, 6, 4, 3, 4, 3, 6, 6, 6, 6,
  4, 4, 4, 4, 5, 6, 6, 5, 5, 6, 5, 6, 4, 4, 4, 4, 4, 4, 4, 4, 6, 5, 5, 6, 5, 6, 5, 6, 4, 4, 4, 4,
  1, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 3, 4, 4, 1, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 3,
  4, 4, 4, 4, 4, 4, 4, 4, 5, 6, 6, 5, 5, 6, 5, 6, 4, 4, 4, 4, 4, 4, 4, 4, 6, 5, 5, 6, 5, 6, 5, 6,
  4, 4, 4, 4, 5, 6, 6, 5, 4, 4, 4, 4, 5, 6, 5, 6, 4, 4, 4, 4, 6, 5, 5, 6, 4, 4, 4, 4, 5, 6, 5, 6,
  2, 4, 4, 2, 5, 5, 5, 5, 5, 5, 5, 5, 2, 4, 2, 4, 3, 4, 4, 3, 6, 6, 6, 6, 6, 6, 6, 6, 4, 3, 4, 3,
  2, 4, 5, 5, 4, 2, 5, 5, 2, 4, 5, 5, 2, 4, 5, 5, 4, 4, 5, 6, 4, 4, 6, 5, 4, 4, 5, 6, 4, 4, 5, 6,
  4, 4, 5, 6, 4, 4, 6, 5, 5, 6, 4, 4, 5, 6, 4, 4, 2, 4, 5, 5, 4, 2, 5, 5, 5, 5, 2, 4, 5, 5, 2, 4,
  2, 4, 5, 5, 5, 5, 4, 2, 2, 4, 5, 5, 5, 5, 2, 4, 4, 4, 5, 6, 6, 5, 4, 4, 4, 4, 5, 6, 5, 6, 4, 4,
  2, 4, 5, 5, 5, 5, 4, 2, 5, 5, 2, 4, 2, 4, 5, 5, 4, 4, 5, 6, 6, 5, 4, 4, 5, 6, 4, 4, 4, 4, 5, 6,
  3, 4, 6, 6, 4, 3, 6, 6, 4, 3, 6, 6, 4, 3, 6, 6, 4, 4, 6, 5, 4, 4, 5, 6, 4, 4, 5, 6, 4, 4, 5, 6,
  4, 4, 6, 5, 4, 4, 5, 6, 5, 6, 4, 4, 5, 6, 4, 4, 3, 4, 6, 6, 4, 3, 6, 6, 6, 6, 4, 3, 6, 6, 4, 3,
  4, 4, 6, 5, 5, 6, 4, 4, 4, 4, 5, 6, 5, 6, 4, 4, 3, 4, 6, 6, 6, 6, 4, 3, 4, 3, 6, 6, 6, 6, 4, 3,
  4, 4, 6, 5, 5, 6, 4, 4, 5, 6, 4, 4, 4, 4, 5, 6, 3, 4, 6, 6, 6, 6, 4, 3, 6, 6, 4, 3, 4, 3, 6, 6
};

// All 203 elliptic quadratic forms (35 Orbit-3 + 168 Orbit-6) in constant memory.
constexpr int kSs4NumElliptic = 203;
__constant__ uint16_t kSs4EllipticVecs[kSs4NumElliptic] = {
  0x013u, 0x085u, 0x097u, 0x0b0u, 0x0b3u, 0x0b5u, 0x0b7u, 0x0b8u, 0x0b9u, 0x0bau, 0x0bbu, 0x0bcu, 0x0bdu, 0x0beu, 0x0bfu, 0x0c5u,
  0x0c7u, 0x0cdu, 0x0ceu, 0x0d5u, 0x0d7u, 0x0dcu, 0x0dfu, 0x0e5u, 0x0e7u, 0x0e9u, 0x0eau, 0x0f5u, 0x0f7u, 0x0f8u, 0x0fbu, 0x113u,
  0x117u, 0x11bu, 0x11eu, 0x133u, 0x137u, 0x139u, 0x13cu, 0x153u, 0x155u, 0x15bu, 0x15cu, 0x163u, 0x165u, 0x169u, 0x16eu, 0x193u,
  0x197u, 0x19au, 0x19fu, 0x1b3u, 0x1b7u, 0x1b8u, 0x1bdu, 0x1c3u, 0x1c5u, 0x1cau, 0x1cdu, 0x1f3u, 0x1f5u, 0x1f8u, 0x1ffu, 0x209u,
  0x21bu, 0x229u, 0x22bu, 0x22du, 0x22eu, 0x239u, 0x23bu, 0x23cu, 0x23fu, 0x250u, 0x253u, 0x254u, 0x255u, 0x256u, 0x257u, 0x259u,
  0x25bu, 0x25cu, 0x25du, 0x25eu, 0x25fu, 0x265u, 0x266u, 0x269u, 0x26bu, 0x274u, 0x277u, 0x279u, 0x27bu, 0x28du, 0x29fu, 0x2a9u,
  0x2aau, 0x2adu, 0x2afu, 0x2b8u, 0x2bbu, 0x2bdu, 0x2bfu, 0x2c5u, 0x2c6u, 0x2cdu, 0x2cfu, 0x2d4u, 0x2d7u, 0x2ddu, 0x2dfu, 0x2f0u,
  0x2f3u, 0x2f4u, 0x2f5u, 0x2f6u, 0x2f7u, 0x2f8u, 0x2f9u, 0x2fau, 0x2fbu, 0x2fdu, 0x2ffu, 0x313u, 0x316u, 0x31bu, 0x31fu, 0x323u,
  0x326u, 0x329u, 0x32du, 0x353u, 0x354u, 0x35bu, 0x35du, 0x373u, 0x374u, 0x379u, 0x37fu, 0x380u, 0x382u, 0x383u, 0x385u, 0x386u,
  0x387u, 0x389u, 0x38au, 0x38bu, 0x38du, 0x38eu, 0x38fu, 0x392u, 0x397u, 0x39bu, 0x39fu, 0x3a2u, 0x3a7u, 0x3a9u, 0x3adu, 0x3b0u,
  0x3b2u, 0x3b3u, 0x3b5u, 0x3b6u, 0x3b7u, 0x3b8u, 0x3b9u, 0x3bbu, 0x3bcu, 0x3bdu, 0x3bfu, 0x3c2u, 0x3c5u, 0x3cbu, 0x3cdu, 0x3d0u,
  0x3d2u, 0x3d3u, 0x3d4u, 0x3d5u, 0x3d7u, 0x3d9u, 0x3dau, 0x3dbu, 0x3dcu, 0x3ddu, 0x3dfu, 0x3e2u, 0x3e5u, 0x3e9u, 0x3efu, 0x3f0u,
  0x3f2u, 0x3f3u, 0x3f4u, 0x3f5u, 0x3f7u, 0x3f8u, 0x3f9u, 0x3fbu, 0x3fdu, 0x3feu, 0x3ffu
};

constexpr uint32_t kSs4PlusFilter = 1u << 0;
constexpr uint32_t kSs4EllipticBridge = 1u << 1;
constexpr uint32_t kSs4TrapBreaker = 1u << 2;
constexpr uint32_t kSs4TauRestart = 1u << 3;
constexpr uint32_t kSs4SkipC32Plus = 1u << 4;
constexpr uint32_t kSs4EllipticPreserve = 1u << 5;
constexpr uint32_t kSs4RouteC32 = 1u << 6;
constexpr uint32_t kSs4TraceOrigins = 1u << 7;

constexpr int kSs4StallBuckets = 12;
constexpr uint32_t kSs4StallBins = 8194; // last bin is overflow
constexpr unsigned kEventCapacity = 128; // independent queues per stream and event kind
constexpr unsigned kEventQueues = 3 * 5;
enum FlowIndex { Enter34, Down33, Down32, DownTarget, Lost34, Up34, Reset34,
                 Rejected, Injected, Continuous100, LostBridge, Reloaded, HardViolations,
                 Bridge34, Reload34, RejectedPlus, TrapReloads, Measured100,
                 Present100, Vector100, ReplacedBridge, CancelledBridge, Parked33, FlowCount };
struct Ss4Trace {
  unsigned long long flow[3][FlowCount];
  unsigned long long filled[kEventQueues]; // target, off-signature r32, elliptic r33, elliptic r34, signature r32
  unsigned long long stalls[kSs4StallBins];
};
struct Ss4Event {
  unsigned long long step;
  uint32_t walk, generation, parent, parent_generation, stream, op, before, after, ell_before, ell_after;
  uint32_t episode, reserved;
  uint32_t data[3*96];
};
struct Lineage { uint32_t generation, parent, parent_generation, episode; };
// Armed only for a mixed E35 redirect. The host reads the result before
// reusing this slot. A clone or reload never inherits its parent's constraint.
struct TraceGuard {
  uint32_t term[3][3];
  uint32_t generation, remaining, vetoes, reason, length;
};
enum GuardExit : uint32_t { Expired=1, AtE33, AtLowRank, Reload, Replaced };
// bridge_age packs the iteration count, injected factor and input mode.
// The loss bit is sticky until the end of the observation or a new episode.
constexpr uint32_t kAgeMask = 127u;
constexpr uint32_t kLost = 1u << 18;
__device__ inline uint32_t bridge_tag(uint32_t v, int mode) {
  return (v << 7) | (static_cast<uint32_t>(mode) << 17);
}

inline bool host_is_elliptic(uint32_t mask) {
  int wt = 0;
  for (int x = 0; x < 16; ++x) {
    const int x0 = x & 1, x1 = (x >> 1) & 1, x2 = (x >> 2) & 1, x3 = (x >> 3) & 1;
    int q = 0;
    if (mask & (1u << 0)) q ^= x0;
    if (mask & (1u << 1)) q ^= (x0 & x1);
    if (mask & (1u << 2)) q ^= (x0 & x2);
    if (mask & (1u << 3)) q ^= (x0 & x3);
    if (mask & (1u << 4)) q ^= x1;
    if (mask & (1u << 5)) q ^= (x1 & x2);
    if (mask & (1u << 6)) q ^= (x1 & x3);
    if (mask & (1u << 7)) q ^= x2;
    if (mask & (1u << 8)) q ^= (x2 & x3);
    if (mask & (1u << 9)) q ^= x3;
    wt += q;
  }
  return wt == 10 || wt == 12;
}

extern "C" {

struct FgSs4Params {
  uint32_t walks;
  uint32_t probes;
  uint32_t slack;
  uint32_t target;
  uint32_t plus_denom;
  uint32_t flags;          // standard FMM flags (kSettle, kGroupReduce, kCyclic, kShuffle, kBurstPlus, kAutoProbe, kAnchorDrift)
  uint32_t exploit_walks;  // [0, exploit_walks) = exploit stream, [exploit_walks, walks) = escape stream
  uint32_t preserve_walks; // last preserve_walks of escape stream enforce hard elliptic preservation (cur_ell >= 1)
  uint32_t trap_stall_steps;
  uint32_t elliptic_protect_steps;
  uint32_t ss4_flags;
  uint64_t plateau;
  uint64_t seed;
};

struct FgSs4Counters {
  unsigned long long flips;
  unsigned long long misses;
  unsigned long long plus;
  unsigned long long resets;
  unsigned long long reductions;
  unsigned long long groups;
  unsigned long long plus_accepted;
  unsigned long long plus_rejected;
  unsigned long long c32_plus_skipped;
  unsigned long long bridge_2to4_injected;
  unsigned long long bridge_2to4_survived_100steps;
  unsigned long long trap_breaks_bridge;
  unsigned long long trap_breaks_restart;
  unsigned long long tau_restarts;
  unsigned long long stall_events;
  unsigned long long stall_steps_sum;
  unsigned long long stall_steps_max;
  unsigned long long stall_hist[kSs4StallBuckets];
};

struct FgSs4WalkMetrics {
  int32_t rank;
  int32_t best_rank;
  uint8_t stream;             // 0 = exploit, 1 = escape
  uint8_t is_pure_orb2_trap;  // B_hyp == 0 && elliptic == 0
  uint8_t is_sym_pure_orb2;   // A_hyp == 0 && B_hyp == 0 && elliptic == 0
  uint8_t is_c32_funnel;      // elliptic == 0 && (is_c32_exact_sig || (B_hyp >= 1 && A_orb2 >= B_orb2))
  uint8_t is_c32_exact_sig;   // exact rank-32 C_32 signature (B-dup or tau A-dup)
  uint8_t bridge_active;
  uint16_t a_orb2;
  uint16_t b_orb2;
  uint16_t a_hyp_o5;
  uint16_t b_hyp_o5;
  uint16_t elliptic_o36;
  uint16_t dup_a;
  uint16_t dup_b;
  uint16_t dup_c;
  uint16_t flip_deg;
  uint16_t protect_rem;
  int32_t alg_score_or;       // 10*B_hyp(o5) + 4*(A_orb2 - B_orb2) - 2*flip_deg - 4*dupA
  int32_t escape_score;
  uint32_t trap_stall;
};

}  // extern "C"

namespace {

thread_local char g_ss4_err[512];

#define SS4_CK(x)                                                                          \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      snprintf(g_ss4_err, sizeof g_ss4_err, "%s:%d %s: %s", __FILE__, __LINE__, #x,        \
               cudaGetErrorString(e_));                                                    \
      return 1;                                                                            \
    }                                                                                      \
  } while (0)

unsigned long long ss4_splitmix(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return x ? x : 0x1234567ULL;
}

struct Ss4WalkCounters {
  unsigned long long flips, misses, plus, resets, reductions, groups;
  unsigned long long plus_accepted, plus_rejected, c32_plus_skipped;
  unsigned long long bridge_2to4_injected, bridge_2to4_survived_100steps;
  unsigned long long trap_breaks_bridge, trap_breaks_restart, tau_restarts;
  unsigned long long stall_events, stall_steps_sum, stall_steps_max;
};

struct Ss4DevState {
  uint32_t* terms;       // [walk][S][3][32]
  uint32_t* best_terms;  // [walk][S][3][32]
  int* rank;
  int* best_rank;
  int* best_nnz;
  unsigned long long* since;
  unsigned long long* lane_rng;
  unsigned long long* warp_rng;
  int* found;
  uint32_t* trap_stall;
  uint32_t* protect_rem;
  uint32_t* bridge_age;
  uint8_t* bridge_active;
  Ss4WalkCounters* counters;
  unsigned long long* stall_hist;   // [12]
  Ss4Trace* trace;
  Ss4Event* events;
  Lineage* lineage;
  unsigned long long step_base;
  unsigned* parked;
  TraceGuard* guards;
};

struct Ss4Handle {
  FgSs4Params p;
  int S;
  size_t cells;
  uint32_t *terms, *best_terms;
  int *rank, *best_rank, *best_nnz, *found;
  unsigned long long *since, *lane_rng, *warp_rng;
  uint32_t *trap_stall, *protect_rem, *bridge_age;
  uint8_t *bridge_active;
  Ss4WalkCounters* counters;
  unsigned long long* stall_hist;
  Ss4Trace* trace;
  Ss4Event* events;
  Lineage* lineage;
  unsigned long long step_base;
  unsigned* parked;
  TraceGuard* guards;
  unsigned long long guard_until;
  mutable int regs, blocks_per_sm, sms, smem_per_block;
};

inline Ss4DevState ss4_dev_state(const Ss4Handle* h) {
  return Ss4DevState{
      h->terms, h->best_terms, h->rank, h->best_rank, h->best_nnz,
      h->since, h->lane_rng, h->warp_rng, h->found,
      h->trap_stall, h->protect_rem, h->bridge_age, h->bridge_active,
      h->counters, h->stall_hist, h->trace, h->events, h->lineage, h->step_base, h->parked, h->guards};
}

__device__ __forceinline__ bool is_elliptic_orb(uint8_t o) { return o == 3u || o == 6u; }

// Exact 4x4 bit-matrix transpose over F2: bit (4*i+j) -> bit (4*j+i).
__device__ __forceinline__ uint32_t mat4_tr_u32(uint32_t c) {
  return (c & 0x8421u) | ((c & 0x0842u) << 3) | ((c & 0x4210u) >> 3) |
         ((c & 0x0084u) << 6) | ((c & 0x2100u) >> 6) |
         ((c & 0x0008u) << 9) | ((c & 0x1000u) >> 9);
}

__device__ __forceinline__ int stall_bucket(uint32_t dur) {
  if (dur < 8u) return 0;
  if (dur < 16u) return 1;
  if (dur < 32u) return 2;
  if (dur < 64u) return 3;
  if (dur < 128u) return 4;
  if (dur < 256u) return 5;
  if (dur < 512u) return 6;
  if (dur < 1024u) return 7;
  if (dur < 2048u) return 8;
  if (dur < 4096u) return 9;
  if (dur < 8192u) return 10;
  return 11;
}

template <int S>
__device__ __forceinline__ void compute_warp_ss4_metrics(
    const SmemStore<uint32_t, S>& t, uint32_t live, int rank, int lane,
    int& a_orb2, int& b_orb2, int& a_hyp_o5, int& b_hyp_o5, int& ell_o36,
    int& dup_a, int& dup_b, int& dup_c, int& flip_deg) {
  int lo_ao2 = 0, lo_bo2 = 0, lo_ah5 = 0, lo_bh5 = 0, lo_ell = 0;
  int lo_da = 0, lo_db = 0, lo_dc = 0, lo_fd = 0;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const bool live_s = ((live >> s) & 1u) != 0;
    const uint32_t a = live_s ? t.at(s, 0) : 0u;
    const uint32_t b = live_s ? t.at(s, 1) : 0u;
    const uint32_t c = live_s ? t.at(s, 2) : 0u;
    if (live_s) {
      const uint8_t oa = kSs4OrbitLut[a & 1023u];
      const uint8_t ob = kSs4OrbitLut[b & 1023u];
      lo_ao2 += (oa == 2u);
      lo_bo2 += (ob == 2u);
      lo_ah5 += (oa == 5u);
      lo_bh5 += (ob == 5u);
      lo_ell += is_elliptic_orb(oa) + is_elliptic_orb(ob);
    }
    bool pa_seen = false, pb_seen = false, pc_seen = false;
    int pairs = 0;
    for (int src_s = 0; src_s <= s; ++src_s) {
      const bool src_live = ((live >> src_s) & 1u) != 0;
      const uint32_t sa = src_live ? t.at(src_s, 0) : 0u;
      const uint32_t sb = src_live ? t.at(src_s, 1) : 0u;
      const uint32_t sc = src_live ? t.at(src_s, 2) : 0u;
      uint32_t mask = __ballot_sync(kFull, src_live);
      while (mask) {
        const int l = __ffs(mask) - 1;
        mask &= mask - 1;
        const uint32_t qa = __shfl_sync(kFull, sa, l);
        const uint32_t qb = __shfl_sync(kFull, sb, l);
        const uint32_t qc = __shfl_sync(kFull, sc, l);
        if (live_s && (src_s < s || l < lane)) {
          if (a == qa) { pa_seen = true; ++pairs; }
          if (b == qb) { pb_seen = true; ++pairs; }
          if (c == qc) { pc_seen = true; ++pairs; }
        }
      }
    }
    if (live_s) {
      lo_da += int(pa_seen);
      lo_db += int(pb_seen);
      lo_dc += int(pc_seen);
      lo_fd += pairs;
    }
  }
  (void)rank;
  a_orb2 = __reduce_add_sync(kFull, lo_ao2);
  b_orb2 = __reduce_add_sync(kFull, lo_bo2);
  a_hyp_o5 = __reduce_add_sync(kFull, lo_ah5);
  b_hyp_o5 = __reduce_add_sync(kFull, lo_bh5);
  ell_o36 = __reduce_add_sync(kFull, lo_ell);
  dup_a = __reduce_add_sync(kFull, lo_da);
  dup_b = __reduce_add_sync(kFull, lo_db);
  dup_c = __reduce_add_sync(kFull, lo_dc);
  flip_deg = __reduce_add_sync(kFull, lo_fd);
}

__device__ __forceinline__ bool check_c32_exact_sig(
    int rank, int a_orb2, int b_orb2, int a_hyp_o5, int b_hyp_o5, int ell_o36,
    int dup_a, int dup_b, int dup_c, int flip_deg) {
  if (rank != 32 || ell_o36 != 0 || dup_c != 0 || flip_deg != 3) return false;
  const bool b_dup_half = (dup_a == 0 && dup_b == 3 && a_orb2 == 32 && b_orb2 == 28 && b_hyp_o5 == 3);
  const bool a_dup_half = (dup_a == 3 && dup_b == 0 && b_orb2 == 32 && a_orb2 == 28 && a_hyp_o5 == 3);
  return b_dup_half || a_dup_half;
}

__device__ __forceinline__ int compute_alg_score_or(
    int b_hyp_o5, int a_orb2, int b_orb2, int flip_deg, int dup_a) {
  return 10 * b_hyp_o5 + 4 * (a_orb2 - b_orb2) - 2 * flip_deg - 4 * dup_a;
}

__device__ __forceinline__ int compute_escape_score(
    int rank, int a_hyp_o5, int b_hyp_o5, int ell_o36, bool is_c32_sig) {
  const int ell_capped = ell_o36 < 12 ? ell_o36 : 12;
  const bool sym_pure_orb2 = (a_hyp_o5 == 0 && b_hyp_o5 == 0 && ell_o36 == 0);
  int sc = -40 * rank + 35 * ell_capped + (ell_o36 > 0 ? 120 : 0) + 12 * a_hyp_o5;
  if (sym_pure_orb2) sc -= 250;
  if (is_c32_sig) sc -= 400;
  return sc;
}

template <int S, bool GuardLaunch=false>
__global__ void __launch_bounds__(32 * kWarpsPerBlock, 3)
ss4_walk_kernel(FgSs4Params p, Ss4DevState st, unsigned long long steps) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int lane = threadIdx.x & 31;
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (w >= static_cast<int>(p.walks)) return;

  const size_t base = static_cast<size_t>(w) * S * 3 * 32;
  SmemStore<uint32_t, S> t;
  t.p = reinterpret_cast<uint32_t*>(smem_raw) + (threadIdx.x >> 5) * (S * 3 * 32) + lane;
#pragma unroll
  for (int s = 0; s < S; ++s)
#pragma unroll
    for (int c = 0; c < 3; ++c) t.put(s, c, st.terms[base + (s * 3 + c) * 32 + lane]);

  uint32_t live = live_mask<uint32_t, S>(t);
  constexpr uint32_t kAllSlots = 0xffffffffu >> (32 - S);

  unsigned long long ls = st.lane_rng[w * 32 + lane];
  unsigned long long ws = st.warp_rng[w];
  int rank = st.rank[w];
  int best = st.best_rank[w];
  uint32_t since = static_cast<uint32_t>(st.since[w]);
  uint32_t stag = static_cast<uint32_t>(st.since[w] >> 32);
  uint32_t trap_stall = st.trap_stall[w];
  uint32_t protect_rem = st.protect_rem[w];
  uint32_t bridge_age = st.bridge_age[w];
  uint8_t bridge_active = st.bridge_active[w];

  const bool is_escape = static_cast<uint32_t>(w) >= p.exploit_walks;
  const bool is_preserve = is_escape && ((p.ss4_flags & kSs4EllipticPreserve) != 0) &&
                           (p.preserve_walks > 0u) &&
                           (static_cast<uint32_t>(w) >= p.walks - p.preserve_walks);
  const bool use_groups = (p.flags & kGroupReduce) != 0;
  const bool cyclic = (p.flags & kCyclic) != 0;
  const bool shuffle = (p.flags & kShuffle) != 0;
  const bool burst_plus = (p.flags & kBurstPlus) != 0;
  const bool auto_probe = (p.flags & kAutoProbe) != 0;
  const bool anchor_drift = ((p.flags & kAnchorDrift) != 0) && ((w & 7) != 0);
  const bool plus_filter = (p.ss4_flags & kSs4PlusFilter) != 0;
  const bool elliptic_bridge_en = is_escape && ((p.ss4_flags & kSs4EllipticBridge) != 0);
  const bool trap_breaker_en = (p.ss4_flags & kSs4TrapBreaker) != 0 && (p.trap_stall_steps > 0u);
  const bool tau_restart_en = is_escape && ((p.ss4_flags & kSs4TauRestart) != 0);
  const bool skip_c32_plus = (p.ss4_flags & (kSs4PlusFilter | kSs4SkipC32Plus)) != 0;

  const int target = static_cast<int>(p.target);
  const int slack = static_cast<int>(p.slack);
  const bool check_found = target > 0;

  struct {
    uint32_t flips, misses, plus, resets, reductions, groups;
    uint32_t plus_accepted, plus_rejected, c32_plus_skipped;
    uint32_t bridge_2to4_injected, bridge_2to4_survived_100steps;
    uint32_t trap_breaks_bridge, trap_breaks_restart, tau_restarts;
    uint32_t stall_events, stall_steps_max;
    unsigned long long stall_steps_sum;
  } cnt = {};

  int cur_ahyp = 0, cur_bhyp = 0, cur_ell = 0;
  auto recompute_orbits = [&]() {
    int la = 0, lb = 0, le = 0;
#pragma unroll
    for (int s = 0; s < S; ++s) {
      if ((live >> s) & 1u) {
        const uint8_t oa = kSs4OrbitLut[t.at(s, 0) & 1023u];
        const uint8_t ob = kSs4OrbitLut[t.at(s, 1) & 1023u];
        la += (oa == 5u);
        lb += (ob == 5u);
        le += is_elliptic_orb(oa) + is_elliptic_orb(ob);
      }
    }
    cur_ahyp = __reduce_add_sync(kFull, la);
    cur_bhyp = __reduce_add_sync(kFull, lb);
    cur_ell = __reduce_add_sync(kFull, le);
  };
  recompute_orbits();

  auto record_stall = [&](uint32_t dur) {
    if (dur == 0u) return;
    ++cnt.stall_events;
    cnt.stall_steps_sum += dur;
    if (dur > cnt.stall_steps_max) cnt.stall_steps_max = dur;
    if (lane == 0) {
      atomicAdd(&st.stall_hist[stall_bucket(dur)], 1ULL);
      atomicAdd(&st.trace->stalls[dur < kSs4StallBins ? dur : kSs4StallBins - 1], 1ULL);
    }
  };

  auto warp_nnz = [&]() -> int {
    int n = 0;
#pragma unroll
    for (int s = 0; s < S; ++s) {
      if ((live >> s) & 1u) n += __popc(t.at(s, 0)) + __popc(t.at(s, 1)) + __popc(t.at(s, 2));
    }
    return __reduce_add_sync(kFull, n);
  };

  auto kill = [&](int L, int s) {
    if (lane == L) {
      t.put_term(s, Tri<uint32_t>{0u, 0u, 0u});
      live &= ~(1u << s);
    }
  };

  auto settle = [&](int L, int s) {
    for (int guard = 0; guard < 4 * S * 32; ++guard) {
      const Tri<uint32_t> q = bcast_term<uint32_t>(t, s, L);
      if ((q.a | q.b | q.c) == 0u) return;
      if (q.a == 0u || q.b == 0u || q.c == 0u) {
        kill(L, s);
        --rank;
        ++cnt.reductions;
        return;
      }
      int h = -1, g = 0;
#pragma unroll
      for (int i = 0; i < S; ++i) {
        const bool self = (lane == L) && (i == s);
        if (h < 0 && !self && ((live >> i) & 1u)) {
          const bool e0 = t.at(i, 0) == q.a;
          const bool e1 = t.at(i, 1) == q.b;
          const bool e2 = t.at(i, 2) == q.c;
          if (int(e0) + int(e1) + int(e2) >= 2) {
            h = i;
            g = !e0 ? 0 : (!e1 ? 1 : 2);
          }
        }
      }
      const uint32_t hb = __ballot_sync(kFull, h >= 0);
      if (!hb) return;
      const int z = __ffs(hb) - 1;
      const int hz = __shfl_sync(kFull, h, z);
      const int gz = __shfl_sync(kFull, g, z);
      kill(L, s);
      if (lane == z) t.xr(hz, gz, q.get(gz));
      --rank;
      ++cnt.reductions;
      L = z;
      s = hz;
    }
  };

  // Back up live slots only on paths which can merge terms. A merge can
  // cascade into untouched lanes, so a two-term undo log would be insufficient.
  struct Backup {
    Tri<uint32_t> terms[S];
    uint32_t mask, reductions;
    int length, ell;
  };
  auto checkpoint = [&](Backup& b) {
#pragma unroll
    for (int i=0; i<S; i++) b.terms[i] = t.term(i);
    b.mask = live;
    b.length = rank;
    b.ell = cur_ell;
    b.reductions = cnt.reductions;
  };
  const unsigned stream = !is_escape ? 0u : (is_preserve ? 2u : 1u);
  auto count = [&](int field) {
    if (lane==0) atomicAdd(&st.trace->flow[stream][field], 1ULL);
  };
  auto guarded = [&]() { return cur_ell > 0 && (is_preserve || protect_rem > 0); };
  // Compile out all extra checks on launches without an active guard.
  // Only fully settled moves are candidates for rejection. Keep the
  // original elliptic rule independent and never veto a 32 or better here.
  uint32_t left = 0;
  if constexpr (GuardLaunch) {
    if (lane==0) {
      auto& g=st.guards[w];
      if (g.remaining && g.generation!=st.lineage[w].generation) {
        g.reason=Replaced;
        g.length=rank;
        g.remaining=0;
      }
      left=g.remaining;
    }
    left=__shfl_sync(kFull,left,0);
  }
  auto finish_guard = [&](GuardExit reason) {
    if (!left) return;
    if (lane==0) {
      auto& g=st.guards[w];
      g.reason=reason;
      g.remaining=0;
      g.length=rank;
    }
    left=0;
  };
  auto loses_trace = [&]() {
    if (!left || rank<=32) return false;
    bool kept=false;
#pragma unroll
    for (int i=0;i<S;i++) {
      const auto a=t.term(i);
#pragma unroll
      for (int j=0;j<3;j++) {
        const auto* u=st.guards[w].term[j];
        kept |= ((live>>i)&1u) && a.a==u[0] && a.b==u[1] && a.c==u[2];
      }
    }
    if (__any_sync(kFull,kept)) return false;
    if (lane==0) ++st.guards[w].vetoes;
    return true;
  };
  auto forbidden = [&](int old_ell) {
    // A real, fully settled target always wins. The time window protects
    // multiplicity, then preserve walkers retain at least one elliptic factor.
    return !(check_found && rank <= target) &&
           ((protect_rem && cur_ell < old_ell) || (is_preserve && cur_ell == 0));
  };
  auto rollback_if_needed = [&](const Backup& b) {
    const bool ell_veto=b.ell>0 && forbidden(b.ell);
    if (!ell_veto && !loses_trace()) return false;
#pragma unroll
    for (int i=0; i<S; i++) t.put_term(i,b.terms[i]);
    live = b.mask;
    rank = b.length;
    cnt.reductions = b.reductions;
    recompute_orbits();
    if (ell_veto) count(Rejected);
    return true;
  };

  // One dedicated mailbox per possible arrival in this launch. A warp
  // stops after its first elliptic 33, before plateau or burst handling.
  unsigned park_slot = ~0u;
  unsigned long long tick = 0;
  // After the ordinary queues: W parked events, optionally W aligned
  // origins for the host and W persistent walker-local episode starts.
  constexpr unsigned mailbox = kEventQueues*kEventCapacity;
  const bool trace_origins = st.parked && (p.ss4_flags & kSs4TraceOrigins);
  auto snapshot = [&](Ss4Event& ev, int old_rank, int old_ell, unsigned op) {
    if (lane==0) {
      const auto id=st.lineage[w];
      ev.step=st.step_base+tick;
      ev.episode=id.episode;
      ev.walk=w; ev.generation=id.generation; ev.parent=id.parent;
      ev.parent_generation=id.parent_generation; ev.stream=stream; ev.op=op;
      ev.before=old_rank; ev.after=rank; ev.ell_before=old_ell; ev.ell_after=cur_ell;
    }
#pragma unroll
    for (int i=0;i<S;i++)
#pragma unroll
      for (int c=0;c<3;c++) ev.data[(i*3+c)*32+lane]=t.at(i,c);
  };
  auto start_origin = [&](int before, int ell, unsigned op) {
    snapshot(st.events[mailbox+2*p.walks+w], before, ell, op);
  };
  // A launch boundary does not end an episode. Host starts, clones and
  // replacements have a new generation even when their rank is unchanged.
  if (trace_origins && rank==34 && cur_ell>0) {
    const auto& active = st.events[mailbox+2*p.walks+w];
    int fresh = 0;
    if (lane==0) fresh = active.after!=34 ||
        active.generation!=st.lineage[w].generation || active.episode!=st.lineage[w].episode;
    if (__shfl_sync(kFull,fresh,0)) start_origin(0,0,5);
  }
  auto changed = [&](int old_rank, int old_ell, unsigned op) {
    if (old_rank == rank && (old_ell>0)==(cur_ell>0)) return;
    if (rank<=32) finish_guard(AtLowRank);
    else if (rank==33 && cur_ell>0 && st.parked) finish_guard(AtE33);
    if (old_ell && !cur_ell) {
      if (is_preserve && !(check_found && rank<=target)) count(HardViolations);
      if (bridge_active && !(bridge_age & kLost)) { count(LostBridge); bridge_age |= kLost; }
    }
    const bool was34 = old_rank==34 && old_ell>0;
    const bool now34 = rank==34 && cur_ell>0;
    if (was34 && !now34) {
      count(rank<=31 ? DownTarget : (!cur_ell ? Lost34 : (rank==33 ? Down33 : (rank==32 ? Down32 : Up34))));
    }
    if (!was34 && now34) {
      count(Enter34);
      if (op==3) count(Bridge34);
      if (lane==0) ++st.lineage[w].episode;
      if (trace_origins) start_origin(old_rank,old_ell,op);
    }
    if (rank>34 || (rank>32 && !cur_ell)) return;
    unsigned bucket = rank<=31 ? 0u : (rank==32 ? 1u : (rank==33 ? 2u : 3u));
    if (rank==32 && !cur_ell) {
      int a,b,h,g,z,x,y,c,d;
      compute_warp_ss4_metrics<S>(t,live,rank,lane,a,b,h,g,z,x,y,c,d);
      if (check_c32_exact_sig(rank,a,b,h,g,z,x,y,c,d)) bucket=4;
    }
    bucket+=5*stream;
    unsigned long long slot=0;
    if (rank == 33 && st.parked) {
      count(Parked33);
      if (lane == 0) park_slot = atomicAdd(st.parked, 1u);
      park_slot = __shfl_sync(kFull, park_slot, 0);
      if (park_slot >= p.walks) return; // host rejects any overflow
      slot = mailbox + park_slot;
      if (trace_origins) {
        auto& dst = st.events[slot+p.walks];
        if (was34) {
          __syncwarp(kFull);
          const auto& src = st.events[mailbox+2*p.walks+w];
          if (lane==0) {
            dst.step=src.step; dst.walk=src.walk; dst.generation=src.generation;
            dst.parent=src.parent; dst.parent_generation=src.parent_generation;
            dst.stream=src.stream; dst.op=src.op; dst.before=src.before; dst.after=src.after;
            dst.ell_before=src.ell_before; dst.ell_after=src.ell_after; dst.episode=src.episode;
          }
#pragma unroll
          for (int j=0;j<3*S;j++) dst.data[j*32+lane]=src.data[j*32+lane];
        } else if (lane==0) {
          dst.walk=w;
          dst.after=0; // no direct E34 predecessor, ignore the rest
        }
      }
    } else {
      if (lane==0) slot=atomicAdd(&st.trace->filled[bucket],1ULL);
      slot=__shfl_sync(kFull,slot,0);
      if (slot>=kEventCapacity) return;
      slot += bucket*kEventCapacity;
    }
    snapshot(st.events[slot],old_rank,old_ell,op);
  };

  auto group_reduce = [&](uint32_t G, int s_own, int d) -> bool {
    if (!use_groups) return false;
    int g = __popc(G);
    if (g < 3) return false;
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
      const uint32_t mine = t.get(s_own, e);
      int kdep = -1;
      uint32_t dep = 0;
      uint32_t bv[kMaxGroup];
      uint32_t bm[kMaxGroup];
      int piv[kMaxGroup];
      int nb = 0;
      uint32_t rem = G;
#pragma unroll
      for (int k = 0; k < kMaxGroup; ++k) {
        if (k < g && kdep < 0) {
          const int l = __ffs(rem) - 1;
          rem &= rem - 1;
          uint32_t v = __shfl_sync(kFull, mine, l);
          uint32_t mk = 1u << k;
#pragma unroll
          for (int j = 0; j < kMaxGroup; ++j)
            if (j < nb && ((v >> piv[j]) & 1u)) { v ^= bv[j]; mk ^= bm[j]; }
          if (v == 0u) {
            dep = mk;
            kdep = k;
          } else {
            const int pv = 31 - __clz(v);
#pragma unroll
            for (int j = 0; j < kMaxGroup; ++j)
              if (j == nb) { bv[j] = v; bm[j] = mk; piv[j] = pv; }
            ++nb;
          }
        }
      }
      if (kdep >= 0) {
        const int lk = nth_bit(G, kdep);
        const uint32_t wk = __shfl_sync(kFull, t.get(s_own, f), lk);
        const bool in_g = ((G >> lane) & 1u) != 0;
        const int my_idx = __popc(G & ((1u << lane) - 1u));
        const bool upd = in_g && lane != lk && (((dep >> my_idx) & 1u) != 0);
        if (upd) t.xr(s_own, f, wk);
        if (lane == lk) {
          t.put_term(s_own, Tri<uint32_t>{0u, 0u, 0u});
          live &= ~(1u << s_own);
        }
        --rank;
        ++cnt.groups;
        uint32_t todo = __ballot_sync(kFull, upd);
        while (todo) {
          const int L = __ffs(todo) - 1;
          todo &= todo - 1;
          settle(L, __shfl_sync(kFull, s_own, L));
        }
        recompute_orbits();
        return true;
      }
    }
    return false;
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
      stag = 0;
      save_best();
      if (anchor_drift && lane == 0) st.best_nnz[w] = -1;
      if (lane == 0 && rank <= target) atomicExch(st.found, 1);
    }
  };

  auto maybe_drift = [&]() {
    if (!anchor_drift || rank != best) return;
    int bn = 0;
    if (lane == 0) bn = st.best_nnz[w];
    bn = __shfl_sync(kFull, bn, 0);
    if (bn < 0) {
      int n = 0;
#pragma unroll
      for (int s = 0; s < S; ++s) {
        n += __popc(st.best_terms[base + (s * 3 + 0) * 32 + lane]) +
             __popc(st.best_terms[base + (s * 3 + 1) * 32 + lane]) +
             __popc(st.best_terms[base + (s * 3 + 2) * 32 + lane]);
      }
      bn = __reduce_add_sync(kFull, n);
    }
    const int nnz = warp_nnz();
    if (nnz <= bn) {
      if (lane == 0) st.best_nnz[w] = nnz;
      save_best();
    } else if (lane == 0) {
      st.best_nnz[w] = bn;
    }
  };

  auto reload = [&](bool allow_tau) {
    finish_guard(Reload);
    const int prior_rank=rank, prior_ell=cur_ell;
    count(Reloaded);
    if (bridge_active) count(CancelledBridge);
    if (rank==34 && cur_ell>0) count(Reset34);
    if (lane==0) {
      auto& id=st.lineage[w];
      id.parent=w; id.parent_generation=id.generation++;
    }
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int c = 0; c < 3; ++c) t.put(s, c, st.best_terms[base + (s * 3 + c) * 32 + lane]);
    live = live_mask<uint32_t, S>(t);
    rank = best;
    stag = 0;
    trap_stall = 0;
    protect_rem = 0;
    bridge_active = 0;
    bridge_age = 0;
    if (allow_tau && tau_restart_en && ((xs(ws) & 1u) != 0u)) {
#pragma unroll
      for (int s = 0; s < S; ++s) {
        if ((live >> s) & 1u) {
          const uint32_t a = t.at(s, 0);
          const uint32_t b = t.at(s, 1);
          const uint32_t c = t.at(s, 2);
          t.put(s, 0, b);
          t.put(s, 1, a);
          t.put(s, 2, mat4_tr_u32(c));
        }
      }
      ++cnt.tau_restarts;
    }
    recompute_orbits();
    if (rank==34 && cur_ell>0) {
      count(Enter34); count(Reload34);
      if (lane==0) ++st.lineage[w].episode;
      if (trace_origins) start_origin(prior_rank,prior_ell,4);
    }
    ++cnt.resets;
  };

  // Arbitrary-Vector 2->4 Elliptic Bridge (Orbits 3 & 6):
  // Mode 0 (A): (a1,b1,c1)+(a2,b2,c2) -> (a1^v,b1,c1)+(v,b1^b2,c1)+(v,b2,c1^c2)+(a2^v,b2,c2)
  // Mode 1 (B): (a1,b1,c1)+(a2,b2,c2) -> (a1,b1^v,c1)+(a1^a2,v,c1)+(a2,v,c1^c2)+(a2,b2^v,c2)
  auto do_bridge_2to4 = [&]() -> bool {
    if (cur_ell > 0) return false;
    const int old_rank=rank;
    if (rank + 2 > best + slack || rank + 2 > 32 * S) return false;
    const int nl = __popc(live);
    const int free_tot = __reduce_add_sync(kFull, S - nl);
    const uint32_t nonempty = __ballot_sync(kFull, nl > 0);
    if (free_tot < 2 || !nonempty) return false;

    for (int tries = 0; tries < 8; ++tries) {
      const int L1 = pick(nonempty, ws);
      const uint32_t m1 = __shfl_sync(kFull, live, L1);
      const int s1 = nth_bit(m1, static_cast<int>(below(ws, __popc(m1))));
      const int L2 = pick(nonempty, ws);
      const uint32_t m2 = __shfl_sync(kFull, live, L2);
      const int s2 = nth_bit(m2, static_cast<int>(below(ws, __popc(m2))));
      if (L1 == L2 && s1 == s2) continue;

      const Tri<uint32_t> t1 = bcast_term<uint32_t>(t, s1, L1);
      const Tri<uint32_t> t2 = bcast_term<uint32_t>(t, s2, L2);
      const int mode = static_cast<int>(xs(ws) & 1u);
      const uint32_t v = static_cast<uint32_t>(kSs4EllipticVecs[below(ws, kSs4NumElliptic)]);
      if (mode == 0) {
        if (t1.b == t2.b || t1.c == t2.c || t1.a == v || t2.a == v) continue;
      } else {
        if (t1.a == t2.a || t1.c == t2.c || t1.b == v || t2.b == v) continue;
      }

      // Find two distinct free (lane, slot) placements.
      const uint32_t has_empty1 = __ballot_sync(kFull, nl < S);
      uint32_t cand1 = has_empty1 & ~((1u << L1) | (1u << L2));
      if (!cand1) cand1 = has_empty1;
      const int load1 = ((cand1 >> lane) & 1u) ? nl : 99;
      const int min_load1 = __reduce_min_sync(kFull, load1);
      const int E1 = pick(__ballot_sync(kFull, load1 == min_load1), ws);
      const int h1 = __shfl_sync(kFull, __ffs(~live & kAllSlots) - 1, E1);

      const uint32_t live_tmp = (lane == E1) ? (live | (1u << h1)) : live;
      const int nl2 = __popc(live_tmp);
      const uint32_t has_empty2 = __ballot_sync(kFull, nl2 < S);
      if (!has_empty2) return false;
      uint32_t cand2 = has_empty2 & ~((1u << L1) | (1u << L2) | (1u << E1));
      if (!cand2) cand2 = has_empty2;
      const int load2 = ((cand2 >> lane) & 1u) ? nl2 : 99;
      const int min_load2 = __reduce_min_sync(kFull, load2);
      const int E2 = pick(__ballot_sync(kFull, load2 == min_load2), ws);
      const int h2 = __shfl_sync(kFull, __ffs(~live_tmp & kAllSlots) - 1, E2);

      Tri<uint32_t> n1, n2, n3, n4;
      if (mode == 0) {
        n1 = Tri<uint32_t>{t1.a ^ v, t1.b, t1.c};
        n2 = Tri<uint32_t>{t2.a ^ v, t2.b, t2.c};
        n3 = Tri<uint32_t>{v, t1.b ^ t2.b, t1.c};
        n4 = Tri<uint32_t>{v, t2.b, t1.c ^ t2.c};
      } else {
        n1 = Tri<uint32_t>{t1.a, t1.b ^ v, t1.c};
        n2 = Tri<uint32_t>{t2.a, t2.b ^ v, t2.c};
        n3 = Tri<uint32_t>{t1.a ^ t2.a, v, t1.c};
        n4 = Tri<uint32_t>{t2.a, v, t1.c ^ t2.c};
      }

      Backup save;
      if (left) checkpoint(save);
      if (lane == L1) t.put_term(s1, n1);
      if (lane == L2) t.put_term(s2, n2);
      if (lane == E1) { t.put_term(h1, n3); live |= (1u << h1); }
      if (lane == E2) { t.put_term(h2, n4); live |= (1u << h2); }
      rank += 2;

      settle(L1, s1);
      settle(L2, s2);
      settle(E1, h1);
      settle(E2, h2);
      recompute_orbits();
      if (left && rollback_if_needed(save)) continue;

      ++cnt.bridge_2to4_injected;
      protect_rem = p.elliptic_protect_steps;
      count(Injected);
      if (bridge_active) count(ReplacedBridge);
      bridge_active = 1;
      bridge_age = bridge_tag(v,mode);
      if (!cur_ell) {count(LostBridge); bridge_age |= kLost;}
      changed(old_rank,0,3);
      trap_stall = 0u;
      return true;
    }
    return false;
  };

  auto do_plus = [&](bool allow_c32_escape = false) -> bool {
    if (rank + 1 > best + slack || rank + 1 > 32 * S) return false;
    // Skip unproductive 1-plus on C_32 signature states (Theorem 1: 100% sealed halo).
    if (!allow_c32_escape && skip_c32_plus && rank == 32 && cur_ell == 0 && (cur_bhyp == 3 || cur_ahyp == 3)) {
      int ao2, bo2, ah5, bh5, ell, da, db, dc, fd;
      compute_warp_ss4_metrics<S>(t, live, rank, lane, ao2, bo2, ah5, bh5, ell, da, db, dc, fd);
      if (check_c32_exact_sig(rank, ao2, bo2, ah5, bh5, ell, da, db, dc, fd)) {
        ++cnt.c32_plus_skipped;
        ++cnt.plus_rejected;
        return false;
      }
    }
    const int nl = __popc(live);
    const uint32_t has_empty = __ballot_sync(kFull, nl < S);
    const uint32_t nonempty = __ballot_sync(kFull, nl > 0);
    if (!has_empty || !nonempty) return false;

    const int max_tries = plus_filter ? 16 : 8;
    for (int tries = 0; tries < max_tries; ++tries) {
      int L1 = pick(nonempty, ws);
      const uint32_t m1 = __shfl_sync(kFull, live, L1);
      int s1 = nth_bit(m1, static_cast<int>(below(ws, __popc(m1))));
      int L2 = pick(nonempty, ws);
      const uint32_t m2 = __shfl_sync(kFull, live, L2);
      int s2 = nth_bit(m2, static_cast<int>(below(ws, __popc(m2))));
      if (L1 == L2 && s1 == s2) continue;

      Tri<uint32_t> x = bcast_term<uint32_t>(t, s1, L1);
      Tri<uint32_t> y = bcast_term<uint32_t>(t, s2, L2);
      if (x.a == y.a || x.b == y.b || x.c == y.c) continue;

      const uint32_t sym_r = xs(ws);
      if ((sym_r & 1u) != 0u) {
        const Tri<uint32_t> tmp = x; x = y; y = tmp;
        const int tL = L1, tS = s1; L1 = L2; s1 = s2; L2 = tL; s2 = tS;
      }
      const int P = static_cast<int>(below(ws, 3));
      const bool odd_perm = ((sym_r >> 1) & 1u) != 0u;
      const int Q = odd_perm ? (P + 2) % 3 : (P + 1) % 3;
      const int R = odd_perm ? (P + 1) % 3 : (P + 2) % 3;

      if (plus_filter) {
        const uint32_t nP = x.get(P) ^ y.get(P);
        const uint32_t nQ = x.get(Q) ^ y.get(Q);
        const uint32_t nR = x.get(R) ^ y.get(R);
        bool my_p1 = false, my_p2 = false, my_coll = false;
#pragma unroll
        for (int si = 0; si < S; ++si) {
          if (((live >> si) & 1u) == 0u) continue;
          const bool is1 = (lane == L1 && si == s1);
          const bool is2 = (lane == L2 && si == s2);
          const uint32_t ta = t.at(si, 0);
          const uint32_t tb = t.at(si, 1);
          const uint32_t tc = t.at(si, 2);
          if (!is1) {
            my_p1 |= (ta == x.a || tb == x.b || tc == x.c);
          }
          if (!is2) {
            my_p2 |= (ta == y.a || tb == y.b || tc == y.c);
          }
          if (!is1 && !is2) {
            const uint32_t tP = col3(ta, tb, tc, P);
            const uint32_t tQ = col3(ta, tb, tc, Q);
            const uint32_t tR = col3(ta, tb, tc, R);
            my_coll |= (tP == nP || tQ == nQ || tR == nR);
          }
        }
        const int paired_endpoints = int(__any_sync(kFull, my_p1)) + int(__any_sync(kFull, my_p2));
        const bool new_collision = __any_sync(kFull, my_coll);
        if (paired_endpoints == 0 && !new_collision) {
          ++cnt.plus_rejected;
          continue;
        }
      }

      auto midc = [&](int c) { return c == P ? y.get(c) : (c == Q ? (x.get(c) ^ y.get(c)) : x.get(c)); };
      const Tri<uint32_t> mid{midc(0), midc(1), midc(2)};
      uint32_t cand = has_empty & ~((1u << L1) | (1u << L2));
      if (!cand) cand = has_empty;
      const int load = ((cand >> lane) & 1u) ? nl : 99;
      const int min_load = __reduce_min_sync(kFull, load);
      const int E = pick(__ballot_sync(kFull, load == min_load), ws);
      const int hE = __shfl_sync(kFull, __ffs(~live & kAllSlots) - 1, E);
      const int prev_rank=rank, prev_ell=cur_ell;
      const bool guard=guarded() || left;
      Backup save;
      if (guard) checkpoint(save);
      if (lane == L1) t.xr(s1, P, y.get(P));
      if (lane == L2) t.xr(s2, R, x.get(R));
      if (lane == E) { t.put_term(hE, mid); live |= (1u << hE); }
      ++rank;
      settle(L1, s1);
      settle(L2, s2);
      settle(E, hE);
      recompute_orbits();
      if (guard && rollback_if_needed(save)) { count(RejectedPlus); ++cnt.plus_rejected; continue; }
      ++cnt.plus;
      ++cnt.plus_accepted;
      changed(prev_rank,prev_ell,2);
      return true;
    }
    return false;
  };

  uint32_t eff_probes = p.probes;
  uint32_t win_misses = 0u;

  for (unsigned long long step = 0; step < steps; ++step) {
    if (check_found && (step & 255u) == 0u) {
      int f = 0;
      if (lane == 0) f = *reinterpret_cast<volatile int*>(st.found);
      if (__shfl_sync(kFull, f, 0)) break;
    }
    tick=step+1;
    const auto injections_at_start = cnt.bridge_2to4_injected;
    const int step_rank0 = rank;
    const int step_best0 = best;
    const bool was_in_trap = is_escape
                                 ? (cur_ahyp == 0 && cur_bhyp == 0 && cur_ell == 0)
                                 : (cur_bhyp == 0 && cur_ell == 0);

    if (shuffle && (step & 1023u) == 1023u) {
      const uint32_t r = xs(ws);
      const int m = 1 + static_cast<int>(((r >> 16) * 31u) >> 16);
      const int nl = __popc(live);
      const int nlp = __shfl_xor_sync(kFull, nl, m);
      const uint32_t rl = ((r & 0xffffu) ^ (static_cast<uint32_t>(lane) * 0x45d9u)) & 0xffffu;
      const int ks = nl > 0 ? static_cast<int>((static_cast<unsigned long long>(rl) * nl) >> 16) : 0;
      const int ss = nl > 0 ? nth_bit(live, ks) : 0;
      const Tri<uint32_t> v = nl > 0 ? t.term(ss) : Tri<uint32_t>{0u, 0u, 0u};
      const Tri<uint32_t> u{__shfl_xor_sync(kFull, v.a, m), __shfl_xor_sync(kFull, v.b, m),
                            __shfl_xor_sync(kFull, v.c, m)};
      if (nl > 0 || nlp > 0) {
        t.put_term(ss, u);
        live = (live & ~(1u << ss)) | (static_cast<uint32_t>((u.a | u.b | u.c) != 0u) << ss);
      }
    }

    bool flipped = false;
    int dc = cyclic ? static_cast<int>(below(ws, 3)) : 0;
    const bool guard_ell = guarded();
    const uint32_t max_k = guard_ell ? (eff_probes < 12u ? 12u : eff_probes) : eff_probes;
    for (uint32_t k = 0; !flipped && k < max_k; ++k) {
      if (cyclic && k) dc = dc == 2 ? 0 : dc + 1;
      const int d = cyclic ? dc : static_cast<int>(below(ws, 3));
      const int nl = __popc(live);
      const int ks = static_cast<int>(below(ls, nl));
      const int s = nl ? nth_bit(live, ks) : 0;
      const uint32_t v = nl ? t.get(s, d) : 0u;
      const uint32_t m = __match_any_sync(kFull, v);
      const uint32_t cand = __ballot_sync(kFull, v != 0u && (m & (m - 1u)) != 0u);
      if (!cand) continue;
      const int x = pick(cand, ws);
      if (use_groups && !guard_ell) {
        const int before = rank;
        const int old_ell = cur_ell;
        Backup group_save;
        if (left) checkpoint(group_save);
        if (group_reduce(__shfl_sync(kFull, m, x), s, d)) {
          if (left && rollback_if_needed(group_save)) {
            --cnt.groups;
            continue;
          }
          changed(before,old_ell,1);
          if (rank < before) since = 0u;
          flipped = true;
          break;
        }
      }
      const uint32_t mx = __shfl_sync(kFull, m, x) & ~(1u << x);
      const int y = (mx & (mx - 1u)) == 0u ? __ffs(mx) - 1 : pick(mx, ws);
      const int sx = __shfl_sync(kFull, s, x), sy = __shfl_sync(kFull, s, y);
      const int o = static_cast<int>(xs(ws) & 1u);
      const int e = (d + 1 + o) % 3, f = (d + 2 - o) % 3;
      const bool is_x = lane == x, is_y = lane == y;
      const uint32_t got = __shfl_sync(kFull, t.get(s, is_x ? f : e), is_x ? y : x);
      const uint32_t old_v = (is_x || is_y) ? t.get(s, is_x ? e : f) : 0u;
      const uint32_t nv = (is_x || is_y) ? (old_v ^ got) : 0u;
      const uint32_t qx = __shfl_sync(kFull, nv, x), qy = __shfl_sync(kFull, nv, y);

      bool hit = false;
#pragma unroll
      for (int i = 0; i < S; ++i) {
        if (((live >> i) & 1u) == 0u) continue;
        const bool self = (is_x || is_y) && (i == s);
        if (!self && (t.col(i, e) == qx || t.col(i, f) == qy)) hit = true;
      }
      const bool would_reduce = (qx == 0u || qy == 0u || __ballot_sync(kFull, hit) != 0u);

      // would_reduce is a conservative prefilter, never a target certificate.
      int d_ahyp_me = 0, d_bhyp_me = 0, d_ell_me = 0;
      if ((is_x && e < 2) || (is_y && f < 2)) {
        const int mod_mode = is_x ? e : f;
        const uint8_t o_old = kSs4OrbitLut[old_v & 1023u];
        const uint8_t o_new = kSs4OrbitLut[nv & 1023u];
        const int ell_old = int(is_elliptic_orb(o_old));
        const int ell_new = int(is_elliptic_orb(o_new));
        d_ell_me = ell_new - ell_old;
        if (mod_mode == 0) d_ahyp_me = int(o_new == 5u) - int(o_old == 5u);
        else d_bhyp_me = int(o_new == 5u) - int(o_old == 5u);
      }
      const int prev_ell=cur_ell;
      Backup save;
      if ((guard_ell || left) && would_reduce) checkpoint(save);
      if (is_x) t.set(s, e, nv);
      if (is_y) t.set(s, f, nv);
      const int before = rank;
      if (would_reduce) {
        settle(x, sx);
        settle(y, sy);
        recompute_orbits();
        if ((guard_ell || left) && rollback_if_needed(save)) continue;
      } else {
        const int de=__reduce_add_sync(kFull,d_ell_me);
        const bool ell_veto=guard_ell && ((protect_rem && de<0) || (is_preserve && cur_ell+de<=0));
        if (ell_veto || loses_trace()) {
          if (is_x) t.set(s,e,old_v);
          if (is_y) t.set(s,f,old_v);
          if (ell_veto) count(Rejected);
          continue;
        }
        cur_ahyp += __reduce_add_sync(kFull, d_ahyp_me);
        cur_bhyp += __reduce_add_sync(kFull, d_bhyp_me);
        cur_ell += de;
      }
      ++cnt.flips;
      changed(before,prev_ell,0);
      if (rank < before) since = 0u;
      else ++since;
      flipped = true;
      break;
    }

    if (!flipped) {
      ++cnt.misses;
      ++win_misses;
      ++since;
    }
    if (auto_probe && (step & 511u) == 511u) {
      if (win_misses == 0u && eff_probes > 2u) --eff_probes;
      else if (win_misses >= 4u && eff_probes < 32u) ++eff_probes;
      win_misses = 0u;
    }

    // A settled target must not be overwritten by plateau handling.
    if (check_found && rank <= target) {
      if (rank < best) improve();
      break;
    }

    // Track stall duration inside pure Orbit-2 trap and trigger trap breaker when threshold hit.
    bool trap_broke = false;
    const bool now_in_trap = is_escape
                                 ? (cur_ahyp == 0 && cur_bhyp == 0 && cur_ell == 0)
                                 : (cur_bhyp == 0 && cur_ell == 0);
    if (rank < step_rank0 || !now_in_trap) {
      if (was_in_trap && trap_stall > 0u) {
        record_stall(trap_stall);
      }
      trap_stall = 0u;
    } else if (now_in_trap) {
      ++trap_stall;
      if (trap_breaker_en && trap_stall >= p.trap_stall_steps) {
        record_stall(trap_stall);
        trap_stall = 0u;
        since = 0u;
        if (elliptic_bridge_en && do_bridge_2to4()) {
          ++cnt.trap_breaks_bridge;
          trap_broke = true;
        } else {
          reload(true);
          count(TrapReloads);
          ++cnt.trap_breaks_restart;
          trap_broke = true;
        }
      }
    }

    if (!trap_broke && park_slot == ~0u) {
      int plus_burst = 0;
      bool reload_on_fail = false;
      if (!flipped && p.plus_denom && below(ws, p.plus_denom) == 0u) plus_burst = 1;
      if (p.plateau && since >= p.plateau) {
        since = 0u;
        ++stag;
        const uint64_t p_steps = p.plateau;
        const uint64_t stag_ceil = (320000ULL + p_steps - 1ULL) / p_steps;
        const uint32_t stag_above_lim = stag_ceil > 16ULL ? static_cast<uint32_t>(stag_ceil) : 16u;
        const uint32_t stag_best_lim = 2u * stag_above_lim;
        if (rank + 1 > best + slack || (rank > best && stag >= stag_above_lim) || stag >= stag_best_lim) {
          reload_on_fail = true;
        } else {
          const bool do_burst = (rank == best) || (burst_plus && stag >= 4u);
          plus_burst = (burst_plus && do_burst) ? (1 + static_cast<int>(below(ws, 4))) : 1;
          reload_on_fail = true;
        }
      }
      if (plus_burst > 0 || reload_on_fail) {
        bool ok = false;
        // In escape stream, inject an elliptic 2->4 bridge when hitting plateau with zero elliptic factors
        // or when sitting on a C_32 signature state.
        if (plus_burst > 0 && elliptic_bridge_en && cur_ell == 0 && (rank == 32 || (xs(ws) & 1u) == 0u)) {
          maybe_drift();
          if (do_bridge_2to4()) {
            ok = true;
          }
        }
        if (!ok && plus_burst > 0) {
          maybe_drift();
          for (int b = 0; b < plus_burst && rank + 1 <= best + slack; ++b) {
            if (do_plus(false)) {
              ok = true;
              if (rank < best || park_slot != ~0u) break;
            } else {
              // If 1-plus was skipped (e.g. C_32 signature):
              // - In escape stream: fall back to 2->4 elliptic bridge.
              // - In exploit stream: try a 2-plus escape burst (32 -> 34) instead of dead-reloading C_32!
              if (elliptic_bridge_en && do_bridge_2to4()) {
                ok = true;
              } else if (!elliptic_bridge_en && rank == 32 && rank + 2 <= best + slack) {
                if (do_plus(true)) {
                  if (rank > target && park_slot == ~0u) do_plus(true);
                  ok = true;
                }
              }
              break;
            }
          }
        }
        if (!ok && reload_on_fail) {
          // Never waste resets reloading `best_terms` onto itself when `rank == best` in exploit!
          if (rank != best || is_escape) {
            reload(true);
            if (elliptic_bridge_en && cur_ell == 0) {
              do_bridge_2to4();
            }
          }
        }
      }
    }

    // A newly injected bridge starts at age zero. Count only complete
    // iterations, including any plateau moves and reload at the end.
    if (injections_at_start == cnt.bridge_2to4_injected) {
      if (protect_rem) --protect_rem;
      if (bridge_active && ((++bridge_age & kAgeMask) == 100u)) {
        count(Measured100);
        if (cur_ell > 0) count(Present100);
        if (!(bridge_age & kLost) && cur_ell > 0) {
          ++cnt.bridge_2to4_survived_100steps;
          count(Continuous100);
        }
        const unsigned v=(bridge_age>>7)&1023u;
        const int mode=(bridge_age>>17)&1u;
        bool present=false;
#pragma unroll
        for (int s=0;s<S;++s)
          if (((live>>s)&1u) && t.get(s,mode)==v) present=true;
        if (__any_sync(kFull,present)) count(Vector100);
        bridge_active = 0u;
        bridge_age = 0u;
      }
    }
    if (rank < best) {
      improve();
    } else if (anchor_drift && step_rank0 > rank && rank == best && best == step_best0) {
      maybe_drift();
    }
    if (left==1) finish_guard(Expired);
    else if (left) --left;
    if (best <= target || park_slot != ~0u) break;
  }
  if (left && lane==0) st.guards[w].remaining=left;

  if (lane == 0 && park_slot < p.walks) {
    st.events[kEventQueues*kEventCapacity + park_slot].reserved =
        unsigned(bridge_active) | (unsigned(best) << 1);
  }

#pragma unroll
  for (int s = 0; s < S; ++s)
#pragma unroll
    for (int c = 0; c < 3; ++c) st.terms[base + (s * 3 + c) * 32 + lane] = t.at(s, c);

  st.lane_rng[w * 32 + lane] = ls;
  if (lane == 0) {
    st.warp_rng[w] = ws;
    st.rank[w] = rank;
    st.best_rank[w] = best;
    st.since[w] = static_cast<unsigned long long>(since) | (static_cast<unsigned long long>(stag) << 32);
    st.trap_stall[w] = trap_stall;
    st.protect_rem[w] = protect_rem;
    st.bridge_age[w] = bridge_age;
    st.bridge_active[w] = bridge_active;
    Ss4WalkCounters c = st.counters[w];
    c.flips += cnt.flips;
    c.misses += cnt.misses;
    c.plus += cnt.plus;
    c.resets += cnt.resets;
    c.reductions += cnt.reductions;
    c.groups += cnt.groups;
    c.plus_accepted += cnt.plus_accepted;
    c.plus_rejected += cnt.plus_rejected;
    c.c32_plus_skipped += cnt.c32_plus_skipped;
    c.bridge_2to4_injected += cnt.bridge_2to4_injected;
    c.bridge_2to4_survived_100steps += cnt.bridge_2to4_survived_100steps;
    c.trap_breaks_bridge += cnt.trap_breaks_bridge;
    c.trap_breaks_restart += cnt.trap_breaks_restart;
    c.tau_restarts += cnt.tau_restarts;
    c.stall_events += cnt.stall_events;
    c.stall_steps_sum += cnt.stall_steps_sum;
    if (cnt.stall_steps_max > c.stall_steps_max) c.stall_steps_max = cnt.stall_steps_max;
    st.counters[w] = c;
  }
}

template <int S>
__global__ void ss4_eval_metrics_kernel(FgSs4Params p, Ss4DevState st, int which_best,
                                        FgSs4WalkMetrics* out) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int lane = threadIdx.x & 31;
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (w >= static_cast<int>(p.walks)) return;

  const size_t base = static_cast<size_t>(w) * S * 3 * 32;
  const uint32_t* src = which_best ? st.best_terms : st.terms;
  SmemStore<uint32_t, S> t;
  t.p = reinterpret_cast<uint32_t*>(smem_raw) + (threadIdx.x >> 5) * (S * 3 * 32) + lane;
#pragma unroll
  for (int s = 0; s < S; ++s)
#pragma unroll
    for (int c = 0; c < 3; ++c) t.put(s, c, src[base + (s * 3 + c) * 32 + lane]);

  const uint32_t live = live_mask<uint32_t, S>(t);
  const int rank = which_best ? st.best_rank[w] : st.rank[w];
  int ao2, bo2, ah5, bh5, ell, da, db, dc, fd;
  compute_warp_ss4_metrics<S>(t, live, rank, lane, ao2, bo2, ah5, bh5, ell, da, db, dc, fd);
  if (lane == 0) {
    const bool c32_sig = check_c32_exact_sig(rank, ao2, bo2, ah5, bh5, ell, da, db, dc, fd);
    const bool pure_orb2 = (bh5 == 0 && ell == 0);
    const bool sym_pure_orb2 = (ah5 == 0 && bh5 == 0 && ell == 0);
    const bool c32_funnel = (ell == 0) && (c32_sig || (bh5 >= 1 && ao2 >= bo2));
    FgSs4WalkMetrics m{};
    m.rank = rank;
    m.best_rank = st.best_rank[w];
    m.stream = static_cast<uint32_t>(w) >= p.exploit_walks ? 1u : 0u;
    m.is_pure_orb2_trap = pure_orb2 ? 1u : 0u;
    m.is_sym_pure_orb2 = sym_pure_orb2 ? 1u : 0u;
    m.is_c32_funnel = c32_funnel ? 1u : 0u;
    m.is_c32_exact_sig = c32_sig ? 1u : 0u;
    m.bridge_active = st.bridge_active[w];
    m.a_orb2 = static_cast<uint16_t>(ao2);
    m.b_orb2 = static_cast<uint16_t>(bo2);
    m.a_hyp_o5 = static_cast<uint16_t>(ah5);
    m.b_hyp_o5 = static_cast<uint16_t>(bh5);
    m.elliptic_o36 = static_cast<uint16_t>(ell);
    m.dup_a = static_cast<uint16_t>(da);
    m.dup_b = static_cast<uint16_t>(db);
    m.dup_c = static_cast<uint16_t>(dc);
    m.flip_deg = static_cast<uint16_t>(fd);
    m.protect_rem = static_cast<uint16_t>(st.protect_rem[w] > 65535u ? 65535u : st.protect_rem[w]);
    m.alg_score_or = compute_alg_score_or(bh5, ao2, bo2, fd, da);
    m.escape_score = compute_escape_score(rank, ah5, bh5, ell, c32_sig);
    m.trap_stall = st.trap_stall[w];
    out[w] = m;
  }
}

__global__ void ss4_copy_walks_kernel(Ss4DevState st, int S, const int2* pairs, int n,
                                      int copy_from_best, int force_update_best,
                                      uint32_t init_protect_steps) {
  const int i = blockIdx.x;
  if (i >= n) return;
  const int dst = pairs[i].x, src = pairs[i].y;
  const size_t per = static_cast<size_t>(S) * 3 * 32;
  const uint32_t* src_buf = copy_from_best ? st.best_terms : st.terms;
  const int src_rank = copy_from_best ? st.best_rank[src] : st.rank[src];
  const bool upd_best = (force_update_best != 0) || (src_rank <= st.best_rank[dst]);
  for (size_t c = threadIdx.x; c < per; c += blockDim.x) {
    const uint32_t v = src_buf[src * per + c];
    st.terms[dst * per + c] = v;
    if (upd_best) {
      st.best_terms[dst * per + c] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st.rank[dst] = src_rank;
    if (upd_best) {
      st.best_rank[dst] = src_rank;
      st.best_nnz[dst] = -1;
    }
    st.since[dst] = 0ULL;
    st.trap_stall[dst] = 0u;
    st.protect_rem[dst] = init_protect_steps;
    st.bridge_age[dst] = 0u;
    st.bridge_active[dst] = 0;
    auto& id=st.lineage[dst];
    ++id.generation;
    id.parent=src;
    id.parent_generation=st.lineage[src].generation;
  }
}

template <int S>
__global__ void ss4_force_bridge_kernel(Ss4DevState st, uint32_t protect_steps,
                                        const int* walk_ids, const int* i_idx, const int* j_idx,
                                        const int* modes, const uint16_t* vecs, int n) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int k = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (k >= n) return;
  const int w = walk_ids[k];
  const int idx1 = i_idx[k];
  const int idx2 = j_idx[k];
  const int mode = modes[k];
  const uint32_t v = static_cast<uint32_t>(vecs[k]) & 1023u;

  const size_t base = static_cast<size_t>(w) * S * 3 * 32;
  SmemStore<uint32_t, S> t;
  t.p = reinterpret_cast<uint32_t*>(smem_raw) + (threadIdx.x >> 5) * (S * 3 * 32) + lane;
#pragma unroll
  for (int s = 0; s < S; ++s)
#pragma unroll
    for (int c = 0; c < 3; ++c) t.put(s, c, st.terms[base + (s * 3 + c) * 32 + lane]);

  uint32_t live = live_mask<uint32_t, S>(t);
  int rank = st.rank[w];
  constexpr uint32_t kAllSlots = 0xffffffffu >> (32 - S);

  // Locate idx1-th and idx2-th live terms in canonical slot-major order (matching fg_get_* decoding).
  int L1 = -1, s1 = -1, L2 = -1, s2 = -1;
  int seen = 0;
  for (int s = 0; s < S; ++s) {
    uint32_t m = __ballot_sync(kFull, ((live >> s) & 1u) != 0u);
    while (m) {
      const int l = __ffs(m) - 1;
      m &= m - 1u;
      if (seen == idx1) { L1 = l; s1 = s; }
      if (seen == idx2) { L2 = l; s2 = s; }
      ++seen;
    }
  }
  if (L1 < 0 || L2 < 0 || (L1 == L2 && s1 == s2) || rank + 2 > 32 * S) return;

  const int nl = __popc(live);
  const uint32_t has_empty1 = __ballot_sync(kFull, nl < S);
  if (!has_empty1) return;
  const int E1 = __ffs(has_empty1) - 1;
  const int h1 = __shfl_sync(kFull, __ffs(~live & kAllSlots) - 1, E1);
  const uint32_t live_tmp = (lane == E1) ? (live | (1u << h1)) : live;
  const uint32_t has_empty2 = __ballot_sync(kFull, __popc(live_tmp) < S);
  if (!has_empty2) return;
  const int E2 = __ffs(has_empty2) - 1;
  const int h2 = __shfl_sync(kFull, __ffs(~live_tmp & kAllSlots) - 1, E2);

  const Tri<uint32_t> t1 = bcast_term<uint32_t>(t, s1, L1);
  const Tri<uint32_t> t2 = bcast_term<uint32_t>(t, s2, L2);
  Tri<uint32_t> n1, n2, n3, n4;
  if (mode == 0) {
    n1 = Tri<uint32_t>{t1.a ^ v, t1.b, t1.c};
    n2 = Tri<uint32_t>{t2.a ^ v, t2.b, t2.c};
    n3 = Tri<uint32_t>{v, t1.b ^ t2.b, t1.c};
    n4 = Tri<uint32_t>{v, t2.b, t1.c ^ t2.c};
  } else {
    n1 = Tri<uint32_t>{t1.a, t1.b ^ v, t1.c};
    n2 = Tri<uint32_t>{t2.a, t2.b ^ v, t2.c};
    n3 = Tri<uint32_t>{t1.a ^ t2.a, v, t1.c};
    n4 = Tri<uint32_t>{t2.a, v, t1.c ^ t2.c};
  }
  if (lane == L1) t.put_term(s1, n1);
  if (lane == L2) t.put_term(s2, n2);
  if (lane == E1) { t.put_term(h1, n3); live |= (1u << h1); }
  if (lane == E2) { t.put_term(h2, n4); live |= (1u << h2); }
  rank += 2;

  auto settle_one = [&](int L, int s) {
    for (int guard = 0; guard < 4 * S * 32; ++guard) {
      const Tri<uint32_t> q = bcast_term<uint32_t>(t, s, L);
      if ((q.a | q.b | q.c) == 0u) return;
      if (q.a == 0u || q.b == 0u || q.c == 0u) {
        if (lane == L) { t.put_term(s, Tri<uint32_t>{0u, 0u, 0u}); live &= ~(1u << s); }
        --rank;
        return;
      }
      int h = -1, g = 0;
#pragma unroll
      for (int i = 0; i < S; ++i) {
        const bool self = (lane == L) && (i == s);
        if (h < 0 && !self && ((live >> i) & 1u)) {
          const bool e0 = t.at(i, 0) == q.a;
          const bool e1 = t.at(i, 1) == q.b;
          const bool e2 = t.at(i, 2) == q.c;
          if (int(e0) + int(e1) + int(e2) >= 2) {
            h = i;
            g = !e0 ? 0 : (!e1 ? 1 : 2);
          }
        }
      }
      const uint32_t hb = __ballot_sync(kFull, h >= 0);
      if (!hb) return;
      const int z = __ffs(hb) - 1;
      const int hz = __shfl_sync(kFull, h, z);
      const int gz = __shfl_sync(kFull, g, z);
      if (lane == L) { t.put_term(s, Tri<uint32_t>{0u, 0u, 0u}); live &= ~(1u << s); }
      if (lane == z) t.xr(hz, gz, q.get(gz));
      --rank;
      L = z;
      s = hz;
    }
  };
  settle_one(L1, s1);
  settle_one(L2, s2);
  settle_one(E1, h1);
  settle_one(E2, h2);

#pragma unroll
  for (int s = 0; s < S; ++s)
#pragma unroll
    for (int c = 0; c < 3; ++c) st.terms[base + (s * 3 + c) * 32 + lane] = t.at(s, c);

  if (lane == 0) {
    st.rank[w] = rank;
    st.protect_rem[w] = protect_steps;
    // This is a host-forced state, outside the autonomous bridge cohort.
    // Invalidate any prior E34 start in the same slot.
    if (st.parked) {
      auto& id=st.lineage[w];
      ++id.generation;
      id.parent=~0u;
      id.parent_generation=0;
    }
    st.bridge_active[w] = 0u;
    st.bridge_age[w] = 0u;
    st.trap_stall[w] = 0u;
  }
}

template <int S>
void launch_ss4_walk(const Ss4Handle* h, unsigned long long steps) {
  const int threads = 32 * kWarpsPerBlock;
  const int blocks = (h->p.walks + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const size_t sm = size_t(kWarpsPerBlock) * S * 3 * 32 * sizeof(uint32_t);
  if (!h->regs) {
    cudaFuncAttributes a{};
    cudaFuncGetAttributes(&a, ss4_walk_kernel<S>);
    int b = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, ss4_walk_kernel<S>, threads, sm);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    h->regs = a.numRegs;
    h->blocks_per_sm = b;
    h->sms = sms;
    h->smem_per_block = static_cast<int>(sm);
  }
  if (h->step_base < h->guard_until)
    ss4_walk_kernel<S,true><<<blocks, threads, sm>>>(h->p, ss4_dev_state(h), steps);
  else
    ss4_walk_kernel<S><<<blocks, threads, sm>>>(h->p, ss4_dev_state(h), steps);
}

}  // namespace

}  // namespace fmm_gpu

using namespace fmm_gpu;

extern "C" {

const char* fg_ss4_last_error() { return g_ss4_err; }

int fg_ss4_copy_orbit_lut(uint8_t* out_1024) {
  SS4_CK(cudaMemcpyFromSymbol(out_1024, kSs4OrbitLut, 1024));
  return 0;
}

int fg_ss4_create(const FgSs4Params* params, const uint64_t* starts, const uint32_t* start_ranks,
                  const uint32_t* start_offsets, uint32_t n_starts, void** out) {
  if (!params || params->walks == 0 || n_starts == 0) {
    snprintf(g_ss4_err, sizeof g_ss4_err, "fg_ss4_create requires walks > 0 and n_starts > 0");
    return 1;
  }
  if (params->plateau >= (1ULL << 32)) {
    snprintf(g_ss4_err, sizeof g_ss4_err, "plateau must be < 2^32");
    return 1;
  }
  cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  cudaGetLastError();

  uint32_t max_rank = 0;
  for (uint32_t k = 0; k < n_starts; ++k)
    if (start_ranks[k] > max_rank) max_rank = start_ranks[k];
  const uint32_t need = max_rank + params->slack + 2u;
  int S = 2;
  if (need > 64u) S = 3;
  if (need > 96u) {
    snprintf(g_ss4_err, sizeof g_ss4_err, "SS4 escape kernel supports rank + slack + 2 <= 96, got %u", need);
    return 1;
  }

  Ss4Handle* h = new Ss4Handle{};
  h->p = *params;
  h->S = S;
  const size_t W = h->p.walks;
  h->cells = W * static_cast<size_t>(S) * 3 * 32;

  SS4_CK(cudaMalloc(&h->terms, h->cells * sizeof(uint32_t)));
  SS4_CK(cudaMalloc(&h->best_terms, h->cells * sizeof(uint32_t)));
  SS4_CK(cudaMalloc(&h->rank, W * sizeof(int)));
  SS4_CK(cudaMalloc(&h->best_rank, W * sizeof(int)));
  SS4_CK(cudaMalloc(&h->best_nnz, W * sizeof(int)));
  SS4_CK(cudaMalloc(&h->found, sizeof(int)));
  SS4_CK(cudaMalloc(&h->since, W * sizeof(unsigned long long)));
  SS4_CK(cudaMalloc(&h->lane_rng, W * 32 * sizeof(unsigned long long)));
  SS4_CK(cudaMalloc(&h->warp_rng, W * sizeof(unsigned long long)));
  SS4_CK(cudaMalloc(&h->trap_stall, W * sizeof(uint32_t)));
  SS4_CK(cudaMalloc(&h->protect_rem, W * sizeof(uint32_t)));
  SS4_CK(cudaMalloc(&h->bridge_age, W * sizeof(uint32_t)));
  SS4_CK(cudaMalloc(&h->bridge_active, W * sizeof(uint8_t)));
  SS4_CK(cudaMalloc(&h->counters, W * sizeof(Ss4WalkCounters)));
  SS4_CK(cudaMalloc(&h->stall_hist, kSs4StallBuckets * sizeof(unsigned long long)));
  const size_t mailboxes = (params->ss4_flags & kSs4RouteC32)
      ? W * ((params->ss4_flags & kSs4TraceOrigins) ? 3 : 1) : 0;
  if (mailboxes) {
    SS4_CK(cudaMalloc(&h->parked, sizeof(unsigned)));
    SS4_CK(cudaMemset(h->parked, 0, sizeof(unsigned)));
  }
  SS4_CK(cudaMalloc(&h->events, (kEventQueues*kEventCapacity+mailboxes)*sizeof(Ss4Event)));
  SS4_CK(cudaMalloc(&h->trace,sizeof(Ss4Trace)));
  SS4_CK(cudaMalloc(&h->lineage,W*sizeof(Lineage)));

  uint32_t* host = new uint32_t[h->cells]();
  int* ranks = new int[W];
  int* nnzs = new int[W];
  unsigned long long* lr = new unsigned long long[W * 32];
  unsigned long long* wr = new unsigned long long[W];
  const bool tau_init = (h->p.ss4_flags & kSs4TauRestart) != 0;

  for (size_t w = 0; w < W; ++w) {
    const uint32_t si = static_cast<uint32_t>(w % n_starts);
    const uint32_t sr = start_ranks[si];
    const uint64_t* start = starts + start_offsets[si];
    const bool apply_tau = tau_init && (w >= h->p.exploit_walks) && ((((w - h->p.exploit_walks) / n_starts + si) & 1u) != 0u);
    int nnz = 0;
    for (uint32_t i = 0; i < sr; ++i) {
      uint32_t a = static_cast<uint32_t>(start[3 * i + 0]);
      uint32_t b = static_cast<uint32_t>(start[3 * i + 1]);
      uint32_t c = static_cast<uint32_t>(start[3 * i + 2]);
      if (apply_tau) {
        const uint32_t ta = b, tb = a;
        const uint32_t tc = (c & 0x8421u) | ((c & 0x0842u) << 3) | ((c & 0x4210u) >> 3) |
                            ((c & 0x0084u) << 6) | ((c & 0x2100u) >> 6) |
                            ((c & 0x0008u) << 9) | ((c & 0x1000u) >> 9);
        a = ta; b = tb; c = tc;
      }
      const size_t lane = i % 32, slot = i / 32;
      const size_t base = w * static_cast<size_t>(S) * 3 * 32;
      host[base + (slot * 3 + 0) * 32 + lane] = a;
      host[base + (slot * 3 + 1) * 32 + lane] = b;
      host[base + (slot * 3 + 2) * 32 + lane] = c;
      nnz += __builtin_popcount(a) + __builtin_popcount(b) + __builtin_popcount(c);
    }
    ranks[w] = static_cast<int>(sr);
    nnzs[w] = nnz;
    wr[w] = ss4_splitmix(h->p.seed * 0x100000001B3ULL ^ (w << 1) ^ 1ULL);
    for (int l = 0; l < 32; ++l) {
      lr[w * 32 + l] = ss4_splitmix(h->p.seed ^ ss4_splitmix(w * 32 + l + 0x51EDULL));
    }
  }

  SS4_CK(cudaMemcpy(h->terms, host, h->cells * sizeof(uint32_t), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(h->best_terms, host, h->cells * sizeof(uint32_t), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(h->rank, ranks, W * sizeof(int), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(h->best_rank, ranks, W * sizeof(int), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(h->best_nnz, nnzs, W * sizeof(int), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(h->lane_rng, lr, W * 32 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(h->warp_rng, wr, W * sizeof(unsigned long long), cudaMemcpyHostToDevice));
  delete[] host;
  delete[] ranks;
  delete[] nnzs;
  delete[] lr;
  delete[] wr;

  SS4_CK(cudaMemset(h->since, 0, W * sizeof(unsigned long long)));
  SS4_CK(cudaMemset(h->found, 0, sizeof(int)));
  SS4_CK(cudaMemset(h->trap_stall, 0, W * sizeof(uint32_t)));
  SS4_CK(cudaMemset(h->protect_rem, 0, W * sizeof(uint32_t)));
  SS4_CK(cudaMemset(h->bridge_age, 0, W * sizeof(uint32_t)));
  SS4_CK(cudaMemset(h->bridge_active, 0, W * sizeof(uint8_t)));
  SS4_CK(cudaMemset(h->counters, 0, W * sizeof(Ss4WalkCounters)));
  SS4_CK(cudaMemset(h->stall_hist, 0, kSs4StallBuckets * sizeof(unsigned long long)));
  SS4_CK(cudaMemset(h->trace,0,sizeof(Ss4Trace)));
  SS4_CK(cudaMemset(h->events,0,(kEventQueues*kEventCapacity+mailboxes)*sizeof(Ss4Event)));
  SS4_CK(cudaMemset(h->lineage,0,W*sizeof(Lineage)));
  h->step_base=0;

  *out = h;
  return 0;
}

int fg_ss4_slots(void* handle) { return static_cast<Ss4Handle*>(handle)->S; }

void fg_ss4_kernel_info(void* handle, int* out) {
  const Ss4Handle* h = static_cast<Ss4Handle*>(handle);
  out[0] = h->regs;
  out[1] = h->blocks_per_sm;
  out[2] = kWarpsPerBlock;
  out[3] = h->sms;
  out[4] = h->smem_per_block;
}

int fg_ss4_step(void* handle, unsigned long long steps, int* best_rank, int* best_walk,
                FgSs4Counters* total, float* ms) {
  Ss4Handle* h = static_cast<Ss4Handle*>(handle);
  if (steps >= (1ULL << 31)) {
    snprintf(g_ss4_err, sizeof g_ss4_err, "steps per launch must be < 2^31");
    return 1;
  }
  cudaEvent_t a, b;
  SS4_CK(cudaEventCreate(&a));
  SS4_CK(cudaEventCreateWithFlags(&b, cudaEventBlockingSync));
  SS4_CK(cudaEventRecord(a));
  if (h->S == 2) launch_ss4_walk<2>(h, steps);
  else if (h->S == 3) launch_ss4_walk<3>(h, steps);
  else {
    snprintf(g_ss4_err, sizeof g_ss4_err, "unsupported SS4 slot count %d", h->S);
    return 1;
  }
  SS4_CK(cudaGetLastError());
  SS4_CK(cudaEventRecord(b));
  SS4_CK(cudaEventSynchronize(b));
  SS4_CK(cudaEventElapsedTime(ms, a, b));
  h->step_base+=steps;
  SS4_CK(cudaEventDestroy(a));
  SS4_CK(cudaEventDestroy(b));

  const size_t W = h->p.walks;
  int* br = new int[W];
  Ss4WalkCounters* cs = new Ss4WalkCounters[W];
  SS4_CK(cudaMemcpy(br, h->best_rank, W * sizeof(int), cudaMemcpyDeviceToHost));
  SS4_CK(cudaMemcpy(cs, h->counters, W * sizeof(Ss4WalkCounters), cudaMemcpyDeviceToHost));
  std::memset(total, 0, sizeof(*total));
  SS4_CK(cudaMemcpy(total->stall_hist, h->stall_hist, kSs4StallBuckets * sizeof(unsigned long long),
                    cudaMemcpyDeviceToHost));
  *best_rank = br[0];
  *best_walk = 0;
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
    total->plus_accepted += cs[w].plus_accepted;
    total->plus_rejected += cs[w].plus_rejected;
    total->c32_plus_skipped += cs[w].c32_plus_skipped;
    total->bridge_2to4_injected += cs[w].bridge_2to4_injected;
    total->bridge_2to4_survived_100steps += cs[w].bridge_2to4_survived_100steps;
    total->trap_breaks_bridge += cs[w].trap_breaks_bridge;
    total->trap_breaks_restart += cs[w].trap_breaks_restart;
    total->tau_restarts += cs[w].tau_restarts;
    total->stall_events += cs[w].stall_events;
    total->stall_steps_sum += cs[w].stall_steps_sum;
    if (cs[w].stall_steps_max > total->stall_steps_max) total->stall_steps_max = cs[w].stall_steps_max;
  }
  delete[] br;
  delete[] cs;
  return 0;
}

int fg_ss4_eval_metrics(void* handle, int which_best, FgSs4WalkMetrics* out) {
  Ss4Handle* h = static_cast<Ss4Handle*>(handle);
  const size_t W = h->p.walks;
  FgSs4WalkMetrics* d_out = nullptr;
  SS4_CK(cudaMalloc(&d_out, W * sizeof(FgSs4WalkMetrics)));
  const int threads = 32 * kWarpsPerBlock;
  const int blocks = (h->p.walks + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const size_t sm = size_t(kWarpsPerBlock) * h->S * 3 * 32 * sizeof(uint32_t);
  if (h->S == 2) ss4_eval_metrics_kernel<2><<<blocks, threads, sm>>>(h->p, ss4_dev_state(h), which_best, d_out);
  else ss4_eval_metrics_kernel<3><<<blocks, threads, sm>>>(h->p, ss4_dev_state(h), which_best, d_out);
  SS4_CK(cudaGetLastError());
  SS4_CK(cudaDeviceSynchronize());
  SS4_CK(cudaMemcpy(out, d_out, W * sizeof(FgSs4WalkMetrics), cudaMemcpyDeviceToHost));
  SS4_CK(cudaFree(d_out));
  return 0;
}

int fg_ss4_get_scheme(void* handle, int which_best, int walk, uint64_t* out, uint32_t cap, uint32_t* n) {
  Ss4Handle* h = static_cast<Ss4Handle*>(handle);
  const size_t S = static_cast<size_t>(h->S), per = S * 3 * 32;
  uint32_t* buf = new uint32_t[per];
  const uint32_t* src = (which_best ? h->best_terms : h->terms) + static_cast<size_t>(walk) * per;
  SS4_CK(cudaMemcpy(buf, src, per * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  uint32_t k = 0;
  for (size_t slot = 0; slot < S; ++slot) {
    for (size_t lane = 0; lane < 32; ++lane) {
      const uint32_t a = buf[(slot * 3 + 0) * 32 + lane];
      const uint32_t b = buf[(slot * 3 + 1) * 32 + lane];
      const uint32_t c = buf[(slot * 3 + 2) * 32 + lane];
      if ((a | b | c) == 0u) continue;
      if (k < cap) {
        out[3 * k + 0] = a;
        out[3 * k + 1] = b;
        out[3 * k + 2] = c;
      }
      ++k;
    }
  }
  delete[] buf;
  *n = k;
  return 0;
}

int fg_ss4_copy_walks(void* handle, const int* pairs, int n, int copy_from_best,
                      int force_update_best, uint32_t init_protect_steps) {
  Ss4Handle* h = static_cast<Ss4Handle*>(handle);
  if (n <= 0) return 0;
  int2* d = nullptr;
  SS4_CK(cudaMalloc(&d, static_cast<size_t>(n) * sizeof(int2)));
  SS4_CK(cudaMemcpy(d, pairs, static_cast<size_t>(n) * sizeof(int2), cudaMemcpyHostToDevice));
  ss4_copy_walks_kernel<<<n, 128>>>(ss4_dev_state(h), h->S, d, n, copy_from_best,
                                    force_update_best, init_protect_steps);
  SS4_CK(cudaGetLastError());
  SS4_CK(cudaDeviceSynchronize());
  SS4_CK(cudaFree(d));
  return 0;
}

int fg_ss4_trace_guard(void* handle, int w, uint32_t* data, uint32_t steps) {
  auto* h=static_cast<Ss4Handle*>(handle);
  if (w<0 || unsigned(w)>=h->p.walks || !h->parked || (!steps && !h->guards)) {
    snprintf(g_ss4_err,sizeof(g_ss4_err),"invalid SS4 trace guard slot or mode");
    return 1;
  }
  TraceGuard g{};
  if (!steps) {
    SS4_CK(cudaMemcpy(&g,h->guards+w,sizeof(g),cudaMemcpyDeviceToHost));
    data[0]=g.generation; data[1]=g.remaining; data[2]=g.vetoes;
    data[3]=g.reason; data[4]=g.length;
    return 0;
  }
  if (!h->guards) {
    SS4_CK(cudaMalloc(&h->guards,h->p.walks*sizeof(g)));
    SS4_CK(cudaMemset(h->guards,0,h->p.walks*sizeof(g)));
  }
  Lineage id;
  SS4_CK(cudaMemcpy(&id,h->lineage+w,sizeof(id),cudaMemcpyDeviceToHost));
  g.generation=id.generation;
  g.remaining=steps;
  std::memcpy(g.term,data,sizeof(g.term));
  SS4_CK(cudaMemcpy(h->guards+w,&g,sizeof(g),cudaMemcpyHostToDevice));
  if (h->guard_until<h->step_base+steps) h->guard_until=h->step_base+steps;
  return 0;
}

int fg_ss4_replace_walks(void* handle, const int* walk_ids, const uint64_t* terms,
                         const uint32_t* ranks, const uint32_t* offsets, int n, int update_best) {
  Ss4Handle* h = static_cast<Ss4Handle*>(handle);
  if (n <= 0) return 0;
  const size_t S = static_cast<size_t>(h->S), per = S * 3 * 32;
  for (int idx = 0; idx < n; ++idx) {
    if (walk_ids[idx] < 0 || static_cast<uint32_t>(walk_ids[idx]) >= h->p.walks ||
        ranks[idx] == 0 || ranks[idx] > 32u * S) {
      snprintf(g_ss4_err, sizeof g_ss4_err, "invalid SS4 replacement index or length");
      return 1;
    }
  }
  uint32_t* buf = new uint32_t[per];
  for (int idx = 0; idx < n; ++idx) {
    const int w = walk_ids[idx];
    const uint32_t r = ranks[idx];
    const uint64_t* src = terms + offsets[idx];
    std::memset(buf, 0, per * sizeof(uint32_t));
    bool has_ell = false;
    for (uint32_t i = 0; i < r; ++i) {
      const size_t lane = i % 32, slot = i / 32;
      const uint32_t a = static_cast<uint32_t>(src[3 * i + 0]);
      const uint32_t b = static_cast<uint32_t>(src[3 * i + 1]);
      const uint32_t c = static_cast<uint32_t>(src[3 * i + 2]);
      buf[(slot * 3 + 0) * 32 + lane] = a;
      buf[(slot * 3 + 1) * 32 + lane] = b;
      buf[(slot * 3 + 2) * 32 + lane] = c;
      if (!has_ell && (host_is_elliptic(a & 1023u) || host_is_elliptic(b & 1023u))) {
        has_ell = true;
      }
    }
    SS4_CK(cudaMemcpy(h->terms + static_cast<size_t>(w) * per, buf, per * sizeof(uint32_t), cudaMemcpyHostToDevice));
    const int ri = static_cast<int>(r);
    SS4_CK(cudaMemcpy(h->rank + w, &ri, sizeof(int), cudaMemcpyHostToDevice));
    if (update_best) {
      const int neg1 = -1;
      SS4_CK(cudaMemcpy(h->best_terms + static_cast<size_t>(w) * per, buf, per * sizeof(uint32_t), cudaMemcpyHostToDevice));
      SS4_CK(cudaMemcpy(h->best_rank + w, &ri, sizeof(int), cudaMemcpyHostToDevice));
      SS4_CK(cudaMemcpy(h->best_nnz + w, &neg1, sizeof(int), cudaMemcpyHostToDevice));
    }
    const unsigned long long z64 = 0ULL;
    const uint32_t z32 = 0u;
    const uint32_t prot = has_ell ? h->p.elliptic_protect_steps : 0u;
    const uint8_t br_act = 0;
    Lineage id;
    SS4_CK(cudaMemcpy(&id,h->lineage+w,sizeof(id),cudaMemcpyDeviceToHost));
    ++id.generation; id.parent=~0u; id.parent_generation=0;
    SS4_CK(cudaMemcpy(h->lineage+w,&id,sizeof(id),cudaMemcpyHostToDevice));
    SS4_CK(cudaMemcpy(h->since + w, &z64, sizeof(unsigned long long), cudaMemcpyHostToDevice));
    SS4_CK(cudaMemcpy(h->trap_stall + w, &z32, sizeof(uint32_t), cudaMemcpyHostToDevice));
    SS4_CK(cudaMemcpy(h->protect_rem + w, &prot, sizeof(uint32_t), cudaMemcpyHostToDevice));
    SS4_CK(cudaMemcpy(h->bridge_age + w, &z32, sizeof(uint32_t), cudaMemcpyHostToDevice));
    SS4_CK(cudaMemcpy(h->bridge_active + w, &br_act, sizeof(uint8_t), cudaMemcpyHostToDevice));
  }
  delete[] buf;
  return 0;
}

int fg_ss4_force_bridge_2to4(void* handle, const int* walk_ids, const int* i_idx, const int* j_idx,
                             const int* modes, const uint16_t* vecs, int n) {
  Ss4Handle* h = static_cast<Ss4Handle*>(handle);
  if (n <= 0) return 0;
  int *dw = nullptr, *di = nullptr, *dj = nullptr, *dm = nullptr;
  uint16_t* dv = nullptr;
  SS4_CK(cudaMalloc(&dw, static_cast<size_t>(n) * sizeof(int)));
  SS4_CK(cudaMalloc(&di, static_cast<size_t>(n) * sizeof(int)));
  SS4_CK(cudaMalloc(&dj, static_cast<size_t>(n) * sizeof(int)));
  SS4_CK(cudaMalloc(&dm, static_cast<size_t>(n) * sizeof(int)));
  SS4_CK(cudaMalloc(&dv, static_cast<size_t>(n) * sizeof(uint16_t)));
  SS4_CK(cudaMemcpy(dw, walk_ids, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(di, i_idx, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(dj, j_idx, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(dm, modes, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice));
  SS4_CK(cudaMemcpy(dv, vecs, static_cast<size_t>(n) * sizeof(uint16_t), cudaMemcpyHostToDevice));
  const int threads = 32 * kWarpsPerBlock;
  const int blocks = (n + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const size_t sm = size_t(kWarpsPerBlock) * h->S * 3 * 32 * sizeof(uint32_t);
  if (h->S == 2) {
    ss4_force_bridge_kernel<2><<<blocks, threads, sm>>>(ss4_dev_state(h), h->p.elliptic_protect_steps, dw, di, dj, dm, dv, n);
  } else {
    ss4_force_bridge_kernel<3><<<blocks, threads, sm>>>(ss4_dev_state(h), h->p.elliptic_protect_steps, dw, di, dj, dm, dv, n);
  }
  SS4_CK(cudaGetLastError());
  SS4_CK(cudaDeviceSynchronize());
  SS4_CK(cudaFree(dw));
  SS4_CK(cudaFree(di));
  SS4_CK(cudaFree(dj));
  SS4_CK(cudaFree(dm));
  SS4_CK(cudaFree(dv));
  return 0;
}

int fg_ss4_take_parked_v2(void* handle, Ss4Event* out, Ss4Event* origins, size_t capacity,
                        size_t event_bytes, unsigned* n) {
  auto* h = static_cast<Ss4Handle*>(handle);
  *n = 0;
  if (!h->parked) return 0;
  SS4_CK(cudaMemcpy(n,h->parked,sizeof(*n),cudaMemcpyDeviceToHost));
  if (*n > capacity || *n > h->p.walks || event_bytes != sizeof(Ss4Event) ||
      bool(origins) != bool(h->p.ss4_flags & kSs4TraceOrigins)) {
    snprintf(g_ss4_err,sizeof(g_ss4_err),"SS4 arrival count or ABI mismatch");
    return 1;
  }
  if (*n) {
    SS4_CK(cudaMemcpy(out,h->events+kEventQueues*kEventCapacity,*n*sizeof(Ss4Event),cudaMemcpyDeviceToHost));
    if (origins) {
      SS4_CK(cudaMemcpy(origins,h->events+kEventQueues*kEventCapacity+h->p.walks,
                       *n*sizeof(Ss4Event),cudaMemcpyDeviceToHost));
    }
    SS4_CK(cudaMemset(h->parked,0,sizeof(unsigned)));
  }
  return 0;
}

int fg_ss4_drain(void* handle, Ss4Trace* trace, size_t trace_size, Ss4Event* out, size_t bytes) {
  auto* h=static_cast<Ss4Handle*>(handle);
  if (trace_size!=sizeof(Ss4Trace) || bytes!=kEventQueues*kEventCapacity*sizeof(Ss4Event)) {
    snprintf(g_ss4_err,sizeof(g_ss4_err),"SS4 event ABI mismatch");
    return 1;
  }
  SS4_CK(cudaMemcpy(trace,h->trace,sizeof(Ss4Trace),cudaMemcpyDeviceToHost));
  SS4_CK(cudaMemcpy(out,h->events,bytes,cudaMemcpyDeviceToHost));
  SS4_CK(cudaMemset(h->trace->filled,0,sizeof(trace->filled)));
  return 0;
}

void fg_ss4_destroy(void* handle) {
  Ss4Handle* h = static_cast<Ss4Handle*>(handle);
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
  cudaFree(h->trap_stall);
  cudaFree(h->protect_rem);
  cudaFree(h->bridge_age);
  cudaFree(h->bridge_active);
  cudaFree(h->counters);
  cudaFree(h->stall_hist);
  cudaFree(h->trace);
  cudaFree(h->events);
  if (h->parked) cudaFree(h->parked);
  if (h->guards) cudaFree(h->guards);
  cudaFree(h->lineage);
  delete h;
}

}  // extern "C"
