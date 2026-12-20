#include "walk_kernel.cuh"

namespace fmm_gpu {

bool dispatch_zt_tabu(const Handle* h, unsigned long long steps) {
  if (h->p.wide == 2) {
    if (h->p.flags & kGroupReduce) run<S128, kSlots128, true, true, true, true, false, true>(h, steps);
    else run<S128, kSlots128, true, false, true, true, false, true>(h, steps);
    return true;
  }
  switch (h->S) {
#define CASE(n) case n: launch_signed_u32<n, true>(h, steps, false); return true;
    FMM_SLOTS_U32(CASE)
#undef CASE
  }
  return false;
}

}  // namespace fmm_gpu
