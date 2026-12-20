#include "walk_kernel.cuh"

namespace fmm_gpu {

bool dispatch_f3_tabu(const Handle* h, unsigned long long steps) {
  if (h->p.wide == 2) {
    if (h->p.flags & kGroupReduce) run<S128, kSlots128, true, true, true, true, true, true>(h, steps);
    else run<S128, kSlots128, true, false, true, true, true, true>(h, steps);
    return true;
  }
  switch (h->S) {
#define CASE(n) case n: launch_signed_u32<n, true>(h, steps, true); return true;
    FMM_SLOTS_U32(CASE)
#undef CASE
  }
  return false;
}

}  // namespace fmm_gpu
