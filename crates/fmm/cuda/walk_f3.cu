#include "walk_kernel.cuh"

namespace fmm_gpu {

bool dispatch_f3(const Handle* h, unsigned long long steps) {
  if (h->p.wide == 2) {
    if (h->p.flags & kGroupReduce) run<S128, kSlots128, true, true, true, true, true, false>(h, steps);
    else run<S128, kSlots128, true, false, true, true, true, false>(h, steps);
    return true;
  }
  switch (h->S) {
#define CASE(n) case n: launch_signed_u32<n, false>(h, steps, true); return true;
    FMM_SLOTS_U32(CASE)
#undef CASE
  }
  return false;
}

}  // namespace fmm_gpu
