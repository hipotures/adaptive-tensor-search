#include "walk_kernel.cuh"

namespace fmm_gpu {

bool dispatch_f2_tabu(const Handle* h, unsigned long long steps) {
  if (h->p.wide == 2) {
    launch_f2_128<true>(h, steps);
    return true;
  }
  switch (h->S) {
#define CASE(n) case n: launch_f2<uint32_t, n, true>(h, steps); return true;
    FMM_SLOTS_U32(CASE)
#undef CASE
  }
  return false;
}

}  // namespace fmm_gpu
