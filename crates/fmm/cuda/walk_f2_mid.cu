#include "walk_kernel.cuh"

namespace fmm_gpu {

bool dispatch_f2_mid(const Handle* h, unsigned long long steps) {
  if (h->p.wide == 2) {
    launch_f2_128<false>(h, steps);
    return true;
  }
  switch (h->S) {
    case 3: launch_f2_reg_only<uint32_t, 3, false>(h, steps); return true;
    case 4: launch_f2_reg_only<uint32_t, 4, false>(h, steps); return true;
    case 5: launch_f2<uint32_t, 5, false>(h, steps); return true;
    case 6: launch_f2<uint32_t, 6, false>(h, steps); return true;
    case 7: launch_f2<uint32_t, 7, false>(h, steps); return true;
    case 8: launch_f2<uint32_t, 8, false>(h, steps); return true;
    default: return false;
  }
}

}  // namespace fmm_gpu
