#ifndef FMM_MINBLOCKS
#define FMM_MINBLOCKS 6
#endif
#include "walk_kernel.cuh"

namespace fmm_gpu {

bool dispatch_f2(const Handle* h, unsigned long long steps) {
  switch (h->S) {
    case 1: launch_f2<uint32_t, 1, false>(h, steps); return true;
    case 2: launch_f2<uint32_t, 2, false>(h, steps); return true;
    case 3: launch_f2_smem_only<uint32_t, 3, false>(h, steps); return true;
    case 4: launch_f2_smem_only<uint32_t, 4, false>(h, steps); return true;
    default: return false;
  }
}

}  // namespace fmm_gpu
