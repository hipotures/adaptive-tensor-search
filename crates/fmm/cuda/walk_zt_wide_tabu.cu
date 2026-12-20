#include "walk_kernel.cuh"

namespace fmm_gpu {

bool dispatch_zt_wide_tabu(const Handle* h, unsigned long long steps) {
  switch (h->S) {
#define CASE(n) case n: launch_signed_wide<n, true>(h, steps, false); return true;
    FMM_SLOTS_S64(CASE)
#undef CASE
  }
  return false;
}

}  // namespace fmm_gpu
