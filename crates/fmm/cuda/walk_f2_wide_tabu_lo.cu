#include "walk_kernel.cuh"

namespace fmm_gpu {

bool dispatch_f2_wide_tabu_lo(const Handle* h, unsigned long long steps) {
  switch (h->S) {
#define CASE(n) case n: launch_f2<uint64_t, n, true>(h, steps); return true;
    FMM_SLOTS_U64_LO(CASE)
#undef CASE
  }
  return false;
}

}  // namespace fmm_gpu
