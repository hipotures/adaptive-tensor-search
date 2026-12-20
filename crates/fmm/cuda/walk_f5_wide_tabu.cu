#include "walk_kernel.cuh"

namespace fmm_gpu {

namespace {

template <typename F, int S, bool T>
void launch_f5_wide_tabu(const Handle* h, unsigned long long steps) {
  if (h->p.flags & kGroupReduce) return run<F, S, true, true, true, true, true, T>(h, steps);
  run<F, S, true, false, true, true, true, T>(h, steps);
}

}  // namespace

bool dispatch_f5_wide_tabu(const Handle* h, unsigned long long steps) {
  switch (h->S) {
#define CASE(n) case n: launch_f5_wide_tabu<F5V64, n, true>(h, steps); return true;
    FMM_SLOTS_F5(CASE)
#undef CASE
  }
  return false;
}

}  // namespace fmm_gpu
