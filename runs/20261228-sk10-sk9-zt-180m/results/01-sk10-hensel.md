# Step 01 · sk10 F2 with Hensel

The [frozen protocol](../README.md) at ATS `a9339898a34538b6cf71d7736077fe580cb00317` used 15 rank-418 starts and seed 2026122851. The archived executable SHA-256 is `3c8f809e8befe9234683c41398c405d7a31989e7bc34bc21b565161dc7202209`. The sandbox manifest reported an unknown revision. The step memo and executable digest identify the build. No changes from the subsequent code review were active during this search.

A2 run `cba7e598-a13a-4655-af57-81616168cfac` in session `d62a08f2-3274-4625-b077-ab61a66a19fe` completed with exit 0 and zero OOM events. Visualis experiment `ats-b843f830ca2f4b13bca344ca3ea0e665` reported two verified reseeds. The attempt ran 1,200.063 s through search and 1,059.647 s in kernels, with 74,176,380,283 flips in 7,386 launches. The final harvest snapshot was at 1,227.071 s. Use 44.692 verified Z_T lifts/min for comparison, including the final workers.

| Rank | F2 first improvement (s) | First Z_T completion (UTC) | Tested | Verified Z_T | Minimum Z_T nnz |
|---:|---:|---|---:|---:|---:|
| 417 | 39.512 | 21:39:46.386 | 1,032 | 739 | 5,125 |
| 416 | 320.189 | 21:44:37.279 | 222 | 175 | 5,145 |

The worker pool admitted 32,631 candidates, evicted 24,037, tested 1,254 and left 7,340 untested. All tests passed general mod 4. The first 600 seconds produced 435 successes in 615 tests. The rest including shutdown produced 479 in 639 tests. Both periods were productive, with no further rank drop after 416. Queue selection and unfinished work limit any yield comparison.

The [sparsest rank-416 witness](sk10_r416_zt.scheme.txt) has SHA-256 `0d3f190c12da48623dd10a14c4106d86bc64538d11e2177311fa6af8adf71f80`. Rust FMM and RaD's independent evaluator both found 5,145 nonzeros, denominator 1 and zero mismatches. Reproduce with `fmm verify-struct sk 10 sk10_r416_zt.scheme.txt` and `python3 "$RAD/matrix-multiplication-flip-graph/catalog/verify.py" sk 10 sk10_r416_zt.scheme.txt` from this directory.

Publication from the offline sandbox was deferred. The host publisher processed all 914 pending records, including 913 superseded or tied results and one [new RaD witness](https://github.com/hipotures/rad/commit/00cbbf18b050a7e175fe5678e9d705e93aa7f015). The [catalog refresh](https://github.com/hipotures/rad/commit/41e939483ba5eb6d99e4d80ee997e5aa930e3cf1) records 416 in Z_T. The comparison continues with the original snapshot at 418.

Local logs and unpromoted witnesses remain in `work/a2-sessions/ats-sk10-sk9-zt-180m-20261228/01-sk10-hensel/work/runs/ats-7601580ba8a542d3ac62a795f006564c/`. The Git record includes the verified winner, protocol and original starts. A timed rerun can produce different trajectories.
