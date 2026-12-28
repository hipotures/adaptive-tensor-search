# Step 02 · sk9 F2 with Hensel

The [frozen protocol](../README.md) used the 61 [sk9 starts](../seeds/sk9/) at rank 310 and RNG seed 2026122852. The goal was a verified ternary rank of 309 or lower. All start files matched the repository and all step memo checksums passed. The sandbox reported an unknown source revision. The memo pins ATS `a9339898a34538b6cf71d7736077fe580cb00317`, with executable SHA-256 `3c8f809e8befe9234683c41398c405d7a31989e7bc34bc21b565161dc7202209`. This was the same build used in step 01.

A2 run `703212cb-12cc-4f28-9cfd-28ba2c316f04` in session `d62a08f2-3274-4625-b077-ab61a66a19fe` completed with exit 0 and zero OOM events. Visualis experiment `ats-3a4f23e7a70d4d03bd0e7be58eb56e0a` recorded four verified reseeds. Search took 1,200.003 s, including 1,054.730 s in kernels and 79,716,340,745 flips across 7,929 launches. ATS reported 0.000357 s for search verification and 0.00164 ms for training. Lift workers used 9,519.351 aggregate CPU seconds. Including the last workers, elapsed time was 1,205.907 s, giving 290.172 verified Z_T lifts/min and 13.931 completed tests/s.

| Rank | F2 first improvement (s) | First Z_T completion (UTC) | Tested | Verified Z_T | Minimum Z_T nnz |
|---:|---:|---|---:|---:|---:|
| 309 | 9.271 | 22:16:04.619 | 5,025 | 1,645 | 3,771 |
| 308 | 44.927 | 22:16:44.402 | 4,230 | 1,477 | 3,723 |
| 307 | 61.196 | 22:17:12.550 | 4,306 | 1,594 | 3,752 |
| 306 | 122.228 | 22:19:09.928 | 3,239 | 1,116 | 3,816 |

The worker pool admitted 60,646 candidates, evicted 40,212, tested 16,800 and left 3,634 untested. General mod 4 passed for 16,790. ATS classified 5,832 results as Z_T and 24 further lifts as rational only. The first 600 s from the initial dashboard timestamp yielded 3,016 Z_T completions in 8,920 tests, followed by 2,816 in 7,880 tests through shutdown. These are selected tests with a finite queue. Times come from `improvements.jsonl` for F2 and the UTC completion field in `harvest/lift.jsonl` for Z_T.

The [sparsest rank-306 witness](sk9_r306_zt.scheme.txt) has SHA-256 `4115845be9750e3fa8f4aac8eef46f0985505d3589bab86710d5176375e7a668`. Both validators confirmed rank 306, 3,816 nonzeros, denominator 1 and zero mismatches. Reproduce from this directory with `fmm verify-struct sk 9 sk9_r306_zt.scheme.txt` and `python3 "$RAD/matrix-multiplication-flip-graph/catalog/verify.py" sk 9 sk9_r306_zt.scheme.txt`.

The sandbox could not reach GitHub. ATS `62da816` on the host processed all 5,856 queued records after the search. There were 5,855 existing-bound receipts and one [published RaD witness](https://github.com/hipotures/rad/commit/114095a2c6c122170908c2281964930850d6f04f). Its coefficients match the file here exactly. Each copy passed both validators. The comparison in step 04 retains the original rank-310 inputs and catalog.

Local logs and receipts are under `work/a2-sessions/ats-sk10-sk9-zt-180m-20261228/02-sk9-hensel/`, with ATS run ID `ats-f99a823337ca4c52ab70a2e8d604a9e6`. The adjacent local archive `02-sk9-r306-zt.jsonl.gz` preserves all 1,116 rank-306 ternary candidates from the queue for seed selection. Its SHA-256 is `0b1f4d62c41ae6c79fad7c9b1ccc8cd7c64275c943af4a2614bc2148e9ecd66d`. Only the winner and compact report are included here. A timed rerun can produce different trajectories.
