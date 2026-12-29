# Step 06 · sk9 search from rank 306

The search finished at **306 over F2**. All 1,157 epochs had a local and global best of 306. The lift threshold was 305, so no lift was attempted. This trial gives no estimate of the success rate of Hensel lifting at 305 and does not establish a lower bound. The best verified Z_T result in this campaign remains the [step 02 scheme](sk9_r306_zt.scheme.txt) with 3,816 nonzeros.

## Execution

The [step 04 selection](04-sk9-ternary.md) supplied 2,301 verified starts, all matching [their checksums](../seeds/sk9-r306.sha256). The [campaign launcher](../run.sh) used `sk9 306 hensel 2400 2026122854` in `step.conf`, 4,096 static walkers and an RTX 4090. The catalog reference was frozen at 310. The sandbox reported an unknown source revision. The step memo pins ATS `a9339898a34538b6cf71d7736077fe580cb00317`, binary SHA-256 `3c8f809e8befe9234683c41398c405d7a31989e7bc34bc21b565161dc7202209`.

A2 run `7248d133-ec7a-45d1-acd0-c4a884c25d61` in session `d62a08f2-3274-4625-b077-ab61a66a19fe` completed with exit 0 and zero OOM events. Visualis experiment `ats-5b37f2eb4a4045a29be35db7cbe5307f` recorded no reseeds. Its verified Z_T field remained null throughout, consistent with the empty harvest. The host publisher at `62da816` found no eligible improvements and an empty queue.

| Measurement | Result |
|---|---:|
| Search / kernel time | 2,400.011 s / 2,316.203 s |
| Kernel fraction of search time | 96.51% |
| GPU launches | 17,407 |
| Flips | 174,617,490,360 |
| Flips per search second | 72,756,948 |
| Walk resets | 390,336 |
| Search verification / training | 0.00002511 s / 0.00462 ms |
| Candidates submitted / tested / left queued | 0 / 0 / 0 |

## Evidence and reproduction

The [epoch data](06-sk9-epochs.csv) retain the elapsed search time, kernel duration, flip count and local and global best for each epoch. They omit the controller and arm diagnostics. Summing the flip counts and kernel durations reproduces the totals above. The original `epochs.jsonl` SHA-256 is `6d93bd1f32b2f17cf79768219105c031570b831be973594da1dd56fea211faa8`. Local files remain under `work/a2-sessions/ats-sk10-sk9-zt-180m-20261228/06-sk9-selected/work/runs/ats-6b44d67afb7a416795536d5ba6caf2bb/`.

Use the [frozen protocol](../README.md) with the [input extraction commands](04-sk9-ternary.md#inputs-for-step-06). A timed rerun can differ. The final and starting F2 coefficients matched exactly. The final F2 file passed `fmm verify`. Rechecking the retained Z_T witness with `fmm verify-struct sk 9 sk9_r306_zt.scheme.txt` and `python3 "$RAD/matrix-multiplication-flip-graph/catalog/verify.py" sk 9 sk9_r306_zt.scheme.txt` from this directory gave denominator 1 and zero mismatches in both validators.
