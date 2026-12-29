# Step 05 · sk10 search from rank 416

The search finished at **416 over F2**. All 1,735 epochs had a local and global best of 416. The threshold for submitting candidates was 415, so no lift was attempted. This trial gives no estimate of the success rate of ternary lifting at 415 and does not establish a lower bound. The best verified Z_T result in this campaign remains the [step 03 scheme](sk10_r416_zt_nnz5142.scheme.txt) with 5,142 nonzeros.

## Execution

The [step 03 selection](03-sk10-ternary.md) supplied 335 verified starts, all matching [their checksums](../seeds/sk10-r416.sha256). The [campaign launcher](../run.sh) used `sk10 416 ternary 3600 2026122853` in `step.conf`, 4,096 static walkers and an RTX 4090. The catalog reference was frozen at 418. This search targeted 415 from the improved starts. The sandbox reported an unknown source revision. The step memo pins ATS `a9339898a34538b6cf71d7736077fe580cb00317`, binary SHA-256 `3c8f809e8befe9234683c41398c405d7a31989e7bc34bc21b565161dc7202209`.

A2 run `4c1e2b94-7872-4af3-a77c-781687ce7c71` in session `d62a08f2-3274-4625-b077-ab61a66a19fe` completed with exit 0 and zero OOM events. Visualis experiment `ats-928041789f134a35aef9a0e196f10287` recorded no reseeds. Its verified Z_T field remained null throughout, consistent with the empty harvest. The host publisher at `62da816` found no eligible improvements and an empty queue.

| Measurement | Result |
|---|---:|
| Search / kernel time | 3,600.108 s / 3,482.993 s |
| Kernel fraction of search time | 96.75% |
| GPU launches | 24,285 |
| Flips | 243,658,740,443 |
| Flips per search second | 67,680,947 |
| Walk resets | 562,423 |
| Search verification / training | 0.00002416 s / 0.00547 ms |
| Candidates submitted / tested / left queued | 0 / 0 / 0 |

## Evidence and reproduction

The [epoch data](05-sk10-epochs.csv) retain the elapsed search time, kernel duration, flip count and local and global best for each epoch. They omit the controller and arm diagnostics. Summing the flip counts and kernel durations reproduces the totals above. The original `epochs.jsonl` SHA-256 is `7b16dd8975ef2d0ae9be42ea1ab030f4b802c5dc107e7a3410f345df1d47b49e`. Local files remain under `work/a2-sessions/ats-sk10-sk9-zt-180m-20261228/05-sk10-selected/work/runs/ats-dbc36f378aeb4523b84992a8d658a57a/`.

Use the [frozen protocol](../README.md) with the [input extraction commands](03-sk10-ternary.md#inputs-for-step-05). A timed rerun can differ. The final and starting F2 coefficients matched exactly. The final F2 file passed `fmm verify`. Rechecking the retained Z_T witness with `fmm verify-struct sk 10 sk10_r416_zt_nnz5142.scheme.txt` and `python3 "$RAD/matrix-multiplication-flip-graph/catalog/verify.py" sk 10 sk10_r416_zt_nnz5142.scheme.txt` from this directory gave denominator 1 and zero mismatches in both validators.
