# Step 04 · sk9 F2 with ternary-only lifting

Both sk9 trials reached verified ternary rank 306. The [selection rule](../README.md) chooses **Hensel** for step 06. It produced 23.87% more verified Z_T lifts per elapsed minute across all tested ranks in this pair. Ternary-only completed more tests and found 69 more lifts at rank 306. The two trials followed different trajectories after reseeding, which limits generalization.

| Mode | Verified rank | Tests | Z_T lifts | At 306 | Total elapsed (s) | Z_T/min | Tests/s | Minimum nnz at 306 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Hensel](02-sk9-hensel.md) | 306 | 16,800 | 5,832 | 1,116 | 1,205.907 | 290.172 | 13.931 | 3,816 |
| Ternary only | 306 | 23,073 | 4,690 | 1,185 | 1,201.237 | 234.259 | 19.208 | 3,832 |

The run script, executable, 61 rank-310 starts, RNG seed 2026122852 and 1,200 s search budget matched step 02. The pinned input directories matched byte for byte. After normalizing run-specific paths, the only budget difference was `--ternary-only`. The sandbox reported an unknown source revision. The step memo pins ATS `a9339898a34538b6cf71d7736077fe580cb00317`, executable SHA-256 `3c8f809e8befe9234683c41398c405d7a31989e7bc34bc21b565161dc7202209`.

A2 run `6cd98e3b-2f46-4106-98ac-38f37912c6f4` in session `d62a08f2-3274-4625-b077-ab61a66a19fe` completed with exit 0 and zero OOM events. Visualis experiment `ats-8e72c678ae1a49ad8d6de8414e9f9992` recorded four verified reseeds. Search took 1,200.009 s including 1,059.956 s in kernels, with 79,649,408,046 flips across 7,945 launches. ATS reported 0.000359 s of search verification, 0.00198 ms of training and 8,182.862 aggregate lift CPU seconds. Both rates include time for active workers to finish.

| Rank | F2 first improvement (s) | First Z_T completion (UTC) | Tested | Verified Z_T | Minimum Z_T nnz |
|---:|---:|---|---:|---:|---:|
| 309 | 9.292 | 23:03:56.819 | 4,895 | 1,588 | 3,771 |
| 308 | 44.853 | 23:04:33.955 | 4,411 | 1,593 | 3,742 |
| 307 | 61.860 | 23:06:00.672 | 4,034 | 324 | 3,870 |
| 306 | 134.956 | 23:06:09.369 | 9,733 | 1,185 | 3,832 |

The worker pool admitted 61,632 candidates, evicted 38,559, tested 23,073 and left zero queued. General mod 4 passed for 23,061. The first 600 s from the initial dashboard timestamp yielded 3,337 verified Z_T lifts in 11,657 tests. The remaining period including shutdown yielded 1,353 in 11,416 tests. The share of tests at rank 306 rose from 1,350/11,657 to 8,383/11,416. Differences in the rank mix matter when interpreting aggregate success rates.

The [sparsest rank-306 witness from this trial](sk9_r306_zt_nnz3832.scheme.txt) has SHA-256 `baf016ba70d473a29a65735cd074da3fb6221908ba7c9cd3866f27a6935996c5`. FMM and RaD independently found 3,832 nonzeros, denominator 1 and zero mismatches. Reproduce here with `fmm verify-struct sk 9 sk9_r306_zt_nnz3832.scheme.txt` and `python3 "$RAD/matrix-multiplication-flip-graph/catalog/verify.py" sk 9 sk9_r306_zt_nnz3832.scheme.txt`. Publication was deferred in the offline sandbox. The ATS host publisher at `62da816` recorded 4,690 existing-bound receipts and no pending records. The step 02 witness remains the sparsest at rank 306 in this pair.

## Inputs for step 06

Before publication we saved canonical ternary schemes from both queues. All 2,301 rank-306 schemes passed their SHA-256 checks and `ats reduce-mod --input FILE --ring f2 --out OUT` at `62da816`. Sorting each reduced scheme's factor triples and comparing SHA-256 digests confirmed 2,301 distinct supports. The input filenames contain a 16-character prefix of the canonical ternary SHA-256 and the headers retain the full digest. The [F2 starts](../seeds/sk9-r306.tar.xz) fit within the 4,096 walkers. From the campaign directory, with a fresh step directory in `$next`, use

```bash
mkdir -p "$next/seeds"
tar -xJf seeds/sk9-r306.tar.xz -C "$next/seeds"
manifest="$PWD/seeds/sk9-r306.sha256"
(cd "$next/seeds" && sha256sum --quiet -c "$manifest")
printf 'sk9 306 hensel 2400 2026122854\n' > "$next/step.conf"
```

Local run `ats-0eda4aab3150445fbc167741876c0d6d` and receipts are under `work/a2-sessions/ats-sk10-sk9-zt-180m-20261228/04-sk9-ternary/`. The adjacent local archive `04-sk9-r306-zt.jsonl.gz` preserves all 1,185 rank-306 ternary candidates from this step. Timed reruns can differ.
