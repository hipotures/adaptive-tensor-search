# Step 03 · sk10 F2 with ternary-only lifting

Both sk10 trials reached verified ternary rank 416. The [selection rule](../README.md) chooses **ternary-only** for step 05 by verified Z_T lifts per elapsed minute. The difference was 1.08% in one pair. This supports a choice for the next search without establishing a general speed advantage. Hensel found more rank-416 lifts.

| Mode | Verified rank | Tests | Z_T lifts | At 416 | Total elapsed (s) | Z_T/min | Tests/s | Minimum nnz at 416 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Hensel](01-sk10-hensel.md) | 416 | 1,254 | 914 | 175 | 1,227.071 | 44.692 | 1.022 | 5,145 |
| Ternary only | 416 | 1,293 | 919 | 161 | 1,220.643 | 45.173 | 1.059 | 5,142 |

The [frozen protocol](../README.md) used the same executable, run script, 15 rank-418 starts, catalog, RNG seed 2026122851 and 1,200 s search budget as in step 01. The two input directories matched byte for byte. After normalizing run-specific paths, the only budget difference was `--ternary-only`. The sandbox reported an unknown source revision. The step memo pins ATS `a9339898a34538b6cf71d7736077fe580cb00317` with executable SHA-256 `3c8f809e8befe9234683c41398c405d7a31989e7bc34bc21b565161dc7202209`.

A2 run `00163f99-a4b3-46d6-a8d1-e8dabb39b122` in session `d62a08f2-3274-4625-b077-ab61a66a19fe` completed with exit 0 and zero OOM events. Visualis experiment `ats-4c931a262baa4738ac95f644c56a0351` recorded two verified reseeds. Search took 1,200.059 s including 1,059.764 s in kernels, with 74,185,001,870 flips in 7,387 launches. ATS reported 0.000173 s of search verification, 0.00158 ms for training and 9,323.775 aggregate lift CPU seconds. Both rates above include time for active workers to finish.

| Rank | F2 first improvement (s) | First Z_T completion (UTC) | Tested | Verified Z_T | Minimum Z_T nnz |
|---:|---:|---|---:|---:|---:|
| 417 | 39.503 | 22:40:44.289 | 1,064 | 758 | 5,125 |
| 416 | 320.708 | 22:45:32.751 | 229 | 161 | 5,142 |

The workers admitted 33,794 candidates, evicted 25,185, tested 1,293 and left 7,316 untested. All tests passed general mod 4. The first 600 seconds from the initial dashboard timestamp yielded 457 verified Z_T lifts in 659 tests. The remaining period including shutdown yielded 462 in 634 tests. Candidate selection and the unfinished queue limit interpretation of lift rates.

The [sparsest rank-416 witness](sk10_r416_zt_nnz5142.scheme.txt) has SHA-256 `67e278173a632ed83e60268bb8d6c546e7fa4103f0398763a061fddadca8e17e`. Rust FMM and RaD independently found 5,142 nonzeros, denominator 1 and zero mismatches. Reproduce here with `fmm verify-struct sk 10 sk10_r416_zt_nnz5142.scheme.txt` and `python3 "$RAD/matrix-multiplication-flip-graph/catalog/verify.py" sk 10 sk10_r416_zt_nnz5142.scheme.txt`. Publication was deferred in the offline sandbox. The ATS host publisher at `62da816` recorded 919 existing-bound receipts and no pending records. RaD keeps the step 01 witness because the rank is tied.

## Inputs for step 05

The two rank-416 pools shared one byte-identical scheme with fingerprint `01b02736914e6228`. The 335 remaining distinct inputs were verified and reduced with `ats reduce-mod --input FILE --ring f2 --out OUT` at `62da816`. Sorting each reduced scheme's factor triples and comparing SHA-256 digests confirmed 335 distinct supports. The [F2 starts](../seeds/sk10-r416.tar.gz) and [checksums](../seeds/sk10-r416.sha256) are sufficient to initialize the next sk10 run. From the campaign directory, with a fresh step directory in `$next`, use

```bash
mkdir -p "$next/seeds"
tar -xzf seeds/sk10-r416.tar.gz -C "$next/seeds"
manifest="$PWD/seeds/sk10-r416.sha256"
(cd "$next/seeds" && sha256sum --quiet -c "$manifest")
printf 'sk10 416 ternary 3600 2026122853\n' > "$next/step.conf"
```

Local run `ats-c514b1bfbe764478921793f3e780a086` and receipts are under `work/a2-sessions/ats-sk10-sk9-zt-180m-20261228/03-sk10-ternary/`. The adjacent local archive `03-sk10-r416-zt.jsonl.gz` preserves all 161 rank-416 ternary candidates from this step. Timed reruns can differ.
