# Results of the paired AB comparison

**No strict rank drop in 18 completed searches.** The nine sk10 trials stayed at 416 over F₂ and the nine sk9 trials stayed at 306. All primary and secondary time-to-drop endpoints were censored. The harvest threshold was one below the initial length. Zero candidates reached it, so there were no lift tests, unfinished candidates, new Z_T witnesses or publication requests. The verified starting bounds stand. The probability of a strict drop remains unresolved.

The [frozen protocol](../README.md) ran on one RTX 4090 between 02:21:19 and 03:54:17 UTC on December 29, 2026. A2 elapsed time was 5,578 s. All 18 processes exited successfully with zero reported OOMs or resource errors. Each step had a distinct Visualis registration. The local dashboard rank, flip count and bank mode matched the trial summary. All definitions validated and the spool contained no pending measurements at review. The final A2 notification timed out during terminal delivery and was acknowledged manually. This occurred after all results were written.

## What changed

Aggregates over three seeds per row. The outside column counts selected flips introducing a direction outside the current parent's AB span, divided by all selected flips. Admitted counts distinct, mod-4-consistent walker bests accepted at refresh relative to the current bank. Both metrics can count revisits across generations.

| Format | Mode | Flips (billions) | GPU kernel s | Bank s | Outside | Admitted / sampled | Mean final overlap |
|---|---|---:|---:|---:|---:|---:|---:|
| sk10 | Baseline | 62.740 | 896.05 | 0.58 | — | — | — |
| sk10 | Random | 62.204 | 889.85 | 5.21 | 773 / 2,505 | 34 / 1,536 | 0.873264 |
| sk10 | Guided | 62.193 | 889.82 | 5.37 | 1,927 / 2,505 | 39 / 1,536 | 0.872728 |
| sk9 | Baseline | 67.329 | 893.50 | 2.76 | — | — | — |
| sk9 | Random | 65.515 | 869.72 | 24.65 | 2,715 / 17,250 | 102 / 1,536 | 0.885436 |
| sk9 | Guided | 65.514 | 869.55 | 24.75 | 6,649 / 17,250 | 163 / 1,536 | 0.882469 |

The trial clocks totaled 5,401.235 s, including 5,308.494 kernel seconds and 63.339 seconds of bank work. The separate ATS verification counter totaled 0.000449 s and excludes checks inside bank preparation. Lift CPU time and model fits were zero. There were 2,642 epochs and 385,494,759,273 flips. The 570,829,141 local reductions include returns from higher ranks.

All six matched random/guided pairs shared the same initial selected slots and parent fingerprints, proposal counts, pass counts, transport counts and available outside counts. Guided chose more outside directions and finished with lower overlap in every pair. On sk9 it admitted more walker bests in all three pairs (60 vs 30, 54 vs 35, 49 vs 37). Candidates within a run are dependent. Treat these differences as descriptive.

## Post hoc check for reversals

For each slot, compare replacements in consecutive bank generations. Require the previous child to match the current parent. Count a reversal if the new child equals the previous parent. Matching uses the 64-bit F₂ fingerprint, invariant to term ordering. It can miss equivalent schemes with different bases and has a collision risk. This measures **CPU bank choices** only. The denominator excludes unselected slots and changes of parent between selections.

| Format | Mode | Reversals / linked adjacent choices | Reversal rate | Reversals scored outside |
|---|---|---:|---:|---:|
| sk10 | Random | 57 / 1,009 | 5.65% | 50 |
| sk10 | Guided | 434 / 1,006 | 43.14% | 434 |
| sk9 | Random | 392 / 6,903 | 5.68% | 129 |
| sk9 | Guided | 878 / 6,882 | 12.76% | 831 |

A direction can be outside the current parent's span yet lead directly back to the preceding scheme. All 434 guided sk10 reversals did this. Counting the next selection even after skipped generations gives the same ordering (sk10 guided 633/1,512 vs random 87/1,517, sk9 guided 1,257/10,477 vs random 583/10,514). The screen cannot establish whether these reversals caused the rank plateau.

**Next comparison.** On sk10 first, keep the same sign priority and proposal budget. Compare guided selection with and without excluding the preceding parent when an alternative in the same sign tier is available. Preserve the original move when no eligible alternative exists and count those exceptions. Measure revisits, distinct children, elapsed time to a binary drop and verified ternary improvement. No extra trials were submitted.

## Audit

Run `runs/20261229-ab-bank-90m/analyze.sh` from the ATS root with Bash, jq 1.8.1, xz, awk and sort. It checks matching and recomputes both tables from these files without GPU access.

* [trials.json](trials.json) contains the timing and IDs, code and binary hashes, per-trial outcome, harvest counters and generation records. The starts digest hashes the jq compact JSON array of input digests including its trailing newline. The signs digest covers the pinned negative masks. Nonzeros describe the stored best F₂ representative. Ties need not be sparsity-minimal.
* [choices.tsv.xz](choices.tsv.xz) retains every selected move in generation order. The 39,510 headerless rows give trial name, generation, slot, parent fingerprint, child fingerprint, outside flag, transported flag and exploration flag. The last three fields are 0 or 1. Random selection always takes the exploration branch.

[export.sh](../export.sh) rechecks the completed batch against its manifests, local dashboard snapshots, A2 registrations, epochs and worker counters. Raw per-epoch traces, GPU return files, binaries and private receipts stay under work/a2-sessions on the original node. Exact timing-dependent trajectories require those local files. The tables above need only the committed exports. To regenerate from the original node use a fresh output directory.

```bash
slug=ats-ab-bank-90m-20261229
run=runs/20261229-ab-bank-90m
tmp=$(mktemp -d)
a2 --json session show "$slug" | jq '[.data.runs[] | {run_id,run_name,started_at,finished_at,state,exit_code,queue,no_wake,step}] | sort_by(.run_name)' > "$tmp/timing.json"
"$run/export.sh" "work/a2-sessions/$slug" "$tmp/timing.json" "$tmp/results"
cmp "$tmp/results/trials.json" "$run/results/trials.json"
cmp "$tmp/results/choices.tsv.xz" "$run/results/choices.tsv.xz"
"$run/analyze.sh" "$tmp/results"
```
