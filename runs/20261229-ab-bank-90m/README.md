# Paired AB selection for sk10 and sk9

**[Completed results](results/README.md)** · All 18 trials finished without a strict F₂ drop. Guided selection frequently reversed its preceding bank move on sk10.

**Protocol frozen before launch on 2026-12-29.** This screen follows the [F₂ search review](../../docs/reviews/20261229-f2-search/README.md) and the [December 28 runs](../20261228-sk10-sk9-zt-180m/README.md). Does choosing equal-length flips by the new directions of A ⊗ B increase the chance of a strict, verified ternary improvement over random choice?

| Format | Distinct paired parents | Start and frozen Z_T | Z_T goal | Lifting |
|---|---:|---:|---:|---|
| sk10 | 335 | 416 | ≤415 | Ternary only |
| sk9 | 2,301 | 306 | ≤305 | Hensel with ternary and rational checks |

## Design and decisions

[plan.tsv](plan.tsv) fixes the order, format, starting rank, mode, pair number and seed. Three seeds per format each receive all three treatments. Every mode occupies each position once within each format. Each cold start gets the same seed-permuted full set of verified signed and binary parents as its matched peers. The processes have independent directories and no shared search state. No learned policy or training. One GPU at a time, 18 × 300 s of search plus setup and completion overhead.

* **Baseline** keeps the original population running continuously, with the same initial permutation and signed verification as the other treatments.
* **Random** and **guided** share the initial parent sample, proposal generator, count limits, sign transport, exact checks and mod-4 screening. Both favor verified transports. Within the best available sign class, random chooses uniformly. Guided favors a direction outside the parent's AB span, then lower overlap with the other parents, with 1/8 random exploration. Later generations can diverge. See [policy details](../../docs/HARVEST.md) and [implementation](../../crates/ats/src/ab_bank.rs).
* Both replacement arms rebuild at the first eligible epoch after 60, 120, 180 and 240 s while the initial F₂ rank remains unbeaten. Up to 128 sampled walker bests of that rank may supply distinct mod-4-passing parents, capped at one quarter of the bank. This samples stored bests and can miss transient returns. After a strict binary drop, ordinary search and verified Z_T reseeding continue. Transported parents never count as new lift events.

The **primary comparison** is guided versus random, by matched seed within format. Report attainment of the Z_T goal and elapsed time to first verified hit. Report unhit trials as right-censored at actual search end, separate any verifications completed during shutdown, and show incomplete or failed trials explicitly. Baseline measures the combined effect of replacement and restarts. It cannot isolate either component. Three pairs per format are exploratory. If all trials miss, the result is inconclusive on improvement probability.

Secondary outcomes include first F₂ drop, best verified rank and nonzeros by class, sampled and admitted walker bests, unique passing proposals, selected AB novelty, overlap, flips, queue losses and timing. Separate wall, kernel, bank preparation and lift CPU seconds. File pinning and binary input prechecks precede the search clock. Bank reconstruction, signed verification, screening and refreshes are charged to it. Worker CPU time can overlap the GPU. The fixed settings are in [run.sh](run.sh). Harvesting starts at the explicit Z_T goal. Keep the frozen reference throughout, including after any improvement.

## Validation before launch

The CPU workspace suite passed 142 tests. ATS passed 87 GPU-enabled tests and the separately invoked isolated GPU harvest test. Both targeted FMM GPU tests for return sampling and multiple starts passed. Isolated Visualis fixtures passed layout checks and reported the intended catalog and target for each format.

For a reproducible check of initial selection only, use the full sk9 inputs, seed 4021, seven seconds, quantum one, no bank refresh and no catalog publication in a private spool. Random and guided both proposed 6,900 flips, passed 6,686 and transported 5,924 exactly. Both replaced 1,150 parents with verified transports. Random selected 186 outside the parent span and guided selected 637. Mean overlap went from 0.886889 to 0.886518 and 0.885547 respectively. Preparation took 2.417 and 2.355 seconds. A separate 64-parent fixture admitted two of 128 sampled walker bests on its first refresh at 5.49 s with a five-second period. These are engineering checks only.

## Recovery and reproduction

Use the Git revision in the trial manifest (implementation introduced in 848e2e0), the locked workspace, Rust 1.99.1 and CUDA 13.5.79 on an RTX 4090, driver 615.71.09. The existing sm_89 library had SHA-256 `e786a39ddccdad35d29aeb33fd74b7e1fafb20a2764e355eea92738333fcb657`. Rebuild from source if unavailable. The [signed inputs](inputs/README.md) plus the earlier binary archives suffice. The frozen [RaD catalog](https://github.com/hipotures/rad/blob/3457ae09eda2b441170cf40e8d65b0b365592fab/matrix-multiplication-flip-graph/rank-catalog.json) has SHA-256 `78a3cd81cac58ede28f63d7a31d35248f102501c9bd71c3e1a7968590bad8419`.

From the ATS root, use fresh names under work. [prepare.sh](prepare.sh) creates an 18-trial Visualis session and checks the catalog and both input manifests. It does not submit jobs.

```bash
set -euo pipefail
export CUDA_HOME=/usr/local/cuda FMM_CUDA_ARCH=sm_89
cargo build --locked -p ats --features gpu \
  --config 'profile.dev.package.fmm.opt-level=2' \
  --config 'profile.dev.package.ats.opt-level=1' \
  --config 'profile.dev.package.ats.codegen-units=128'
run=runs/20261229-ab-bank-90m
mkdir -p work/a2-sessions
gh api 'repos/hipotures/rad/contents/matrix-multiplication-flip-graph/rank-catalog.json?ref=3457ae09eda2b441170cf40e8d65b0b365592fab' \
  -H 'Accept: application/vnd.github.raw+json' > work/ab-reference.json
"$run/inputs/restore.sh" work/paired-parents
"$run/prepare.sh" work/a2-sessions/ab-replay work/paired-parents work/ab-reference.json target/debug/ats
```

The original A2 session is `ats-ab-bank-90m-20261229`. Use a fresh slug for any authorized replay. After checking availability, GPU sandbox, spool and wake routing, submit each step in order from its directory with `a2 submit --queue gpu0 --profile gpu-session --session "$slug" --name "$name" --session-dir "$PWD" --memo memo.md --no-wake -- ./run.sh`. Omit `--no-wake` for the final step. Check and retain each receipt. Never duplicate accepted steps. Live measurements use the existing Visualis spool with the latest generation in `start-bank-v1`.

Keep raw files under work/a2-sessions. Inspect the A2 summary and Visualis registration in each step, the ATS manifest and summary, and attempt logs including bank decisions and any admitted returns. There is no GPU checkpoint. Catalog publication stays enabled. Preserve new signed winners, inspect the offline queue and process pending items on the host with `target/debug/ats --root "$step" publish-catalog`. Check receipts and independently verify promoted ternary results with FMM and RaD before reporting.
