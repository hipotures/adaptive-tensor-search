# Does remembering earlier parents improve guided sk10 search?

**[Completed results](results/README.md)** · Nine trials on 2026-12-29. Four-parent memory increased the number of new outside children by 33.6% over guided. All trials stayed at rank 416.

**Protocol frozen before launch.** This protocol compares three CPU bank selectors for a static F₂ search. The scientific endpoint is a verified ternary witness of rank at most 415. The diagnostic question is whether avoiding short cycles increases the number of previously unseen children that introduce an AB direction.

## Evidence motivating the comparison

Reanalysis of the [previous 18 trials](../20261229-ab-bank-90m/results/README.md) using [novelty.awk](novelty.awk). Counts are summed across three independent trials per row. A child is new if its 64-bit F₂ fingerprint was absent from all selected parent and child fingerprints in earlier generations of **that trial**, across all slots. An outside child introduces a direction outside **its current parent's** AB span. These tests are independent. Unselected inputs, discarded proposals and intermediate GPU states are outside the observation set. Fingerprints ignore term order, can collide and do not identify all equivalent schemes.

| Format | Arm | Selected | New | Outside | New and outside | Adjacent reversals | Returns to last parent including gaps | Returns to older parents |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sk10 | Random | 2,505 | 2,410 | 773 | 696 | 57/1,009 | 87/1,517 | 8 |
| sk10 | Guided | 2,505 | 1,847 | 1,927 | 1,272 | 434/1,006 | 633/1,512 | 25 |
| sk9 | Random | 17,250 | 16,631 | 2,715 | 2,517 | 392/6,903 | 583/10,514 | 36 |
| sk9 | Guided | 17,250 | 15,923 | 6,649 | 5,396 | 878/6,882 | 1,257/10,477 | 70 |

Guided produced more new outside children and fewer new children overall in each of the six matched comparisons. In sk10 trial `11-sk10-guided-p2`, slot 60 alternated between `e45907b34afe9bea` and `79486171e04b8730` for five choices. All four reversals scored outside. The 25 older returns in guided sk10 were 17 at depth two and eight at depth three. Few choices may distinguish the longer memory. The old counts cannot predict the paths after a block.

```bash
set -euo pipefail
run=runs/20261229-sk10-memory
old=runs/20261229-ab-bank-90m
xz -dc "$old/results/choices.tsv.xz" | awk -f "$run/novelty.awk"
xz -dc "$old/results/choices.tsv.xz" | awk -v per_trial=1 -f "$run/novelty.awk"
```

## Intervention and controls

The [plan](plan.tsv) gives trial name, format, start, mode, seed block and seed. Each of the original sk10 seeds receives all three modes. Each mode occupies each position once. Run nine independent cold starts serially, each with 300 s of search wall time, for 45 minutes plus setup and completion overhead. Re-run the control in the same build. These seeds were used to develop the hypothesis, so this is an exploratory comparison.

* `guided` uses the existing decision rule with no exclusions.
* `guided-1` excludes the previous parent of the same slot when possible. A→B→A is a reversal.
* `guided-4` excludes the previous four parents, newest first, excluding the current scheme from this count. If all options are recent, fall back to the one-parent rule. If even that fails, use the ordinary guided winner. Never give up a verified sign transport to escape a cycle.

The [selector](../../crates/ats/src/ab_bank.rs) first reserves distinct feasible proposals in the original order and chooses the best available sign tier. It then applies the memory rule within this tier, including during the 1/8 random exploration branch. Otherwise prefer an outside direction and then lower AB overlap. All three alternatives use the same shuffle, tie breaking and proposal budget. No extra proposals on fallback. Only the chosen child updates the slot. The [bank](../../crates/ats/src/bank_run.rs) retains history over skipped generations and resets it on admission of an independent walker best. No memory passes between slots, trials or GPU walks.

Use the [same 335 signed and binary parents](../20261229-ab-bank-90m/inputs/README.md), permutation, 4,096 walkers, static arm, ternary-only harvesting at 415 and eight lift threads. [run.sh](run.sh) fixes all flags. Sample 167 parents per generation, up to six proposals each. Begin at time zero and refresh at the first eligible epoch after 60, 120, 180 and 240 s while the initial binary rank is unbeaten. Keep the existing 128-walker sample and cap admissions at 83. A strict F₂ drop disables refreshes. Ordinary verified Z_T reseeding continues. Initial pinning and binary checks precede the clock. Signed verification, selection, history accounting and refreshes are charged to the wall budget. Training is disabled.

## Analysis fixed before launch

1. Compare each memory arm with ordinary guided and compare four against one within seed. Report verified Z_T success and first hit time, then the first strict F₂ drop, best rank and nonzeros by class. Censor misses at actual search end. Report shutdown verifications, failures, incomplete trials and queue losses separately. Without verified drops the rank comparison is inconclusive. A signed equal-length parent never counts as a new lift.
2. Report both new counts above, per choice and in absolute numbers. Report adjacent reversals per linked consecutive-generation pair, then return depths per linked selection allowing gaps. A link requires the same slot and the previous child equal to the current parent without a reset. Classify by nearest match. Earlier data can only infer continuity from fingerprints. Also show longest adjacent streak, admitted walker bests, selected transports, bank overlap and proposals. If trials stop refreshing early, compare corresponding generations as well as totals.
3. Check identical starting inputs, signs, seed and generation-zero decision fingerprints within each block against each other and the archived guided bank digest. Flag any mismatch before interpreting the comparison. Report wall time, GPU kernel time, flips, bank time, verification time and lift CPU time separately. CPU work can overlap GPU work.
4. For each choice, `choice_0`, `choice_1`, `choice_4` are the local winners on the same eligible pool. These alternatives describe a single decision only. Report `memory_changed` relative to ordinary guided, `memory_relaxed` for selections within the requested exclusion window, and `one_vs_four_different` where the two memory rules disagree. If the last counter stays zero, the data show no local separation of the two rules. Treat the seed as the comparison unit. Choices within a trial are dependent.

For each reviewed attempt set `name` and `mode` from its plan row and `attempt` to its static attempt directory. Collect the following output once per trial in plan order. Keep failed attempts separate. Use a fresh file for the combined rows.

```bash
jq -nr --arg name "$name" --arg mode "$mode" -f "$run/choices.jq" "$attempt"/bank-*.json
```

The [export](choices.jq) preserves the old eight TSV columns and appends history length, return depth (zero for no match) and the three local winners. Pass the concatenated TSV to the same awk commands above. Keep bank summaries and all trial outcomes alongside the compressed TSV, including any trials with no choices.

## Offline validation and future execution

The workspace CPU tests and GPU feature compilation check passed. The optional CPU regression reconstructed the archived initial bank of seed 2026122911, including 167 transported selections and 134 outside. A local argument recorder checked all nine script invocations without executing a search. The analysis reproduced the historical table and rejected inconsistent counters and depths in synthetic tests. See the [completed report](results/README.md) for subsequent GPU and live telemetry checks.

From the ATS root with the locked workspace, Rust, Bash, jq, awk and xz, use these offline checks.

```bash
run=runs/20261229-sk10-memory
old=runs/20261229-ab-bank-90m
"$old/inputs/restore.sh" work/sk10-memory-inputs
cargo test --locked --workspace --no-default-features
ATS_SK10_PARENTS="$PWD/work/sk10-memory-inputs/sk10" cargo test --locked -p ats \
  --no-default-features archived_guided_start_matches_before_memory -- --ignored
```

For a future authorized campaign use the [previous build settings and pinned RaD catalog](../20261229-ab-bank-90m/README.md#recovery-and-reproduction) with this revision. Preserve GPU, driver, compiler, binary and source identities. Use the same historical 416 reference for every arm. Check the current catalog separately before interpreting any record. With a fresh slug, run `"$run/prepare.sh" "work/a2-sessions/$slug" work/sk10-memory-inputs work/ab-reference.json target/debug/ats` to verify the inputs and create nine isolated directories and one new ATS session. Preparation does not submit work.

Before any submission verify A2 console routing, resources, sandbox and Visualis access. Exercise the producer on an isolated spool outside the research session and validate the layout, 416 reference and 415 target. Use one A2 queue `gpu0` with `gpu-session`, in plan order, waking on the last job. Keep receipts, summaries, logs and Visualis registrations. The existing dashboard labels each bank mode. Full decision data remain local in bank JSON. Preserve signed improvements, process any offline catalog queue, verify publication receipts and independently verify promoted schemes with FMM and RaD.
