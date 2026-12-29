# sk10 results with one or four remembered parents

**No rank drop in nine completed trials.** All remained at 416 over F₂. The catalog Z_T bound remained 416. Four-parent memory produced the most new children with an outside AB direction in every matched seed, up 33.6% over ordinary guided in total. The improvement concerns CPU bank diversity. No candidate reached the rank-415 harvest threshold, so there were no lift tests, queue losses, pending candidates, shutdown hits or catalog submissions. Both time-to-hit endpoints are right-censored at the actual search end in every trial.

## What memory changed

The [protocol](../README.md) defines a new child by the absence of its F₂ fingerprint among selected parents and children in earlier generations of the same trial. Outside means that the child introduces a direction outside **its current parent's** AB span. Each row aggregates 2,505 choices over three seeds, five generations and 167 replacements per generation.

| Mode | Outside | New | New and outside | Share of choices | Adjacent reversals | Returns to last parent including gaps | Older returns |
|---|---:|---:|---:|---:|---:|---:|---:|
| guided | 1,927 | 1,847 | 1,272 | 50.8% | 434/1,006 | 633/1,512 | 25 |
| guided-1 | 1,810 | 2,320 | 1,627 | 65.0% | 0/1,005 | 0/1,509 | 185 |
| guided-4 | 1,700 | 2,505 | 1,700 | 67.9% | 0/1,005 | 0/1,509 | 0 |

**The one-parent rule left longer cycles.** Under guided-1, 165 of the 185 repeats were returns to the second previous parent (A→B→C→A). The other 18 and two returned to depths three and four. Ordinary guided had 17, eight and zero at those depths. The longest adjacent reversal streak fell from four to zero with either memory. Slots can skip generations. The linked denominators require continuity of the intermediate child. The observations describe the bank selector only.

**The longer rule gained 73 new outside children over guided-1 (+4.5%).** It made 110 fewer outside choices in total, but none revisited an earlier fingerprint within its trial. There were only five generations, so a four-parent history could cover each entire uninterrupted slot lineage. A longer run could cycle beyond that window.

| Seed | Guided new outside | Guided-1 | Guided-4 | Gain of four over one | Admitted walker bests, in the same order |
|---|---:|---:|---:|---:|---|
| 2026122911 | 420 | 538 | 551 | +13 | 10 / 11 / 11 |
| 2026122912 | 428 | 543 | 574 | +31 | 12 / 12 / 12 |
| 2026122913 | 424 | 546 | 575 | +29 | 17 / 20 / 20 |

The generation totals for new outside children were 386, 299, 231, 198, 158 for guided, 386, 355, 327, 305, 254 for guided-1 and 386, 355, 327, 325, 307 for guided-4. Most of the incremental gain of four over one came at the final refresh (+53).

Each recorded decision also scored the other windows with the same proposals, sign tier, AB frequencies, shuffle and exploration draw. The applied rule changed the ordinary local winner 527 times under guided-1 and 597 times under guided-4. Neither needed a fallback. The one- and four-parent choices differed on 51, 185 and 139 local pools along the guided, guided-1 and guided-4 trajectories respectively. The pools diverge as the banks evolve, so those counts cannot be added to predict a new trajectory.

## Additional check across seeds

After classifying novelty within each trial, take the union of qualifying child fingerprints within each mode. This post hoc check addresses repeated discovery from shared starts. A fingerprint counts once if it qualified in any seed.

| Mode | Distinct new | Distinct new and outside | In one seed only | In two | In all three |
|---|---:|---:|---:|---:|---:|
| guided | 1,313 | 745 | 381 | 201 | 163 |
| guided-1 | 1,661 | 973 | 518 | 256 | 199 |
| guided-4 | 1,836 | 1,036 | 573 | 262 | 201 |

The last three columns partition the new outside union. Guided-4 retained a 39.1% advantage over guided after deduplication. Different 64-bit fingerprints can still represent equivalent schemes or the same AB span. Collisions are also possible. Unselected candidates and intermediate GPU states are outside this metric.

## Budget and integrity

The serial A2 session `ats-sk10-memory-20261229` (`2721430c-dfdc-4651-827d-6251d32ad45b`) ran on an RTX 4090 from 04:41:05 to 05:27:19 UTC on December 29, 2026. All nine steps exited 0 with no recorded resource errors or OOMs. A2 0.2.42 delivered the final wake on its first attempt and recorded ACKED. Nine distinct Visualis registrations matched the A2 receipts and local dashboard counters. All definitions validated and the source spool had no pending files at review.

| Mode | Wall s | Kernel s | Bank s | Flips (billions) | Eligible after dedup | Selected exact transports | Admitted / sampled | Mean final overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| guided | 900.157 | 889.442 | 5.211 | 62.173 | 14,960 | 2,458 | 39/1,536 | 0.872728 |
| guided-1 | 900.185 | 889.690 | 5.178 | 62.204 | 14,959 | 2,453 | 43/1,536 | 0.872934 |
| guided-4 | 900.216 | 889.588 | 5.189 | 62.174 | 14,959 | 2,453 | 43/1,536 | 0.872967 |

All modes screened 15,030 proposals each. Exact transport always had priority. Later inputs differed, so the number of available transports could vary. The separate verification counter totaled 0.000296 s, excluding bank checks charged to bank time. The training timer recorded 0.01526 ms across nine static trials with zero fits. Lift CPU time was zero. In 186,550,653,339 flips the walkers made 268,872,432 local reductions, including returns from higher ranks. The stored initial F₂ representatives had 5,256, 5,256 and 5,192 nonzeros by seed in every mode.

The three modes matched on generation-zero choices and bank digest within each seed. The full ordinary guided trace reproduced all 2,505 selected moves of the [earlier control](../../20261229-ab-bank-90m/results/README.md) in the original eight columns after removing trial-order prefixes. The reused seeds make this an exploratory study. There are only three matched blocks and no independent replication of the historical control trajectories.

**Recommendation.** Keep guided-4 as a reference for bank diversity. To test rank improvement, compare it with ordinary guided on fresh paired seeds and a longer horizon. Record return depths beyond four and whether new starts lead to a first strict F₂ reduction. The present data cannot establish a rank advantage. No follow-up was launched.

## Audit and reproduction

The [trial summaries](trials.json) retain run IDs, timings, rank, nonzeros, hashes, harvest counters and generation aggregates. The [compressed decision log](choices.tsv.xz) retains all 7,515 choices in the [documented order](../choices.jq). From the ATS root, run `runs/20261229-sk10-memory/analyze.sh` with Bash, jq 1.8.1, xz and awk. It uses only tracked files. The [protocol](../README.md) provides the input and build instructions. The campaign used revision `c7dfd1382b025c5910128ab0b512944688275843`, Rust 1.99.1, CUDA 13.5.79 sm_89, driver 615.71.09 and a Ryzen 7950X3D.

Full logs, uncompressed decisions, local session files, receipts, epoch traces and sampled walker schemes remain under work on the original node. Exact timing-dependent trajectories require these local files. To reproduce the two committed exports from those artifacts, use a fresh directory. The exporter checks this completed batch and rejects unexpected rank or harvest outcomes.

```bash
set -euo pipefail
run=runs/20261229-sk10-memory
slug=ats-sk10-memory-20261229
tmp=$(mktemp -d)
a2 --json session show "$slug" | jq '[.data.runs[] | {run_id,run_name,started_at,finished_at,state,exit_code,queue,no_wake,step}] | sort_by(.run_name)' > "$tmp/timing.json"
"$run/export.sh" "work/a2-sessions/$slug" "$tmp/timing.json" "$tmp/results"
cmp "$tmp/results/trials.json" "$run/results/trials.json"
cmp "$tmp/results/choices.tsv.xz" "$run/results/choices.tsv.xz"
"$run/analyze.sh" "$tmp/results"
```
