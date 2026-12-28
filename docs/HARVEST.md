# Visualis for a single ATS policy with live lifting

A finite-field trial with `--harvest-rank` and one policy gets a **Verified lifts** section. Multiple policies retain their existing comparative layout. Each point describes the current attempt. The original verified modular objective and the combined characteristic-zero counters remain available below.

- The rank chart separates verified search results, ternary lifts, other integral lifts and nonintegral rational lifts. A catalog Z_T reference is independent of the search ring. Delta is verified ternary rank minus that frozen reference. Unknown values stay blank.
- Rates use monotonic wall time between samples. Seen includes duplicates and rejected submissions. Admitted includes replacements. CPU queue excludes in-flight work. Untested at shutdown counts items still in the queue after workers join. Verified Z_T per minute is cumulative, including final CPU work.
- Success is the fraction of completed tests giving verified ternary lifts. Both the time chart and rank bars compare the full attempt with the trailing 300 seconds by completion time. Empty windows give null. The two windows coincide for the first five minutes.
- The scatter shows up to 4096 distinct verified (rank, nonzero coefficient count) pairs. The Pareto line uses all verified ternary results, including those omitted by disk write caps. Raw lift records include the verified nonzero count.
- Improvement clocks start at trial start. The modular clock resets on a verified drop and the ternary clock resets on a strict improvement over the catalog or previous better result. Without a reference the first verified ternary lift starts its clock. Reseeds count replacements of existing GPU populations, excluding initial allocations and internal walk resets.

Search samples at epoch boundaries, normally every 30 s and every 5 s for live single-policy trials of at most 60 s. Trace snapshots halve their history above 512 points. Each experiment has its own immutable definition. A2 registration uses the current run ID and the session slug. GPU budget and time spent finishing CPU tests are separate. The default queue drain limit remains 128.

## Timing, evidence and recovery

- `wall_s` in the trial result measures the search through final modular verification. `completion_wall_s` includes the harvest worker join and journal flush. The final dashboard and `diagnostics.harvester.verified_zt_per_min` use the latter denominator. `tests_per_s` uses the same interval. The legacy `lift_cpu_s` is the sum of elapsed worker times including I/O.
- `best_rank` and `time_to_target_s` refer to the search ring. `diagnostics.harvester.best_zt_rank` tracks verified ternary results. Publication checks the frozen ternary reference. The broader `best_lifted_rank` can include integral or rational results.
- Each `harvest/lift.jsonl` row records submission time in `wall_s` and elapsed completion time in `completed_wall_s`. The latter includes witness processing. `saved`, `enqueued`, `capped`, `errors` and `witness_sha256` describe persistence. The trial aggregates them under `diagnostics.harvester.persistence`. A duplicate queue entry adds no new enqueue. A failed local write does not consume a retention slot. Worker failures and write errors fail the trial and leave partial evidence for inspection.
- One in eight live selections rotates across all queued ranks. The other turns retain frontier and mod-4 preferences. After the per-rank and per-class file limit, strict improvements in denominator or sparsity remain eligible. The publisher separately queues eligible verified results.
- On a connected host use `ats --root STEP_DIR publish-catalog --run RUN_DIR` to recheck the best retained witness per coefficient class and retry the pending queue. Check receipts under `STEP_DIR/work/catalog-publication/done`. Only completed trials can be imported. Confirm the rank and ring in the receipt and independent verification before reporting a record.

## One-minute display check

Use an RTX 4090, CUDA 13.5, Rust 1.99.1 and the locked workspace. Point `RAD` at a RaD checkout at `eb6a2ab834e32ed8921429d33a9b74cd3b7e892b`. This trial deliberately accepts lifts at the starting rank and suppresses catalog publication. A lift of the seed exercises the display and does not establish a new record. CPU workers may complete in-flight work after the minute ends.

```bash
export CUDA_HOME=/usr/local/cuda FMM_CUDA_ARCH=sm_89
cargo test --locked --workspace --no-default-features
cargo test --locked -p ats --features gpu
cargo build --locked -p ats --features gpu --config 'profile.dev.package.fmm.opt-level=2' \
  --config 'profile.dev.package.ats.opt-level=1' --config 'profile.dev.package.ats.codegen-units=128'
d=$(mktemp -d "$PWD/work/ats-sk10-XXXXXXXX")
mkdir "$d/bin"
cp target/debug/ats "$d/bin/"
cp benchmarks/smoke/sk10-visualis.sh "$d/run.sh"
src="$RAD/matrix-multiplication-flip-graph"
"$d/bin/ats" reduce-mod --input "$src/runs/20261129T1003Z-structured-formats-n6/results/sk10_r418_zt.scheme.txt" \
  --ring f2 --out "$d/sk10-f2.scheme.txt"
"$d/bin/ats" --root "$d" session-new --title "ATS sk10 Visualis smoke" --planned-trials 1 \
  --catalog-snapshot "$src/rank-catalog.json" > "$d/session-id"
```

With a fresh memo, a verified A2 GPU sandbox and an available queue, submit `./run.sh` through `a2 submit --test --queue gpu0 --profile gpu-session` with that directory and a fresh session slug. Check `.a2/visualis-experiment`, `search.log`, `work/runs/*/summary.json` and `work/runs/*/custom/r000/static/dashboard.json`. Expect a catalog Z_T rank of 418 and an explicit F2 target of 417. The trial is a display check only.

For a local fixture without a GPU, set `ATS_VIEW_TEST_SPOOL` to an empty absolute directory and run `cargo test --locked -p ats --no-default-features isolated_harvest_publisher`. Validate its definition and all three samples with `visualis validate --check-layout "$ATS_VIEW_TEST_SPOOL"/*/{definitions,pending}/*.json`.
