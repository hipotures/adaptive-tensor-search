# ATS multi-start ternary rank search for sk10 and sk9

The objective is a verified ternary rank below 418 for sk10 and below 310 for sk9. This is a discovery campaign with one matched comparison per format. A single pair cannot establish a general speed advantage. The nominal budget is 180 minutes of sequential search on the RTX 4090, plus setup and completion of in-flight checks.

| Step | Format | Mode | Seconds | RNG seed |
|---|---|---|---:|---:|
| 01 | sk10 | hensel | 1200 | 2026122851 |
| 02 | sk9 | hensel | 1200 | 2026122852 |
| 03 | sk10 | ternary | 1200 | 2026122851 |
| 04 | sk9 | ternary | 1200 | 2026122852 |
| 05 | sk10 | selected | 3600 | 2026122853 |
| 06 | sk9 | selected | 2400 | 2026122854 |

The first four steps use the frozen starts. Select the lower verified ternary rank per format, breaking ties by verified ternary lifts per wall second, then completed tests per wall second. Keep Hensel on a full tie. Start the last two steps at the best verified ternary rank using distinct verified supports at that rank. If no improvement exists, use the original starts. Record F2 progress, kernel time, throughput, queue leftovers, rank-specific lift yield and nonzero counts separately. Within each trial the first strictly better verified ternary rank available at an epoch boundary restarts the static GPU population. Equal ranks do not trigger a restart. The finite-field best is retained independently.

## Frozen inputs and execution

The 15 sk10 and 61 sk9 F2 starts in [seeds](seeds/) are all best-rank ternary lifts from the 2026-12-28 RaD runs e1030cc4 and 03832532. ATS verified and reduced each original with `ats reduce-mod --input FILE --ring f2 --out OUT`. Source filenames and fingerprints are retained in the headers. The F2 inputs here are sufficient even if unpromoted ternary originals are unavailable. Catalog and promoted schemes are pinned by [RaD eb6a2ab83](https://github.com/hipotures/rad/commit/eb6a2ab834e32ed8921429d33a9b74cd3b7e892b). The six-trial session is `ats-sk10-sk9-zt-180m-20261228`.

Use the [smoke build](../../docs/HARVEST.md) with Rust 1.99.1, CUDA 13.5.79 and sm_89. Set `src` to the RaD matrix-multiplication-flip-graph directory at the pinned revision. Create one session with `target/debug/ats --root "$base" session-new --title "ATS · sk10 + sk9 · Z_T · 180 min" --planned-trials 6 --catalog-snapshot "$src/rank-catalog.json" > "$base/session-id"`. For each trial copy its session-id and work/sessions into a fresh trial directory, the executable to bin/ats, [run.sh](run.sh) to the directory root, and the selected F2 scheme files into seeds/. Use a single line in step.conf, for example `sk10 418 hensel 1200 2026122851`. Record the step's source revision, configuration, input digests, decision rules and paths in memo.md. Submit through Agent Angel with the same session slug, gpu-session profile, gpu0 queue and wake enabled. Run one step at a time. Review results on wake before the next submission.

`--extra-start` distributes equal-rank verified seeds round-robin. The runner checks distinct fingerprints and pins each extra input. `--worker-mod4` leaves the mod-4 check to lift workers to avoid synchronous prechecks on the GPU submission thread. Both variants filter by general mod-4 feasibility. `--ternary-only` skips rational reconstruction. The admission cutoff is one below the starting Z_T rank. No additional queued tests are started after the budget. The automatic catalog queue is enabled. The sandbox is offline, so on wake check the step's work/catalog-publication and run `target/debug/ats --root "$step" publish-catalog` on the host for pending entries. Preserve receipts and independently verify promoted results. Full execution files stay under work/a2-sessions in this checkout.

## Step results

- [01 · sk10 Hensel](results/01-sk10-hensel.md) reached verified ternary rank 416.
- [02 · sk9 Hensel](results/02-sk9-hensel.md) reached verified ternary rank 306.
- [03 · sk10 ternary only](results/03-sk10-ternary.md) tied rank 416 with 5,142 nonzeros. Step 05 will use ternary-only lifting and 335 [distinct rank-416 starts](seeds/sk10-r416.tar.gz).
- [04 · sk9 ternary only](results/04-sk9-ternary.md) tied rank 306. Step 06 will use Hensel and 2,301 [distinct rank-306 starts](seeds/sk9-r306.tar.xz).
- [05 · sk10 from 416](results/05-sk10-selected.md) stayed at 416 over F2. No candidate reached the lift threshold of 415. The verified Z_T bound remains 416.
