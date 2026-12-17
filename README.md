# Adaptive Tensor Search (ATS)

Research platform for adaptive, learning-driven flip-graph search. The tensor rank problems are real mathematical search targets, while the primary research question is whether adaptive policies improve verified rank reduction per unit of compute.

## Build and first run (Linux / RTX 4090)

Requires a current stable Rust toolchain (Rust 2024 support), a working NVIDIA driver, the CUDA toolkit with nvcc and a compatible C++ host compiler. No Python or LLM is required.

```bash
git clone https://github.com/hipotures/adaptive-tensor-search.git
cd adaptive-tensor-search
export CUDA_HOME=/opt/cuda  # set to the actual CUDA toolkit root
export FMM_CUDA_ARCH=sm_89  # RTX 4090 / RTX 4070 Ti
cargo build --release --locked
target/release/ats doctor --gpu --device 0
target/release/ats benchmark --suite smoke --policies all --seconds 45 --quantum 5 --repeats 1 --device 0
```

The smoke campaign has nine independent policies, each with a 45-second per-trial wall budget (405 seconds nominal total plus setup and reporting). It starts all policies from the same verified naive sw4 ZT scheme and uses paired trial seeds. A single kernel launch may slightly overrun its time budget. Compilation is not counted. Do not treat the smoke campaign as a statistically powered experiment.

Set CUDA_HOME to the actual toolkit root (often /opt/cuda on Arch or /usr/local/cuda). Do not use the GPU concurrently with another workload when measuring performance. The exact upstream FMM build options remain available, but this initial experiment uses the unmodified default kernel build.

CPU-only checks:
```bash
cargo test --locked --workspace --no-default-features
cargo run --locked -p ats --no-default-features -- doctor
```

## Research groups

| Group | CLI policy | Implementation |
|---|---|---|
| G0 | static | continuous basic flags 9 |
| G0 | static-advanced | continuous flags 1597 |
| G0 | restart | same basic flags, restart from incumbent each quantum |
| G0 | random | uniform random legal arms |
| G1 | frontier-ml | discounted Thompson sampling, gated ridge/GBDT and censor-aware multi-horizon logistic classification |
| G2 | contextual | disjoint LinUCB with tensor and search features |
| G3 | neural | small CPU-trained MLP, gated chronological validation |
| G4 | evolution | bounded legal flag/parameter mutation and recombination, learned surrogate when validated |
| G5 | population | four independent persistent CUDA contexts, adaptive time allocation, bounded elite re-seeding |

The first implementation restricts benchmark/search to ZT (ternary coefficients, exact integer tensor identity). The vendored FMM executable retains F2/F3/F5 and lifting support; the ATS policy runner does not yet orchestrate cross-ring lifting. G5 allocates GPU time among persistent groups; it is not a per-warp dynamic kernel or simultaneous multi-kernel scheduling. Contexts are retained while inactive, and re-seeding loses the selected group's device state. G1 is an adaptation of the useful primitives, not a byte-for-byte port of the SAT controller.

## Experiments

```bash
target/release/ats list
# Longer independent cold-start test:
target/release/ats benchmark --case kk6-r102 --seconds 300 --quantum 5 --repeats 3 --policies all
# Train on a separate suite; select a history directory printed by the program.
target/release/ats benchmark --suite training --policies frontier-ml,contextual,neural,evolution --seconds 300 --quantum 3 --repeats 3
# Evaluate warm-start policies on rediscovery cases, excluding same-family training observations.
target/release/ats benchmark --suite rediscovery --policies frontier-ml,contextual,neural,evolution --history work/runs/ATS_TRAINING_ID --seconds 300 --quantum 3 --repeats 3
# New frontier search from an existing ternary seed:
target/release/ats search --format kk6 --start benchmarks/seeds/kk6_r86_zt.scheme.txt --target 82 --policy population --seconds 600
```

The per-trial wall budget is independent of the number of cases or policies. Inspect the selected suite before starting a large campaign. A 300-second nine-policy single-case test consumes about 45 minutes, not five minutes. All policies are run sequentially on one selected GPU, in a reproducibly shuffled order per repeat. Do not compare measured rank trajectories of different devices as if hardware were identical.

The known target is used as a metric, not as a stopping witness. The algorithm never reads target solutions. Each trial has independent learning state. Warm-start history is explicit, limited to completed training trials of the same policy and excludes the evaluation tensor family. Warm-start fitting is charged to the trial wall budget; the original training campaign cost is separately reported in provenance. Models may remain inactive when there are too few labels or the validation gates fail.

## Results and resume

The program prints the campaign directory under work/runs. Each trial stores its exact start and best schemes, epoch decisions, verified improvement times, observations and controller diagnostics. A compact summary.json and summary.md are regenerated after trials. The raw workspace is ignored by git. Preserve compact results and verified witnesses deliberately rather than committing the entire work tree.

To request a clean stop after the next kernel:
```bash
touch work/runs/ATS_RUN_ID/STOP
```
Remove STOP before using:
```bash
target/release/ats resume --run work/runs/ATS_RUN_ID
```
Resume preserves the Machina Visualis experiment identity for each case/repeat and verifies completed trial artifacts and skips them; interrupted trials are restarted from the original seed in a new attempt directory. This is trial-boundary recovery, not an exact device-state continuation. Do not modify the source revision between launch and resume.

To prepare a compact, path-redacted scientific export for Git (no automatic push):

```bash
target/release/ats export --run work/runs/ATS_RUN_ID --out runs/ATS_RUN_ID
# Optionally add --include-observations for compact training data.
git add runs/ATS_RUN_ID
git commit -m "Record ATS benchmark results"
git push origin main
```

The exporter independently verifies every input and final witness; it refuses to overwrite a destination or export files over 1 MiB.

## Monitoring

Machina Visualis protocol v1 is vendored with the Rust validator. If MV_SPOOL is present (or source.env contains the configured spool root), ATS emits definitions and immutable measurements without contacting the source or central server. Source-supplied host resources remain separate. Use --no-telemetry for controlled overhead measurement. No new daemon or dashboard backend is required.

The dashboard is per benchmark case and repeat. All charts are arranged in two- or three-column panels; use Machina Visualis Expand for detail. Only the trial summary table spans the full width. It compares verified rank events against wall/kernel time, observed and censored time-to-target, cumulative and interval flip throughput, plateau duration, learning sample counts and validation metrics. Heatmaps retain all policies and show per-policy allocation percentages and sampled best-rank distributions; tooltips include measured kernel seconds and walker counts. Population samples include all initialized groups. New campaigns receive the updated layout; existing archives are not rewritten.

Feature importance is shown in two compact heatmaps (15 context and 20 action features), retaining the latest accepted model for each policy. GBDT uses native normalized split gain, as in Tensor Rank Lower Bounds; Ridge and logistic use absolute standardized coefficients; MLP uses the positive mean increase in chronological-holdout Brier loss over three deterministic feature permutations; LinUCB uses sample-weighted, standardized expected-reward coefficients, excluding its exploration bonus. Each model is normalized separately over all its features; different attribution metrics are not interchangeable and do not establish causal effects. Constant features may have zero importance; inactive models are omitted, not represented by invented zero scores. Raw scores and method names remain available in tooltips and final result diagnostics. MLP attribution time is included in training cost. The rank trajectories are bounded snapshots of the latest attempt, so a restarted trial replaces its interrupted trajectory rather than mixing two trials. Kernel seconds per arm are measured, not inferred from sample counts. Initial, periodic and terminal samples are emitted; local evidence does not depend on telemetry delivery.

## Status

Initial research implementation; no measured performance advantage or GPU verification is claimed until tests execute on the target hardware. See docs/EXPERIMENTS.md for experimental controls, docs/PROVENANCE.md for pinned imports.
