# Adaptive Tensor Search (ATS)

Research platform for adaptive, learning-driven flip-graph search. The tensor rank problems are real mathematical search targets, while the primary research question is whether adaptive policies improve verified rank reduction per unit of compute.

For the SS4 hybrid search, Nodus setup and projection diagnostics through v10.7, see [SS4 core](crates/ss4-core/README.md).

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

For SS4 event capture, CPU replay, and incremental CUDA builds, see [SS4 discovery](docs/SS4-DISCOVERY.md).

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

ATS supports `zt`, `f2`, `f3`, and `f5` search via `--ring`, CPU lifting via `ats lift --input FILE --attempts N [--f3-quad] [--publish-catalog]` (default 16 attempts), post-trial `--auto-lift`, and the background prioritized Harvester (`--harvest-rank`, `--harvest-min`, `--harvest-every`, `--lift-threads`, `--hensel-attempts`). Paired cross-family joint selection and trained budget datasets currently require `zt`. G5 allocates GPU time among persistent groups; it is not a per-warp dynamic kernel or simultaneous multi-kernel scheduling. Contexts are retained while inactive, and re-seeding loses the selected group's device state. G1 is an adaptation of the useful primitives, not a byte-for-byte port of the SAT controller.

## Algebraic utilities (pure Rust, migrated from RaD)

```bash
# Reduce a verified ZT or Q (gcd(den, p) == 1) witness into a native F2/F3/F5 seed:
target/release/ats reduce-mod --input scheme_zt.scheme.txt --ring f2 --out seed_f2.scheme.txt

# Restrict a verified structured scheme from n to n-1 (single --drop M or --drop-all):
target/release/ats restrict --input kk9_r303_zt.scheme.txt --drop-all --out kk8_best.scheme.txt

# Exact orientation-matched total-order border extension (n -> n+1) for ss, sw, ww:
target/release/ats border-extend --input ss9_r320_zt.scheme.txt --steps 1 --out ss10_r429_zt.scheme.txt

# Derive exact isomorphic twins (uu<->ut, ug<->gt) for ZT, Fp, or Q schemes:
target/release/ats twin --input ug9_r325_zt.scheme.txt --out gt9_r325_zt.scheme.txt

# Retry finite-field lifting with configurable Hensel/support attempts:
target/release/ats lift --input witness_f2.scheme.txt --attempts 16 [--f3-quad] [--publish-catalog]

# Project w input modes onto k (wt->kt, uw->uk, sw->sk, ww->kk, wg->kg):
target/release/ats zero-diag --input ww9_r320_q.scheme.txt --out kk9_proj.scheme.txt

# Project square ugN ZT onto rectangular ug{m}x{N} across all C(N, m) subsets:
target/release/ats proj-ug-rect --input ug9_r325_zt.scheme.txt --m 4 --keep 3 --out-dir work/proj

# Exact mod-4 GF(2) ternary sign-lift for rectangular ug(p, c) in small_fg format:
target/release/ats ug-rect-lift --p 4 --c 3 --f2-in ug43_f2.out --out ug4x3_zt.scheme.txt

# Uneven general or structure-aware block recombination (exact prune-and-merge + verification):
target/release/ats recomb --mode struct --outer strassen --op st --m-parts 2,2 --k-parts 2,2 --p-parts 2,2 --out st4_recomb.scheme.txt
```

All algebraic and recombination subcommands verify their output independently before writing. The vendored `fmm` crate also retains `verify-struct`, `st-tower`, `ss-tower`, `assemble`, `assemble-kk`, `rect-seed`, `block-rev`, `border`, and `to-f3`.

## Experiments

The [sk9 and sk10 F₂ search review](docs/reviews/20261229-f2-search/README.md) includes a reproducible scan of the archived starts, verified binary reductions, and an exact sign obstruction for the tested deletion families.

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

## Persistent walker experiment

The historical default `--walker-state restart` keeps the original single-context behavior. The opt-in `--walker-state persistent` applies to frontier-ml, contextual, neural, evolution and random. Every new arm starts from the current verified incumbent, then retains its entire device-resident state (current and best terms, ranks, RNG, counters and plateau state). Returning to an arm does not reinitialize it. No eviction or migration is performed in this mode. Static, restart-control and the original four-group population policy are unchanged.

```bash
target/release/ats benchmark --suite training --policies frontier-ml,contextual,neural,evolution --seconds 60 --quantum 0.5 --walkers 4096 --walker-state persistent
```

The same active walker count is used as the historical mode. Inactive contexts occupy VRAM but do not execute kernels. Up to 8 or 32 resident contexts may exist, depending on the policy. A conservative estimate of FMM device allocations is checked against `--resident-limit-mib` (default 8192); this is not a measurement of available device memory. The CLI fails if the limit is exceeded instead of silently evicting contexts. Keep the GPU dedicated to the experiment.

Persistent policies score each initialized arm using its own current best scheme and active-time search context, rather than the global incumbent context. The first visit uses the incumbent with zero local plateau and rates. Observations still reward local verified rank reduction; global rank reduction is logged separately. This changes both state retention and context semantics; compare to the historical restart mode as a combined architecture intervention, not a pure one-variable causal ablation. The final diagnostics record switches, reuse, reinitializations, peak resident contexts/walkers and the allocation estimate. Historical training data from a different state mode is excluded.

Use the same seeds and budgets for a paired restart-mode reference; previous results remain usable as preliminary comparisons. The GPU doctor alternates two resident contexts and checks verified rank/counter continuity.

## Reward objective ablation

Pass `--reward local|global|hybrid` to benchmark or search. Local is the historical default. Global rewards only a verified decrease in the trial-wide incumbent. Hybrid rewards global gain identically to Global; when there is no global gain, it grants 25% of the clipped local gain only if the local incumbent reaches within one rank of the global incumbent at epoch entry. Gains are clipped at four ranks, divided by four and discounted for epoch overruns as before. Classifiers predict the corresponding event by their decision horizon (Hybrid includes either global or qualifying near-frontier events); classification probability remains a surrogate for reward magnitude, not an exact expected hybrid reward.

All observations retain local and global before/after ranks and first event times. Diagnostics report local, global and near-frontier-only epochs, positive labels and reward sum. History is accepted only from matching reward modes and walker-state modes. Old observations and manifests default to Local; new modes require global event evidence. Dashboard titles identify the reward mode. This ablation deliberately leaves context features, arm limits, CUDA and scheduling unchanged. Compare equal time budgets and matched seeds; a sparse global signal may make model activation harder.

## Scheduling ablation

Two independent controls retain the original behavior by default:

- `--max-arms 32` limits the total number of Evolution configurations (8–32, including the eight initial arms). Once the cap is reached, new mutations stop; existing populations remain intact. Other policies are unaffected.
- `--min-dwell-quanta 1` selects a new arm every observation epoch as before. In persistent adaptive/random mode, `--min-dwell-quanta 4 --quantum 0.5` keeps a selected arm for four consecutive observation epochs, nominally two seconds, except at trial termination. The model still receives each 0.5-second observation and refits at its original cadence. Static and original Population controls are unchanged. This is a fixed minimum scheduling block, not a learned duration policy.

The allocation estimate uses the selected Evolution cap. Selection decisions, forced continuation epochs, actual arm switches and effective controls are retained in epoch/final diagnostics. Warm history excludes mismatched effective scheduling settings. Dashboard titles include both controls. No CUDA, feature vector or reward calculation is changed.

Compare cap-only, dwell-only and combined variants against the historical Local persistent result, using identical starting schemes, seeds and trial budgets. A lower cap changes the available arm portfolio; longer dwell changes the timing of exploration and mutation opportunities. Neither is assumed superior before measurement.

## Learned duration (experimental)

In persistent mode, `--dwell-mode fixed` (default) retains the minimum-block behavior above. `--dwell-mode random` and `--dwell-mode learned` require `--min-dwell-quanta 1` and offer 1, 2, 4 or 8 observation quanta per selection, limited by remaining trial time. At 0.5 s per quantum these correspond to 0.5, 1, 2 and 4 s. Other policies (static/restart/original population) retain their previous scheduling behavior.

This first implementation is hierarchical: the existing policy selects the arm, then a separate shared contextual Ridge model chooses the duration for that arm. Its inputs include the existing 35 features, pre-decision global rank gap, active and inactive time, recent verified local rank velocity, prior switch frequency, proposed duration and duration-context interaction features. All inputs are measured before the action. The objective is the sum of the configured clipped epoch rewards before overrun discount, divided by measured block wall time. It does not interpret local reduction counters as verified gain.

The model trains from completed blocks only, with a chronological 80/20 split after 24 blocks and refits every four. It activates only if holdout MAE beats both a constant mean and a context-only Ridge without duration features. Before activation or after rejection, duration selection is uniform random; accepted models retain 20% random exploration. The random-duration control uses the same candidate set but never trains a duration model. Both retain the original fixed-quantum observations and arm policy. Duration features and interactions appear under Duration Ridge in the existing feature importance charts only when accepted. Duration training cost is included in overall model training time; individual blocks and censored tails are recorded in duration-blocks.jsonl, with counts, validation metrics and selection reasons summarized in diagnostics. The duration model is cold-started in each trial; old observations do not constitute duration training data.

For a first matched-seed comparison, use 180 s per trial, cap 12, local reward and the same 0.5 s observation quantum, varying only dwell mode. This is not yet a joint arm-duration optimizer, an adaptive early-stop policy, or evidence that duration selection improves final rank.

## Matched episode collection and cross-family joint selection

Generate a reusable local dataset without imported rank witnesses:

```bash
target/release/ats collect-paired --formats kk5,sw4,ul5,ug5 --groups-per-format 6 --quantum 0.5 --walkers 4096 --seed 1000 --device 0 --out work/paired/transfer-v1.json
```

Before allocating target-search GPU time, check whether cross-family validation accepts the model (CPU only):

```bash
target/release/ats evaluate-paired --data work/paired/transfer-v1.json --target-format ww5
```

Check `model_active` and the per-family model/fixed/random scores. A rejected model would use random fallback; do not interpret such a run as learned selection.

Each group runs all eight original arms in randomized order with the same verified starting scheme and RNG seed. One independent rollout per arm yields nested exact snapshots after 1, 2, 4 and 8 quanta. These are correlated horizons, not independent trials. Every third group restarts from the naive tensor; the others derive the next input from the preceding group's best verified result. Actual wall/kernel costs, exact input and output witnesses and configuration are retained. Completed groups are written to a partial file; the final dataset is marked complete only after all groups finish. Verified record candidates discovered during collection are queued and published automatically, without changing the paired training inputs. A compact Machina Visualis progress dashboard uses the existing spool.

```bash
target/release/ats benchmark --case ww5-naive --policies frontier-ml --walker-state persistent --reward local --joint-mode learned --paired-data work/paired/transfer-v1.json --seconds 180 --quantum 0.5 --walkers 4096 --repeats 2 --seed 2 --device 0
```

Joint mode is opt-in and limited to Frontier ML, persistent state, local reward and the original eight arms. It replaces online arm selection and mutation with one shared frozen contextual Ridge over all 32 arm-duration combinations. The training target is verified rank gain per measured wall second, normalized relative to the best observed action within each matched group and centered across actions. Features encode arm, duration, duration-by-arm and action-by-tensor interactions. Leave-one-family-out validation must outperform both a fixed action selected from training families and uniform random selection on mean normalized gain. If accepted, refit on all eligible training families and retain 20% exploration; if rejected, use random fallback. The target family (including uu/ut and ug/gt twins) is excluded before fitting. At least three eligible families are required. The exact dataset is pinned and hashed per campaign and verified at load; generation cost and per-trial load/fit cost are reported separately. Training is frozen during target search. No online warm history is allowed in joint mode.

Use `--joint-mode random` without `--paired-data` for the matched random control, and `--joint-mode off` for the existing online policy. The model scores candidate actions on the same global incumbent. Persistent populations may actually be at different schemes; fresh-start training versus persistent execution is an explicit transfer-distribution limitation, not a causal counterfactual for resident states. Optional `--migration-gap 2` reinitializes only a selected persistent population that is at least two ranks behind the incumbent, at block boundaries. Migration is disabled by default; compare it independently. Joint decisions, model acceptance, family folds, costs and grouped feature importance are recorded. The learned score is an action-ranking surrogate, not a proof of end-to-end search improvement.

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

The exporter verifies the ordered pinned inputs and completed trial witnesses. It retains relative paths for all starts and the lowest-rank, sparsest retained lift in each of Z_T, Z-only and Q-only. Each trial's `verified_lifts` lists the files and digests. The exporter refuses to overwrite a destination or export files over 1 MiB. For older campaigns without recorded extra-seed hashes, export can verify the available inputs and record their current hashes. It cannot establish their original order independently.

New run manifests include the build revision, executable SHA-256 and ordered input digests. Resume checks the executable and pinned seeds, including their order. Legacy runs reporting an unknown revision without an executable digest cannot resume. See [harvest timing and recovery](docs/HARVEST.md).

## Publish mathematical records to the Machina Visualis catalog

Publication is enabled by default for benchmark, search and collect-paired. The legacy `--publish-catalog` flag remains accepted on benchmark/search. Each newly verified incumbent
is saved in a durable local queue. A Rust worker checks every 30 seconds, backs off after failures and retries at campaign exit. A2 compute sandboxes retain the queue locally. The supervisor must run `ats --root STEP_DIR publish-catalog` on the host after each step.

The worker checks the [live catalog](https://hipotures.github.io/machina-visualis/bilinear/live-catalog.html)
against its registered schemes. It compares ternary candidates with the best
ternary rank, including verified uu/ut and ug/gt twins. Other characteristic-zero
lifts must improve the best overall rank. Every published rank must be strictly
below the naive bound. Equal-rank rediscoveries stay local.

For each improvement, the worker runs `node scripts/verify-scheme.mjs SHAPE FILE`
and writes the witness and JSON provenance to `data/live-catalog/schemes/`.
It then runs `node scripts/catalog.mjs --write` from the site root. The commit
contains only the new pairs and the regenerated `rank-catalog.json` and
`SCORECARD.md`. A concurrent update can reject the ordinary Git push. The next
attempt evaluates the queue against a fresh checkout.

```bash
target/release/ats benchmark --suite training --policies frontier-ml,contextual,neural,evolution --walker-state persistent --seconds 60 --quantum 0.5 --walkers 4096 --publish-catalog
```

The publisher uses a disposable sparse clone of `hipotures/machina-visualis`.
It recognizes credential-free GitHub URLs from a sibling `machina-visualis`
checkout and defaults to HTTPS. For SSH, set
`ATS_MACHINA_VISUALIS_REMOTE=git@github.com:hipotures/machina-visualis.git`.
Git credentials and commit identity must be available non-interactively.
The publisher requires coreutils `timeout` and Node.js (CI uses Node 22).
The verifier and index generator run with only `PATH` in their environment.
Git and verification run on a separate thread. Local queue writes and CPU
contention may still affect benchmark cost.
Use the explicit `--no-publish-catalog` only for isolated timing experiments; normal benchmarks must retain publication.

Pending records and receipts live under `work/catalog-publication/`.
Network/authentication/conflict failures retain pending candidates. Retry
without GPU:

```bash
target/release/ats publish-catalog
# Recover completed trials and their best retained lifts (repeat --run for multiple campaigns)
target/release/ats publish-catalog --run work/runs/ats-EXAMPLE
```

The archive importer validates the manifest, pinned input, trial input and final
witness hashes, rank, format and exact identity before enqueueing. It accepts a
campaign ID or directory and skips incomplete trials. An empty queue is reported
explicitly. Existing manifests retain their saved publication choice on resume.

On campaign exit the worker completes its current batch and one final retry.
This can extend total campaign time outside the trial budgets. Receipts record
the pushed revision in `machina_visualis_commit`. GitHub Pages deploys the site
after a successful push. Each verified improvement establishes an upper bound.

To exercise the publisher offline, set `ATS_MACHINA_VISUALIS_TEST_FIXTURE`
to the absolute path of a site checkout at the revision pinned in
`.github/workflows/ci.yml`. Run
`cargo test --locked -p ats --no-default-features catalog::tests::local_git_publication_end_to_end`.
The test copies the fixture into a disposable local repository.

## Research sessions

Create a new session once and reuse its ID across independent invocations:

```bash
session=$(target/release/ats session-new --title "ML Engine Evaluation" --planned-trials 1)
target/release/ats search --session "$session" --experiment "Naive screening" --format ww5 --policy static-advanced --seconds 180 --quantum 0.5
```

The optional session metadata is pinned in the campaign manifest and immutable
dashboard definition. Reuse an experiment group title for comparable trials;
different titles create distinct groups. Existing runs remain unassigned.
A session becomes visible when its first dashboard registers. The dashboard
list uses `--planned-trials` as the session-wide total, including all planned
trials in its groups. `session-new` requires this count unless `--open` explicitly
declares an unfinished or unknown plan. Benchmark and screen automatically
create a session with a total derived from the selected cases or formats,
policies or algorithms, and repeats if no session is supplied. They also fill
an unset legacy session total before starting the campaign; explicitly open
sessions remain open. Older archives and open sessions use observed trials or
the existing frozen campaign plan. Run short preflight searches separately
with `--no-telemetry` or in their own session so they do not count as research trials.
`session-new` uses `gh` to fetch `data/live-catalog/rank-catalog.json` from
`hipotures/machina-visualis` on `main`. All subsequent session runs reuse those
exact bytes. The reference reports the v2 `catalog_id` as `catalog_revision`
and a separate SHA-256 digest of the pinned bytes. Historical v1 snapshots
retain their `head_commit` revision. Supply `--catalog-snapshot path/to/rank-catalog.json`
when creating an offline session or selecting a historical catalog; standalone
searches without a snapshot obtain the current catalog at startup. `search`
defaults to one rank below the pinned ZT record (and below the starting rank).
An explicit `--target` overrides this; formats without ZT records require one.
The live catalog refresh never changes the historical baseline. Session metadata
requires a session-aware MV server (0.1.18+).

## Monitoring

See [live lifting charts and the one-minute GPU smoke check](docs/HARVEST.md) for single-policy finite-field trials.

Machina Visualis protocol v1 is vendored with the Rust validator. If MV_SPOOL is present (or source.env contains the configured spool root), ATS emits definitions and immutable measurements without contacting the source or central server. Source-supplied host resources remain separate. Use --no-telemetry for controlled overhead measurement. No new daemon or dashboard backend is required.

The dashboard is per benchmark case and repeat. Its compact title contains tensor format, initial/target rank, policy and one-based repeat number (e.g. `wt5 · 41→40 · Paired Ridge · #1`). Detailed settings live in the definition description and the configuration snapshot, not the selector label. The initial running measurement contains an immutable experiment configuration snapshot, displayed above the scientific objective. No measured progress is fabricated. Search charts use up to three columns on wide screens. The six live lift charts fill two rows. Use Visualis Expand for detail. The experiment configuration and trial summary tables span the full width. It compares verified rank events against wall/kernel time, observed and censored time-to-target, cumulative and interval flip throughput, plateau duration, learning sample counts and validation metrics. Heatmaps retain all policies and show per-policy allocation percentages and sampled best-rank distributions; tooltips include measured kernel seconds and walker counts. Population samples include all initialized groups. New campaigns receive the updated layout; existing archives are not rewritten.

Feature importance is shown in two compact heatmaps (15 context and 20 action features), retaining the latest accepted model for each policy. GBDT uses native normalized split gain, as in Tensor Rank Lower Bounds; Ridge and logistic use absolute standardized coefficients; MLP uses the positive mean increase in chronological-holdout Brier loss over three deterministic feature permutations; LinUCB uses sample-weighted, standardized expected-reward coefficients, excluding its exploration bonus. Each model is normalized separately over all its features; different attribution metrics are not interchangeable and do not establish causal effects. Constant features may have zero importance; inactive models are omitted, not represented by invented zero scores. Raw scores and method names remain available in tooltips and final result diagnostics. MLP attribution time is included in training cost. The rank trajectories are bounded snapshots of the latest attempt, so a restarted trial replaces its interrupted trajectory rather than mixing two trials. Kernel seconds per arm are measured, not inferred from sample counts. A new experiment synchronously publishes its definition and a running measurement before GPU initialization or model loading. It does not invent rank or resource values. Existing experiment IDs do not receive another startup measurement on resume. Periodic and terminal samples follow; local evidence does not depend on telemetry delivery.

## Status

Active research engine verified on CPU and RTX 4090 CUDA hardware: includes the completed 128-trial GPU `Min Mode Overlap` study (`docs/EXPERIMENTS.md`), 891 published exact characteristic-zero `RaD` rank improvements, and the 22-format additive complexity catalog (`additive-catalog.json`, synchronized with verified `recta` and `rad` Lean 4 witnesses). See `docs/EXPERIMENTS.md` for experimental controls and `docs/PROVENANCE.md` for pinned imports.


## Trial-wide time control and planned screening

The default `--budget-mode fixed` is unchanged. For record discovery use
`--budget-mode plateau --seconds 180 --stagnation-limit 300`, or
`--budget-mode adaptive` with the same minimum and stagnation limit.
Only a strictly lower, exactly verified global rank resets the stagnation
clock. The minimum overrides an earlier stagnation deadline. The optional
`--max-seconds 3600` is an independent absolute cap. One non-preemptible
launch and verification/reporting can overrun a boundary slightly. Reaching
the catalog target alone never stops a trial.

Adaptive mode checks every `--budget-check-interval 30` seconds after the
minimum. A frozen logistic controller predicts a global gain in the next
check interval. A recent gain protects against an early model stop.
Without a validated, in-support model, adaptive mode falls back to the
plateau rule, not a fabricated probability. The hard stagnation deadline
always wins. Every decision is retained in budget-decisions.jsonl and the
final diagnostics record the rank at the nominal minimum, model validation,
training cost and stop reason. Use equal fixed budgets or the recorded
minimum checkpoints for algorithm comparisons; adaptive final ranks consume
different amounts of compute.

Prepare a frozen model dataset from explicitly selected **completed fixed**
campaigns (with long enough follow-up beyond the future minimum):

```bash
ats prepare-budget-data --run work/runs/ats-EXAMPLE1 --run work/runs/ats-EXAMPLE2 --out work/budget/traces-v1.json
```

Supply it with `--budget-data work/budget/traces-v1.json`. Training excludes
the target family and symmetry twins, requires matched solver settings and
at least three other families, and validates against held-out families with
AUC and Brier gates. Only complete non-overlapping future windows after the
minimum enter the training labels; unfinished windows are censored. Initial
and final witnesses are independently verified; intermediate gain timestamps
are producer-verified logs. Training on 180 s trials cannot validate a
predictor for decisions after 180 s. Collect longer fixed trials before
claiming a learned extension policy is effective. Training sources must
come from a comparable GPU/device environment. The model uses only past
rank trajectory features, never target witnesses.

```bash
ats screen --formats wt5,kt6,st6,ww5,sk6,ss6 \\
  --algorithms static-advanced,random-joint,paired-ridge --repeats 1 \\
  --session "$session" --experiment "Adaptive screening" \\
  --catalog-snapshot work/rank-catalog.json \\
  --paired-data work/paired/transfer-v1.json --walker-state persistent \\
  --budget-mode adaptive --seconds 180 --stagnation-limit 300 \\
  --quantum 0.5 --walkers 4096 --seed 6
```

The screen freezes its plan and input files before running sequential child
campaigns. Planned trial count = distinct formats × algorithms × repeats.
Optional `--start-dir` selects verified <format>.scheme.txt inputs instead
of naive starts. The pinned ZT reference determines the target when present.
Each dashboard reports its allocated slot range and number of durably completed
trials. Machina Visualis counts unique slots, not dashboard registrations.
Ordinary search/benchmark campaigns also report planned counts. The screen
stops on a child error; completed child results and ordinary per-campaign
resume remain available. Automatic whole-screen resume is not implemented.
Existing sessions without plans keep their historical observed counts.
