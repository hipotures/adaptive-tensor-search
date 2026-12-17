# Experimental protocol

## Questions and controls

G0 separates continuous static search, stronger fixed flags, restart overhead and random policy selection. G1 tests whether inexpensive supervised and discounted bandit models help. G2 tests context-dependent exploration. G3 tests nonlinear context/action interactions. G4 tests whether the arm space can evolve beyond the initial portfolio. G5 tests persistent competing walker groups, time allocation and elite migration.

A trial has a fixed wall budget, an independently verified start, a known target, a method-specific isolated model, and a paired seed. Policy order is shuffled across repeats. Never use a target witness to initialize a rediscovery run. Report kernel seconds, wall seconds, training milliseconds and verified rank separately. An unsuccessful completed trial is right-censored for time-to-target; it is not evidence that a better rank is impossible.

## Outcomes

Primary endpoints: verified characteristic-zero rank at a fixed budget, fraction reaching the known target, time to target (censor-aware). For frontier runs, measure strict new rank reductions. Secondary metrics: rank-vs-cost trajectories, reductions per billion flips, population distributions, and learning model validation/overhead. Raw flip counts are not the optimization target. For a meaningful result use independent repeats, uncertainty intervals, and a separate evaluation suite; avoid selecting a winner from a single smoke run.

## Adaptation

All policies share FMM and a restricted legal ZT arm catalog. Rank improvement over an epoch is the initial bounded reward. This is a deliberately simple surrogate and must be audited for repeated local descent and migration bias. Model inputs are computed before each epoch. Warm-start data is method-specific and excludes the held-out family; comparison of cold and warm starts is reported separately. G1 evaluates censor-aware probability models at multiple time horizons with monotone projection, while G3 uses a single requested horizon. Both use chronological holdout gates, not a claim of unbiased counterfactual prediction. The contextual bandit uses per-arm ridge covariance updates. G4 mutates legal flags/parameters and limits the catalog; G5 uses persistent separate GPU contexts and allocates sequential kernel time, not yet per-warp flag mutation.

## Acceptance

1. CPU tests verify benchmark inputs and policy/telemetry invariants.
2. On RTX 4090, doctor must verify every initial arm's returned scheme.
3. Smoke campaign completes, all emitted bests verify, output and telemetry agree.
4. Compare telemetry on/off, including time and spool size; no claims of low overhead before measurement.
5. Increase repeat count and budget only after confirming the smoke results. Preserve negative results.
6. Compare static continuous vs restart and adaptive policies at identical budgets. Do not mix warm-start with cold-start cost accounting.
7. Only then add cross-ring lifting and per-warp adaptive CUDA scheduling.

## Persistent state intervention

The opt-in persistent mode holds an independent FMM handle per arm and schedules one handle at a time. It keeps active walkers fixed relative to restart mode, but permits more resident memory. New arms inherit the current verified incumbent; existing handles are not migrated or replaced. Context features describe the arm's own incumbent and active time. Local rank gain remains the policy reward; epoch records separately retain global rank progression. This initial comparison bundles context alignment and state retention; a later factorial ablation can isolate these effects. Compare repeated seeds and report reuse, reinitializations, kernel time, and peak resident walkers as well as rank. The conservative allocation cap is not free-memory detection.

## Live record publication

Publication is enabled by default for benchmarks, searches and paired data collection. The verified incumbent is durably queued before continuing search; a separate CPU worker performs fresh catalog comparison, independent exact verification and scoped audited Git publication. Local queue persistence and concurrent CPU/network activity are potential measurement confounders. Keep publication enabled for ordinary comparisons; explicitly record any isolated timing run using --no-publish-catalog. Recover completed archived trials with publish-catalog --run without rerunning GPU work. RaD owns the mathematical catalog; ATS does not modify generated scorecard files. Publication failure never invalidates local evidence. A successful push does not guarantee immediate UI refresh: the independent RaD CI must complete.

## Reward ablation

Local, Global and Hybrid use the same search engine and policy implementation. Local rewards local incumbent gains; Global rewards only trial-wide verified incumbent gains; Hybrid adds a quarter-weight local gain only when no global improvement occurs and the local result reaches within one rank of the global incumbent at epoch entry. All event times refer to exact verification. Classifier labels follow the selected objective and incomplete no-event horizons remain censored. Do not mix training histories from different reward modes. The feature vector and the maximum number of arms remain unchanged to isolate this intervention. Compare final rank and censored time-to-target, not reward sums across modes.

## Scheduling ablation

Keep the observation horizon fixed while varying scheduling blocks (minimum consecutive epochs) and the total Evolution arm cap independently. The default 1/32 preserves historical behavior. Dwell affects persistent adaptive and random policies only; a selected arm remains unchanged for the block, with observations and fitting still performed each epoch. The cap bounds Evolution mutation and resident contexts. Record actual arm switches, decisions, held epochs and final verified rank. Compare cap-only, dwell-only and combined interventions with equal budgets and matched seeds. This is a fixed block experiment, not yet adaptive-duration scheduling.

## Learned duration experiment

Compare fixed, random and learned duration selection with identical arm cap, arm policy, reward, quantum, budget and paired seeds. The first implementation selects an arm with the historical policy and then chooses a block length from 1, 2, 4 or 8 observation quanta. Its separate shared duration Ridge predicts configured clipped reward per wall second using pre-decision state, arm features and duration-context interactions. Completed blocks alone train the duration model. Chronological validation must beat constant and context-only baselines, with random exploration retained; random is the explicit control for the cold/rejected model. Report accepted fits, actual model-driven decisions, completed/censored blocks, chosen duration distribution, rank and censored time-to-target. If no model-driven decisions occurred, the trial is not a test of learned scheduling. Duration training starts cold per trial. No CUDA changes.

## Paired data and transfer

The collection campaign uses fresh independent GPU states for each arm, identical verified input and paired seed within a group, and nested horizons. Record exact witnesses, actual collection cost and provenance. Hold out entire tensor families for action-ranking validation; exclude the eventual evaluation family and known isomorphic twin families completely from fitting. Report normalized gain relative to each group's best observed action, raw gain per second, fixed and random baselines, model acceptance and actual model decisions. Compare frozen learned joint mode against random joint mode and the historical online controller at equal target-search budgets. Report amortized collection cost separately; do not hide training or claim independent samples for nested horizons. Persistent states differ from the fresh-start training distribution. Evaluate migration separately with an explicit rank-gap threshold and retain original behavior by default.
