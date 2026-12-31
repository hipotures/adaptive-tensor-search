# SS4 core search over F₂

The hybrid search fixes selected triples in a reference decomposition of the product of two symmetric 4 × 4 matrices. It looks for a decomposition with at most 31 terms. The diagnostic binaries replay individual projection trees. A projected model blocks an exclusion in that direction. Only a verified decomposition of the original tensor can establish an upper bound. An open search or a solver timeout cannot establish a lower bound.

## Build and test

This is a standalone Cargo workspace so the rest of ATS builds without Nodus. Place the Nodus checkout next to adaptive-tensor-search. The supported revision is in [nodus.rev](nodus.rev). The F₂ SAT encoder, centroid, Koszul bounds, mixed substitutions and bounded quotient search belong to Nodus. SS4 selection, replay, diagnostics and the CUDA scheduler live here. Edit these sources directly. Prepared jobs contain immutable snapshots.

From this directory on Linux with Rust 2024 support and Node.js 22 or later, run

```bash
git -C ../../../nodus rev-parse HEAD
cat nodus.rev
cargo test --locked
(cd reference && node verify-tables.mjs)
cargo build --release --locked --bins
```

With a CUDA host, set CUDA_HOME and optionally FMM_PREBUILT_GPU_LIB to an archive built from the same FMM revision. Run

```bash
cargo test --locked --features gpu --bin ss4-hybrid
cargo build --release --locked --features gpu --bin ss4-hybrid
```

## Stages

| Executable | Input | Purpose |
| --- | --- | --- |
| ss4-hybrid | Embedded v9 tables or a stopped hybrid job | Run parallel Nodus partitions, pivot DFS and CUDA walks on unprojected residuals. |
| ss4-diag | Hybrid reductions | Replay the v10.3 sample and classify unresolved children. |
| ss4-compare | Diagnostic baseline | Compare one-mode and mixed projections on the same parents (v10.4). |
| ss4-adaptive | Mixed children | Price the DFS cap and cover one AB grid with conditional B cuts (v10.5). |
| ss4-sample | Adaptive policy and mixed plans | Select nine parents across three orbits and record unfinished branches (v10.6). |
| ss4-continuation | Sample maps, sealed chunks and audit | Retry saved leaves, check multiplicities after each B cover, then try SAT on sparse survivors. |

The diagnostic stage checks the five historical deferrals against the archived input. Replaying with a newer reducer can change their outcomes. The optional diag/verify-probe.mjs cross-check is specific to the original single-exclusion report. The later stages replay the specific v10 experiments. They check cohort sizes and the calibrated policy. A different sample or a different number of unfinished leaves may require a new experiment definition. The 26 saved leaves are restarted at their roots. Dual SAT encodings are computational checks without proof certificates.

## Multiplicity checks and replay

The continuation accepts a complete cover or a separate Nodus capacity proof. Only explicit unrestricted algebraic exclusions supply prefix premises. Each entry records the source mask, branch index, compact kernel and excluded cap. A contraction of rank k requires at least k active terms. The reducer checks whether all permitted multiplicities can supply them, spending up to 32 fresh checks per refinement at 4,096 DFS nodes each. Successful inferences are checked again. A prefix can close with a projected model still present.

After all three inconclusive B attempts, run lazy subspace separation with 512 pivots and try at most 4,096 profile steps. Before SAT, try lifting up to 32 projected models per attempt with at most 2^17 kernel choices each. Finally try a complete one-step cover on the smallest axis, with 4,096 profile steps and up to 4,096 choices per model. The replay checks fresh exclusions again. Each `prefix_model` is a verified witness for one cell at cap 18. It cannot certify the parent. Failed individual lifts and exhausted budgets supply no exclusion.

The final summary records prefix proofs in the sealed records indexed by `capacity_ids`. With 1 to 64 remaining cells it also tests the parent using the actual AB or BA order. Sparse inner covers are checked even when the outer contraction forces only one term. A successful `capacity_parent` closes the parent independently and leaves the individual cell statuses unchanged. The native audit replays these proofs in the same pass that validates their source records. The optional JavaScript cross-check uses `SS4_CHECKER` when auditing elsewhere.

To re-evaluate deferred v10.7 prefixes and parent implications, run the current release binary from the original job directory after checking the manifests. This mode reads the archive and prints JSON to standard output.

```bash
/absolute/path/to/ss4-continuation --replay-capacity
```

Replay regenerates the selected tensors and quotient fingerprints, checks branch identities and repeats the tighter searches. Archived exclusions remain premises. This diagnostic leaves checkpoints unchanged and makes no global SS4 decision.

The archived v9 input is represented by four small tables and the complement of the 12,137 open pivot indices. The reference check verifies all 1,600 coefficients, the release counts and the digest of the original sorted lists. It does not rerun past exclusions. The v9 reference implementation is under src/prior. Raw logs, checkpoints, compiled artifacts, credentials and historical run directories remain outside Git.

## Prepare a job

Use a clean checkout of both pinned sources, cached Cargo dependencies, Visualis and jq. Build mv-protocol in the ATS release directory for the additional compatibility check. Preparation writes a fresh directory under work/ss4-core/runs, or under SS4_RUNS if set. It builds from Git archives, checks prior manifests, runs an isolated fixture and validates its Visualis files. The hybrid fixture uses the GPU. Preparation never submits a campaign.

```bash
./prepare.sh hybrid
./prepare.sh continuation /absolute/path/to/completed-sample-job
```

Each CPU stage takes its immediate predecessor directory. Keep the parent path recorded by the adaptive job accessible for sample preparation. The continuation also uses the sample's isolated fixture. For a cooperative hybrid stop, pass the stopped job directory after hybrid. The hybrid clock includes the time already spent in the parent. Use a new directory for every run. Submit only an authorized prepared directory through Agent Angel with the generated memo.md, session-id and bash ./worker.sh. The hybrid stage and GPU-enabled continuation require gpu-session. CPU diagnostics use cpu-strict. The adaptive, sample and continuation workers use the original 12-core CPU affinity on the experiment host.

After completion, check inputs.sha256 and results.sha256 with sha256sum -c from the job directory. For continuation and level seven, require exit code zero and a manifest covering both native audit files. Earlier diagnostics use `node audit.mjs`. The additional sample/inspect-v106.mjs and continuation/inspect-v107.mjs scripts write versioned frontier summaries when run from the corresponding completed job. Never edit the job's source, parent data or checkpoints in place.

## Parallel continuation with optional CUDA

The continuation schedules whole prefixes in a shared queue with at most 12 workers. Within each prefix the projections and retry order stay local. The initial 26-leaf pass still parallelizes across leaves. Only one Nodus portfolio may run at a time. Each worker seals its new record in memory. The coordinator queues the bytes before updating its live map. A single background writer takes a snapshot every 60 seconds of monotonic time across all passes and waves. Completion and controlled stops drain the last partial interval before the final summary. A verified GPU hit is persisted immediately. The dashboard publishes every ten seconds independently of the checkpoint clock. Completed files take priority during recovery even if they are out of order. Per-parent nanoseconds sum work across workers and can exceed elapsed time.

Use `SS4_CUDA=1 ./prepare.sh continuation /absolute/path/to/sample-job` for the GPU-enabled version. Set CUDA_HOME and optionally the matching FMM_PREBUILT_GPU_LIB before preparation. Run `continuation/check-restart.sh /absolute/path/to/prepared-job` to validate replay and hole recovery on temporary copies. These fixtures use the GPU when the checker has CUDA enabled. Use gpu-session for that build in A2. The CPU-only build remains the default.

A dedicated GPU thread rotates among the unprojected SS4 residuals for parents with pending or deferred cells. Every batch uses 4096 walkers for up to five seconds. Fresh starts use the current CPU pivot list and random perturbations. The CPU never consumes negative GPU evidence. Each launch checks the best residual rank against 22. A hit is restored with the nine fixed terms and checked against the full tensor before being saved. The CPU finishes in-flight records and drains the writer. GPU work ends at the search deadline, a verified hit, a stop or exhaustion of the CPU queue.

Inspect results/starts.jsonl, results/cuda.jsonl and the runtime object in results/summary.json. GPU ranks in Visualis include the fixed terms. The latest minimum is a snapshot of the active walkers. The best is cumulative for this execution. The native audit independently reconstructs the product of symmetric basis matrices and checks all witness coefficients.

## Level 7 sweep

The level7 stage of ss4-continuation takes the open pivot cursors from the pinned v10.3 hybrid checkpoint. Of 11,078 open parents, one was closed in v10.5 and nine by the phase 2 run. The queue inherits these ten conditional exclusions. It orders the remaining 11,068 names deterministically by a hash within each orbit. Each wave selects one parent from each nonempty orbit. Its coverage does not change the original hybrid checkpoint or the separate SAT partition.

Set CUDA_HOME and FMM_PREBUILT_GPU_LIB as above. Prepare the first run with the three archived job directories. Pass the previous level7 directory alone to prepare another segment.

```bash
export SS4_V103=/path/to/hybrid-v103 SS4_V105=/path/to/adaptive-v105
./prepare.sh level7 /path/to/phase2-continuation
./prepare.sh level7 /path/to/previous-level7
```

Use the 16r_1g profile on this host. Each segment defaults to 600 seconds. Set `SS4_LEVEL7_SECONDS=3600` when preparing a job for an independent one-hour segment. The sealed `budget_s` file sets both the dashboard budget and the deadline, reserving 13 seconds for draining work. Prior segments do not consume this budget. The worker uses CPUs 0–15, 16 prefix workers and at most one 16-thread SAT portfolio. GPU batches follow the active orbits and pivot hints with a separate seed range. The ten-second dashboard displays cumulative parent coverage, the active wave and segment GPU ranks. Final hashing and audit run outside the search timer.

Before launch, the checker reconstructs each parent from its original pivot and checks the compact dimensions. There are 11,002 grids of 32 × 512 and 66 grids of 32 × 256. Select a mixed AB or BA plan, using coordinate projections if the preferred plan uses C. Index cells as A + 32 B. The first screen uses 16,384 DFS nodes at cap 18. A verified model stays local. Only unresolved cells with a supported B width enter the 65,536-node continuation and phase 2 checks. In these grids 0 denotes unscreened, 1 direct exclusion, 5 direct model, 6 refinement exclusion, 7 pending refinement, 8 or 9 deferred and 10 unsupported. Missing decisions never count as exclusions.

One persistent screening pool serves all level-seven waves. Each worker claims a single cell at a time from the missing blocks at the same offset across active parents. The coordinator restores the historical 16-way strided order before queueing prefixes or sealing blocks. A stop or deadline is checked between rounds, so up to one block per active parent can finish in flight. A resumed wave reads sealed blocks and schedules only the missing ones.

After screening, refine the first eighth of the outer rows (up to 32 rows) and import all existing records. Hold back up to two inner indices with the most pilot survivors. This ordering works for both AB and BA grids. It makes no identification between the kernels of different compact tensors. Once the remaining prefixes have run, try a nested multiplicity proof across all outer directions. Each inner search has a budget of 32 checks. If the proof fails, return the held prefixes to ordinary refinement while budget remains. Check the completed grid again.

Only a verified whole-parent proof can bypass pending refinement. Those cells keep state 7 and have no individual negative decision. In each parent summary, `bypassed` counts these cells separately from `pending`, `cuts` and deferred work. `held_directions` lists pilot choices. `parent_checks` and `parent_check_ms` report the parent passes and their elapsed cost. Replay rebuilds cap-18 premises from the exact stored grid and recomputes tighter checks. Older sealed waves use the original proof rules.

The writer saves screen blocks of 1,024 cells before the corresponding prefix packs. Each parent has one atomically replaced `prefixes.bin` with an eight-byte `SS4PFX01` magic, 16,384 little-endian u32 byte lengths and the individually sealed records in index order. Each record is a zlib stream or raw JSON beginning with an opening brace. The reader also supports uncompressed packs. Zero length means absent. Legacy individual records remain readable alongside packs. Each completed wave is published only after its records and maps have been synced. During a run, the live counters include queued writes. An abrupt crash can lose the current interval and an in-flight batch. Only a finished manifest permits automated resume. A subsequent segment skips completed waves, including those with unresolved parents, and recovers partial work in each unsealed wave. For a matched timing comparison, start both segments from the same predecessor. Pending and deferred counts remain separate.

Single algebraic attempts that exclude every leaf without inherited terms, SAT, alternate masks, capacity or witnesses use the compact `all_cut_v1` format. A reason code and visited node count are kept for each ordered leaf. The record binds the ordered child fingerprints with SHA-256. The Rust reader regenerates every child, verifies the aggregate digest, and restores the decisions. Per-leaf profiling counters and span diagnostics are omitted for these covers. All other cases retain the full JSON payload. The offline JavaScript cross-check reads the decisions and seals. The native audit also verifies the regenerated children.

On a shared filesystem, preparation and restart hard-link evidence files for parents in completed waves. The checker skips those directories and verifies their hashes again. Treat archived evidence as immutable. Editing a hard-linked file in place affects every linked archive. Partial parents, logs, receipts and summaries always get private copies. Copies across filesystems use the standard copy path.

## Native finalization

For level seven and continuation, the worker runs `./checker --finalize` after search. No Node.js process is needed on these workers. Preparation still uses Node.js for reference tables and legacy imports. The native checker hashes the files in parallel, checks the queue, reconstructs the maps, validates local witnesses, replays dependent proofs and checks GPU evidence. It prints progress and elapsed time on stderr. Archived algebraic exclusions and dual SAT answers remain premises. This is a conditional coverage audit.

On success the checker writes `results/audit.json` and `results/audit-index.json`, then atomically publishes `results.sha256`. The latter also covers the logs and exit code. A cooperative pause (75) during search or audit publishes a checksum manifest without an audit receipt. It may carry the last sealed input index as `results/audit-cache.json`, including across multiple pauses. This file contains only previously verified entries. Never treat a pause, audit failure or missing manifest as a verified result.

Completed level-seven waves and parked waves awaiting only SAT qualify for audit reuse. Preparation checks the preceding manifest and seals the inherited index or cache as an input. Every segment rehashes the files. An entry binds the replay rules, queue digest, fixture flag, complete parent summary and every file path and digest under that parent. A changed file triggers fresh replay of that parent. When a fully screened Open or SAT row gains only a cross-mode or profile proof, the checker verifies the old row against the current files and replays the new proof against that same grid. Unfinished screening, partial refinement, wave consistency, global totals and current GPU evidence are always checked.

Version 2 uses a build-time digest of the Rust replay sources, dependencies in the lockfile, shared grid construction and Nodus sources. Scheduling and display changes alone preserve reuse. Keep all verification dependencies in the digest when moving code. A missing or incompatible index triggers a cold replay. The two hashes in `continuation/audit/legacy-v1.txt` authorize migration only from the reviewed 3e03128 checker executable to its matching v2 replay rules. Do not refresh this pair when changing the verifier.

Set `SS4_FULL_AUDIT=1` during level-seven preparation to force a fresh audit and index after search. Run `./checker --audit` in the job directory for a full read-only replay that ignores the index. Use `../checker --audit --fixture` inside the isolated fixture. The optional reference check is `node audit.mjs`. Compare parsed JSON because key order can differ.

For a regression check, set `SS4_CHECKER` to the new continuation executable. Run `bash continuation/check-audit-cache.sh` and `bash continuation/check-incremental.sh PREVIOUS_PARENT_FINISH_JOB NEWLY_CLOSED_PARENT`. The second test uses an isolated one-parent copy and compares against the previous checker's full replay.

### Level-seven SAT policy

Preparation seals `SS4_LEVEL7_SAT` in `sat-policy`. The default `deferred` tries a whole-parent proof before spending SAT time. It shares exact leaf answers within a wave and checks the parent again after a new cell exclusion. A reused SAT entry has `reused: true`, takes zero milliseconds and still counts as a logical check. Unknown answers supply no exclusion. The `inline` policy retains the previous prefix policy. The `off` policy leaves unresolved cells open. Standalone continuation retains inline SAT.

SAT refinements update the live record and replace earlier queued versions at the next checkpoint. On restart it imports saved checks, resumes partial attempts and stops at the first inconclusive result. In deferred rows `sat_pending` counts open prefixes awaiting SAT. These are included in both `pending` and the deferred cell count. A successful parent proof discharges this work without changing individual cells. A wave with unfinished SAT work stays unsealed.

### Deferred SAT and level-seven recovery

A wave can yield to later work only after screening and ordinary refinement finish or a verified parent proof covers the remaining prefixes. During deferred refinement the checker retries unresolved children of the best complete cover with 262,144 DFS nodes. It rechecks multiplicity and tight residuals on the surviving directions. An inconclusive result supplies no negative premise. Parent proofs also support rank-four tight contractions. The auditor regenerates these inferences and retains the previous proof engines for archived records.

All ordinary waves take priority over SAT. Only after the last wave has finished screening and algebraic refinement does the coordinator rotate the SAT backlog in 500 ms turns. The portfolio keeps the full CPU allocation. A running solver call and its independent confirmation may finish beyond the turn. Parked waves release their pack handles. The queue retains prefix IDs and reads the latest record from the pending checkpoint or durable pack when needed. No extra checkpoint is required to switch phases.

Rows retain their queue indices throughout the segment. Only completed waves receive seals, including completed waves after a SAT gap. Resume carries parked rows unchanged through screening and reconstructs outstanding IDs from the saved records when SAT begins. Audit requires exact agreement between the wave files and the summary. Only pending SAT work can precede a later wave. An exhausted SAT queue can still leave an open parent.

A secondary cover can remove a stubborn column from the set of required directions. Each row uses its actual compact coordinates. Only established exclusions for the same kernel can be transferred. Every other required image needs its own unrestricted exclusion. A complete row proof leaves the original grid intact.

### Revisit archived UNKNOWN attempts

For a complete screened level-seven checkpoint with deferred SAT bookkeeping, prepare one algebra-only segment with

```sh
SS4_LEVEL7_REVISIT=1 SS4_LEVEL7_SECONDS=3600 ./prepare.sh level7 /path/to/previous-level7
```

Preparation checks the queue digest, parent order and pending counts. The sealed `level7-mode` selects `--revisit-unknowns` for the worker. The dashboard title starts with the short ATS revision and `Revisit UNKNOWN`. The stage requires the usual level-seven build. It runs neither SAT calls nor GPU walks. Omit the option for a standard continuation.

The checker retains archived attempts, including inconclusive answers. It checks parent implications first, then queues map states 8 and 9 on surviving Open and SAT grids. Local models stay live. Only a new proof changes the exclusion map. The deep pass prioritizes smaller unresolved covers. A later revisit queues still-open records again and may repeat unsuccessful work. A completed pass can finish before the time limit. Its `Algebra complete` phase indicates completion of this pass only. Use the full worker output after native finalization or a manifested cooperative pause for the next segment. Reduced performance fixtures cannot be resumed.

For a paused algebra pass, use `SS4_LEVEL7_REVISIT=parents SS4_LEVEL7_SECONDS=300 ./prepare.sh level7 /path/to/previous-job` to check only the outstanding parents against their saved grids. The sealed worker runs `--finish-parents` without prefix search, SAT or GPU walks. It can finish early. `Parent checks complete` means every remaining parent was checked, including cases with no proof. It makes no claim about coverage of the interrupted prefix search. The final audit runs outside the search budget. A cooperative stop still saves a resumable manifest without an audit.

The deep algebra pass reserves 10% of its search budget (up to 30 seconds) for parallel parent checks. The phase totals include scheduled and completed parent counts. Run `bash level7/check-revisit.sh` to test policy selection, input rejection, command dispatch and finalization.
