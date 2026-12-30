# SS4 over F2 — guard, event capture and replay

`ats ss4-analyze` runs on CPU. The opt-in `--ss4-escape` path also verifies and classifies samples during GPU runs. The ordinary FMM kernels and the separate ATS-E policy trainer do not use this scoring path.

## Replay saved schemes

From the repository root, build and run the controls without a GPU.

```sh
cargo build --locked --no-default-features -p ats
target/debug/ats ss4-analyze --component-limit 64 crates/ats/tests/data/*.scheme.txt
```

For a recorded trial, set `log` to the attempt's `discovery.jsonl`. Choose a fresh directory for `--cases`. The command prints one JSON record per matching sample and a count summary on stderr.

```sh
target/debug/ats ss4-analyze --only-length 33 --max-inputs 1000 \
  --component-limit 512 --cases replay-cases "$log" > replay.jsonl
```

- The default input limit is 64 after filtering. Component exploration defaults to 512 states per distinct input. Zero disables exploration. The state limit does not bound total wall time or memory.
- Each scheme is checked against all 1,600 SS4 coefficients over F2 and the independent FMM verifier. Zero terms are rejected. Length means number of summands, an upper bound on rank.
- `first_identical` identifies repeated multisets of triples. The full sorted `gl_tau_key` is minimized over 20,160 basis changes with both orientations. `gl_tau_class` is a local sequential ID, useful within one invocation. Different GL/tau classes can still be connected by flips.
- `c32` requires exact membership in the known component up to GL and tau. `pivot_to_c32` certifies that a length-33 input can return to it. In `pivot_mode_i_j_k`, slots i, j and k share input d. Their outputs sum to zero. XOR input 1−d of k into the corresponding inputs of i and j, then remove k. Indices start at zero in the serialized order.
- `outside_c32` describes a verified length-32 state outside that equivalence test. `target` in the classifier means length at most 31. `unresolved` carries no novelty reward. No unverified observation updates a rank record.
- Each case includes a scheme and JSON with component information. The search explores both ordinary pair flips for each shared mode and performs immediate deterministic merges. `complete` concerns only the equal-length graph under these rules. On truncation the edge total and frozen set are unknown. The reported moving basis spans the observed moving input terms along each mode. A separate local check tries the first linear dependence it finds in a shared-factor slice at each state. Reductions are verified. Non-C32 examples are also exported when found. No component result establishes a global lower bound.

## How to read an escape trial

E counts A/B factors in orbits 3 and 6. E34 means length 34 with E positive. The short guard rejects a net decrease in E for the configured number of full iterations. The preserve stream maintains E positive once entered, until a restart, a host replacement, or a settled state reaching the configured target. An actual target overrides both guards. A possible collision alone never authorizes loss. Group reduction is disabled while guarded. Restarts and clones start new generations.

- `epochs.jsonl` and `trap-summary.json` contain cumulative per-stream counters. E34 entries include initialization, copies, host replacements, reloads, bridges and other moves. Each episode has one first exit or remains active. At each measured boundary the runner checks the balance and the bridge follow-up counts. The target column in E34 exits is fixed at length 31 or lower. Loss of E before that takes precedence over a length decrease.
- The 100-iteration observations distinguish continuous E, E at the endpoint and presence of the injected vector in the original input mode at that endpoint. The vector could have disappeared and reappeared. The displayed continuous-E fraction uses all autonomous injections, including interrupted and pending observations. The stream table gives the denominator that completed follow-up. Host replacements do not create autonomous injection records.
- `discovery.jsonl` stores verified transition samples, with walker, generation, parent, E34 episode counter, step, operation and before/after counts. A generation with no parent has null parent fields. Initial positions and reloads are counted separately from sampled kernel moves. Each stream has five independent queues of 128 records per epoch, for length ≤31, off-signature 32, E33, E34 and matching-signature 32 in that order. `dropped_by_stream` uses that order. Under saturation these are the first queue reservations, a biased sample. Transition totals remain separate. Use the log for reproduction, never to estimate probabilities under overflow.
- The first eight unresolved E33 records per trial get a bounded online GL/tau and 64-state analysis, charged to trial wall time. The log allows further CPU analysis. Snapshot occupancy excludes initial and duplicate final observations. Pure orbit 2 requires every A and B factor in that orbit. The stall intervention still uses its own stream-specific heuristic. Nearest-rank percentiles use completed stall counts with an overflow bin above 8,192 iterations.
- Visualis uses `ss4-flow-v1`, `ss4-discovery-v1` and version 2 of the trap datasets. An experiment definition is immutable. Use a fresh experiment for a new run.

## Build and regression checks

```sh
cargo test --locked --workspace --no-default-features
export CUDA_HOME=/usr/local/cuda
unset FMM_PREBUILT_GPU_LIB
cargo build --locked --features gpu -p ats
```

The cache in `target/fmm-cuda-cache/objects` uses per-translation-unit dependency lists from nvcc, content digests, compiler versions, target, architecture and flags. Test and build profiles share matching objects. A cold cache still needs a full build. A prebuilt archive bypasses invalidation and must match the new FFI.

The CUDA regression `gpu_ss4_post_merge_guard_and_event_log` uses one iteration on 4,096 walks from two controlled preimages. It tests blocked and allowed reductions, a genuine target override and queue draining. Set `SS4_REGRESSION_DIR` to an existing private output directory to retain `verification.json` and `discovery.jsonl` during that test. The separate multi-epoch test covers selection, replacements, accounting and tensor verification. Run device checks on an idle CUDA host with the project's Visualis monitoring. These are engineering checks. They do not measure throughput or the frequency of new families on independent starts.
