# ATS-E for SS4 over F₂

The default CPU fixture and optional CUDA fixture exercise the same evolutionary loop. Both are fixed-work checks. The matching CUDA build uses the existing FMM walk kernel and two Rust kernels for checkpoint decisions and walker copies.

## Reproduce the fixture

Run from the ATS workspace root with a fresh output directory.

```sh
out=$(mktemp -d)
cargo test --locked --no-default-features -p ats --example ss4_atse
cargo rustc --locked --no-default-features -p ats --example ss4_atse \
  --config 'profile.dev.package.fmm.opt-level=3' -- -C opt-level=3
target/debug/examples/ss4_atse "$out/run" --seed 51001
```

Six candidates per generation compete on the same eight groups for four generations. Each group uses four distinct verified starts of length 38 or 37 obtained by independent walks from the 40-term construction. There are two continuations per start. Slots 0–3 keep exploring their original start. At intervals of 512, 1024 or 2048 iterations the policy can replace up to two other walks with strictly better incumbents. The receiving walk retains its random stream.

Each child inherits walk settings from one parent and allocation rules from another, then resamples one field. An eight-byte genome encodes the plateau, slack, probe count, checkpoint interval, copy limit, required gain and maximum donor length. Ordinary mutations require no new code generation. The 3×3 archive bins observed plus transitions per 1024 iterations and actual copies per group. Within each cell, selection compares cumulative group hits at lengths ≤31, ≤32, …, ≤37 in that order, then total length reduction. Selection uses fixed iteration budgets and records elapsed time separately.

The champion is saved and reloaded before generating 16 new groups at 36 and 35. The fixed control has plateau 128, slack 4, 16 probes and no cloning. Both receive the same new starts and continuation seeds. Training uses 4096 iterations per walk and evaluation uses 8192. The reference CPU walker differs from the production CUDA walker. Treat the results as implementation checks only.

The output directory contains the full lineage and outcomes in `train.jsonl`, the winning genome in `champion.json` and panel seeds, archive and paired evaluation in `summary.json`. Every group minimum is verified. Group minima of length 32 or lower are saved as schemes. Replays exclude elapsed and verification times from equality checks.

## Compile only the device code

Use a Rust toolchain with the matching nvptx64 core target and ptxas on PATH. The build script accepts an isolated sysroot in ATSE_SYSROOT. For this host the local configuration is shown below.

```sh
out=work/ss4-atse-v1
ATSE_SYSROOT="$PWD/$out/sysroot" PTXAS=/usr/local/cuda-13.5/bin/ptxas \
  crates/ats/examples/ss4_atse/build-device.sh "$out"
```

Elsewhere install the matching target with `rustup target add nvptx64-nvidia-cuda` and omit ATSE_SYSROOT. The standalone build was tested with Rust 1.99.1. It enables the unstable PTX ABI and intrinsics via RUSTC_BOOTSTRAP scoped to atse_device. LLVM emits generic PTX and ptxas assembles it for sm_89 by default. This path has no dependency on cuda-oxide or nvcc.

The two entry points are compiled in one module. The first takes one genome per group and best lengths and emits a packed u32 plan for each group. The second applies plans to the FMM binary32 state layout, including the best lengths, nonzero counts and stagnation reset. The copy kernel requires exactly two 1D blocks per group. See device.rs for the full ABI and memory contracts.

## Use the optional GPU backend

Build from the ATS workspace root. The wrapper requires a matching FMM archive and stops if it is missing. This example uses internal FMM layout declarations, so the archive must match the checkout, target architecture and build flags. The example uses the CUDA Runtime library API, tested at build time with CUDA 13.5. The host adapter compiles with C++17. The optional feature is `atse-gpu`. Other Cargo builds keep the standard FMM build behavior, including the possibility of a full nvcc build on a cold cache.

The following paths select the prebuilt archive and isolated Rust target used on this host. Adjust them for another machine. The wrapper only builds the example.

```sh
export CUDA_HOME=/usr/local/cuda-13.5
export ATSE_SYSROOT="$PWD/work/ss4-atse-v1/sysroot"
export FMM_PREBUILT_GPU_LIB="$PWD/target/fmm-cuda-cache/a2f2b3999f80421c5320267541454c9b/libfmmgpu.a"
ex=crates/ats/examples/ss4_atse
"$ex/build-gpu.sh" --offline
bin="$PWD/target/debug/examples/ss4_atse"
"$bin" --help
```

Even in this binary the default backend is CPU. The `--fixture` flag writes an isolated Visualis spool with actual CPU results and never contacts the collector. No mock device speed is reported. Use a fresh directory.

```sh
tmp=$(mktemp -d)
"$bin" "$tmp/run" --fixture
visualis validate --check-layout "$tmp"/run/fixture-spool/atse-fixture/{definitions,pending}/*.json
```

The GPU invocation in a separately authorized Agent Angel working directory is `"$bin" result --backend gpu --seed 51001`. It requires a fresh ATS session, its ID in `session-id`, the matching `A2_SESSION`, a unique `A2_RUN_ID` and the configured `VISUALIS_SPOOL`. CUDA starts only after the collector removes the first measurement within 25 seconds. The collector can go offline after startup. A stop request in `.a2/stop` is honored between panels, with exit code 75. A failed trial retains partial records and an error file. There are no automatic restarts.

The device preflight compares 64 walks for four chunks on a separate continuation seed against the public FMM step and copy API. It requires an actual replacement, identical packed plans and counters, and identical current and best schemes. It verifies both banks over F₂. A mismatch aborts the run. The timings and launch configuration go into `parity.json`.

Each candidate starts with a fresh FMM search. A single genome controls all 256 groups of eight walks in one panel. The eight training groups repeat 32 times and the 16 held-out groups repeat 16 times. They are repeated continuations with independent walker indices. Each panel uses a common seed and FMM derives its streams from that seed and the walk index. Control and winner receive identical initial streams. Repeats share starts and must not be interpreted as independent source schemes. The two-phase fixture is a sanity check with equal iteration budgets. A throughput comparison would require a separate equal-time trial.

Evolution and verification run on the CPU. Per candidate the host queues the FMM walk and the eligible Rust plan and copy launches on the same stream. The control skips both Rust launches. There is one final event wait for the full loop. The counters, copy log and best schemes return after that loop. Every group minimum is independently checked. Each trial reports CUDA event time for the loop, verification time and total wall time. The dashboard has four progression charts and two paired comparisons split by starting length. Null results indicate pending arms. The prior 32 and target 31 are local binary references. The example writes results locally.

## Check the adapter without a GPU

After a CUDA build, the following host test intercepts the CUDA calls. It checks dimensions, dispatch order, skipped checkpoints, log offsets and synchronization in 48 cases. The unit tests check the packed policy and copy logic and the embedded cubin. Neither test runs a kernel on hardware.

```sh
out=$(dirname "$(find target/debug/build/ats-*/out -name walk_layout.hpp -print -quit)")
c++ -O1 -std=c++17 -fsanitize=address,undefined -I"$out" -I"$CUDA_HOME/include" \
  "$ex/bridge-test.cc" -o "$tmp/bridge-test"
"$tmp/bridge-test"
cargo test --locked -p ats --example ss4_atse --features atse-gpu
```
