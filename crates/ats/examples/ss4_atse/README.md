# ATS-E for SS4 over F₂

This is a bounded CPU smoke test of an evolutionary search and two standalone Rust CUDA kernels. The CPU walker executes the search. No command here launches a GPU workload.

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

The two entry points are compiled in one module. The first takes one genome per group and best lengths and emits a packed u32 plan for each group. The second applies plans to the FMM binary32 state layout, including the best lengths, nonzero counts and stagnation reset. The copy kernel requires exactly two 1D blocks per group. See device.rs for the full ABI and memory contracts. The existing FMM walk parameters still apply to an entire launch. Group genomes with common plateau, slack and probe settings for a future device runner.

The PTX and cubin have no production launcher here. Hardware parity, memory safety on the GPU and throughput still require an instrumented device test. Building with the gpu feature only reads the FMM build flags on the host. A matching prebuilt libfmmgpu.a can be linked using FMM_PREBUILT_GPU_LIB.
