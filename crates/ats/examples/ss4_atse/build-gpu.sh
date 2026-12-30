#!/usr/bin/env bash
# Build the opt-in example without falling back to an FMM nvcc rebuild.
set -euo pipefail
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA toolkit directory}"
: "${FMM_PREBUILT_GPU_LIB:?Set FMM_PREBUILT_GPU_LIB to the matching libfmmgpu.a}"
FMM_PREBUILT_GPU_LIB=$(realpath -e -- "$FMM_PREBUILT_GPU_LIB")
test -f "$FMM_PREBUILT_GPU_LIB"
export FMM_PREBUILT_GPU_LIB
cd -- "$(dirname -- "$0")/../../../.."
cargo rustc --locked -p ats --example ss4_atse --features atse-gpu \
  --config 'profile.dev.package.fmm.opt-level=3' \
  --config 'profile.dev.package.ats-ml.opt-level=3' \
  "$@" -- -C opt-level=3

# Cargo tests without default features can replace the unqualified example.
# Stage a separate copy and probe its feature gate without opening CUDA.
bin="${CARGO_TARGET_DIR:-target}/debug/examples/ss4_atse"
if [[ -n ${ATSE_GPU_DEST:-} ]]; then
    install -m 700 -- "$bin" "$ATSE_GPU_DEST"
    bin=$ATSE_GPU_DEST
fi
err=$(env -u A2_RUN_ID "$bin" /dev/null --backend gpu 2>&1) && exit 1
if [[ "$err" != *"GPU requires a Visualis-enabled Agent Angel run"* ]]; then
    printf 'GPU build check failed for %s (%s)\n' "$bin" "$err" >&2
    exit 1
fi
printf 'Verified GPU feature gate for %s\n' "$bin"
