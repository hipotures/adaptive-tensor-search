#!/usr/bin/env bash
# Compile only. No driver, GPU, nvcc or external crates are used.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:?expected a directory for PTX and cubin output}
mkdir -p "$out"
args=()
if [[ -n ${ATSE_SYSROOT:-} ]]; then args+=(--sysroot "$ATSE_SYSROOT"); fi
# Use the shipped nvptx64 core target. Select the real architecture at assembly.
# This opt-in to the experimental PTX ABI applies only to this standalone crate.
RUSTC_BOOTSTRAP=atse_device "${RUSTC:-rustc}" --crate-name atse_device --edition 2021 \
    --crate-type lib --target nvptx64-nvidia-cuda "${args[@]}" -C opt-level=3 \
    -C panic=abort --emit "asm=$out/atse_plan.ptx" "$src/device.rs"
grep -q -F '.visible .entry atse_plan(' "$out/atse_plan.ptx"
grep -q -F '.visible .entry atse_copy(' "$out/atse_plan.ptx"
"${PTXAS:-ptxas}" --verbose -arch="${FMM_CUDA_ARCH:-sm_89}" \
    "$out/atse_plan.ptx" -o "$out/atse_plan.cubin"
