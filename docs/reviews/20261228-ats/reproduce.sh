#!/usr/bin/env bash
# CPU-only diagnostics for the reviewed revision. Never patch the active checkout.
set -euo pipefail
export LC_ALL=C CUDA_VISIBLE_DEVICES=""
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
rev=a9339898a34538b6cf71d7736077fe580cb00317
seeds=runs/20261228-sk10-sk9-zt-180m/seeds
mode=${1:-probes}
case "$mode" in
    probes|quick|six) ;;
    *) echo "Use probes, quick or six" >&2; exit 2 ;;
esac
mkdir -p "$repo/work"
out=$(mktemp -d "$repo/work/review-a933989-XXXXXXXX")
echo "Review files in $out"
export CARGO_TARGET_DIR="$out/target" CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2}
mkdir "$out/source"
git -C "$repo" archive "$rev" Cargo.toml Cargo.lock crates protocol benchmarks dashboards "$seeds" |
    tar -xf - -C "$out/source"
cd "$out/source"
test_args=(--offline --locked --no-default-features)
if [[ "$mode" == probes ]]; then
    cat "$here/probes.rs" >> crates/ats/src/harvester.rs
    cargo test "${test_args[@]}" -p ats review_a933989 -- --test-threads=1 --nocapture
    exit 0
fi
rustc --version
build=(rustc --edition 2024 -O -C codegen-units=3 --crate-name fmm --crate-type rlib crates/fmm/rs/lib.rs)
"${build[@]}" -o "$out/libbaseline.rlib"
patch --batch --fuzz=0 -p1 < "$here/solver.patch"
cargo test "${test_args[@]}" --workspace
"${build[@]}" -C metadata=prototype -o "$out/libprototype.rlib"
rustc --edition 2024 -O "$here/compare.rs" --extern "baseline=$out/libbaseline.rlib" \
    --extern "prototype=$out/libprototype.rlib" -o "$out/compare"
n=1
if [[ "$mode" == six ]]; then n=3; fi
small=("$seeds"/sk9/*.scheme.txt)
large=("$seeds"/sk10/*.scheme.txt)
"$out/compare" "${small[@]:0:n}" "${large[@]:0:n}" | tee "$out/compare.csv"
