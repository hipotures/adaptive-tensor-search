#!/usr/bin/env bash
# Materialize paired binary and signed ATS banks in a new directory.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
seeds="$root/runs/20261228-sk10-sk9-zt-180m/seeds"
out=${1:?usage: restore.sh work/NEW_DIRECTORY}
mkdir -- "$out"
out=$(realpath -- "$out")
(cd "$here" && sha256sum -c SHA256SUMS)
rustc --edition 2024 -O --crate-name fmm --crate-type rlib "$root/crates/fmm/rs/lib.rs" -o "$out/libfmm.rlib"
rustc --edition 2024 -O "$here/signs.rs" --extern "fmm=$out/libfmm.rlib" -o "$out/signs"
for fmt in sk9 sk10; do
    case "$fmt" in
        sk9) bank=sk9-r306; ext=tar.xz ;;
        sk10) bank=sk10-r416; ext=tar.gz ;;
    esac
    dir="$out/$fmt"
    mkdir -p "$dir/binary"
    tar -xf "$seeds/$bank.$ext" -C "$dir/binary"
    (cd "$dir/binary" && sha256sum --quiet -c "$seeds/$bank.sha256")
    xz -dc "$here/$fmt.signs.xz" | "$out/signs" restore "$dir/binary" "$dir/signed"
    (cd "$dir/signed" && sha256sum ./*.scheme.txt) > "$out/$fmt.signed.sha256"
done
(cd "$out" && sha256sum -c "$here/manifests.sha256")
