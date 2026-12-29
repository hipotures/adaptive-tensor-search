#!/usr/bin/env bash
# Run in the ATS checkout. Argument one is a fresh local path under work/.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
inputs=$PWD/runs/20261228-sk10-sk9-zt-180m/seeds
out=${1:?usage: reproduce.sh work/NEW_DIRECTORY [all|prepare|geometry|signs|compare]}
stage=${2:-all}
case "$stage" in
    all|prepare|geometry|signs|compare) ;;
    *) echo "Invalid stage" >&2; exit 2 ;;
esac
if [[ $stage == all || $stage == prepare ]]; then
    mkdir -p work
    mkdir "$out"
    mkdir "$out/final10" "$out/final9"
    tar -xf "$inputs/sk10-r416.tar.gz" -C "$out/final10"
    tar -xf "$inputs/sk9-r306.tar.xz" -C "$out/final9"
    (cd "$out/final10" && sha256sum --quiet -c "$inputs/sk10-r416.sha256")
    (cd "$out/final9" && sha256sum --quiet -c "$inputs/sk9-r306.sha256")
    rustc --edition 2024 -O --crate-name fmm --crate-type rlib crates/fmm/rs/lib.rs -o "$out/libfmm.rlib"
    flags=(--extern "fmm=$out/libfmm.rlib")
    rustc --edition 2024 "${flags[@]}" crates/fmm/rs/main.rs -o "$out/fmm"
    verifier=$(realpath "$out/fmm")
    for src in pair_span geometry sign_tree neighbours directions; do
        rustc --edition 2021 -O "${flags[@]}" "$here/$src.rs" -o "$out/$src"
    done
    # sign_tree embeds the three pair_span tests.
    for src in geometry sign_tree; do
        rustc --edition 2021 --test "${flags[@]}" "$here/$src.rs" -o "$out/$src-tests"
        "$out/$src-tests"
    done
    {
        for n in 10 9; do
            echo "sk$n initial"
            "$out/pair_span" "$inputs/sk$n" | sed '/^input=/d'
            echo "sk$n final"
            "$out/pair_span" --out "$out/short$n" "$out/final$n" | sed '/^input=/d'
            echo "sk$n second pass on default outputs"
            "$out/pair_span" "$out/short$n" | sed '/^input=/d'
            for p in "$here"/examples/sk"$n"_*.scheme.txt; do
                cmp "$p" "$out/short$n/$(basename "$p")"
                (cd "$here/examples" && "$verifier" verify "$(basename "$p")")
            done
        done
    } > "$out/span.txt"
fi
if [[ $stage == all || $stage == geometry ]]; then
    "$out/geometry" "$inputs"/sk{10,9} "$out"/final{10,9} "$out"/short{10,9} > "$out/geometry.txt"
fi
if [[ $stage == all || $stage == signs ]]; then
    {
        "$out/sign_tree" "$inputs"/sk{10,9} "$out"/final{10,9}
        for n in 10 9; do
            "$out/neighbours" "$out/final$n" "$out/short$n"
        done
        "$out/directions" "$inputs"/sk{10,9} "$out"/final{10,9} "$out"/short{10,9} "$inputs"/../results/*.scheme.txt
    } > "$out/signs.txt"
fi
if [[ $stage == all || $stage == compare ]]; then
    cat "$out"/{span,geometry,signs}.txt > "$out/observed.txt"
    diff -u "$here/results.txt" "$out/observed.txt"
    echo "Reproduced all tables in $out/observed.txt"
fi
