#!/usr/bin/env bash
# Prepare and test one sealed run directory. Never submit automatically.
set -euo pipefail
umask 077
here=$(realpath "$(dirname "$0")")
ats=$(realpath "$here/../..")
nodus=$(realpath "$ats/../nodus")
stage=${1:-}
case "$stage" in
    hybrid) [[ $# == 1 || $# == 2 ]] ;;
    diag|compare|adaptive|sample|continuation|level7) [[ $# == 2 ]] ;;
    *) echo "Usage: $0 hybrid [stopped-job] | {diag|compare|adaptive|sample|continuation|level7} previous-job" >&2; exit 64 ;;
esac
verify() (
    cd "$1"
    # A truncated legacy manifest may pass sha256sum -c for every listed
    # file while omitting entire waves. Require exact checkpoint coverage.
    if [[ -f stage && $(cat stage) == level7 ]]; then
        LC_ALL=C find results -type f -print | LC_ALL=C sort |
            cmp - <(sed -n 's/^[0-9a-f]\{64\}  \(results\/.*\)$/\1/p' results.sha256 | LC_ALL=C sort) || return 1
    fi
    for manifest in inputs.sha256 results.sha256; do
        [[ -s $manifest ]] || return 1
        xargs -d '\n' -n 256 -P 12 sh -c 'printf "%s\n" "$@" | sha256sum --quiet -c -' verify <"$manifest" || return 1
    done
)
if [[ $# == 2 ]]; then
    prev=$(realpath "$2")
    verify "$prev"
fi
rev=$(cat "$here/nodus.rev")
[[ $(git -C "$nodus" rev-parse HEAD) == "$rev" ]] || { echo "Check out Nodus $rev" >&2; exit 1; }
for dir in "$here" "$nodus" "$ats/crates/fmm"; do
    [[ -z $(git -C "$dir" status --porcelain -- . ':(exclude).codex-attachments/**') ]] || { echo "Commit changes in $dir before preparing" >&2; exit 1; }
done
root=${SS4_RUNS:-"$ats/work/ss4-core/runs"}
mkdir -p "$root"
job=$(mktemp -d "$(realpath "$root")/ss4-$stage-XXXXXXXX")
echo "Preparing $job"
cd "$job"
basename "$job" >session-id
echo "$stage" >stage
echo "${prev:-fresh}" >parent
mkdir -p source/{ats,nodus} isolated/spool
git -C "$ats" archive HEAD crates/ss4-core crates/fmm | tar -x -C source/ats
git -C "$nodus" archive "$rev" src Cargo.toml Cargo.lock README.md LICENSE | tar -x -C source/nodus
pkg="$job/source/ats/crates/ss4-core"
binary=$stage
if [[ $stage == level7 ]]; then binary=continuation; fi
cp "$pkg/worker.sh" "$pkg/$binary/audit.mjs" .
if [[ $binary == continuation ]]; then cp "$pkg/continuation/prefixes.mjs" .; fi
features=()
if [[ $stage == continuation && ${SS4_CUDA:-0} == 1 ]]; then
    features=(--features gpu)
fi
case "$stage" in
    level7)
        features=(--features gpu)
        cp "$pkg/continuation/snapshot.sh" .
        if [[ $(cat "$prev/stage") == level7 ]]; then
            [[ ! -e "$prev/results/witness.json" ]]
            jq -e '(.phase=="Paused" or .phase=="Time budget reached" or .phase=="Algebra complete" or .phase=="Parent checks complete" or .phase=="Queue exhausted") and .fixture==false' "$prev/results/summary.json"
            cp "$prev/level7.json" .
            if [[ -e "$prev/results/audit-index.json" ]]; then
                [[ $(cat "$prev/results/exit-code") == 0 ]]
                grep -Fxq "$(cd "$prev"; sha256sum results/audit-index.json)" "$prev/results.sha256"
            fi
            if [[ -e "$prev/results/audit-cache.json" ]]; then
                [[ $(cat "$prev/results/exit-code") == 75 && ! -e "$prev/results/audit.json" ]]
                grep -Fxq "$(cd "$prev"; sha256sum results/audit-cache.json)" "$prev/results.sha256"
            fi
            bash ./snapshot.sh "$prev/results" resume
        else
            [[ $(cat "$prev/stage") == continuation ]]
            verify "${SS4_V103:?set SS4_V103 to the original hybrid checkpoint}"
            verify "${SS4_V105:?set SS4_V105 to the single-parent archive}"
            if [[ -f "$prev/results/audit-index.json" ]]; then
                (cd "$prev"; ./checker --audit | jq -S . | cmp - <(jq -S . results/audit.json))
            else
                (cd "$prev"; node audit.mjs | cmp - results/audit.json)
            fi
            node "$pkg/level7/queue.mjs" "$SS4_V103" "$SS4_V105" "$prev"
        fi
        bash "$pkg/level7/configure.sh"
        cp level7.json budget_s sat-policy isolated/
        ;;
    hybrid)
        features=(--features gpu)
        if [[ -n ${prev:-} ]]; then
            [[ $(cat "$prev/results/exit-code") == 75 && ! -e "$prev/results/witness.json" ]]
            (cd "$prev"; node "$pkg/hybrid/audit.mjs")
            cp "$prev/results/state.bin" resume.bin
            if [[ -s "$prev/results/starts.jsonl" ]]; then cp "$prev/results/starts.jsonl" previous-starts.jsonl; fi
        fi
        ;;
    diag) cp "$prev/results/reductions.json" . ;;
    compare)
        cp "$prev/results/selected.json" .
        cp "$prev/results/children.jsonl" baseline.jsonl
        ;;
    adaptive) cp "$prev/results/children.jsonl" baseline.jsonl ;;
    sample)
        mix=$(cat "$prev/parent")
        verify "$mix"
        cp "$prev/results/policy.json" "$mix/results/plans.json" "$prev/baseline.jsonl" .
        node "$pkg/sample/select.mjs"
        ;;
    continuation)
        (cd "$prev"; node "$pkg/sample/audit.mjs" | cmp - results/audit.json)
        cp -r "$prev/results" seed
        cp -r "$prev/isolated/results" isolated/seed
        cp "$prev/isolated/audit.json" isolated/seed/
        if [[ -f "$prev/frontier-v106.json" ]]; then
            cp "$prev/frontier-v106.json" frontier.json
        else
            node "$pkg/continuation/frontier.mjs" --generate
        fi
        node "$pkg/continuation/frontier.mjs"
        (cd isolated; node "$pkg/continuation/frontier.mjs" --generate)
        ;;
esac
export RUSTFLAGS='-C target-cpu=native'
export CARGO_TARGET_DIR="$here/target/snapshot"
{
    git -C "$ats" rev-parse HEAD
    echo "$rev"
    if [[ $stage == level7 ]]; then
        printf 'release_opt_level=%s\n' "${CARGO_PROFILE_RELEASE_OPT_LEVEL:-default}"
    fi
    rustc -vV; cargo -V; echo "$RUSTFLAGS"
    grep -m1 'model name' /proc/cpuinfo
    if [[ ${#features[@]} -gt 0 ]]; then
        nvidia-smi --query-gpu=name,driver_version --format=csv
        if [[ -n ${FMM_PREBUILT_GPU_LIB:-} ]]; then sha256sum "$FMM_PREBUILT_GPU_LIB"; fi
    fi
} >provenance.txt
(cd "$pkg/reference"; node verify-tables.mjs)
# Absolute build paths can change the binary digest even for identical
# sources. Reuse the sealed executable only for the exact same build.
if [[ $stage == level7 && -d resume ]] && cmp -s provenance.txt "$prev/provenance.txt" &&
    grep -Fxq "$(cd "$prev"; sha256sum ./checker)" "$prev/inputs.sha256" &&
    grep -Fxq "$(cd "$prev"; sha256sum ./provenance.txt)" "$prev/inputs.sha256"; then
    cp --reflink=auto "$prev/checker" checker
else
    (cd "$pkg"; cargo build --offline --locked --release "${features[@]}" --bin "ss4-$binary")
    cp "$CARGO_TARGET_DIR/release/ss4-$binary" checker
fi
if [[ -f resume.bin ]]; then ./checker --inspect resume.bin; fi
if [[ $binary == continuation ]]; then ./checker --validate-only; fi
for f in reductions.json baseline.jsonl selected.json policy.json sample.json; do
    if [[ -f $f ]]; then cp "$f" isolated/; fi
done
(
    cd isolated
    unset A2_RUN_ID A2_SESSION
    if [[ $stage == level7 ]]; then
        # Exercise the production affinity setup before reserving an A2 slot.
        cp ../worker.sh ../stage .
        ln -s ../checker checker
        bash ./worker.sh --fixture
        mv stdout.log preflight.log
        jq -e --argjson budget "$(cat budget_s)" '.run.budget_s == $budget and .run.cadence_s == 10' spool/*/definitions/*.json >/dev/null
    else
        VISUALIS_SPOOL="$PWD/spool" ../checker --fixture >preflight.log
    fi
    if [[ $binary == continuation ]]; then
        ../checker --audit --fixture >audit.json
    else
        node ../audit.mjs --fixture >audit.json
    fi
    visualis validate --check-layout spool/*/definitions/*.json spool/*/pending/*.json
    if [[ -x "$ats/target/release/mv-protocol" ]]; then
        jq 'del(.run)' spool/*/definitions/*.json > compat.json
        "$ats/target/release/mv-protocol" compat.json spool/*/pending/*.json
    fi
)
audit_note="Run node audit.mjs on completion."
if [[ $binary == continuation ]]; then
    audit_note="Require exit 0 and matching results/audit.json and results/audit-index.json entries in results.sha256. Use ./checker --audit only for a separate full replay."
fi
cat >memo.md <<MEMO
SS4 over F2, $stage. Check the A2 receipt, acknowledge the wake and verify inputs.sha256 and results.sha256 from this directory. Check stderr, Visualis and results/summary.json. $audit_note Review the stage description in source/ats/crates/ss4-core/README.md. Report limits separately from exclusions. A projected model is local. No publication or automatic extension.
MEMO
find . -type f ! -path './isolated/*' ! -name inputs.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >inputs.sha256
echo "Prepared $job"
