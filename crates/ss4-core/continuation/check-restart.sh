#!/usr/bin/env bash
# Run only on a temporary copy of a prepared miniature fixture.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
job=$(realpath "${1:?expected a prepared continuation job directory}")
export SS4_CHECKER="$job/checker"
stage=$(cat "$job/stage")
[[ $stage == continuation || $stage == level7 ]]
test -x "$SS4_CHECKER"
sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
cd "$sandbox"
if [[ $stage == level7 ]]; then
    cp "$job/level7.json" .
    if [[ -f "$job/budget_s" ]]; then cp "$job/budget_s" .; fi
else
    cp -r "$job"/isolated/{seed,frontier.json} .
fi
unset A2_RUN_ID A2_SESSION
fixture() {
    mkdir "$1"
    VISUALIS_SPOOL="$PWD/$1" "$SS4_CHECKER" --fixture >"$1.log"
    node "$here/audit.mjs" --fixture >"$1.audit"
    visualis validate --check-layout "$1"/*/definitions/*.json "$1"/*/pending/*.json
}
fixture original
fixed=(results/deep.json)
if [[ $stage == level7 ]]; then fixed=(results/*/screen-*.json); fi
records=(results/*/prefix-*.json)
n=${#records[@]}
((n>1))
sha256sum "${fixed[@]}" "${records[@]}" >all.sha256
fixture replay
sha256sum --quiet -c all.sha256
cmp original.audit replay.audit
jq -e --argjson n "$n" '.runtime | .saved==0 and .replayed==$n' results/summary.json
mv "${records[0]}" removed.json
sha256sum "${fixed[@]}" "${records[@]:1}" >kept.sha256
fixture partial
sha256sum --quiet -c kept.sha256
cmp original.audit partial.audit
jq -e --argjson n "$n" '.runtime | .saved==1 and .replayed==$n-1' results/summary.json
