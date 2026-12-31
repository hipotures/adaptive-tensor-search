#!/usr/bin/env bash
# Build a one-parent regression fixture from a real parent-only transition.
# The reduced queue and receipts must never be used as campaign checkpoints.
set -euo pipefail
checker=$(realpath "${SS4_CHECKER:?set SS4_CHECKER to the new checker}")
job=$(realpath "${1:?parent finish job}")
name=${2:?newly closed parent}
[[ $name =~ ^[0-9]{7}-[0-9]+$ ]]
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
mkdir results resume
cp "$job/sat-policy" .
cp -r "$job/results/$name" results/
diff -qr "$job/resume/$name" "results/$name"
jq -c --arg n "$name" '.waves = ([[$n]] + [.waves | flatten | .[] | select(. != $n) | [.]])' "$job/level7.json" >level7.json
seed=$(sha256sum level7.json | cut -d' ' -f1)
for stage in resume results; do
    jq -c --arg n "$name" --arg s "$seed" '
       {seed:$s,fixture:false,queued,inherited,parents:[.parents[]|select(.name==$n)]}
       | select(.parents|length==1)' "$job/$stage/summary.json" >"$stage/summary.json"
done
jq -e '.parents[0].phase=="Closed"' results/summary.json >/dev/null
jq -e '.parents[0].phase=="Open" or .parents[0].phase=="SAT"' resume/summary.json >/dev/null
seal() {
    rm -f results/wave-00000.json
    if jq -e '.parents[0].pending==0' results/summary.json >/dev/null; then
        jq -cjS '{names:[.parents[0].name],rows:.parents,seed}' results/summary.json >body
        jq -cn --slurpfile body body --arg h "$(sha256sum body|cut -d' ' -f1)" \
            '{data:$body[0],sha:$h}' >results/wave-00000.json
    fi
}
mv results/summary.json after.json
cp resume/summary.json results/
seal
"$job/checker" --finalize
mv results/audit-index.json resume/
sha256sum ./resume/audit-index.json >inputs.sha256
mv after.json results/summary.json
seal
"$checker" --finalize 2>delta.log || { cat delta.log; exit 1; }
cat delta.log
grep -q 'Checked 1 new parent proofs' delta.log
"$job/checker" --audit >full.json
cmp <(jq -S . full.json) <(jq -S . results/audit.json)
# A valid wave seal does not justify a changed proof.
cp results/summary.json good.json
jq '.parents[0].capacity_parent.rule="invalid"' good.json >results/summary.json
seal
if "$checker" --finalize 2>invalid.log; then exit 1; fi
grep -q invalid invalid.log
mv good.json results/summary.json
seal
# Exercise v2 reuse and the pause-only cache. No full audit receipt on pause.
mv results/audit-index.json resume/
cp results/summary.json resume/
sha256sum ./resume/audit-index.json >inputs.sha256
"$checker" --finalize 2>reuse.log
grep -q 'reusing 1 unchanged parent audits' reuse.log
rm results/audit{,-index}.json
echo 75 >results/exit-code
"$checker" --manifest
mv results/audit-cache.json resume/
rm resume/audit-index.json
sha256sum ./resume/audit-cache.json >inputs.sha256
echo 0 >results/exit-code
"$checker" --finalize 2>resumed.log
grep -q 'reusing 1 unchanged parent audits' resumed.log
cmp <(jq -S . full.json) <(jq -S . results/audit.json)
# A change to the pack must trigger fresh verification even with an
# otherwise valid cache. Mutate the private fixture copy only.
printf x >>"results/$name/prefixes.bin"
if "$checker" --finalize 2>damaged.log; then exit 1; fi
grep -q 'Replaying 1 parents' damaged.log
grep -q 'invalid prefix pack size' damaged.log
