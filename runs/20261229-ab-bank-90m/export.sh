#!/usr/bin/env bash
# Audit this completed, fully censored batch. Fail on any unreviewed outcome.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
stage=$(realpath "${1:?usage: export.sh SESSION_DIR TIMING_JSON NEW_OUTPUT_DIR}")
timing=$(realpath "${2:?}")
out=${3:?}
mkdir -- "$out"
out=$(realpath "$out")
cmp "$here/plan.tsv" "$stage/plan.tsv"
cd "$stage"
while read -r name fmt rank mode pair seed; do
    n=${name%%-*}
    receipt=$n-acceptance.json
    id=$(jq -er '.data.run_id' "$receipt")
    grep -Fxq "run=$id Done exit=Some(0) Completed" "$name/.a2/summary.txt"
    read -r aid vid < "$name/.a2/visualis-experiment"
    [[ $aid == "$id" ]]
    runs=("$name"/work/runs/ats-*)
    (( ${#runs[@]} == 1 ))
    root=${runs[0]}
    dir="$root/custom/r000/static"
    [[ $(jq -r . "$dir/../mv-id.json") == "$vid" ]]
    att="$dir/$(jq -er '.[0].attempt' "$root/summary.json")"
    [[ ! -s "$att/harvest/lift.jsonl" ]]
    metrics=$(sed -n 's/^metrics=//p' "$name/.a2/summary.txt")
    hashes=$(jq -c '.input_hashes.custom' "$root/run.json" | sha256sum | cut -d' ' -f1)
    nnz=$(awk '/^[0-9]+:/{for(i=2;i<=4;i++)for(j=1;j<=length($i);j++){d=index("0123456789abcdef",substr($i,j,1)); if(!d)exit 1; t+=substr("0112122312232334",d,1)}}END{print t}' "$att/best.scheme.txt")
    jq -nec --arg name "$name" --arg fmt "$fmt" --arg mode "$mode" --argjson pair "$pair" \
      --argjson rank "$rank" --argjson seed "$seed" --argjson resource "$metrics" \
      --arg vid "$vid" --arg id "$id" --argjson nnz "$nnz" --arg sha "$hashes" \
      --slurpfile timing "$timing" --slurpfile man "$root/run.json" --slurpfile s "$root/summary.json" \
      --slurpfile dash "$dir/dashboard.json" --slurpfile epochs "$att/epochs.jsonl" '
      $man[0] as $m | $m.budget as $b | $s[0][0] as $r | $dash[0] as $d |
      $r.diagnostics.bank as $bank | $r.diagnostics.harvester as $h |
      ($timing[0][] | select(.run_id==$id)) as $clock |
      select($clock.run_name==$name and $clock.exit_code==0 and $clock.state=="DONE" and
        $resource.resource_errors=={} and $resource.visualis_source and
        ($resource.oom|test("oom(_kill)? [1-9]")|not) and
        $m.session.planned_trials==18 and $m.rank_references[$fmt].catalog_zt==$rank and
        $b.seed==$seed and $r.seed==$seed and $r.case.format==$fmt and $r.case.ring=="f2" and
        $b.bank_mode==$mode and $bank.mode==$mode and $r.case.start_rank==$rank and
        $r.best_rank==$rank and $r.case.target==$rank-1 and $r.time_to_target_s==null and
        $b.harvest_rank==$rank-1 and $b.seconds==300 and $r.wall_s>=300 and
        $b.ternary_only==($fmt=="sk10") and $b.publish_catalog and $b.walkers==4096 and
        $bank.refreshes==(if $mode=="baseline" then 0 else 4 end) and
        ($bank.generations|length)==1+$bank.refreshes and
        $d.run_kpis.a2_run_id==$id and ($d.run_kpis.flips_exact|tonumber)==$r.flips and
        $d.run_kpis.best_rank==$rank and $d.bank_data["start-bank-v1"][0].mode==$mode and
        $h.submitted==0 and $h.tested==0 and $h.queued==0 and $h.lifted==0 and
        ($epochs|length)>0 and all($epochs[]; .global_best==$rank)) |
      {name:$name,pair:$pair,format:$fmt,mode:$mode,seed:$seed,a2:$clock,visualis:$vid,
       source:$m.source_revision,binary:$m.binary_sha256,catalog:$m.rank_references[$fmt].catalog_sha256,
       starts:$sha,signs:$b.signed_starts_sha256,peak_vram_bytes:$resource.nvml.vram,
       epochs:($epochs|length),best_f2_nnz:$nnz,
       trial:($r|{start:.case.start_rank,target:.case.target,best_rank,time_to_target_s,
         wall_s,kernel_s,verify_s,train_ms,completion_wall_s,flips,reductions,resets,plus,launches}),
       bank:$bank,harvest:$h}' >> "$out/rows.tmp"
    jq -r --arg name "$name" '.generation as $g | .chosen[]? |
        [$name,$g,.index,.parent,.child,(.outside|if . then 1 else 0 end),
        (.transported|if . then 1 else 0 end),(.exploration|if . then 1 else 0 end)] |@tsv' \
        "$att"/bank-*.json >> "$out/choices.tmp"
done < plan.tsv
jq -se 'select(length==18 and (map(.visualis)|unique|length)==18 and
      (map([.source,.binary,.catalog])|unique|length)==1 and
      (map([.format,.starts,.signs])|unique|length)==2)' "$out/rows.tmp" > "$out/trials.json"
xz -T1 -6c "$out/choices.tmp" > "$out/choices.tsv.xz"
rm "$out/rows.tmp" "$out/choices.tmp"
