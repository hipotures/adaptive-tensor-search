#!/usr/bin/env bash
# Audit the three matched blocks and reproduce the descriptive results offline.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
old="$here/../20261229-ab-bank-90m/results"
cd "${1:-$here/results}"

jq -r '.[] | [.name,.format,.trial.start,.mode,.pair,.seed] | @tsv' trials.json | cmp - "$here/plan.tsv"
jq -er --slurpfile old "$old/trials.json" '
    def start: [.seed,.starts,.signs,.catalog,.bank.generations[0].bank_fingerprint_sha256];
    ([$old[0][] | select(.format=="sk10" and .mode=="guided") | start] | sort) as $controls |
    if length != 9 or (map(start)|unique) != $controls or
      any(group_by(.seed)[]; (map(.mode)|sort) != ["guided","guided-1","guided-4"]) or
      any(.[]; .trial.best_rank != 416 or .trial.target != 415 or .trial.time_to_target_s != null
        or .trial.wall_s < 300 or .a2.exit_code != 0 or .harvest.submitted != 0 or .harvest.tested != 0
        or .harvest.queued != 0 or .harvest.lifted != 0 or .bank.refreshes != 4
        or (.bank.generations|length) != 5 or any(.bank.generations[]; .replacements != 167))
    then error("unmatched or unexpected trial") else . end |
    ({flips:map(.trial.flips)|add,local_reductions:map(.trial.reductions)|add,
      wall_s:map(.trial.wall_s)|add,kernel_s:map(.trial.kernel_s)|add,
      bank_s:map(.bank.generations[].preparation_s)|add,verify_s:map(.trial.verify_s)|add,
      train_ms:map(.trial.train_ms)|add,lift_cpu_s:map(.harvest.lift_cpu_s)|add,
      elapsed_s:(.[-1].a2.finished_at-.[0].a2.started_at)}|@json),
    (["mode","flips","wall_s","kernel_s","bank_s","proposed","pass_unique","transported_selected",
      "sampled","admitted","mean_final_overlap","nnz_by_seed"]|@tsv),
    (group_by(.mode)[] | map(.bank.generations[]) as $g |
      [.[0].mode,(map(.trial.flips)|add),(map(.trial.wall_s)|add),(map(.trial.kernel_s)|add),
       ($g|map(.preparation_s)|add),($g|map(.proposals)|add),($g|map(.pass-.duplicates)|add),
       ($g|map(.selected_transported)|add),($g|map(.sampled_returns)|add),
       ($g|map(.admitted_returns)|add),(map(.bank.generations[-1].overlap_after)|add/length),
       (sort_by(.seed)|map(.best_f2_nnz)|join(","))]|@tsv)' trials.json

# Compare all original guided decisions, stripping only the batch position and new fields.
diff -u <(xz -dc "$old/choices.tsv.xz" | grep 'sk10-guided-p' | cut -c4-) \
        <(xz -dc choices.tsv.xz | grep 'sk10-guided-p' | cut -f1-8 | cut -c4-)
for per_trial in 0 1; do
    xz -dc choices.tsv.xz | awk -v per_trial="$per_trial" -f "$here/novelty.awk"
done

# Additional check across seeds. First apply the within-trial novelty
# criterion, then take a union of those fingerprints across each arm.
xz -dc choices.tsv.xz | awk -F '\t' '
BEGIN {OFS="\t"}
{
    if (NF!=13) exit 1
    arm=$1; sub(/^[0-9]+-sk10-/,"",arm); sub(/-p[0-9]+$/,"",arm)
    if ($2==0) {
        body=substr($0,index($0,"\t"))
        key=substr($1,length($1)) SUBSEP $3
        if (key in initial && initial[key]!=body) exit 2
        initial[key]=body
        matched[key]++
    }
    child=$1 SUBSEP $5
    if (!(child in seen)) {
        if (!((arm,$5) in fresh)) distinct[arm]++
        fresh[arm,$5]=1
        if ($6) {
            freq=++outside[arm,$5]
            if (freq==1) unique[arm]++
            if (freq==2) twice[arm]++
            if (freq==3) thrice[arm]++
            bygen[arm,$2]++
        }
    }
    seen[child]=seen[$1,$4]=1
}
END {
    if (NR!=7515) exit 3
    for (key in matched) if (matched[key]!=3) exit 4
    print "mode","distinct_new","distinct_new_outside","one_seed","two_seeds","three_seeds","outside_new_g0","g1","g2","g3","g4"
    for (a in distinct)
        print a,distinct[a],unique[a],unique[a]-twice[a],twice[a]-thrice[a],thrice[a], \
          bygen[a,0],bygen[a,1],bygen[a,2],bygen[a,3],bygen[a,4]
}'
