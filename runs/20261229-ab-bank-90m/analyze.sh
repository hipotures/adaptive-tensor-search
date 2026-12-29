#!/usr/bin/env bash
# Recompute the screen and post hoc same-slot reversal diagnostic from the exports.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:-$here/results}"
jq -ner --slurpfile trials trials.json '
  $trials[0] as $t |
  if ($t|length)!=18 or any($t[]; .trial.best_rank!=.trial.start or .harvest.submitted!=0
    or .harvest.lifted!=0 or .a2.exit_code!=0 or .trial.time_to_target_s!=null)
    then error("unexpected trial outcome") else . end |
  ($t|group_by([.format,.seed])) as $pairs |
  if ($pairs|length)!=6 or any($pairs[];
    (map(.mode)|sort)!=["baseline","guided","random"] or
    (map([.starts,.signs,.trial.target])|unique|length)!=1 or
    ([.[] | select(.mode!="baseline") | .bank.generations[0] |
      [.proposals,.pass,.outside,.transported]]|unique|length)!=1)
    then error("unmatched pair") else . end |
  ($t | {flips:map(.trial.flips)|add,epochs:map(.epochs)|add,wall_s:map(.trial.wall_s)|add,
    kernel_s:map(.trial.kernel_s)|add,bank_s:map(.bank.generations[].preparation_s)|add,
    a2_elapsed_s:(.[-1].a2.finished_at-.[0].a2.started_at)}|@json),
  (["format","mode","flips","kernel_s","bank_s","proposed","passed_less_duplicates","transported",
    "replaced","outside","sampled","admitted","mean_final_overlap"]|@tsv),
  ($t|group_by([.format,.mode])[] | map(.bank.generations[]) as $g |
    [.[0].format,.[0].mode,(map(.trial.flips)|add),(map(.trial.kernel_s)|add),
     ($g|map(.preparation_s)|add),($g|map(.proposals)|add),
     ($g|map((.pass//0)-(.duplicates//0))|add),($g|map(.transported)|add),
     ($g|map(.replacements)|add),($g|map(.selected_outside)|add),
     ($g|map(.sampled_returns)|add),($g|map(.admitted_returns)|add),
     (if .[0].mode!="baseline" then map(.bank.generations[-1].overlap_after)|add/length else null end)]|@tsv)'
# Use the trial name and bank slot as the key. Restrict a link to an unchanged
# intermediate fingerprint. "Adjacent" also requires consecutive generations.
xz -dc choices.tsv.xz | awk -F '\t' '
BEGIN {OFS="\t"}
{
  split($1,p,"-"); arm=p[2] OFS p[3]; slot=$1 SUBSEP $3
  if (NF!=8 || (slot in last && last[slot]>=$2)) exit 2
  if ($2==0) {
    key=p[2] SUBSEP p[4] SUBSEP $3
    if (key in parents && parents[key]!=$4) exit 3
    parents[key]=$4; seen[key]++
  }
  selected[arm]++; outside[arm]+=$6
  if (slot in child && child[slot]==$4) {
    link[arm]++; back=($5==parent[slot]); undo[arm]+=back
    if ($2==last[slot]+1) {
      adj[arm]++; rev[arm]+=back; novel[arm]+=back*$6
    }
  }
  last[slot]=$2; parent[slot]=$4; child[slot]=$5
}
END {
  for (key in seen) if (seen[key]!=2) exit 4
  if (NR!=39510) exit 5
  for (a in selected) print a,selected[a],outside[a],adj[a],rev[a],novel[a],link[a],undo[a]
}' | sort | awk 'BEGIN{print "format\tmode\tselected\toutside\tadjacent\tundo\tundo_outside\tlinked\tundo_any_gap"}1'
