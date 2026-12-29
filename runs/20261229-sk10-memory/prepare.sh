#!/usr/bin/env bash
# Prepare the entire serial batch before any submission. Never reuse a directory.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
stage=${1:?usage: prepare.sh NEW_DIRECTORY PARENTS CATALOG BINARY}
parents=$(realpath "${2:?}")
catalog=$(realpath "${3:?}")
ats=$(realpath "${4:?}")
rev=$(git -C "$repo" rev-parse HEAD)
digest=78a3cd81cac58ede28f63d7a31d35248f102501c9bd71c3e1a7968590bad8419
[[ -x $ats && $(sha256sum "$catalog" | cut -d' ' -f1) == "$digest" ]]
(cd "$parents" && sha256sum -c "$here/../20261229-ab-bank-90m/inputs/manifests.sha256")
mkdir -- "$stage"
stage=$(realpath "$stage")
slug=$(basename "$stage")
cp "$here/plan.tsv" "$stage/"
"$ats" --root "$stage" session-new --title 'ATS · F2 sk10 · Guided memory · 45 min' \
   --planned-trials 9 --catalog-snapshot "$catalog" > "$stage/session-id"
[[ -s $stage/session-id ]]
cat > "$stage/LEARNED.md" <<MEMO
# Guided memory comparison on sk10
Frozen before submission. See $here/README.md and plan.tsv here.
All 9 trials are independent. Compare guided, guided-1 and guided-4 within each seed.
The catalog has sk10 ZT 416. CPU filter passes alone prove no rank drop.
Use $repo for ATS Git operations. Keep acceptance receipts here outside Git.
MEMO
n=0
while read -r name fmt rank mode pair seed; do
    ((++n))
    [[ $name == "$(printf '%02d' "$n")-$fmt-$mode-p$pair" ]]
    step="$stage/$name"
    mkdir "$step"
    mkdir -p "$step/bin" "$step/work/sessions"
    cp --reflink=auto "$ats" "$step/bin/ats"
    cp "$here/run.sh" "$stage/session-id" "$step/"
    cp "$stage"/work/sessions/session-*.json "$step/work/sessions/"
    cp -a --reflink=auto "$parents/$fmt/binary" "$step/seeds"
    cp -a --reflink=auto "$parents/$fmt/signed" "$step/signed"
    cp "$repo/runs/20261228-sk10-sk9-zt-180m/seeds/$fmt-r$rank.sha256" "$step/seeds.sha256"
    cp "$parents/$fmt.signed.sha256" "$step/signed.sha256"
    sed -n "${n}p" "$stage/plan.tsv" > "$step/step.conf"
    (
        cd "$step"
        (cd seeds && sha256sum --quiet -c ../seeds.sha256)
        (cd signed && sha256sum --quiet -c ../signed.sha256)
        [[ -x run.sh && -x bin/ats ]]
        cat > memo.md <<MEMO
Measure $fmt $mode with seed $seed for 300 seconds and seek verified ternary rank $((rank-1)) or lower.
Step $n of 9 in $slug on node gpu, queue gpu0, profile gpu-session. One RTX 4090, 4096 walkers, eight lift threads. All steps independent, serial, run even if an earlier trial failed. See ../LEARNED.md, ../plan.tsv and $here/README.md. Research trial, seed block $pair. ATS $rev under $repo. Catalog SHA-256 $digest, frozen ZT $rank.

Hypothesis. Avoiding recent parents in the best sign tier improves time to a verified ZT drop. Compare the three modes within each seed and measure new outside children and linked reversals. A verified F2 drop alone is secondary. Censor unhit targets, preserve failures and report overhead. No additional trials or automatic retries.

Command ./run.sh uses step.conf. See $step/search.log, .a2/visualis-experiment, work/runs/*/{run,summary}.json and work/runs/*/custom/r000/static/attempt-*/ for best.scheme.txt, bank-*.json, returns-*.txt, epochs.jsonl, improvements.jsonl, harvest/lift.jsonl and harvest/lifted/. No GPU checkpoint. Honor .a2/stop. Check input hashes inside seeds and signed against ../seeds.sha256 and ../signed.sha256 respectively.

Only step 9 requests a normal wake. Check run ID in .a2/summary.txt against ../NN-acceptance.json and acknowledge the wake using a2 ack RUN_ID. On final completion review all 9 summaries, update ../LEARNED.md and check Visualis registrations. Preserve signed winners before processing offline queues on the host via ATS --root STEP publish-catalog --run RUN_DIR. Check receipts, independently verify improved ternary witnesses via FMM and RaD, and archive compact evidence and limitations in $here. Commit scoped changes and push to ATS, verify origin/main, close with a2 session close $slug after review. Preserve unrelated edits.
MEMO
        sha256sum bin/ats run.sh step.conf session-id work/sessions/session-*.json seeds.sha256 signed.sha256 >> memo.md
    )
    printf '%s prepared\n' "$name"
done < "$stage/plan.tsv"
((n == 9))
