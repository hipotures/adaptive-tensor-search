#!/usr/bin/env bash
# Run in a fresh A2 session directory prepared as described in docs/HARVEST.md.
set -euo pipefail
cd "$(dirname "$0")"
: "${VISUALIS_SPOOL:?Missing Visualis spool}" "${A2_SESSION:?Missing A2 session}" "${A2_RUN_ID:?Missing A2 run}"
[[ -w "$VISUALIS_SPOOL" && -r session-id && -x bin/ats ]]
trap 'rc=$?; echo "Exit $rc. See $PWD/search.log and $PWD/work/runs/"; exit "$rc"' EXIT
[[ ! -e .a2/stop ]] || exit 75
rc=0
./bin/ats --root "$PWD" search --session "$(cat session-id)" --experiment "sk10 verified lifts" \
  --format sk10 --ring f2 --start sk10-f2.scheme.txt --target 417 \
  --policy static --static-flags 199791 --static-slack 12 --static-plateau 3000 \
  --seconds 60 --quantum 1 --walkers 512 --launch-steps 12000 --harvest-rank 418 \
  --harvest-every 16 --harvest-drain 0 --lift-threads 4 --hensel-attempts 4 \
  --seed 2026122842 --no-publish-catalog >search.log 2>&1 || rc=$?
tail -n 12 search.log
[[ ! -e .a2/stop ]] || exit 75
((rc == 0)) || exit "$rc"
[[ -s .a2/visualis-experiment ]]
if grep -Fq '[MV]' search.log; then
  grep -F '[MV]' search.log
  if grep -Eq 'disabled|failed|not queued|panicked' search.log; then exit 1; fi
fi
