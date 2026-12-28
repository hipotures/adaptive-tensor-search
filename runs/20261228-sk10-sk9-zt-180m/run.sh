#!/usr/bin/env bash
# A single foreground ATS search. Prepare a fresh session directory per step.
set -euo pipefail
cd "$(dirname "$0")"
: "${VISUALIS_SPOOL:?}" "${A2_SESSION:?}" "${A2_RUN_ID:?}"
trap 'rc=$?; echo "Exit $rc. See $PWD/search.log and $PWD/work/runs"; exit "$rc"' EXIT
[[ ! -e .a2/stop ]] || exit 75
[[ -w "$VISUALIS_SPOOL" && -r session-id && -x bin/ats ]]
read -r fmt rank mode seconds rng < step.conf
case "$fmt" in sk10|sk9) ;; *) exit 2 ;; esac
args=()
case "$mode" in ternary) args+=(--ternary-only) ;; hensel) ;; *) exit 2 ;; esac
export LC_ALL=C
shopt -s nullglob
starts=(seeds/*.scheme.txt)
(( ${#starts[@]} > 0 ))
for path in "${starts[@]:1}"; do args+=(--extra-start "$path"); done
goal=$((rank - 1))
rc=0
./bin/ats --root "$PWD" search --session "$(cat session-id)" --experiment "$fmt Z_T" \
  --format "$fmt" --ring f2 --start "${starts[0]}" --target "$goal" --policy static \
  --static-flags 199791 --static-slack 12 --static-plateau 3000 --walkers 4096 \
  --seconds "$seconds" --quantum 2 --launch-steps 2500 --seed "$rng" \
  --harvest-rank "$goal" --harvest-every 20 --harvest-drain 0 --worker-mod4 \
  --lift-threads 8 --hensel-attempts 4 --reseed-zt --publish-catalog "${args[@]}" \
  >search.log 2>&1 || rc=$?
tail -n 16 search.log
[[ ! -e .a2/stop ]] || exit 75
((rc == 0)) || exit "$rc"
[[ -s .a2/visualis-experiment ]]
if grep -E '\[MV\].*(disabled|failed|not queued|panicked)' search.log; then exit 1; fi
