#!/usr/bin/env bash
# Execute one sealed job. A2 supplies the session ID and Visualis spool.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
stage=$(cat stage)
args=()
[[ ! -e results ]]
if [[ ${1:-} == --fixture ]]; then
    [[ $# == 1 && $stage == level7 && -z ${A2_RUN_ID:-} && -z ${A2_SESSION:-} ]]
    [[ -d spool && ! -e resume && ! -e session-id ]]
    export VISUALIS_SPOOL="$PWD/spool"
    args=(--fixture)
else
    [[ $# == 0 && -n ${A2_RUN_ID:?} && ${A2_SESSION:?} == "$(cat session-id)" && -w ${VISUALIS_SPOOL:?} ]]
    sha256sum --quiet -c inputs.sha256
fi
case $stage in
    hybrid)
        mkdir results
        if [[ -s previous-starts.jsonl ]]; then cp previous-starts.jsonl results/starts.jsonl; fi
        export SECONDS_LIMIT=3600
        args=(--run)
        ;;
    level7)
        taskset -cp 0-15 "$BASHPID" >affinity.log
        grep -Eq '^Cpus_allowed_list:[[:space:]]+0-15$' "/proc/$BASHPID/status"
        if [[ -d resume ]]; then cp -a --reflink=auto resume results; fi
        ;;
    adaptive|sample|continuation)
        taskset -cp 0-5,8-13 "$$" >affinity.log
        if [[ -d resume ]]; then cp -r resume results; fi
        ;;
    diag|compare) ;;
    *) exit 64 ;;
esac
rc=0
./checker "${args[@]}" >stdout.log || rc=$?
if [[ ${1:-} == --fixture ]]; then exit "$rc"; fi
if [[ -d results ]]; then
    if [[ $stage == hybrid && ( $rc == 0 || $rc == 75 ) ]]; then
        ./checker --inspect results/state.bin >results/checked.json || rc=$?
    fi
    if command -v node >/dev/null; then
        if ((rc == 0)) || [[ $stage == hybrid && $rc == 75 ]]; then
            node audit.mjs >results/audit.log || rc=$?
            if [[ $stage == sample || $stage == continuation || $stage == level7 ]]; then
                mv results/audit.log results/audit.json
            fi
        fi
    fi
    echo "$rc" >results/exit-code
    { find results -type f; echo stdout.log; if [[ -f affinity.log ]]; then echo affinity.log; fi; } |
        LC_ALL=C sort | xargs sha256sum >results.sha256
fi
exit "$rc"
