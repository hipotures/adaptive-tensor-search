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
    if [[ $stage == level7 || $stage == continuation ]]; then
        [[ -s inputs.sha256 ]]
        xargs -d '\n' -n 256 -P 12 sh -c 'printf "%s\n" "$@" | sha256sum --quiet -c -' verify <inputs.sha256
    else
        sha256sum --quiet -c inputs.sha256
    fi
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
        if [[ ${1:-} != --fixture ]]; then
            grep -Fxq "$(sha256sum ./level7-mode)" inputs.sha256
            case $(cat level7-mode) in
                standard) ;;
                revisit-unknowns|finish-parents)
                    [[ -s resume/summary.json && $(cat sat-policy) == deferred ]]
                    rev=$(head -c 7 provenance.txt)
                    [[ $rev =~ ^[0-9a-f]{7}$ ]]
                    if [[ $(cat level7-mode) == finish-parents ]]; then
                        export SS4_VARIANT="$rev Parent Triples"
                        args=(--finish-parents)
                    else
                        export SS4_VARIANT="$rev Revisit UNKNOWN"
                        args=(--revisit-unknowns)
                    fi
                    ;;
                *) echo "Invalid level-seven mode" >&2; exit 64 ;;
            esac
        fi
        if [[ -d resume ]]; then bash ./snapshot.sh resume results; fi
        ;;
    adaptive|sample|continuation)
        taskset -cp 0-5,8-13 "$$" >affinity.log
        if [[ -d resume ]]; then cp -r resume results; fi
        ;;
    diag|compare) ;;
    *) exit 64 ;;
esac
if [[ -d resume && ( $stage == level7 || $stage == continuation ) ]]; then
    # The input receipt stays under resume. Never expose a stale audit as current.
    for file in audit.json audit-index.json audit-cache.json exit-code; do
        if [[ -f results/$file ]]; then unlink "results/$file"; fi
    done
fi
rc=0
./checker "${args[@]}" >stdout.log || rc=$?
if [[ ${1:-} == --fixture ]]; then exit "$rc"; fi
if [[ $stage == level7 || $stage == continuation ]]; then
    if ((rc == 0)); then [[ -s results/summary.json ]]; fi
fi
if [[ -d results ]]; then
    if [[ $stage == level7 || $stage == continuation ]]; then
        echo "$rc" >results/exit-code
        if ((rc == 0)); then
            finalize=(--finalize)
            if [[ -f audit-mode ]]; then
                grep -Fxq "$(sha256sum ./audit-mode)" inputs.sha256 || exit 64
                case $(cat audit-mode) in
                    full) finalize+=(--full-audit) ;;
                    incremental) ;;
                    *) exit 64 ;;
                esac
            fi
            ./checker "${finalize[@]}" || { rc=$?; echo "$rc" >results/exit-code; }
        fi
        if ((rc == 75)); then
            # A stop during finalization also needs a fresh pause receipt.
            rm -f -- results/audit.json results/audit-index.json
            # Keep paused checkpoints resumable without claiming a completed audit.
            ./checker --manifest || exit "$?"
        fi
        exit "$rc"
    fi
    if [[ $stage == hybrid && ( $rc == 0 || $rc == 75 ) ]]; then
        ./checker --inspect results/state.bin >results/checked.json || rc=$?
    fi
    if command -v node >/dev/null; then
        if ((rc == 0)) || [[ $stage == hybrid && $rc == 75 ]]; then
            node audit.mjs >results/audit.log || rc=$?
            if [[ $stage == sample ]]; then
                mv results/audit.log results/audit.json
            fi
        fi
    fi
    echo "$rc" >results/exit-code
    { find results -type f; echo stdout.log; if [[ -f affinity.log ]]; then echo affinity.log; fi; } |
        LC_ALL=C sort | xargs sha256sum >results.sha256
fi
exit "$rc"
