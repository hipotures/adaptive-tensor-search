#!/usr/bin/env bash
# Called in the new run directory after staging the queue and optional resume.
set -euo pipefail
policy=${SS4_LEVEL7_SAT:-deferred}
case $policy in inline|deferred|off) ;; *) echo "Invalid level seven SAT policy" >&2; exit 64 ;; esac
seconds=${SS4_LEVEL7_SECONDS:-600}
[[ $seconds =~ ^[1-9][0-9]{0,8}$ ]] && ((seconds >= 14 && seconds <= 315360000)) || exit 64
case ${SS4_LEVEL7_REVISIT:-0} in
    0) mode=standard ;;
    1|parents)
        mode=revisit-unknowns
        if [[ $SS4_LEVEL7_REVISIT == parents ]]; then mode=finish-parents; fi
        [[ $policy == deferred && -s resume/summary.json ]] || {
            echo "Algebra revisit requires a level-seven checkpoint and deferred SAT policy" >&2
            exit 64
        }
        # A partial screening wave requires the ordinary worker. Never silently
        # fall back to SAT or reinterpret unscreened cells as algebraic work.
        seed=$(sha256sum level7.json | cut -d' ' -f1)
        jq -e --arg seed "$seed" --slurpfile queue level7.json '
            .fixture == false and .seed == $seed and
            (.parents | length) == .queued and
            [.parents[].name] == ($queue[0].waves | flatten) and
            all(.parents[];
                (.phase == "Closed" and .pending == 0) or
                ((.phase == "Open" or .phase == "SAT") and .unscreened == 0 and
                 .pending == .sat_pending and
                 (if .phase == "SAT" then .pending > 0 else .pending == 0 end)))
        ' resume/summary.json >/dev/null || {
            echo "Algebra revisit requires the complete screened queue in checkpoint order" >&2
            exit 64
        }
        ;;
    *) echo "SS4_LEVEL7_REVISIT must be 0, 1 or parents" >&2; exit 64 ;;
esac
printf '%s\n' "$seconds" >budget_s
printf '%s\n' "$policy" >sat-policy
printf '%s\n' "$mode" >level7-mode
case ${SS4_FULL_AUDIT:-0} in
    0) echo incremental >audit-mode ;;
    1) echo full >audit-mode ;;
    *) echo "SS4_FULL_AUDIT must be 0 or 1" >&2; exit 64 ;;
esac
