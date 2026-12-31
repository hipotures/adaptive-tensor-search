#!/usr/bin/env bash
# Exercise the sealed worker entry point with a small argument recorder.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
cp "$here/../worker.sh" "$here/../continuation/snapshot.sh" .
export A2_SESSION=fixture A2_RUN_ID=fixture VISUALIS_SPOOL="$tmp"
echo "$A2_SESSION" >session-id
echo level7 >stage
echo 123abcd001 >provenance.txt
echo '{"waves":[["a","b"]]}' >level7.json
unset SS4_LEVEL7_REVISIT SS4_LEVEL7_SAT SS4_LEVEL7_SECONDS SS4_VARIANT SS4_FULL_AUDIT
bash "$here/configure.sh"
[[ $(cat level7-mode) == standard && $(cat budget_s) == 600 ]]
export SS4_LEVEL7_REVISIT=1 SS4_LEVEL7_SECONDS=3600
reject() {
    if bash "$here/configure.sh" 2>/dev/null; then exit 1; fi
}
reject
mkdir resume
seed=$(sha256sum level7.json | cut -d' ' -f1)
cat >valid <<JSON
{"fixture":false,"phase":"Paused","seed":"$seed","queued":2,"parents":[
{"name":"a","phase":"Open","pending":0,"sat_pending":0,"unscreened":0},
{"name":"b","phase":"SAT","pending":1,"sat_pending":1,"unscreened":0}]}
JSON
for expr in '.parents |= reverse' '.parents |= .[:1]' '.seed="wrong"' '.parents[0].unscreened=1' '.parents[1].pending=2' '.fixture=true'; do
    jq "$expr" valid >resume/summary.json
    reject
done
cp valid resume/summary.json
SS4_LEVEL7_SAT=off reject
SS4_LEVEL7_SAT=inline reject
bash "$here/configure.sh"
[[ $(cat level7-mode) == revisit-unknowns && $(cat budget_s) == 3600 ]]
cat >checker <<'SH'
#!/usr/bin/env bash
echo "${SS4_VARIANT:-} $*" >>calls
SH
chmod +x checker
sha256sum ./level7-mode ./audit-mode ./sat-policy ./resume/summary.json >inputs.sha256
# Runtime environment cannot override the prepared policy.
SS4_LEVEL7_REVISIT=0 bash worker.sh
diff -u <(printf '123abcd Revisit UNKNOWN %s\n' --revisit-unknowns --finalize) calls
cmp valid resume/summary.json
[[ $(cat results/exit-code) == 0 ]]
rm -r results calls
SS4_LEVEL7_REVISIT=parents SS4_LEVEL7_SAT=off reject
SS4_LEVEL7_REVISIT=parents SS4_LEVEL7_SECONDS=300 SS4_FULL_AUDIT=1 bash "$here/configure.sh"
[[ $(cat level7-mode) == finish-parents && $(cat budget_s) == 300 ]]
sha256sum ./level7-mode ./audit-mode ./sat-policy ./resume/summary.json >inputs.sha256
bash worker.sh
diff -u <(printf '123abcd Parent Triples %s\n' --finish-parents '--finalize --full-audit') calls
cmp valid resume/summary.json
rm -r results calls
echo standard >level7-mode
echo incremental >audit-mode
if bash worker.sh >tamper.log 2>&1; then exit 1; fi
grep -q "level7-mode" tamper.log
[[ ! -e calls ]]
sha256sum ./level7-mode ./audit-mode ./sat-policy ./resume/summary.json >inputs.sha256
bash worker.sh
diff -u <(printf ' \n --finalize\n') calls
