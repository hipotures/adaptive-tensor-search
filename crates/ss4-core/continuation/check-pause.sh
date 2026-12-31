#!/usr/bin/env bash
# Exercise the real worker exit paths without CPU affinity or a live session.
set -euo pipefail
worker=$(realpath "$(dirname "$0")/../worker.sh")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
sed -n '/^if \[\[ -d results \]\]; then/,$p' "$worker" >finish.sh
cat >checker <<'SH'
#!/usr/bin/env bash
set -eu
case "$1" in
    --finalize)
        touch results/audit.json results/audit-index.json
        exit "$final"
        ;;
    --manifest)
        [[ $(cat results/exit-code) == 75 ]]
        [[ ! -e results/audit.json && ! -e results/audit-index.json ]]
        sha256sum results/* >results.sha256
        ;;
    *) exit 99 ;;
esac
SH
chmod +x checker
for scenario in '0 75 75' '75 99 75' '0 1 1' '0 0 0'; do
    read -r search final expected <<<"$scenario"
    mkdir results
    echo '{}' >results/summary.json
    code=0
    stage=level7 rc=$search final=$final bash -eu finish.sh || code=$?
    [[ $code == "$expected" && $(cat results/exit-code) == "$expected" ]]
    if ((code == 75)); then
        sha256sum -c --quiet results.sha256
        rm results.sha256
    else
        [[ -f results/audit-index.json && ! -e results.sha256 ]]
    fi
    rm -r results
done
