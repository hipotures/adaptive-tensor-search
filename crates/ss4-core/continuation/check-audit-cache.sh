#!/usr/bin/env bash
# A paused job can relay a sealed cache but cannot mint a completed index.
set -euo pipefail
checker=$(realpath "${SS4_CHECKER:?set SS4_CHECKER to the compiled continuation binary}")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
mkdir resume
echo '{"scope":{},"parents":{}}' >original
cp original resume/audit-index.json
pause() {
    mkdir results
    echo 75 >results/exit-code
    "$checker" --manifest
    sha256sum --quiet -c results.sha256
    [[ ! -e results/audit.json && ! -e results/audit-index.json ]]
}
sha256sum ./resume/audit-index.json >inputs.sha256
pause
cmp original results/audit-cache.json
rm -r resume
mv results resume
sha256sum resume/audit-cache.json >inputs.sha256
pause
cmp original results/audit-cache.json
rm -r results
echo 'tampered' >>resume/audit-cache.json
pause
[[ ! -e results/audit-cache.json ]]
