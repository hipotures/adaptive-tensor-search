#!/usr/bin/env bash
# Verify both transitions, including a partial wave and a private GPU log.
set -euo pipefail
script=$(realpath "$(dirname "$0")/snapshot.sh")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
mkdir -p original/{0123456-1,0123457-2}
echo '{"data":{"names":["0123456-1"]}}' >original/wave-00000.json
echo sealed >original/0123456-1/prefixes.bin
echo partial >original/0123457-2/prefixes.bin
echo first >original/cuda.jsonl
bash "$script" original resume
bash "$script" resume results
diff -qr original results
[[ original/0123456-1/prefixes.bin -ef results/0123456-1/prefixes.bin ]]
for p in 0123457-2/prefixes.bin cuda.jsonl wave-00000.json; do
    [[ ! original/$p -ef resume/$p && ! resume/$p -ef results/$p ]]
done
echo next >>results/cuda.jsonl
echo changed >results/0123457-2/prefixes.bin
diff -qr original resume
# The final sealed parent must also survive a boundary between jq batches.
mkdir -p batch/0123456-3
for i in {0..255}; do
    printf -v path 'batch/wave-%05d.json' "$i"
    echo '{"data":{"names":[]}}' >"$path"
done
echo '{"data":{"names":["0123456-3"]}}' >batch/wave-00256.json
echo packed >batch/0123456-3/prefixes.bin
bash "$script" batch copied
[[ batch/0123456-3/prefixes.bin -ef copied/0123456-3/prefixes.bin ]]
