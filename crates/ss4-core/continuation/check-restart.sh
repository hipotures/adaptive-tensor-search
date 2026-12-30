#!/usr/bin/env bash
# Run only on a temporary copy of a prepared miniature fixture.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
job=$(realpath "${1:?expected a prepared continuation job directory}")
export SS4_CHECKER="$job/checker"
stage=$(cat "$job/stage")
[[ $stage == continuation || $stage == level7 ]]
test -x "$SS4_CHECKER"
sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
cd "$sandbox"
if [[ $stage == level7 ]]; then
    cp "$job/level7.json" .
    if [[ -f "$job/budget_s" ]]; then cp "$job/budget_s" .; fi
else
    cp -r "$job"/isolated/{seed,frontier.json} .
fi
unset A2_RUN_ID A2_SESSION
fixture() {
    mkdir "$1"
    VISUALIS_SPOOL="$PWD/$1" "$SS4_CHECKER" --fixture >"$1.log"
    "$SS4_CHECKER" --audit --fixture | jq -S . >"$1.audit"
    node "$here/audit.mjs" --fixture | jq -S . | cmp - "$1.audit"
    visualis validate --check-layout "$1"/*/definitions/*.json "$1"/*/pending/*.json
}
fixture original
fixed=(results/deep.json)
if [[ $stage == level7 ]]; then fixed=(results/*/screen-*.json); fi
packs=(results/*/prefixes.bin)
n=$(jq -r '.runtime.saved' results/summary.json)
((n>1))
sha256sum "${fixed[@]}" "${packs[@]}" >all.sha256
fixture replay
sha256sum --quiet -c all.sha256
cmp original.audit replay.audit

# Mix sealed and missing screen blocks in a single round. Recomputing a
# missing block must produce exactly the original bytes and queue order.
if [[ $stage == level7 ]]; then
    mv "${fixed[1]}" missing-screen.json
    fixture mixed
    sha256sum --quiet -c all.sha256
    cmp original.audit mixed.audit
fi
jq -e --argjson n "$n" '.runtime | .saved==0 and .replayed==$n' results/summary.json

# Leave one hole and migrate a second entry to the old layout.
node --input-type=module - "${packs[@]}" <<'JS'
import fs from 'node:fs'
import {inflateSync} from 'node:zlib'
import assert from 'node:assert/strict'
let removed=0
for(const path of process.argv.slice(2)){
  const pack=fs.readFileSync(path)
  const head=pack.subarray(0,8+4*16384)
  let pos=head.length
  const keep=[head]
  for(let id=0;id<16384;id++){
    const len=head.readUInt32LE(8+4*id)
    if(!len)continue
    const raw=pack.subarray(pos,pos+len)
    pos+=len
    if(removed<2){
      head.writeUInt32LE(0,8+4*id)
      if(removed++)fs.writeFileSync(path.replace('prefixes.bin','prefix-'+String(id).padStart(5,'0')+'.json'),raw[0]===123?raw:inflateSync(raw))
    }else keep.push(raw)
  }
  fs.writeFileSync(path,Buffer.concat(keep))
}
assert.equal(removed,2)
JS
sha256sum "${fixed[@]}" results/*/prefix-*.json >kept.sha256
fixture partial
sha256sum --quiet -c kept.sha256
cmp original.audit partial.audit
jq -e --argjson n "$n" '.runtime | .saved==1 and .replayed==$n-1' results/summary.json

# Exercise the exact finalizer in the scratch copy. A changed record must
# invalidate verification even when the previous successful audit is present.
"$SS4_CHECKER" --finalize --fixture
sha256sum --quiet -c results.sha256
jq -S . results/audit.json | cmp - partial.audit
cp "${packs[0]}" saved-pack
printf x >>"${packs[0]}"
if "$SS4_CHECKER" --finalize --fixture 2>invalid.log; then
    echo "Damaged pack accepted" >&2
    exit 1
fi
grep -q 'invalid prefix pack size' invalid.log
mv saved-pack "${packs[0]}"
sha256sum --quiet -c results.sha256
