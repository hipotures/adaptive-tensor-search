#!/usr/bin/env bash
# Called only after verification of the full input tree. The solver skips
# completed waves. Keep partial parents, logs and receipts independent.
set -euo pipefail
src=${1:?source}
dst=${2:?destination}
mkdir -- "$dst"
shopt -s nullglob dotglob
waves=("$src"/wave-*.json)
declare -A sealed=()
if ((${#waves[@]})) && [[ $(stat -c %d "$src") == "$(stat -c %d "$dst")" ]]; then
    names=$(printf '%s\0' "${waves[@]}" | xargs -0 -n 256 jq -r '.data.names[]')
    while IFS= read -r name; do
        [[ $name =~ ^[0-9]{7}-[0-9]+$ && -d $src/$name && ! -L $src/$name ]]
        sealed[$name]=1
    done <<<"$names"
fi
# Bound argv length even for a complete 11,068-parent archive.
copy=()
link=()
for path in "$src"/*; do
    name=${path##*/}
    if [[ ${sealed[$name]:-} == 1 ]]; then
        link+=("$path")
    else
        copy+=("$path")
    fi
done
if ((${#copy[@]})); then
    printf '%s\0' "${copy[@]}" | xargs -0 -n 128 cp -a --reflink=auto -t "$dst" --
fi
if ((${#link[@]})); then
    printf '%s\0' "${link[@]}" | xargs -0 -n 128 cp -al -t "$dst" --
fi
