# Input is the original eight-column choices TSV or the extended export.
# Each trial is ordered by generation. Compare to earlier generations only.
BEGIN { FS = OFS = "\t" }
function fail() { bad = 1; print "Invalid choice at line " NR > "/dev/stderr"; exit 1 }
{
    name = $1
    arm = name
    sub(/^[0-9]+-/, "", arm)
    sub(/-p[0-9]+$/, "", arm)
    if (per_trial) arm = name
    slot = name SUBSEP $3
    parent = name SUBSEP $4
    child = name SUBSEP $5
    if ((NF != 8 && NF != 13) || (name in gen && $2 < gen[name]) ||
        (slot in last && $2 <= last[slot]) || (child in seen && seen[child] == $2)) fail()
    gen[name] = $2
    count[arm]++
    outside[arm] += $6
    if (!(child in seen)) {
        fresh[arm]++
        new_outside[arm] += $6
    }
    seen[parent] = seen[child] = $2

    # Legacy data has no explicit reset flag. Use the linked fingerprints.
    if (prev[slot] != parent || (NF == 13 && $9 == 0)) {
        len[slot] = 0
        streak[slot] = 0
    }
    n = len[slot]
    depth = 0
    for (k = 1; k <= 4 && k <= n; k++) {
        if (past[slot,n-k] == child) { depth = k; break }
    }
    if (n) {
        linked[arm]++
        back[arm] += depth == 1
        older[arm] += depth > 1
        by_depth[arm,depth]++
        if ($2 == last[slot] + 1) {
            adj[arm]++
            undo[arm] += depth == 1
        }
    }
    if (depth == 1 && $2 == last[slot] + 1) streak[slot]++
    else streak[slot] = 0
    if (streak[slot] > longest[arm]) longest[arm] = streak[slot]
    if (NF == 13) {
        window = name ~ /-guided-4-p/ ? 4 : (name ~ /-guided-1-p/ ? 1 : 0)
        actual = window == 4 ? $13 : (window == 1 ? $12 : $11)
        # A hexadecimal fingerprint can also look like scientific notation.
        if ("x" $5 != "x" actual || $9 != (n < 4 ? n : 4) || $10 != depth) fail()
        extended[arm]++
        changed[arm] += ("x" $5 != "x" $11)
        relaxed[arm] += depth && depth <= window
        differs[arm] += ("x" $12 != "x" $13)
    }
    past[slot,n] = parent
    len[slot]++
    last[slot] = $2
    prev[slot] = child
}
END {
    if (bad || !NR) exit 1
    print "group","choices","outside","new","new_outside","adjacent","undo","longest","linked","back","older","depth2","depth3","depth4","changed","relaxed","one_vs_four"
    for (a in count) {
        if (extended[a] && extended[a] != count[a]) fail()
        print a,count[a],outside[a],fresh[a]+0,new_outside[a]+0,adj[a]+0,undo[a]+0,longest[a]+0, \
            linked[a]+0,back[a]+0,older[a]+0,by_depth[a,2]+0,by_depth[a,3]+0,by_depth[a,4]+0, \
            (extended[a]?changed[a]:"-"),(extended[a]?relaxed[a]:"-"),(extended[a]?differs[a]:"-")
    }
}
