//! Native end-of-segment audit. Recorded algebraic exclusions are premises.
//! Recheck the coverage, witnesses and dependent inferences of each parent.
use super::*;
use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering as Order};
mod files;
mod gpu;

fn checkpoint() {
    static ONLINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if STOP.load(Ordering::Relaxed)
        || (*ONLINE.get_or_init(|| env::args().any(|a| a == "--finalize")) && scheduler::stopping())
    {
        std::process::exit(75)
    }
}
fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    parallel_limit(n, threads(), f)
}
fn parallel_limit<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if workers == 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let mut jobs = vec![];
        for _ in 0..workers.min(n) {
            jobs.push(s.spawn(|| {
                let mut out = vec![];
                loop {
                    checkpoint();
                    let i = next.fetch_add(1, Order::Relaxed);
                    if i >= n {
                        break;
                    }
                    out.push((i, f(i)));
                }
                out
            }));
        }
        let mut out: Vec<_> = jobs.into_iter().flat_map(|x| x.join().unwrap()).collect();
        out.sort_unstable_by_key(|x| x.0);
        out.into_iter().map(|(_, x)| x).collect()
    })
}
fn num(x: &Value) -> usize {
    usize::try_from(x.as_u64().unwrap()).unwrap()
}
// Use leaf counts only as a scheduling hint. Restore queue order before
// binding reports to parents, blocked records or the reusable audit index.
fn replay_ordered<T: Send>(
    work: &mut [(usize, u64)],
    workers: usize,
    replay: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    work.sort_by_key(|&(_, weight)| std::cmp::Reverse(weight));
    let mut reports = parallel_limit(work.len(), workers, |j| {
        let i = work[j].0;
        (i, replay(i))
    });
    reports.sort_unstable_by_key(|r| r.0);
    reports.into_iter().map(|(_, r)| r).collect()
}
fn model(t: &Value, w: &[Triple], cap: usize) {
    let dims: [usize; 3] = serde_json::from_value(t["dims"].clone()).unwrap();
    assert!(dims.iter().all(|n| (1..=32).contains(n)));
    // Independent of the solver's witness reconstruction.
    let [a, b, _] = dims;
    let mut bits = vec![0u32; a * b];
    assert!(w.len() <= cap);
    for &[u, v, z] in w {
        for (x, d) in [u, v, z].into_iter().zip(dims) {
            assert!(x > 0 && (x as u64) < (1u64 << d));
        }
        for i in 0..a {
            for j in 0..b {
                if (u >> i) & (v >> j) & 1 != 0 {
                    bits[i * b + j] ^= z;
                }
            }
        }
    }
    assert_eq!(json!(bits), t["bits"]);
}
fn kernel(mask: u32, id: usize) -> u32 {
    let bit = 1 << mask.trailing_zeros();
    let x = (id as u32 & (bit - 1)) | ((id as u32 & !(bit - 1)) << 1);
    if (x & mask).count_ones().is_multiple_of(2) {
        x | bit
    } else {
        x
    }
}

struct Warm {
    refs: Vec<Value>,
    deep: Vec<Row>,
}
impl Warm {
    fn load(s: &Value) -> Self {
        let raw = fs::read("frontier.json").unwrap();
        let refs = serde_json::from_slice::<Value>(&raw).unwrap()["frontier"]
            .as_array()
            .unwrap()
            .clone();
        let d = unseal("results/deep.json");
        assert_eq!(d["seed"], digest(&raw));
        assert_eq!(d["limit"], NODES);
        let deep: Vec<Row> = serde_json::from_value(d["checks"].clone()).unwrap();
        assert_eq!(refs.len(), deep.len());
        if s["fixture"] == false {
            assert_eq!(refs.len(), 26);
        }
        assert_eq!(s["dfs_cuts"], deep.iter().filter(|r| r.cut()).count());
        assert_eq!(
            s["dfs_models"],
            deep.iter().filter(|r| r.model.is_some()).count()
        );
        for (i, r) in deep.iter().enumerate() {
            assert_eq!(r.id, i);
            if let Some(w) = &r.model {
                model(&refs[i]["tensor"], w, 17);
            }
        }
        Self { refs, deep }
    }
    fn check(&self, r: &Record, a: &Attempt) {
        let mut ids: Vec<_> = self
            .refs
            .iter()
            .enumerate()
            .filter(|(_, v)| v["parent"] == r.name && v["ab"] == r.id)
            .collect();
        ids.sort_by_key(|(_, v)| num(&v["leaf"]));
        assert!(!ids.is_empty() && ids.len() == a.checks.len());
        for (j, (i, v)) in ids.into_iter().enumerate() {
            let mut row = self.deep[i].clone();
            row.id = num(&v["leaf"]);
            assert_eq!(json!(row), json!(a.checks[j]));
            assert_eq!(
                digest(&serde_json::to_vec(&v["tensor"]).unwrap()),
                a.inputs[j]
            );
            if !v["stage"].is_null() {
                assert_eq!(json!(a.stage), v["stage"]);
            }
        }
    }
}

// Decode directly to typed records. The sealed envelope hashes the exact
// bytes of the data field, including lexical ordering of numeric string keys.
pub(super) fn verified_data(raw: &[u8]) -> &[u8] {
    let body = raw.strip_prefix(b"{\"data\":").unwrap();
    let (data, tail) = body.split_at(body.len().checked_sub(74).unwrap());
    assert!(
        tail == format!(",\"sha\":\"{}\"}}", digest(data)).as_bytes(),
        "invalid prefix seal"
    );
    data
}
#[cfg(test)]
fn record(raw: &[u8]) -> Record {
    serde_json::from_slice(verified_data(raw)).unwrap()
}

fn attempts(r: &Record, warm: Option<&Warm>, c: &mut Counts) {
    let mut masks = HashSet::new();
    let mut closed = false;
    let mut sat = false;
    assert!((1..=3).contains(&r.attempts.len()) && r.axis < 3);
    c.switched += usize::from(r.attempts.len() > 1);
    for (j, a) in r.attempts.iter().enumerate() {
        let (axis, h, width) = a.stage;
        assert!(axis == r.axis && width <= 8 && a.size == 1 << width);
        assert!(h > 0 && (h as usize) < 2 * a.size && masks.insert(h));
        assert_eq!(a.inherited.checked_add(a.checks.len()), Some(a.size));
        assert_eq!(a.inputs.len(), a.checks.len());
        if let Some(w) = warm.filter(|_| j == 0) {
            w.check(r, a);
        } else {
            assert_eq!(a.inherited, 0);
            assert!(a.checks.iter().enumerate().all(|(i, x)| i == x.id));
        }
        for (&dest, &(from, id)) in &a.sources {
            let src = r.attempts[..j].iter().find(|p| p.stage.1 == from).unwrap();
            let row = src.checks.iter().find(|e| e.id == id).unwrap();
            let b = &a.checks[dest];
            assert_eq!(src.size, a.size);
            assert_eq!(dest, b.id);
            assert!(b.cut() && row.cut() && b.nodes == 0 && b.reason == row.reason);
            assert_eq!(kernel(h, dest), kernel(from, id));
        }
        c.attempts += 1;
        c.checked += a.checks.len();
        let mut open = vec![];
        let mut models = vec![];
        for (i, x) in a.checks.iter().enumerate() {
            assert!(x.id < a.size && x.nodes <= NODES);
            if x.cut() {
                assert!(x.model.is_none());
                continue;
            }
            let t = &a.witnesses[&x.id];
            assert_eq!(digest(&serde_json::to_vec(t).unwrap()), a.inputs[i]);
            if let Some(w) = &x.model {
                assert_eq!(x.reason, "model");
                model(t, w, 17);
                models.push(x.id);
            } else {
                assert_eq!(x.decision(), Decision::Unresolved);
                open.push(x.id);
            }
        }
        assert_eq!(a.outstanding, open);
        assert_eq!(a.models, models);
        c.models += models.len() + a.leaf_models();
        c.limits += open.len();
        if !a.sat.is_empty() {
            assert!(!sat && r.attempts.len() == 3 && best(&r.attempts) == Some(j));
            sat = true;
        }
        let open = a.uncovered().collect::<Vec<_>>();
        let mut confirmed = 0;
        for (i, z) in a.sat.iter().enumerate() {
            c.sat += 1;
            assert_eq!(z.index, open[i]);
            if z.excluded() {
                assert!(z.model.is_none());
                c.sat_cuts += 1;
                confirmed += 1;
            } else {
                assert_eq!(i + 1, a.sat.len());
                if z.native == "model" {
                    model(&a.witnesses[&z.index], z.model.as_ref().unwrap(), 17);
                    c.models += 1;
                } else {
                    assert!(
                        z.native == "unknown"
                            || (z.native == "unsat" && z.chain.as_deref() == Some("unknown"))
                    );
                    c.unknown += 1;
                }
            }
        }
        if models.is_empty() && a.leaf_models() == 0 && confirmed == open.len() {
            assert!(!closed);
            assert!(j + 1 == r.attempts.len() || !a.sat.is_empty() || !a.algebra.is_empty());
            closed = true;
            c.by_switch += usize::from(j > 0);
            c.by_sat += usize::from(confirmed > 0);
        }
    }
    if r.capacity.is_some() {
        assert!(!closed && (!sat || r.engine == 3));
        closed = true;
    }
    if !closed {
        assert_eq!(r.attempts.len(), 3);
        c.deferred += 1;
    }
    if r.prefix_model.is_some() {
        assert!(!closed && !sat);
    }
    if warm.is_some() {
        c.reopened += 1;
        c.repaired += usize::from(closed);
    } else {
        c.resumed += 1;
    }
    assert_eq!(closed, status(r) == 6);
}

fn screen(p: &Value, base: &str, files: &[String], fixture: bool) -> (Vec<u8>, Vec<String>) {
    let size = num(&p["size"]);
    assert!([8192, 16384].contains(&size));
    let mut map = vec![0; size];
    let mut hashes = vec![String::new(); size];
    for file in files.iter().filter(|s| s.starts_with("screen-")) {
        let block = unseal(&format!("{base}/{file}"));
        let offset = num(&block["spec"]["offset"]);
        let count = if fixture { 64 } else { 1024 };
        assert_eq!(*file, format!("screen-{offset:05}.json"));
        assert_eq!(offset % 1024, 0);
        assert!(offset < size);
        assert_eq!(
            block["spec"],
            json!({"offset":offset,"count":count,"nodes":16384,"stages":p["stages"],"name":p["name"]})
        );
        let rows = block["rows"].as_array().unwrap();
        assert_eq!(rows.len(), count);
        for x in rows {
            let i = num(&x[0]);
            assert!((offset..offset + count).contains(&i) && map[i] == 0 && num(&x[3]) <= 16384);
            let code = match x[2].as_str().unwrap() {
                "flattening" | "quotient" | "centroid" | "koszul" | "h" => 1,
                "model" => 5,
                "nodes" | "gap" | "dims" | "light" => {
                    if x[1] == 7 {
                        7
                    } else {
                        10
                    }
                }
                _ => panic!("invalid screen reason"),
            };
            assert_eq!(x[1], code);
            hashes[i] = x[4].as_str().unwrap().into();
            if code == 5 {
                assert_eq!(hashes[i], digest(&serde_json::to_vec(&x[5][0]).unwrap()));
                let terms: Vec<Triple> = serde_json::from_value(x[5][1].clone()).unwrap();
                model(&x[5][0], &terms, 18);
            } else {
                assert!(x[5].is_null());
            }
            map[i] = code;
        }
    }
    assert_eq!(json!(map), read(&format!("{base}/initial.json")));
    for (state, key) in [(0, "unscreened"), (5, "direct_models"), (10, "unsupported")] {
        assert_eq!(p[key], map.iter().filter(|&&s| s == state).count());
    }
    (map, hashes)
}

fn replay(p: &Parent, r: &Record) {
    let (t, axes) = p.image_axes(r.id);
    a16::check_axis(p, &t, axes, r);
    let axis = r.axis;
    assert_eq!(fingerprint(&t), r.hash);
    let (result, _) = capacity::replay_prefix(&t, axis, r);
    if let Some(w) = &r.prefix_model {
        w.check(&t);
        let saved = json!(w);
        let terms: Vec<Triple> = serde_json::from_value(saved["terms"].clone()).unwrap();
        model(&saved["input"], &terms, 18);
        assert!(result.is_none());
    }
    if r.capacity.is_some() {
        assert_eq!(result, r.capacity);
    }
}

// One parent can contain nearly all of the expensive inconclusive searches.
// Reopen just these records to avoid holding all witnesses in memory.
fn replay_blocked(parents: &[Result<Value, Parent>], reports: &[Value]) {
    // Bound the file descriptor count while sharing one pack header across
    // every blocked record of a parent. FileExt reads use explicit offsets.
    let groups: Vec<_> = parents
        .iter()
        .zip(reports)
        .filter_map(|(p, report)| {
            let p = p.as_ref().err()?;
            let ids = report["blocked"].as_array().unwrap();
            (!ids.is_empty()).then_some((p, ids))
        })
        .collect();
    for chunk in groups.chunks(threads() * 4) {
        let indexed: Vec<_> = chunk
            .iter()
            .map(|(p, _)| (*p).clone().with_index())
            .collect();
        let mut tasks = vec![];
        for (p, (_, ids)) in indexed.iter().zip(chunk) {
            tasks.extend(ids.iter().map(|id| (p, num(id))));
        }
        parallel(tasks.len(), |i| {
            let (p, id) = tasks[i];
            let r = p.prefix(id);
            assert_ne!(status(&r), 6);
            replay(p, &r);
        });
    }
}

// A new parent proof can discharge all SAT slots on an unchanged, fully
// screened grid. No other change to the row may bypass prefix replay.
fn proof_only(old: &Value, row: &Value) -> bool {
    if !matches!(old["phase"].as_str(), Some("Open" | "SAT"))
        || !old["capacity_parent"].is_null()
        || old["pending"].as_u64().is_none()
        || old["pending"] != old["sat_pending"]
        || old["unscreened"] != 0
        || old["bypassed"].as_u64().unwrap_or(0) != 0
        || row["phase"] != "Closed"
        || row["pending"] != 0
        || row["sat_pending"] != 0
        || row["adaptive_capacity"] != true
        || row["nested_capacity"] != true
        || !matches!(row["capacity_parent"]["engine"].as_u64(), Some(3..=5))
    {
        return false;
    }
    let mut expected = old.clone();
    for key in [
        "phase",
        "pending",
        "sat_pending",
        "capacity_parent",
        "adaptive_capacity",
        "nested_capacity",
        "parent_checks",
        "parent_check_ms",
    ] {
        if let Some(value) = row.get(key) {
            expected[key] = value.clone();
        }
    }
    expected == *row
}

fn parent(p: &Parent, data: &Value, fixture: bool, warm: Option<&Warm>, workers: usize) -> Value {
    let base = format!("results/{}", p.name);
    let mut files = fs::read_dir(&base)
        .unwrap()
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .collect::<Vec<_>>();
    files.sort_unstable();
    let sweep = warm.is_none();
    let (mut map, hashes) = if sweep {
        assert_eq!(data["stages"], json!(p.plan.stages()));
        assert_eq!(data["size"], p.plan.branches());
        screen(data, &base, &files, fixture)
    } else {
        (p.map.clone(), vec![])
    };
    let cuts = |m: &[u8]| m.iter().filter(|&&s| matches!(s, 1..=4 | 6)).count();
    let before = cuts(&map);
    assert_eq!(data["before"], before);
    let mut c = Counts::default();
    let mut blocked = vec![];
    let mut capacity_ids = vec![];
    // Give a short tail of fresh parents the remaining workers. Only the
    // coordinator mutates the map and emits rows, in filename order.
    let mut prefixes: BTreeSet<_> = p.index.ids().collect();
    for file in files.iter().filter(|s| s.starts_with("prefix-")) {
        let id = file[7..]
            .strip_suffix(".json")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        assert_eq!(*file, format!("prefix-{id:05}.json"));
        assert!(prefixes.insert(id), "duplicate prefix");
    }
    let prefixes: Vec<_> = prefixes.into_iter().collect();
    let results = parallel_limit(prefixes.len(), workers, |idx| {
        let id = prefixes[idx];
        let mut stats = Counts::default();
        checkpoint();
        let r = p.audit_prefix(id);
        leaves::verify(p, &r);
        assert!(matches!(map[id], 7 | 8));
        if sweep {
            assert_eq!(hashes[id], r.hash);
        }
        attempts(
            &r,
            if map[id] == 8 {
                Some(warm.unwrap())
            } else {
                None
            },
            &mut stats,
        );
        let state = status(&r);
        if r.capacity.is_some() {
            replay(p, &r);
        }
        (
            id,
            state,
            r.capacity.is_some(),
            r.remaining_sat().is_some(),
            stats,
        )
    });
    let mut sat_left = 0;
    for (id, state, capacity, needs_sat, stats) in results {
        sat_left += usize::from(needs_sat);
        map[id] = state;
        if capacity {
            capacity_ids.push(id);
        }
        if state != 6 {
            blocked.push(id);
        }
        c.attempts += stats.attempts;
        c.checked += stats.checked;
        c.models += stats.models;
        c.limits += stats.limits;
        c.switched += stats.switched;
        c.by_switch += stats.by_switch;
        c.by_sat += stats.by_sat;
        c.sat += stats.sat;
        c.unknown += stats.unknown;
        c.sat_cuts += stats.sat_cuts;
        c.reopened += stats.reopened;
        c.repaired += stats.repaired;
        c.resumed += stats.resumed;
        c.deferred += stats.deferred;
    }
    let mut saved: Vec<usize> =
        serde_json::from_value(data.get("capacity_ids").cloned().unwrap_or(json!([]))).unwrap();
    saved.sort_unstable();
    assert_eq!(capacity_ids, saved);
    assert_eq!(json!(map), read(&format!("{base}/map.json")));
    let n = cuts(&map);
    assert_eq!(data["cuts"], n);
    let proof = !data["capacity_parent"].is_null();
    if proof {
        capacity::check_parent(p, &map, data).expect("missing parent proof");
    }
    assert_eq!(data["phase"] == "Closed", n == map.len() || proof);
    let pending = num(&data["pending"]);
    let mut report = json!({"name":p.name,"phase":data["phase"],"gain":n-before,"pending":pending,"blocked":blocked});
    if sweep {
        // SAT work is also counted among unresolved cells, not unvisited cells.
        let pending_sat = data.get("sat_pending").map_or(0, |v| {
            assert_eq!(num(v), if proof { 0 } else { sat_left });
            num(v)
        });
        let pending = pending.checked_sub(pending_sat).unwrap();
        let skipped = data.get("bypassed").map_or(0, num);
        if data.get("bypassed").is_some() {
            report["bypassed"] = json!(skipped);
        }
        if skipped > 0 {
            assert!(
                !fixture
                    && proof
                    && data["adaptive_capacity"] == true
                    && data["nested_capacity"] == true
            );
            assert!(pending == 0 && data["unscreened"] == 0);
            let held = data["held_directions"].as_array().unwrap();
            assert!(held.len() <= 2);
            let (axis, _, width) = p.plan.stages()[0];
            for (id, &s) in map.iter().enumerate() {
                if s != 7 {
                    continue;
                }
                let (outer, inner) = if axis == 0 {
                    (id % 32, id / 32)
                } else {
                    (id / 32, id % 32)
                };
                assert!(outer >= 32.min((1 << width) / 8) && held.contains(&json!(inner)));
            }
        }
        assert_eq!(
            pending + skipped,
            map.iter().filter(|&&s| s == 7 || s == 0).count()
        );
        assert_eq!(
            n + pending
                + skipped
                + c.deferred
                + num(&data["direct_models"])
                + num(&data["unsupported"]),
            map.len()
        );
    } else if !fixture {
        assert_eq!(n + pending + c.deferred, TOTAL);
    }
    for (key, value) in json!(c).as_object().unwrap() {
        if key != "ns" {
            assert_eq!(&data["stats"][key], value, "{} {key}", p.name);
            report[key] = value.clone();
        }
    }
    report
}

fn reusable_rows(
    waves: &[Value],
    rows: &[Value],
    mut verify: impl FnMut(usize, &Value, &[Value]),
) -> Vec<bool> {
    let mut reusable = Vec::with_capacity(rows.len());
    for (i, wave) in waves.iter().enumerate() {
        let start = reusable.len();
        if start == rows.len() {
            break;
        }
        let group = wave.as_array().unwrap();
        let end = start + group.len();
        let chunk = &rows[start..end];
        for (row, name) in chunk.iter().zip(group) {
            assert_eq!(row["name"], *name);
        }
        let finished = chunk.iter().all(|r| r["pending"] == 0);
        if finished {
            verify(i, wave, chunk);
        } else if end != rows.len() {
            // Only deferred SAT can be overtaken by a later wave.
            for row in chunk.iter().filter(|r| r["pending"] != 0) {
                assert_eq!(row["phase"], "SAT");
                assert_eq!(row["unscreened"], 0);
                assert_eq!(num(&row["pending"]), num(&row["sat_pending"]));
            }
        }
        // Parked rows are eligible only under the same byte-exact receipt
        // as a sealed wave. A partial algebraic pass is always replayed.
        let parked = !finished
            && chunk.iter().all(|r| {
                r["pending"] == 0
                    || (r["phase"] == "SAT"
                        && r["unscreened"] == 0
                        && r["pending"] == r["sat_pending"])
            });
        reusable.resize(end, finished || parked);
    }
    assert_eq!(reusable.len(), rows.len());
    reusable
}

fn verify_inventory(expected: BTreeSet<String>, actual: impl Iterator<Item = String>) {
    let found = actual
        .filter(|f| f.starts_with("wave-") && f.ends_with(".json"))
        .collect::<BTreeSet<_>>();
    assert_eq!(found, expected, "wave files disagree with summary");
}

fn waves(s: &Value, rows: &[Value]) -> Vec<bool> {
    let raw = fs::read("level7.json").unwrap();
    assert_eq!(s["seed"], digest(&raw));
    let queue: Value = serde_json::from_slice(&raw).unwrap();
    let waves = queue["waves"].as_array().unwrap();
    let names: Vec<_> = waves.iter().flat_map(|w| w.as_array().unwrap()).collect();
    assert_eq!(s["queued"], 11068);
    assert_eq!(names.len(), 11068);
    let excluded = queue["excluded"].as_array().unwrap();
    assert_eq!(excluded.len(), 10);
    assert_eq!(s["inherited"], queue["excluded"]);
    assert_eq!(
        names
            .iter()
            .copied()
            .chain(excluded)
            .map(|x| x.as_str().unwrap())
            .collect::<BTreeSet<_>>()
            .len(),
        11078
    );
    let mut expected = BTreeSet::new();
    let reusable = reusable_rows(waves, rows, |i, wave, chunk| {
        expected.insert(format!("wave-{i:05}.json"));
        assert!(Path::new(&format!("results/wave-{i:05}.json")).is_file());
        assert_eq!(
            unseal(&format!("results/wave-{i:05}.json")),
            json!({"seed":s["seed"],"names":wave,"rows":chunk})
        );
    });
    verify_inventory(
        expected,
        fs::read_dir("results")
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap()),
    );
    reusable
}

pub(super) fn run(fixture: bool) {
    let start = Instant::now();
    if env::args().any(|a| a == "--manifest") {
        assert_eq!(
            fs::read_to_string("results/exit-code").unwrap().trim(),
            "75"
        );
        return files::pause();
    }
    let finalize = env::args().any(|a| a == "--finalize");
    checkpoint();
    let summary = read("results/summary.json");
    assert_eq!(summary["fixture"], fixture);
    let sweep = Path::new("level7.json").exists();
    let rows = summary["parents"].as_array().unwrap();
    let reusable = if sweep {
        waves(&summary, rows)
    } else {
        vec![false; rows.len()]
    };
    let warm = (!sweep).then(|| Warm::load(&summary));
    let source = (!sweep).then(|| read("seed/summary.json"));
    if let Some(src) = &source {
        assert_eq!(src["fixture"], fixture);
        assert_eq!(src["parents"].as_array().unwrap().len(), rows.len());
    }
    if finalize {
        eprintln!("Hashing results with up to {} threads", threads());
    }
    let index = finalize.then(|| files::Index::new(&summary));
    if finalize {
        eprintln!(
            "Hashed results in {:.2}s, checking {} parents",
            start.elapsed().as_secs_f64(),
            rows.len()
        );
    }
    let mut reused = 0;
    let mut proof_checks = 0;
    let mut previous = None;
    let mut parents = vec![];
    let mut roots = BTreeMap::new();
    for (i, row) in rows.iter().enumerate() {
        checkpoint();
        let name = row["name"].as_str().unwrap();
        assert!(name.bytes().all(|c| c.is_ascii_digit() || c == b'-'));
        if reusable[i] {
            if let Some(report) = index.as_ref().and_then(|idx| idx.reuse(row)) {
                reused += 1;
                parents.push(Ok(report));
                continue;
            }
            if let Some(idx) = index.as_ref().filter(|idx| idx.has_entry(name)) {
                if row["phase"] == "Closed" && !fixture {
                    let summary = previous.get_or_insert_with(|| {
                        fs::read("resume/summary.json")
                            .ok()
                            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                            .unwrap_or(Value::Null)
                    });
                    let old = &summary["parents"][i];
                    // Reconstruct the old key using CURRENT bytes, including
                    // map.json, the original pack and every subsequent update.
                    if let Some(mut report) = idx.reuse(old).filter(|_| proof_only(old, row)) {
                        let p = grid::parent(name, &mut roots, false);
                        let map: Vec<u8> =
                            serde_json::from_value(read(&format!("results/{name}/map.json")))
                                .unwrap();
                        assert_eq!(json!(p.plan.stages()), row["stages"]);
                        capacity::check_parent(&p, &map, row).expect("missing parent proof");
                        report["phase"] = json!("Closed");
                        report["pending"] = json!(0);
                        parents.push(Ok(report));
                        proof_checks += 1;
                        continue;
                    }
                }
            }
        }
        let p = if let Some(src) = &source {
            let spec = &src["parents"][i];
            assert_eq!(spec["name"], name);
            let orbit = spec["case"]["orbit"].as_str().unwrap();
            let root = roots.entry(orbit.to_string()).or_insert_with(|| {
                reduction::discover_root(&tree::Problem::new(orbit), 4096).unwrap()
            });
            Parent::new(spec, root, &warm.as_ref().unwrap().refs, fixture)
        } else {
            grid::parent(name, &mut roots, fixture)
        };
        parents.push(Err(p));
    }
    let fresh = rows.len() - reused - proof_checks;
    let per_parent = (threads() / fresh.max(1)).max(1);
    if finalize {
        eprintln!("Replaying {fresh} parents, reusing {reused} unchanged parent audits");
        eprintln!("Checked {proof_checks} new parent proofs on previously audited grids");
    }
    let finished = AtomicUsize::new(0);
    let mut work: Vec<_> = parents
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let weight = if p.is_ok() {
                0
            } else {
                rows[i]["stats"]["checked"].as_u64().unwrap_or(0)
            };
            (i, weight)
        })
        .collect();
    let reports = replay_ordered(&mut work, fresh.clamp(1, threads()), |i| {
        match &parents[i] {
            Ok(report) => report.clone(),
            Err(p) => {
                let report = parent(
                    &p.clone().with_index(),
                    &rows[i],
                    fixture,
                    warm.as_ref(),
                    per_parent,
                );
                let n = finished.fetch_add(1, Order::Relaxed) + 1;
                if finalize && n.is_multiple_of(32) {
                    eprintln!("Replayed {n}/{fresh} parents");
                }
                report
            }
        }
    });
    replay_blocked(&parents, &reports);
    let rt = &summary["runtime"];
    if !rt.is_null() {
        let tasks = rt["tasks"].as_array().unwrap();
        assert_eq!(tasks.len(), num(&rt["workers"]));
        let done = num(&rt["saved"]) + num(&rt["replayed"]);
        assert_eq!(tasks.iter().map(num).sum::<usize>(), done);
        assert_eq!(
            reports
                .iter()
                .map(|r| num(&r["reopened"]) + num(&r["resumed"]))
                .sum::<usize>(),
            done + summary.get("prior_records").map_or(0, num)
        );
        gpu::check(&rt["gpu"], rows);
    }
    checkpoint();
    if let Some(index) = index {
        eprintln!(
            "Verified {} parents, reused {reused} unchanged parent audits",
            rows.len()
        );
        index.finish(rows, &reports, &reusable);
        eprintln!(
            "Audit and manifest completed in {:.2}s",
            start.elapsed().as_secs_f64()
        );
    } else {
        println!("{}", json!(reports));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_a_new_proof_can_discharge_the_same_grid() {
        let old = json!({"name":"a","phase":"SAT","pending":4,"sat_pending":4,
            "cuts":32,"unscreened":0,"bypassed":0,"capacity_ids":[1,2],"stats":{"sat":9}});
        let mut row = old.clone();
        row["phase"] = json!("Closed");
        row["pending"] = json!(0);
        row["sat_pending"] = json!(0);
        row["nested_capacity"] = json!(true);
        row["adaptive_capacity"] = json!(true);
        row["capacity_parent"] = json!({"engine":3});
        assert!(proof_only(&old, &row));
        row["capacity_parent"] = json!({"engine":5});
        assert!(proof_only(&old, &row));
        for (key, value) in [
            ("sat_pending", json!(1)),
            ("cuts", json!(33)),
            ("capacity_ids", json!([2])),
            ("stats", json!({"sat":10})),
            ("capacity_parent", Value::Null),
            ("name", json!("b")),
            ("unscreened", json!(1)),
        ] {
            let mut changed = row.clone();
            changed[key] = value;
            assert!(!proof_only(&old, &changed));
        }
    }
    // The reduced fixture retains the inherited grids and original SAT packs.
    // Reconstruct every changed cell before using that grid for a parent proof.
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a paired deferred checkpoint fixture with frozen grids"]
    fn replay_deferred_delta() {
        let before = read("resume/summary.json");
        let after = read("results/summary.json");
        let prev = before["parents"].as_array().unwrap();
        let rows = after["parents"].as_array().unwrap();
        assert_eq!(prev.len(), rows.len());
        let mut roots = BTreeMap::new();
        let mut jobs = vec![];
        for (old, row) in prev.iter().zip(rows) {
            assert_eq!(old["name"], row["name"]);
            if old["phase"] == "Closed" {
                assert_eq!(old, row);
                continue;
            }
            let name = row["name"].as_str().unwrap();
            jobs.push((level7::parent(name, &mut roots, false), old, row));
        }
        let reports = parallel(jobs.len(), |i| {
            let (source, old, row) = &jobs[i];
            let p = source.clone().with_index();
            let name = &p.name;
            let mut map: Vec<u8> =
                serde_json::from_value(read(&format!("frozen/{name}/map.json"))).unwrap();
            let mut records = 0;
            let mut proofs = 0;
            let mut queued = num(&old["sat_pending"]);
            for id in p.index.updated_ids() {
                let r = p.audit_prefix(id);
                let (t, axis) = p.image(id);
                assert_eq!(fingerprint(&t), r.hash);
                assert_eq!(axis, r.axis);
                assert!(matches!(map[id], 8 | 9));
                leaves::verify(&p, &r);
                attempts(&r, None, &mut Counts::default());
                map[id] = status(&r);
                if r.remaining_sat().is_none() {
                    queued = queued.checked_sub(1).unwrap();
                }
                records += 1;
                proofs += r.attempts.iter().map(|a| a.algebra.len()).sum::<usize>();
            }
            assert_eq!(json!(map), read(&format!("results/{name}/map.json")));
            let cuts = map.iter().filter(|&&s| matches!(s, 1..=4 | 6)).count();
            assert_eq!(row["cuts"], cuts);
            if !row["capacity_parent"].is_null() {
                capacity::check_parent(&p, &map, row).expect("missing replay");
                queued = 0;
            }
            assert_eq!(
                row["phase"] == "Closed",
                cuts == map.len() || !row["capacity_parent"].is_null()
            );
            assert_eq!(row["sat_pending"], queued);
            (records, proofs, usize::from(row["phase"] == "Closed"))
        });
        let (records, leaves, closed) = reports
            .into_iter()
            .fold((0, 0, 0), |(r, l, c), (x, y, z)| (r + x, l + y, c + z));
        eprintln!("Verified {} grids, {closed} closures, {records} updated records, {leaves} algebraic leaf results",jobs.len());
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a frozen dev and holdout panel of UNKNOWN tensors"]
    fn frozen_unknowns() {
        let panels = read("panels.json");
        let mut seen = HashSet::new();
        for part in ["dev_unknowns", "holdout_unknowns"] {
            let rows = panels[part].as_array().unwrap();
            for entry in rows {
                let name = entry["parent"].as_str().unwrap();
                assert!(seen.insert(name));
                assert_eq!(entry["cap"], 17);
                let t = TensorF2 {
                    dims: serde_json::from_value(entry["tensor"]["dims"].clone()).unwrap(),
                    bits: serde_json::from_value(entry["tensor"]["bits"].clone()).unwrap(),
                };
                let result = leaves::resolve(&t, || false);
                if matches!(name, "0123456-1417" | "0123456-457") {
                    assert!(matches!(result, None | Some(leaves::Leaf::Model(_))));
                }
                eprintln!("{part} {name} {:?} {result:?}", t.dims);
            }
        }
        assert_eq!(seen.len(), 24);
    }

    use super::*;
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a panel summary and its level-seven parent directories"]
    fn replay_selected_parent_archives() {
        let summary = read("results/summary.json");
        let rows = summary["parents"].as_array().unwrap();
        assert!(!rows.is_empty());
        let mut roots = BTreeMap::new();
        let parents = rows
            .iter()
            .map(|r| {
                Err(level7::parent(
                    r["name"].as_str().unwrap(),
                    &mut roots,
                    false,
                ))
            })
            .collect::<Vec<Result<Value, Parent>>>();
        let reports = parallel(rows.len(), |i| {
            let p = parents[i].as_ref().err().unwrap().clone().with_index();
            parent(&p, &rows[i], false, None, 1)
        });
        replay_blocked(&parents, &reports);
    }

    #[test]
    fn heavy_first_preserves_report_identity_and_ties() {
        for workers in [1, 2, 16] {
            let mut work = [(0, 0), (1, 4), (2, 9), (3, 4)];
            let out = replay_ordered(&mut work, workers, |i| format!("p{i}"));
            assert_eq!(work.map(|p| p.0), [2, 1, 3, 0]);
            assert_eq!(out, ["p0", "p1", "p2", "p3"]);
        }
    }
    #[test]
    fn reject_an_orphan_even_when_the_earlier_waves_match() {
        let first = "wave-00000.json".to_string();
        let other = "wave-00002.json".to_string();
        let expected = BTreeSet::from([first.clone()]);
        verify_inventory(
            expected.clone(),
            [first.clone(), "map.json".into()].into_iter(),
        );
        assert!(std::panic::catch_unwind(|| verify_inventory(
            expected,
            [first, other].into_iter()
        ))
        .is_err());
    }
    #[test]
    fn only_sat_can_precede_a_later_seal() {
        let waves = [json!(["a", "b"]), json!(["c"]), json!(["d"])];
        let mut rows = [
            json!({"name":"a","pending":2,"sat_pending":2,"unscreened":0,"phase":"SAT"}),
            json!({"name":"b","pending":0}),
            json!({"name":"c","pending":0}),
            json!({"name":"d","pending":1,"phase":"Prefixes"}),
        ];
        assert_eq!(
            reusable_rows(&waves, &rows, |i, _, _| assert_eq!(i, 1)),
            [true, true, true, false]
        );
        for (field, invalid) in [
            ("phase", json!("Prefixes")),
            ("sat_pending", json!(1)),
            ("unscreened", json!(1)),
            ("name", json!("b")),
        ] {
            let old = std::mem::replace(&mut rows[0][field], invalid);
            assert!(
                std::panic::catch_unwind(|| reusable_rows(&waves, &rows, |_, _, _| {})).is_err()
            );
            rows[0][field] = old;
        }
    }
    #[test]
    fn exact_record_bytes_are_required() {
        let data = br#"{"attempts":[],"axis":1,"hash":"","id":42,"ms":0,"name":"p"}"#;
        let mut bytes = format!(
            "{{\"data\":{},\"sha\":\"{}\"}}",
            std::str::from_utf8(data).unwrap(),
            digest(data)
        )
        .into_bytes();
        assert_eq!(record(&bytes).id, 42);
        let i = bytes.iter().position(|&x| x == b'4').unwrap();
        bytes[i] = b'5';
        assert!(std::panic::catch_unwind(|| record(&bytes)).is_err());
    }
    #[test]
    fn parallel_order_is_stable() {
        for workers in [1, 3, 16] {
            let v = parallel_limit(65, workers, |i| i * i);
            assert_eq!(v, (0..65).map(|i| i * i).collect::<Vec<_>>());
        }
    }
    #[test]
    fn kernel_covers_exactly_the_active_vectors() {
        for h in 1..64 {
            let actual: BTreeSet<_> = (0..32).map(|id| kernel(h, id)).collect();
            let expected: BTreeSet<_> = (1u32..64)
                .filter(|x| (x & h).count_ones() % 2 == 1)
                .collect();
            assert_eq!(actual, expected);
        }
    }
    #[test]
    fn local_model_must_reconstruct_the_tensor_within_cap() {
        let t = json!({"dims":[1,1,1],"bits":[1]});
        model(&t, &[[1, 1, 1]], 1);
        for (terms, cap) in [
            (vec![[1, 1, 1]], 0),
            (vec![[1, 1, 0]], 1),
            (vec![[1, 1, 1]; 2], 2),
        ] {
            assert!(std::panic::catch_unwind(|| model(&t, &terms, cap)).is_err());
        }
    }
}

#[cfg(all(test, feature = "gpu"))]
mod revisit;
