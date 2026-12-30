//! Exact coverage of one projected SS4 parent. No writes to the original search.
#![allow(dead_code)]
mod display;
use nodus::tensor_f2::{
    centroid,
    reduce::{
        self,
        adaptive::{Decision, ReductionConfig, ReductionTree, Span},
        mixed::Mixed,
    },
    TensorF2, Triple,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use ss4_core::{prior, reduction, tree};
use std::{
    collections::{BTreeMap, HashMap},
    env, fs,
    io::Write,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
const CODE: &str = "0123467";
const PIVOT: usize = 3266;
const TOTAL: usize = 16384;
static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn stop(_: i32) {
    STOP.store(true, Ordering::Relaxed)
}
include!("../shared/common.rs");
struct Run {
    start: Instant,
    fixture: bool,
    config: ReductionConfig,
    phase: String,
    view: display::View,
    emitted: Instant,
    branch_start: u64,
    stats: [Stats; 4],
    map: Vec<u8>,
    active: Vec<(usize, Vec<u8>)>,
    cal: Value,
    seq: usize,
    processed: usize,
    nominal: usize,
}
impl Run {
    fn checkpoint(&self) -> String {
        format!("results/chunk-{:06}.json", self.seq)
    }
    fn emit(&mut self, status: &str) {
        let elapsed = self.start.elapsed().as_millis() as u64;
        let counts = (0..=9)
            .map(|k| self.map.iter().filter(|v| **v == k).count())
            .collect::<Vec<_>>();
        let excluded = counts[1..=4].iter().sum::<usize>() + counts[6];
        let full = self.processed == TOTAL && !self.fixture;
        let summary = json!({"urgent":status!="tick","branch_start":self.branch_start,"phase":self.phase,"elapsed_ms":elapsed,"fixture":self.fixture,"status":status,"stats":self.stats,"calibration":self.cal,"map_counts":counts,"ab_done":self.stats[2].images,"finished":self.processed,"excluded":excluded,"closed":full && excluded==TOTAL,"complete":full,"b_images":self.stats[3].images,"nominal_b":self.nominal,"b_saved":if full{self.nominal.saturating_sub(self.stats[3].images)}else{0},"batches":self.seq,"fail_fast":self.config.fail_fast});
        if status != "tick" && status != "running" {
            save("results/summary.json", &summary);
            save("results/map.json", &self.map);
        }
        self.view.emit(
            &summary,
            &self.map,
            &self.active,
            if status == "tick" { "running" } else { status },
        );
        self.emitted = Instant::now()
    }
    fn begin(&mut self, s: &str) {
        self.phase = s.into();
        self.emit("running")
    }
    fn guard(&mut self) {
        if STOP.load(Ordering::Relaxed)
            || Path::new("STOP").exists()
            || self.start.elapsed().as_secs() >= 599
        {
            self.phase = "Checkpoint saved".into();
            self.emit("interrupted");
            std::process::exit(75)
        }
        if self.emitted.elapsed().as_millis() >= 300 {
            self.emit("tick")
        }
    }
}
include!("../shared/batch.rs");
include!("../shared/decisions.rs");
fn price(extra: u64, resolved: usize, probe_ns: u64, n: usize) -> usize {
    if n > 0
        && resolved > 0
        && (extra as u128) * (n as u128) < (probe_ns as u128) * (resolved as u128)
    {
        16384
    } else {
        4096
    }
}
fn tensor(r: &Value) -> TensorF2 {
    TensorF2 {
        dims: serde_json::from_value(r["dims"].clone()).unwrap(),
        bits: serde_json::from_value(r["bits"].clone()).unwrap(),
    }
}
fn baseline() -> Vec<Value> {
    fs::read_to_string("baseline.jsonl")
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|x| x["arm"] == 1 && x["goal"] == 18)
        .collect()
}
fn root(source: &[Value]) -> Mixed {
    let p = reduction::discover_root(&tree::Problem::new(CODE), 4096).unwrap();
    let (t, cap) = prior::replay(CODE, &p, PIVOT);
    assert_eq!(cap, 20);
    let prep = centroid::prepare(&t, cap, 256);
    assert!(prep.removed.is_empty());
    let ab = Mixed::fixed(&prep.remaining.unwrap().tensor, &[(0, 1), (1, 1)]).unwrap();
    assert_eq!(ab.stages(), [(0, 1, 5), (1, 1, 9)]);
    assert_eq!(ab.branches(), TOTAL);
    let mut seen = std::collections::BTreeSet::new();
    for r in source
        .iter()
        .filter(|r| r["index"] == PIVOT && r["orbit"] == CODE)
    {
        let id = r["child"].as_u64().unwrap() as usize;
        assert!(seen.insert(id));
        assert_eq!(ab.child(id).unwrap(), tensor(r))
    }
    assert_eq!(seen.len(), 256);
    ab
}
fn calibration(run: &mut Run, data: &[Value]) -> (Cache, Cache) {
    run.begin("Calibration · AB");
    let mut input: Vec<_> = data
        .iter()
        .filter(|r| r["reason"] == "nodes")
        .map(tensor)
        .enumerate()
        .collect();
    assert_eq!(input.len(), 951);
    if run.fixture {
        input.truncate(4)
    }
    let mut cache = Cache::default();
    let mut rows = vec![];
    for part in input.chunks(192) {
        rows.extend(run.batch(0, part, 18, &mut cache, json!(null)))
    }
    let mut open = rows
        .iter()
        .filter(|r| r.owner == r.id && r.decision() == Decision::Unresolved)
        .collect::<Vec<_>>();
    open.sort_by_key(|r| digest(&r.id.to_le_bytes()));
    let n = open.len().min(if run.fixture { 1 } else { 16 });
    run.begin("Calibration · extra B");
    run.config.nodes = 4096;
    let mut leaf_cache = Cache::default();
    for r in open.into_iter().take(n) {
        // Historical A+B and B+A images are compact and sorted as A,B,C.
        let t = &input[r.id].1;
        assert!(t.dims[0] == 5 && matches!(t.dims[1], 8 | 9) && t.dims[2] == 14);
        let p = leaf_plan(t, 1, r, run.config);
        let children = (0..p.branches())
            .map(|j| (r.id * 256 + j, p.child(j).unwrap()))
            .collect::<Vec<_>>();
        run.batch(
            1,
            &children,
            17,
            &mut leaf_cache,
            json!({"parent":r.id,"stages":p.stages()}),
        );
    }
    let a = &run.stats[0];
    let b = &run.stats[1];
    let resolved = rows
        .iter()
        .filter(|r| r.id == r.owner && r.nodes > 4096 && r.decision() != Decision::Unresolved)
        .count();
    let limit = price(a.extra_ns, resolved, b.ns, n);
    let policy = json!({"limit":limit,"extra_ns":a.extra_ns,"late_decisions":resolved,"late_cuts":a.dfs_cuts[1]+a.dfs_cuts[2],"prefixes":n,"b_ns":b.ns,"b_trials":b.images,"b_leaf_limit":4096});
    let file = "results/policy.json";
    if Path::new(file).exists() {
        assert_eq!(unseal(file), policy)
    } else {
        sealed(file, &policy)
    }
    run.config.nodes = limit;
    run.cal = policy;
    (cache.reuse(limit), leaf_cache.reuse(4096))
}

// Calibration has a separate ID space. Carry over exact decisions and
// conservative limits without launching the same DFS a second time.
const CAL: usize = 1 << 30;
impl Cache {
    fn reuse(self, limit: usize) -> Self {
        let mut out = Self::default();
        for (mut key, idx) in self.by_key {
            assert!(key.limit >= limit);
            key.limit = limit;
            let mut row = self.values[&idx].clone();
            row.id += CAL;
            row.owner += CAL;
            out.by_key.insert(key, row.id);
            out.values.insert(row.id, row);
        }
        out
    }
}
fn search(run: &mut Run, p: &Mixed, mut cache: Cache, mut leaves: Cache) {
    run.begin("Full AB cover");
    let tree = ReductionTree { config: run.config };
    let mut pending = Vec::new();
    let mut owner = HashMap::new();
    let n = if run.fixture { 32 } else { TOTAL };
    let width = if tree.config.fail_fast { 1 } else { 256 };
    for i in (0..n).step_by(width) {
        let mut axes = vec![];
        let items = (i..(i + width).min(n))
            .map(|j| {
                let (t, order) = p.image(j).expect("A required AB image is missing");
                let axis = order.iter().position(|&a| a == 1).unwrap();
                run.nominal += 1usize << (t.dims[axis] - 1);
                axes.push(axis);
                (j, t)
            })
            .collect::<Vec<_>>();
        let rows = run.batch(2, &items, 18, &mut cache, json!({"axis":axes}));
        for ((id, t), r) in items.into_iter().zip(rows) {
            let axis = axes[id - i];
            run.map[id] = code(&r);
            let halt = tree.stop(&r.decision());
            if r.decision() == Decision::Unresolved {
                let first = *owner.entry((r.owner, axis)).or_insert(id);
                pending.push((id, t, axis, r, first));
            } else {
                run.processed += 1
            }
            if halt {
                return;
            }
        }
    }
    run.config.nodes = 4096;
    run.branch_start = run.start.elapsed().as_millis() as u64;
    run.begin("Conditional B");
    let mut first_branches = true;
    let mut summaries = vec![];
    for (id, t, axis, r, first) in pending {
        run.guard();
        if first != id {
            assert!(matches!(run.map[first], 6 | 8 | 9));
            run.map[id] = run.map[first];
            summaries.push(json!({"parent":id,"alias":first,"state":run.map[id]}));
        } else {
            let plan = leaf_plan(&t, axis, &r, run.config);
            let items = (0..plan.branches())
                .map(|j| (id * 256 + j, plan.child(j).unwrap()))
                .collect::<Vec<_>>();
            let rows = run.batch(
                3,
                &items,
                17,
                &mut leaves,
                json!({"parent":id,"axis":axis,"stages":plan.stages()}),
            );
            let decisions = rows.iter().map(Row::decision).collect::<Vec<_>>();
            let closed =
                reduce::adaptive::aggregate(plan.branches(), &decisions) == Decision::Excluded;
            let models = rows.iter().filter(|r| r.reason == "model").count();
            run.map[id] = if closed {
                6
            } else if models > 0 {
                9
            } else {
                8
            };
            summaries.push(json!({"parent":id,"state":run.map[id],"axis":axis,"stages":plan.stages(),"images":rows.len(),"cuts":rows.iter().filter(|r|r.cut()).count(),"models":models}));
            run.active.push((id, rows.iter().map(code).collect()));
            if run.active.len() > 5 {
                run.active.remove(0);
            }
            if first_branches {
                run.emit("running");
                first_branches = false
            }
        }
        run.processed += 1;
    }
    save("results/subtrees.json", &summaries);
}
fn verify_span() {
    let mut counts = [0usize; 4];
    let mut visited = 0;
    for line in fs::read_to_string("baseline.jsonl").unwrap().lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        let goal = v["goal"].as_u64().unwrap() as usize;
        let idx = 2 * (18 - goal) + v["arm"].as_u64().unwrap() as usize;
        let t = tensor(&v);
        if matches!(reduce::adaptive::span_filter(&t, goal), Span::Excluded(_)) {
            assert_eq!(v["reason"], "excluded");
            counts[idx] += 1
        }
        visited += 1;
    }
    assert_eq!(visited, 30720);
    assert_eq!(counts, [9, 2164, 0, 9635]);
    println!("H replay: {visited} children, {counts:?}");
}
fn main() {
    if env::args().any(|a| a == "--check-span") {
        verify_span();
        return;
    }
    let fixture = env::args().any(|a| a == "--fixture");
    if !fixture {
        assert!(env::var("A2_RUN_ID").is_ok())
    }
    unsafe {
        extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        signal(15, stop);
        signal(2, stop);
    }
    fs::create_dir_all("results").unwrap();
    let mut run = Run {
        start: Instant::now(),
        fixture,
        config: ReductionConfig {
            nodes: 16384,
            fail_fast: env::args().any(|a| a == "--fail-fast"),
        },
        phase: "Validation".into(),
        view: display::View::new(),
        emitted: Instant::now(),
        branch_start: 0,
        stats: Default::default(),
        map: vec![0; TOTAL],
        active: vec![],
        cal: Value::Null,
        seq: 0,
        processed: 0,
        nominal: 0,
    };
    run.emit("running");
    let source = baseline();
    let plan = root(&source);
    let (cache, leaves) = calibration(&mut run, &source);
    search(&mut run, &plan, cache, leaves);
    run.phase = if run.processed == TOTAL {
        "Full map"
    } else if fixture {
        "Preflight"
    } else {
        "Plan blocked"
    }
    .into();
    run.emit("completed");
    println!("{}", read("results/summary.json"));
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_threshold() {
        assert_eq!(price(50, 2, 500, 10), 16384);
        assert_eq!(price(100, 2, 500, 10), 4096);
        assert_eq!(price(0, 0, 500, 10), 4096);
    }
    #[test]
    fn hash_is_not_identity() {
        #[derive(Default)]
        struct Collision;
        impl std::hash::Hasher for Collision {
            fn write(&mut self, _: &[u8]) {}
            fn finish(&self) -> u64 {
                0
            }
        }
        let mut map = HashMap::with_hasher(std::hash::BuildHasherDefault::<Collision>::default());
        let mut t = TensorF2::zero([3, 3, 3]);
        map.insert(Key::new(&t, 18, 4096), 1);
        t.toggle([1, 1, 1]);
        map.insert(Key::new(&t, 18, 4096), 2);
        map.insert(Key::new(&t, 17, 4096), 3);
        map.insert(Key::new(&t, 18, 16384), 4);
        assert_eq!(map.len(), 4);
        assert_eq!(map[&Key::new(&t, 18, 4096)], 2)
    }
}
