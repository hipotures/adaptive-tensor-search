//! Stratified mixed projection diagnostic. Parent decisions stay local.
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
const TOTAL: usize = 16384;
static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn stop(_: i32) {
    STOP.store(true, Ordering::Relaxed)
}
include!("../shared/common.rs");
include!("../shared/batch.rs");
include!("../shared/decisions.rs");

#[derive(Deserialize, Serialize)]
struct Case {
    orbit: String,
    pivot: usize,
    open: usize,
    band: String,
    stages: Vec<(usize, u32, usize)>,
}
struct Branch {
    id: usize,
    axis: usize,
    t: TensorF2,
    r: Row,
    first: usize,
}
struct Run {
    case: Case,
    plan: Mixed,
    name: String,
    config: ReductionConfig,
    seq: usize,
    stats: [Stats; 2],
    map: Vec<u8>,
    pending: std::collections::VecDeque<Branch>,
    owners: HashMap<(usize, usize), usize>,
    cache: Cache,
    leaves: Cache,
    n: usize,
    reason: &'static str,
    ns: u64,
    branches: usize,
    aliases: usize,
    fixture: bool,
    order: Vec<usize>,
}

fn offset(id: usize, ba: bool) -> usize {
    if ba {
        id / 512 + 32 * (id % 512)
    } else {
        id
    }
}
impl Run {
    fn checkpoint(&self) -> String {
        format!("results/{}/chunk-{:06}.json", self.name, self.seq)
    }
    // The scheduler checks the stop condition before dispatching every batch.
    fn guard(&mut self) {}
    fn new(case: Case, root: &reduction::Root, base: &[Value], fixture: bool) -> Self {
        let (t, cap) = prior::replay(&case.orbit, root, case.pivot);
        assert_eq!(cap, 20);
        let prep = centroid::prepare(&t, cap, 256);
        assert!(prep.removed.is_empty() && prep.bound <= cap);
        let t = prep.remaining.unwrap().tensor;
        let plan = reduce::mixed::discover(&t, cap, 2, 4).unwrap();
        assert_eq!(plan.stages(), case.stages);
        assert_eq!(plan.branches(), TOTAL);
        assert_eq!(plan.target(cap), Some(18));
        assert!(matches!(
            plan.stages(),
            [(0, _, 5), (1, _, 9)] | [(1, _, 9), (0, _, 5)]
        ));
        let mut sample = std::collections::BTreeSet::new();
        let mut open = 0;
        for r in base
            .iter()
            .filter(|r| r["index"] == case.pivot && r["orbit"] == case.orbit)
        {
            let j = r["child"].as_u64().unwrap() as usize;
            assert!(sample.insert(j));
            let x = plan.child(j).unwrap();
            assert_eq!(json!(x.dims), r["dims"]);
            assert_eq!(json!(x.bits), r["bits"]);
            open += (r["reason"] == "nodes") as usize;
        }
        assert_eq!((sample.len(), open), (256, case.open));
        let order = if fixture {
            sample.into_iter().take(32).collect()
        } else {
            (0..TOTAL).collect()
        };
        let name = format!("{}-{}", case.orbit, case.pivot);
        fs::create_dir_all(format!("results/{name}")).unwrap();
        Self {
            case,
            plan,
            name,
            config: ReductionConfig {
                fail_fast: true,
                nodes: 16384,
            },
            seq: 0,
            stats: Default::default(),
            map: vec![0; TOTAL],
            pending: Default::default(),
            owners: Default::default(),
            cache: Default::default(),
            leaves: Default::default(),
            n: 0,
            reason: "AB",
            ns: 0,
            branches: 0,
            aliases: 0,
            fixture,
            order,
        }
    }
    fn finish(&mut self, reason: &'static str) {
        self.reason = reason;
        self.cache = Cache::default();
        self.leaves = Cache::default();
        self.pending.clear();
    }
    fn prefix(&mut self) {
        let end = (self.n + 256).min(self.order.len());
        let mut axes = vec![];
        let items: Vec<_> = self.order[self.n..end]
            .iter()
            .map(|&i| {
                let (t, perm) = self.plan.image(i).unwrap();
                let axis = perm.iter().position(|&a| a == 1).unwrap();
                axes.push(axis);
                (offset(i, self.case.stages[0].0 == 1), t)
            })
            .collect();
        let mut cache = std::mem::take(&mut self.cache);
        let rows = self.batch(
            0,
            &items,
            18,
            &mut cache,
            json!({"axis":axes,"case":self.name}),
        );
        self.cache = cache;
        self.n = end;
        let tree = ReductionTree {
            config: self.config,
        };
        let blocked = rows.iter().any(|r| tree.stop(&r.decision()));
        for (((id, t), axis), r) in items.into_iter().zip(axes).zip(rows) {
            assert_eq!(self.map[id], 0);
            self.map[id] = code(&r);
            if r.decision() == Decision::Unresolved {
                let first = *self.owners.entry((r.owner, axis)).or_insert(id);
                self.pending.push_back(Branch {
                    id,
                    axis,
                    t,
                    r,
                    first,
                })
            }
        }
        // Never dispatch more work for a blocked plan. Already issued parallel checks are recorded.
        if blocked {
            self.finish("AB model")
        } else if self.n == self.order.len() {
            self.config.nodes = 4096;
            self.cache = Cache::default();
            self.reason = "B";
            self.check_complete();
        }
    }
    fn check_complete(&mut self) {
        if self.pending.is_empty() {
            if self.fixture {
                self.finish("Fixture");
                return;
            }
            assert_eq!(self.n, TOTAL);
            assert!(self.map.iter().all(|x| matches!(x, 1..=4 | 6)));
            self.finish("Closed")
        }
    }
    fn branch(&mut self) {
        let Branch {
            id,
            axis,
            t,
            r,
            first,
        } = self.pending.pop_front().unwrap();
        assert_eq!(self.map[id], 7);
        if first != id {
            assert_eq!(self.map[first], 6);
            self.map[id] = 6;
            self.aliases += 1;
        } else {
            let plan = leaf_plan(&t, axis, &r, self.config);
            let items: Vec<_> = (0..plan.branches())
                .map(|j| (id * 256 + j, plan.child(j).unwrap()))
                .collect();
            let mut leaves = std::mem::take(&mut self.leaves);
            let rows = self.batch(
                1,
                &items,
                17,
                &mut leaves,
                json!({"case":self.name,"parent":id,"axis":axis,"stages":plan.stages()}),
            );
            self.leaves = leaves;
            self.branches += 1;
            let states = rows.iter().map(Row::decision).collect::<Vec<_>>();
            if reduce::adaptive::aggregate(plan.branches(), &states) != Decision::Excluded {
                let model = rows.iter().any(|x| x.model.is_some());
                self.map[id] = if model { 9 } else { 8 };
                self.finish(if model { "B model" } else { "B limit" });
                return;
            }
            self.map[id] = 6;
        }
        self.check_complete()
    }
    fn summary(&self) -> Value {
        let mut counts = [0usize; 10];
        for &x in &self.map {
            counts[x as usize] += 1
        }
        let cuts = counts[1..=4].iter().sum::<usize>() + counts[6];
        assert_eq!(self.reason == "Closed", cuts == TOTAL);
        json!({"case":self.case,"name":self.name,"phase":self.reason,"ab":self.n,"b":self.stats[1].images,"cuts":cuts,"counts":counts,"batches":self.seq,"ms":self.ns/1000000,"branches":self.branches,"aliases":self.aliases,"stats":self.stats})
    }
}
fn emit(all: &[Run], start: Instant, status: &str, urgent: bool, view: &mut display::View) {
    let rows = all.iter().map(Run::summary).collect::<Vec<_>>();
    let summary = json!({"status":status,"urgent":urgent,"fixture":all[0].fixture,"elapsed_ms":start.elapsed().as_millis() as u64,"parents":rows});
    if status != "running" {
        for r in all {
            save(&format!("results/{}/map.json", r.name), &r.map)
        }
        save("results/summary.json", &summary)
    }
    let mut bins = vec![0u16; 32 * all.len()];
    for (j, r) in all.iter().enumerate() {
        for (i, &state) in r.map.iter().enumerate() {
            if state >= 6 {
                bins[j * 32 + i % 32] += 1
            }
        }
    }
    view.emit(&summary, &bins, &[], status)
}
fn main() {
    let start = Instant::now();
    let fixture = env::args().any(|x| x == "--fixture");
    assert!(fixture || env::var("A2_RUN_ID").is_ok());
    unsafe {
        extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        signal(15, stop);
        signal(2, stop);
    }
    let cases: Vec<Case> = serde_json::from_value(read("sample.json")).unwrap();
    assert_eq!(cases.len(), 9);
    assert_eq!(unseal("policy.json")["limit"], 16384);
    let base: Vec<Value> = fs::read_to_string("baseline.jsonl")
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .filter(|r| r["goal"] == 18 && r["arm"] == 1)
        .collect();
    let mut roots = BTreeMap::new();
    let mut runs = cases
        .into_iter()
        .map(|case| {
            let root = roots.entry(case.orbit.clone()).or_insert_with(|| {
                reduction::discover_root(&tree::Problem::new(&case.orbit), 4096).unwrap()
            });
            Run::new(case, root, &base, fixture)
        })
        .collect::<Vec<_>>();
    assert_eq!(roots.len(), 3);
    let mut view = display::View::new();
    emit(&runs, start, "running", true, &mut view);
    let mut last = Instant::now();
    let mut prev = "AB";
    loop {
        let phase = if runs.iter().any(|r| r.reason == "AB") {
            "AB"
        } else {
            "B"
        };
        if !runs.iter().any(|r| r.reason == phase) {
            break;
        }
        if phase != prev {
            emit(&runs, start, "running", true, &mut view);
            prev = phase;
        }
        for k in 0..runs.len() {
            for _ in 0..if phase == "AB" { 1 } else { 32 } {
                if runs[k].reason != phase {
                    break;
                }
                let stopped = STOP.load(Ordering::Relaxed) || Path::new("STOP").exists();
                if stopped || start.elapsed().as_secs() >= 590 {
                    emit(
                        &runs,
                        start,
                        if stopped { "interrupted" } else { "completed" },
                        true,
                        &mut view,
                    );
                    if stopped {
                        std::process::exit(75)
                    }
                    return;
                }
                let clock = Instant::now();
                if phase == "AB" {
                    runs[k].prefix()
                } else {
                    runs[k].branch()
                }
                runs[k].ns += clock.elapsed().as_nanos() as u64;
                if last.elapsed().as_millis() >= 300 {
                    emit(&runs, start, "running", false, &mut view);
                    last = Instant::now();
                }
            }
        }
    }
    emit(&runs, start, "completed", true, &mut view);
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_orders_cover_the_grid() {
        for ba in [true, false] {
            let mut seen = vec![false; TOTAL];
            for id in 0..TOTAL {
                let p = offset(id, ba);
                assert!(!seen[p]);
                seen[p] = true;
                assert_eq!(
                    (p % 32, p / 32),
                    if ba {
                        (id / 512, id % 512)
                    } else {
                        (id % 32, id / 32)
                    }
                );
            }
        }
    }
}
