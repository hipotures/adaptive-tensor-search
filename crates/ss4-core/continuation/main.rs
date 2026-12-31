//! Stratified mixed projection diagnostic. Parent decisions stay local.
#![allow(dead_code)]
mod a16;
mod audit;
mod cache;
mod capacity;
mod checkpoint;
mod compact;
mod deferred;
#[cfg(feature = "gpu")]
mod device;
mod display;
mod leaves;
#[path = "../level7/grid.rs"]
mod grid;
#[cfg(feature = "gpu")]
#[path = "../level7/run.rs"]
mod level7;
mod scheduler;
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
mod cover;
use cover::*;
use std::collections::VecDeque;
use std::time::Duration;

#[derive(Clone, Default, Serialize, Deserialize)]
struct Counts {
    attempts: usize,
    checked: usize,
    models: usize,
    limits: usize,
    switched: usize,
    by_switch: usize,
    by_sat: usize,
    sat: usize,
    unknown: usize,
    sat_cuts: usize,
    reopened: usize,
    repaired: usize,
    resumed: usize,
    deferred: usize,
    ns: u64,
}
#[derive(Clone)]
struct Parent {
    index: std::sync::Arc<checkpoint::Index>,
    name: String,
    plan: Mixed,
    map: Vec<u8>,
    queue: VecDeque<usize>,
    sat_policy: deferred::Policy,
    sat_queue: std::collections::BTreeSet<usize>,
    stats: Counts,
    old: Option<(usize, Vec<usize>)>,
    before: usize,
    fixture: bool,
    capacity_ids: Vec<usize>,
}
#[derive(Serialize, Deserialize)]
struct Record {
    #[serde(default)]
    engine: u8,
    name: String,
    id: usize,
    axis: usize,
    hash: String,
    attempts: Vec<Attempt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    capacity: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefix_model: Option<capacity::Witness>,
    ms: u64,
}
fn status(rec: &Record) -> u8 {
    if rec.capacity.is_some() || rec.attempts.iter().any(Attempt::closed) {
        6
    } else if rec.prefix_model.is_some()
        || rec.attempts.iter().any(|a| {
            !a.models.is_empty() || a.leaf_models() != 0 || a.sat.iter().any(|s| s.model.is_some())
        })
    {
        9
    } else {
        8
    }
}

impl Parent {
    fn new(p: &Value, root: &reduction::Root, frontier: &[Value], fixture: bool) -> Self {
        let name = p["name"].as_str().unwrap().to_string();
        let c = &p["case"];
        let (t, cap) = prior::replay(
            c["orbit"].as_str().unwrap(),
            root,
            c["pivot"].as_u64().unwrap() as usize,
        );
        assert_eq!(cap, 20);
        let prep = centroid::prepare(&t, cap, 256);
        assert!(prep.removed.is_empty() && prep.bound <= cap);
        let plan = reduce::mixed::discover(&prep.remaining.unwrap().tensor, cap, 2, 4).unwrap();
        assert_eq!(json!(plan.stages()), c["stages"]);
        assert_eq!(plan.branches(), TOTAL);
        let map: Vec<u8> = serde_json::from_value(read(&format!("seed/{name}/map.json"))).unwrap();
        assert_eq!(map.len(), TOTAL);
        let before = map.iter().filter(|x| matches!(x, 1..=4 | 6)).count();
        assert_eq!(p["cuts"], before);
        let mut queue = VecDeque::new();
        let mut old = None;
        let ids = frontier
            .iter()
            .enumerate()
            .filter(|(_, r)| r["parent"] == name)
            .map(|x| x.0)
            .collect::<Vec<_>>();
        let mut fresh = 0;
        for i in 0..TOTAL {
            let j = if plan.stages()[0].0 == 0 {
                i
            } else {
                (i % 512) * 32 + i / 512
            };
            match map[j] {
                1..=4 | 6 => (),
                0 if fixture => (),
                8 => {
                    assert!(old.is_none() && !ids.is_empty());
                    old = Some((j, ids.clone()));
                    queue.push_front(j)
                }
                7 => {
                    if !fixture || fresh < 2 {
                        queue.push_back(j);
                        fresh += 1
                    }
                }
                _ => panic!("unsupported prior state"),
            }
        }
        assert_eq!(ids.is_empty(), old.is_none());
        if !env::args().any(|a| {
            matches!(
                a.as_str(),
                "--validate-only" | "--replay-capacity" | "--audit" | "--finalize"
            )
        }) {
            fs::create_dir_all(format!("results/{name}")).unwrap();
        }
        Self {
            index: checkpoint::Index::load(&Path::new("results").join(&name)).into(),
            name,
            plan,
            map,
            queue,
            sat_policy: deferred::Policy::Inline,
            sat_queue: Default::default(),
            stats: Counts::default(),
            old,
            before,
            fixture,
            capacity_ids: vec![],
        }
    }
    fn image(&self, id: usize) -> (TensorF2, usize) {
        let (t, [_, b]) = self.image_axes(id);
        (t, b)
    }
    fn image_axes(&self, id: usize) -> (TensorF2, [usize; 2]) {
        let j = if self.plan.stages()[0].0 == 0 {
            id
        } else {
            id % 32 * (self.plan.branches() / 32) + id / 32
        };
        let (t, perm) = self.plan.image(j).unwrap();
        (
            t,
            [0, 1].map(|mode| perm.iter().position(|&x| x == mode).unwrap()),
        )
    }
    fn primary(&self, t: &TensorF2, axis: usize) -> Mixed {
        let plan = tree()
            .continuation(t, axis, 18, &Decision::Unresolved)
            .unwrap();
        assert_eq!(plan.target(18), Some(17));
        assert!(plan.branches() <= 256);
        plan
    }
    fn import(&self, refs: &[Value], items: &mut [Option<TensorF2>]) {
        let Some((id, ids)) = &self.old else { return };
        let (t, axis) = self.image(*id);
        let plan = self.primary(&t, axis);
        let chunk = refs[ids[0]]["chunk"].as_u64().unwrap();
        let path = format!("seed/{}/chunk-{chunk:06}.json", self.name);
        let data = unseal(&path);
        let spec = &data["spec"];
        assert_eq!(spec["meta"]["parent"], *id);
        assert_eq!(spec["meta"]["case"], self.name);
        assert_eq!(spec["meta"]["stages"], json!(plan.stages()));
        assert_eq!(spec["goal"], 17);
        assert_eq!(spec["limit"], 4096);
        let keys = spec["keys"].as_array().unwrap();
        assert_eq!(keys.len(), plan.branches());
        let mut hash = Sha256::new();
        let mut unknown = 0;
        for (j, key) in keys.iter().enumerate() {
            let index = id * 256 + j;
            assert_eq!(key[0], index);
            let u = plan.child(j).unwrap();
            hash.update(index.to_le_bytes());
            for n in u.dims {
                hash.update(n.to_le_bytes())
            }
            for w in &u.bits {
                hash.update(w.to_le_bytes())
            }
            if let Some(&k) = ids.iter().find(|&&k| refs[k]["leaf"] == j) {
                assert_eq!(refs[k]["ab"], *id);
                assert_eq!(refs[k]["chunk"], chunk);
                assert_eq!(refs[k]["owner"], key[1]);
                assert_eq!(refs[k]["tensor"], tensor(&u));
                assert!(items[k].replace(u).is_none());
                unknown += 1
            }
        }
        assert_eq!(unknown, ids.len());
        assert_eq!(format!("{:x}", hash.finalize()), spec["input"]);
    }
    fn compute(
        &self,
        id: usize,
        frontier: &[Row],
        deadline: Instant,
        leaves: &cache::Leaves,
    ) -> (Record, bool) {
        let clock = Instant::now();
        let (t, axes) = self.image_axes(id);
        let axis = axes[1];
        let hash = fingerprint(&t);
        let inherited = self.map[id] == 8;
        let existing = self.has_prefix(id);
        let mut rec: Record = if existing {
            let r = self.prefix(id);
            assert_eq!((&r.name, r.id, &r.hash), (&self.name, id, &hash));
            a16::check_axis(self, &t, axes, &r);
            if r.capacity.is_some() {
                assert_eq!(r.capacity, capacity::replay_prefix(&t, r.axis, &r).0);
            }
            if let Some(w) = &r.prefix_model {
                w.check(&t);
                assert_eq!(status(&r), 9);
            }
            r
        } else {
            if let Some((a, capacity)) = leaves.short_cover(self, id, &t, axes[0], deadline) {
                return (
                    Record {
                        engine: 1,
                        name: self.name.clone(),
                        id,
                        axis: axes[0],
                        hash,
                        attempts: vec![a],
                        capacity,
                        prefix_model: None,
                        ms: clock.elapsed().as_millis() as u64,
                    },
                    true,
                );
            }
            let primary = leaves.primary(self, id, &t, axis);
            let warm = if inherited {
                let (prior, ids) = self.old.as_ref().unwrap();
                assert_eq!(id, *prior);
                Some(ids.iter().map(|&k| frontier[k].clone()).collect())
            } else {
                None
            };
            let mut cache = PrefixCache::new(&primary, 17, leaves);
            let first = attempt(&primary, 17, warm, &mut cache);
            let mut plans = vec![primary];
            let mut attempts = vec![first];
            let mut capacity = None;
            if !attempts[0].closed() {
                capacity = capacity::prefix(&t, axis, &attempts, false);
            }
            if capacity.is_none() && !attempts[0].closed() {
                for next in alternatives(&t, axis, plans[0].stages()[0].1, 17) {
                    let a = attempt(&next, 17, None, &mut cache);
                    plans.push(next);
                    attempts.push(a);
                    if attempts.last().unwrap().closed() {
                        break;
                    }
                    capacity = capacity::prefix(&t, axis, &attempts, false);
                    if capacity.is_some() {
                        break;
                    }
                }
            }
            let mut prefix_model = None;
            if capacity.is_none() && !attempts.iter().any(Attempt::closed) {
                (capacity, prefix_model) = capacity::stronger(&t, &attempts);
            }
            if self.sat_policy == deferred::Policy::Inline
                && capacity.is_none()
                && prefix_model.is_none()
                && !attempts.iter().any(Attempt::closed)
            {
                if let Some(j) = best(&attempts) {
                    solve_remaining(&plans[j], &mut attempts[j], 17, deadline)
                }
            }
            Record {
                engine: 1,
                name: self.name.clone(),
                id,
                axis,
                hash,
                attempts,
                capacity,
                prefix_model,
                ms: clock.elapsed().as_millis() as u64,
            }
        };
        let upgraded = self.sat_policy == deferred::Policy::Deferred
            && Instant::now() < deadline
            && !scheduler::stopping()
            && capacity::before_sat(&t, &mut rec);
        (rec, !existing || upgraded)
    }
    fn accept(&mut self, rec: &Record, ns: u64) {
        let id = rec.id;
        let pos = self
            .queue
            .iter()
            .position(|&x| x == id)
            .expect("duplicate prefix");
        self.queue.remove(pos);
        let inherited = self.map[id] == 8;
        let state = status(rec);
        if rec.capacity.is_some() {
            self.capacity_ids.push(id);
        }
        if self.sat_policy == deferred::Policy::Deferred && rec.remaining_sat().is_some() {
            assert!(self.sat_queue.insert(id));
        }
        self.map[id] = state;
        let c = &mut self.stats;
        if inherited {
            c.reopened += 1;
            c.repaired += (state == 6) as usize
        } else {
            c.resumed += 1
        }
        c.deferred += (state != 6) as usize;
        c.switched += (rec.attempts.len() > 1) as usize;
        for (i, a) in rec.attempts.iter().enumerate() {
            c.attempts += 1;
            c.checked += a.checks.len();
            c.models += a.models.len()
                + a.leaf_models()
                + a.sat.iter().filter(|s| s.model.is_some()).count();
            c.limits += a.outstanding.len();
            c.by_switch += (i > 0 && a.closed()) as usize;
            c.by_sat += (!a.sat.is_empty() && a.closed()) as usize;
            c.sat += a.sat.len();
            c.unknown += a
                .sat
                .iter()
                .filter(|s| !s.excluded() && s.model.is_none())
                .count();
            c.sat_cuts += a.sat.iter().filter(|s| s.excluded()).count();
        }
        c.ns += ns;
    }
    fn summary(&self, finished: bool) -> Value {
        let cuts = self.map.iter().filter(|x| matches!(x, 1..=4 | 6)).count();
        let nested = if finished {
            capacity::parent(&self.plan, &self.map)
        } else {
            None
        };
        let phase = if cuts == self.plan.branches() || nested.is_some() {
            "Closed"
        } else if self.queue.is_empty() {
            "Open"
        } else if self.stats.reopened == 0 && self.old.is_some() {
            "Recovery"
        } else {
            "Continuing"
        };
        json!({"name":self.name,"phase":phase,"before":self.before,"cuts":cuts,"pending":self.queue.len(),"stats":self.stats,
               "capacity_ids":self.capacity_ids,"capacity_parent":nested,"nested_capacity":true})
    }
}
fn emit(
    all: &[Parent],
    start: Instant,
    status: &str,
    urgent: bool,
    view: &mut display::View,
    front: &[Row],
    phase: &str,
    runtime: &scheduler::Runtime,
) {
    let rows = all
        .iter()
        .map(|p| p.summary(status != "running"))
        .collect::<Vec<_>>();
    let summary = json!({"runtime":runtime,"status":status,"phase":phase,"urgent":urgent,"fixture":all[0].fixture,"elapsed_ms":start.elapsed().as_millis() as u64,"parents":rows,
        "dfs_cuts":front.iter().filter(|r|r.cut()).count(),"dfs_models":front.iter().filter(|r|r.model.is_some()).count(),"dfs_total":front.len()});
    if status != "running" {
        for r in all {
            save(&format!("results/{}/map.json", r.name), &r.map)
        }
        save("results/summary.json", &summary)
    }
    let mut bins = vec![0u16; 32 * all.len()];
    for (j, r) in all.iter().enumerate() {
        for (i, &state) in r.map.iter().enumerate() {
            if state >= 7 {
                bins[j * 32 + i % 32] += 1
            }
        }
    }
    view.emit(&summary, &bins, &[], status)
}
fn main() {
    let start = Instant::now();
    let fixture = env::args().any(|x| x == "--fixture");
    let replay = env::args().any(|x| x == "--replay-capacity");
    let audit = env::args().any(|a| matches!(a.as_str(), "--audit" | "--finalize" | "--manifest"));
    assert!(
        audit
            || fixture
            || replay
            || env::args().any(|a| a == "--validate-only")
            || env::var("A2_RUN_ID").is_ok()
    );
    unsafe {
        extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        signal(15, stop);
        signal(2, stop);
    }
    if audit {
        return audit::run(fixture);
    }
    #[cfg(feature = "gpu")]
    if Path::new("level7.json").exists() {
        level7::run(start, fixture, replay);
        return;
    }
    let deadline = start + Duration::from_secs(587);
    let source = read("seed/summary.json");
    assert_eq!(source["fixture"], fixture);
    let input = read("frontier.json");
    let refs = input["frontier"].as_array().unwrap();
    if !fixture {
        assert_eq!(refs.len(), 26)
    }
    let mut roots = BTreeMap::new();
    let mut all = source["parents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let o = p["case"]["orbit"].as_str().unwrap();
            let root = roots
                .entry(o)
                .or_insert_with(|| reduction::discover_root(&tree::Problem::new(o), 4096).unwrap());
            Parent::new(p, root, refs, fixture)
        })
        .collect::<Vec<_>>();
    assert_eq!(all.len(), 9);
    if replay {
        capacity::replay(&all);
        return;
    }
    let mut items = vec![None; refs.len()];
    for p in &all {
        p.import(refs, &mut items)
    }
    let work = items
        .into_iter()
        .enumerate()
        .map(|(i, x)| (i, x.unwrap()))
        .collect::<Vec<_>>();
    if env::args().any(|a| a == "--validate-only") {
        println!("Validated {} saved leaves", work.len());
        return;
    }
    let mut view = display::View::new();
    let mut runtime = scheduler::Runtime::default();
    emit(
        &all,
        start,
        "running",
        true,
        &mut view,
        &[],
        "Deep DFS",
        &runtime,
    );
    let path = "results/deep.json";
    let mut front: Vec<Row> = if Path::new(path).exists() {
        let x = unseal(path);
        assert_eq!(x["seed"], digest(&fs::read("frontier.json").unwrap()));
        serde_json::from_value(x["checks"].clone()).unwrap()
    } else {
        let rows = evaluate(&work, 17);
        runtime.clock.file(path,checkpoint::encode(&json!({"seed":digest(&fs::read("frontier.json").unwrap()),"limit":NODES,"checks":rows})));
        rows
    };
    assert_eq!(front.len(), work.len());
    for (i, r) in front.iter_mut().enumerate() {
        assert_eq!(r.id, i);
        if let Some(w) = &r.model {
            assert!(w.len() <= 17 && work[i].1.verified(w))
        }
        r.id = refs[i]["leaf"].as_u64().unwrap() as usize;
    }
    scheduler::run(&mut all, &front, start, deadline, &mut runtime, &mut view);
}
