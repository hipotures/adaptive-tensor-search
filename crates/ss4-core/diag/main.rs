//! Replay projected children only. This program has no parent checkpoint writer.
#![allow(dead_code)]
mod display;
use nodus::tensor_f2::{
    centroid,
    reduce::{self, Deferred, Outcome},
    Answer, Encoding, TensorF2, Triple,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use ss4_core::{prior, reduction, tree};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::Write,
    path::Path,
    time::Instant,
};
fn key(o: &str, i: usize, j: usize) -> [u8; 32] {
    Sha256::digest(format!("v103-probe-v1/{o}/{i}/{j}")).into()
}
fn sample(data: &[Value]) -> Vec<&Value> {
    let mut out = vec![];
    for goal in [18, 17] {
        let mut by_orbit = BTreeMap::new();
        for v in data.iter().filter(|v| {
            v["screen"]["parent_bound"].as_u64().unwrap_or(0) > 0 && v["screen"]["goal"] == goal
        }) {
            let o = v["orbit"].as_str().unwrap();
            by_orbit.entry(o).or_insert_with(Vec::new).push(v);
        }
        assert_eq!(by_orbit.len(), 3);
        for (o, rows) in by_orbit.iter_mut() {
            rows.sort_by_key(|r| key(o, r["index"].as_u64().unwrap() as usize, goal));
        }
        for i in 0..20 {
            out.push(by_orbit.values().nth((i + goal) % 3).unwrap()[i / 3])
        }
    }
    (0..20).flat_map(|i| [out[i], out[20 + i]]).collect()
}
fn inspect(t: &TensorF2, goal: usize) -> (&'static str, Option<Vec<Triple>>) {
    let p = centroid::prepare(t, goal, 256);
    if p.bound > goal {
        return ("bound", None);
    }
    let model = if let Some(b) = &p.remaining {
        match reduce::diagnose(&b.tensor, goal - p.removed.len(), 4096) {
            Outcome::Excluded => return ("excluded", None),
            Outcome::Deferred(reason) => {
                return (
                    match reason {
                        Deferred::Nodes => "nodes",
                        Deferred::LightLabels => "light",
                        Deferred::Dimensions => "dims",
                        Deferred::Deficit => "gap",
                    },
                    None,
                )
            }
            Outcome::Cover(w) => w,
        }
    } else {
        vec![]
    };
    let w = p.restore(t, &model);
    assert!(w.len() <= goal && t.verified(&w));
    ("cover", Some(w))
}
#[derive(Clone)]
struct Probe {
    o: String,
    i: usize,
    j: usize,
    t: TensorF2,
    goal: usize,
    why: String,
}
fn select(pool: &[Probe], goal: usize) -> Vec<&Probe> {
    // Include both verifiable positives and deferrals when possible. Spread
    // checks across orbits and parents. Never use SAT results to select a case.
    let mut picks = Vec::new();
    let mut parents = BTreeSet::new();
    let mut orbits = BTreeMap::new();
    let mut reasons = BTreeMap::new();
    for _ in 0..5 {
        let Some(p) = pool
            .iter()
            .filter(|x| x.goal == goal && !parents.contains(&(&x.o, x.i)))
            .min_by_key(|x| {
                (
                    reasons.get(&x.why).copied().unwrap_or(0),
                    orbits.get(&x.o).copied().unwrap_or(0),
                    key(&x.o, x.i, x.j),
                )
            })
        else {
            break;
        };
        picks.push(p);
        parents.insert((&p.o, p.i));
        *orbits.entry(&p.o).or_insert(0) += 1;
        *reasons.entry(&p.why).or_insert(0) += 1;
    }
    picks
}
fn probe(p: &Probe, ms: u64) -> Value {
    let start = Instant::now();
    let mut w = None;
    let mut review = false;
    let mut primary = "unknown";
    let mut result = "unknown";
    match p
        .t
        .complete_ordered(p.goal, ms, 16, &[], Encoding::NativeXor)
    {
        Answer::Verified(v) => {
            primary = "sat";
            result = "sat";
            w = Some(v)
        }
        Answer::Unknown => {}
        Answer::Unsat => {
            primary = "unsat";
            assert_ne!(p.why, "cover", "UNSAT contradicts a checked child cover");
            review = true;
            match p
                .t
                .complete_ordered(p.goal, ms.min(3000), 2, &[], Encoding::ChainCnf)
            {
                Answer::Unsat => result = "double_unsat",
                Answer::Unknown => result = "unconfirmed",
                Answer::Verified(_) => panic!("conflicting encodings"),
            }
        }
    }
    if let Some(v) = &w {
        assert!(v.len() <= p.goal && p.t.verified(v))
    }
    json!({"orbit":p.o,"index":p.i,"child":p.j,"goal":p.goal,"reason":p.why,"primary":primary,"review":review,"result":result,"ms":start.elapsed().as_millis(),"model":w,"bits":p.t.bits,"dims":p.t.dims})
}
fn bump(v: &mut Value, k: &str) {
    v[k] = json!(v[k].as_u64().unwrap() + 1)
}
fn main() {
    let fixture = env::args().nth(1).as_deref() == Some("--fixture");
    if !fixture {
        assert!(env::var("A2_RUN_ID").is_ok())
    }
    let start = Instant::now();
    let data: Vec<Value> = serde_json::from_slice(&fs::read("reductions.json").unwrap()).unwrap();
    let selected = sample(&data);
    fs::create_dir("results").unwrap();
    fs::write(
        "results/selected.json",
        serde_json::to_vec_pretty(&selected).unwrap(),
    )
    .unwrap();
    let view = display::View::new();
    let mut rows:Vec<Value>=[18,17].iter().map(|g|json!({"group":format!("k={} · target {}",20-g,g),"plans":0,"visited":0,"cover":0,"bound":0,"excluded":0,"nodes":0,"light":0,"dims":0,"gap":0})).collect();
    let mut log = fs::File::create_new("results/children.jsonl").unwrap();
    let mut checks = fs::File::create_new("results/sat.jsonl").unwrap();
    let mut pool = vec![];
    let mut sat = vec![];
    let mut last = Instant::now();
    view.emit(&rows, &sat, "Replaying plans", "running");
    let mut roots = BTreeMap::new();
    for (pos, v) in selected
        .iter()
        .take(if fixture { 2 } else { 40 })
        .enumerate()
    {
        let o = v["orbit"].as_str().unwrap();
        let i = v["index"].as_u64().unwrap() as usize;
        let root = roots
            .entry(o)
            .or_insert_with(|| reduction::discover_root(&tree::Problem::new(o), 4096).unwrap());
        let (t, cap) = prior::replay(o, root, i);
        let prep = centroid::prepare(&t, cap, 256);
        assert!(prep.removed.is_empty() && prep.bound <= cap);
        let plan = reduce::discover(
            &prep.remaining.as_ref().unwrap().tensor,
            cap,
            &[],
            Default::default(),
        )
        .unwrap();
        let goal = plan.target(cap).unwrap();
        let s = &v["screen"];
        assert_eq!(s["goal"], goal);
        assert_eq!(s["total"], plan.branches());
        assert_eq!(s["masks"], json!(plan.directions()));
        assert_eq!(s["axis"], plan.axes()[0]);
        assert_eq!(s["span"], plan.span());
        // The archived screen stopped on five undecided children. A stronger
        // reducer may now exclude a child or reconstruct a verified cover.
        assert_eq!(s["checked"], 5);
        assert_eq!(s["algebraic_cuts"], 0);
        assert_eq!(s["outcome"], "limit");
        assert_eq!(s["sat"], json!([]));
        for j in 0..if fixture { 5 } else { plan.branches() } {
            let tick = Instant::now();
            let x = plan.child(j);
            let (why, w) = inspect(&x, goal);
            let [r1, r2] = small_ranks(&x);
            let r = &mut rows[pos % 2];
            bump(r, why);
            bump(r, "visited");
            writeln!(log,"{}",json!({"orbit":o,"index":i,"goal":goal,"child":j,"reason":why,"rank1":r1,"rank2":r2,"dims":x.dims,"bits":x.bits,"model":w,"us":tick.elapsed().as_micros()})).unwrap();
            if !matches!(why, "bound" | "excluded") {
                pool.push(Probe {
                    o: o.into(),
                    i,
                    j,
                    t: x,
                    goal,
                    why: why.into(),
                })
            }
            if last.elapsed().as_secs() >= 12 {
                view.emit(&rows, &sat, "Replaying plans", "running");
                last = Instant::now()
            }
        }
        log.sync_data().unwrap();
        if !fixture {
            bump(&mut rows[pos % 2], "plans")
        }
    }
    if !fixture {
        assert_eq!(rows[0]["visited"], 5120);
        assert_eq!(rows[1]["visited"], 10240)
    }
    let a = select(&pool, 18);
    let b = select(&pool, 17);
    let picks: Vec<_> = (0..5)
        .flat_map(|i| [a.get(i), b.get(i)])
        .flatten()
        .collect();
    assert_eq!(picks.len(), if fixture { 2 } else { 10 });
    for (n, p) in picks.iter().enumerate() {
        view.emit(
            &rows,
            &sat,
            &format!("Nodus · {}/{}", n + 1, picks.len()),
            "running",
        );
        let ms = if fixture {
            5
        } else {
            12000.min(
                295000u64.saturating_sub(start.elapsed().as_millis() as u64)
                    / (picks.len() - n) as u64,
            )
        };
        assert!(ms > 0);
        let mut answer = probe(p, ms);
        answer["budget_ms"] = json!(ms);
        writeln!(checks, "{answer}").unwrap();
        checks.sync_data().unwrap();
        sat.push(answer);
    }
    let summary = json!({"groups":rows,"checks":sat,"elapsed_ms":start.elapsed().as_millis(),"fixture":fixture});
    fs::write(
        "results/summary.json",
        serde_json::to_vec_pretty(&summary).unwrap(),
    )
    .unwrap();
    view.emit(&rows, &sat, "Finished", "completed");
    println!(
        "{}",
        json!({"groups":rows,"elapsed_ms":start.elapsed().as_millis()})
    );
}

// Count each nonzero matrix once in the actual 14-dimensional slice space.
// Use Gray order and stop row reduction after two independent rows.
fn small_ranks(t: &TensorF2) -> [usize; 2] {
    let [a, b, c] = t.dims;
    assert!(a <= 4 && b <= 16 && c == 14);
    let mut slices = [[0u16; 4]; 14];
    for (k, s) in slices.iter_mut().enumerate() {
        for (i, &v) in t.bits.iter().enumerate() {
            s[i / b] |= (((v >> k) & 1) as u16) << (i % b);
        }
    }
    let mut rows = [0u16; 4];
    let mut counts = [0; 2];
    'matrix: for j in 1usize..(1 << c) {
        let delta = slices[j.trailing_zeros() as usize];
        for i in 0..4 {
            rows[i] ^= delta[i]
        }
        let (mut x, mut y) = (0, 0);
        for v in rows {
            if v == 0 || v == x || v == y || v == x ^ y {
                continue;
            }
            if x == 0 {
                x = v
            } else if y == 0 {
                y = v
            } else {
                continue 'matrix;
            }
        }
        assert_ne!(x, 0, "dependent slice basis");
        counts[(y != 0) as usize] += 1;
    }
    counts
}
