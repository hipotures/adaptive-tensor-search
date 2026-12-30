//! Replay projected children only. This program has no parent checkpoint writer.
#![allow(dead_code)]
mod display;
use nodus::tensor_f2::{
    centroid,
    reduce::{self, Deferred, Outcome},
    TensorF2, Triple,
};
use serde_json::{json, Value};
use ss4_core::{prior, reduction, tree};
use std::{collections::BTreeMap, env, fs, io::Write, path::Path, time::Instant};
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
use reduce::mixed;
fn bump(row: &mut Value, key: &str) {
    row[key] = json!(row[key].as_u64().unwrap() + 1)
}
fn main() {
    let fixture = env::args().nth(1).as_deref() == Some("--fixture");
    if !fixture {
        assert!(env::var("A2_RUN_ID").is_ok())
    }
    let start = Instant::now();
    let selected: Vec<Value> = serde_json::from_slice(&fs::read("selected.json").unwrap()).unwrap();
    assert_eq!(selected.len(), 40);
    let baseline: BTreeMap<_, _> = fs::read_to_string("baseline.jsonl")
        .unwrap()
        .lines()
        .map(|l| {
            let r: Value = serde_json::from_str(l).unwrap();
            (
                (
                    r["orbit"].as_str().unwrap().to_string(),
                    r["index"].as_u64().unwrap() as usize,
                    r["child"].as_u64().unwrap() as usize,
                ),
                r,
            )
        })
        .collect();
    assert_eq!(baseline.len(), 15360);
    fs::create_dir("results").unwrap();
    let view = display::View::new();
    let mut rows:Vec<Value>=["A2","Mixed 2","A3","Mixed 3"].into_iter().map(|name|json!({"group":name,"plans":0,"closed":0,"visited":0,"cover":0,"bound":0,"excluded":0,"nodes":0,"light":0,"dims":0,"gap":0,"unavailable":0})).collect();
    let mut log = fs::File::create_new("results/children.jsonl").unwrap();
    let mut reports = vec![];
    let mut roots = BTreeMap::new();
    let mut emitted = Instant::now();
    view.emit(&rows, "Preparing projections", "running");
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
        let t = &prep.remaining.as_ref().unwrap().tensor;
        let plan = reduce::discover(t, cap, &[], Default::default()).unwrap();
        let goal = plan.target(cap).unwrap();
        let s = &v["screen"];
        assert_eq!(s["goal"], goal);
        assert_eq!(s["total"], plan.branches());
        assert_eq!(s["masks"], json!(plan.directions()));
        assert_eq!(s["axis"], plan.axes()[0]);
        let k = cap - goal;
        let clock = Instant::now();
        let alt = mixed::discover(t, cap, k, 4).unwrap();
        let pilot_us = clock.elapsed().as_micros();
        assert_eq!(alt.target(cap), Some(goal));
        let wanted = if fixture { 5 } else { plan.branches() };
        let mut ids = (0..alt.branches())
            .map(|j| mixed::sample_index(alt.branches(), j, i * 71 + 17))
            .filter(|&j| !(0..4).any(|p| j == mixed::sample_index(alt.branches(), p, 0x356b)))
            .take(wanted);
        let draws: Vec<_> = ids.by_ref().collect();
        assert_eq!(draws.len(), wanted);
        for arm in [pos / 2 % 2, 1 - pos / 2 % 2] {
            let seq = 2 * (k - 2) + arm;
            let label = rows[seq]["group"].as_str().unwrap().to_string();
            let full = if arm == 0 {
                plan.branches()
            } else {
                alt.branches()
            };
            let start_plan = Instant::now();
            let mut cuts = 0;
            let mut models = 0;
            let mut seen = 0;
            for chunk in (0..wanted).step_by(128) {
                let records = std::thread::scope(|scope| {
                    let mut tasks = vec![];
                    for thread in 0..if fixture { 2 } else { 12 } {
                        let (plan, alt, draws, base) = (&plan, &alt, &draws, &baseline);
                        tasks.push(scope.spawn(move||{
 let mut out=vec![];
 for j in (chunk+thread..(chunk+128).min(wanted)).step_by(if fixture {2}else{12}){
 let tick=Instant::now();
 let id=if arm==0{j}else{draws[j]};
 let child=if arm==0{Some(plan.child(j))}else{alt.child(id)};
 let mut rec=json!({"orbit":o,"index":i,"arm":arm,"goal":goal,"child":id,"reason":"unavailable","model":null});
 if let Some(x)=child {
 let (why,w)=inspect(&x,goal);
 let low=mixed::small_rank_count(&x,16).unwrap();
 if arm==0{
 let old=&base[&(o.to_string(),i,j)];
 assert_eq!(old["bits"],json!(x.bits));assert_eq!(old["dims"],json!(x.dims));
 assert_eq!(low as u64,old["rank1"].as_u64().unwrap()+old["rank2"].as_u64().unwrap());
 if old["reason"]=="excluded"{assert!(matches!(why,"bound"|"excluded"))}
 rec["before"]=old["reason"].clone();
 }
 rec["low"]=json!(low);rec["reason"]=json!(why);rec["model"]=json!(w);
 rec["dims"]=json!(x.dims);rec["bits"]=json!(x.bits);
 }
 rec["us"]=json!(tick.elapsed().as_micros());out.push(rec)
 }
 out
 }));
                    }
                    tasks
                        .into_iter()
                        .flat_map(|task| task.join().unwrap())
                        .collect::<Vec<_>>()
                });
                for record in records {
                    let why = record["reason"].as_str().unwrap();
                    seen += 1;
                    cuts += matches!(why, "excluded" | "bound") as usize;
                    models += (why == "cover") as usize;
                    bump(&mut rows[seq], why);
                    bump(&mut rows[seq], "visited");
                    writeln!(log, "{record}").unwrap();
                }
                if emitted.elapsed().as_secs() >= 10 {
                    view.emit(&rows, &format!("{} · {}", o, label), "running");
                    emitted = Instant::now()
                }
            }
            assert_eq!(seen, wanted);
            let closed = cuts == full && seen == full;
            if closed {
                bump(&mut rows[seq], "closed")
            }
            bump(&mut rows[seq], "plans");
            reports.push(json!({"orbit":o,"index":i,"arm":arm,"goal":goal,"nominal":full,"visited":seen,"excluded":cuts,"covers":models,"closed":closed,"stages":if arm==1{json!(alt.stages())}else{json!(plan.directions())},"pilot_us":if arm==1{pilot_us}else{0},"wall_us":start_plan.elapsed().as_micros()}));
            log.sync_data().unwrap();
            fs::write(
                "results/plans.json",
                serde_json::to_vec_pretty(&reports).unwrap(),
            )
            .unwrap();
        }
        if pos % 4 == 1 {
            view.emit(&rows, &format!("{} / 40 pairs", pos + 1), "running");
            emitted = Instant::now()
        }
    }
    let summary = json!({"groups":rows,"elapsed_ms":start.elapsed().as_millis(),"fixture":fixture});
    fs::write(
        "results/summary.json",
        serde_json::to_vec_pretty(&summary).unwrap(),
    )
    .unwrap();
    view.emit(&rows, "Finished", "completed");
    println!("{summary}");
}
