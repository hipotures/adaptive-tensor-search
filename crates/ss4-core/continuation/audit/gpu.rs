//! Check the unprojected CUDA evidence separately from parent exclusions.
use super::*;
use std::io::BufRead;
// Multiply symmetric basis matrices in upper-triangular coordinate order.
fn product() -> Value {
    let basis: Vec<_> = (0..4).flat_map(|i| (i..4).map(move |j| (i, j))).collect();
    let mut bits = vec![];
    for &x in &basis {
        for &y in &basis {
            let mut z = 0u32;
            for i in 0..4 {
                for j in 0..4 {
                    for k in 0..4 {
                        if x == (i.min(k), i.max(k)) && y == (k.min(j), k.max(j)) {
                            z ^= 1 << (4 * i + j);
                        }
                    }
                }
            }
            bits.push(z);
        }
    }
    json!({"dims":[10,10,16],"bits":bits})
}

#[test]
fn product_matches_ss4_coordinates() {
    assert_eq!(product(), tensor(&TensorF2::symmetric(4)));
}

fn lines(name: &str) -> impl Iterator<Item = Value> {
    std::io::BufReader::new(fs::File::open(format!("results/{name}.jsonl")).unwrap())
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
}
pub(super) fn check(rt: &Value, rows: &[Value]) {
    if rt.is_null() {
        return;
    }
    let names: HashSet<_> = rows.iter().map(|r| r["name"].as_str().unwrap()).collect();
    let mut seeds = HashMap::new();
    let mut seen = HashSet::new();
    for mut b in lines("starts") {
        checkpoint();
        for start in b["starts"].as_array().unwrap() {
            assert!(seen.insert(digest(&serde_json::to_vec(start).unwrap())));
        }
        assert!(seeds
            .insert(
                b["seed"].clone(),
                (
                    b["orbit"].clone(),
                    b["revision"].clone(),
                    b["pivots"].take()
                )
            )
            .is_none());
    }
    let mut events = VecDeque::new();
    let batches = num(&rt["batches"]);
    for e in lines("cuda") {
        events.push_back(e);
        if events.len() > batches {
            events.pop_front();
        }
    }
    assert_eq!(events.len(), batches);
    let mut flips = 0u128;
    let mut us = 0u128;
    let mut best = usize::MAX;
    let mut used = HashSet::new();
    for e in &events {
        let seed = &e["seed"];
        assert!(used.insert(seed));
        let (orbit, revision, pivots) = &seeds[seed];
        assert_eq!(orbit, &e["orbit"]);
        assert_eq!(revision, &e["revision"]);
        assert_eq!(e["fixed"], 9);
        assert_eq!(e["walkers"], 4096);
        let b = num(&e["best_total"]);
        assert_eq!(b, 9 + num(&e["best_residual"]));
        let m = e["current_median"].as_f64().unwrap();
        assert!(
            b <= num(&e["current_min"])
                && num(&e["current_min"]) as f64 <= m
                && m <= num(&e["current_max"]) as f64
        );
        assert!(num(&e["verified"]) > 0);
        for pivot in pivots.as_array().unwrap() {
            assert!(names.contains(format!("{}-{pivot}", e["orbit"].as_str().unwrap()).as_str()));
        }
        best = best.min(b);
        flips += num(&e["flips"]) as u128;
        us += num(&e["kernel_us"]) as u128;
    }
    assert_eq!(flips, num(&rt["flips"]) as u128);
    assert_eq!(us, num(&rt["kernel_us"]) as u128);
    assert_eq!(best, num(&rt["best"]));
    assert_eq!(rt["hit"], best <= 31);
    assert_eq!(Path::new("results/gpu-hit.json").exists(), best <= 31);
    if best <= 31 {
        let hit = read("results/gpu-hit.json");
        let terms = read("results/witness.json");
        assert_eq!(terms, hit["terms"]);
        assert!(events
            .iter()
            .any(|e| e["seed"] == hit["seed"] && e["best_total"] == best));
        let w: Vec<Triple> = serde_json::from_value(terms).unwrap();
        assert_eq!(w.len(), best);
        model(&product(), &w, 31);
    }
}
