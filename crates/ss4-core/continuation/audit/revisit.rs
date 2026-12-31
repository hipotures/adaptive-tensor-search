//! Replay only the changed part of a frozen evaluation frontier. The
//! original sealed attempts remain premises; this is not a full campaign audit.
use super::*;

#[test]
#[ignore = "uses the integrated round-two checkpoint fixture"]
fn algebra_delta() {
    let old = read("resume/summary.json");
    let new = read("results/summary.json");
    let mut roots = BTreeMap::new();
    let mut jobs = vec![];
    let rows = new["parents"].as_array().unwrap();
    let prior = old["parents"].as_array().unwrap();
    assert_eq!(rows.len(), prior.len());
    assert_eq!(old["seed"], new["seed"]);
    for (before, row) in prior.iter().zip(rows) {
        assert_eq!(row["name"], before["name"]);
        if before["phase"] == "Closed" {
            assert_eq!(before, row);
            continue;
        }
        let p = level7::parent(row["name"].as_str().unwrap(), &mut roots, false);
        jobs.push((p, before, row))
    }
    let counts = parallel(jobs.len(), |i| {
        let (source, before, row) = &jobs[i];
        let p = source.clone().with_index();
        let mut original = source.clone();
        let dir = Path::new("frozen").join(&p.name);
        original.index = checkpoint::Index::load(&dir).into();
        let mut map: Vec<u8> =
            serde_json::from_slice(&fs::read(dir.join("map.json")).unwrap()).unwrap();
        let mut queue = num(&before["sat_pending"]);
        let mut ids: BTreeSet<usize> =
            serde_json::from_value(before["capacity_ids"].clone()).unwrap();
        let mut count = 0;
        for id in p.index.updated_ids() {
            let prev = original.prefix(id);
            let r = p.audit_prefix(id);
            if json!(prev) == json!(r) {
                continue;
            }
            assert_eq!(json!(prev.attempts), json!(r.attempts));
            assert_eq!(prev.hash, r.hash);
            assert_eq!(map[id], status(&prev));
            assert!(matches!(map[id], 8 | 9));
            assert!(r.engine == 3 && r.capacity.is_some() && r.prefix_model.is_none());
            leaves::verify(&p, &r);
            attempts(&r, None, &mut Counts::default());
            replay(&p, &r);
            assert_eq!(status(&r), 6);
            assert!(ids.insert(id));
            if prev.remaining_sat().is_some() {
                queue = queue.checked_sub(1).unwrap()
            }
            map[id] = 6;
            count += 1;
        }
        assert_eq!(json!(map), read(&format!("results/{}/map.json", p.name)));
        let cuts = map.iter().filter(|&&s| matches!(s, 1..=4 | 6)).count();
        assert_eq!(row["cuts"], cuts);
        assert_eq!(
            row["stats"]["deferred"],
            num(&before["stats"]["deferred"]) - count
        );
        assert_eq!(row["stats"]["sat"], before["stats"]["sat"]);
        assert_eq!(row["stats"]["unknown"], before["stats"]["unknown"]);
        assert_eq!(
            ids,
            serde_json::from_value::<BTreeSet<usize>>(row["capacity_ids"].clone()).unwrap()
        );
        if !row["capacity_parent"].is_null() {
            capacity::check_parent(&p, &map, row).expect("missing replay");
            queue = 0;
        }
        assert_eq!(
            row["phase"] == "Closed",
            cuts == map.len() || !row["capacity_parent"].is_null()
        );
        assert_eq!(row["sat_pending"], queue);
        assert_eq!(row["pending"], queue);
        count
    });
    let changes = counts.iter().sum::<usize>();
    assert_eq!(new["runtime"]["saved"], changes);
    let mut pos = 0;
    for (i, wave) in read("level7.json")["waves"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let group = &rows[pos..pos + wave.as_array().unwrap().len()];
        let path = format!("results/wave-{i:05}.json");
        if group.iter().all(|r| r["pending"] == 0) {
            let data = unseal(&path);
            assert_eq!(data["rows"], json!(group));
            assert_eq!(data["seed"], new["seed"]);
        } else {
            assert!(!Path::new(&path).exists())
        }
        pos += group.len();
    }
    assert_eq!(pos, rows.len());
    eprintln!(
        "Verified {} parent grids and {changes} new prefix proofs",
        jobs.len()
    );
}

#[test]
#[ignore = "uses the external frozen RQ and adversarial panels"]
fn restricted_panels() {
    let tree = ReductionTree {
        config: ReductionConfig {
            nodes: 500_000,
            fail_fast: true,
        },
    };
    for file in ["targets", "frontier", "stress", "adversarial", "positive"] {
        let v = read(&format!("{file}.json"));
        let cases = v.as_array().unwrap();
        let results = parallel(cases.len(), |i| {
            let x = &cases[i];
            let t = TensorF2 {
                dims: serde_json::from_value(x["tensor"]["dims"].clone()).unwrap(),
                bits: serde_json::from_value(x["tensor"]["bits"].clone()).unwrap(),
            };
            let cap = num(&x["cap"]);
            let start = Instant::now();
            let d = tree.restricted(&t, cap, file == "frontier", || {
                file == "adversarial" && start.elapsed() >= Duration::from_secs(3)
            });
            if let Decision::VerifiedModel(w) = &d {
                assert!(w.len() <= cap && t.verified(w))
            }
            match file {
                "stress" | "positive" => {
                    assert!(matches!(d, Decision::VerifiedModel(_)), "{file} {i}")
                }
                "targets" | "frontier" => assert_eq!(d, Decision::Excluded, "{file} {i}"),
                _ => {
                    if x["must_not_exclude"] == true {
                        assert_ne!(d, Decision::Excluded)
                    }
                }
            }
            if file == "stress" || file == "adversarial" {
                let start = Instant::now();
                let q = tree.quotient_four(&t, cap, || start.elapsed() >= Duration::from_secs(3));
                if file == "stress" || x["must_not_exclude"] == true {
                    assert_ne!(q, Decision::Excluded)
                }
                if let Decision::VerifiedModel(w) = q {
                    assert!(w.len() <= cap && t.verified(&w))
                }
            }
            d
        });
        let excluded = results.iter().filter(|d| **d == Decision::Excluded).count();
        let open = results
            .iter()
            .filter(|d| **d == Decision::Unresolved)
            .count();
        eprintln!(
            "{file}: {} models, {excluded} exclusions, {open} unresolved",
            cases.len() - excluded - open
        );
    }
}
