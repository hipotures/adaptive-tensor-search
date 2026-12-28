use super::*;
use std::path::Path;

fn scratch() -> PathBuf {
    let path = std::env::temp_dir().join(format!("ats-review-{}", telemetry::id()));
    fs::create_dir(&path).unwrap();
    path
}

fn worker(root: &Path, out_dir: PathBuf, bound: Option<u64>) -> Harvester {
    Harvester::start(Config {
        root: root.into(),
        out_dir,
        threads: 1,
        f3_quad: false,
        ternary_only: true,
        publish_catalog: true,
        catalog_bound: bound,
        provenance: json!({"review":true}),
        per_rank: 16,
        mod4_watermark: usize::MAX,
        ternary_budget: 1 << 20,
        hensel_attempts: 4,
    })
    .unwrap()
}

fn seed() -> Scheme {
    let text = include_str!("../../../../benchmarks/seeds/uu6_r50_zt.scheme.txt");
    let (f2, _) = crate::algebra::reduce_mod_text(text, Ring::F2, "review").unwrap();
    let scheme = Scheme::parse(&f2).unwrap();
    scheme.verify().unwrap();
    scheme
}

#[test]
fn persistence_failure() {
    let s = seed();
    for (disk, queue) in [(true, true), (true, false), (false, true), (false, false)] {
        let root = scratch();
        let out = root.join("harvest");
        let mut h = worker(&root, out.clone(), None);
        if !disk {
            fs::remove_dir(out.join("lifted")).unwrap();
            fs::write(out.join("lifted"), b"occupied").unwrap();
        }
        if !queue {
            fs::write(root.join("work"), b"occupied").unwrap();
        }
        h.submit_batch(std::slice::from_ref(&s), 0.1);
        assert_eq!(h.finish(50, 1).is_ok(), disk && queue);
        let snap = h.snapshot();
        let saved = out
            .join(format!(
                "lifted/uu6_r50_{:016x}_zt.scheme.txt",
                s.fingerprint()
            ))
            .is_file();
        let queued = root.join("work/catalog-publication/pending").is_dir();
        assert_eq!((snap.lifted_zt, saved, queued), (1, disk, queue));
        assert_eq!(snap.persistence.saved, disk as u64);
        assert_eq!(snap.persistence.enqueued, queue as u64);
        assert_eq!(snap.persistence.failures, (!disk) as u64 + (!queue) as u64);
        assert_eq!(h.better_zt_seed(51).is_some(), disk || queue);
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn panic_is_not_a_successful_shutdown() {
    let root = scratch();
    let mut h = worker(&root, root.join("harvest"), None);
    h.workers
        .push(thread::spawn(|| panic!("injected worker failure")));
    assert!(h.finish(0, 0).unwrap_err().to_string().contains("panicked"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn lower_rank_gets_a_turn_during_continuous_arrivals() {
    let mut q = HarvestQueue::with_limits(2, usize::MAX);
    let a = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F2);
    let mut b = a.clone();
    b.terms.push(a.terms[0]);
    // Only queue ordering is exercised. Synthetic items never enter a verifier.
    let counts = BTreeMap::from([(8, [16, 0, 0, 0, 0]), (9, [16, 1, 0, 0, 0])]);
    q.insert_scored(a, 0.0, 1, 24, None);
    for fp in 2..=17 {
        q.insert_scored(b.clone(), 0.0, fp, 27, None);
        if q.pop_next(&counts).unwrap().fp == 1 {
            return;
        }
    }
    panic!("lower rank starved");
}

#[test]
fn retention_is_per_class_and_failed_writes_do_not_advance_the_cap() {
    let fmt = Format::parse("uu6").unwrap();
    let mut state = Retention::default();
    for _ in 0..DEFAULT_MAX_LIFTED_FILES {
        assert!(state.save(fmt, 50, "Z", 1, 300, || Ok(())).unwrap());
    }
    assert!(!state.save(fmt, 50, "Z", 1, 301, || unreachable!()).unwrap());
    assert!(state.save(fmt, 50, "ZT", 1, 301, || Ok(())).unwrap());
    assert!(state
        .save(fmt, 50, "Z", 1, 299, || anyhow::bail!("disk full"))
        .is_err());
    assert!(state.save(fmt, 50, "Z", 1, 299, || Ok(())).unwrap());
}

#[test]
fn mixed_references_recovery_and_export() {
    let s = seed();
    let start = Scheme::naive_in(s.fmt, Ring::F2);
    let root = scratch();
    let run = root.join("ats-review");
    let trial = run.join("custom/r000/static");
    let dir = trial.join("attempt-1");
    let inputs = run.join("inputs");
    fs::create_dir_all(&inputs).unwrap();
    let snapshot = json!({"head_commit":"fixture","formats":{"uu":{"6":{
            "naive":start.rank(),"best_zt":{"rank":51,"ring":"Z_T"},
            "best_f2":{"rank":50,"ring":"F2"}}}}});
    let catalog = serde_json::to_vec(&snapshot).unwrap();
    let reference =
        |ring| crate::session::rank_reference("uu6", ring, start.rank(), Some(&catalog)).unwrap();
    let bound = reference(crate::core::SearchRing::F2)["catalog_ring_rank"].as_u64();
    assert_eq!(reference(crate::core::SearchRing::Zt)["catalog_zt"], 51);
    assert_eq!(bound, Some(50));
    let out = dir.join("harvest");
    let mut h = worker(
        &root,
        out.clone(),
        reference(crate::core::SearchRing::Zt)["catalog_zt"].as_u64(),
    );
    h.submit_batch(std::slice::from_ref(&s), 0.1);
    assert_eq!(h.finish(50, 1).unwrap().lifted_zt, 1);
    let file = fs::read_dir(out.join("lifted"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let witness = Scheme::parse(&fs::read_to_string(file).unwrap()).unwrap();
    witness.verify().unwrap();
    assert_eq!((witness.rank(), witness.ring), (50, Ring::ZT));
    let pending = root.join("work/catalog-publication/pending");
    assert_eq!(fs::read_dir(&pending).unwrap().count(), 1);
    fs::rename(&pending, root.join("previous")).unwrap();

    let write = |path: PathBuf, v: &Value| fs::write(path, serde_json::to_vec(v).unwrap()).unwrap();
    let canonical = |s: &Scheme| s.to_text("ats", "canonical serialization");
    fs::write(dir.join("start.scheme.txt"), canonical(&start)).unwrap();
    fs::write(inputs.join("custom.scheme.txt"), canonical(&start)).unwrap();
    fs::write(dir.join("best.scheme.txt"), canonical(&s)).unwrap();
    fs::write(dir.join("improvements.jsonl"), b"").unwrap();
    let extra = inputs.join("extra-000.scheme.txt");
    let mut other = start.clone();
    let i = other
        .terms
        .iter()
        .position(|t| {
            t[0] == start.terms[0][0] && t[1] != start.terms[0][1] && t[2] != start.terms[0][2]
        })
        .unwrap();
    other.terms[0][1] ^= start.terms[i][1];
    other.terms[i][2] ^= start.terms[0][2];
    other.verify().unwrap();
    fs::write(&extra, canonical(&other)).unwrap();
    let case = json!({"id":"custom","suite":"custom","format":"uu6","ring":"f2",
            "start_rank":start.rank(),"target":50});
    let result = json!({"case":case,"method":"static","repeat":0,"seed":7,"attempt":"attempt-1",
            "start_hash":crate::core::digest(canonical(&start).as_bytes()),
            "best_rank":50,"best_hash":crate::core::digest(canonical(&s).as_bytes()),
            "wall_s":1.0,"kernel_s":0.5});
    write(
        run.join("run.json"),
        &json!({"schema":1,"cases":[case],"methods":["static"],
            "input_hashes":{"custom":[crate::paired::hash(&start),crate::paired::hash(&other)]},
            "rank_references":{"uu6":{"catalog_zt":51,"catalog_ring_rank":50}},
            "repeats":1,"budget":{"seed":7,"extra_start":[extra]}}),
    );
    write(trial.join("result.json"), &result);
    write(run.join("summary.json"), &json!([result]));
    assert_eq!(catalog::import_run(&root, &run).unwrap(), 1);
    assert_eq!(catalog::import_run(&root, &run).unwrap(), 0);
    let moved = root.join("ats-moved");
    fs::rename(&run, &moved).unwrap();
    let run = moved;
    let dst = root.join("export");
    crate::export::export(&run, &dst, false).unwrap();
    let manifest: Value =
        serde_json::from_slice(&fs::read(dst.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(
        manifest["budget"]["extra_start"][0],
        "inputs/extra-000.scheme.txt"
    );
    assert!(!manifest.to_string().contains(root.to_str().unwrap()));
    assert!(dst.join("inputs/extra-000.scheme.txt").is_file());
    assert!(dst
        .join("trials/custom/r000/static/best-zt.scheme.txt")
        .is_file());
    let mut reordered = other.clone();
    reordered.terms.swap(0, 1);
    reordered.verify().unwrap();
    fs::write(
        run.join("inputs/extra-000.scheme.txt"),
        canonical(&reordered),
    )
    .unwrap();
    assert!(crate::export::export(&run, &root.join("tampered"), false).is_err());
    assert!(catalog::import_run(&root, &run).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn post_lift_and_rational_ternary_fallback_use_zt() {
    let root = scratch();
    let input = Scheme::naive_in(Format::parse("ww4").unwrap(), Ring::F3);
    let q = f3lift::f3_support_lift_attempts(&input, 1, false)
        .rational
        .unwrap();
    let witness = lifting::verified_witness(&input, q.clone()).unwrap();
    assert!(matches!(witness, Witness::Ternary(_)));
    assert!(catalog::enqueue_rational(&root, &input, &q, json!({})).unwrap());
    assert!(root.join("work/catalog-publication/pending").is_dir());
    assert!(!root
        .join("work/catalog-publication/pending-rational")
        .exists());
    let out = root.join("post");
    let report = lifting::run(&root, &input, &out, false, false, 1, json!({})).unwrap();
    assert_eq!(report["status"], "verified");
    let winners = crate::witnesses::winners(&out, &input).unwrap();
    assert_eq!(winners["zt"].rank, input.rank());
    fs::write(out.join("lifted.scheme.txt"), b"corrupt").unwrap();
    assert!(crate::witnesses::winners(&out, &input).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn rational_evidence_keeps_the_modular_input() {
    let root = scratch();
    let input = Scheme::naive_in(Format::parse("ww4").unwrap(), Ring::F3);
    let mut q = f3lift::f3_support_lift_attempts(&input, 1, false)
        .rational
        .unwrap();
    for (n, _) in &mut q[0][0] {
        *n *= 2;
    }
    for (_, d) in &mut q[0][2] {
        *d *= 2;
    }
    let stem = format!(
        "{}_r{}_{:016x}",
        input.fmt,
        input.rank(),
        input.fingerprint()
    );
    let out = root.join("harvest");
    core::atomic_write(
        &out.join("mod4").join(format!("{stem}.scheme.txt")),
        input.to_text("source", "test").as_bytes(),
    )
    .unwrap();
    let path = out.join("lifted").join(format!("{stem}_q.scheme.txt"));
    core::atomic_write(&path, lifting::rational_text(&input, &q, "lift").as_bytes()).unwrap();
    let winners = crate::witnesses::winners(&root, &input).unwrap();
    assert_eq!(
        winners["q"].source.as_ref().unwrap().fingerprint(),
        input.fingerprint()
    );
    f3lift::verify_rational_text(&winners["q"].text()).unwrap();
    fs::remove_dir_all(root).unwrap();
}
