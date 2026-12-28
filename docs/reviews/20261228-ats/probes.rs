// Append to harvester.rs in an isolated checkout of a933989.
// These diagnostics assert the observed behavior of the reviewed revision.
#[cfg(test)]
mod review_a933989 {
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
        let text = include_str!("../../../benchmarks/seeds/uu6_r50_zt.scheme.txt");
        let (f2, _) = crate::algebra::reduce_mod_text(text, Ring::F2, "review").unwrap();
        let scheme = Scheme::parse(&f2).unwrap();
        scheme.verify().unwrap();
        scheme
    }

    #[test]
    fn persistence_failure() {
        let s = seed();
        for obstruct in [false, true] {
            let root = scratch();
            let out = root.join("harvest");
            let mut h = worker(&root, out.clone(), None);
            if obstruct {
                fs::remove_dir(out.join("lifted")).unwrap();
                fs::write(out.join("lifted"), b"occupied").unwrap();
                fs::write(root.join("work"), b"occupied").unwrap();
            }
            h.submit_batch(std::slice::from_ref(&s), 0.1);
            let snap = h.finish(50, 1);
            let saved = out
                .join(format!(
                    "lifted/uu6_r50_{:016x}_zt.scheme.txt",
                    s.fingerprint()
                ))
                .is_file();
            let queued = root.join("work/catalog-publication/pending").is_dir();
            eprintln!(
                "obstructed={obstruct} count={} saved={saved} pending={queued}",
                snap.lifted_zt
            );
            assert_eq!((snap.lifted_zt, saved, queued), (1, !obstruct, !obstruct));
            assert!(h.better_zt_seed(51).is_some());
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn lower_rank_can_wait_indefinitely() {
        let mut q = HarvestQueue::with_limits(2, usize::MAX);
        let a = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F2);
        let mut b = a.clone();
        b.terms.push(a.terms[0]);
        // Only queue ordering is exercised. Synthetic items never enter a verifier.
        let counts = BTreeMap::from([(8, [16, 0, 0, 0, 0]), (9, [16, 1, 0, 0, 0])]);
        q.insert_scored(a, 0.0, 1, 24, None);
        for fp in 2..1002 {
            q.insert_scored(b.clone(), 0.0, fp, 27, None);
            assert_eq!(q.pop_next(&counts).unwrap().scheme.rank(), 9);
        }
        assert_eq!(q.len(), 1);
        assert!(q.active_fps.contains(&1));
    }

    #[test]
    fn first_ternary_can_miss_the_file_limit() {
        let fmt = Format::parse("uu6").unwrap();
        let state = Mutex::new(HashMap::new());
        // Simulate 512 integer-only lifts followed by the first ternary one.
        for _ in 0..DEFAULT_MAX_LIFTED_FILES {
            assert!(allow_lifted(&state, fmt, 50, 1, 300));
        }
        assert!(!allow_lifted(&state, fmt, 50, 1, 301));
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
        let reference = |ring| {
            crate::session::rank_reference("uu6", ring, start.rank(), Some(&catalog)).unwrap()
        };
        let bound = reference(crate::core::SearchRing::F2)["catalog_ring_rank"].as_u64();
        assert_eq!(reference(crate::core::SearchRing::Zt)["catalog_zt"], 51);
        assert_eq!(bound, Some(50));
        let out = dir.join("harvest");
        let mut h = worker(&root, out.clone(), bound);
        h.submit_batch(std::slice::from_ref(&s), 0.1);
        assert_eq!(h.finish(50, 1).lifted_zt, 1);
        let file = fs::read_dir(out.join("lifted"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let witness = Scheme::parse(&fs::read_to_string(file).unwrap()).unwrap();
        witness.verify().unwrap();
        assert_eq!((witness.rank(), witness.ring), (50, Ring::ZT));
        assert!(!root.join("work/catalog-publication/pending").exists());

        let write =
            |path: PathBuf, v: &Value| fs::write(path, serde_json::to_vec(v).unwrap()).unwrap();
        let canonical = |s: &Scheme| s.to_text("ats", "canonical serialization");
        fs::write(dir.join("start.scheme.txt"), canonical(&start)).unwrap();
        fs::write(inputs.join("custom.scheme.txt"), canonical(&start)).unwrap();
        fs::write(dir.join("best.scheme.txt"), canonical(&s)).unwrap();
        fs::write(dir.join("improvements.jsonl"), b"").unwrap();
        let extra = inputs.join("extra-000.scheme.txt");
        fs::write(&extra, b"deliberately invalid extra input").unwrap();
        let case = json!({"id":"custom","suite":"custom","format":"uu6","ring":"f2",
            "start_rank":start.rank(),"target":50});
        let result = json!({"case":case,"method":"static","repeat":0,"seed":7,"attempt":"attempt-1",
            "start_hash":crate::core::digest(canonical(&start).as_bytes()),
            "best_rank":50,"best_hash":crate::core::digest(canonical(&s).as_bytes()),
            "wall_s":1.0,"kernel_s":0.5});
        write(
            run.join("run.json"),
            &json!({"schema":1,"cases":[case],"methods":["static"],
            "repeats":1,"budget":{"seed":7,"extra_start":[extra]}}),
        );
        write(trial.join("result.json"), &result);
        write(run.join("summary.json"), &json!([result]));
        assert_eq!(catalog::import_run(&root, &run).unwrap(), 0);
        let dst = root.join("export");
        crate::export::export(&run, &dst, false).unwrap();
        let manifest: Value =
            serde_json::from_slice(&fs::read(dst.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["budget"]["extra_start"][0], json!(extra));
        assert!(!dst.join("inputs/extra-000.scheme.txt").exists());
        assert!(!dst.join("trials/custom/r000/static/harvest").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
