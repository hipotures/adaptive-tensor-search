//! Sweep the archived open pivots in balanced waves. Neither a missing
//! projection nor a local witness supplies a negative premise.
use super::*;
mod view;
const BLOCK: usize = 1024;
type Roots = BTreeMap<String, reduction::Root>;

fn compact(name: &str, roots: &mut Roots) -> TensorF2 {
    let (orbit, index) = name.split_once('-').unwrap();
    let root = roots
        .entry(orbit.into())
        .or_insert_with(|| reduction::discover_root(&tree::Problem::new(orbit), 4096).unwrap());
    let (t, cap) = prior::replay(orbit, root, index.parse().unwrap());
    assert_eq!(cap, 20);
    let t = centroid::concise(&t).unwrap().tensor;
    t
}
fn parent(name: &str, roots: &mut Roots, fixture: bool) -> Parent {
    let t = compact(name, roots);
    assert!(matches!(t.dims, [6, 9 | 10, 14]));
    let cap = 20;
    let plan = reduce::mixed::discover(&t, cap, 2, 4)
        .filter(|p| {
            matches!(
                p.stages(),
                [(0, _, 5), (1, _, 8 | 9)] | [(1, _, 8 | 9), (0, _, 5)]
            )
        })
        .unwrap_or_else(|| Mixed::fixed(&t, &[(0, 1), (1, 1)]).unwrap());
    let size = 32usize << (t.dims[1] - 1);
    assert_eq!(plan.branches(), size);
    assert_eq!(plan.target(cap), Some(18));
    Parent {
        name: name.into(),
        plan,
        map: vec![0; size],
        queue: VecDeque::new(),
        stats: Counts::default(),
        old: None,
        before: 0,
        fixture,
        capacity_ids: vec![],
    }
}

// Screen only genuine AB/BA images. Persist the stage ordering because
// a BA plan has a different native index than the A-fast displayed grid.
fn screen(p: &mut Parent, offset: usize, limit: usize) {
    let file = format!("results/{}/screen-{offset:05}.json", p.name);
    let spec =
        json!({"name":p.name,"stages":p.plan.stages(),"offset":offset,"count":limit,"nodes":16384});
    let data = if Path::new(&file).exists() {
        unseal(&file)
    } else {
        let rows = std::thread::scope(|scope| {
            let workers = threads();
            let handles = (0..workers)
                .map(|w| {
                    let p = &*p;
                    scope.spawn(move || {
                        let mut rows = Vec::new();
                        for id in (offset + w..offset + limit).step_by(workers) {
                            let (t, axis) = p.image(id);
                            let r = Row::evaluate(
                                id,
                                &t,
                                18,
                                ReductionTree {
                                    config: ReductionConfig {
                                        nodes: 16384,
                                        fail_fast: true,
                                    },
                                },
                            );
                            let state = if r.cut() {
                                1
                            } else if let Some(ref terms) = r.model {
                                assert!(terms.len() <= 18 && t.verified(terms));
                                5
                            } else if (3..=9).contains(&t.dims[axis]) {
                                7
                            } else {
                                10
                            };
                            rows.push(json!([
                                id,
                                state,
                                r.reason,
                                r.nodes,
                                fingerprint(&t),
                                r.model.as_ref().map(|m| json!([tensor(&t), m]))
                            ]));
                        }
                        rows
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        let data = json!({"spec":spec,"rows":rows});
        sealed(&file, &data);
        data
    };
    assert_eq!(spec, data["spec"]);
    let rows = data["rows"].as_array().unwrap();
    assert_eq!(rows.len(), limit);
    for row in rows {
        let id = row[0].as_u64().unwrap() as usize;
        assert!((offset..offset + limit).contains(&id));
        assert_eq!(p.map[id], 0);
        let state = u8::try_from(row[1].as_u64().unwrap()).unwrap();
        p.map[id] = state;
        match state {
            1 => p.before += 1,
            7 => p.queue.push_back(id),
            5 | 10 => (),
            _ => panic!("invalid screen state"),
        }
    }
}

fn describe(p: &Parent, finalize: bool) -> Value {
    let mut row = p.summary(finalize);
    let count = |v| p.map.iter().filter(|&&s| s == v).count();
    let left = count(0);
    row["nested_capacity"] = json!(finalize);
    row["size"] = json!(p.map.len());
    row["unscreened"] = json!(left);
    row["pending"] = json!(left + p.queue.len());
    row["direct_models"] = json!(count(5));
    row["unsupported"] = json!(count(10));
    row["stages"] = json!(p.plan.stages());
    if left > 0 {
        row["phase"] = json!("Screening")
    } else if !p.queue.is_empty() && row["phase"] != "Closed" {
        row["phase"] = json!("Prefixes")
    }
    row
}

fn show(
    view: &mut view::View,
    rt: &scheduler::Runtime,
    start: Instant,
    done: &[Value],
    active: &[Parent],
    phase: &str,
    status: &str,
) {
    let mut rows = done.to_vec();
    rows.extend(active.iter().map(|p| describe(p, false)));
    let mut bins = vec![];
    for p in active {
        for a in 0..32 {
            bins.push(
                p.map
                    .iter()
                    .skip(a)
                    .step_by(32)
                    .filter(|&&s| !matches!(s, 1..=4 | 6))
                    .count() as u16,
            )
        }
    }
    let s = json!({"parents":rows,"active":active.len(),"phase":phase,"elapsed_ms":start.elapsed().as_millis(),"runtime":rt,"urgent":phase=="Starting" && rt.workers==0});
    view.emit(&s, &bins, &[], status)
}

fn search_duration(budget_s: u64) -> Duration {
    // Reserve the same drain margin in each independently timed segment.
    assert!(
        (14..=315_360_000).contains(&budget_s),
        "invalid level 7 budget"
    );
    Duration::from_secs(budget_s - 13)
}

pub fn run(start: Instant, fixture: bool, replay: bool) {
    let budget_s = if Path::new("budget_s").exists() {
        read("budget_s").as_u64().expect("expected whole seconds")
    } else {
        600 // Legacy prepared directories.
    };
    let deadline = start + search_duration(budget_s);
    let input = read("level7.json");
    let waves: Vec<Vec<String>> = serde_json::from_value(input["waves"].clone()).unwrap();
    let names = waves
        .iter()
        .flatten()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(names.len(), 11068);
    assert_eq!(waves.iter().map(Vec::len).sum::<usize>(), names.len());
    assert!(input["excluded"]
        .as_array()
        .unwrap()
        .iter()
        .all(|n| !names.iter().any(|v| n == v.as_str())));
    let mut roots = Roots::new();
    if replay {
        let s = read("results/summary.json");
        let all = s["parents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let p = parent(row["name"].as_str().unwrap(), &mut roots, fixture);
                assert_eq!(row["stages"], json!(p.plan.stages()));
                p
            })
            .collect::<Vec<_>>();
        capacity::replay(&all);
        return;
    }
    if env::args().any(|x| x == "--validate-only") {
        let mut shapes = BTreeMap::new();
        for name in &names {
            *shapes
                .entry(compact(name, &mut roots).dims)
                .or_insert(0usize) += 1;
        }
        assert!(shapes.keys().all(|d| matches!(*d, [6, 9 | 10, 14])));
        println!("Compact parent shapes {shapes:?}");
        for name in &waves[0] {
            let _ = parent(name, &mut roots, false);
        }
        println!(
            "Validated {} queued parent identities and the first wave",
            names.len()
        );
        return;
    }
    fs::create_dir_all("results").unwrap();
    let seed = digest(&fs::read("level7.json").unwrap());
    let mut done = Vec::<Value>::new();
    let mut rt = scheduler::Runtime::default();
    let mut view = view::View::with_budget(Some(budget_s));
    let mut gpu = None;
    let mut skipped = 0;
    let mut last = Instant::now();
    for (i, wave) in waves.iter().enumerate() {
        let path = format!("results/wave-{i:05}.json");
        if Path::new(&path).exists() {
            let data = unseal(&path);
            assert_eq!(data["seed"], seed);
            assert_eq!(data["names"], json!(wave));
            let rows = data["rows"].as_array().unwrap();
            assert_eq!(rows.len(), wave.len());
            for (row, name) in rows.iter().zip(wave) {
                assert_eq!(row["name"], *name);
                assert_eq!(row["pending"], 0);
                skipped += row["stats"]["resumed"].as_u64().unwrap() as usize;
                done.push(row.clone());
            }
            continue;
        }
        if scheduler::stopping() || Instant::now() >= deadline {
            break;
        }
        let mut active = wave
            .iter()
            .map(|name| {
                fs::create_dir_all(format!("results/{name}")).unwrap();
                parent(name, &mut roots, fixture)
            })
            .collect::<Vec<_>>();
        let worker = gpu.get_or_insert_with(|| device::Worker::start(&active, start, deadline));
        rt.gpu = worker.refresh(&active);
        show(&mut view, &rt, start, &done, &active, "Starting", "running");
        let width = if fixture { 64 } else { TOTAL };
        let mut full = true;
        'blocks: for offset in (0..width).step_by(BLOCK) {
            for j in 0..active.len() {
                if scheduler::stopping() || Instant::now() >= deadline {
                    full = false;
                    break 'blocks;
                }
                if offset >= active[j].map.len() {
                    continue;
                }
                screen(&mut active[j], offset, BLOCK.min(width - offset));
                if last.elapsed() >= Duration::from_millis(500) {
                    rt.gpu = worker.refresh(&active);
                    show(
                        &mut view,
                        &rt,
                        start,
                        &done,
                        &active,
                        "AB screening",
                        "running",
                    );
                    last = Instant::now();
                }
            }
        }
        for p in &active {
            save(&format!("results/{}/initial.json", p.name), &p.map);
        }
        if full {
            scheduler::dispatch(&mut active, &[], deadline, &mut rt, |all, rt| {
                rt.gpu = worker.refresh(all);
                show(&mut view, rt, start, &done, all, "B refinement", "running");
            });
        }
        let rows = active
            .iter()
            .map(|p| {
                save(&format!("results/{}/map.json", p.name), &p.map);
                describe(p, !p.map.contains(&0) && p.queue.is_empty() && !fixture)
            })
            .collect::<Vec<_>>();
        let finished = rows.iter().all(|p| p["pending"] == 0);
        if finished {
            sealed(&path, &json!({"seed":seed,"names":wave,"rows":rows}));
        }
        done.extend(rows);
        if !finished || fixture {
            break;
        }
    }
    if let Some(gpu) = gpu {
        rt.gpu = Some(gpu.finish());
    }
    let hit = Path::new("results/gpu-hit.json").exists();
    let paused = scheduler::stopping() && !hit;
    let phase = if hit {
        "Verified GPU witness"
    } else if paused {
        "Paused"
    } else if fixture {
        "Fixture"
    } else if done.len() == names.len() && done.iter().all(|r| r["pending"] == 0) {
        "Queue exhausted"
    } else {
        "Time budget reached"
    };
    let status = if paused { "interrupted" } else { "completed" };
    let summary = json!({"budget_s":budget_s,"fixture":fixture,"seed":seed,"phase":phase,"status":status,"elapsed_ms":start.elapsed().as_millis(),"runtime":rt,"prior_records":skipped,"parents":done,"queued":names.len(),"inherited":input["excluded"]});
    save("results/summary.json", &summary);
    show(&mut view, &rt, start, &done, &[], phase, status);
    if paused {
        std::process::exit(75)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn segment_budget_is_independent_of_previous_runs() {
        assert_eq!(search_duration(600).as_secs(), 587);
        assert_eq!(search_duration(3600).as_secs(), 3587);
    }
    #[test]
    fn both_grid_sizes_use_a_fast_indices() {
        let mut roots = Roots::new();
        for (name, width) in [("0123456-448", 256), ("0123457-1040", 512)] {
            let t = compact(name, &mut roots);
            let mut p = parent(name, &mut roots, true);
            assert_eq!(p.map.len(), 32 * width);
            for order in [[(0, 1), (1, 1)], [(1, 1), (0, 1)]] {
                p.plan = Mixed::fixed(&t, &order).unwrap();
                for (a, b) in [(0, 0), (1, 2), (31, width - 1), (13, width / 2)] {
                    let natural = if order[0].0 == 0 {
                        a + 32 * b
                    } else {
                        b + width * a
                    };
                    assert_eq!(p.image(a + 32 * b).0, p.plan.child(natural).unwrap());
                }
            }
            assert!(capacity::parent(&p.plan, &p.map).is_none());
        }
    }
    #[test]
    fn unscreened_cells_and_local_models_stay_open() {
        let mut p = parent("0123456-448", &mut Roots::new(), true);
        p.map[0] = 5;
        p.map[1] = 7;
        p.queue.push_back(1);
        let s = describe(&p, false);
        assert_eq!(s["phase"], "Screening");
        assert_eq!(s["pending"], 8191);
        assert_eq!(s["cuts"], 0);
        assert_eq!(s["direct_models"], 1);
    }
}
