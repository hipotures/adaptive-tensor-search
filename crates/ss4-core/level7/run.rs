//! Sweep the archived open pivots in balanced waves. Neither a missing
//! projection nor a local witness supplies a negative premise.
use super::*;
mod algebra;
mod resume;
mod screen;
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
pub(super) fn parent(name: &str, roots: &mut Roots, fixture: bool) -> Parent {
    let t = compact(name, roots);
    assert!(matches!(t.dims, [6, 9 | 10, 14]));
    let cap = 20;
    // Never redecode a partial grid using a newly selected plan.
    let path = format!("results/{name}/screen-00000.json");
    let plan = if Path::new(&path).exists() {
        let block = unseal(&path);
        let spec = &block["spec"];
        assert_eq!(spec["name"], name);
        let steps: Vec<(usize, u32, usize)> =
            serde_json::from_value(spec["stages"].clone()).unwrap();
        let stages: Vec<_> = steps.iter().map(|&(a, h, _)| (a, h)).collect();
        let p = Mixed::fixed(&t, &stages).unwrap();
        assert_eq!(p.stages(), steps);
        Some(p)
    } else {
        reduce::mixed::pilot_pair(
            &t,
            [0, 1],
            cap,
            &ReductionTree {
                config: ReductionConfig {
                    nodes: 16384,
                    fail_fast: true,
                },
            },
            16,
        )
    }
    .filter(|p| {
        matches!(
            p.stages(),
            [(0, _, 5), (1, _, 8 | 9)] | [(1, _, 8 | 9), (0, _, 5)]
        )
    })
    .expect("invalid level seven projection");
    let size = 32usize << (t.dims[1] - 1);
    assert_eq!(plan.branches(), size);
    assert_eq!(plan.target(cap), Some(18));
    Parent {
        index: Default::default(),
        name: name.into(),
        plan,
        map: vec![0; size],
        queue: VecDeque::new(),
        sat_policy: deferred::Policy::level7(),
        sat_queue: Default::default(),
        stats: Counts::default(),
        old: None,
        before: 0,
        fixture,
        capacity_ids: vec![],
    }
}

#[derive(Default)]
struct Refinement {
    held: Vec<usize>,
    proof: Option<Value>,
    checks: usize,
    ms: u128,
}

// Grid coordinates are always A-fast, even for a BA cover. These indices
// only affect ordering. Every row uses its own compact tensor and kernels.
fn coordinates(p: &Parent, id: usize) -> (usize, usize) {
    if p.plan.stages()[0].0 == 0 {
        (id % 32, id / 32)
    } else {
        (id / 32, id % 32)
    }
}

fn pilot(p: &Parent, id: usize) -> bool {
    let rows = 1 << p.plan.stages()[0].2;
    coordinates(p, id).0 < (rows / 8).min(32)
}

fn directions(p: &Parent) -> Vec<usize> {
    let mut counts = BTreeMap::<usize, usize>::new();
    for (id, &state) in p.map.iter().enumerate() {
        if pilot(p, id) && matches!(state, 5 | 8 | 9 | 10) {
            *counts.entry(coordinates(p, id).1).or_default() += 1;
        }
    }
    let mut top = counts.into_iter().collect::<Vec<_>>();
    top.sort_by_key(|&(j, n)| (std::cmp::Reverse(n), j));
    top.into_iter().take(2).map(|(j, _)| j).collect()
}

impl Refinement {
    fn check(&mut self, p: &Parent, deadline: Instant) {
        let start = Instant::now();
        self.proof = capacity::adaptive_parent(&p.plan, &p.map, Some(deadline));
        self.ms += start.elapsed().as_millis();
        self.checks += 1;
    }
}

fn refine(
    all: &mut [Parent],
    deadline: Instant,
    rt: &mut scheduler::Runtime,
    mut report: impl FnMut(&[Parent], &mut scheduler::Runtime),
) -> Vec<Refinement> {
    let mut passes = (0..all.len())
        .map(|_| Refinement::default())
        .collect::<Vec<_>>();
    if all[0].fixture {
        scheduler::dispatch(all, &[], deadline, rt, report);
        return passes;
    }
    let running = || !scheduler::stopping() && Instant::now() < deadline;
    scheduler::dispatch_selected(all, &[], deadline, rt, |_, p, id| pilot(p, id), &mut report);
    if !running() {
        return passes;
    }
    for (p, pass) in all.iter().zip(&mut passes) {
        pass.held = directions(p);
    }
    scheduler::dispatch_selected(
        all,
        &[],
        deadline,
        rt,
        |j, p, id| !passes[j].held.contains(&coordinates(p, id).1),
        &mut report,
    );
    // A held prefix stays pending unless the entire parent proof succeeds.
    // No information about the individual cell is inferred from this proof.
    for (p, pass) in all.iter().zip(&mut passes) {
        if running() && !p.queue.is_empty() {
            pass.check(p, deadline);
        }
    }
    if running()
        && all
            .iter()
            .zip(&passes)
            .any(|(p, pass)| !p.queue.is_empty() && pass.proof.is_none())
    {
        scheduler::dispatch_selected(
            all,
            &[],
            deadline,
            rt,
            |j, _, _| passes[j].proof.is_none(),
            &mut report,
        );
    }
    for (p, pass) in all.iter().zip(&mut passes) {
        if p.queue.is_empty() && pass.proof.is_none() {
            pass.check(p, deadline);
        }
    }
    passes
}

// Defer SAT until every wave has completed its algebraic pass.
// Park only IDs, proof metadata and maps. Prefix bytes stay with the
// checkpoint writer and no snapshot file descriptors remain pinned.
struct SatWave {
    index: usize,
    start: usize,
    parents: Vec<Parent>,
    passes: Vec<Refinement>,
}

impl SatWave {
    // Older checkpoints may have parked the entire wave before cross-mode
    // propagation existed. Revisit only the restored SAT members, once on
    // admission. Keep every prefix intact for the native proof replay.
    fn recheck_cross(&mut self, deadline: Instant) {
        for (p, pass) in self.parents.iter().zip(&mut self.passes) {
            if Instant::now() >= deadline || scheduler::stopping() {
                break;
            }
            if pass.proof.is_none() {
                let start = Instant::now();
                pass.proof = capacity::cross_parent(&p.plan, &p.map, Some(deadline));
                pass.ms += start.elapsed().as_millis();
                pass.checks += 1;
            }
        }
    }
}

fn sat_ready(done: &[Value], total: usize, waiting: usize) -> bool {
    waiting > 0
        && done.len() == total
        && done
            .iter()
            .all(|r| r["pending"] == 0 || r["phase"] == "SAT")
}

fn sat_only(rows: &[Value]) -> bool {
    rows.iter().any(|r| r["phase"] == "SAT")
        && rows
            .iter()
            .all(|r| r["pending"] == 0 || r["phase"] == "SAT")
}

fn save_rows(
    parents: &[Parent],
    passes: Option<&[Refinement]>,
    clock: &checkpoint::Clock,
) -> Vec<Value> {
    parents
        .iter()
        .enumerate()
        .map(|(i, p)| {
            clock.file(
                &format!("results/{}/map.json", p.name),
                serde_json::to_vec(&p.map).unwrap(),
            );
            describe(p, passes.map(|v| &v[i]))
        })
        .collect()
}

fn seal_wave(
    index: usize,
    seed: &str,
    names: &[String],
    rows: &[Value],
    clock: &checkpoint::Clock,
) {
    assert_eq!(names.len(), rows.len());
    assert!(rows
        .iter()
        .zip(names)
        .all(|(r, n)| r["pending"] == 0 && r["name"] == *n));
    clock.wave(
        &format!("results/wave-{index:05}.json"),
        &json!({"seed":seed,"names":names,"rows":rows}),
    );
}

fn sat_turn(
    memo: &mut deferred::Memo,
    waiting: &mut VecDeque<SatWave>,
    done: &mut [Value],
    waves: &[Vec<String>],
    seed: &str,
    deadline: Instant,
    clock: &checkpoint::Clock,
) {
    let Some(mut wave) = waiting.pop_front() else {
        return;
    };
    let until = deadline.min(Instant::now() + Duration::from_millis(SAT_MS));
    for (p, pass) in wave.parents.iter_mut().zip(&mut wave.passes) {
        while pass.proof.is_none() && Instant::now() < until && !scheduler::stopping() {
            let Some(&id) = p.sat_queue.first() else {
                break;
            };
            assert!(p.queue.is_empty());
            if p.refine_sat(id, memo, until, deadline, clock) {
                pass.check(p, deadline);
            }
        }
    }
    let names = &waves[wave.index];
    let rows = &mut done[wave.start..wave.start + names.len()];
    for (p, pass) in wave.parents.iter().zip(&wave.passes) {
        let slot = names.iter().position(|name| name == &p.name).unwrap();
        assert_eq!(rows[slot]["name"], p.name);
        if rows[slot]["phase"] == "SAT" {
            clock.file(
                &format!("results/{}/map.json", p.name),
                serde_json::to_vec(&p.map).unwrap(),
            );
            rows[slot] = describe(p, Some(pass));
        }
    }
    if sat_only(rows) {
        waiting.push_back(wave);
    } else {
        seal_wave(wave.index, seed, names, rows, clock);
    }
}

fn describe(p: &Parent, pass: Option<&Refinement>) -> Value {
    let mut row = p.summary(false);
    let count = |v| p.map.iter().filter(|&&s| s == v).count();
    let left = count(0);
    row["nested_capacity"] = json!(false);
    row["size"] = json!(p.map.len());
    row["unscreened"] = json!(left);
    let pending_sat = if pass.is_some_and(|r| r.proof.is_some()) {
        0
    } else {
        p.sat_queue.len()
    };
    if p.sat_policy == deferred::Policy::Deferred {
        row["sat_pending"] = json!(pending_sat);
    }
    row["pending"] = json!(left + p.queue.len() + pending_sat);
    row["direct_models"] = json!(count(5));
    row["unsupported"] = json!(count(10));
    row["stages"] = json!(p.plan.stages());
    if left > 0 {
        row["phase"] = json!("Screening")
    } else if !p.queue.is_empty() && row["phase"] != "Closed" {
        row["phase"] = json!("Prefixes")
    } else if pending_sat > 0 {
        row["phase"] = json!("SAT")
    }
    if let Some(pass) = pass {
        row["held_directions"] = json!(pass.held);
        row["parent_checks"] = json!(pass.checks);
        row["parent_check_ms"] = json!(pass.ms);
        row["bypassed"] = json!(0);
        if let Some(proof) = &pass.proof {
            assert_eq!(left, 0);
            row["phase"] = json!("Closed");
            row["nested_capacity"] = json!(true);
            row["adaptive_capacity"] = json!(true);
            row["capacity_parent"] = proof.clone();
            row["bypassed"] = json!(p.queue.len());
            row["pending"] = json!(0);
        }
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
    rows.extend(active.iter().map(|p| describe(p, None)));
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
    let mut view = view::level_view(budget_s);
    let mut gpu = None;
    let screen_pool = screen::pool();
    let prior = resume::load(&seed, &waves);
    let parents_only = env::args().any(|a| a == "--finish-parents");
    let revisit = env::args().any(|a| a == "--revisit-unknowns");
    assert!(!(parents_only && revisit));
    let algebra_only = parents_only || revisit;
    if algebra_only {
        assert!(
            !fixture
                && prior.len() == names.len()
                && deferred::Policy::level7() == deferred::Policy::Deferred
        );
    }
    let mut archived = VecDeque::new();
    let mut skipped = 0;
    let mut waiting = VecDeque::new();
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
            }
            resume::carry(&mut done, rows, &mut skipped);
            continue;
        }
        if scheduler::stopping() || Instant::now() >= deadline {
            let from = done.len();
            if from < prior.len() {
                resume::carry(&mut done, &prior[from..], &mut skipped);
            }
            break;
        }
        if let Some(rows) = prior.get(done.len()..done.len() + wave.len()) {
            if sat_only(rows) {
                if deferred::Policy::level7() == deferred::Policy::Deferred {
                    archived.push_back((i, done.len()));
                    resume::carry(&mut done, rows, &mut skipped);
                } else {
                    // Switching policy abandons pending SAT, never a proof.
                    let mut rows = rows.to_vec();
                    for row in rows.iter_mut().filter(|r| r["phase"] == "SAT") {
                        row["phase"] = json!("Open");
                        row["pending"] = json!(0);
                        row.as_object_mut().unwrap().remove("sat_pending");
                    }
                    seal_wave(i, &seed, wave, &rows, &rt.clock);
                    resume::carry(&mut done, &rows, &mut skipped);
                }
                continue;
            }
        }
        assert!(
            !algebra_only,
            "algebra replay requires a completed screening frontier"
        );
        let mut active = wave
            .iter()
            .map(|name| {
                fs::create_dir_all(format!("results/{name}")).unwrap();
                parent(name, &mut roots, fixture).with_index()
            })
            .collect::<Vec<_>>();
        let worker = gpu.get_or_insert_with(|| device::Worker::start(&active, start, deadline));
        rt.gpu = worker.refresh(&active);
        show(&mut view, &rt, start, &done, &active, "Starting", "running");
        let width = if fixture { 64 } else { TOTAL };
        let mut full = true;
        for offset in (0..width).step_by(BLOCK) {
            // The archive may already contain later blocks and prefixes.
            // Import them even if the budget expires during this wave.
            let restore_only = scheduler::stopping() || Instant::now() >= deadline;
            full &= screen::round(
                &screen_pool,
                &mut active,
                offset,
                BLOCK.min(width - offset),
                &rt.clock,
                restore_only,
            );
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
        for p in &active {
            rt.clock.file(
                &format!("results/{}/initial.json", p.name),
                serde_json::to_vec(&p.map).unwrap(),
            );
        }
        let passes = full.then(|| {
            refine(&mut active, deadline, &mut rt, |all, rt| {
                rt.gpu = worker.refresh(all);
                show(&mut view, rt, start, &done, all, "B refinement", "running");
            })
        });
        let rows = save_rows(&active, passes.as_deref(), &rt.clock);
        let finished = rows.iter().all(|p| p["pending"] == 0);
        if finished {
            seal_wave(i, &seed, wave, &rows, &rt.clock);
        } else if !fixture && sat_only(&rows) {
            for p in &mut active {
                p.index = Default::default();
                p.queue.shrink_to_fit();
            }
            waiting.push_back(SatWave {
                index: i,
                start: done.len(),
                parents: active,
                passes: passes.unwrap(),
            });
        } else {
            done.extend(rows);
            break;
        }
        done.extend(rows);
        if fixture {
            break;
        }
    }
    assert!(done.len() >= prior.len());
    let mut parents_complete = false;
    if !fixture && done.len() == names.len() && Instant::now() < deadline {
        let scheduled = done.iter().filter(|r| r["phase"] != "Closed").count();
        let queued = |rows: &[Value]| -> usize {
            rows.iter()
                .map(|r| r["sat_pending"].as_u64().unwrap_or(0) as usize)
                .sum()
        };
        let before = queued(&done);
        if parents_only {
            show(
                &mut view,
                &rt,
                start,
                &done,
                &[],
                "Parent checks",
                "running",
            );
        }
        let checked = resume::revisit(&mut done, &waves, &mut archived, &seed, &rt.clock, deadline);
        let avoided = before.checked_sub(queued(&done)).unwrap();
        rt.sat_avoided += avoided;
        if parents_only {
            let remaining = done.iter().filter(|r| r["phase"] != "Closed").count();
            parents_complete = checked == scheduled;
            println!(
                "{}",
                json!({"phase":"Parent checks","scheduled":scheduled,"checked":checked,
                "closed":scheduled-remaining,"remaining":remaining,"sat_avoided":avoided,
                "elapsed":start.elapsed().as_secs_f64()})
            );
        }
    }
    let mut algebra_complete = false;
    if revisit {
        algebra_complete = algebra::run(
            &mut done, &waves, &seed, &mut rt, &mut view, start, deadline,
        );
        skipped = skipped.checked_sub(rt.saved).unwrap();
    }
    // Admit one inherited wave per turn so a short segment can still
    // service SAT without first unpacking the entire backlog.
    let mut memo = deferred::Memo::default();
    while !algebra_only
        && sat_ready(&done, names.len(), waiting.len() + archived.len())
        && Instant::now() < deadline
        && !scheduler::stopping()
    {
        if let Some((i, offset)) = archived.pop_front() {
            let rows = &done[offset..offset + waves[i].len()];
            let Some(wave) = resume::parked(i, offset, rows, &mut roots, deadline) else {
                break;
            };
            gpu.get_or_insert_with(|| device::Worker::start(&wave.parents, start, deadline));
            // Archived grids were checked before loading prefix records.
            waiting.push_front(wave);
        }
        sat_turn(
            &mut memo,
            &mut waiting,
            &mut done,
            &waves,
            &seed,
            deadline,
            &rt.clock,
        );
        if let Some(worker) = gpu.as_mut() {
            if let Some(wave) = waiting.front() {
                rt.gpu = worker.refresh(&wave.parents);
            }
        }
        if last.elapsed() >= Duration::from_secs(10) {
            show(&mut view, &rt, start, &done, &[], "SAT", "running");
            last = Instant::now();
        }
    }
    if let Some(gpu) = gpu {
        rt.gpu = Some(gpu.finish());
    }
    rt.clock.finish();
    let hit = Path::new("results/gpu-hit.json").exists();
    let paused = scheduler::stopping() && !hit;
    let phase = if hit {
        "Verified GPU witness"
    } else if paused {
        "Paused"
    } else if fixture {
        "Fixture"
    } else if parents_complete {
        "Parent checks complete"
    } else if algebra_complete {
        "Algebra complete"
    } else if algebra_only {
        "Time budget reached"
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
    fn no_backlog_size_can_interrupt_the_algebraic_sweep() {
        let mut done = vec![json!({"phase":"SAT","pending":4}); 20];
        assert!(!sat_ready(&done, 21, 20));
        done.push(json!({"phase":"Prefixes","pending":1}));
        assert!(!sat_ready(&done, 21, 20));
        done[20] = json!({"phase":"Closed","pending":0});
        assert!(sat_ready(&done, 21, 20));
        assert!(!sat_ready(&done, 21, 0));
    }
    #[test]
    fn expired_sat_turn_preserves_old_slots_and_later_results() {
        let mut roots = Roots::new();
        let mut p = parent("0123467-221", &mut roots, false);
        p.sat_policy = deferred::Policy::Deferred;
        p.map.fill(6);
        p.map[0] = 9;
        p.sat_queue.insert(0);
        let names = vec![
            vec!["sibling".into(), p.name.clone()],
            vec!["later".to_string()],
        ];
        let sibling = json!({"name":"sibling","phase":"Closed","pending":0,"bypassed":480,"capacity_parent":{"engine":2}});
        let passes = vec![Refinement::default()];
        let later = json!({"name":"later","phase":"Closed","pending":0});
        let mut done = vec![
            sibling.clone(),
            describe(&p, Some(&passes[0])),
            later.clone(),
        ];
        let mut waiting = VecDeque::from([SatWave {
            index: 0,
            start: 0,
            parents: vec![p],
            passes,
        }]);
        let clock = checkpoint::Clock::default();
        sat_turn(
            &mut deferred::Memo::default(),
            &mut waiting,
            &mut done,
            &names,
            "seed",
            Instant::now(),
            &clock,
        );
        assert_eq!(waiting.len(), 1);
        assert_eq!(done[1]["pending"], 1);
        assert_eq!(done[0], sibling);
        assert_eq!(done[2], later);
        // An inconclusive answer ends the SAT attempt, leaving the parent open.
        waiting[0].parents[0].sat_queue.clear();
        sat_turn(
            &mut deferred::Memo::default(),
            &mut waiting,
            &mut done,
            &names,
            "seed",
            Instant::now(),
            &clock,
        );
        assert!(waiting.is_empty());
        assert_eq!(done[1]["phase"], "Open");
        assert_eq!(done[1]["pending"], 0);
        assert_eq!(done[0], sibling);
        assert_eq!(done[2], later);
    }

    #[test]
    fn pilot_uses_only_completed_sample_and_the_actual_order() {
        let mut roots = Roots::new();
        let mut p = parent("0123467-221", &mut roots, false);
        let t = compact(&p.name, &mut roots);
        for order in [[(1, 1023), (0, 1)], [(0, 1), (1, 1023)]] {
            p.plan = Mixed::fixed(&t, &order).unwrap();
            p.map.fill(7);
            let id = |i: usize, j: usize| {
                if order[0].0 == 0 {
                    i + 32 * j
                } else {
                    j + 32 * i
                }
            };
            let limit = if order[0].0 == 0 { 4 } else { 32 };
            p.map[id(0, 5)] = 9;
            p.map[id(1, 5)] = 8;
            p.map[id(0, 8)] = 5;
            p.map[id(1, 9)] = 10;
            for i in limit..limit + 3 {
                p.map[id(i, 1)] = 9;
            }
            assert_eq!(directions(&p), vec![5, 8]);
            assert!(pilot(&p, id(limit - 1, 2)));
            assert!(!pilot(&p, id(limit, 2)));
        }
    }

    #[test]
    fn sparse_rows_can_bypass_pending_prefixes_only_with_a_replayable_proof() {
        let mut p = parent("0123467-221", &mut Roots::new(), false);
        // This historical synthetic grid is tied to these masks.
        p.plan = Mixed::fixed(&compact(&p.name, &mut Roots::new()), &[(1, 1023), (0, 1)]).unwrap();
        // Synthetic premises model a completed pilot and sparse suffix.
        // Include a row with two surviving directions and over 64 holes.
        p.map.fill(6);
        p.map[2] = 9;
        p.map[6 * 32] = 9;
        p.map[6 * 32 + 2] = 5;
        for i in 32..98 {
            p.map[32 * i + 2] = 7;
            p.queue.push_back(32 * i + 2);
        }
        let snapshot = p.map.clone();
        assert!(capacity::parent(&p.plan, &p.map).is_none());
        assert!(capacity::adaptive_parent(&p.plan, &p.map, Some(Instant::now())).is_none());
        let mut rt = scheduler::Runtime::default();
        let pass = refine(
            std::slice::from_mut(&mut p),
            Instant::now() + Duration::from_secs(10),
            &mut rt,
            |_, _| {},
        )
        .pop()
        .unwrap();
        let row = describe(&p, Some(&pass));
        assert_eq!(row["phase"], "Closed");
        assert_eq!(row["bypassed"], 66);
        assert_eq!(row["pending"], 0);
        assert_eq!(row["cuts"], TOTAL - 69);
        assert_eq!(p.map, snapshot);
        assert_eq!(rt.saved, 0);
        assert_eq!(pass.proof, capacity::adaptive_parent(&p.plan, &p.map, None));
        p.map[32 * 32..33 * 32].fill(7);
        assert!(capacity::adaptive_parent(&p.plan, &p.map, None).is_none());
        let open = describe(&p, Some(&Refinement::default()));
        assert_eq!(open["phase"], "Prefixes");
        assert_eq!(open["bypassed"], 0);
    }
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
        let s = describe(&p, None);
        assert_eq!(s["phase"], "Screening");
        assert_eq!(s["pending"], 8191);
        assert_eq!(s["cuts"], 0);
        assert_eq!(s["direct_models"], 1);
    }
}
