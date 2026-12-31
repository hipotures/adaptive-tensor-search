//! Optional algebra-only pass over complete archived grids. Retain the
//! original SAT attempts, including UNKNOWN. Workers read immutable pack
//! descriptors. Only the coordinator writes new proofs and wave receipts.
use super::*;
use capacity::revisit::{self, Method};
use std::sync::{atomic::AtomicUsize, mpsc};

#[derive(Default, Serialize)]
struct Metrics {
    records: usize,
    pending: usize,
    closures: usize,
    historical: usize,
    leaves: usize,
    indexed: usize,
    collisions: usize,
    identical: usize,
    equivalent: usize,
    support: usize,
    four: usize,
    models: usize,
    // Direct searches only. Time is summed over workers, excluding cache hits.
    support_calls: usize,
    support_models: usize,
    support_us: u64,
    four_calls: usize,
    four_models: usize,
    four_us: u64,
    flips: usize,
    unknown: usize,
}
struct Outcome {
    parent: usize,
    id: usize,
    pending: bool,
    historical: bool,
    width: usize,
    proof: Option<Vec<u8>>,
    metrics: Metrics,
}

// Keep only original proofs, never chains of GL references. A cache
// miss costs a fresh search. Release the lock before any linear algebra.
type Cache = std::sync::Mutex<HashMap<Vec<usize>, Vec<(TensorF2, Decision, Method)>>>;
fn solve(t: &TensorF2, end: Instant, m: &mut Metrics, cache: &Cache) -> Option<Method> {
    use reduce::equivalence;
    if t.dims[2] != 13 {
        return search(t, end, m, &mut None);
    }
    let key = equivalence::signature(t)?;
    m.indexed += 1;
    let entries = cache.lock().unwrap().get(&key).cloned().unwrap_or_default();
    for (src, d, method) in entries {
        if t == &src {
            m.identical += 1
        } else {
            m.collisions += 1
        }
        let Some(maps) = equivalence::find(&src, t) else {
            continue;
        };
        assert!(equivalence::verify(&src, t, &maps));
        m.leaves += 1;
        if t != &src {
            m.equivalent += 1
        }
        if let Decision::VerifiedModel(w) = d {
            let lifted = w
                .into_iter()
                .map(|term| {
                    std::array::from_fn(|i| {
                        maps[i].iter().enumerate().fold(0u32, |v, (j, r)| {
                            v | (((r & term[i]).count_ones() & 1) << j)
                        })
                    })
                })
                .collect::<Vec<_>>();
            assert!(lifted.len() <= 17 && t.verified(&lifted));
            m.models += 1;
            return None;
        }
        assert_eq!(d, Decision::Excluded);
        return Some(if t == &src {
            method
        } else {
            Method::Equivalent {
                bits: src.bits,
                maps,
                four: method == Method::Four,
            }
        });
    }
    let mut model = None;
    let result = search(t, end, m, &mut model);
    if result.is_some() || model.is_some() {
        let mut table = cache.lock().unwrap();
        if table.len() < 16384 {
            let slot = table.entry(key).or_default();
            if slot.len() < 3 && !slot.iter().any(|e| &e.0 == t) {
                slot.push((
                    t.clone(),
                    model.map_or(Decision::Excluded, Decision::VerifiedModel),
                    result.clone().unwrap_or(Method::Support),
                ));
            }
        }
    }
    result
}

fn search(
    t: &TensorF2,
    deadline: Instant,
    m: &mut Metrics,
    model: &mut Option<Vec<Triple>>,
) -> Option<Method> {
    let deadline = deadline.min(Instant::now() + Duration::from_secs(2));
    let stopped = || Instant::now() >= deadline || STOP.load(Ordering::Relaxed);
    m.leaves += 1;
    let [a, b, c] = t.dims;
    if c != 13 || a * b > 64 || a.max(b) > 10 {
        m.unknown += 1;
        return None;
    }
    if let Some(w) = tree().flip_model(t, 17, 4096, stopped) {
        *model = Some(w);
        m.flips += 1;
        m.models += 1;
        return None;
    }
    let first = Instant::now() + Duration::from_millis(1200);
    for method in [Method::Support, Method::Four] {
        let until = if method == Method::Support {
            first.min(deadline)
        } else {
            deadline
        };
        if stopped() {
            break;
        }
        let started = Instant::now();
        let decision = method.check(t, || stopped() || Instant::now() >= until);
        let us = started.elapsed().as_micros() as u64;
        let found = usize::from(matches!(decision, Decision::VerifiedModel(_)));
        if method == Method::Four {
            m.four_calls += 1;
            m.four_models += found;
            m.four_us += us;
        } else {
            m.support_calls += 1;
            m.support_models += found;
            m.support_us += us;
        }
        match decision {
            Decision::VerifiedModel(w) => {
                assert!(w.len() <= 17 && t.verified(&w));
                *model = Some(w);
                m.models += 1;
                return None;
            }
            Decision::Excluded => {
                if method == Method::Support {
                    m.support += 1
                } else {
                    m.four += 1
                }
                return Some(method);
            }
            Decision::Unresolved => {}
        }
    }
    m.unknown += 1;
    None
}

fn evaluate(
    cache: &Cache,
    p: &Parent,
    parent: usize,
    id: usize,
    deep: bool,
    deadline: Instant,
) -> Outcome {
    let mut r = p.prefix(id);
    assert_eq!(p.map[id], status(&r));
    let pending = r.remaining_sat().is_some();
    let historical = r
        .attempts
        .iter()
        .any(|a| a.sat.iter().any(|s| !s.excluded() && s.model.is_none()));
    let width = r
        .attempts
        .iter()
        .map(|a| a.outstanding.len() + a.models.len())
        .min()
        .unwrap();
    let mut metrics = Metrics::default();
    let started = Instant::now();
    let end = if deep {
        deadline.min(started + Duration::from_secs(6))
    } else {
        deadline
    };
    let mut proof = None;
    if deep
        || r.attempts
            .iter()
            .any(|a| a.outstanding.len() <= 16 && a.models.len() <= 8)
    {
        let (t, axis) = p.image(id);
        assert_eq!(r.axis, axis);
        if revisit::resolve(
            &t,
            &mut r,
            deep,
            |q| solve(q, end, &mut metrics, cache),
            || Instant::now() >= end || STOP.load(Ordering::Relaxed),
        ) {
            assert_eq!(status(&r), 6);
            r.ms += started.elapsed().as_millis() as u64;
            proof = Some(compact::encode(&r, false));
        }
    }
    Outcome {
        parent,
        id,
        pending,
        historical,
        width,
        proof,
        metrics,
    }
}

fn prefix_deadline(start: Instant, deadline: Instant) -> Instant {
    deadline - ((deadline - start) / 10).min(Duration::from_secs(30))
}

// Workers read the post-pass maps. Only the coordinator publishes proofs.
fn check_parents(
    dirty: &[usize],
    source: &[(usize, Parent)],
    maps: &[Vec<u8>],
    deadline: Instant,
) -> BTreeMap<usize, (Option<Value>, u64)> {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let work = || {
            let mut out = vec![];
            while Instant::now() < deadline && !scheduler::stopping() {
                let Some(&j) = dirty.get(next.fetch_add(1, Ordering::Relaxed)) else {
                    break;
                };
                let time = Instant::now();
                let proof = capacity::cross_parent(&source[j].1.plan, &maps[j], Some(deadline));
                if proof.is_none() && (Instant::now() >= deadline || scheduler::stopping()) {
                    break;
                }
                out.push((j, (proof, time.elapsed().as_millis() as u64)));
            }
            out
        };
        (0..threads().min(dirty.len()))
            .map(|_| scope.spawn(work))
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect()
    })
}

pub(super) fn run(
    rows: &mut [Value],
    waves: &[Vec<String>],
    seed: &str,
    rt: &mut scheduler::Runtime,
    view: &mut view::View,
    start: Instant,
    deadline: Instant,
) -> bool {
    let mut roots = Roots::new();
    let mut source = vec![];
    let mut jobs = vec![];
    let mut maps = vec![];
    let mut last = Instant::now();
    show(view, rt, start, rows, &[], "Algebra", "running");
    for (offset, row) in rows.iter().enumerate() {
        if row["phase"] == "Closed" {
            continue;
        }
        assert!(row["phase"] == "Open" || row["phase"] == "SAT");
        let name = row["name"].as_str().unwrap();
        let mut p = parent(name, &mut roots, false).with_index();
        p.map = serde_json::from_value(read(&format!("results/{name}/map.json"))).unwrap();
        assert_eq!(row["stages"], json!(p.plan.stages()));
        assert_eq!(p.map.len(), p.plan.branches());
        assert_eq!(
            row["cuts"],
            p.map.iter().filter(|&&s| matches!(s, 1..=4 | 6)).count()
        );
        assert_eq!(row["pending"], row["sat_pending"]);
        let mut n = 0;
        for (id, &s) in p.map.iter().enumerate() {
            if matches!(s, 8 | 9) {
                assert!(p.has_prefix(id));
                jobs.push((n, source.len(), id));
                n += 1;
            }
        }
        assert_eq!(row["stats"]["deferred"], n);
        maps.push(p.map.clone());
        source.push((offset, p));
    }
    jobs.sort_unstable();
    rt.workers = threads();
    rt.tasks = vec![0; rt.workers];
    let mut changed = std::collections::BTreeSet::new();
    let mut stats = Metrics::default();
    let cache = &Cache::default();
    let mut complete = false;
    for deep in [false, true] {
        let phase = if deep { "RQ" } else { "Capacity" };
        let end = if deep {
            prefix_deadline(start, deadline)
        } else {
            start + (deadline - start) / 2
        };
        let next = AtomicUsize::new(0);
        let mut later = vec![];
        let (tx, rx) = mpsc::sync_channel(threads() * 2);
        let mut dirty = std::collections::BTreeSet::new();
        let before = stats.records;
        std::thread::scope(|scope| {
            for worker in 0..threads() {
                let tx = tx.clone();
                let (next, jobs, source) = (&next, &jobs, &source);
                scope.spawn(move || {
                    while Instant::now() < end && !scheduler::stopping() {
                        let Some(&(_, j, id)) = jobs.get(next.fetch_add(1, Ordering::Relaxed))
                        else {
                            break;
                        };
                        let result = evaluate(cache, &source[j].1, j, id, deep, end);
                        if tx.send((worker, result)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            for (worker, o) in rx {
                let j = o.parent;
                let (offset, p) = &source[j];
                let row = &mut rows[*offset];
                stats.records += 1;
                stats.pending += usize::from(o.pending);
                stats.historical += usize::from(o.historical);
                stats.leaves += o.metrics.leaves;
                stats.indexed += o.metrics.indexed;
                stats.collisions += o.metrics.collisions;
                stats.identical += o.metrics.identical;
                stats.equivalent += o.metrics.equivalent;
                stats.models += o.metrics.models;
                stats.flips += o.metrics.flips;
                stats.support += o.metrics.support;
                stats.four += o.metrics.four;
                stats.support_calls += o.metrics.support_calls;
                stats.support_models += o.metrics.support_models;
                stats.support_us += o.metrics.support_us;
                stats.four_calls += o.metrics.four_calls;
                stats.four_models += o.metrics.four_models;
                stats.four_us += o.metrics.four_us;
                stats.unknown += o.metrics.unknown;
                if let Some(bytes) = o.proof {
                    assert!(matches!(maps[j][o.id], 8 | 9));
                    maps[j][o.id] = 6;
                    rt.clock.encoded_prefix(&p.name, o.id, bytes);
                    rt.tasks[worker] += 1;
                    rt.saved += 1;
                    stats.closures += 1;
                    dirty.insert(j);
                    changed.insert(*offset);
                    row["capacity_ids"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!(o.id));
                    row["cuts"] = json!(row["cuts"].as_u64().unwrap() + 1);
                    row["stats"]["deferred"] = json!(row["stats"]["deferred"]
                        .as_u64()
                        .unwrap()
                        .checked_sub(1)
                        .unwrap());
                    if o.pending {
                        rt.sat_avoided += 1;
                        let n = row["sat_pending"].as_u64().unwrap().checked_sub(1).unwrap();
                        row["sat_pending"] = json!(n);
                        row["pending"] = json!(n);
                        if n == 0 {
                            row["phase"] = json!("Open")
                        }
                    }
                } else if !deep {
                    later.push((o.width, j, o.id))
                }
                if last.elapsed() >= Duration::from_secs(10) {
                    show(view, rt, start, rows, &[], phase, "running");
                    println!(
                        "{}",
                        json!({"phase":phase,"elapsed":start.elapsed().as_secs(),"metrics":stats})
                    );
                    last = Instant::now();
                }
            }
        });
        // Do not discard unvisited records at the soft first-pass limit.
        if !deep {
            later.extend_from_slice(&jobs[next.load(Ordering::Relaxed).min(jobs.len())..]);
        }
        let dirty = dirty.into_iter().collect::<Vec<_>>();
        let mut checks = check_parents(&dirty, &source, &maps, deadline);
        let checked = checks.len();
        complete = deep
            && Instant::now() < end
            && stats.records - before == jobs.len()
            && checked == dirty.len();
        for &j in &dirty {
            let (offset, p) = &source[j];
            let row = &mut rows[*offset];
            let map = &maps[j];
            rt.clock.file(
                &format!("results/{}/map.json", p.name),
                serde_json::to_vec(map).unwrap(),
            );
            let proof = checks.remove(&j).and_then(|(proof, ms)| {
                row["parent_checks"] = json!(row["parent_checks"].as_u64().unwrap() + 1);
                row["parent_check_ms"] = json!(row["parent_check_ms"].as_u64().unwrap() + ms);
                proof
            });
            if proof.is_some() || row["cuts"] == map.len() {
                rt.sat_avoided += row["pending"].as_u64().unwrap() as usize;
                row["phase"] = json!("Closed");
                row["pending"] = json!(0);
                row["sat_pending"] = json!(0);
                if let Some(proof) = proof {
                    row["capacity_parent"] = proof;
                    row["nested_capacity"] = json!(true);
                    row["adaptive_capacity"] = json!(true);
                }
            }
        }
        println!(
            "{}",
            json!({"phase":phase,"elapsed":start.elapsed().as_secs_f64(),"totals":stats,"scheduled":jobs.len(),
                "parents_scheduled":dirty.len(),"parents_checked":checked})
        );
        if deep || scheduler::stopping() {
            break;
        }
        later.retain(|&(_, j, _)| rows[source[j].0]["phase"] != "Closed");
        later.sort_unstable();
        jobs = later;
    }
    let mut offset = 0;
    for (i, wave) in waves.iter().enumerate() {
        let group = &rows[offset..offset + wave.len()];
        if changed.range(offset..offset + wave.len()).next().is_some()
            && group.iter().all(|r| r["pending"] == 0)
        {
            seal_wave(i, seed, wave, group, &rt.clock)
        }
        offset += wave.len();
    }
    complete
}

#[test]
fn parent_reserve_scales_with_the_segment() {
    let start = Instant::now();
    for (seconds, millis) in [(1, 100), (287, 28_700), (3587, 30_000)] {
        let end = start + Duration::from_secs(seconds);
        assert_eq!(
            end - prefix_deadline(start, end),
            Duration::from_millis(millis)
        );
    }
}
