//! Unrestricted, node-local implications. Counts from different attempts
//! never substitute for a proof about a specific kernel.
mod residual;
mod retry;
pub(super) mod revisit;
use super::*;
use reduce::capacity::{Capacity, Cut};

const CHECKS: usize = 32;

fn proof(cut: Cut) -> Value {
    let facts: Vec<_> = cut
        .premises
        .iter()
        .map(|e| json!([e.mask, e.index, e.kernel, e.cap]))
        .collect();
    json!({"mask":cut.mask, "rank":cut.rank, "premises":facts})
}

fn reducer() -> ReductionTree {
    ReductionTree {
        config: ReductionConfig::default(),
    }
}

/// Every recorded premise comes from a specific algebraic row. Inherited
/// gaps and SAT answers provide no premises. During replay check that the
/// rows belong to the regenerated quotient tensors.
pub fn prefix(t: &TensorF2, axis: usize, attempts: &[Attempt], replay: bool) -> Option<Value> {
    let plan = Mixed::fixed(t, &[(axis, attempts.first()?.stage.1)])?;
    let mut bounds = Capacity::new(&plan, 18)?;
    for a in attempts {
        let p = Mixed::fixed(t, &[(axis, a.stage.1)])?;
        assert_eq!(a.stage, p.stages()[0]);
        assert_eq!(a.size, p.branches());
        assert_eq!(a.inputs.len(), a.checks.len());
        let mut seen = vec![false; a.size];
        for (r, hash) in a.checks.iter().zip(&a.inputs) {
            assert!(!std::mem::replace(&mut seen[r.id], true));
            if replay {
                assert_eq!(hash, &fingerprint(&p.child(r.id)?));
            }
            if r.cut() {
                assert!(r.model.is_none());
                assert!(bounds.record(&p, r.id, 17));
            }
        }
    }
    let cut = bounds.inspect(&reducer(), CHECKS)?;
    // Verify the exact child references, including the tighter rechecks.
    assert!(cut.check(&plan, 18, |p, e| {
        if e.cap == 17
            && attempts.iter().any(|a| {
                a.stage == p.stages()[0] && a.checks.iter().any(|r| r.id == e.index && r.cut())
            })
        {
            return true;
        }
        e.cap <= 17
            && reducer()
                .inspect(&p.child(e.index).unwrap(), e.cap)
                .decision
                == Decision::Excluded
    }));
    Some(proof(cut))
}

// A local prefix witness blocks a cut. It is never a parent witness.
#[derive(Serialize, Deserialize, PartialEq, Debug)]
pub struct Witness {
    input: Value,
    terms: Vec<Triple>,
    source: Value,
}
impl Witness {
    pub fn check(&self, t: &TensorF2) {
        assert_eq!(self.input, tensor(t));
        assert!(self.terms.len() <= 18 && t.verified(&self.terms));
    }
}

// Only hard prefixes reach this pass. Every exclusion refers to the full
// prefix, independently of any failed fixed-model lifts.
pub fn stronger(t: &TensorF2, attempts: &[Attempt]) -> (Option<Value>, Option<Witness>) {
    let found = |terms, source| {
        let w = Witness {
            input: tensor(t),
            terms,
            source,
        };
        w.check(t);
        (None, Some(w))
    };
    let axis = (0..3).min_by_key(|&a| t.dims[a]).unwrap();
    let (decision, stats, lp) = reduce::profile::resolve(t, axis, 18, 512, 4096);
    if let Some(c) = lp.certificate {
        assert!(c.verify(t, 18));
        return (Some(json!({"axis":axis,"weights":c.weights})), None);
    }
    match decision {
        Decision::Excluded => {
            return (
                Some(json!({"axis":axis,"profile_nodes":stats.visited,"profiles":stats.profiles})),
                None,
            );
        }
        Decision::VerifiedModel(w) => return found(w, json!({"profile_axis":axis})),
        Decision::Unresolved => (),
    }
    for a in attempts {
        let (mode, h, _) = a.stage;
        let p = Mixed::fixed(t, &[(mode, h)]).unwrap();
        for r in a.checks.iter().filter(|r| r.model.is_some()).take(CHECKS) {
            if let reduce::lift::Lift::Verified(w) =
                reduce::lift::model(t, &p, r.id, r.model.as_ref().unwrap(), 18, 1 << 17)
            {
                return found(w, json!({"stage":a.stage,"index":r.id}));
            }
        }
    }
    if let Some(p) = Mixed::fixed(t, &[(axis, 1)]) {
        match reduce::lift::cover(t, &p, 18, &reducer(), 4096, 4096) {
            Decision::VerifiedModel(w) => return found(w, json!({"cover_axis":axis})),
            Decision::Excluded => return (Some(json!({"axis":axis,"lift_cover":1})), None),
            Decision::Unresolved => (),
        }
    }
    (None, None)
}

/// Upgrade only deferred covers without a SAT history. Engine 2 records
/// completion of this pass, including the case where no proof was found.
pub fn before_sat(t: &TensorF2, r: &mut Record) -> bool {
    if r.engine != 1 || r.remaining_sat().is_none() || r.attempts.iter().any(|a| !a.sat.is_empty())
    {
        return false;
    }
    let j = r.remaining_sat().unwrap();
    let mut proved = vec![];
    r.capacity = retry::collect(t, r, &mut proved);
    if r.capacity.is_none() {
        for i in proved {
            r.attempts[j].algebra.insert(i, leaves::Leaf::RetryV1);
        }
    }
    r.engine = 2;
    true
}

pub fn replay_prefix(t: &TensorF2, axis: usize, r: &Record) -> (Option<Value>, Option<Witness>) {
    let run = || recompute_prefix(t, axis, &r.attempts);
    match r.engine {
        0 => reduce::with_legacy_search(run),
        1 => run(),
        2 => (retry::prove(t, r), None),
        3 => (revisit::replay(t,r), None),
        _ => panic!("unsupported prefix engine"),
    }
}

fn recompute_prefix(
    t: &TensorF2,
    axis: usize,
    attempts: &[Attempt],
) -> (Option<Value>, Option<Witness>) {
    let cut = prefix(t, axis, attempts, true);
    if cut.is_none() && attempts.len() == 1 + EXTRA {
        stronger(t, attempts)
    } else {
        (cut, None)
    }
}

fn cut(state: u8) -> bool {
    matches!(state, 1..=4 | 6)
}

/// Maps are always A-fast even when the first substitution is on B.
fn cell(plan: &Mixed, i: usize, j: usize) -> usize {
    match plan.stages() {
        [(0, _, bits), (1, _, _)] => i + (j << *bits),
        [(1, _, _), (0, _, bits)] => j + (i << *bits),
        _ => panic!("expected an AB or BA plan"),
    }
}

/// The proof refers to the current map. Never backfill any missing cells.
pub fn parent(plan: &Mixed, map: &[u8]) -> Option<Value> {
    version(nested(plan, map, false, None))
}

/// A separate replay mode keeps archived parent decisions reproducible.
/// The outer pass can visit every row, each with a bounded inner search.
pub fn adaptive_parent(plan: &Mixed, map: &[u8], deadline: Option<Instant>) -> Option<Value> {
    cross_parent(plan, map, deadline).or_else(|| adaptive_v2(plan, map, deadline))
}

pub(super) fn cross_parent(plan: &Mixed, map: &[u8], deadline: Option<Instant>) -> Option<Value> {
    assert_eq!(map.len(), plan.branches());
    if !map.iter().any(|&s| !cut(s)) || !map.iter().any(|&s| cut(s)) {
        return None;
    }
    let c = plan.cross_cut(
        20,
        |i, j| cut(map[cell(plan, i, j)]),
        || deadline.is_some_and(|end| Instant::now() >= end || scheduler::stopping()),
    );
    let Some(c) = c else {
        return plan
            .profile_cut(
                20,
                |i, j| cut(map[cell(plan, i, j)]),
                || deadline.is_some_and(|d| Instant::now() >= d || scheduler::stopping()),
            )
            .map(|rule| json!({"engine":4,"rule":rule}));
    };
    // The audit reconstructs all cell premises and reruns the fixed point.
    // These deductions never modify the grid or certify individual cells.
    Some(json!({"engine":3,"rule":c.rule,"axis":c.axis,
        "required":c.required,"available":c.available}))
}

// Keep engine 5 separate from engines 3 and 4 so archived decisions
// retain their original deterministic replay path. The grid is immutable.
fn triples(
    plan: &Mixed,
    map: &[u8],
    cap: usize,
    deadline: Option<Instant>,
) -> reduce::capacity::TripleReport {
    assert_eq!(map.len(), plan.branches());
    plan.triple_cut(
        cap,
        |i, j| cut(map[cell(plan, i, j)]),
        || deadline.is_some_and(|end| Instant::now() >= end || scheduler::stopping()),
    )
}

fn certificate(report: &reduce::capacity::TripleReport) -> Option<Value> {
    let rule = report.proof.as_ref()?;
    Some(
        json!({"engine":5,"rule":rule,"triples":report.triples,"spans":report.spans,
                "rejected":report.rejected,"joint":report.joint,
                "joint_rejected":report.joint_rejected,"removed":report.removed}),
    )
}

#[cfg(feature = "gpu")]
pub(super) fn revisit_parent(p: &Parent, map: &[u8], deadline: Instant) -> Option<Value> {
    cross_parent(&p.plan, map, Some(deadline)).or_else(|| {
        let start = Instant::now();
        let r = triples(&p.plan, map, 20, Some(deadline));
        println!(
            "{}",
            json!({"phase":"Triple neighborhoods","parent":p.name,"classes":r.classes,
            "triples":r.triples,"spans":r.spans,"rejected":r.rejected,"joint":r.joint,
            "joint_rejected":r.joint_rejected,"removed":r.removed,"limited":r.limited,
            "rule":r.proof,"ms":start.elapsed().as_millis()})
        );
        certificate(&r)
    })
}

fn adaptive_v2(plan: &Mixed, map: &[u8], deadline: Option<Instant>) -> Option<Value> {
    let mut data = nested(plan, map, true, deadline)
        .or_else(|| residual::parent(plan, map, deadline, true))?;
    data["engine"] = json!(2);
    Some(data)
}
fn version(mut data: Option<Value>) -> Option<Value> {
    data.as_mut()?["engine"] = json!(1);
    data
}

fn nested(plan: &Mixed, map: &[u8], adaptive: bool, deadline: Option<Instant>) -> Option<Value> {
    assert_eq!(map.len(), plan.branches());
    let remaining = map.iter().filter(|&&s| !cut(s)).count();
    if remaining == 0 || (!adaptive && remaining > 64) {
        return None;
    }
    let first = plan.first()?;
    assert_eq!(
        first.branches(),
        if plan.stages()[0].0 == 0 {
            32
        } else {
            plan.branches() / 32
        }
    );
    let mut outer = Capacity::new(&first, 20)?;
    for i in 0..first.branches() {
        if let Some(p) = plan.second(i) {
            if (0..p.branches()).all(|j| cut(map[cell(plan, i, j)])) {
                assert!(outer.record(&first, i, 19));
            }
        }
    }
    let mut details = BTreeMap::new();
    let budget = if adaptive {
        first.branches().max(CHECKS)
    } else {
        CHECKS
    };
    let result = outer.refine_nested(budget, |p, i, g| {
        if deadline.is_some_and(|end| Instant::now() >= end || scheduler::stopping()) {
            return false;
        }
        // Avoid a full cap-19 search on hundreds of sparse rows. The
        // inner proof can often go straight to caps 15 through 17.
        if (remaining <= 64 || g < 19)
            && reducer().inspect(&p.child(i).unwrap(), g).decision == Decision::Excluded
        {
            details.insert(i, json!({"cap":g,"direct":true}));
            return true;
        }
        let Some(next) = plan.second(i) else {
            return false;
        };
        let Some(mut inner) = Capacity::new(&next, g) else {
            return false;
        };
        for j in 0..next.branches() {
            if cut(map[cell(plan, i, j)]) {
                assert!(inner.record(&next, j, 18));
            }
        }
        if let Some(c) = inner.inspect(&reducer(), CHECKS) {
            assert!(c.check(&next, g, |q, e| {
                if e.cap == 18 && cut(map[cell(plan, i, e.index)]) {
                    true
                } else {
                    e.cap <= 18
                        && reducer()
                            .inspect(&q.child(e.index).unwrap(), e.cap)
                            .decision
                            == Decision::Excluded
                }
            }));
            let mut inner_proof = proof(c);
            if adaptive {
                // Replay derives the cap-18 premises from this exact map.
                // Serialize only the tighter checks for each sparse row.
                inner_proof["premises"]
                    .as_array_mut()
                    .unwrap()
                    .retain(|e| e[3] != 18);
                inner_proof["uses_grid"] = json!(true);
            }
            details.insert(i, json!({"cap":g,"inner":inner_proof}));
            true
        } else {
            false
        }
    })?;
    assert!(result.check(&first, 20, |_, e| {
        if let Some(v) = details.get(&e.index) {
            return v["cap"] == e.cap;
        }
        e.cap == 19
            && plan
                .second(e.index)
                .is_some_and(|p| (0..p.branches()).all(|j| cut(map[cell(plan, e.index, j)])))
    }));
    Some(json!({"outer":proof(result),"rows":details}))
}

pub(super) fn check_parent(p: &Parent, map: &[u8], data: &Value) -> Option<Value> {
    let adaptive = data["adaptive_capacity"] == true;
    let nested = if data["capacity_parent"]["engine"] == 5 {
        assert!(adaptive);
        certificate(&triples(&p.plan, map, 20, None))
    } else if matches!(data["capacity_parent"]["engine"].as_u64(), Some(3 | 4)) {
        assert!(adaptive);
        cross_parent(&p.plan, map, None)
    } else if data["capacity_parent"]["engine"] == 2 {
        assert!(adaptive);
        adaptive_v2(&p.plan, map, None)
    } else if data["capacity_parent"]["engine"] == 1 {
        if adaptive {
            version(
                nested(&p.plan, map, true, None)
                    .or_else(|| residual::parent(&p.plan, map, None, false)),
            )
        } else {
            parent(&p.plan, map)
        }
    } else if data["nested_capacity"] == true || !data["capacity_parent"].is_null() {
        reduce::with_legacy_search(|| nested(&p.plan, map, adaptive, None))
    } else if adaptive {
        adaptive_parent(&p.plan, map, None)
    } else {
        parent(&p.plan, map)
    };
    if let Some(old) = data.get("capacity_parent") {
        // Older runs can gain a new proof on replay. A previously
        // established proof must still match.
        if !old.is_null() || data["nested_capacity"] == true {
            assert_eq!(old, &json!(nested));
        }
    }
    nested
}

/// Read-only replay. Archived cuts remain premises. Reconstruct the masks,
/// tensors and child fingerprints and re-evaluate every tightened cap.
pub fn replay(parents: &[Parent]) {
    let summary = read("results/summary.json");
    let mut rows = vec![];
    for source in parents {
        let p = &source.clone().with_index();
        let dir = format!("results/{}", p.name);
        let map: Vec<u8> = serde_json::from_value(read(&format!("{dir}/map.json"))).unwrap();
        let data = summary["parents"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == p.name)
            .unwrap();
        assert_eq!(data["cuts"], map.iter().filter(|&&s| cut(s)).count());
        let mut derived = BTreeMap::new();
        let mut models = BTreeMap::new();
        let mut open = vec![];
        let saved: std::collections::BTreeSet<usize> =
            serde_json::from_value(data.get("capacity_ids").cloned().unwrap_or(json!([]))).unwrap();
        assert!(saved.iter().all(|&id| map.get(id) == Some(&6)));
        for (id, &state) in map.iter().enumerate() {
            if !matches!(state, 8 | 9) && !saved.contains(&id) {
                continue;
            }
            if !p.has_prefix(id) && state == 8 && p.map[id] == 8 {
                continue;
            }
            let r = p.prefix(id);
            let (t, axes) = p.image_axes(id);
            a16::check_axis(p, &t, axes, &r);
            let axis = r.axis;
            assert_eq!(
                (&r.name, r.id, r.axis, &r.hash),
                (&p.name, id, axis, &fingerprint(&t))
            );
            assert_eq!(status(&r), state);
            let (result, model) = replay_prefix(&t, axis, &r);
            if let Some(w) = r.prefix_model {
                w.check(&t);
                assert!(result.is_none());
                models.insert(id, w);
                continue;
            }
            if saved.contains(&id) {
                assert!(r.capacity.is_some());
                assert_eq!(result, r.capacity);
            }
            if let Some(proof) = result {
                derived.insert(id, proof);
            } else if let Some(w) = model {
                models.insert(id, w);
            } else {
                open.push(id);
            }
        }
        let nested = check_parent(p, &map, data);
        rows.push(json!({"name":p.name,"prefixes":derived,"prefix_models":models,"open":open,"capacity_parent":nested}));
    }
    println!(
        "{}",
        json!({"conditional_on_archived_exclusions":true,"parents":rows})
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triple_replay_requires_the_original_a_fast_grid() {
        let mut t = TensorF2::zero([4, 4, 4]);
        for v in [1, 2, 4, 8, 15] {
            t.toggle([v, v, v]);
        }
        for axis in 0..=1 {
            let plan = Mixed::fixed(&t, &[(axis, 15), (1 - axis, 15)]).unwrap();
            let mut map = vec![9; 64];
            for i in 0..8 {
                for j in 0..8 {
                    if (i + 8 - j) % 8 >= 4 {
                        let q = plan.child(i + 8 * j).unwrap();
                        assert!(q.dims.iter().any(|&d| d > 1));
                        map[cell(&plan, i, j)] = 6;
                    }
                }
            }
            let cert = certificate(&triples(&plan, &map, 3, None)).unwrap();
            assert_eq!(cert["engine"], 5);
            assert_eq!(cert, certificate(&triples(&plan, &map, 3, None)).unwrap());
            assert!(certificate(&triples(&plan, &map, 3, Some(Instant::now()))).is_none());
            map.fill(9);
            // A different proof can exist, but the original transcript must change.
            assert_ne!(Some(cert), certificate(&triples(&plan, &map, 3, None)));
        }
    }

    #[test]
    fn five_sparse_rows_under_a_rank_one_outer_contraction() {
        let orbit = "0123467";
        let root = reduction::discover_root(&tree::Problem::new(orbit), 4096).unwrap();
        let (t, r) = prior::replay(orbit, &root, 3417);
        let prep = centroid::prepare(&t, r, 256);
        assert!(prep.removed.is_empty());
        let plan = reduce::mixed::discover(&prep.remaining.unwrap().tensor, r, 2, 4).unwrap();
        assert_eq!(plan.stages(), &[(1, 1023, 9), (0, 1, 5)]);
        // Supply the historical negative cells as premises only.
        let mut map = vec![6; TOTAL];
        let rows = [6, 7, 146, 150, 194];
        for i in rows {
            map[32 * i] = 9;
        }
        let certificate = parent(&plan, &map).unwrap();
        assert_eq!(certificate["outer"]["rank"], 1);
        for i in rows {
            let row = &certificate["rows"][i.to_string()];
            assert_eq!(row["cap"], 19);
            assert_eq!(row["inner"]["rank"], 4);
            assert_eq!(row["inner"]["premises"][0][3], 15);
            assert_eq!(map[32 * i], 9);
        }
        map[192..224].fill(7);
        assert!(parent(&plan, &map).is_none());
    }

    #[test]
    fn local_model_and_one_exclusion_force_a_tighter_cap() {
        let mut t = TensorF2::zero([2, 19, 19]);
        for j in 0..19 {
            t.toggle([if j < 2 { 1 } else { 2 }, 1 << j, 1 << j]);
        }
        let p = Mixed::fixed(&t, &[(0, 1)]).unwrap();
        let a = attempt(
            &p,
            17,
            None,
            &mut PrefixCache::new(&p, 17, &cache::Leaves::new()),
        );
        assert_eq!(a.models, vec![0]);
        assert!(!a.closed());
        let mut attempts = vec![a];
        let saved = prefix(&t, 0, &attempts, false).unwrap();
        assert_eq!(saved["rank"], 2);
        assert_eq!(saved["premises"][0][3], 16);
        assert_eq!(prefix(&t, 0, &attempts, true).unwrap(), saved);
        // Unknowns and omitted inherited cells carry no negative evidence.
        attempts[0].checks[1].reason = "nodes".into();
        assert!(prefix(&t, 0, &attempts, true).is_none());
        attempts[0].checks.pop();
        attempts[0].inputs.pop();
        attempts[0].inherited = 1;
        assert!(prefix(&t, 0, &attempts, true).is_none());
    }
}

#[test]
fn cross_grid_keeps_a_fast_in_both_orders() {
    let mut t = TensorF2::zero([3, 4, 4]);
    for term in [[1, 1, 1], [1, 2, 2], [2, 4, 4], [4, 8, 8]] {
        t.toggle(term);
    }
    let ab = Mixed::fixed(&t, &[(0, 1), (1, 1)]).unwrap();
    let ba = Mixed::fixed(&t, &[(1, 1), (0, 1)]).unwrap();
    for a in 0..4 {
        for b in 0..8 {
            assert_eq!(cell(&ab, a, b), a + 4 * b);
            assert_eq!(cell(&ba, b, a), a + 4 * b);
        }
    }
    for state in [0, 5, 7, 8, 9, 10] {
        assert!(cross_parent(&ab, &[state; 32], None).is_none());
    }
}
