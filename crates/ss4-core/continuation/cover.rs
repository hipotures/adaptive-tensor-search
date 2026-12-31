//! Every substitution direction defines a separate complete cover.
//! Complete covers and multiplicity proofs are checked separately.
use super::*;
use nodus::tensor_f2::{Answer, Encoding};
use reduce::mixed::{sample_index, small_rank_count};

pub const NODES: usize = 65536;
pub const SAT_MS: u64 = 500;
pub fn threads() -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COUNT.get_or_init(|| {
        if Path::new("level7.json").exists() {
            16
        } else {
            12
        }
    })
}
pub const EXTRA: usize = 2;
pub fn tree() -> ReductionTree {
    ReductionTree {
        config: ReductionConfig {
            nodes: NODES,
            fail_fast: true,
        },
    }
}

pub fn alternatives(t: &TensorF2, axis: usize, primary: u32, goal: usize) -> Vec<Mixed> {
    let compact = centroid::concise(t).unwrap().tensor;
    let n = compact.dims[axis];
    assert!((2..=16).contains(&n));
    let mut masks = vec![
        1,
        1 << (n - 1),
        (1 << n) - 1,
        primary ^ 1,
        primary ^ (1 << (n - 1)),
    ];
    masks.sort_unstable();
    masks.dedup();
    let mut candidates = Vec::new();
    for h in masks.into_iter().filter(|&x| x != 0 && x != primary) {
        let plan = Mixed::fixed(&compact, &[(axis, h)]).unwrap();
        let mut score = (0usize, 0u64, h);
        for i in 0..4.min(plan.branches()) {
            let x = plan
                .child(sample_index(plan.branches(), i, 0x356b))
                .unwrap();
            score.0 += goal.saturating_sub(x.dims[2]);
            score.1 += small_rank_count(&x, 16)
                .map_or(1 << 24, |c| ((c as u64) << 24) / ((1u64 << x.dims[2]) - 1));
        }
        candidates.push((score, plan));
    }
    candidates.sort_by_key(|x| x.0);
    if let Some((_, first)) = candidates.first() {
        let dependent = primary ^ first.stages()[0].1;
        if let Some(i) = candidates
            .iter()
            .position(|(_, p)| p.stages()[0].1 == dependent)
        {
            let fallback = candidates.remove(i);
            candidates.push(fallback);
        }
    }
    candidates.into_iter().take(EXTRA).map(|x| x.1).collect()
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct SatCheck {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reused: bool,
    pub index: usize,
    pub native: String,
    pub chain: Option<String>,
    pub model: Option<Vec<Triple>>,
    pub ms: u64,
}
impl SatCheck {
    pub fn excluded(&self) -> bool {
        self.native == "unsat" && self.chain.as_deref() == Some("unsat")
    }
}
fn tag(a: &Answer) -> String {
    match a {
        Answer::Unknown => "unknown",
        Answer::Verified(_) => "model",
        Answer::Unsat => "unsat",
    }
    .into()
}
pub(super) fn confirm(
    t: &TensorF2,
    goal: usize,
    index: usize,
    ms: u64,
    threads: usize,
) -> SatCheck {
    let start = Instant::now();
    let native = t.complete_ordered(goal, ms, threads, &[], Encoding::NativeXor);
    let chain = (native == Answer::Unsat)
        .then(|| t.complete_ordered(goal, ms, threads, &[], Encoding::ChainCnf));
    assert!(
        !matches!(chain, Some(Answer::Verified(_))),
        "Nodus encodings disagree"
    );
    let model = if let Answer::Verified(w) = &native {
        assert!(w.len() <= goal && t.verified(w));
        Some(w.clone())
    } else {
        None
    };
    SatCheck {
        reused: false,
        index,
        native: tag(&native),
        chain: chain.as_ref().map(tag),
        model,
        ms: start.elapsed().as_millis() as u64,
    }
}

pub fn tensor(t: &TensorF2) -> Value {
    json!({"dims":t.dims,"bits":t.bits})
}
pub fn fingerprint(t: &TensorF2) -> String {
    digest(&serde_json::to_vec(&tensor(t)).unwrap())
}
pub fn evaluate(items: &[(usize, TensorF2)], goal: usize) -> Vec<Row> {
    std::thread::scope(|scope| {
        let jobs = items
            .chunks(items.len().div_ceil(threads()).max(1))
            .map(|slice| {
                scope.spawn(move || {
                    slice
                        .iter()
                        .map(|(i, t)| Row::evaluate(*i, t, goal, tree()))
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        jobs.into_iter().flat_map(|x| x.join().unwrap()).collect()
    })
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Attempt {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sources: BTreeMap<usize, (u32, usize)>,
    pub stage: (usize, u32, usize),
    pub size: usize,
    pub inherited: usize,
    pub checks: Vec<Row>,
    pub inputs: Vec<String>,
    pub outstanding: Vec<usize>,
    pub models: Vec<usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub algebra: BTreeMap<usize, leaves::Leaf>,
    pub sat: Vec<SatCheck>,
    pub witnesses: BTreeMap<usize, Value>,
}
impl Attempt {
    pub fn closed(&self) -> bool {
        self.models.is_empty()
            && self.inherited + self.checks.len() == self.size
            && self.leaf_models() == 0
            && self.uncovered().count() == self.sat.len()
            && self
                .uncovered()
                .zip(&self.sat)
                .all(|(i, s)| i == s.index && s.excluded())
    }
    fn viable(&self) -> bool {
        self.models.is_empty() && !self.outstanding.is_empty()
    }
}
pub struct PrefixCache<'a> {
    root: Mixed,
    goal: usize,
    leaves: &'a cache::Leaves,
    excluded: HashMap<u32, (u32, Row)>,
}
impl<'a> PrefixCache<'a> {
    pub fn new(root: &Mixed, goal: usize, leaves: &'a cache::Leaves) -> Self {
        Self {
            root: root.clone(),
            goal,
            leaves,
            excluded: HashMap::new(),
        }
    }
}
pub fn attempt(
    plan: &Mixed,
    goal: usize,
    prior: Option<Vec<Row>>,
    cache: &mut PrefixCache<'_>,
) -> Attempt {
    assert!(plan.same_quotients(&cache.root));
    assert_eq!(cache.goal, goal);
    let size = plan.branches();
    let mut seen = std::collections::BTreeSet::new();
    let mut sources = BTreeMap::new();
    let mut projected = vec![];
    let mut checks = prior.unwrap_or_else(|| {
        let family = reduce::family::Family::new(plan, goal);
        (0..size)
            .map(|j| {
                let child = family.child(j).unwrap();
                let result = if let Some((mask, row)) = cache.excluded.get(&plan.kernel(j).unwrap())
                {
                    sources.insert(j, (*mask, row.id));
                    let mut hit = row.clone();
                    cache::reuse(&mut hit, j);
                    hit
                } else {
                    cache.leaves.get_with(j, child.tensor(), goal, || {
                        Row::from_report(j, child.inspect(&tree()))
                    })
                };
                projected.push(child.into_tensor());
                result
            })
            .collect()
    });
    assert!(!checks.is_empty());
    let mut models = vec![];
    let mut outstanding = vec![];
    let mut witnesses = BTreeMap::new();
    let mut inputs = vec![];
    checks.sort_by_key(|r| r.id);
    for r in &checks {
        assert!(r.id < size && seen.insert(r.id));
        let tmp;
        let t = if projected.is_empty() {
            tmp = plan.child(r.id).unwrap();
            &tmp
        } else {
            &projected[r.id]
        };
        inputs.push(fingerprint(t));
        if r.cut() {
            cache
                .excluded
                .entry(plan.kernel(r.id).unwrap())
                .or_insert_with(|| (plan.stages()[0].1, r.clone()));
        }
        if let Some(w) = &r.model {
            assert!(w.len() <= goal && t.verified(w));
            models.push(r.id)
        }
        if r.decision() == Decision::Unresolved {
            outstanding.push(r.id)
        }
        if !r.cut() {
            witnesses.insert(r.id, tensor(t));
        }
    }
    Attempt {
        sources,
        stage: plan.stages()[0],
        size,
        inherited: size - checks.len(),
        checks,
        inputs,
        outstanding,
        models,
        algebra: Default::default(),
        sat: vec![],
        witnesses,
    }
}
pub fn best(attempts: &[Attempt]) -> Option<usize> {
    attempts
        .iter()
        .enumerate()
        .filter(|(_, a)| a.viable())
        .min_by_key(|(_, a)| a.outstanding.len())
        .map(|x| x.0)
}
pub fn solve_remaining(plan: &Mixed, attempt: &mut Attempt, goal: usize, deadline: Instant) {
    // A single SAT portfolio already uses the full worker budget.
    static PORTFOLIO: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = PORTFOLIO.lock().unwrap();
    assert_eq!(attempt.stage, plan.stages()[0]);
    for &i in &attempt.outstanding {
        if STOP.load(Ordering::Relaxed)
            || Path::new("STOP").exists()
            || Path::new(".a2/stop").exists()
            || Instant::now() >= deadline
        {
            break;
        }
        let t = plan.child(i).unwrap();
        assert_eq!(tensor(&t), attempt.witnesses[&i]);
        let s = confirm(&t, goal, i, SAT_MS, threads());
        let excluded = s.excluded();
        attempt.sat.push(s);
        if !excluded {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dual_check_and_timeout() {
        let mut t = TensorF2::zero([2, 2, 2]);
        t.toggle([1, 1, 1]);
        t.toggle([2, 2, 2]);
        assert!(confirm(&t, 1, 0, 1000, 1).excluded());
        assert!(confirm(&t, 2, 0, 1000, 1).model.is_some());
        assert!(!confirm(&t, 1, 0, 0, 1).excluded());
    }
    #[test]
    fn only_exclusions_transfer_between_bases() {
        let mut t = TensorF2::zero([3; 3]);
        for i in 0..3 {
            t.toggle([1 << i; 3]);
        }
        let p = Mixed::fixed(&t, &[(0, 1)]).unwrap();
        let q = Mixed::fixed(&t, &[(0, 2)]).unwrap();
        let leaves = cache::Leaves::new();
        for goal in [1, 2] {
            let mut memo = PrefixCache::new(&p, goal, &leaves);
            let a = attempt(&p, goal, None, &mut memo);
            let b = attempt(&q, goal, None, &mut memo);
            for (&j, &(h, i)) in &b.sources {
                assert_eq!(h, 1);
                assert_eq!(p.kernel(i), q.kernel(j));
                assert!(a.checks[i].cut() && b.checks[j].cut());
            }
            if goal == 1 {
                assert_eq!(b.sources.len(), 2);
            } else {
                assert!(!b.models.is_empty());
            }
        }
    }
    #[test]
    fn planted_alternatives() {
        for n in 3..=4 {
            let mut t = TensorF2::zero([n; 3]);
            for i in 0..n {
                t.toggle([1 << i; 3]);
            }
            for axis in 0..3 {
                let alts = alternatives(&t, axis, 1, n - 1);
                assert_eq!(alts.len(), EXTRA);
                assert_ne!(alts[0].stages(), alts[1].stages());
                for p in alts {
                    assert_ne!(p.stages()[0].1, 1);
                    let a = attempt(
                        &p,
                        n - 1,
                        None,
                        &mut PrefixCache::new(&p, n - 1, &cache::Leaves::new()),
                    );
                    assert!(!a.closed());
                    assert!(!a.models.is_empty());
                }
            }
        }
    }
}

#[cfg(test)]
mod integration {
    use super::*;
    #[test]
    fn fallback_must_confirm_every_leaf_in_one_direction() {
        let mut t = TensorF2::zero([3, 3, 3]);
        for i in 0..3 {
            t.toggle([1 << i; 3])
        }
        let p = Mixed::fixed(&t, &[(1, 1)]).unwrap();
        for goal in [1, 2] {
            let mut rows = vec![];
            for id in 0..p.branches() {
                let mut row = Row::evaluate(id, &p.child(id).unwrap(), goal, tree());
                // Force the SAT path even when algebra alone suffices.
                row.model = None;
                row.reason = "nodes".into();
                rows.push(row);
            }
            let mut a = attempt(
                &p,
                goal,
                Some(rows),
                &mut PrefixCache::new(&p, goal, &cache::Leaves::new()),
            );
            assert!(!a.closed());
            solve_remaining(&p, &mut a, goal, Instant::now() + Duration::from_secs(8));
            if goal == 1 {
                assert!(a.closed());
                a.sat.pop();
                assert!(!a.closed());
            } else {
                assert!(a.sat[0].model.is_some());
                assert!(!a.closed());
            }
        }
    }
}
