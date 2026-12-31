//! SAT confirms unresolved leaves only after whole-parent inference.
//! Use the live record between timer ticks and the sealed one on restart.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Policy {
    Inline,
    Deferred,
    Off,
}
impl Policy {
    pub fn level7() -> Self {
        match fs::read_to_string("sat-policy") {
            Ok(s) => match s.trim() {
                "inline" => Self::Inline,
                "deferred" => Self::Deferred,
                "off" => Self::Off,
                _ => panic!("invalid level seven SAT policy"),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Self::Deferred,
            Err(e) => panic!("cannot read SAT policy: {e}"),
        }
    }
}

impl Record {
    pub(super) fn remaining_sat(&self) -> Option<usize> {
        if self.prefix_model.is_some() || status(self) == 6 {
            return None;
        }
        let j = best(&self.attempts)?;
        let a = &self.attempts[j];
        // An unknown or model terminates this attempt, including on resume.
        (a.leaf_models() == 0
            && a.sat.len() < a.uncovered().count()
            && a.sat.iter().all(SatCheck::excluded))
        .then_some(j)
    }
}

/// All requests in this run use unrestricted native XOR and independent
/// chain confirmation with the same portfolio. Equality includes every bit.
#[derive(Default)]
pub(super) struct Memo(HashMap<Key, SatCheck>, HashMap<Key, Option<leaves::Leaf>>);
impl Memo {
    fn algebra(&mut self, t: &TensorF2, until: Instant) -> Option<leaves::Leaf> {
        let key = Key::new(t, 17, 500_000);
        if let Some(result) = self.1.get(&key) {
            return result.clone();
        }
        let stopped = || scheduler::stopping() || Instant::now() >= until;
        let result = leaves::resolve(t, stopped);
        if result.is_some() || !stopped() {
            self.1.insert(key, result.clone());
        }
        result
    }

    // Only attach a different mask if its entire cover is certified.
    // No exclusions or SAT confirmations are transferred across masks.
    fn alternative(
        &mut self,
        t: &TensorF2,
        r: &mut Record,
        selected: usize,
        until: Instant,
    ) -> bool {
        'cover: for (j, a) in r.attempts.iter_mut().enumerate() {
            if j == selected
                || !a.models.is_empty()
                || !a.sat.is_empty()
                || a.outstanding.is_empty()
            {
                continue;
            }
            let plan = Mixed::fixed(t, &[(r.axis, a.stage.1)]).unwrap();
            assert_eq!(plan.stages(), &[a.stage]);
            let mut proof = BTreeMap::new();
            for &i in &a.outstanding {
                if scheduler::stopping() || Instant::now() >= until {
                    return false;
                }
                let x = plan.child(i).unwrap();
                assert_eq!(tensor(&x), a.witnesses[&i]);
                match self.algebra(&x, until) {
                    None | Some(leaves::Leaf::Model(_)) => continue 'cover,
                    Some(z) => {
                        proof.insert(i, z);
                    }
                }
            }
            a.algebra = proof;
            assert!(a.closed());
            return true;
        }
        false
    }

    fn check(&mut self, t: &TensorF2, index: usize, run: impl FnOnce() -> SatCheck) -> SatCheck {
        let key = Key::new(t, 17, SAT_MS as usize);
        if let Some(old) = self.0.get(&key) {
            let mut answer = old.clone();
            answer.index = index;
            answer.ms = 0;
            answer.reused = true;
            return answer;
        }
        let answer = run();
        self.0.insert(key, answer.clone());
        answer
    }
}

impl Parent {
    /// Update just the SAT delta. Prefix and leaf counts were already
    /// credited by accept, including any earlier partial confirmations.
    fn apply_sat(&mut self, r: &Record, j: usize, old: usize) {
        let a = &r.attempts[j];
        assert!(matches!(self.map[r.id], 8 | 9));
        for z in &a.sat[old..] {
            self.stats.sat += 1;
            self.stats.sat_cuts += usize::from(z.excluded());
            self.stats.models += usize::from(z.model.is_some());
            self.stats.unknown += usize::from(!z.excluded() && z.model.is_none());
        }
        if let Some((winner, proof)) = r.attempts.iter().enumerate().find(|(_, x)| x.closed()) {
            self.stats.deferred -= 1;
            self.stats.by_sat += usize::from(!proof.sat.is_empty());
            self.stats.by_switch += usize::from(winner > 0);
        }
        self.map[r.id] = status(r);
        if r.remaining_sat().is_none() {
            assert!(self.sat_queue.remove(&r.id));
        }
    }

    pub(super) fn refine_sat(
        &mut self,
        id: usize,
        memo: &mut Memo,
        until: Instant,
        deadline: Instant,
        clock: &checkpoint::Clock,
    ) -> bool {
        assert!(self.queue.is_empty() && self.sat_queue.contains(&id));
        let mut r = clock.latest_prefix(self, id);
        let (t, axis) = self.image(id);
        assert_eq!(
            (&r.name, r.id, r.axis, &r.hash),
            (&self.name, id, axis, &fingerprint(&t))
        );
        assert_eq!(self.map[id], status(&r));
        let j = r.remaining_sat().unwrap();
        let a = &mut r.attempts[j];
        let plan = Mixed::fixed(&t, &[(axis, a.stage.1)]).unwrap();
        assert_eq!(plan.stages()[0], a.stage);
        let old = a.sat.len();
        let start = Instant::now();
        let initial = a.algebra.len();
        let models = a.leaf_models();
        let todo = a.uncovered().skip(old).collect::<Vec<_>>();
        let mut fallback = None;
        for i in todo {
            if scheduler::stopping() || Instant::now() >= until {
                break;
            }
            let child = plan.child(i).unwrap();
            assert_eq!(tensor(&child), a.witnesses[&i]);
            if let Some(proof) = memo.algebra(&child, until) {
                let model = matches!(proof, leaves::Leaf::Model(_));
                assert!(a.algebra.insert(i, proof).is_none());
                if model {
                    break;
                }
                continue;
            }
            fallback = Some((i, child));
            break;
        }
        let local = a.leaf_models() != 0;
        if fallback.is_some() || local {
            // Search alternate covers before spending a portfolio time slice.
            // If algebra used the slice, still advance one leaf within the run budget.
            if !memo.alternative(&t, &mut r, j, until)
                && !scheduler::stopping()
                && Instant::now() < deadline
            {
                if let Some((i, child)) = fallback {
                    let z = memo.check(&child, i, || confirm(&child, 17, i, SAT_MS, threads()));
                    r.attempts[j].sat.push(z);
                }
            }
        }
        let a = &r.attempts[j];
        let closed = status(&r) == 6;
        if !closed && a.sat.len() == old && initial == a.algebra.len() {
            return false;
        }
        self.stats.models += a.leaf_models() - models;
        let dt = start.elapsed();
        r.ms += dt.as_millis() as u64;
        clock.prefix(&r, compact::encode(&r, false));
        self.stats.ns += dt.as_nanos() as u64;
        self.apply_sat(&r, j, old);
        closed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn answer(index: usize, tag: &str) -> SatCheck {
        SatCheck {
            index,
            native: tag.into(),
            chain: (tag == "unsat").then(|| "unsat".into()),
            model: None,
            reused: false,
            ms: 123,
        }
    }
    #[test]
    fn exact_memo_rebinds_only_the_leaf_index() {
        let mut memo = Memo::default();
        let mut t = TensorF2::zero([2; 3]);
        assert!(!memo.check(&t, 1, || answer(1, "unknown")).excluded());
        let hit = memo.check(&t, 9, || unreachable!());
        assert!(hit.reused && !hit.excluded() && hit.index == 9 && hit.ms == 0);
        t.toggle([1, 1, 1]);
        assert!(memo.check(&t, 1, || answer(1, "unsat")).excluded());
        assert!(memo.check(&t, 3, || unreachable!()).excluded());
    }
    #[test]
    fn interrupted_attempt_restarts_at_first_unchecked_leaf() {
        let mut r = Record {
            engine: 1,
            name: String::new(),
            id: 10,
            axis: 1,
            hash: String::new(),
            capacity: None,
            prefix_model: None,
            ms: 0,
            attempts: vec![Attempt {
                sources: Default::default(),
                stage: (1, 1, 1),
                size: 2,
                inherited: 0,
                checks: vec![],
                inputs: vec![],
                outstanding: vec![0, 1],
                models: vec![],
                algebra: Default::default(),
                sat: vec![],
                witnesses: Default::default(),
            }],
        };
        assert_eq!(r.remaining_sat(), Some(0));
        r.attempts[0].sat.push(answer(0, "unsat"));
        assert_eq!(r.remaining_sat(), Some(0));
        r.attempts[0].sat.push(answer(1, "unknown"));
        assert!(r.remaining_sat().is_none());
        assert_eq!(status(&r), 8);
        let a = &mut r.attempts[0];
        a.sat.clear();
        a.algebra.insert(1, leaves::Leaf::CosetV1);
        assert_eq!(r.remaining_sat(), Some(0));
        r.attempts[0].sat.push(answer(0, "unsat"));
        assert!(r.remaining_sat().is_none());
        r.attempts[0].algebra.insert(1, leaves::Leaf::Model(vec![]));
        assert_eq!(status(&r), 9);
        assert!(r.remaining_sat().is_none());
    }
}

#[cfg(all(test, feature = "gpu"))]
#[test]
fn replacing_a_record_matches_reimport() {
    let mut p = level7::parent("0123467-221", &mut BTreeMap::new(), false);
    p.sat_policy = Policy::Deferred;
    let id = 4;
    p.map[id] = 7;
    p.queue.push_back(id);
    let mut r = Record {
        engine: 1,
        name: p.name.clone(),
        id,
        axis: 1,
        hash: String::new(),
        capacity: None,
        prefix_model: None,
        ms: 0,
        attempts: vec![Attempt {
            sources: Default::default(),
            stage: (1, 1, 1),
            size: 2,
            inherited: 0,
            checks: (0..2)
                .map(|id| Row {
                    id,
                    owner: id,
                    same_id_alias: false,
                    reason: "nodes".into(),
                    h: None,
                    h_exact: false,
                    nodes: 1,
                    extra_ns: 0,
                    h_ns: 0,
                    alg_ns: 0,
                    q_ns: 0,
                    model: None,
                })
                .collect(),
            inputs: vec![],
            outstanding: vec![0, 1],
            models: vec![],
            algebra: Default::default(),
            sat: vec![],
            witnesses: Default::default(),
        }],
    };
    let initial = p.clone();
    p.accept(&r, 0);
    for i in 0..2 {
        assert!(p.sat_queue.contains(&id));
        r.attempts[0].sat.push(SatCheck {
            index: i,
            native: "unsat".into(),
            chain: Some("unsat".into()),
            model: None,
            reused: false,
            ms: 1,
        });
        p.apply_sat(&r, 0, i);
        let mut reloaded = initial.clone();
        reloaded.accept(&r, 0);
        assert_eq!(json!(reloaded.stats), json!(p.stats));
        assert_eq!(reloaded.map, p.map);
        assert_eq!(reloaded.sat_queue, p.sat_queue);
    }
    assert_eq!(p.map[id], 6);
    assert!(p.sat_queue.is_empty());
}
