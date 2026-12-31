//! Pilot a short A cover on four cells of the same A row. The pilot
//! controls scheduling only. Every saved cell has its own complete proof.
use super::*;

type Proof = (Attempt, Option<Value>);
#[derive(Default)]
pub(super) struct Pilot(Vec<(usize, Proof)>);

pub(super) fn allowed(p: &Parent) -> bool {
    p.old.is_none() && !p.fixture && matches!(p.plan.stages(), [(0, _, 5), (1, _, 8 | 9)])
}

// Only complete A covers may diverge from the historical B axis. All SAT
// history, models and partial attempts retain the original coordinate map.
pub(super) fn check_axis(p: &Parent, t: &TensorF2, axes: [usize; 2], r: &Record) {
    if r.axis == axes[1] {
        return;
    }
    assert!(allowed(p) && r.axis == axes[0] && t.dims[r.axis] == 5);
    assert_eq!(r.engine, 1);
    let [a] = r.attempts.as_slice() else {
        panic!("expected a single short cover")
    };
    assert_eq!(a.stage, (r.axis, 1, 4));
    assert!(r.prefix_model.is_none() && a.inherited == 0 && a.sat.is_empty());
    assert!(a.checks.len() == 16 && (a.closed() || r.capacity.is_some()));
}

fn prove(t: &TensorF2, axis: usize, deadline: Instant) -> Option<Proof> {
    if t.dims[axis] != 5 || Instant::now() >= deadline || scheduler::stopping() {
        return None;
    }
    let plan = Mixed::fixed(t, &[(axis, 1)])?;
    if plan.branches() != 16 {
        return None;
    }
    let small = ReductionTree {
        config: ReductionConfig {
            nodes: 4096,
            fail_fast: true,
        },
    };
    let family = reduce::family::Family::new(&plan, 17);
    let mut checks = Vec::with_capacity(16);
    let mut inputs = Vec::with_capacity(16);
    let mut models = vec![];
    let mut outstanding = vec![];
    let mut witnesses = BTreeMap::new();
    for i in 0..16 {
        if Instant::now() >= deadline {
            return None;
        }
        let child = family.child(i)?;
        let row = Row::from_report(i, child.inspect(&small));
        if !row.cut() {
            if witnesses.len() == 3 {
                return None;
            }
            if let Some(w) = &row.model {
                assert!(w.len() <= 17 && child.tensor().verified(w));
                models.push(i);
            } else {
                outstanding.push(i);
            }
            witnesses.insert(i, tensor(child.tensor()));
        }
        inputs.push(fingerprint(child.tensor()));
        checks.push(row);
    }
    let a = Attempt {
        sources: Default::default(),
        stage: plan.stages()[0],
        size: 16,
        inherited: 0,
        checks,
        inputs,
        outstanding,
        models,
        algebra: Default::default(),
        sat: vec![],
        witnesses,
    };
    // Use the ordinary replayable capacity proof and its fixed budget.
    let cut = if a.closed() {
        None
    } else {
        Some(capacity::prefix(t, axis, std::slice::from_ref(&a), false)?)
    };
    Some((a, cut))
}

impl cache::Leaves {
    pub(super) fn short_cover(
        &self,
        p: &Parent,
        id: usize,
        t: &TensorF2,
        axis: usize,
        deadline: Instant,
    ) -> Option<Proof> {
        if !allowed(p) || p.map[id] != 7 || !Path::new("level7.json").exists() {
            return None;
        }
        let row = id % 32;
        let pilot = self.pilots[row].get_or_init(|| {
            let ids: Vec<_> = p
                .queue
                .iter()
                .copied()
                .filter(|&j| j % 32 == row && p.map[j] == 7 && !p.has_prefix(j))
                .collect();
            let mut pilot = Pilot::default();
            if ids.len() >= 16 {
                for step in 0..4 {
                    let sample = ids[step * ids.len() / 4];
                    let (u, [a, _]) = p.image_axes(sample);
                    let Some(proof) = prove(&u, a, deadline) else {
                        break;
                    };
                    pilot.0.push((sample, proof));
                }
            }
            pilot
        });
        if let Some((_, proof)) = pilot.0.iter().find(|(sample, _)| *sample == id) {
            return Some(proof.clone());
        }
        if pilot.0.len() != 4 {
            return None;
        }
        prove(t, axis, deadline)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_cover_rejects_a_planted_model_and_expired_budget() {
        let mut t = TensorF2::zero([5; 3]);
        for i in 0..5 {
            t.toggle([1 << i; 3]);
        }
        let end = Instant::now() + Duration::from_secs(5);
        assert!(prove(&t, 0, end).is_none());
        assert!(prove(&t, 0, Instant::now()).is_none());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn replay_short_cover_requires_the_original_axis_and_all_children() {
        let orbit = "0123456";
        let root = reduction::discover_root(&tree::Problem::new(orbit), 4096).unwrap();
        let (root_tensor, _) = prior::replay(orbit, &root, 128);
        let mut p = level7::parent("0123456-128", &mut BTreeMap::new(), false);
        p.plan = Mixed::fixed(&root_tensor, &[(0, 2), (1, 1023)]).unwrap();
        let end = Instant::now() + Duration::from_secs(10);
        let (id, t, axes, (a, capacity)) = (0..64)
            .find_map(|id| {
                let (t, axes) = p.image_axes(id);
                let proof = prove(&t, axes[0], end)?;
                Some((id, t, axes, proof))
            })
            .expect("expected an A cover on the fixed AB grid");
        let mut r = Record {
            id,
            name: p.name.clone(),
            engine: 1,
            axis: axes[0],
            hash: fingerprint(&t),
            attempts: vec![a],
            capacity,
            prefix_model: None,
            ms: 0,
        };
        assert_eq!(status(&r), 6);
        assert!(r.remaining_sat().is_none());
        for full in [false, true] {
            let raw = compact::expand(&compact::encode(&r, full));
            let saved = compact::decode_record(&p, id, &raw, true);
            check_axis(&p, &t, axes, &saved);
            assert_eq!(saved.attempts[0].inputs, r.attempts[0].inputs);
            assert_eq!(saved.capacity, r.capacity);
            if saved.capacity.is_some() {
                assert_eq!(
                    capacity::replay_prefix(&t, saved.axis, &saved).0,
                    saved.capacity
                );
            }
        }
        let rejected = |r: &Record| {
            let raw = compact::expand(&compact::encode(r, true));
            std::panic::catch_unwind(|| compact::decode_record(&p, id, &raw, true)).is_err()
        };
        r.axis = axes[1];
        assert!(rejected(&r));
        r.axis = axes[0];
        r.attempts[0].checks.pop();
        assert!(rejected(&r));
    }
}
