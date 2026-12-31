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
