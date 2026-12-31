//! Revisit one complete cover before putting a prefix in the SAT queue.
//! Reuse only unrestricted algebraic cuts on the same ordered child tensors.
use super::*;

const DEEP: usize = 4 * NODES;

pub(super) fn prove(t: &TensorF2, r: &Record) -> Option<Value> {
    collect(t, r, &mut Vec::new())
}
pub(super) fn collect(t: &TensorF2, r: &Record, retried: &mut Vec<usize>) -> Option<Value> {
    let j = best(&r.attempts)?;
    let a = &r.attempts[j];
    if a.inherited != 0 || !a.sat.is_empty() {
        return None;
    }
    let p = Mixed::fixed(t, &[(r.axis, a.stage.1)])?;
    assert_eq!(p.stages(), &[a.stage]);
    assert_eq!(a.size, p.branches());
    assert_eq!(a.checks.len(), a.size);
    assert_eq!(a.inputs.len(), a.size);
    let mut bounds = Capacity::new(&p, 18)?;
    let deep = ReductionTree {
        config: ReductionConfig {
            nodes: DEEP,
            fail_fast: true,
        },
    };
    let mut live = vec![];

    for (i, row) in a.checks.iter().enumerate() {
        assert_eq!(row.id, i);
        let child = p.child(i)?;
        assert_eq!(fingerprint(&child), a.inputs[i]);
        if !row.cut() {
            assert_eq!(row.decision(), Decision::Unresolved);
            if a.outstanding.len() > 12 && live.len() >= 4 {
                return None;
            }
            if deep.inspect(&child, 17).decision != Decision::Excluded {
                live.push(i);
                continue;
            }
            retried.push(i);
        }
        assert!(bounds.record(&p, i, 17));
    }
    let rule = if live.is_empty() {
        json!({"rule":"cover"})
    } else if let Some(c) = bounds.inspect(&tree(), CHECKS) {
        assert!(c.check(&p, 18, |plan, e| {
            e.mask == a.stage.1
                && ((e.cap == 17 && !live.contains(&e.index))
                    || (e.cap < 17
                        && plan.child(e.index).is_some_and(|child| {
                            tree().inspect(&child, e.cap).decision == Decision::Excluded
                        })))
        }));
        proof(c)
    } else {
        if live.len() > 3 {
            return None;
        }
        for &i in &live {
            if tree().inspect(&p.child(i)?, 16).decision != Decision::Excluded {
                return None;
            }
            assert!(bounds.record(&p, i, 16));
        }
        let c = bounds.tight_cut(&tree(), &[])?;
        json!({"rule":"tight","cap16":live,"bases":c.bases,"residuals":c.residuals})
    };
    Some(json!({"pre_sat":j,"stage":a.stage,"nodes":DEEP,"cap17":retried,"proof":rule}))
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    // Use real sealed records when an archived run is supplied. The normal
    // test suite runs without depending on external experiment files.
    #[test]
    #[ignore = "requires a group-v1 checkpoint as the working directory"]
    fn archived_pre_sat_replay() {
        let mut roots = BTreeMap::new();
        for (name, expected) in [
            ("0123457-337", 45),
            ("0123456-458", 13),
            ("0123456-473", 621),
        ] {
            let p = level7::parent(name, &mut roots, false).with_index();
            let map: Vec<u8> =
                serde_json::from_value(read(&format!("results/{name}/map.json"))).unwrap();
            let mut found = 0;
            for (id, &state) in map.iter().enumerate() {
                if !matches!(state, 8 | 9) {
                    continue;
                }
                let mut r = p.prefix(id);
                for a in &mut r.attempts {
                    a.sat.clear();
                }
                let (t, axis) = p.image(id);
                assert_eq!(fingerprint(&t), r.hash);
                if !before_sat(&t, &mut r) {
                    continue;
                }
                assert!(!before_sat(&t, &mut r));
                assert_eq!(r.capacity, replay_prefix(&t, axis, &r).0);
                if r.capacity.is_some() {
                    assert!(r.remaining_sat().is_none());
                    found += 1;
                }
            }
            assert_eq!(found, expected);
        }
    }
}

#[test]
fn planted_prefix_cannot_be_excluded_or_retried_twice() {
    let mut t = TensorF2::zero([3; 3]);
    for i in 0..3 {
        t.toggle([1 << i; 3]);
    }
    let p = Mixed::fixed(&t, &[(0, 1)]).unwrap();
    let mut attempt = Attempt {
        sources: Default::default(),
        stage: p.stages()[0],
        size: p.branches(),
        inherited: 0,
        checks: vec![],
        inputs: vec![],
        outstanding: vec![],
        models: vec![],
        algebra: Default::default(),
        sat: vec![],
        witnesses: Default::default(),
    };
    for i in 0..p.branches() {
        let child = p.child(i).unwrap();
        let mut row = Row::evaluate(i, &child, 17, tree());
        row.reason = "nodes".into();
        row.model = None;
        attempt.checks.push(row);
        attempt.inputs.push(fingerprint(&child));
        attempt.outstanding.push(i);
        attempt.witnesses.insert(i, tensor(&child));
    }
    let mut r = Record {
        engine: 1,
        name: String::new(),
        id: 0,
        axis: 0,
        hash: fingerprint(&t),
        capacity: None,
        prefix_model: None,
        ms: 0,
        attempts: vec![attempt],
    };
    assert!(before_sat(&t, &mut r));
    assert!(r.capacity.is_none() && r.remaining_sat().is_some());
    assert!(!before_sat(&t, &mut r));
}
