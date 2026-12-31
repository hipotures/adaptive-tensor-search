//! A fresh proof over one archived cover. SAT history is retained for
//! accounting only. Models and undecided directions start at full capacity.
use super::*;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) enum Method {
    Support,
    Four,
    Equivalent {
        bits: Vec<u32>,
        maps: centroid::Maps,
        four: bool,
    },
}
impl Method {
    pub(crate) fn check(&self, t: &TensorF2, stop: impl FnMut() -> bool) -> Decision {
        let tree = deep();
        match self {
            Self::Support => tree.restricted(t, 17, true, stop),
            Self::Four => tree.quotient_four(t, 17, stop),
            Self::Equivalent { bits, maps, four } => {
                let src = TensorF2 {
                    dims: t.dims,
                    bits: bits.clone(),
                };
                assert_eq!(src.bits.len(), t.bits.len());
                assert!(src.bits.iter().all(|&x| (x as u64) < (1u64 << src.dims[2])));
                assert!(reduce::equivalence::verify(&src, t, maps));
                let method = if *four { Self::Four } else { Self::Support };
                if method.check(&src, stop) == Decision::Excluded {
                    Decision::Excluded
                } else {
                    Decision::Unresolved
                }
            }
        }
    }
}

fn deep() -> ReductionTree {
    ReductionTree {
        config: ReductionConfig {
            nodes: 500_000,
            fail_fast: true,
        },
    }
}

#[derive(Serialize, Deserialize)]
struct Proof {
    attempt: usize,
    extra: BTreeMap<usize, Method>,
    cap17: Vec<usize>,
    cap16: Vec<usize>,
    rule: String,
}

// Resolve in the original stage coordinates, including when a projected
// mode loses rank. Only unconditional cap-17 proofs remove a direction.
fn prove(
    t: &TensorF2,
    r: &Record,
    j: usize,
    mut extra: impl FnMut(&TensorF2, usize) -> Option<Method>,
    mut stop: impl FnMut() -> bool,
) -> Option<Value> {
    let a = r.attempts.get(j)?;
    if a.inherited != 0 || r.prefix_model.is_some() {
        return None;
    }
    let plan = Mixed::fixed(t, &[(r.axis, a.stage.1)])?;
    assert_eq!(plan.stages(), &[a.stage]);
    assert_eq!(a.size, plan.branches());
    assert_eq!(a.size, a.checks.len());
    let mut bounds = Capacity::new(&plan, 18)?;
    let tree = deep();
    let mut proof = Proof {
        attempt: j,
        extra: BTreeMap::new(),
        cap17: vec![],
        cap16: vec![],
        rule: String::new(),
    };
    let mut live = vec![];
    for (i, row) in a.checks.iter().enumerate() {
        if stop() {
            return None;
        }
        assert_eq!(row.id, i);
        if row.cut() {
            assert!(bounds.record(&plan, i, 17));
            continue;
        }
        // Keep all models live, including verified secondary results.
        if row.model.is_some()
            || matches!(a.algebra.get(&i), Some(leaves::Leaf::Model(_)))
            || a.sat.iter().any(|s| s.index == i && s.model.is_some())
        {
            continue;
        }
        let q = plan.child(i)?;
        assert_eq!(fingerprint(&q), a.inputs[i]);
        if tree.inspect_cosets(&q, 17).decision == Decision::Excluded {
            assert!(bounds.record(&plan, i, 17));
            proof.cap17.push(i);
        } else {
            if tree.inspect_cosets(&q, 16).decision == Decision::Excluded {
                assert!(bounds.record(&plan, i, 16));
                proof.cap16.push(i);
            }
            live.push((i, q));
        }
    }
    let complete = |b: &mut Capacity| {
        if b.inspect(&tree, 0).is_some() {
            Some("capacity")
        } else if b.span_cosets(&tree).is_some() {
            Some("span")
        } else {
            None
        }
    };
    let mut rule = complete(&mut bounds);
    if rule.is_none() {
        for (i, q) in live {
            if stop() {
                return None;
            }
            if let Some(method) = extra(&q, i) {
                assert!(bounds.record(&plan, i, 17));
                proof.extra.insert(i, method);
            }
        }
        if !proof.extra.is_empty() {
            rule = complete(&mut bounds)
        }
    }
    proof.rule = rule?.into();
    Some(serde_json::to_value(proof).unwrap())
}

pub(super) fn replay(t: &TensorF2, r: &Record) -> Option<Value> {
    let p: Proof = serde_json::from_value(r.capacity.clone()?).unwrap();
    let out = prove(
        t,
        r,
        p.attempt,
        |q, i| {
            let method = p.extra.get(&i)?;
            assert_eq!(method.check(q, || false), Decision::Excluded);
            Some(method.clone())
        },
        || false,
    );
    assert_eq!(out, r.capacity);
    out
}

pub(crate) fn resolve(
    t: &TensorF2,
    r: &mut Record,
    deep: bool,
    mut extra: impl FnMut(&TensorF2) -> Option<Method>,
    mut stop: impl FnMut() -> bool,
) -> bool {
    assert_eq!(r.hash, fingerprint(t));
    if r.prefix_model.is_some() || status(r) == 6 {
        return false;
    }
    let mut js: Vec<_> = (0..r.attempts.len()).collect();
    js.sort_by_key(|&j| r.attempts[j].outstanding.len());
    for j in js {
        let a = &r.attempts[j];
        if stop() {
            break;
        }
        if !deep && (a.outstanding.len() > 16 || a.models.len() > 8) {
            continue;
        }
        if let Some(proof) = prove(
            t,
            r,
            j,
            |q, _| if deep { extra(q) } else { None },
            &mut stop,
        ) {
            r.capacity = Some(proof);
            r.engine = 3;
            return true;
        }
    }
    false
}
