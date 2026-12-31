//! Versioned second-pass results for a fixed ordered cover. These are
//! distinct from the original screen and from dual SAT confirmations.
use super::*;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Leaf {
    RetryV1,
    CosetV1,
    CoverV1,
    Model(Vec<Triple>),
}

fn deep() -> ReductionTree {
    ReductionTree {
        config: ReductionConfig {
            nodes: 500_000,
            fail_fast: true,
        },
    }
}

pub fn resolve(child: &TensorF2, mut stop: impl FnMut() -> bool) -> Option<Leaf> {
    let tree = deep();
    let mut proof = Leaf::CosetV1;
    let mut d = tree.inspect_cosets(child, 17).decision;
    if d == Decision::Unresolved && child.dims[2] == 13 && !stop() {
        proof = Leaf::CoverV1;
        d = tree.deepen(child, 17, 12, &mut stop);
    }
    match d {
        Decision::Excluded => Some(proof),
        Decision::VerifiedModel(w) => {
            assert!(w.len() <= 17 && child.verified(&w));
            Some(Leaf::Model(w))
        }
        Decision::Unresolved => None,
    }
}

pub fn verify(p: &Parent, r: &Record) {
    for (j, a) in r
        .attempts
        .iter()
        .enumerate()
        .filter(|(_, a)| !a.algebra.is_empty())
    {
        assert!(
            best(&r.attempts) == Some(j) || (a.closed() && a.sat.is_empty() && a.inherited == 0)
        );
        assert!((r.capacity.is_none() || r.engine == 3) && r.prefix_model.is_none());
        let (t, axis) = p.image(r.id);
        assert_eq!(fingerprint(&t), r.hash);
        assert_eq!(axis, r.axis);
        let plan = Mixed::fixed(&t, &[(axis, a.stage.1)]).unwrap();
        assert_eq!(plan.stages(), &[a.stage]);
        for (&i, proof) in &a.algebra {
            assert!(a.outstanding.contains(&i));
            let x = plan.child(i).unwrap();
            assert_eq!(tensor(&x), a.witnesses[&i]);
            let decision = match proof {
                Leaf::RetryV1 => {
                    ReductionTree {
                        config: ReductionConfig {
                            nodes: 262144,
                            fail_fast: true,
                        },
                    }
                    .inspect(&x, 17)
                    .decision
                }
                Leaf::CosetV1 => deep().inspect_cosets(&x, 17).decision,
                Leaf::CoverV1 => deep().deepen(&x, 17, 12, || false),
                Leaf::Model(w) => {
                    assert!(w.len() <= 17 && x.verified(w));
                    continue;
                }
            };
            assert_eq!(decision, Decision::Excluded);
        }
    }
}

impl Attempt {
    pub fn leaf_models(&self) -> usize {
        self.algebra
            .values()
            .filter(|z| matches!(z, Leaf::Model(_)))
            .count()
    }
    pub fn uncovered(&self) -> impl Iterator<Item = usize> + '_ {
        self.outstanding
            .iter()
            .copied()
            .filter(|i| !self.algebra.contains_key(i))
    }
}
