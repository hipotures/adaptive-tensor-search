//! Adapter between Nodus rank bounds and the existing projection cursors.
//! No projected model can reach the SS4 witness path.
use crate::tree::Problem;
use nodus::tensor_f2::{
    reduce::{self, Bound, Budget, Plan},
    TensorF2,
};
use serde::{Deserialize, Serialize};

pub struct Root {
    pub plan: Plan,
    pub target: usize,
}
pub fn discover_root(p: &Problem, branches: usize) -> Option<Root> {
    let mut t = TensorF2::zero(p.t.dims);
    for &term in &p.start {
        t.toggle(term)
    }
    let plan = reduce::discover(
        &t,
        p.r,
        &p.start,
        Budget {
            branches,
            ..Default::default()
        },
    )?;
    let target = plan.target(p.r)?;
    Some(Root { plan, target })
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Screen {
    pub axis: usize,
    pub masks: Vec<u32>,
    pub goal: usize,
    pub span: usize,
    pub checked: usize,
    pub total: usize,
    pub outcome: String,
    #[serde(default)]
    pub koszul_tests: usize,
    #[serde(default)]
    pub koszul_cuts: usize,
    #[serde(default)]
    pub split_nodes: usize,
    #[serde(default)]
    pub removed: usize,
    #[serde(default)]
    pub parent_bound: usize,
    pub algebraic_cuts: usize,
    pub sat: Vec<(usize, String)>,
}
impl Screen {
    pub fn excluded(&self) -> bool {
        self.outcome == "excluded" && self.checked == self.total && self.total > 0
    }
}
pub fn screen(t: &TensorF2, cap: usize) -> Screen {
    let prep = nodus::tensor_f2::centroid::prepare(t, cap, 256);
    let goal = cap.saturating_sub(prep.removed.len());
    let plan = if prep.bound <= cap {
        prep.remaining
            .as_ref()
            .and_then(|b| reduce::discover(&b.tensor, goal, &[], Budget::default()))
    } else {
        None
    };
    let Some(plan) = plan else {
        let cut = prep.bound > cap;
        return Screen {
            axis: 0,
            masks: vec![],
            goal,
            parent_bound: prep.bound,
            koszul_tests: prep.koszul_tests,
            koszul_cuts: prep.koszul_cut as usize,
            split_nodes: (prep.block_count > 1) as usize,
            removed: prep.removed.len(),
            span: reduce::flattenings(t)[2],
            checked: cut as usize,
            total: cut as usize,
            outcome: if cut { "excluded" } else { "no_plan" }.into(),
            algebraic_cuts: cut as usize,
            sat: vec![],
        };
    };
    let review = plan.refine(goal, 4096, 4, 125);
    let status = review.result;
    let checked = review.visited;
    Screen {
        axis: plan.axes()[0],
        masks: plan.directions().to_vec(),
        goal: plan.target(goal).unwrap(),
        parent_bound: prep.bound,
        koszul_tests: prep.koszul_tests + review.koszul_tests,
        koszul_cuts: review.koszul_cuts,
        split_nodes: (prep.block_count > 1) as usize + review.split_nodes,
        removed: prep.removed.len() + review.removed,
        span: plan.span(),
        checked,
        algebraic_cuts: review.algebraic_cuts,
        sat: review
            .checks
            .into_iter()
            .map(|(i, decision)| {
                let result = match decision {
                    reduce::ChildCheck::Model(_) => "projected_model",
                    reduce::ChildCheck::Unknown => "unknown",
                    reduce::ChildCheck::DoubleUnsat => "double_unsat",
                };
                (i, result.to_string())
            })
            .collect(),
        total: plan.branches(),
        outcome: match status {
            Bound::Excluded => "excluded",
            Bound::Open => "open",
            Bound::Limit => "limit",
        }
        .into(),
    }
}
