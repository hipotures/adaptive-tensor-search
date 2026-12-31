//! An exact leaf table shared only within one scheduling pass. The mutex
//! protects insertion only. Concurrent requests share a single evaluation.
use super::*;
use std::sync::{Arc, Mutex, OnceLock};
type Shard = Mutex<HashMap<Key, Arc<OnceLock<Row>>>>;
pub struct Leaves {
    pub(super) pilots: [OnceLock<a16::Pilot>; 32],
    shards: Vec<Shard>,
    columns: Vec<OnceLock<([usize; 3], usize, u32)>>,
}
impl Leaves {
    pub fn new() -> Self {
        Self {
            pilots: Default::default(),
            shards: (0..64).map(|_| Shard::default()).collect(),
            columns: (0..32).map(|_| OnceLock::new()).collect(),
        }
    }
    // A common second B mask aligns the bases of many two-step
    // projections. Only exact key equality below ever reuses a decision.
    pub fn primary(&self, p: &Parent, id: usize, t: &TensorF2, axis: usize) -> Mixed {
        if p.old.is_none() && p.plan.stages()[0].0 == 1 && Path::new("level7.json").exists() {
            let col = id % 32;
            let &(dims, ax, h) = self.columns[col].get_or_init(|| {
                let (base, b) = p.image(col);
                let mask = tree()
                    .continuation(&base, b, 18, &Decision::Unresolved)
                    .map_or(0, |m| m.stages()[0].1);
                (base.dims, b, mask)
            });
            if dims == t.dims && axis == ax {
                if let Some(plan) = Mixed::fixed(t, &[(axis, h)]) {
                    return plan;
                }
            }
        }
        p.primary(t, axis)
    }
    #[cfg(test)]
    fn get(&self, id: usize, t: &TensorF2, goal: usize) -> Row {
        self.get_with(id, t, goal, || Row::evaluate(id, t, goal, tree()))
    }
    pub fn get_with(
        &self,
        id: usize,
        t: &TensorF2,
        goal: usize,
        evaluate: impl FnOnce() -> Row,
    ) -> Row {
        let hash = t.bits.iter().fold(0u32, |h, &v| h.rotate_left(5) ^ v);
        let mut shard = self.shards[hash as usize % self.shards.len()]
            .lock()
            .unwrap();
        // Limit retained entries per parent even when every key differs.
        if shard.len() >= 1024 {
            shard.clear();
        }
        let slot = shard.entry(Key::new(t, goal, NODES)).or_default().clone();
        drop(shard);
        let mut fresh = false;
        let mut r = slot
            .get_or_init(|| {
                fresh = true;
                evaluate()
            })
            .clone();
        if !fresh {
            reuse(&mut r, id);
        }
        r
    }
}
pub fn reuse(row: &mut Row, id: usize) {
    row.same_id_alias = row.owner == id;
    row.id = id;
    row.extra_ns = 0;
    row.h_ns = 0;
    row.alg_ns = 0;
    row.q_ns = 0;
    row.nodes = 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aliases_across_covers_keep_their_owner_without_counting_twice() {
        let c = Leaves::new();
        let mut t = TensorF2::zero([2; 3]);
        t.toggle([1, 1, 1]);
        let mut stats = Stats::default();
        for id in [0, 0, 1] {
            let row = c.get(id, &t, 1);
            let restored: Row = serde_json::from_value(json!(row)).unwrap();
            assert_eq!(restored.owner, 0);
            stats.add(&restored);
        }
        assert_eq!((stats.images, stats.unique, stats.aliases), (3, 1, 2));
    }
    #[test]
    fn exact_only() {
        let c = Leaves::new();
        let mut t = TensorF2::zero([2; 3]);
        t.toggle([1, 1, 1]);
        t.toggle([2, 2, 2]);
        assert!(c.get(0, &t, 1).cut());
        assert_eq!(c.get(1, &t, 1).ns(), 0);
        assert!(c.get(2, &t, 2).model.is_some());
        t.toggle([2, 2, 2]);
        assert!(c.get(3, &t, 1).model.is_some());
    }
}
