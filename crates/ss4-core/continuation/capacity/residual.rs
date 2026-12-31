//! Rebuild every premise from the grid and the original compact tensors.
//! A saved summary never supplies a negative decision for a missing cell.
use super::*;

fn grid(plan: &Mixed, map: &[u8], i: usize, cap: usize) -> Option<(Mixed, Capacity)> {
    let next = plan.second(i)?;
    let mut table = Capacity::new(&next, cap)?;
    for j in 0..next.branches() {
        if cut(map[cell(plan, i, j)]) {
            assert!(table.record(&next, j, 18));
        }
    }
    Some((next, table))
}
fn span(table: &Capacity, cover: bool, expired: impl Fn() -> bool) -> Option<Value> {
    let s = table.span_cut_until(&reducer(), cover, expired)?;
    Some(
        json!({"rule":"span","mask":s.mask,"rank":s.rank,"live":s.live,"forms":s.forms,"cover":s.cover}),
    )
}
fn row(
    plan: &Mixed,
    map: &[u8],
    i: usize,
    cap: usize,
    nodes: usize,
    expired: impl Fn() -> bool + Copy,
) -> Option<Value> {
    let (next, mut table) = grid(plan, map, i, cap)?;
    if nodes == 4096 {
        if let Some(proof) = span(&table, false, expired) {
            return Some(proof);
        }
    }
    let tree = ReductionTree {
        config: ReductionConfig {
            nodes,
            fail_fast: true,
        },
    };
    let excluded = |p: &Mixed, j, g| {
        !expired()
            && p.child(j)
                .is_some_and(|t| tree.inspect(&t, g).decision == Decision::Excluded)
    };
    let c = if cap == 18 {
        // At cap 18 we need a complete test even at unit multiplicity.
        table.refine_nested(CHECKS, excluded)?
    } else {
        table.refine(CHECKS, excluded)?
    };
    let checked = c.check(&next, cap, |p, e| {
        (e.cap == 18 && cut(map[cell(plan, i, e.index)]))
            || (e.cap <= 18 && excluded(p, e.index, e.cap))
    });
    if expired() {
        return None;
    }
    assert!(checked);
    let mut v = proof(c);
    v["premises"].as_array_mut().unwrap().retain(|e| e[3] != 18);
    v["nodes"] = json!(nodes);
    Some(v)
}
fn tight(
    table: &Capacity,
    rows: &[(usize, Capacity)],
    expired: impl Fn() -> bool,
) -> Option<Value> {
    let s = table.tight_cut_until(&reducer(), rows, expired)?;
    Some(
        json!({"rule":"tight","mask":s.mask,"live":s.live,"bases":s.bases,"residuals":s.residuals}),
    )
}

fn tight_parent(
    plan: &Mixed,
    map: &[u8],
    outer: &Capacity,
    open: &[usize],
    expired: impl Fn() -> bool + Copy,
) -> Option<Value> {
    if open.len() > 3 || expired() {
        return None;
    }
    let first = plan.first()?;
    let mut rows = vec![];
    let mut caps = BTreeMap::new();
    // These tighter caps are justified only by this candidate proof.
    let mut candidate = outer.clone();
    for &i in open {
        if expired() {
            return None;
        }
        let proof = row(plan, map, i, 18, 262144, expired)?;
        caps.insert(i, proof);
        assert!(candidate.record(&first, i, 18));
        rows.push((i, grid(plan, map, i, 19)?.1));
    }
    let mut result = tight(&candidate, &rows, expired)?;
    result["cap18"] = json!(caps);
    Some(result)
}

fn tight_row(
    plan: &Mixed,
    map: &[u8],
    i: usize,
    extended: bool,
    expired: impl Fn() -> bool,
) -> Option<Value> {
    let limit = if extended { 4 } else { 3 };
    let live: Vec<_> = (0..plan.second(i)?.branches())
        .filter(|&j| !cut(map[cell(plan, i, j)]))
        .take(limit + 1)
        .collect();
    if live.len() > limit {
        return None;
    }
    let (next, mut table) = grid(plan, map, i, 19)?;
    for &j in &live {
        if expired() || tree().inspect(&next.child(j)?, 17).decision != Decision::Excluded {
            return None;
        }
        assert!(table.record(&next, j, 17));
    }
    let mut result = if extended {
        let s = table.tight_cut_extended(&tree(), &[], expired)?;
        json!({"rule":"tight","mask":s.mask,"live":s.live,"bases":s.bases,"residuals":s.residuals})
    } else {
        tight(&table, &[], expired)?
    };
    result["cap17"] = json!(live);
    Some(result)
}
// A persistent column can leave a survivor in every outer branch. In each
// row choose a fresh dual form in its actual compact coordinates. The new
// cover discharges the row, never the individual cells of the old grid.
fn alternate_rows(
    plan: &Mixed,
    map: &[u8],
    open: &[usize],
    proofs: &mut BTreeMap<usize, Value>,
    expired: impl Fn() -> bool,
) -> Option<Value> {
    let cap = plan.target(20)?;
    let tree = tree();
    for &i in open {
        if proofs.contains_key(&i) {
            continue;
        }
        if expired() {
            return None;
        }
        let next = plan.second(i)?;
        let primary = next.stages()[0].1;
        let mask = next.alternate_cover(|p, j| {
            if p.stages()[0].1 == primary {
                return cut(map[cell(plan, i, j)]);
            }
            !expired()
                && p.child(j)
                    .is_some_and(|t| tree.inspect(&t, cap).decision == Decision::Excluded)
        })?;
        // A timeout must not select a different mask from a full replay.
        if expired() {
            return None;
        }
        proofs.insert(i, json!({"rule":"alternate","mask":mask,"child_cap":cap}));
    }
    Some(json!({"rule":"all_rows"}))
}

pub(super) fn parent(
    plan: &Mixed,
    map: &[u8],
    deadline: Option<Instant>,
    extended: bool,
) -> Option<Value> {
    let first = plan.first()?;
    let mut outer = Capacity::new(&first, 20)?;
    let mut proofs = BTreeMap::new();
    let mut open = vec![];
    let expired = || deadline.is_some_and(|end| Instant::now() >= end || scheduler::stopping());
    for i in 0..first.branches() {
        if expired() {
            return None;
        }
        let next = plan.second(i)?;
        if (0..next.branches()).all(|j| cut(map[cell(plan, i, j)])) {
            assert!(outer.record(&first, i, 19));
        } else if let Some(v) = row(plan, map, i, 19, 4096, expired) {
            proofs.insert(i, v);
            assert!(outer.record(&first, i, 19));
        } else {
            open.push(i);
        }
    }
    if open.len() <= 16 {
        for &i in &open {
            if expired() {
                return None;
            }
            if let Some(v) = row(plan, map, i, 19, 262144, expired) {
                proofs.insert(i, v);
                assert!(outer.record(&first, i, 19));
            }
        }
        open.retain(|i| !proofs.contains_key(i));
    }
    if expired() {
        return None;
    }
    let conclusion = if open.is_empty() {
        json!({"rule":"all_rows"})
    } else {
        // Try the cheaper span proof first. Preserve the same premises
        // for full parent compatibility before paying for tight rows.
        if let Some(v) =
            span(&outer, true, expired).or_else(|| tight_parent(plan, map, &outer, &open, expired))
        {
            v
        } else if !extended && open.len() > 16 {
            alternate_rows(plan, map, &open, &mut proofs, expired)?
        } else {
            for &i in &open {
                if expired() {
                    return None;
                }
                if let Some(v) = tight_row(plan, map, i, extended, expired) {
                    proofs.insert(i, v);
                    assert!(outer.record(&first, i, 19));
                }
            }
            if expired() {
                return None;
            }
            if open.iter().all(|i| proofs.contains_key(i)) {
                json!({"rule":"all_rows"})
            } else {
                span(&outer, true, expired)
                    .or_else(|| alternate_rows(plan, map, &open, &mut proofs, expired))?
            }
        }
    };
    if expired() {
        return None;
    }
    Some(json!({"outer":conclusion,"rows":proofs,"uses_grid":true}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alternate_rows_cannot_discard_planted_models_or_timeouts() {
        let mut t = TensorF2::zero([6, 10, 10]);
        for i in 0..10 {
            t.toggle([1 << (i % 6), 1 << i, 1 << i]);
        }
        let plan = Mixed::fixed(&t, &[(1, 1), (0, 1)]).unwrap();
        let mut map = vec![6; plan.branches()];
        map[0] = 9;
        let mut proofs = BTreeMap::new();
        assert!(alternate_rows(&plan, &map, &[0], &mut proofs, || false).is_none());
        assert!(alternate_rows(&plan, &map, &[0], &mut proofs, || true).is_none());
        assert!(proofs.is_empty());
    }

    #[test]
    fn alternate_rows_use_fresh_quotients_and_preserve_grid() {
        // Even after removing a B and an A direction, the output
        // flattening of the full product space has rank 5 * 4.
        let mut t = TensorF2::zero([6, 5, 30]);
        for i in 0..30 {
            t.toggle([1 << (i / 5), 1 << (i % 5), 1 << i]);
        }
        let plan = Mixed::fixed(&t, &[(1, 1), (0, 1)]).unwrap();
        let mut map = vec![6; plan.branches()];
        map[0] = 7;
        let mut proofs = BTreeMap::new();
        let result = alternate_rows(&plan, &map, &[0], &mut proofs, || false).unwrap();
        assert_eq!(result["rule"], "all_rows");
        assert_eq!(proofs[&0]["mask"], 2);
        assert_eq!(map[0], 7);
    }
    // Conditional fixture for 0123457-468. Only the listed cells remain open.
    fn fixture() -> (Mixed, Vec<u8>) {
        let t = TensorF2 {
            dims: [6, 10, 14],
            bits: vec![
                17, 35, 68, 136, 2, 4, 8, 0, 0, 0, 257, 514, 1797, 1032, 0, 514, 0, 1540, 1032, 0,
                2049, 4338, 8196, 14345, 192, 64, 4226, 0, 8196, 12296, 0, 480, 272, 0, 736, 1824,
                1024, 1344, 1152, 0, 0, 2064, 0, 2064, 4128, 8256, 14496, 0, 8256, 10368, 0, 0,
                2304, 2304, 0, 4608, 4608, 8960, 16128, 7168,
            ],
        };
        let p = Mixed::fixed(&t, &[(1, 512), (0, 32)]).unwrap();
        let mut map = vec![6; p.branches()];
        for id in [
            32, 45, 365, 512, 520, 525, 813, 832, 840, 845, 1005, 1517, 1581, 1965, 2048, 2056,
            2061, 2144, 2157, 2221, 2368, 2376, 2381, 2528, 2541, 2925, 3309, 3501, 3693, 3757,
            3789, 4173, 4269, 4493, 4653, 4845, 4973, 5357, 5485, 5741, 5933, 6381, 6509, 6829,
            7176, 7181, 7277, 7341, 7469, 7725, 7917, 8045, 8109, 8301, 8365, 8576, 8589, 8928,
            8941, 9069, 9133, 9261, 9453, 9581, 9728, 9736, 9741, 9837, 9901, 10048, 10061, 10285,
            10477, 10829, 10925, 11053, 11149, 11264, 11272, 11277, 11437, 11565, 11597, 11757,
            11821, 12000, 12013, 12141, 12653, 12909, 13421, 13485, 13869, 14445, 14637, 14669,
            14829, 15405, 16365,
        ] {
            map[id] = 9;
        }
        (p, map)
    }
    #[test]
    fn tight_compatibility() {
        let (p, map) = fixture();
        let first = p.first().unwrap();
        let mut table = Capacity::new(&first, 20).unwrap();
        let open = [16, 224, 352];
        for i in 0..first.branches() {
            if !open.contains(&i) {
                assert!(table.record(&first, i, 19));
            }
        }
        assert!(tight_parent(&p, &map, &table, &open, || true).is_none());
        assert!(tight_row(&p, &map, 352, false, || true).is_none());
        let v = tight_parent(&p, &map, &table, &open, || false).unwrap();
        assert!(table.tight_cut(&reducer(), &[]).is_none());
        assert_eq!(v["bases"], 168);
        assert_eq!(v["residuals"], 6);
        let v = tight_row(&p, &map, 352, false, || false).unwrap();
        assert_eq!(v["residuals"], 168);
    }
    #[test]
    fn rank_four_row_and_interruption() {
        let t = TensorF2 {
            dims: [6, 10, 14],
            bits: vec![
                17, 211, 68, 136, 194, 68, 136, 0, 0, 0, 256, 512, 1793, 1024, 0, 514, 0, 1540,
                1032, 0, 2049, 4098, 8196, 14345, 0, 0, 4098, 0, 8196, 12296, 0, 480, 272, 0, 736,
                1824, 1024, 1344, 1152, 0, 0, 2064, 0, 2064, 4128, 8256, 14496, 0, 8256, 10368, 0,
                0, 2304, 2304, 0, 4608, 4608, 8960, 16128, 7168,
            ],
        };
        let p = Mixed::fixed(&t, &[(1, 1), (0, 1)]).unwrap();
        let mut map = vec![6; p.branches()];
        for a in [0, 1, 3, 4] {
            map[29 * 32 + a] = 9;
        }
        assert!(tight_row(&p, &map, 29, false, || false).is_none());
        assert!(tight_row(&p, &map, 29, true, || true).is_none());
        let proof = tight_row(&p, &map, 29, true, || false).unwrap();
        assert_eq!(proof["bases"], 20160);
        map[29 * 32 + 5] = 7;
        assert!(tight_row(&p, &map, 29, true, || false).is_none());
    }
    #[test]
    fn surviving_span() {
        let (p, map) = fixture();
        let v = parent(&p, &map, None, true).unwrap();
        assert_eq!(v["outer"]["rule"], "span");
        assert_eq!(v["outer"]["live"], json!([528, 736, 864]));
        assert!(parent(&p, &map, Some(Instant::now()), true).is_none());
    }
}
