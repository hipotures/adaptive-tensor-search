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
fn span(table: &Capacity, cover: bool) -> Option<Value> {
    let s = table.span_cut(&reducer(), cover)?;
    Some(
        json!({"rule":"span","mask":s.mask,"rank":s.rank,"live":s.live,"forms":s.forms,"cover":s.cover}),
    )
}
fn row(plan: &Mixed, map: &[u8], i: usize, cap: usize, nodes: usize) -> Option<Value> {
    let (next, mut table) = grid(plan, map, i, cap)?;
    if nodes == 4096 {
        if let Some(proof) = span(&table, false) {
            return Some(proof);
        }
    }
    let tree = ReductionTree {
        config: ReductionConfig {
            nodes,
            fail_fast: true,
        },
    };
    let c = if cap == 18 {
        // At cap 18 we need a complete test even at unit multiplicity.
        table.refine_nested(CHECKS, |p, j, g| {
            p.child(j)
                .is_some_and(|t| tree.inspect(&t, g).decision == Decision::Excluded)
        })?
    } else {
        table.inspect(&tree, CHECKS)?
    };
    assert!(c.check(&next, cap, |p, e| {
        (e.cap == 18 && cut(map[cell(plan, i, e.index)]))
            || (e.cap <= 18
                && tree.inspect(&p.child(e.index).unwrap(), e.cap).decision == Decision::Excluded)
    }));
    let mut v = proof(c);
    v["premises"].as_array_mut().unwrap().retain(|e| e[3] != 18);
    v["nodes"] = json!(nodes);
    Some(v)
}
fn tight(table: &Capacity, rows: &[(usize, Capacity)]) -> Option<Value> {
    let s = table.tight_cut(&reducer(), rows)?;
    Some(
        json!({"rule":"tight","mask":s.mask,"live":s.live,"bases":s.bases,"residuals":s.residuals}),
    )
}

fn tight_parent(plan: &Mixed, map: &[u8], outer: &mut Capacity, open: &[usize]) -> Option<Value> {
    if open.len() > 3 {
        return None;
    }
    let first = plan.first()?;
    let mut rows = vec![];
    let mut caps = BTreeMap::new();
    for &i in open {
        let proof = row(plan, map, i, 18, 262144)?;
        caps.insert(i, proof);
        assert!(outer.record(&first, i, 18));
        rows.push((i, grid(plan, map, i, 19)?.1));
    }
    let mut result = tight(outer, &rows)?;
    result["cap18"] = json!(caps);
    Some(result)
}

fn tight_row(plan: &Mixed, map: &[u8], i: usize) -> Option<Value> {
    let (next, mut table) = grid(plan, map, i, 19)?;
    let live: Vec<_> = (0..next.branches())
        .filter(|&j| !cut(map[cell(plan, i, j)]))
        .collect();
    if live.len() > 3 {
        return None;
    }
    for &j in &live {
        if tree().inspect(&next.child(j)?, 17).decision != Decision::Excluded {
            return None;
        }
        assert!(table.record(&next, j, 17));
    }
    let mut result = tight(&table, &[])?;
    result["cap17"] = json!(live);
    Some(result)
}
pub(super) fn parent(plan: &Mixed, map: &[u8], deadline: Option<Instant>) -> Option<Value> {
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
        } else if let Some(v) = row(plan, map, i, 19, 4096) {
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
            if let Some(v) = row(plan, map, i, 19, 262144) {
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
        if let Some(v) = span(&outer, true).or_else(|| tight_parent(plan, map, &mut outer, &open)) {
            v
        } else {
            if open.len() > 16 {
                return None;
            }
            for &i in &open {
                if expired() {
                    return None;
                }
                if let Some(v) = tight_row(plan, map, i) {
                    proofs.insert(i, v);
                    assert!(outer.record(&first, i, 19));
                }
            }
            if open.iter().all(|i| proofs.contains_key(i)) {
                json!({"rule":"all_rows"})
            } else {
                span(&outer, true)?
            }
        }
    };
    Some(json!({"outer":conclusion,"rows":proofs,"uses_grid":true}))
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let v = tight_parent(&p, &map, &mut table, &open).unwrap();
        assert_eq!(v["bases"], 168);
        assert_eq!(v["residuals"], 6);
        let v = tight_row(&p, &map, 352).unwrap();
        assert_eq!(v["residuals"], 168);
    }
    #[test]
    fn surviving_span() {
        let (p, map) = fixture();
        let v = parent(&p, &map, None).unwrap();
        assert_eq!(v["outer"]["rule"], "span");
        assert_eq!(v["outer"]["live"], json!([528, 736, 864]));
        assert!(parent(&p, &map, Some(Instant::now())).is_none());
    }
}
