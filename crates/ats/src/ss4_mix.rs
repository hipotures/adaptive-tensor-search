//! Treatment-only escape from a certified inverse pivot. A candidate is a
//! verified factorization, never evidence of a rank improvement on its own.
use crate::ss4_discovery::{reduce_slice, verify};
use crate::ss4_policy::ORBIT_LUT;
use anyhow::{Result, ensure};
use fmm::scheme::{Scheme, Term};
use rand::{Rng, seq::SliceRandom};
use serde::Serialize;

mod coupled;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Move {
    pub expand: [usize; 4],
    pub mix: [usize; 4],
    pub turn: [usize; 4],
}
fn elliptic(ts: &[Term]) -> bool {
    ts.iter().any(|t| {
        t[..2]
            .iter()
            .any(|&v| matches!(ORBIT_LUT[v as usize], 3 | 6))
    })
}
// x_P becomes x_P+y_P, y_R becomes y_R+x_R. The cross terms cancel
// against the new term y_P (x_Q+y_Q) x_R over F2.
fn expand(ts: &mut Vec<Term>, [i, j, p, q]: [usize; 4]) {
    let r = 3 - p - q;
    let mut mid = ts[i];
    mid[p] = ts[j][p];
    mid[q] ^= ts[j][q];
    ts[i][p] ^= ts[j][p];
    ts[j][r] ^= ts[i][r];
    ts.push(mid);
}
fn flip(ts: &mut [Term], [i, j, d, p]: [usize; 4]) {
    let q = 3 - d - p;
    debug_assert_eq!(ts[i][d], ts[j][d]);
    ts[i][p] ^= ts[j][p];
    ts[j][q] ^= ts[i][q];
}
fn paired(a: Term, b: Term) -> bool {
    (a[0] == b[0]) as u8 + (a[1] == b[1]) as u8 + (a[2] == b[2]) as u8 >= 2
}
fn settled(ts: &[Term]) -> bool {
    ts.iter()
        .enumerate()
        .all(|(i, &t)| !t.contains(&0) && !ts[..i].iter().any(|&u| paired(t, u)))
}
// Enumerate both distinct F2 flips for each shared axis of each pair.
fn any_flip(ts: &[Term], mut visit: impl FnMut([usize; 4]) -> bool) -> bool {
    for i in 0..ts.len() {
        for j in 0..i {
            for d in 0..3 {
                if ts[i][d] == ts[j][d]
                    && (visit([i, j, d, (d + 1) % 3]) || visit([i, j, d, (d + 2) % 3]))
                {
                    return true;
                }
            }
        }
    }
    false
}
fn immediate(ts: &[Term]) -> bool {
    // ts is already settled, so at most the two changed terms can start a merge.
    any_flip(ts, |[i, j, d, p]| {
        let q = 3 - d - p;
        let (mut a, mut b) = (ts[i], ts[j]);
        a[p] ^= b[p];
        b[q] ^= a[q];
        a[p] == 0
            || b[q] == 0
            || paired(a, b)
            || ts
                .iter()
                .enumerate()
                .any(|(k, &t)| k != i && k != j && (paired(t, a) || paired(t, b)))
    })
}
fn short_exit(ts: &[Term]) -> bool {
    if immediate(ts) || reduce_slice(ts).is_some() {
        return true;
    }
    let mut next = ts.to_vec();
    any_flip(ts, |m| {
        flip(&mut next, m);
        let reduced = immediate(&next);
        flip(&mut next, m);
        reduced
    })
}
pub fn propose(
    s: &Scheme,
    [_, a, b, c]: [usize; 4],
    rng: &mut impl Rng,
) -> Result<Option<(Scheme, Move)>> {
    let ts = &s.terms;
    let tri = [a, b, c];
    ensure!(
        ts.len() == 33 && tri.iter().all(|&i| i < 33),
        "invalid pivot expansion"
    );
    let frozen = isolated_indices(ts);
    expand_and_mix(s, &tri, &frozen, &[], rng)
}

fn isolated_indices(ts: &[Term]) -> Vec<usize> {
    (0..ts.len())
        .filter(|&i| {
            !ts.iter()
                .enumerate()
                .any(|(j, y)| j != i && (0..3).any(|d| ts[i][d] == y[d]))
        })
        .collect()
}
pub fn isolated(s: &Scheme) -> Vec<Term> {
    isolated_indices(&s.terms)
        .into_iter()
        .map(|i| s.terms[i])
        .collect()
}
/// Terms retain their original indices through expansion and both flips.
/// Reuse a changed term and bring in two still untouched isolated terms.
pub fn link(
    original: &Scheme,
    first: &Scheme,
    rng: &mut impl Rng,
) -> Result<Option<(Scheme, Move)>> {
    ensure!(
        original.rank() == 33 && first.rank() == 34,
        "invalid linked expansion"
    );
    let core = isolated(original);
    let active: Vec<_> = (0..34)
        .filter(|&i| original.terms.get(i) != Some(&first.terms[i]))
        .collect();
    let frozen: Vec<_> = isolated_indices(&first.terms)
        .into_iter()
        .filter(|&i| !active.contains(&i) && core.contains(&first.terms[i]))
        .collect();
    expand_and_mix(first, &active, &frozen, &core, rng)
}
fn expand_and_mix(
    s: &Scheme,
    active: &[usize],
    frozen: &[usize],
    core: &[Term],
    rng: &mut impl Rng,
) -> Result<Option<(Scheme, Move)>> {
    let ts = &s.terms;
    let new = ts.len();
    // Require a new XOR to touch a second previously isolated term. Skip
    // reductions entirely: this proposal only constructs new E34 or E35 starts.
    let mut moves = Vec::new();
    for &x in active {
        for &y in frozen {
            for (i, j) in [(x, y), (y, x)] {
                for p in 0..3 {
                    for q in [(p + 1) % 3, (p + 2) % 3] {
                        let r = 3 - p - q;
                        for &k in frozen {
                            if k == y {
                                continue;
                            }
                            for (u, d) in [(i, p), (j, r), (new, q)] {
                                if ts[k][d] == (ts[i][d] ^ ts[j][d]) {
                                    for f in [(d + 1) % 3, (d + 2) % 3] {
                                        moves.push(([i, j, p, q], [u, k, d, f]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    moves.shuffle(rng);
    for (plus, mix) in moves.into_iter().take(128) {
        let mut candidate = s.clone();
        let z = &mut candidate.terms;
        expand(z, plus);
        if !settled(z) || !elliptic(z) {
            continue;
        }
        flip(z, mix);
        if !settled(z) || !elliptic(z) || immediate(z) {
            continue;
        }
        let mut turns = Vec::new();
        any_flip(z, |m| {
            if [plus[0], plus[1], new, mix[1]]
                .iter()
                .any(|k| m[0] == *k || m[1] == *k)
            {
                turns.push(m);
            }
            false
        });
        turns.shuffle(rng);
        for turn in turns {
            flip(z, turn);
            if elliptic(z)
                && settled(z)
                && (core.is_empty() || core.iter().filter(|x| !z.contains(x)).take(4).count() == 4)
                && !short_exit(z)
            {
                verify(&candidate)?;
                return Ok(Some((
                    candidate,
                    Move {
                        expand: plus,
                        mix,
                        turn,
                    },
                )));
            }
            flip(z, turn);
        }
    }
    Ok(None)
}
/// The ordered basis fixes the output factors for each translated slice.
#[derive(Debug, Serialize)]
pub struct Shift {
    axis: usize,
    delta: u128,
    indices: Vec<usize>,
    basis: Vec<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    second: Option<coupled::SecondSlice>,
}

fn extend(span: &mut Vec<u128>, v: u128) {
    if !span.contains(&v) {
        for k in 0..span.len() {
            span.push(span[k] ^ v);
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum ShiftMode {
    Off,
    Full,
    Half(u8),
    Coupled,
}

pub fn trace_one(t: &Term) -> bool {
    (t[2] & 0x8421).count_ones() % 2 == 1
}

// Each mask pair represents one five-term choice. The v10 case uses the
// original ordering of the 252 traceless masks and the same RNG calls.
fn mask_pairs(ones: u8) -> Vec<(u16, u16)> {
    let masks = |n: u32, k: u8| {
        if k == 0 {
            return vec![0u16];
        }
        (0..(1u32 << n))
            .filter(|m| m.count_ones() == u32::from(k))
            .map(|m| m as u16)
            .collect::<Vec<_>>()
    };
    let b = masks(16, ones);
    masks(10, 5 - ones)
        .into_iter()
        .flat_map(|a| b.iter().map(move |&m| (a, m)))
        .collect()
}

/// The full neighbor is a prediction in fixed coordinates, not a discovery.
pub fn full_neighbor(s: &Scheme, d: usize, delta: u128) -> Vec<Term> {
    let mut set = isolated(s);
    for t in &mut set {
        if !trace_one(t) {
            t[d] ^= delta;
        }
    }
    set
}

/// In the certified family the ten isolated terms with tr(C)=0 are exactly
/// those moved between nearest distinct sets of isolated terms. Adding the
/// tripled factor to each changes a single slice. Rebuild that slice from
/// its 16 columns, including the contribution of the original three terms.
pub fn shift_core(
    s: &Scheme,
    [d, i, j, k]: [usize; 4],
    mode: ShiftMode,
    rng: &mut impl Rng,
) -> Result<Option<(Scheme, Shift)>> {
    let tri = [i, j, k];
    ensure!(
        s.rank() == 33 && d < 2 && tri.iter().all(|&x| x < 33),
        "invalid shift certificate"
    );
    let delta = s.terms[i][d];
    ensure!(
        i != j && i != k && j != k && tri.iter().all(|&x| s.terms[x][d] == delta),
        "invalid common factor"
    );
    let (ones, zeros): (Vec<_>, Vec<_>) = isolated_indices(&s.terms)
        .into_iter()
        .partition(|&x| trace_one(&s.terms[x]));
    if zeros.len() != 10 || ones.len() != 16 {
        return Ok(None);
    }
    match mode {
        ShiftMode::Off => Ok(None),
        ShiftMode::Full => factor_shift(s, tri, d, delta, zeros, rng),
        ShiftMode::Coupled => coupled::propose(s, d, delta, &ones, rng),
        ShiftMode::Half(count) => {
            ensure!(count <= 5, "invalid number of trace-one terms");
            let mut masks = mask_pairs(count);
            masks.shuffle(rng);
            for (a, b) in masks {
                let mut subset = Vec::with_capacity(5);
                for (mut mask, pool) in [(a, &zeros), (b, &ones)] {
                    while mask != 0 {
                        subset.push(pool[mask.trailing_zeros() as usize]);
                        mask &= mask - 1;
                    }
                }
                subset.sort_unstable();
                if let Some(pair) = factor_shift(s, tri, d, delta, subset, rng)? {
                    return Ok(Some(pair));
                }
            }
            Ok(None)
        }
    }
}

fn factor_shift(
    s: &Scheme,
    tri: [usize; 3],
    d: usize,
    delta: u128,
    indices: Vec<usize>,
    rng: &mut impl Rng,
) -> Result<Option<(Scheme, Shift)>> {
    let mut out = s.clone();
    out.terms.clear();
    let mut cols = [0u128; 16];
    for (x, &term) in s.terms.iter().enumerate() {
        let mut t = term;
        if indices.contains(&x) || tri.contains(&x) {
            for (p, col) in cols.iter_mut().enumerate() {
                if t[2] >> p & 1 != 0 {
                    *col ^= t[1 - d];
                }
            }
            t[d] ^= delta;
        }
        if !tri.contains(&x) {
            out.terms.push(t);
        }
    }
    let mut space = vec![0];
    for col in cols {
        extend(&mut space, col);
    }
    if space.len() != 32 {
        return Ok(None);
    }
    let Some(ell) = space
        .iter()
        .copied()
        .find(|&v| matches!(ORBIT_LUT[v as usize], 3 | 6))
    else {
        return Ok(None);
    };
    // Each shifted trace-one term moves away from both the original and the
    // ten-term neighbor. Require the exact intended set, including isolation.
    let expected: Vec<_> = isolated_indices(&s.terms)
        .into_iter()
        .map(|i| {
            let mut term = s.terms[i];
            if indices.contains(&i) {
                term[d] ^= delta;
            }
            term
        })
        .collect();
    let moved_ones = indices.iter().filter(|&&i| trace_one(&s.terms[i])).count();
    let original = isolated(s);
    let neighbor = full_neighbor(s, d, delta);
    for _ in 0..64 {
        space.shuffle(rng);
        let mut span = vec![0, ell];
        let mut basis = vec![ell];
        for &v in &space {
            if !span.contains(&v) {
                extend(&mut span, v);
                basis.push(v);
            }
            if basis.len() == 5 {
                break;
            }
        }
        let mut outputs = [0u128; 5];
        for (p, &col) in cols.iter().enumerate() {
            let code = span.iter().position(|&x| x == col).unwrap();
            for (r, c) in outputs.iter_mut().enumerate() {
                *c |= (((code >> r) & 1) as u128) << p;
            }
        }
        out.terms.truncate(30);
        for (&v, c) in basis.iter().zip(outputs) {
            let mut t = [delta, delta, c];
            t[1 - d] = v;
            out.terms.push(t);
        }
        let after = isolated(&out);
        if settled(&out.terms)
            && elliptic(&out.terms)
            && after.len() == 26
            && expected.iter().all(|t| after.contains(t))
            && original.iter().filter(|x| !after.contains(x)).count() == indices.len()
            && neighbor.iter().filter(|x| !after.contains(x)).count()
                == 10 - indices.len() + 2 * moved_ones
            && !short_exit(&out.terms)
        {
            verify(&out)?;
            return Ok(Some((
                out,
                Shift {
                    axis: d,
                    delta,
                    indices,
                    basis,
                    second: None,
                },
            )));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ss4_discovery::classify;
    use crate::ss4_policy::{ELLIPTIC_VECS, apply_tau, canon_c32_scheme};
    use rand::{SeedableRng, rngs::StdRng};
    #[test]
    fn ten_term_shift_on_all_slices_and_transposes() -> Result<()> {
        let base = canon_c32_scheme();
        let mut rng = StdRng::seed_from_u64(20261230);
        let mut shifts = 0;
        for i in 0..32 {
            let [_, b, x] = base.terms[i];
            let Some(j) = (i + 1..32).find(|&j| base.terms[j][1] == b) else {
                continue;
            };
            let mut s = base.clone();
            let v = u128::from(ELLIPTIC_VECS[0]);
            s.terms[i][0] ^= v;
            s.terms[j][0] ^= v;
            s.terms.push([v, b, x ^ base.terms[j][2]]);
            for start in [&s, &apply_tau(&s)] {
                let cert = classify(start)?.1.unwrap();
                let mut coupled_rng = StdRng::seed_from_u64(20261230);
                let (two, recipe) = shift_core(start, cert, ShiftMode::Coupled, &mut coupled_rng)?.unwrap();
                verify(&two)?;
                assert_eq!(two.rank(), 35);
                let old_terms = isolated(start);
                let new_terms = isolated(&two);
                assert_eq!(new_terms.len(), 26);
                let changed: Vec<_> = old_terms.iter().filter(|t| !new_terms.contains(t)).collect();
                assert_eq!(changed.len(), 3);
                assert!(changed.iter().all(|t| trace_one(t)));
                assert!(elliptic(&two.terms) && settled(&two.terms) && !short_exit(&two.terms));
                assert_eq!(recipe.axis, cert[0]);
                assert!(recipe.second.is_some());
                let (shifted, m) = shift_core(start, cert, ShiftMode::Full, &mut rng)?.unwrap();
                verify(&shifted)?;
                assert_eq!(shifted.rank(), 35);
                assert_eq!(m.basis.len(), 5);
                assert_eq!(m.indices.len(), 10);
                let old = isolated(start);
                let new = isolated(&shifted);
                assert_eq!(new.len(), 26);
                assert_eq!(new.iter().filter(|t| old.contains(t)).count(), 16);
                for i in m.indices {
                    let mut t = start.terms[i];
                    t[m.axis] ^= m.delta;
                    assert!(new.contains(&t));
                }
                assert!(elliptic(&shifted.terms) && !short_exit(&shifted.terms));
                let (partial, p) = shift_core(start, cert, ShiftMode::Half(0), &mut rng)?.unwrap();
                verify(&partial)?;
                let set = isolated(&partial);
                assert_eq!(p.indices.len(), 5);
                assert_eq!(partial.rank(), 35);
                assert_eq!(set.len(), 26);
                assert_eq!(set.iter().filter(|t| old.contains(t)).count(), 21);
                assert_eq!(set.iter().filter(|t| new.contains(t)).count(), 21);
                assert!(
                    full_neighbor(start, p.axis, p.delta)
                        .iter()
                        .all(|t| new.contains(t))
                );
                assert!(elliptic(&partial.terms) && !short_exit(&partial.terms));
                for count in 1..=5 {
                    let (next, recipe) =
                        shift_core(start, cert, ShiftMode::Half(count), &mut rng)?.unwrap();
                    verify(&next)?;
                    assert_eq!(next.rank(), 35);
                    assert!(elliptic(&next.terms) && !short_exit(&next.terms));
                    let changed = isolated(&next);
                    assert_eq!(changed.len(), 26);
                    assert_eq!(recipe.indices.len(), 5);
                    assert_eq!(changed.iter().filter(|t| old.contains(t)).count(), 21);
                    assert_eq!(
                        changed.iter().filter(|t| new.contains(t)).count(),
                        21 - 2 * count as usize
                    );
                    assert_eq!(
                        recipe
                            .indices
                            .iter()
                            .filter(|&&i| trace_one(&start.terms[i]))
                            .count(),
                        count as usize
                    );
                    for i in recipe.indices {
                        let mut t = start.terms[i];
                        t[recipe.axis] ^= recipe.delta;
                        assert!(changed.contains(&t));
                    }
                }
                shifts += 1;
            }
        }
        assert_eq!(shifts, 6);
        Ok(())
    }
    #[test]
    fn masks_cover_all_five_term_subsets_once() {
        for (k, n) in [252, 3360, 14400, 25200, 18200, 4368]
            .into_iter()
            .enumerate()
        {
            let mut masks = mask_pairs(k as u8);
            assert!(
                masks.iter().all(
                    |(a, b)| a.count_ones() + b.count_ones() == 5 && b.count_ones() == k as u32
                )
            );
            masks.sort_unstable();
            masks.dedup();
            assert_eq!(masks.len(), n);
        }
    }
    #[test]
    fn replay_mixed_pivot_and_exhaust_two_flip_neighborhood() -> Result<()> {
        let mut s = canon_c32_scheme();
        let [_, b, x] = s.terms[6];
        let j = (7..32).find(|&j| s.terms[j][1] == b).unwrap();
        let y = s.terms[j][2];
        let v = u128::from(ELLIPTIC_VECS[0]);
        s.terms[6][0] ^= v;
        s.terms[j][0] ^= v;
        s.terms.push([v, b, x ^ y]);
        let mut rng = StdRng::seed_from_u64(20261230);
        for start in [&s, &apply_tau(&s)] {
            let cert = classify(start)?.1.unwrap();
            let (out, m) = propose(start, cert, &mut rng)?.unwrap();
            let mut work = start.clone();
            expand(&mut work.terms, m.expand);
            verify(&work)?;
            assert!(immediate(&work.terms));
            for step in [m.mix, m.turn] {
                flip(&mut work.terms, step);
                verify(&work)?;
            }
            assert_eq!(out.terms, work.terms);
            assert_eq!(out.rank(), 34);
            let (second, path) = link(start, &out, &mut rng)?.unwrap();
            let mut proof = out.clone();
            expand(&mut proof.terms, path.expand);
            verify(&proof)?;
            for m in [path.mix, path.turn] {
                flip(&mut proof.terms, m);
                verify(&proof)?;
            }
            assert_eq!(proof.terms, second.terms);
            assert_eq!(second.rank(), 35);
            assert!(!short_exit(&second.terms));
            assert!(
                isolated(start)
                    .iter()
                    .filter(|x| !second.terms.contains(x))
                    .count()
                    >= 4
            );
            assert!(elliptic(&out.terms));
            any_flip(&out.terms, |a| {
                let mut t = out.terms.clone();
                flip(&mut t, a);
                assert!(settled(&t));
                any_flip(&t, |b| {
                    let mut u = t.clone();
                    flip(&mut u, b);
                    assert!(settled(&u));
                    false
                });
                false
            });
        }
        Ok(())
    }
}
