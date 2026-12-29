//! Equal-length binary flips for a shared proposal pool. An optional exact
//! ternary parent supplies signs without changing the pool or the RNG stream.
use anyhow::{ensure, Result};
use fmm::{
    rng::Rng,
    scheme::{Ring, Scheme, Term},
};
use std::collections::HashSet;

#[derive(Clone, Debug)]
pub(crate) struct Proposal {
    pub binary: Scheme,
    pub signed: Option<Scheme>,
    /// The new AB span contains a direction outside the parent's span.
    pub outside: bool,
}

fn bits(mut x: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            return None;
        }
        let k = x.trailing_zeros() as usize;
        x &= x - 1;
        Some(k)
    })
}

/// Packed echelon basis of vec(A_i B_i^T). Store each row starting at
/// its first nonzero word and reuse the reduction buffer for all probes.
struct ProductSpan {
    width: usize,
    rows: Vec<Vec<u64>>,
    scratch: Vec<u64>,
}

impl ProductSpan {
    fn new(parent: &Scheme) -> Self {
        let [a, b, _] = parent.fmt.dims();
        let mut span = Self {
            width: b,
            rows: vec![Vec::new(); a * b],
            scratch: vec![0; (a * b).div_ceil(64)],
        };
        for &[x, y, _] in &parent.terms {
            if let Some(p) = span.pivot(x, y) {
                span.rows[p] = span.scratch[p / 64..].to_vec();
            }
        }
        span
    }

    fn pivot(&mut self, a: u128, b: u128) -> Option<usize> {
        self.scratch.fill(0);
        for i in bits(a) {
            for j in bits(b) {
                let k = i * self.width + j;
                self.scratch[k / 64] |= 1u64 << (k % 64);
            }
        }
        for w in 0..self.scratch.len() {
            while self.scratch[w] != 0 {
                let p = w * 64 + self.scratch[w].trailing_zeros() as usize;
                let row = &self.rows[p];
                if row.is_empty() {
                    return Some(p);
                }
                for (v, r) in self.scratch[w..].iter_mut().zip(row) {
                    *v ^= r;
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
struct Flip {
    i: usize,
    j: usize,
    shared: usize,
}

fn moves(ts: &[Term], rng: &mut Rng) -> [Vec<Flip>; 2] {
    let mut groups = [Vec::new(), Vec::new()];
    let mut order: Vec<_> = (0..ts.len()).collect();
    for z in 0..3 {
        let (x, y) = ((z + 1) % 3, (z + 2) % 3);
        order.sort_unstable_by_key(|&i| (ts[i][z], i));
        for group in order.chunk_by(|&i, &j| ts[i][z] == ts[j][z]) {
            for &i in group {
                for &j in group {
                    // A second common factor would produce a zero term.
                    if ts[i][x] != ts[j][x] && ts[i][y] != ts[j][y] {
                        groups[usize::from(z != 2)].push(Flip { i, j, shared: z });
                    }
                }
            }
        }
    }
    for group in &mut groups {
        for k in (1..group.len()).rev() {
            group.swap(k, rng.below(k + 1));
        }
    }
    groups
}

type Factor = (u128, u128);

fn negate((p, n): Factor) -> Factor {
    (n, p)
}

fn add((p, n): Factor, (q, m): Factor) -> Option<Factor> {
    if (p & q) | (n & m) != 0 {
        return None; // A coefficient would become +2 or -2.
    }
    Some(((p | q) & !(n | m), (n | m) & !(p | q)))
}

fn transport(parent: &Scheme, flip: Flip) -> Option<Scheme> {
    let Flip { i, j, shared: z } = flip;
    let (x, y) = ((z + 1) % 3, (z + 2) % 3);
    let get = |k: usize, d: usize| (parent.terms[k][d], parent.neg[k][d]);
    let opposite = get(i, z) == negate(get(j, z));
    if !opposite && get(i, z) != get(j, z) {
        return None;
    }
    // z_i = s*z_j. For t = ±1 use x_i += t*x_j and y_j -= s*t*y_i.
    for minus in [false, true] {
        let a = get(j, x);
        let b = get(i, y);
        let Some(u) = add(get(i, x), if minus { negate(a) } else { a }) else {
            continue;
        };
        let Some(v) = add(get(j, y), if minus == opposite { negate(b) } else { b }) else {
            continue;
        };
        let mut child = parent.clone();
        (child.terms[i][x], child.neg[i][x]) = u;
        (child.terms[j][y], child.neg[j][y]) = v;
        return Some(child);
    }
    None
}

fn same_support(binary: &Scheme, signed: &Scheme) -> bool {
    signed.ring == Ring::ZT
        && signed.fmt == binary.fmt
        && signed.rank() == binary.rank()
        && binary
            .terms
            .iter()
            .enumerate()
            .all(|(i, t)| (0..3).all(|d| t[d] == signed.terms[i][d] | signed.neg[i][d]))
}

/// Alternate shuffled C-shared and A/B-shared moves, starting with C.
/// Fill unused slots from either group. Selection is the caller's job.
pub(crate) fn proposals(
    parent: &Scheme,
    signed: Option<&Scheme>,
    seed: u64,
    limit: usize,
) -> Result<Vec<Proposal>> {
    ensure!(parent.ring == Ring::F2, "AB moves require a binary parent");
    parent.verify().map_err(anyhow::Error::msg)?;
    if let Some(s) = signed {
        s.verify().map_err(anyhow::Error::msg)?;
        ensure!(same_support(parent, s), "misaligned ternary parent");
    }
    if limit == 0 {
        return Ok(Vec::new());
    }
    let mut groups = moves(&parent.terms, &mut Rng::new(seed));
    let mut span = (!groups[0].is_empty()).then(|| ProductSpan::new(parent));
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    while out.len() < limit {
        let k = out.len() % 2;
        let Some(flip) = groups[k].pop().or_else(|| groups[1 - k].pop()) else {
            break;
        };
        let Flip { i, j, shared: z } = flip;
        let (x, y) = ((z + 1) % 3, (z + 2) % 3);
        let mut binary = parent.clone();
        binary.terms[i][x] ^= parent.terms[j][x];
        binary.terms[j][y] ^= parent.terms[i][y];
        if !seen.insert(binary.fingerprint()) {
            continue;
        }
        binary.verify().map_err(anyhow::Error::msg)?;
        // A/B-shared flips act by invertible AB column additions. Sharing
        // C adds a_j ⊗ b_i to both affected columns.
        let outside = z == 2
            && span
                .as_mut()
                .is_some_and(|s| s.pivot(parent.terms[j][0], parent.terms[i][1]).is_some());
        let exact = signed.and_then(|s| transport(s, flip));
        if let Some(s) = &exact {
            s.verify().map_err(anyhow::Error::msg)?;
            ensure!(same_support(&binary, s), "transport changed binary support");
        }
        out.push(Proposal {
            binary,
            signed: exact,
            outside,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fmm::scheme::Format;

    #[test]
    fn paired_moves_are_distinct_verified_and_reproducible() {
        let fmt = Format::new(2, 2, 2).unwrap();
        let parent = Scheme::naive(fmt);
        let mut signed = Scheme::naive_in(fmt, Ring::ZT);
        // Gauge change on one term forces opposite shared signs.
        for d in [0, 2] {
            std::mem::swap(&mut signed.terms[0][d], &mut signed.neg[0][d]);
        }
        let all = proposals(&parent, Some(&signed), 31, 100).unwrap();
        assert_eq!(all.len(), 24);
        assert_eq!(all.iter().filter(|p| p.outside).count(), 8);
        let mut seen = HashSet::new();
        for p in &all {
            assert!(seen.insert(p.binary.fingerprint()));
            assert_eq!(p.binary.rank(), parent.rank());
            p.binary.verify().unwrap();
            let z = p.signed.as_ref().unwrap();
            assert!(same_support(&p.binary, z));
            z.verify().unwrap();
        }
        let sample = proposals(&parent, None, 31, 4).unwrap();
        assert_eq!(sample.len(), 4);
        for (i, p) in sample.iter().enumerate() {
            assert!(p.signed.is_none());
            assert_eq!(p.binary, all[i].binary);
            assert_eq!(p.outside, i % 2 == 0);
        }
        assert!(proposals(&parent, None, 31, 0).unwrap().is_empty());
    }

    #[test]
    fn packed_membership_crosses_word_boundaries() {
        let parent = Scheme::naive(Format::new(1, 128, 1).unwrap());
        let mut span = ProductSpan::new(&parent);
        let high = 1u128 << 127;
        assert!(span.pivot(high, high).is_none());
        assert!(span.pivot(high, high | 1).is_some());
        assert!(span.pivot(1, 1).is_none());
    }

    #[test]
    fn invalid_or_misaligned_inputs_are_rejected() {
        let fmt = Format::new(2, 2, 2).unwrap();
        let mut parent = Scheme::naive(fmt);
        let mut signed = Scheme::naive_in(fmt, Ring::ZT);
        assert!(proposals(&signed, None, 0, 1).is_err());
        signed.terms.swap(0, 1);
        assert!(proposals(&parent, Some(&signed), 0, 1).is_err());
        parent.terms.pop();
        assert!(proposals(&parent, None, 0, 1).is_err());
    }

    #[test]
    fn no_zero_terms_or_duplicate_children() {
        let mut parent = Scheme::naive(Format::new(1, 1, 2).unwrap());
        // Both directed flips share A. Duplicating the first term twice
        // leaves the tensor unchanged and creates no new distinct flips.
        parent.terms.extend([parent.terms[0]; 2]);
        let children = proposals(&parent, None, 0, 32).unwrap();
        assert_eq!(children.len(), 2);
        assert!(children.iter().all(|p| !p.outside));
        assert_eq!(add((1, 2), (1, 0)), None);
        assert_eq!(add((1, 2), (2, 4)), Some((1, 4)));
    }
}
