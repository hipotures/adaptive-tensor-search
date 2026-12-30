use nodus::tensor_f2::{Answer, Encoding, TensorF2, Triple};
use serde::{Deserialize, Serialize};

#[derive(Default, Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    pub path: Vec<u8>,
    pub review: bool,
}

pub struct Problem {
    pub fixed: Vec<Triple>,
    pub start: Vec<Triple>,
    pub r: usize,
    pub t: TensorF2,
    order: Vec<usize>,
    width: usize,
    cuts: Vec<(usize, usize)>,
}
fn rank(mut rows: Vec<u32>) -> usize {
    let mut n = 0;
    while let Some(x) = rows.pop() {
        if x == 0 {
            continue;
        }
        n += 1;
        let mask = x & x.wrapping_neg();
        for y in &mut rows {
            if *y & mask != 0 {
                *y ^= x
            }
        }
    }
    n
}
impl Problem {
    pub fn new(code: &str) -> Self {
        let (a, mut start) = crate::prior::reference();
        let ids = crate::indices(code);
        let mut fixed = vec![];
        let mut t = TensorF2::symmetric(4);
        for (i, x) in a.into_iter().enumerate() {
            if ids.contains(&i) {
                start.push(x)
            } else {
                fixed.push(x);
                t.toggle(x)
            }
        }
        assert!(t.verified(&start));
        // Put the released diagonal coordinates first in the supported order.
        let order = vec![0, 4, 7, 9, 1, 2, 3, 5, 6, 8];
        let bits = t.bits.clone();
        for (i, &j) in order.iter().enumerate() {
            t.bits[10 * i..10 * i + 10].copy_from_slice(&bits[10 * j..10 * j + 10]);
        }
        Self::init(t, 31 - fixed.len(), fixed, start, order)
    }
    fn init(
        t: TensorF2,
        r: usize,
        fixed: Vec<Triple>,
        start: Vec<Triple>,
        order: Vec<usize>,
    ) -> Self {
        let support = t.support();
        let width = support.iter().map(Vec::len).sum();
        let mut cuts = vec![];
        let b = t.dims[1];
        // Contract with every A functional. Every active term contributes
        // a matrix of rank at most one. Unknown bits count as possible hits.
        for h in 1usize..1usize << support[0].len() {
            let mut rows = vec![0; b];
            for (i, &a) in support[0].iter().enumerate() {
                if h >> i & 1 != 0 {
                    for j in 0..b {
                        rows[j] ^= t.bits[a * b + j]
                    }
                }
            }
            cuts.push((h, rank(rows)));
        }
        cuts.sort_by_key(|&(h, q)| (usize::BITS - h.leading_zeros(), usize::MAX - q));
        Self {
            fixed,
            start,
            r,
            t,
            order,
            width,
            cuts,
        }
    }
    fn restore(&self, v: Vec<Triple>) -> Vec<Triple> {
        v.into_iter()
            .map(|[a, b, c]| {
                [
                    self.order
                        .iter()
                        .enumerate()
                        .fold(0, |x, (i, j)| x | ((a >> i & 1) << j)),
                    b,
                    c,
                ]
            })
            .collect()
    }
    // Select the shortest unfinished block, then the leftmost. The next
    // column is 0^k 1^(len-k) by lex order. Children partition the parent.
    fn block(&self, p: &[Vec<bool>]) -> Option<(usize, usize)> {
        let (i, a) = p
            .iter()
            .enumerate()
            .filter(|(_, v)| v.len() < self.width)
            .min_by_key(|(_, v)| v.len())?;
        Some((i, p[i..].iter().take_while(|v| *v == a).count()))
    }
    fn extend(p: &mut [Vec<bool>], (i, n): (usize, usize), k: usize) {
        assert!(k <= n);
        for j in 0..n {
            p[i + j].push(j >= k)
        }
    }
    pub fn prefixes(&self, c: &Cell) -> Vec<Vec<bool>> {
        let mut p = vec![vec![]; self.r];
        for &k in &c.path {
            let b = self.block(&p).unwrap();
            Self::extend(&mut p, b, k as usize)
        }
        p
    }
    fn viable(&self, p: &[Vec<bool>]) -> bool {
        let a = self.t.support()[0].len();
        let v: Vec<_> = p
            .iter()
            .map(|row| {
                let mask = (1usize << row.len().min(a)) - 1;
                let bits = row
                    .iter()
                    .take(a)
                    .enumerate()
                    .fold(0usize, |x, (i, &b)| x | ((b as usize) << i));
                (mask, bits)
            })
            .collect();
        let max = v.iter().map(|x| x.0).max().unwrap_or(0);
        for &(h, q) in &self.cuts {
            if h > max {
                break;
            }
            if v.iter()
                .filter(|&&(m, z)| h & !m != 0 || (h & z).count_ones() % 2 != 0)
                .count()
                < q
            {
                return false;
            }
        }
        true
    }
    pub fn children(&self, c: &Cell) -> (Vec<Cell>, usize) {
        let p = self.prefixes(c);
        let b = self.block(&p).unwrap();
        let mut out = vec![];
        for k in 0..=b.1 {
            let mut q = p.clone();
            Self::extend(&mut q, b, k);
            if self.viable(&q) {
                let mut path = c.path.clone();
                path.push(k as u8);
                out.push(Cell {
                    path,
                    review: false,
                });
            }
        }
        let cut = b.1 + 1 - out.len();
        (out, cut)
    }
    pub fn solve(&self, c: &Cell, ms: u64) -> Answer {
        let p = self.prefixes(c);
        if self.block(&p).is_none() {
            let axes = self.t.support();
            let mut terms = vec![];
            for row in p {
                let mut it = row.into_iter();
                let v: Triple = std::array::from_fn(|i| {
                    axes[i]
                        .iter()
                        .fold(0, |x, &j| x | ((it.next().unwrap() as u32) << j))
                });
                if !v.contains(&0) {
                    terms.push(v)
                }
            }
            return if self.t.verified(&terms) {
                Answer::Verified(self.restore(terms))
            } else {
                Answer::Unsat
            };
        }
        let ans = self.t.complete_ordered(
            self.r,
            ms,
            if c.review { 2 } else { 16 },
            &p,
            if c.review {
                Encoding::ChainCnf
            } else {
                Encoding::NativeXor
            },
        );
        if let Answer::Verified(ts) = ans {
            Answer::Verified(self.restore(ts))
        } else {
            ans
        }
    }
    pub fn leaf(&self, c: &Cell) -> bool {
        self.block(&self.prefixes(c)).is_none()
    }
    pub fn witness(&self, mut v: Vec<Triple>) -> Vec<Triple> {
        assert!(v.len() <= self.r);
        v.extend_from_slice(&self.fixed);
        assert!(v.len() <= 31 && TensorF2::symmetric(4).verified(&v));
        crate::prior::verify(&v);
        v
    }
}

// F2 pair move for equal factors. The extra cross terms cancel.
// A random split or a plus move unlocks disconnected reference starts.
#[cfg(test)]
fn reduce(v: &mut Vec<Triple>) {
    v.retain(|a| !a.contains(&0));
    'outer: loop {
        for i in 0..v.len() {
            for j in 0..i {
                let a = v[i];
                let b = v[j];
                if (0..3).filter(|&k| a[k] == b[k]).count() >= 2 {
                    v.swap_remove(i);
                    if let Some(k) = (0..3).find(|&k| a[k] != b[k]) {
                        v[j][k] ^= a[k]
                    } else {
                        v.swap_remove(j);
                    }
                    continue 'outer;
                }
            }
        }
        break;
    }
}
#[cfg(test)]
fn rnd(seed: &mut u64, n: usize) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    ((*seed as u128 * n as u128) >> 64) as usize
}
#[cfg(test)]
fn step(v: &mut Vec<Triple>, seed: &mut u64, plus: bool) -> bool {
    let i = rnd(seed, v.len());
    let j = (i + 1 + rnd(seed, v.len() - 1)) % v.len();
    let k = rnd(seed, 3);
    let u = (k + 1) % 3;
    let w = (k + 2) % 3;
    let a = v[i];
    let b = v[j];
    if plus && a[k] != b[k] {
        // Split a into (a[k]+b[k]) and b[k], then flip the second part with b.
        let mut z = a;
        z[k] ^= b[k];
        v.push(z);
        v[i][k] = b[k];
    } else if a[k] != b[k] {
        return false;
    }
    v[i][u] ^= b[u];
    v[j][w] ^= a[w];
    reduce(v);
    true
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flip_invariant() {
        let mut seed = 1345;
        for code in ["0123456", "0123457", "0123467", "0123456789abcdef"] {
            let p = Problem::new(code);
            let mut v = p.start.clone();
            for i in 0..4096 {
                if v.len() > p.r + 5 {
                    v = p.start.clone()
                }
                step(&mut v, &mut seed, i % 13 == 0);
                let mut w = p.fixed.clone();
                w.extend_from_slice(&v);
                crate::prior::verify(&w)
            }
        }
    }
    #[test]
    fn entire_partition_of_small_tensor() {
        let mut t = TensorF2::zero([2, 1, 1]);
        t.toggle([3, 1, 1]);
        let p = Problem::init(t, 2, vec![], vec![], vec![0, 1]);
        let mut work = vec![Cell::default()];
        let mut solutions = 0;
        while let Some(c) = work.pop() {
            if p.leaf(&c) {
                if matches!(p.solve(&c, 0), Answer::Verified(_)) {
                    solutions += 1
                }
            } else {
                work.extend(p.children(&c).0)
            }
        }
        // Compare with every sorted pair of bit strings, including padding.
        let mut total = 0;
        let convert = |n: u32| [(n >> 3) + ((n >> 1) & 2), n >> 1 & 1, n & 1];
        for i in 0..16 {
            for j in i..16 {
                if p.t.verified(&[convert(i), convert(j)]) {
                    total += 1
                }
            }
        }
        assert_eq!(solutions, total);
        assert!(total > 0)
    }
}
