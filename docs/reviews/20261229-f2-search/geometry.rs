//! Static audit of existing sk9/sk10 F2 seed files. No walk or random sampling.
use std::{
    array,
    collections::{HashMap, HashSet},
    env, fs,
    path::Path,
};

type Term = [u128; 3];

// Each later vector is zero on all earlier pivots. A pivot is a highest set bit.
#[derive(Clone, Default)]
struct Basis(Vec<u128>);
impl Basis {
    fn reduce(&self, mut v: u128) -> u128 {
        for &u in &self.0 {
            v = v.min(v ^ u);
        }
        v
    }
    fn add(&mut self, v: u128) -> bool {
        let v = self.reduce(v);
        if v == 0 {
            return false;
        }
        self.0.push(v);
        true
    }
    fn overlaps(&self, b: &Self) -> bool {
        if self.0.len() < b.0.len() {
            return b.overlaps(self);
        }
        if b.0.len() == 1 {
            return self.reduce(b.0[0]) == 0;
        }
        let mut joint = self.clone();
        b.0.iter().any(|&v| !joint.add(v))
    }
}

#[derive(Default)]
struct Block {
    terms: Vec<Term>,
    basis: [Basis; 3],
}
impl Block {
    fn add(&mut self, t: Term) {
        for (b, v) in self.basis.iter_mut().zip(t) {
            b.add(v);
        }
        self.terms.push(t);
    }
    fn overlaps(&self, b: &Self) -> bool {
        (0..3).any(|d| self.basis[d].overlaps(&b.basis[d]))
    }
}

// Existing blocks are pairwise disjoint in each factor space. After merging,
// test all earlier blocks again, as the span of a union can have new contacts.
fn partition(ts: &[Term]) -> Vec<Block> {
    let mut parts: Vec<Block> = vec![];
    for &t in ts {
        let mut next = Block::default();
        next.add(t);
        let mut i = 0;
        while i < parts.len() {
            if parts[i].overlaps(&next) {
                for x in parts.swap_remove(i).terms {
                    next.add(x);
                }
                i = 0;
            } else {
                i += 1;
            }
        }
        parts.push(next);
    }
    parts
}

// For small blocks only. Rows are vectors on the k term indices.
// Compress each factor matrix to a row basis by exact F2 elimination.
fn rows(ts: &[Term], d: usize) -> Vec<u128> {
    let mut columns = [0u128; 128];
    for (j, t) in ts.iter().enumerate() {
        let mut bits = t[d];
        while bits != 0 {
            columns[bits.trailing_zeros() as usize] |= 1u128 << j;
            bits &= bits - 1;
        }
    }
    let mut result = Basis::default();
    for x in columns {
        if x != 0 {
            result.add(x);
        }
    }
    result.0
}

// Flatten along X. Each row is a slice matrix in Y x Z coordinates.
fn slice_bound(x: &[u128], y: &[u128], z: &[u128], k: usize) -> usize {
    assert!(y.len() * z.len() <= 128);
    let mut image = Basis::default();
    for &a in x {
        let mut slice = 0;
        for &b in y {
            for &c in z {
                slice = (slice << 1) | ((a & b & c).count_ones() & 1) as u128;
            }
        }
        image.add(slice);
    }
    let q = image.0.len();
    if q == k || q == 0 || q > 12 {
        return q;
    }
    // Traverse all nonzero slices by a binary reflected Gray code.
    let mut r1 = Basis::default();
    let mut mat = 0;
    for i in 1usize..(1 << q) {
        mat ^= image.0[i.trailing_zeros() as usize];
        if rank_one(mat, z.len()) {
            r1.add(mat);
        }
        if r1.0.len() == q {
            return q;
        }
    }
    q + 1
}
fn rank_one(mut matrix: u128, width: usize) -> bool {
    let mask = (1u128 << width) - 1;
    let mut row = 0;
    while matrix != 0 {
        let v = matrix & mask;
        if v != 0 {
            if row != 0 && row != v {
                return false;
            }
            row = v;
        }
        matrix >>= width;
    }
    row != 0
}

fn block_floor(ts: &[Term]) -> usize {
    let k = ts.len();
    if k <= 1 {
        return k;
    }
    // Deliberately leave large blocks unresolved.
    if k > 17 {
        return 0;
    }
    let v: [Vec<u128>; 3] = array::from_fn(|d| rows(ts, d));
    let mut floor = 0;
    for d in 0..3 {
        let y = &v[(d + 1) % 3];
        let z = &v[(d + 2) % 3];
        if y.len() * z.len() <= 128 {
            floor = floor.max(slice_bound(&v[d], y, z, k));
            if floor == k {
                break;
            }
        }
    }
    floor
}

fn parse(path: &Path) -> Vec<Term> {
    let text = fs::read_to_string(path).unwrap();
    let header = |prefix: &str| text.lines().find_map(|s| s.strip_prefix(prefix)).unwrap();
    assert_eq!(header("# field="), "F2");
    let n = header("shape=sk").parse::<usize>().unwrap();
    assert!(n == 9 || n == 10);
    let dims = [n * (n + 1) / 2, n * (n - 1) / 2, n * n];
    let mut ts = vec![];
    for line in text
        .lines()
        .filter(|s| s.contains(':') && !s.starts_with('#'))
    {
        let (index, values) = line.split_once(':').unwrap();
        assert_eq!(ts.len(), index.parse::<usize>().unwrap());
        let mut words = values.split_ascii_whitespace();
        ts.push(array::from_fn(|d| {
            let x = u128::from_str_radix(words.next().unwrap(), 16).unwrap();
            assert!(x != 0 && x >> dims[d] == 0);
            x
        }));
        assert!(words.next().is_none());
    }
    assert_eq!(ts.len(), header("# rank=").parse::<usize>().unwrap());
    assert_eq!(ts.iter().collect::<HashSet<_>>().len(), ts.len());
    ts
}

fn median(v: &mut [usize]) -> usize {
    v.sort_unstable();
    v[v.len() / 2]
}
fn audit(dir: &Path) {
    let mut files: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_str().unwrap().ends_with(".scheme.txt"))
        .collect();
    files.sort();
    let n = files.len();
    assert!(n > 1);
    let mut freq = HashMap::<Term, u64>::new();
    let mut inputs = HashMap::<[u128; 2], u64>::new();
    let mut cross = [0u64; 3];
    let mut linked = [0u64; 3];
    let mut nnz = Vec::new();
    let mut shared = [0usize; 3];
    let (mut isolated, mut same_lane, mut split, mut certified) = (0, 0, 0, 0);
    let mut fixed = vec![];
    let mut sizes = std::collections::BTreeMap::new();
    let mut unresolved = std::collections::BTreeMap::new();
    let rank = parse(&files[0]).len();
    for f in files {
        let ts = parse(&f);
        assert_eq!(ts.len(), rank);
        nnz.push(
            ts.iter()
                .flatten()
                .map(|x| x.count_ones() as usize)
                .sum::<usize>(),
        );
        let mut groups = HashMap::<(usize, u128), Vec<usize>>::new();
        for (i, &t) in ts.iter().enumerate() {
            *freq.entry(t).or_default() += 1;
            *inputs.entry([t[0], t[1]]).or_default() += 1;
            for d in 0..3 {
                let indices = groups.entry((d, t[d])).or_default();
                for &j in indices.iter() {
                    assert_eq!((0..3).filter(|&m| ts[j][m] == t[m]).count(), 1);
                    shared[d] += 1;
                    same_lane += usize::from(i % 32 == j % 32);
                }
                indices.push(i);
            }
        }
        isolated += ts
            .iter()
            .filter(|t| (0..3).all(|d| groups[&(d, t[d])].len() == 1))
            .count();
        let parts = partition(&ts);
        let largest = parts.iter().map(|p| p.terms.len()).max().unwrap();
        *sizes.entry(largest).or_insert(0usize) += 1;
        if parts.len() > 1 {
            split += 1;
            // Count cross-block pairs with a possible external factor match
            // after a plus. Index by number of non-singleton endpoint blocks.
            for (i, p) in parts.iter().enumerate() {
                for q in &parts[..i] {
                    let bucket = usize::from(p.terms.len() > 1) + usize::from(q.terms.len() > 1);
                    for x in &p.terms {
                        for y in &q.terms {
                            cross[bucket] += 1;
                            linked[bucket] +=
                                u64::from((0..3).any(|d| groups.contains_key(&(d, x[d] ^ y[d]))));
                        }
                    }
                }
            }
            fixed.push(parts.iter().filter(|p| p.terms.len() == 1).count());
            let gap: usize = parts
                .iter()
                .map(|p| p.terms.len() - block_floor(&p.terms))
                .sum();
            *unresolved.entry(gap).or_insert(0usize) += 1;
            certified += usize::from(gap == 0);
        }
    }
    let common = freq.values().filter(|&&m| m == n as u64).count();
    let numerator: u64 = freq.values().map(|&m| m * (m - 1)).sum();
    let pairs: u64 = inputs.values().map(|&m| m * (m - 1)).sum();
    let input_fraction = pairs as f64 / ((n - 1) * n * rank) as f64;
    let mean = numerator as f64 / ((n - 1) * n) as f64;
    let single = if fixed.is_empty() {
        String::from("n/a")
    } else {
        median(&mut fixed).to_string()
    };
    println!("n={n} r={rank} common={common} pair_mean={mean:.6} fraction={:.6} isolated_mean={:.6} anchors={shared:?} same_lane={same_lane}",mean/rank as f64,isolated as f64/n as f64);
    println!("largest_block={sizes:?} split={split} split_median_singletons={single} split_gap={unresolved:?} certified={certified}");
    println!(
        "input_pair_fraction={input_fraction:.6} median_nnz={} cross={cross:?} linked={linked:?}",
        median(&mut nnz)
    );
}
fn main() {
    for arg in env::args().skip(1) {
        audit(Path::new(&arg));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn intersection_requires_combinations() {
        let a = Basis(vec![1, 2]);
        let b = Basis(vec![5, 6]);
        assert!(a.overlaps(&b));
        assert!(!a.overlaps(&Basis(vec![4, 8])));
        let t = [[1, 1, 1], [1, 2, 2], [4, 3, 4], [8, 8, 8]];
        let mut sizes: Vec<_> = partition(&t).iter().map(|b| b.terms.len()).collect();
        sizes.sort();
        assert_eq!(sizes, vec![1, 3]);
    }
    #[test]
    fn rank_one_binary_matrices() {
        for m in 0..16 {
            assert_eq!(
                rank_one(m, 2),
                m != 0 && ((m & 1) * (m >> 3)) == (((m >> 1) & 1) * ((m >> 2) & 1))
            );
        }
    }
    #[test]
    fn rank_two_slice_obstruction() {
        // Slice space spanned by the 2x2 identity and E_12. Only E_12 has rank one.
        let t = [[1, 1, 1], [1, 2, 2], [2, 1, 2]];
        assert_eq!(block_floor(&t), 3);
        assert_eq!(block_floor(&[[1, 1, 1], [1, 1, 2]]), 1);
        assert_eq!(block_floor(&[[1, 1, 1], [1, 1, 1]]), 0);
    }
}
