//! CPU-only preflight for a two-plus selector at SS4 length 32 over F2.
//! cargo run -p ats --offline --no-default-features --example ss4_exits -- START.scheme.txt
//! Also accepts captured.json with a "samples" array of arrays of [a,b,c] masks.
//! Count unordered block decisions, not paths or success probabilities.
//! A blocked decision excludes a drop only before another plus, restart or nonlocal move.

#[path = "../src/ab_moves.rs"]
mod ab_moves;

use anyhow::{ensure, Context, Result};
use fmm::{
    lift::ternary_mod4_consistent,
    scheme::{Format, Ring, Scheme, Term},
};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

type Block = u32; // bitset of original term indices
type Partition = Vec<Block>;

fn indices(mut b: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if b == 0 {
            return None;
        }
        let i = b.trailing_zeros();
        b &= b - 1;
        Some(i as usize)
    })
}

#[derive(Default, Clone)]
struct Space([u16; 16]);
impl Space {
    fn insert(&mut self, mut x: u16) -> bool {
        while x != 0 {
            let p = x.trailing_zeros() as usize;
            if self.0[p] == 0 {
                self.0[p] = x;
                return true;
            }
            x ^= self.0[p];
        }
        false
    }
    fn meets(&self, other: &Self) -> bool {
        let mut both = self.clone();
        other.0.iter().any(|&v| v != 0 && !both.insert(v))
    }
}

fn spans(rows: &[Term], b: Block) -> [Space; 3] {
    std::array::from_fn(|m| {
        let mut s = Space::default();
        for i in indices(b) {
            s.insert(rows[i][m] as u16);
        }
        s
    })
}

// A slice of a binary tensor on at most 16 x 16 coordinates.
type Matrix = [u16; 16];

fn matrix_basis(rows: impl IntoIterator<Item = Matrix>) -> Vec<Matrix> {
    let mut basis: Vec<Matrix> = Vec::new();
    let mut pivots: Vec<(usize, u16)> = Vec::new();
    for mut row in rows {
        for (&(i, bit), v) in pivots.iter().zip(&basis) {
            if row[i] & bit != 0 {
                for j in 0..16 {
                    row[j] ^= v[j];
                }
            }
        }
        if let Some(i) = row.iter().position(|&x| x != 0) {
            pivots.push((i, 1u16 << row[i].trailing_zeros()));
            basis.push(row);
        }
    }
    basis
}

// If a flattening has rank r, a length-r decomposition would span its
// image by r rank-one matrices. All nonzero rows of a binary rank-one
// matrix are identical. Skipping large images only weakens the test.
fn slice_bound(basis: &[Matrix], length: usize) -> usize {
    let r = basis.len();
    if r == 0 || r + 1 != length || r > 12 {
        return r;
    }
    // Gray code enumerates linear combinations with one XOR per matrix.
    let mut row = [0; 16];
    let mut simple = Space::default();
    let mut independent = 0;
    for i in 1u16..(1 << r) {
        let v = &basis[i.trailing_zeros() as usize];
        for j in 0..16 {
            row[j] ^= v[j];
        }
        let mut nz = row.iter().copied().filter(|&x| x != 0);
        let x = nz.next().unwrap();
        if nz.all(|y| y == x) && simple.insert(i ^ (i >> 1)) {
            independent += 1;
            if independent == r {
                return r;
            }
        }
    }
    r + 1
}

fn block_bound(rows: &[Term], b: Block) -> usize {
    let k = b.count_ones() as usize;
    if k == 1 {
        return 1;
    }
    let mut best = 0;
    for m in [2, 0, 1] {
        let mut slices = [[0; 16]; 16];
        for i in indices(b) {
            let t = rows[i];
            for j in indices(t[m] as u32) {
                for x in indices(t[(m + 1) % 3] as u32) {
                    slices[j][x] ^= t[(m + 2) % 3] as u16;
                }
            }
        }
        best = best.max(slice_bound(&matrix_basis(slices), k));
        if best == k {
            break;
        }
    }
    best
}

// Ordinary flips and shared-factor reductions preserve each block tensor
// and cannot enlarge its three factor spans. Any cross-block operation of
// this type requires a nonzero intersection in at least one mode. A plus
// may join two arbitrary blocks; close again, including indirect contacts.
struct Probe<'a> {
    rows: &'a [Term],
    spaces: HashMap<Block, [Space; 3]>,
    bounds: HashMap<Block, usize>,
}

impl<'a> Probe<'a> {
    fn new(rows: &'a [Term]) -> Self {
        Self {
            rows,
            spaces: HashMap::new(),
            bounds: HashMap::new(),
        }
    }
    fn close(&mut self, p: &mut Partition, mut b: Block) {
        loop {
            let rows = self.rows;
            let s = self
                .spaces
                .entry(b)
                .or_insert_with(|| spans(rows, b))
                .clone();
            let contact = p.iter().position(|c| {
                let t = self.spaces.entry(*c).or_insert_with(|| spans(rows, *c));
                (0..3).any(|m| s[m].meets(&t[m]))
            });
            match contact {
                Some(i) => b |= p.swap_remove(i),
                None => {
                    p.push(b);
                    break;
                }
            }
        }
    }
    fn initial(&mut self) -> Partition {
        let mut p = Vec::new();
        for i in 0..self.rows.len() {
            self.close(&mut p, 1 << i);
        }
        p.sort_unstable();
        p
    }
    fn join(&mut self, p: &[Block], i: usize, j: usize) -> Partition {
        let mut q = p.to_vec();
        let b = q.swap_remove(j) | q.swap_remove(i); // i<j
        self.close(&mut q, b);
        q.sort_unstable();
        q
    }
    fn bound(&mut self, p: &[Block]) -> usize {
        let rows = self.rows;
        p.iter()
            .map(|&b| *self.bounds.entry(b).or_insert_with(|| block_bound(rows, b)))
            .sum()
    }
}

fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}

fn score(rows: &[Term]) {
    let mut probe = Probe::new(rows);
    let p = probe.initial();
    let target = rows.len();
    let base = probe.bound(&p);
    let mut first = HashMap::new();
    let mut finals = HashSet::new();
    let (mut one, mut two, mut surviving, mut complete) = (0, 0, 0, 0);
    let mut options = Vec::new();
    for (i, j) in pairs(p.len()) {
        let q = probe.join(&p, i, j);
        // Keep multiplicities of block choices even if closures coincide.
        let (b, n, open, full) = *first.entry(q.clone()).or_insert_with(|| {
            let mut n = 0;
            let mut open = 0;
            let mut full = 0;
            for (x, y) in pairs(q.len()) {
                let z = probe.join(&q, x, y);
                n += 1;
                open += usize::from(probe.bound(&z) < target);
                full += usize::from(z.len() == 1);
                finals.insert(z);
            }
            (probe.bound(&q), n, open, full)
        });
        one += usize::from(b < target);
        two += n;
        surviving += open;
        complete += full;
        options.push((open, n, p[i], p[j]));
    }
    println!("blocks={} bound={base} first_open={one}/{} first_partitions={} second_open={surviving}/{two} fully_joined={complete} second_partitions={}",p.len(),options.len(),first.len(),finals.len());
    // A plus internal to a block preserves the previous bound. Only use
    // this selector if those cases were already excluded at both levels.
    if base == target && one == 0 && !options.is_empty() {
        options.sort_unstable();
        let (open, n, a, b) = *options.last().unwrap();
        println!(
            "first_without_open_second={} most_open_seconds={open}/{n} first_blocks={:?}+{:?}",
            options.iter().filter(|v| v.0 == 0).count(),
            indices(a).collect::<Vec<_>>(),
            indices(b).collect::<Vec<_>>()
        );
    }
}

fn bank(s: &Scheme) -> Result<HashSet<Vec<Term>>> {
    let mut start = s.clone();
    start.terms.sort_unstable();
    let mut seen = HashSet::from([start.terms.clone()]);
    let mut queue = vec![start];
    let (mut flips, mut outside, mut signs) = (0, 0, 0);
    while let Some(t) = queue.pop() {
        signs += usize::from(ternary_mod4_consistent(&t));
        for p in ab_moves::proposals(&t, None, 1, usize::MAX)? {
            ensure!(p.signed.is_none());
            flips += 1;
            outside += usize::from(p.outside);
            let mut child = p.binary;
            child.terms.sort_unstable();
            if seen.insert(child.terms.clone()) {
                ensure!(
                    seen.len() <= 1024,
                    "over 1024 states, aborting bank enumeration"
                );
                queue.push(child);
            }
        }
    }
    println!(
        "bank_states={} directed_flips={flips} outside_AB={outside} pass_ternary_mod4={signs}",
        seen.len()
    );
    Ok(seen)
}

#[derive(Deserialize)]
struct Capture {
    samples: Vec<Vec<Term>>,
    #[serde(default)]
    fingerprints: HashSet<String>,
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected a binary SS4 .scheme.txt or captured.json")?;
    let text = std::fs::read_to_string(path)?;
    let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
    let data = if text.trim_start().starts_with('{') {
        serde_json::from_str::<Capture>(&text)?
    } else {
        let s = Scheme::parse(&text).map_err(anyhow::Error::msg)?;
        ensure!(s.fmt == fmt && s.ring == Ring::F2, "expected SS4 over F2");
        Capture {
            samples: vec![s.terms],
            fingerprints: HashSet::new(),
        }
    };
    ensure!(!data.samples.is_empty(), "no samples");
    let mut all = HashSet::new();
    for (i, terms) in data.samples.into_iter().enumerate() {
        let s = Scheme {
            fmt,
            ring: Ring::F2,
            terms,
            neg: Vec::new(),
            two: Vec::new(),
        };
        ensure!(s.rank() == 32, "expected length 32");
        s.verify().map_err(anyhow::Error::msg)?;
        println!("sample={i} fingerprint={:016x}", s.fingerprint());
        all.extend(bank(&s)?);
        score(&s.terms);
    }
    let states = all.len();
    if !data.fingerprints.is_empty() {
        let ids = all
            .into_iter()
            .map(|terms| Scheme {
                fmt,
                ring: Ring::F2,
                terms,
                neg: Vec::new(),
                two: Vec::new(),
            })
            .map(|s| format!("{:016x}", s.fingerprint()))
            .collect::<HashSet<_>>();
        ensure!(ids.len() == states, "collision among enumerated schemes");
        println!(
            "unique_states={states} matching_logged_ids={}/{}",
            ids.intersection(&data.fingerprints).count(),
            data.fingerprints.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closing_a_join_can_require_an_indirect_merge() {
        let terms = [[1, 1, 1], [2, 2, 2], [3, 4, 4], [4, 5, 8]];
        let mut probe = Probe::new(&terms);
        let start = probe.initial();
        assert_eq!(start, vec![1, 2, 4, 8]);
        // 1 xor 2 in A reaches the third block, then 1 xor 4 in B reaches the fourth.
        assert_eq!(probe.join(&start, 0, 1), vec![15]);
    }
    #[test]
    fn a_rank_two_slice_has_no_rank_one_basis() {
        let rows = [[1, 1, 1], [1, 2, 2]];
        assert_eq!(block_bound(&rows, 3), 2);
        // The F2 2x2x2 W tensor has all flattening ranks two and tensor rank three.
        assert_eq!(block_bound(&[[1, 1, 2], [1, 2, 1], [2, 1, 1]], 7), 3);
    }
    #[test]
    fn bound_does_not_exceed_exact_rank_for_all_small_tensors() {
        // Shortest paths in the additive group of binary 2x2x2 tensors give
        // exact ranks. Represent the input independently by its coordinate terms.
        let mut ones = Vec::new();
        for x in 1..4 {
            for y in 1..4 {
                for z in 1..4 {
                    let mut word = 0usize;
                    for i in indices(x) {
                        for j in indices(y) {
                            for k in indices(z) {
                                word |= 1 << (4 * i + 2 * j + k);
                            }
                        }
                    }
                    ones.push(word);
                }
            }
        }
        let mut queue = std::collections::VecDeque::from([0usize]);
        let mut dist = [usize::MAX; 256];
        dist[0] = 0;
        while let Some(a) = queue.pop_front() {
            for &b in &ones {
                if dist[a ^ b] == usize::MAX {
                    dist[a ^ b] = dist[a] + 1;
                    queue.push_back(a ^ b);
                }
            }
        }
        let terms: Vec<Term> = (0..8)
            .map(|i| [1 << (i / 4), 1 << ((i / 2) % 2), 1 << (i % 2)])
            .collect();
        for (i, &r) in dist.iter().enumerate() {
            assert!(r < usize::MAX && block_bound(&terms, i as u32) <= r);
        }
    }
}
