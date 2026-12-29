//! Static F2 checks for native ATS skN seeds. No walk or lifting is performed.
//! rustc --edition=2021 -O pair_span.rs -o /tmp/pair_span
//! rustc --edition=2021 -O --test pair_span.rs -o /tmp/pair_tests && /tmp/pair_tests
//! /tmp/pair_span SEED_DIRECTORY_OR_FILE ...
//! /tmp/pair_span --out NEW_DIR ONE_SEED_DIRECTORY_OR_FILE
//! The optional export writes one shortest verified candidate per successful
//! seed, breaking ties by first encounter. No cross-seed deduplication.
//!
//! P has columns x_i tensor y_i. Any dependence gives an exact shortening by
//! absorbing one term into the remaining shared-mode factors. For a pair with
//! z_i = z_j, flip x_i ^= x_j and y_j ^= y_i. This changes P to P + u f^T,
//! u = x_j tensor y_i and f = e_i + e_j. The other pair matrices undergo
//! invertible column operations. The rank of P drops iff u = P lambda,
//! f^T lambda = 1 and f annihilates ker(P). In that case the update projects
//! im(P) onto a hyperplane along u. If f does not annihilate ker(P), u is
//! already in the updated image and rank cannot decrease.

use std::fmt::Write;
use std::{collections::BTreeMap, env, fs, path::Path, time::Instant};

type Term = [u128; 3];

pub(crate) fn bits(mut x: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            return None;
        }
        let k = x.trailing_zeros() as usize;
        x &= x - 1;
        Some(k)
    })
}

pub(crate) fn dims(n: usize) -> [usize; 3] {
    [n * (n + 1) / 2, n * (n - 1) / 2, n * n]
}

// Reconstruct the full skN tensor in packed output coordinates. Left input
// indexes the upper triangle, right input its strict part. Signs agree mod 2.
pub(crate) fn verified(n: usize, terms: &[Term]) -> bool {
    let [a, b, c] = dims(n);
    let mut residual = vec![0u128; a * b];
    for &[x, y, z] in terms {
        if x == 0 || y == 0 || z == 0 || x >> a != 0 || y >> b != 0 || z >> c != 0 {
            return false;
        }
        for i in bits(x) {
            for j in bits(y) {
                residual[i * b + j] ^= z;
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            let (lo, hi) = (i.min(j), i.max(j));
            let x = lo * (2 * n - lo + 1) / 2 + hi - lo;
            for k in 0..n {
                if j == k {
                    continue;
                }
                let (lo, hi) = (j.min(k), j.max(k));
                let y = lo * (2 * n - lo - 1) / 2 + hi - lo - 1;
                residual[x * b + y] ^= 1u128 << (i * n + k);
            }
        }
    }
    residual.iter().all(|&v| v == 0)
}

pub(crate) fn load(path: &Path) -> (usize, Vec<Term>) {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut n = 0;
    let mut rank = 0;
    let mut f2 = false;
    let mut terms = Vec::new();
    for line in text.lines().map(str::trim) {
        if let Some(s) = line.strip_prefix("shape=sk") {
            n = s.parse().unwrap();
        } else if let Some(s) = line.strip_prefix("# rank=") {
            rank = s.parse().unwrap();
        } else if let Some(s) = line.strip_prefix("# field=") {
            f2 = s == "F2";
        } else if !line.is_empty() && !line.starts_with('#') {
            let (index, row) = line.split_once(':').expect("expected an ATS term");
            assert_eq!(index.parse::<usize>().unwrap(), terms.len());
            let mut fields = row.split_whitespace();
            let term =
                std::array::from_fn(|_| u128::from_str_radix(fields.next().unwrap(), 16).unwrap());
            assert!(fields.next().is_none());
            terms.push(term);
        }
    }
    assert!(
        f2 && (2..=11).contains(&n) && rank == terms.len() && verified(n, &terms),
        "{}: expected a verified binary skN scheme (2 <= N <= 11)",
        path.display()
    );
    (n, terms)
}

pub(crate) fn bit(words: &[u64], i: usize) -> bool {
    words[i / 64] & (1u64 << (i % 64)) != 0
}

pub(crate) struct Basis {
    rows: Vec<Vec<u64>>,
    data_words: usize,
    scratch: Vec<u64>,
    pub(crate) kernel: Vec<Vec<u64>>,
}

impl Basis {
    pub(crate) fn new(height: usize, rank: usize) -> Self {
        let data_words = height.div_ceil(64);
        Self {
            rows: vec![Vec::new(); height],
            data_words,
            scratch: vec![0; data_words + rank.div_ceil(64)],
            kernel: vec![],
        }
    }

    // Eliminate the packed outer product. Appended bits retain coefficients
    // of the original columns. Return the index of the first new pivot.
    fn reduce(&mut self, x: u128, y: u128, width: usize, column: Option<usize>) -> Option<usize> {
        let v = &mut self.scratch;
        v.fill(0);
        for i in bits(x) {
            for j in bits(y) {
                let k = i * width + j;
                v[k / 64] |= 1u64 << (k % 64);
            }
        }
        if let Some(t) = column {
            v[self.data_words + t / 64] |= 1u64 << (t % 64);
        }
        for k in 0..self.data_words {
            while v[k] != 0 {
                let p = k * 64 + v[k].trailing_zeros() as usize;
                if self.rows[p].is_empty() {
                    return Some(p);
                }
                for (a, b) in v[k..].iter_mut().zip(&self.rows[p][k..]) {
                    *a ^= *b;
                }
            }
        }
        None
    }

    pub(crate) fn insert(&mut self, x: u128, y: u128, width: usize, t: usize) {
        if let Some(p) = self.reduce(x, y, width, Some(t)) {
            self.rows[p] = self.scratch.clone();
        } else {
            self.kernel.push(self.scratch[self.data_words..].to_vec());
        }
    }

    pub(crate) fn probe(
        &mut self,
        xj: u128,
        yi: u128,
        width: usize,
        i: usize,
        j: usize,
    ) -> (bool, bool) {
        if self.reduce(xj, yi, width, None).is_some() {
            return (false, false);
        }
        let lambda = &self.scratch[self.data_words..];
        let drop =
            bit(lambda, i) != bit(lambda, j) && self.kernel.iter().all(|v| bit(v, i) == bit(v, j));
        (true, drop)
    }

    // Each relation is its dependent column plus independent basis columns.
    // No pivot in this list occurs in another relation.
    fn shorten(&self, n: usize, terms: &[Term], z: usize) -> Vec<Term> {
        let mut out = terms.to_vec();
        for relation in &self.kernel {
            let j = (0..terms.len()).rfind(|&j| bit(relation, j)).unwrap();
            let value = out[j][z];
            for (i, t) in out.iter_mut().enumerate().take(j + 1) {
                if bit(relation, i) {
                    t[z] ^= value;
                }
            }
        }
        out.retain(|t| !t.contains(&0));
        assert!(out.len() <= terms.len() - self.kernel.len());
        assert!(verified(n, &out), "F2 reconstruction failed");
        out
    }
}

struct Candidate {
    terms: Vec<Term>,
    route: String,
}

fn keep(best: &mut Option<Candidate>, terms: Vec<Term>, route: String) {
    if best.as_ref().is_none_or(|b| terms.len() < b.terms.len()) {
        *best = Some(Candidate { terms, route });
    }
}

const PAIRS: [&str; 3] = ["AB", "BC", "CA"];

#[derive(Default)]
struct Counts {
    min_rank: Option<usize>,
    max_rank: usize,
    full: usize,
    flips: usize,
    in_span: usize,
    drops: usize,
    seeds_with_drop: usize,
    drops_from_full_seeds: usize,
}

#[derive(Default)]
struct Group {
    seeds: usize,
    trace_seeds: usize,
    trace_terms: usize,
    pairs: [Counts; 3],
    shortened: BTreeMap<usize, usize>,
}

impl Group {
    fn record(&mut self, n: usize, terms: &[Term]) -> Option<Candidate> {
        let mut best = None;
        self.seeds += 1;
        let diag = (0..n).fold(0u128, |mask, i| mask | (1u128 << (i * (n + 1))));
        let trace = terms
            .iter()
            .filter(|t| (t[2] & diag).count_ones() % 2 == 1)
            .count();
        self.trace_seeds += usize::from(trace != 0);
        self.trace_terms += trace;
        let dim = dims(n);
        for x in 0..3 {
            let (y, z) = ((x + 1) % 3, (x + 2) % 3);
            let mut basis = Basis::new(dim[x] * dim[y], terms.len());
            let mut groups = Vec::with_capacity(terms.len());
            for (i, t) in terms.iter().enumerate() {
                basis.insert(t[x], t[y], dim[y], i);
                groups.push((t[z], i));
            }
            let c = &mut self.pairs[x];
            let rank = terms.len() - basis.kernel.len();
            c.min_rank = Some(c.min_rank.unwrap_or(rank).min(rank));
            c.max_rank = c.max_rank.max(rank);
            c.full += usize::from(rank == terms.len());
            if rank < terms.len() {
                keep(
                    &mut best,
                    basis.shorten(n, terms, z),
                    format!("{}:direct", PAIRS[x]),
                );
            }
            let before = c.drops;
            groups.sort_unstable();
            for group in groups.chunk_by(|a, b| a.0 == b.0) {
                for &(_, i) in group {
                    for &(_, j) in group {
                        if i == j {
                            continue;
                        }
                        let (inside, drop) = basis.probe(terms[j][x], terms[i][y], dim[y], i, j);
                        c.flips += 1;
                        c.in_span += usize::from(inside);
                        c.drops += usize::from(drop);
                        if drop {
                            let mut after = terms.to_vec();
                            after[i][x] ^= terms[j][x];
                            after[j][y] ^= terms[i][y];
                            let mut updated = Basis::new(dim[x] * dim[y], terms.len());
                            for (k, t) in after.iter().enumerate() {
                                updated.insert(t[x], t[y], dim[y], k);
                            }
                            assert_eq!(terms.len() - updated.kernel.len(), rank - 1);
                            keep(
                                &mut best,
                                updated.shorten(n, &after, z),
                                format!("{}:flip:{i}:{j}", PAIRS[x]),
                            );
                        }
                    }
                }
            }
            c.seeds_with_drop += usize::from(c.drops > before);
            c.drops_from_full_seeds += usize::from(c.drops > before && rank == terms.len());
        }
        if let Some(b) = &best {
            *self.shortened.entry(b.terms.len()).or_default() += 1;
        }
        best
    }
}

fn export(dir: &Path, source: &Path, index: usize, n: usize, b: &Candidate, manifest: &mut String) {
    let rank = b.terms.len();
    let key = format!("sk{n}_r{rank}_{index:05}_f2");
    let source = source.file_name().unwrap().to_str().unwrap();
    assert!(!source.contains(['\n', '\r', '\t']));
    let mut text = format!(
        "# name={key}\n# rank={rank}\n# field=F2\n# source=pair_span {source} {}\nshape=sk{n}\n",
        b.route
    );
    for (i, [a, b, c]) in b.terms.iter().enumerate() {
        writeln!(text, "{i}: {a:x} {b:x} {c:x}").unwrap();
    }
    let file = dir.join(format!("{key}.scheme.txt"));
    fs::write(&file, text).unwrap();
    let (size, reloaded) = load(&file);
    assert_eq!(size, n);
    assert_eq!(reloaded, b.terms);
    writeln!(manifest, "{key}.scheme.txt\t{source}\t{}", b.route).unwrap();
}

fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let usage = "usage: pair_span [--out NEW_DIR] SEED_DIRECTORY_OR_FILE ...";
    assert!(!args.is_empty(), "{usage}");
    let (out, inputs) = if args[0] == "--out" {
        assert_eq!(args.len(), 3, "export needs one input. {usage}");
        let dir = Path::new(&args[1]);
        fs::create_dir(dir).expect("output directory must be new with existing parent");
        (Some(dir), &args[2..])
    } else {
        (None, &args[..])
    };
    for arg in inputs {
        let mut manifest = String::from("output\tsource\troute_zero_based\n");
        let start = Instant::now();
        let path = Path::new(&arg);
        let mut files = if path.is_file() {
            vec![path.to_owned()]
        } else {
            fs::read_dir(path)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|f| f.is_file() && f.to_string_lossy().ends_with(".scheme.txt"))
                .collect()
        };
        files.sort();
        assert!(!files.is_empty(), "{}: no seeds", path.display());
        let mut stats = BTreeMap::<(usize, usize), Group>::new();
        for (index, file) in files.into_iter().enumerate() {
            let (n, terms) = load(&file);
            let candidate = stats.entry((n, terms.len())).or_default().record(n, &terms);
            if let (Some(dir), Some(b)) = (out, candidate) {
                export(dir, &file, index + 1, n, &b, &mut manifest);
            }
        }
        if let Some(dir) = out {
            fs::write(dir.join("sources.tsv"), manifest).unwrap();
        }
        println!(
            "input={} elapsed_s={:.6}",
            path.display(),
            start.elapsed().as_secs_f64()
        );
        for ((n, r), s) in stats {
            println!(
                "sk{n} terms={r} verified={} nonzero_trace_seeds={} nonzero_trace_terms={}",
                s.seeds, s.trace_seeds, s.trace_terms
            );
            println!("shortened_rank_counts={:?}", s.shortened);
            println!("pair shared min_rank max_rank full_seeds oriented_flips in_span rank_drops drop_seeds drop_from_full_seeds");
            for ((p, z), c) in [("AB", "C"), ("BC", "A"), ("CA", "B")]
                .into_iter()
                .zip(s.pairs)
            {
                println!(
                    "{p} {z} {} {} {} {} {} {} {} {}",
                    c.min_rank.unwrap(),
                    c.max_rank,
                    c.full,
                    c.flips,
                    c.in_span,
                    c.drops,
                    c.seeds_with_drop,
                    c.drops_from_full_seeds
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_sk() {
        let mut s = [[1, 1, 2], [2, 1, 9], [4, 1, 4]];
        assert!(verified(2, &s));
        let mut g = Group::default();
        g.record(2, &s);
        assert!(g.pairs.iter().all(|p| p.full == 1 && p.drops == 0));
        assert_eq!(g.pairs[2].flips, 6);
        assert_eq!(g.trace_terms, 0);
        s[2][2] ^= 1;
        assert!(!verified(2, &s));
    }

    #[test]
    fn reconstruction_and_trace() {
        // Splitting the first output into two trace-one masks adds a dependency.
        let terms = [[1, 1, 3], [1, 1, 1], [2, 1, 9], [4, 1, 4]];
        assert!(verified(2, &terms));
        let mut g = Group::default();
        let candidate = g.record(2, &terms).unwrap();
        assert_eq!(candidate.route, "AB:direct");
        assert_eq!(candidate.terms, [[1, 1, 2], [2, 1, 9], [4, 1, 4]]);
        assert_eq!((g.trace_seeds, g.trace_terms), (1, 2));

        // Cross a word boundary in the relation masks, then remove all extras.
        let mut expanded = candidate.terms.clone();
        expanded.extend([[1, 1, 2]; 64]);
        let mut basis = Basis::new(3, expanded.len());
        for (i, &[a, b, _]) in expanded.iter().enumerate() {
            basis.insert(a, b, 1, i);
        }
        assert_eq!(basis.kernel.len(), 64);
        assert_eq!(basis.shorten(2, &expanded, 2), candidate.terms);
    }

    #[test]
    fn compare_with_explicit_flip_and_exhaustive_span() {
        // All ordered triples of nonzero 2 by 2 outer products, including
        // repeated columns, over a common third factor.
        fn vec2(x: u128, y: u128) -> u128 {
            (x & 1) * y ^ ((x >> 1) * y << 2)
        }
        fn span(p: [u128; 3]) -> std::collections::BTreeSet<u128> {
            (0..8)
                .map(|mask| bits(mask).fold(0, |v, k| v ^ p[k]))
                .collect()
        }
        let mut hits = 0;
        for mut code in 0..9usize.pow(3) {
            let cols: [(u128, u128); 3] = std::array::from_fn(|_| {
                let pair = ((code % 3 + 1) as u128, (code / 3 % 3 + 1) as u128);
                code /= 9;
                pair
            });
            let p = cols.map(|(x, y)| vec2(x, y));
            let original = span(p);
            let mut basis = Basis::new(4, 3);
            for (i, &(x, y)) in cols.iter().enumerate() {
                basis.insert(x, y, 2, i);
            }
            assert_eq!(original.len(), 1 << (3 - basis.kernel.len()));
            for i in 0..3 {
                for j in 0..3 {
                    if i == j {
                        continue;
                    }
                    let (x, y) = cols[i];
                    let (s, t) = cols[j];
                    let mut flipped = p;
                    flipped[i] = vec2(x ^ s, y);
                    flipped[j] = vec2(s, t ^ y);
                    let drop = span(flipped).len() < original.len();
                    assert_eq!(
                        basis.probe(s, y, 2, i, j),
                        (original.contains(&vec2(s, y)), drop)
                    );
                    hits += usize::from(drop);
                }
            }
        }
        assert!(hits > 0);
    }
}
