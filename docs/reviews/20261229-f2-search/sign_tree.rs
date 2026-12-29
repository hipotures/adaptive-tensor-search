//! Test fixed-support sign feasibility modulo four on all AB deletion pivots.
//! The search tree reuses Gaussian elimination when pivots have the same
//! prefix of output bits. A contradiction excludes all descendants.
#[allow(dead_code)]
mod pair_span;
use fmm::{
    lift,
    scheme::{Format, Ring, Scheme},
};
use pair_span::{bit, bits, dims, load, verified, Basis};
use std::{env, fs, path::Path};
type Term = [u128; 3];

#[derive(Default)]
struct System {
    rows: Vec<Vec<u32>>,
    pivots: Vec<usize>,
    equation: Vec<u32>,
    scratch: Vec<u32>,
}
impl System {
    fn insert(&mut self) -> bool {
        while let Some(&v) = self.equation.first() {
            if v == u32::MAX {
                return false;
            }
            let i = v as usize;
            if self.rows[i].is_empty() {
                self.rows[i].extend_from_slice(&self.equation);
                self.pivots.push(i);
                return true;
            }
            let (mut a, mut b) = (&self.equation[..], &self.rows[i][..]);
            self.scratch.clear();
            while !a.is_empty() && !b.is_empty() {
                let (x, y) = (a[0], b[0]);
                if x != y {
                    self.scratch.push(x.min(y))
                }
                if x <= y {
                    a = &a[1..]
                }
                if x >= y {
                    b = &b[1..]
                }
            }
            self.scratch.extend_from_slice(a);
            self.scratch.extend_from_slice(b);
            std::mem::swap(&mut self.equation, &mut self.scratch);
        }
        true
    }
    fn rewind(&mut self, mark: usize) {
        for i in self.pivots.drain(mark..) {
            self.rows[i].clear()
        }
    }
}
struct Hit {
    z: u128,
    toggle: bool,
    term: u32,
    x: u32,
    y: u32,
}
#[derive(Default)]
struct Cell {
    positive: u128,
    negative: u128,
    hits: Vec<Hit>,
}
struct Tree {
    cells: Vec<Cell>,
    rank: u32,
    order: Vec<usize>,
    system: System,
}
impl Tree {
    fn new(n: usize, ts: &[Term], rel: &[u64]) -> Self {
        let [da, db, dc] = dims(n);
        let mut cells: Vec<_> = (0..da * db).map(|_| Cell::default()).collect();
        // In the independent upper-triangle basis K[j,k] is negative below the diagonal.
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    if j == k {
                        continue;
                    }
                    let (l, h) = (i.min(j), i.max(j));
                    let a = l * (2 * n - l + 1) / 2 + h - l;
                    let (l, h) = (j.min(k), j.max(k));
                    let b = l * (2 * n - l - 1) / 2 + h - l - 1;
                    let cell = &mut cells[a * db + b];
                    if j < k {
                        cell.positive |= 1 << (i * n + k)
                    } else {
                        cell.negative |= 1 << (i * n + k)
                    }
                }
            }
        }
        // Normalize one A and one B coefficient per term to +1. Eliminate
        // output signs before shared A/B signs. Zero in xp or yp denotes a fixed sign.
        let mut vars = (dc * ts.len()) as u32;
        for (i, &[x, y, z]) in ts.iter().enumerate() {
            let mut xp = [0; 128];
            let mut yp = [0; 128];
            for e in bits(x).skip(1) {
                vars += 1;
                xp[e] = vars;
            }
            for e in bits(y).skip(1) {
                vars += 1;
                yp[e] = vars;
            }
            for a in bits(x) {
                for b in bits(y) {
                    cells[a * db + b].hits.push(Hit {
                        z,
                        toggle: bit(rel, i),
                        term: i as u32,
                        x: xp[a],
                        y: yp[b],
                    });
                }
            }
        }
        cells.retain(|c| !c.hits.is_empty());
        cells.sort_by_key(|c| c.hits.len());
        let mut order: Vec<_> = (0..dc).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(ts.iter().filter(|t| t[2] >> j & 1 == 1).count()));
        let system = System {
            rows: vec![vec![]; vars as usize + 1],
            ..System::default()
        };
        Self {
            cells,
            rank: ts.len() as u32,
            order,
            system,
        }
    }
    fn push(&mut self, j: usize, change: bool) -> bool {
        let mask = 1u128 << j;
        let offset = j as u32 * self.rank;
        let sys = &mut self.system;
        for c in &self.cells {
            let eq = &mut sys.equation;
            eq.clear();
            let active = |h: &&Hit| (h.z & mask != 0) ^ (change && h.toggle);
            for h in c.hits.iter().filter(active) {
                eq.push(offset + h.term)
            }
            if eq.is_empty() {
                continue;
            }
            let diff = eq.len() as i32 - i32::from(c.positive & mask != 0)
                + i32::from(c.negative & mask != 0);
            assert_eq!(diff & 1, 0);
            for h in c.hits.iter().filter(active) {
                if h.x != 0 {
                    eq.push(h.x)
                }
                if h.y != 0 {
                    eq.push(h.y)
                }
            }
            if diff & 2 != 0 {
                eq.push(u32::MAX)
            }
            debug_assert!(eq.is_sorted());
            if !sys.insert() {
                return false;
            }
        }
        true
    }
    fn visit(&mut self, depth: usize, choices: &mut [u128], ok: &mut Vec<u128>) {
        if depth == self.order.len() {
            ok.extend_from_slice(choices);
            return;
        }
        let j = self.order[depth];
        choices.sort_unstable_by_key(|z| (z >> j) & 1);
        let boundary = choices.partition_point(|z| (z >> j) & 1 == 0);
        let (a, b) = choices.split_at_mut(boundary);
        for (change, part) in [(false, a), (true, b)] {
            if part.is_empty() {
                continue;
            }
            let mark = self.system.pivots.len();
            if self.push(j, change) {
                self.visit(depth + 1, part, ok)
            }
            self.system.rewind(mark);
        }
    }
}

fn binary(n: usize, terms: Vec<Term>) -> Scheme {
    let s = Scheme {
        fmt: Format::parse(&format!("sk{n}")).unwrap(),
        ring: Ring::F2,
        terms,
        neg: vec![],
        two: vec![],
    };
    s.verify().unwrap();
    s
}

fn route(n: usize, ts: &[Term], basis: &Basis) -> [usize; 4] {
    assert_eq!(basis.kernel.len(), 1);
    let rel = &basis.kernel[0];
    let mut choices: Vec<_> = ts
        .iter()
        .enumerate()
        .filter(|(i, _)| bit(rel, *i))
        .map(|(_, t)| t[2])
        .collect();
    let last = *choices.last().unwrap();
    let mut tree = Tree::new(n, ts, rel);
    let mut ok = vec![];
    tree.visit(0, &mut choices, &mut ok);
    // Independent implementation in FMM. Check the export pivot on each
    // route and every predicted positive. One sign assignment per positive
    // is a positive control only, never a proof of impossibility.
    let (mut checked, mut exact) = (0, 0);
    for z in ok
        .iter()
        .copied()
        .chain((!ok.contains(&last)).then_some(last))
    {
        let mut terms = ts.to_vec();
        for (i, t) in terms.iter_mut().enumerate() {
            if bit(rel, i) {
                t[2] ^= z
            }
        }
        terms.retain(|t| t[2] != 0);
        assert!(terms.len() < ts.len());
        let s = binary(n, terms);
        checked += 1;
        assert_eq!(lift::ternary_mod4_consistent(&s), ok.contains(&z));
        if ok.contains(&z) {
            let r = lift::ternary_lift(&s, 1, 1);
            assert!(r.mod4_consistent);
            if let Some(w) = r.lifted {
                w.verify().unwrap();
                exact += 1
            }
        }
    }
    [choices.len(), ok.len(), checked, exact]
}
fn inspect(path: &Path) -> [usize; 6] {
    let (n, ts) = load(path);
    assert!(
        lift::ternary_mod4_consistent(&binary(n, ts.clone())),
        "expected ternary-derived starts"
    );
    let [da, db, _] = dims(n);
    let make = |terms: &[Term]| {
        let mut b = Basis::new(da * db, terms.len());
        for (i, t) in terms.iter().enumerate() {
            b.insert(t[0], t[1], db, i)
        }
        b
    };
    let mut b = make(&ts);
    let mut counts = [0; 6];
    if !b.kernel.is_empty() {
        let [m, k, checked, exact] = route(n, &ts, &b);
        counts[4] += checked;
        counts[5] += exact;
        counts[0] += m;
        counts[1] += k
    }
    for (i, x) in ts.iter().enumerate() {
        for (j, y) in ts.iter().enumerate() {
            if i != j && x[2] == y[2] && b.probe(y[0], x[1], db, i, j).1 {
                let mut changed = ts.clone();
                changed[i][0] ^= y[0];
                changed[j][1] ^= x[1];
                assert!(verified(n, &changed));
                let [m, k, checked, exact] = route(n, &changed, &make(&changed));
                counts[4] += checked;
                counts[5] += exact;
                counts[2] += m;
                counts[3] += k;
            }
        }
    }
    counts
}
fn main() {
    for dir in env::args().skip(1) {
        let path = Path::new(&dir);
        let mut paths = if path.is_file() {
            vec![path.to_owned()]
        } else {
            fs::read_dir(path)
                .unwrap()
                .map(|p| p.unwrap().path())
                .filter(|p| p.to_string_lossy().ends_with(".scheme.txt"))
                .collect::<Vec<_>>()
        };
        paths.sort();
        assert!(!paths.is_empty());
        let workers = std::thread::available_parallelism()
            .unwrap()
            .get()
            .min(16)
            .min(paths.len());
        let mut total = [0; 6];
        let mut feasible = 0;
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..workers)
                .map(|w| {
                    let ps = &paths;
                    scope.spawn(move || {
                        ps.iter()
                            .skip(w)
                            .step_by(workers)
                            .map(|p| inspect(p))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for job in jobs {
                for v in job.join().unwrap() {
                    for i in 0..6 {
                        total[i] += v[i]
                    }
                    feasible += usize::from(v[1] + v[3] > 0)
                }
            }
        });
        println!(
            "seeds={} direct={} pass={} flip={} pass={} feasible_sources={} checked_pivots={} exact_first_assignment={}",
            paths.len(),
            total[0],
            total[1],
            total[2],
            total[3],
            feasible,total[4],total[5]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rewind_drops_only_new_equations() {
        let mut s = System {
            rows: vec![vec![]; 4],
            ..System::default()
        };
        s.equation = vec![0, 1];
        assert!(s.insert());
        let mark = s.pivots.len();
        s.equation = vec![1, 2];
        assert!(s.insert());
        s.equation = vec![0, 2, u32::MAX];
        assert!(!s.insert());
        s.rewind(mark);
        s.equation = vec![0, 2, u32::MAX];
        assert!(s.insert());
        s.equation = vec![1, 2];
        assert!(!s.insert());
    }
    #[test]
    fn all_split_sk2_pivots_pass() {
        let ts = [[1, 1, 3], [1, 1, 1], [2, 1, 9], [4, 1, 4]];
        let mut b = Basis::new(3, ts.len());
        for (i, t) in ts.iter().enumerate() {
            b.insert(t[0], t[1], 1, i)
        }
        assert_eq!(route(2, &ts, &b), [2, 2, 2, 2]);
    }
}
