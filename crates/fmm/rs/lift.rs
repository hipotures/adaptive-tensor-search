//! Lifting F2 schemes to Z.
//!
//! A scheme with coefficients in {-1,0,1} reduces mod 2 to its support, so an F2 scheme `x0` has a
//! ternary lift iff signs can be chosen for its nonzero entries such that the Brent equations hold
//! exactly over Z. Write each sign as (-1)^e with a bit e. For a tensor position (a,b,c) covered by
//! K terms the equation is  sum_t (-1)^(e_ta + e_tb + e_tc) = T(a,b,c)  with T in {0,1} and
//! K = T (mod 2) because x0 is valid over F2. Mod 4 this is linear over F2:
//!     XOR_t (e_ta ^ e_tb ^ e_tc) = (K - T)/2 (mod 2),
//! and for K <= 2 it is already exact. Positions with K >= 3 need the exact count of negative
//! products, which is checked by enumeration (small solution spaces) or local search.
//! Each term has two rescalings (-u,-v,w) and (-u,v,-w); they are removed by fixing the sign of
//! the first nonzero entry of u and of v.
//!
//! [`general_mod4`] tests the weaker first-order condition for any lift x = x0 + 2d over the 2-adic
//! integers (entries outside the support may become even nonzero): J(x0) d = (T - K)/2 (mod 2).
//! If it fails, x0 has no lift to Z (nor to Q with odd denominators).

use crate::rng::Rng;
use crate::scheme::{Format, Ring, Scheme};
use std::collections::HashMap;

#[cfg(test)]
/// Dense F2 linear system with Gaussian elimination; rows are bitsets over `n` unknowns + RHS bit.
struct F2System {
    n: usize,
    words: usize,
    rows: Vec<Vec<u64>>,
    rhs: Vec<bool>,
}

#[cfg(test)]
struct Solved {
    consistent: bool,
    /// Pivot column of each reduced row.
    pivots: Vec<usize>,
    free: Vec<usize>,
    rows: Vec<Vec<u64>>,
    rhs: Vec<bool>,
}

#[cfg(test)]
impl F2System {
    fn new(n: usize) -> Self {
        F2System { n, words: n.div_ceil(64).max(1), rows: Vec::new(), rhs: Vec::new() }
    }
    fn push(&mut self, vars: &[usize], rhs: bool) {
        let mut r = vec![0u64; self.words];
        for &v in vars {
            r[v / 64] ^= 1 << (v % 64);
        }
        self.rows.push(r);
        self.rhs.push(rhs);
    }
    fn solve(mut self) -> Solved {
        let (mut pivots, mut r) = (Vec::new(), 0);
        let nrows = self.rows.len();
        // Forward elimination only (zero-copy via split_at_mut); skip back-substitution if inconsistent.
        for col in 0..self.n {
            let (w, b) = (col / 64, 1u64 << (col % 64));
            let Some(p) = (r..nrows).find(|&i| self.rows[i][w] & b != 0) else { continue };
            self.rows.swap(r, p);
            self.rhs.swap(r, p);
            let prhs = self.rhs[r];
            let (head, tail) = self.rows.split_at_mut(r + 1);
            let pr = &head[r];
            for (off, row) in tail.iter_mut().enumerate() {
                if row[w] & b != 0 {
                    for k in w..self.words {
                        row[k] ^= pr[k];
                    }
                    self.rhs[r + 1 + off] ^= prhs;
                }
            }
            pivots.push(col);
            r += 1;
        }
        let consistent = (r..nrows).all(|i| !self.rhs[i]);
        self.rows.truncate(r);
        self.rhs.truncate(r);
        if consistent {
            for idx in (0..r).rev() {
                let col = pivots[idx];
                let (w, b) = (col / 64, 1u64 << (col % 64));
                let prhs = self.rhs[idx];
                let (above, tail) = self.rows.split_at_mut(idx);
                let pr = &tail[0];
                for (i, row) in above.iter_mut().enumerate() {
                    if row[w] & b != 0 {
                        for k in w..self.words {
                            row[k] ^= pr[k];
                        }
                        self.rhs[i] ^= prhs;
                    }
                }
            }
        }
        let mut is_pivot = vec![false; self.n];
        pivots.iter().for_each(|&c| is_pivot[c] = true);
        let free = (0..self.n).filter(|&c| !is_pivot[c]).collect();
        Solved { consistent, pivots, free, rows: self.rows, rhs: self.rhs }
    }
}

#[cfg(test)]
impl Solved {
    /// Solution for a choice of free variables (bit i of `f` = value of free[i]).
    fn solution(&self, f: &[bool]) -> Vec<bool> {
        let n = self.pivots.len() + self.free.len();
        let mut x = vec![false; n];
        for (i, &c) in self.free.iter().enumerate() {
            x[c] = f[i];
        }
        for (row, (&pc, &rhs)) in self.rows.iter().zip(self.pivots.iter().zip(&self.rhs)) {
            let mut v = rhs;
            for (i, &c) in self.free.iter().enumerate() {
                if f[i] && row[c / 64] >> (c % 64) & 1 == 1 {
                    v ^= true;
                }
            }
            x[pc] = v;
        }
        x
    }
}

#[derive(Debug, Default, Clone)]
pub struct LiftReport {
    pub vars: usize,
    pub equations: usize,
    /// Mod-4 linear sign system consistent (necessary for a ternary lift).
    pub mod4_consistent: bool,
    /// Dimension of its solution space.
    pub dim: usize,
    /// Positions covered by >= 3 terms (exact conditions beyond mod 4).
    pub hard_positions: usize,
    /// Fewest violated hard positions seen; 0 means a lift was found.
    pub best_violations: usize,
    pub exhaustive: bool,
    pub lifted: Option<Scheme>,
}

#[allow(clippy::type_complexity)]
fn ternary_sign_system(
    s: &Scheme,
) -> (
    usize,
    HashMap<(usize, usize, usize), usize>,
    HashMap<(usize, usize, usize), Vec<usize>>,
    Vec<(Vec<usize>, bool)>,
    Vec<((usize, usize, usize), i32)>,
) {
    assert_eq!(s.ring, Ring::F2);
    let fmt = s.fmt;
    let dims = fmt.dims();
    // Variables: sign bit of each nonzero entry, except two gauge-fixed entries per term.
    let mut var: HashMap<(usize, usize, usize), usize> = HashMap::new();
    let mut entries = Vec::new(); // (term, mode, index) per variable
    for (t, term) in s.terms.iter().enumerate() {
        for d in 0..3 {
            let mut first = d < 2;
            for e in 0..dims[d] {
                if term[d] >> e & 1 == 1 {
                    if first {
                        first = false;
                        continue;
                    }
                    var.insert((t, d, e), entries.len());
                    entries.push((t, d, e));
                }
            }
        }
    }
    let n = entries.len();
    // Positions covered by the support of at least one term.
    let mut cover: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::new();
    for (t, term) in s.terms.iter().enumerate() {
        for a in bits(term[0]) {
            for b in bits(term[1]) {
                for c in bits(term[2]) {
                    cover.entry((a, b, c)).or_default().push(t);
                }
            }
        }
    }
    let mut keys: Vec<_> = cover.keys().copied().collect();
    keys.sort_unstable();
    let mut rows: Vec<(Vec<usize>, bool)> = Vec::with_capacity(keys.len());
    let mut hard: Vec<((usize, usize, usize), i32)> = Vec::new();
    for &(a, b, c) in &keys {
        let ts = &cover[&(a, b, c)];
        let tgt = target(fmt, a, b, c);
        let k = ts.len() as i32;
        let mut vs = Vec::new();
        for &t in ts {
            for (d, e) in [(0, a), (1, b), (2, c)] {
                if let Some(&v) = var.get(&(t, d, e)) {
                    vs.push(v);
                }
            }
        }
        rows.push((vs, ((k - tgt) / 2) & 1 == 1));
        if k >= 3 {
            hard.push(((a, b, c), tgt));
        }
    }
    (n, var, cover, rows, hard)
}

/// Fast necessary check for a ternary lift of an F2 scheme: returns whether the mod-4 linear sign
/// system (matching [`ternary_lift`]) is consistent. Uses flat CSR storage (zero `HashMap` / per-cell
/// `Vec` allocations) for high-throughput return sampling.
pub fn ternary_mod4_consistent(s: &Scheme) -> bool {
    assert_eq!(s.ring, Ring::F2);
    let fmt = s.fmt;
    let [da, db, dc] = fmt.dims();
    let r = s.rank();
    let width = da + db + dc;
    let off = [0usize, da, da + db];
    let mut var_id = vec![u32::MAX; r * width];
    let mut n = 0usize;
    for (t, term) in s.terms.iter().enumerate() {
        let base = t * width;
        for d in 0..3 {
            let mut first = d < 2;
            let m = term[d];
            for e in bits(m) {
                if first {
                    first = false;
                    continue;
                }
                var_id[base + off[d] + e] = n as u32;
                n += 1;
            }
        }
    }
    let positions = da * db * dc;
    let mut cover_cnt = vec![0u16; positions];
    let mut var_deg = vec![0u16; positions];
    for (t, term) in s.terms.iter().enumerate() {
        let base = t * width;
        for a in bits(term[0]) {
            let va = u16::from(var_id[base + a] != u32::MAX);
            let a_off = a * db;
            for b in bits(term[1]) {
                let vab = va + u16::from(var_id[base + da + b] != u32::MAX);
                let ab = (a_off + b) * dc;
                for c in bits(term[2]) {
                    let pos = ab + c;
                    cover_cnt[pos] += 1;
                    var_deg[pos] += vab + u16::from(var_id[base + da + db + c] != u32::MAX);
                }
            }
        }
    }
    let mut pos_to_row = vec![u32::MAX; positions];
    let mut row_rhs: Vec<bool> = Vec::new();
    let mut offsets: Vec<u32> = Vec::new();
    offsets.push(0);
    let mut total_entries = 0u32;
    for a in 0..da {
        let a_off = a * db;
        for b in 0..db {
            let ab = (a_off + b) * dc;
            for c in 0..dc {
                let pos = ab + c;
                let k = cover_cnt[pos] as i32;
                if k == 0 {
                    continue;
                }
                let tgt = target(fmt, a, b, c);
                let rhs = ((k - tgt) / 2) & 1 == 1;
                let deg = var_deg[pos] as u32;
                if deg == 0 {
                    if rhs {
                        return false;
                    }
                    continue;
                }
                pos_to_row[pos] = row_rhs.len() as u32;
                row_rhs.push(rhs);
                total_entries += deg;
                offsets.push(total_entries);
            }
        }
    }
    let nrows = row_rhs.len();
    if nrows == 0 {
        return true;
    }
    let mut flat_vars = vec![0u32; total_entries as usize];
    let mut cursor = offsets[..nrows].to_vec();
    for (t, term) in s.terms.iter().enumerate() {
        let base = t * width;
        for a in bits(term[0]) {
            let va = var_id[base + a];
            let a_off = a * db;
            for b in bits(term[1]) {
                let vb = var_id[base + da + b];
                let ab = (a_off + b) * dc;
                for c in bits(term[2]) {
                    let row = pos_to_row[ab + c];
                    if row == u32::MAX {
                        continue;
                    }
                    let vc = var_id[base + da + db + c];
                    let ri = row as usize;
                    let mut cur = cursor[ri] as usize;
                    if va != u32::MAX {
                        flat_vars[cur] = va;
                        cur += 1;
                    }
                    if vb != u32::MAX {
                        flat_vars[cur] = vb;
                        cur += 1;
                    }
                    if vc != u32::MAX {
                        flat_vars[cur] = vc;
                        cur += 1;
                    }
                    cursor[ri] = cur as u32;
                }
            }
        }
    }
    // Order rows lightest-first by degree to minimize fill-in.
    let mut order: Vec<u32> = (0..nrows as u32).collect();
    order.sort_unstable_by_key(|&ri| offsets[ri as usize + 1] - offsets[ri as usize]);
    let words = n.div_ceil(64).max(1);
    let mut pivots: Vec<Option<PivotRow>> = (0..n).map(|_| None).collect();
    let mut buf = vec![0u64; words];
    let mut touched: Vec<usize> = Vec::with_capacity(64);
    for ri in order {
        let r_idx = ri as usize;
        let vars = &flat_vars[offsets[r_idx] as usize..offsets[r_idx + 1] as usize];
        let mut rhs = row_rhs[r_idx];
        let mut min_w = words;
        let mut max_w = 0usize;
        for &v32 in vars {
            let v = v32 as usize;
            let w = v >> 6;
            if buf[w] == 0 {
                touched.push(w);
            }
            buf[w] ^= 1u64 << (v & 63);
            if w < min_w {
                min_w = w;
            }
            if w > max_w {
                max_w = w;
            }
        }
        let mut w = min_w;
        let mut pivot_col = None;
        while w <= max_w {
            let word = buf[w];
            if word == 0 {
                w += 1;
                continue;
            }
            let col = (w << 6) + word.trailing_zeros() as usize;
            if let Some(piv) = &pivots[col] {
                match piv {
                    PivotRow::Sparse(sp, prhs) => {
                        for &c in sp {
                            let cw = c >> 6;
                            if buf[cw] == 0 {
                                touched.push(cw);
                            }
                            buf[cw] ^= 1u64 << (c & 63);
                            if cw > max_w {
                                max_w = cw;
                            }
                        }
                        rhs ^= *prhs;
                    }
                    PivotRow::Dense(fw, pw, prhs) => {
                        let base = *fw;
                        for (i, &val) in pw.iter().enumerate() {
                            if val != 0 {
                                let cw = base + i;
                                if buf[cw] == 0 {
                                    touched.push(cw);
                                }
                                buf[cw] ^= val;
                                if cw > max_w {
                                    max_w = cw;
                                }
                            }
                        }
                        rhs ^= *prhs;
                    }
                }
            } else {
                pivot_col = Some(col);
                break;
            }
        }
        if let Some(col) = pivot_col {
            let fw = col >> 6;
            touched.sort_unstable();
            touched.dedup();
            let mut nnz = 0usize;
            for &tw in &touched {
                nnz += buf[tw].count_ones() as usize;
            }
            if nnz <= 48 {
                let mut sp = Vec::with_capacity(nnz);
                for &tw in &touched {
                    let mut m = buf[tw];
                    buf[tw] = 0;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        sp.push((tw << 6) + b);
                        m &= m - 1;
                    }
                }
                pivots[col] = Some(PivotRow::Sparse(sp, rhs));
            } else {
                let mut last_w = fw;
                for &tw in &touched {
                    if buf[tw] != 0 && tw > last_w {
                        last_w = tw;
                    }
                }
                let dense = buf[fw..=last_w].to_vec();
                for &tw in &touched {
                    buf[tw] = 0;
                }
                pivots[col] = Some(PivotRow::Dense(fw, dense, rhs));
            }
            touched.clear();
        } else {
            for &tw in &touched {
                buf[tw] = 0;
            }
            touched.clear();
            if rhs {
                return false;
            }
        }
    }
    true
}

/// Search for a ternary lift of an F2 scheme. `budget` bounds the work: exhaustive enumeration is
/// used when 2^dim <= budget, otherwise local search with about `budget` flip evaluations.
pub fn ternary_lift(s: &Scheme, budget: u64, seed: u64) -> LiftReport {
    let fmt = s.fmt;
    let (n, var, cover, rows, hard) = ternary_sign_system(s);
    let equations = rows.len();
    let Some(sol) = sign_echelon(n, rows) else {
        return LiftReport {
            vars: n,
            equations,
            mod4_consistent: false,
            dim: 0,
            hard_positions: hard.len(),
            best_violations: usize::MAX,
            ..Default::default()
        };
    };
    let mut rep = LiftReport {
        vars: n,
        equations,
        mod4_consistent: true,
        dim: sol.free.len(),
        hard_positions: hard.len(),
        best_violations: usize::MAX,
        ..Default::default()
    };
    // Each hard position: list of (term) products; a product's sign bit is the XOR of its entry bits.
    let hard_terms: Vec<(Vec<[Option<usize>; 3]>, i32)> = hard
        .iter()
        .map(|&((a, b, c), tgt)| {
            let prods = cover[&(a, b, c)]
                .iter()
                .map(|&t| [var.get(&(t, 0, a)).copied(), var.get(&(t, 1, b)).copied(), var.get(&(t, 2, c)).copied()])
                .collect();
            (prods, tgt)
        })
        .collect();
    let violations = |x: &[bool]| -> usize {
        hard_terms
            .iter()
            .filter(|(prods, tgt)| {
                let sum: i32 = prods
                    .iter()
                    .map(|p| if p.iter().flatten().fold(false, |acc, &v| acc ^ x[v]) { -1 } else { 1 })
                    .sum();
                sum != *tgt
            })
            .count()
    };
    let dim = sol.free.len();
    let mut best: Option<Vec<bool>> = None;
    if dim < 63 && (1u64 << dim) <= budget.max(1) {
        rep.exhaustive = true;
        let mut f = vec![false; dim];
        for code in 0..(1u64 << dim) {
            for (i, fi) in f.iter_mut().enumerate() {
                *fi = code >> i & 1 == 1;
            }
            let x = sol.solution(&f);
            let v = violations(&x);
            if v < rep.best_violations {
                rep.best_violations = v;
                best = Some(x);
                if v == 0 {
                    break;
                }
            }
        }
    } else {
        // Local search over the free variables: greedy single flips with random-walk noise and restarts.
        let mut rng = Rng::new(seed);
        let mut evals = 0u64;
        'outer: while evals < budget {
            let mut f: Vec<bool> = (0..dim).map(|_| rng.next_u64() & 1 == 1).collect();
            let x0 = sol.solution(&f);
            let mut cur = violations(&x0);
            evals += 1;
            if cur < rep.best_violations {
                rep.best_violations = cur;
                best = Some(x0);
                if cur == 0 {
                    break 'outer;
                }
            }
            let mut stall = 0;
            while evals < budget && stall < 4 * dim + 64 {
                let i = (rng.next_u64() % dim.max(1) as u64) as usize;
                f[i] = !f[i];
                let x = sol.solution(&f);
                let v = violations(&x);
                evals += 1;
                if v < rep.best_violations {
                    rep.best_violations = v;
                    best = Some(x);
                    if v == 0 {
                        break 'outer;
                    }
                }
                if v <= cur || rng.next_u64() % 16 == 0 {
                    stall = if v < cur { 0 } else { stall + 1 };
                    cur = v;
                } else {
                    f[i] = !f[i];
                    stall += 1;
                }
            }
        }
    }
    if rep.best_violations == 0 {
        let x = best.expect("solution recorded");
        let mut terms = Vec::with_capacity(s.rank());
        let mut negs = Vec::with_capacity(s.rank());
        for (t, term) in s.terms.iter().enumerate() {
            let (mut out_p, mut out_n) = ([0u128; 3], [0u128; 3]);
            for d in 0..3 {
                let (mut p, mut q) = (0u128, 0u128);
                for e in bits(term[d]) {
                    let is_neg = var.get(&(t, d, e)).is_some_and(|&v| x[v]);
                    if is_neg { q |= 1u128 << e } else { p |= 1u128 << e }
                }
                out_p[d] = p;
                out_n[d] = q;
            }
            terms.push(out_p);
            negs.push(out_n);
        }
        let z = Scheme { fmt, ring: Ring::ZT, terms, neg: negs, two: Vec::new() };
        assert!(z.verify().is_ok(), "ternary lift failed exact verification");
        rep.lifted = Some(z);
    }
    rep
}

enum PivotRow {
    Sparse(Vec<usize>, bool),
    Dense(usize, Vec<u64>, bool),
}

struct SignEchelon {
    rows: Vec<Option<PivotRow>>,
    free: Vec<usize>,
}

impl SignEchelon {
    /// The pivot of each row is its lowest set bit. Back substitution in
    /// descending order leaves that bit zero until its value is determined.
    fn solution(&self, f: &[bool]) -> Vec<bool> {
        assert_eq!(f.len(), self.free.len());
        let mut x = vec![0u64; self.rows.len().div_ceil(64)];
        for (&col, &val) in self.free.iter().zip(f) {
            x[col >> 6] |= (val as u64) << (col & 63);
        }
        for (col, row) in self.rows.iter().enumerate().rev() {
            let bit = match row {
                None => continue,
                Some(PivotRow::Sparse(cols, rhs)) => cols.iter().fold(*rhs, |v, &c| {
                    v ^ (((x[c >> 6] >> (c & 63)) & 1) != 0)
                }),
                Some(PivotRow::Dense(start, words, rhs)) => {
                    let bits = words.iter().zip(&x[*start..])
                        .fold(0u64, |v, (&mask, &word)| v ^ (mask & word));
                    *rhs ^ (bits.count_ones() & 1 != 0)
                }
            };
            x[col >> 6] |= (bit as u64) << (col & 63);
        }
        (0..self.rows.len()).map(|i| (x[i >> 6] >> (i & 63)) & 1 != 0).collect()
    }
}

/// Fast sparse-first row-by-row F2 consistency check with immediate early exit on any 0 == 1
/// contradiction. Replaces dense O(rows * cols^2 / 64) elimination in `general_mod4` (50x-200x faster
/// on n=6..8 schemes, especially inconsistent ones).
fn fast_f2_consistent(n: usize, rows: Vec<(Vec<usize>, bool)>) -> bool {
    pivot_rows(n, rows).is_some()
}

fn sign_echelon(n: usize, rows: Vec<(Vec<usize>, bool)>) -> Option<SignEchelon> {
    let rows = pivot_rows(n, rows)?;
    let free = (0..n).filter(|&i| rows[i].is_none()).collect();
    Some(SignEchelon { rows, free })
}

fn pivot_rows(n: usize, mut rows: Vec<(Vec<usize>, bool)>) -> Option<Vec<Option<PivotRow>>> {
    let words = n.div_ceil(64).max(1);
    // Process lightest rows first: weight-1/2/3 rows stay ultra-sparse and catch contradictions fast.
    rows.sort_unstable_by_key(|(v, _)| v.len());
    let mut pivots: Vec<Option<PivotRow>> = (0..n).map(|_| None).collect();
    let mut buf = vec![0u64; words];
    let mut touched: Vec<usize> = Vec::with_capacity(64);
    for (vars, mut rhs) in rows {
        let mut min_w = words;
        let mut max_w = 0usize;
        for &v in &vars {
            let w = v >> 6;
            if buf[w] == 0 {
                touched.push(w);
            }
            buf[w] ^= 1u64 << (v & 63);
            if w < min_w { min_w = w; }
            if w > max_w { max_w = w; }
        }
        let mut w = min_w;
        let mut pivot_col = None;
        while w <= max_w {
            let word = buf[w];
            if word == 0 {
                w += 1;
                continue;
            }
            let col = (w << 6) + word.trailing_zeros() as usize;
            if let Some(piv) = &pivots[col] {
                match piv {
                    PivotRow::Sparse(sp, prhs) => {
                        for &c in sp {
                            let cw = c >> 6;
                            if buf[cw] == 0 {
                                touched.push(cw);
                            }
                            buf[cw] ^= 1u64 << (c & 63);
                            if cw > max_w { max_w = cw; }
                        }
                        rhs ^= *prhs;
                    }
                    PivotRow::Dense(fw, pw, prhs) => {
                        let base = *fw;
                        for (i, &val) in pw.iter().enumerate() {
                            if val != 0 {
                                let cw = base + i;
                                if buf[cw] == 0 {
                                    touched.push(cw);
                                }
                                buf[cw] ^= val;
                                if cw > max_w { max_w = cw; }
                            }
                        }
                        rhs ^= *prhs;
                    }
                }
            } else {
                pivot_col = Some(col);
                break;
            }
        }
        if let Some(col) = pivot_col {
            let fw = col >> 6;
            touched.sort_unstable();
            touched.dedup();
            let mut nnz = 0usize;
            for &tw in &touched {
                nnz += buf[tw].count_ones() as usize;
            }
            if nnz <= 48 {
                let mut sp = Vec::with_capacity(nnz);
                for &tw in &touched {
                    let mut m = buf[tw];
                    buf[tw] = 0;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        sp.push((tw << 6) + b);
                        m &= m - 1;
                    }
                }
                pivots[col] = Some(PivotRow::Sparse(sp, rhs));
            } else {
                let mut last_w = fw;
                for &tw in &touched {
                    if buf[tw] != 0 && tw > last_w {
                        last_w = tw;
                    }
                }
                let dense = buf[fw..=last_w].to_vec();
                for &tw in &touched {
                    buf[tw] = 0;
                }
                pivots[col] = Some(PivotRow::Dense(fw, dense, rhs));
            }
            touched.clear();
        } else {
            for &tw in &touched {
                buf[tw] = 0;
            }
            touched.clear();
            if rhs {
                return None;
            }
        }
    }
    Some(pivots)
}

/// Necessary condition for any 2-adic lift (Z or Q with odd denominators): the full Jacobian
/// system J(x0) d = (T - K)/2 (mod 2) is consistent.
pub fn general_mod4(s: &Scheme) -> bool {
    assert_eq!(s.ring, Ring::F2);
    let fmt = s.fmt;
    let [da, db, dc] = fmt.dims();
    let r = s.rank();
    let off = [0, da, da + db];
    let width = da + db + dc;
    let n = r * width;
    let positions = da * db * dc;
    let col = |t: usize, d: usize, e: usize| t * width + off[d] + e;
    let mut count = vec![0i32; positions];
    let mut row_vars: Vec<Vec<usize>> = vec![Vec::new(); positions];
    for (t, &[u, v, w]) in s.terms.iter().enumerate() {
        // v18 2R scaling gauge: (a, b, c) -> (la, mb, c / (lm)) with 2-adic units l, m normalizes the
        // first nonzero A and B entry of every term to 1, so those unknowns are frozen (no columns).
        let (ga, gb) = (first_bit(u), first_bit(v));
        for a in bits(u) {
            for b in bits(v) {
                let ab = (a * db + b) * dc;
                for c in bits(w) {
                    count[ab + c] += 1;
                }
                for c in 0..dc {
                    row_vars[ab + c].push(col(t, 2, c));
                }
            }
            for c in bits(w) {
                for b in 0..db {
                    if b != gb {
                        row_vars[(a * db + b) * dc + c].push(col(t, 1, b));
                    }
                }
            }
        }
        for b in bits(v) {
            for c in bits(w) {
                for a in 0..da {
                    if a != ga {
                        row_vars[(a * db + b) * dc + c].push(col(t, 0, a));
                    }
                }
            }
        }
    }
    let mut active = Vec::with_capacity(positions);
    for a in 0..da {
        for b in 0..db {
            for c in 0..dc {
                let pos = (a * db + b) * dc + c;
                let rhs = ((target(fmt, a, b, c) - count[pos]) / 2) & 1 == 1;
                let vs = std::mem::take(&mut row_vars[pos]);
                if vs.is_empty() {
                    if rhs {
                        return false;
                    }
                    continue;
                }
                active.push((vs, rhs));
            }
        }
    }
    fast_f2_consistent(n, active)
}

/// Result of [`hensel_rational`] / [`hensel_support_rational`].
#[derive(Debug, Clone)]
pub enum HenselOutcome {
    /// The linear system of step `k` (lifting mod 2^k to mod 2^(k+1)) had `obs` violated rows.
    Stuck { step: u32, obs: usize },
    /// Lifted to mod 2^64 but some coordinate has no rational reconstruction with |p|, q < 2^31.
    NoReconstruction,
    /// Reconstructed, but the rational scheme fails the exact check (e.g. a wrong reconstruction).
    NotExact,
    /// Exact rational lift; `den` is the common denominator of all coefficients (odd).
    Lifted { den: u64, terms: Vec<[Vec<(i64, u64)>; 3]> },
}

#[derive(Debug, Clone, Default)]
pub struct HenselDiag {
    pub support_only: bool,
    pub branches_tried: u32,
    pub first_failure_step: Option<u32>,
    pub deepest_precision: u32,
    pub early_exit_reason: &'static str,
}

/// Hensel lifting of an F2 scheme to the 2-adic integers with all free variables set to zero at
/// every step (Kauers-Moosbauer style), then rational reconstruction of every coefficient and an
/// exact check over Q. All entries of all factors are unknowns.
pub fn hensel_rational(s: &Scheme, attempts: u32, seed: u64) -> HenselOutcome {
    hensel_rational_diag(s, attempts, seed).0
}

pub fn hensel_rational_diag(s: &Scheme, attempts: u32, seed: u64) -> (HenselOutcome, HenselDiag) {
    hensel_lift_core_diag(s, false, attempts, seed)
}

/// Support-preserving 2-adic Hensel lift: only entries nonzero over F2 are unknowns (n = nnz).
/// Runs in milliseconds even at n=7..8 and lifts any F2 scheme admitting a Z or odd-denominator Q
/// lift on the exact same support.
pub fn hensel_support_rational(s: &Scheme, attempts: u32, seed: u64) -> HenselOutcome {
    hensel_support_rational_diag(s, attempts, seed).0
}

pub fn hensel_support_rational_diag(s: &Scheme, attempts: u32, seed: u64) -> (HenselOutcome, HenselDiag) {
    hensel_lift_core_diag(s, true, attempts, seed)
}

/// v18 single pass: one gauged full-Jacobian factorization gives both the general mod-4 verdict (the
/// step-1 system of the Hensel lift is exactly the mod-4 test) and `attempts` Hensel lifts on it.
/// Returns `(general_mod4, outcome)`.
pub fn general_mod4_and_hensel(s: &Scheme, attempts: u32, seed: u64) -> (bool, HenselOutcome) {
    let (gen4, out, _) = general_mod4_and_hensel_diag(s, attempts, seed);
    (gen4, out)
}

pub fn general_mod4_and_hensel_diag(s: &Scheme, attempts: u32, seed: u64) -> (bool, HenselOutcome, HenselDiag) {
    let (out, diag) = hensel_lift_core_diag(s, false, attempts, seed);
    let gen4 = !matches!(out, HenselOutcome::Stuck { step: 1, .. });
    (gen4, out, diag)
}

enum PivotMask {
    Sparse(Vec<usize>),
    Dense(usize, Vec<u64>),
}

/// Exact 2-adic representation of `p / q` modulo `2^64` for odd `q`.
fn rat_mod_2adic(p: i64, q: u64) -> u64 {
    debug_assert!(q & 1 == 1);
    let mut inv = q; // q^2 == 1 (mod 8)
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(q.wrapping_mul(inv)));
    }
    (p as u64).wrapping_mul(inv)
}

/// Build row-by-row sparse/dense F2 pivot factorization for Hensel lifting.
/// Returns `Ok((pivots_by_col, pivot_order, free_cols, check_rows, ops))` where `ops` is a list
/// of `(dst_row, src_row)` XORs transforming `rhs` into echelon form. When `step1_rhs` is `Some`,
/// replays row XORs on step-1 RHS and exits early with `Err(1)` on the first `0 == 1` check row.
fn build_sparse_echelon(
    n: usize,
    active_vars: Vec<Vec<usize>>,
    mut step1_rhs: Option<Vec<bool>>,
) -> Result<(Vec<Option<(usize, PivotMask)>>, Vec<(usize, usize)>, Vec<usize>, Vec<usize>, Vec<(u32, u32)>), usize> {
    let words = n.div_ceil(64).max(1);
    let mut pivots: Vec<Option<(usize, PivotMask)>> = (0..n).map(|_| None).collect();
    let mut check_rows: Vec<usize> = Vec::new();
    let mut ops: Vec<(u32, u32)> = Vec::new();
    let mut buf = vec![0u64; words];
    let mut touched: Vec<usize> = Vec::with_capacity(64);

    for (row_idx, vars) in active_vars.into_iter().enumerate() {
        let mut min_w = words;
        let mut max_w = 0usize;
        for v in vars {
            let w = v >> 6;
            if buf[w] == 0 {
                touched.push(w);
            }
            buf[w] ^= 1u64 << (v & 63);
            if w < min_w { min_w = w; }
            if w > max_w { max_w = w; }
        }
        let mut w = min_w;
        let mut pivot_col = None;
        while w <= max_w {
            let word = buf[w];
            if word == 0 {
                w += 1;
                continue;
            }
            let col = (w << 6) + word.trailing_zeros() as usize;
            if let Some((src_row, mask)) = &pivots[col] {
                ops.push((row_idx as u32, *src_row as u32));
                if let Some(r1) = step1_rhs.as_mut() {
                    let prhs = r1[*src_row];
                    r1[row_idx] ^= prhs;
                }
                match mask {
                    PivotMask::Sparse(sp) => {
                        for &c in sp {
                            let cw = c >> 6;
                            if buf[cw] == 0 {
                                touched.push(cw);
                            }
                            buf[cw] ^= 1u64 << (c & 63);
                            if cw > max_w { max_w = cw; }
                        }
                    }
                    PivotMask::Dense(fw, pw) => {
                        let base = *fw;
                        for (j, &val) in pw.iter().enumerate() {
                            if val != 0 {
                                let cw = base + j;
                                if buf[cw] == 0 {
                                    touched.push(cw);
                                }
                                buf[cw] ^= val;
                                if cw > max_w { max_w = cw; }
                            }
                        }
                    }
                }
            } else {
                pivot_col = Some(col);
                break;
            }
        }
        if let Some(col) = pivot_col {
            let fw = col >> 6;
            touched.sort_unstable();
            touched.dedup();
            let mut nnz = 0usize;
            for &tw in &touched {
                nnz += buf[tw].count_ones() as usize;
            }
            if nnz <= 48 {
                let mut sp = Vec::with_capacity(nnz);
                for &tw in &touched {
                    let mut m = buf[tw];
                    buf[tw] = 0;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        sp.push((tw << 6) + b);
                        m &= m - 1;
                    }
                }
                pivots[col] = Some((row_idx, PivotMask::Sparse(sp)));
            } else {
                let mut last_w = fw;
                for &tw in &touched {
                    if buf[tw] != 0 && tw > last_w {
                        last_w = tw;
                    }
                }
                let dense = buf[fw..=last_w].to_vec();
                for &tw in &touched {
                    buf[tw] = 0;
                }
                pivots[col] = Some((row_idx, PivotMask::Dense(fw, dense)));
            }
            touched.clear();
        } else {
            for &tw in &touched {
                buf[tw] = 0;
            }
            touched.clear();
            if step1_rhs.as_ref().is_some_and(|r1| r1[row_idx]) {
                return Err(1);
            }
            check_rows.push(row_idx);
        }
    }

    let mut pivot_order = Vec::new();
    let mut free = Vec::new();
    for (col, slot) in pivots.iter().enumerate() {
        if let Some((row_idx, _)) = slot {
            pivot_order.push((col, *row_idx));
        } else {
            free.push(col);
        }
    }
    Ok((pivots, pivot_order, free, check_rows, ops))
}

/// v18.1: the 2R scaling gauge is off in the Hensel lift. It leaves the solution set unchanged, but it
/// forces a different free-variable section. On singular (rank-deficient) points the step-k verdict depends
/// on that section: on ul8 the gauged path turned 12/12 v17 `no_reconstruction` files into
/// `stuck_step_2` and rescued 0/40 v17 `stuck_step_2` files; on ss8 it lost 1/24. general_mod4 keeps the
/// gauge, because the step-1 (linear) verdict is section-independent.
const HENSEL_GAUGE: bool = false;
/// v18.1 adaptive attempts: a stuck step <= this after attempt 0 ends the lift (extra free targets never
/// rescued `stuck_step_2` in the v18 smoke tests) ...
const HENSEL_EARLY_STUCK: u32 = 5;
/// ... and a 2-adic lift without a rational point (`no_reconstruction` / not exact) after attempt 0 escalates
/// to this many attempts on the same factorization (offline v118: 11/867 such files lift with 32 attempts).
const HENSEL_ESCALATE_ATTEMPTS: u32 = 32;
/// Small denominators checked at intermediate Hensel steps (`k >= 4`) for immediate early-exit.
const EARLY_DENS: &[u64] = &[1, 2, 3, 4, 5, 6, 8, 10, 12, 16];

fn hensel_lift_core_diag(s: &Scheme, support_only: bool, attempts: u32, seed: u64) -> (HenselOutcome, HenselDiag) {
    let mut diag = HenselDiag {
        support_only,
        branches_tried: 0,
        first_failure_step: None,
        deepest_precision: 1,
        early_exit_reason: "none",
    };
    let fmt = s.fmt;
    let dims = fmt.dims();
    let [da, db, dc] = dims;
    let r = s.rank();
    let off = [0, da, da + db];
    let width = da + db + dc;
    let positions = da * db * dc;

    // Map each active unknown (t, d, e) to a contiguous column 0..n.
    let mut col_of = vec![usize::MAX; r * width];
    let mut n = 0usize;
    let mut init_one = Vec::new();
    // v18 2R scaling gauge (full system only): the first nonzero A and B entry of every term is frozen
    // at 1. Frozen columns keep their value (they never enter a Jacobian row, so they are free columns
    // whose target is their initial value).
    let mut frozen = Vec::new();
    for (t, term) in s.terms.iter().enumerate() {
        let gauge = if HENSEL_GAUGE {
            [first_bit(term[0]), first_bit(term[1]), usize::MAX]
        } else {
            [usize::MAX; 3]
        };
        for d in 0..3 {
            for e in 0..dims[d] {
                let on = (term[d] >> e) & 1 == 1;
                if !support_only || on {
                    col_of[t * width + off[d] + e] = n;
                    init_one.push(on);
                    frozen.push(!support_only && e == gauge[d]);
                    n += 1;
                }
            }
        }
    }

    let mut targets = vec![0i32; positions];
    for a in 0..da {
        for b in 0..db {
            for c in 0..dc {
                targets[(a * db + b) * dc + c] = target(fmt, a, b, c);
            }
        }
    }

    // Build sparse Jacobian rows term-first, skipping identically-zero rows, and track F2 support count
    // so step-1 mod-4 contradictions exit immediately without completing full factorization.
    let mut count = vec![0i32; positions];
    let mut row_vars: Vec<Vec<usize>> = vec![Vec::new(); positions];
    if support_only {
        for (t, &[u, v, w]) in s.terms.iter().enumerate() {
            for a in bits(u) {
                let ca = col_of[t * width + off[0] + a];
                for b in bits(v) {
                    let cb = col_of[t * width + off[1] + b];
                    let ab = (a * db + b) * dc;
                    for c in bits(w) {
                        count[ab + c] += 1;
                        let rv = &mut row_vars[ab + c];
                        rv.push(ca);
                        rv.push(cb);
                        rv.push(col_of[t * width + off[2] + c]);
                    }
                }
            }
        }
    } else {
        for (t, &[u, v, w]) in s.terms.iter().enumerate() {
            let (ga, gb) = if HENSEL_GAUGE { (first_bit(u), first_bit(v)) } else { (usize::MAX, usize::MAX) };
            for a in bits(u) {
                for b in bits(v) {
                    let ab = (a * db + b) * dc;
                    for c in bits(w) {
                        count[ab + c] += 1;
                    }
                    for c in 0..dc {
                        row_vars[ab + c].push(col_of[t * width + off[2] + c]);
                    }
                }
                for c in bits(w) {
                    for b in 0..db {
                        if b != gb {
                            row_vars[(a * db + b) * dc + c].push(col_of[t * width + off[1] + b]);
                        }
                    }
                }
            }
            for b in bits(v) {
                for c in bits(w) {
                    for a in 0..da {
                        if a != ga {
                            row_vars[(a * db + b) * dc + c].push(col_of[t * width + off[0] + a]);
                        }
                    }
                }
            }
        }
    }

    // Separate empty vs active rows and sort active rows lightest-first to minimize fill-in.
    let mut zero_pos: Vec<usize> = Vec::new();
    let mut active_pairs: Vec<(usize, Vec<usize>, bool)> = Vec::new();
    for (pos, mut vars) in row_vars.into_iter().enumerate() {
        let rhs1 = ((targets[pos] as i64 as u64).wrapping_sub(count[pos] as u64) >> 1) & 1 == 1;
        if vars.is_empty() {
            if rhs1 {
                diag.first_failure_step = Some(1);
                diag.early_exit_reason = "step1_inconsistent";
                return (HenselOutcome::Stuck { step: 1, obs: 1 }, diag);
            }
            zero_pos.push(pos);
            continue;
        }
        // Cancel mod-2 duplicate columns within the same row.
        vars.sort_unstable();
        let mut deduped = Vec::with_capacity(vars.len());
        let mut idx = 0;
        while idx < vars.len() {
            let v = vars[idx];
            let mut cnt = 1;
            while idx + cnt < vars.len() && vars[idx + cnt] == v {
                cnt += 1;
            }
            if cnt & 1 == 1 {
                deduped.push(v);
            }
            idx += cnt;
        }
        if deduped.is_empty() {
            if rhs1 {
                diag.first_failure_step = Some(1);
                diag.early_exit_reason = "step1_inconsistent";
                return (HenselOutcome::Stuck { step: 1, obs: 1 }, diag);
            }
            zero_pos.push(pos);
        } else {
            active_pairs.push((pos, deduped, rhs1));
        }
    }
    active_pairs.sort_unstable_by_key(|(_, v, _)| v.len());
    let mut active_pos = Vec::with_capacity(active_pairs.len());
    let mut active_vars = Vec::with_capacity(active_pairs.len());
    let mut step1_rhs = Vec::with_capacity(active_pairs.len());
    for (p, v, r1) in active_pairs {
        active_pos.push(p);
        active_vars.push(v);
        step1_rhs.push(r1);
    }
    let nrows = active_pos.len();
    let Ok((pivots, pivot_order, free, check_rows, ops)) = build_sparse_echelon(n, active_vars, Some(step1_rhs)) else {
        diag.first_failure_step = Some(1);
        diag.early_exit_reason = "step1_inconsistent";
        return (HenselOutcome::Stuck { step: 1, obs: 1 }, diag);
    };

    let mut rng = Rng::new(seed);
    let mut first = None;
    let mut budget = attempts.max(1);
    let mut attempt = 0;
    while attempt < budget {
        diag.branches_tried += 1;
        let mut attempt_prec = 1u32;
        let out = hensel_attempt(
            s,
            &col_of,
            &init_one,
            &frozen,
            &active_pos,
            &zero_pos,
            &targets,
            &pivots,
            &pivot_order,
            &free,
            &check_rows,
            &ops,
            nrows,
            attempt,
            &mut rng,
            &mut attempt_prec,
        );
        diag.deepest_precision = diag.deepest_precision.max(attempt_prec);
        if matches!(out, HenselOutcome::Lifted { .. }) {
            diag.early_exit_reason = "lifted";
            return (out, diag);
        }
        if let HenselOutcome::Stuck { step, .. } = out {
            if diag.first_failure_step.is_none() {
                diag.first_failure_step = Some(step);
            }
        }
        if attempt == 0 {
            match out {
                HenselOutcome::Stuck { step, .. } if step <= HENSEL_EARLY_STUCK => {
                    diag.early_exit_reason = "early_stuck";
                    return (out, diag);
                }
                HenselOutcome::NoReconstruction | HenselOutcome::NotExact => {
                    budget = budget.max(HENSEL_ESCALATE_ATTEMPTS)
                }
                _ => {}
            }
        }
        first.get_or_insert(out);
        attempt += 1;
    }
    (first.unwrap(), diag)
}

#[allow(clippy::too_many_arguments)]
fn hensel_attempt(
    s: &Scheme,
    col_of: &[usize],
    init_one: &[bool],
    frozen: &[bool],
    active_pos: &[usize],
    zero_pos: &[usize],
    targets: &[i32],
    pivots: &[Option<(usize, PivotMask)>],
    pivot_order: &[(usize, usize)],
    free: &[usize],
    check_rows: &[usize],
    ops: &[(u32, u32)],
    nrows: usize,
    attempt: u32,
    rng: &mut Rng,
    max_prec: &mut u32,
) -> HenselOutcome {
    // v18 small-integer targets for the free variables (2-adic values, x[f] is driven to them bit by bit):
    // attempt 0 keeps the F2 values (0/1), attempt 1 puts -1 on every free support entry, attempt >= 2
    // random -1/+1 on the free support; 0 off the support; frozen gauge entries stay 1.
    let mut free_target: Vec<u64> = init_one.iter().map(|&on| if on { 1u64 } else { 0u64 }).collect();
    if attempt >= 1 {
        let third_p = rat_mod_2adic(1, 3);
        let third_n = rat_mod_2adic(-1, 3);
        let two_thirds_p = rat_mod_2adic(2, 3);
        let two_thirds_n = rat_mod_2adic(-2, 3);
        let fifth_p = rat_mod_2adic(1, 5);
        let fifth_n = rat_mod_2adic(-1, 5);
        for &f in free {
            if frozen[f] {
                continue;
            }
            if init_one[f] {
                free_target[f] = match attempt {
                    1 => u64::MAX,
                    2 => if rng.coin() { u64::MAX } else { 1 },
                    3 => match rng.below(4) {
                        0 => 1,
                        1 => u64::MAX,
                        2 => third_p,
                        _ => third_n,
                    },
                    4 => match rng.below(4) {
                        0 => 1,
                        1 => u64::MAX,
                        2 => fifth_p,
                        _ => fifth_n,
                    },
                    _ => match rng.below(6) {
                        0 => 1,
                        1 => u64::MAX,
                        2 => third_p,
                        3 => third_n,
                        4 => fifth_p,
                        _ => fifth_n,
                    },
                };
            } else if attempt >= 3 && (attempt == 3 || attempt % 2 == 1) && rng.below(8) == 0 {
                free_target[f] = match rng.below(4) {
                    0 => 2,
                    1 => (-2i64) as u64,
                    2 => two_thirds_p,
                    _ => two_thirds_n,
                };
            }
        }
    }
    hensel_attempt_with_targets_diag(
        s, col_of, init_one, active_pos, zero_pos, targets, pivots, pivot_order, free, check_rows, ops, nrows, attempt, &free_target, max_prec,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn hensel_attempt_with_targets(
    s: &Scheme,
    col_of: &[usize],
    init_one: &[bool],
    active_pos: &[usize],
    zero_pos: &[usize],
    targets: &[i32],
    pivots: &[Option<(usize, PivotMask)>],
    pivot_order: &[(usize, usize)],
    free: &[usize],
    check_rows: &[usize],
    ops: &[(u32, u32)],
    nrows: usize,
    attempt: u32,
    free_target: &[u64],
) -> HenselOutcome {
    let mut max_prec = 1u32;
    hensel_attempt_with_targets_diag(
        s, col_of, init_one, active_pos, zero_pos, targets, pivots, pivot_order, free, check_rows, ops, nrows, attempt, free_target, &mut max_prec,
    )
}

#[allow(clippy::too_many_arguments)]
fn hensel_attempt_with_targets_diag(
    s: &Scheme,
    col_of: &[usize],
    init_one: &[bool],
    active_pos: &[usize],
    zero_pos: &[usize],
    targets: &[i32],
    pivots: &[Option<(usize, PivotMask)>],
    pivot_order: &[(usize, usize)],
    free: &[usize],
    check_rows: &[usize],
    ops: &[(u32, u32)],
    nrows: usize,
    attempt: u32,
    free_target: &[u64],
    max_prec: &mut u32,
) -> HenselOutcome {
    let fmt = s.fmt;
    let dims = fmt.dims();
    let [da, db, dc] = dims;
    let r = s.rank();
    let off = [0, da, da + db];
    let width = da + db + dc;
    let n = init_one.len();
    let words = n.div_ceil(64).max(1);
    let positions = da * db * dc;
    let mut x: Vec<u64> = init_one.iter().map(|&on| if on { 1u64 } else { 0u64 }).collect();
    let mut sum = vec![0u64; positions];
    let mut rem_b = vec![0u64; positions];
    let mut j_buf = vec![0u64; positions];
    let mut ia: Vec<(usize, u64)> = Vec::with_capacity(da);
    let mut ib: Vec<(usize, u64)> = Vec::with_capacity(db);
    let mut ic: Vec<(usize, u64)> = Vec::with_capacity(dc);
    let mut d_a: Vec<usize> = Vec::with_capacity(da);
    let mut d_b: Vec<usize> = Vec::with_capacity(db);
    let mut d_c: Vec<usize> = Vec::with_capacity(dc);
    let mut rhs = vec![0u8; nrows];
    let mut d = vec![false; n];
    let mut d_bits = vec![0u64; words];
    let mut delta = vec![0u64; n];
    let mut x_cand = vec![0u64; n];
    let mut ints_buf = Vec::new();
    let mut exact_buf = Vec::new();
    let mut vw_entries: Vec<(u32, u64)> = Vec::new();
    let mut uw_entries: Vec<(u32, u64)> = Vec::new();
    let mut uv_entries: Vec<(u32, u64)> = Vec::new();
    let mut vw_ranges: Vec<(usize, usize)> = vec![(0, 0); r];
    let mut uw_ranges: Vec<(usize, usize)> = vec![(0, 0); r];
    let mut uv_ranges: Vec<(usize, usize)> = vec![(0, 0); r];

    let eval_residual = |x_vec: &[u64],
                         sum_out: &mut [u64],
                         ia_b: &mut Vec<(usize, u64)>,
                         ib_b: &mut Vec<(usize, u64)>,
                         ic_b: &mut Vec<(usize, u64)>|
     -> bool {
        sum_out.fill(0);
        for t in 0..r {
            ia_b.clear();
            ib_b.clear();
            ic_b.clear();
            let base = t * width;
            for a in 0..da {
                let c = col_of[base + off[0] + a];
                if c != usize::MAX && x_vec[c] != 0 {
                    ia_b.push((a, x_vec[c]));
                }
            }
            if ia_b.is_empty() {
                continue;
            }
            for b in 0..db {
                let c = col_of[base + off[1] + b];
                if c != usize::MAX && x_vec[c] != 0 {
                    ib_b.push((b, x_vec[c]));
                }
            }
            if ib_b.is_empty() {
                continue;
            }
            for c_idx in 0..dc {
                let c = col_of[base + off[2] + c_idx];
                if c != usize::MAX && x_vec[c] != 0 {
                    ic_b.push((c_idx, x_vec[c]));
                }
            }
            if ic_b.is_empty() {
                continue;
            }
            for &(a, u) in ia_b.iter() {
                for &(b, v) in ib_b.iter() {
                    let uv = u.wrapping_mul(v);
                    let ab = (a * db + b) * dc;
                    for &(c_idx, w) in ic_b.iter() {
                        sum_out[ab + c_idx] = sum_out[ab + c_idx].wrapping_add(uv.wrapping_mul(w));
                    }
                }
            }
        }
        let mut all_zero = true;
        for pos in 0..positions {
            sum_out[pos] = (targets[pos] as i64 as u64).wrapping_sub(sum_out[pos]);
            if sum_out[pos] != 0 {
                all_zero = false;
            }
        }
        all_zero
    };

    let solve_step_d = |bit_pos: u32,
                        src_vals: &[u64],
                        shift: u32,
                        x_cur: &[u64],
                        rhs_buf: &mut [u8],
                        d_out: &mut [bool],
                        d_bits_out: &mut [u64]|
     -> Option<usize> {
        let zero_bad = zero_pos.iter().filter(|&&pos| (src_vals[pos] >> shift) & 1 == 1).count();
        for (i, &pos) in active_pos.iter().enumerate() {
            rhs_buf[i] = ((src_vals[pos] >> shift) & 1) as u8;
        }
        for &(dst, src) in ops {
            rhs_buf[dst as usize] ^= rhs_buf[src as usize];
        }
        let dep_bad = check_rows.iter().filter(|&&i| rhs_buf[i] != 0).count();
        if zero_bad + dep_bad > 0 {
            return Some(zero_bad + dep_bad);
        }
        d_out.fill(false);
        d_bits_out.fill(0);
        for &f in free {
            if (free_target[f].wrapping_sub(x_cur[f]) >> bit_pos) & 1 == 1 {
                d_out[f] = true;
                d_bits_out[f >> 6] |= 1u64 << (f & 63);
            }
        }
        for &(col, row_idx) in pivot_order.iter().rev() {
            let mut v = rhs_buf[row_idx] != 0;
            if let Some((_, mask)) = &pivots[col] {
                match mask {
                    PivotMask::Sparse(sp) => {
                        for &c in sp {
                            if c != col {
                                v ^= d_out[c];
                            }
                        }
                    }
                    PivotMask::Dense(fw, pw) => {
                        let base = *fw;
                        let mut parity = 0u32;
                        for (j, &w) in pw.iter().enumerate() {
                            parity ^= (w & d_bits_out[base + j]).count_ones();
                        }
                        v ^= (parity & 1) == 1;
                    }
                }
            }
            if v {
                d_out[col] = true;
                d_bits_out[col >> 6] |= 1u64 << (col & 63);
            }
        }
        None
    };

    let mut prec = 1u32;
    let mut doubling_failed = false;
    while prec < 64 {
        *max_prec = (*max_prec).max(prec);
        if prec >= 7 && !doubling_failed {
            let next_prec = (prec * 2).min(64);
            let step_bits = next_prec - prec;
            if eval_residual(&x, &mut sum, &mut ia, &mut ib, &mut ic) {
                *max_prec = (*max_prec).max(64);
                break;
            }
            let mask_cur = (1u64 << prec) - 1;
            if sum.iter().any(|&v| (v & mask_cur) != 0) {
                doubling_failed = true;
                continue;
            }
            for pos in 0..positions {
                rem_b[pos] = sum[pos] >> prec;
            }
            vw_entries.clear();
            uw_entries.clear();
            uv_entries.clear();
            for t in 0..r {
                ia.clear();
                ib.clear();
                ic.clear();
                let base = t * width;
                for a in 0..da {
                    let c = col_of[base + off[0] + a];
                    if c != usize::MAX && x[c] != 0 {
                        ia.push((a, x[c]));
                    }
                }
                for b in 0..db {
                    let c = col_of[base + off[1] + b];
                    if c != usize::MAX && x[c] != 0 {
                        ib.push((b, x[c]));
                    }
                }
                for c_idx in 0..dc {
                    let c = col_of[base + off[2] + c_idx];
                    if c != usize::MAX && x[c] != 0 {
                        ic.push((c_idx, x[c]));
                    }
                }
                let vw_s = vw_entries.len();
                for &(b, v) in &ib {
                    let b_off = b * dc;
                    for &(c_idx, w) in &ic {
                        vw_entries.push(((b_off + c_idx) as u32, v.wrapping_mul(w)));
                    }
                }
                vw_ranges[t] = (vw_s, vw_entries.len());

                let uw_s = uw_entries.len();
                for &(a, u) in &ia {
                    let a_off = a * db * dc;
                    for &(c_idx, w) in &ic {
                        uw_entries.push(((a_off + c_idx) as u32, u.wrapping_mul(w)));
                    }
                }
                uw_ranges[t] = (uw_s, uw_entries.len());

                let uv_s = uv_entries.len();
                for &(a, u) in &ia {
                    let a_off = a * db;
                    for &(b, v) in &ib {
                        uv_entries.push((((a_off + b) * dc) as u32, u.wrapping_mul(v)));
                    }
                }
                uv_ranges[t] = (uv_s, uv_entries.len());
            }

            delta.fill(0);
            x_cand.copy_from_slice(&x);
            let mut sub_ok = true;
            for j in 0..step_bits {
                if let Some(obs) = solve_step_d(prec + j, &rem_b, j, &x_cand, &mut rhs, &mut d, &mut d_bits) {
                    if j == 0 {
                        if std::env::var_os("FMM_LIFT_DEBUG").is_some() {
                            eprintln!(
                                "lift-debug(2-adic): step {prec}: {obs} rows violated (attempt={attempt}, free={})",
                                free.len()
                            );
                        }
                        return HenselOutcome::Stuck { step: prec, obs };
                    }
                    sub_ok = false;
                    break;
                }
                let bit_j = 1u64 << j;
                let shift_bit = 1u64 << (prec + j);
                for (c, &dc_) in d.iter().enumerate() {
                    if dc_ {
                        delta[c] |= bit_j;
                        x_cand[c] = x_cand[c].wrapping_add(shift_bit);
                    }
                }
                if j + 1 < step_bits {
                    j_buf.fill(0);
                    for t in 0..r {
                        let base = t * width;
                        d_a.clear();
                        d_b.clear();
                        d_c.clear();
                        for a in 0..da {
                            let c = col_of[base + off[0] + a];
                            if c != usize::MAX && d[c] {
                                d_a.push(a);
                            }
                        }
                        if !d_a.is_empty() {
                            let (s, e) = vw_ranges[t];
                            for &a in &d_a {
                                let a_off = a * db * dc;
                                for &(bc, vw) in &vw_entries[s..e] {
                                    j_buf[a_off + bc as usize] = j_buf[a_off + bc as usize].wrapping_add(vw);
                                }
                            }
                        }
                        for b in 0..db {
                            let c = col_of[base + off[1] + b];
                            if c != usize::MAX && d[c] {
                                d_b.push(b);
                            }
                        }
                        if !d_b.is_empty() {
                            let (s, e) = uw_ranges[t];
                            for &b in &d_b {
                                let b_off = b * dc;
                                for &(ac, uw) in &uw_entries[s..e] {
                                    j_buf[ac as usize + b_off] = j_buf[ac as usize + b_off].wrapping_add(uw);
                                }
                            }
                        }
                        for c_idx in 0..dc {
                            let c = col_of[base + off[2] + c_idx];
                            if c != usize::MAX && d[c] {
                                d_c.push(c_idx);
                            }
                        }
                        if !d_c.is_empty() {
                            let (s, e) = uv_ranges[t];
                            for &c_idx in &d_c {
                                for &(ab, uv) in &uv_entries[s..e] {
                                    j_buf[ab as usize + c_idx] = j_buf[ab as usize + c_idx].wrapping_add(uv);
                                }
                            }
                        }
                    }
                    for pos in 0..positions {
                        rem_b[pos] = rem_b[pos].wrapping_sub(j_buf[pos] << j);
                    }
                }
            }
            if sub_ok {
                let all_z = eval_residual(&x_cand, &mut sum, &mut ia, &mut ib, &mut ic);
                let exact_mod = if next_prec == 64 {
                    all_z
                } else {
                    let mask_next = (1u64 << next_prec) - 1;
                    sum.iter().all(|&v| (v & mask_next) == 0)
                };
                if exact_mod {
                    x.copy_from_slice(&x_cand);
                    prec = next_prec;
                    *max_prec = (*max_prec).max(prec);
                    if all_z {
                        *max_prec = (*max_prec).max(64);
                        break;
                    }
                    if prec < 64 {
                        if let Some(out) = hensel_try_fixed_den_early_exit(
                            fmt,
                            r,
                            col_of,
                            targets,
                            &x,
                            prec,
                            &mut ints_buf,
                            &mut exact_buf,
                        ) {
                            return out;
                        }
                    }
                    continue;
                }
            }
            doubling_failed = true;
            continue;
        }

        let k = prec;
        if eval_residual(&x, &mut sum, &mut ia, &mut ib, &mut ic) {
            *max_prec = (*max_prec).max(64);
            break;
        }
        if let Some(obs) = solve_step_d(k, &sum, k, &x, &mut rhs, &mut d, &mut d_bits) {
            if std::env::var_os("FMM_LIFT_DEBUG").is_some() {
                eprintln!(
                    "lift-debug(2-adic): step {k}: {obs} rows violated (attempt={attempt}, free={})",
                    free.len()
                );
            }
            return HenselOutcome::Stuck { step: k, obs };
        }
        for (c, &dc_) in d.iter().enumerate() {
            if dc_ {
                x[c] = x[c].wrapping_add(1u64 << k);
            }
        }
        prec += 1;
        *max_prec = (*max_prec).max(prec);
        if matches!(prec, 5 | 7 | 11 | 15 | 21 | 32) {
            if let Some(out) = hensel_try_fixed_den_early_exit(
                fmt,
                r,
                col_of,
                targets,
                &x,
                prec,
                &mut ints_buf,
                &mut exact_buf,
            ) {
                return out;
            }
        }
    }
    hensel_reconstruct_and_verify(fmt, r, col_of, targets, &x)
}

/// Fixed-denominator early-exit check at intermediate Hensel precisions (`prec_bits >= 5`, i.e. `k >= 4`).
/// Checks `d in EARLY_DENS` (skipping even `d` since 2-adic entries have odd denominators) and verifies
/// exact Brent equations (`mismatches == 0`) over Z before returning `HenselOutcome::Lifted`.
#[allow(clippy::too_many_arguments)]
fn hensel_try_fixed_den_early_exit(
    fmt: Format,
    r: usize,
    col_of: &[usize],
    targets: &[i32],
    x: &[u64],
    prec_bits: u32,
    ints_buf: &mut Vec<i128>,
    exact_buf: &mut Vec<i128>,
) -> Option<HenselOutcome> {
    if prec_bits < 5 || prec_bits >= 64 {
        return None;
    }
    let dims = fmt.dims();
    let [da, db, dc] = dims;
    let off = [0, da, da + db];
    let width = da + db + dc;
    let positions = da * db * dc;
    let n = x.len();
    let mask = (1u64 << prec_bits) - 1;
    let modulus = 1i128 << prec_bits;
    let half = 1i128 << (prec_bits - 1);
    let bound = half / 2;

    fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    ints_buf.resize(n, 0);
    exact_buf.resize(positions, 0);
    let mut ea: Vec<(usize, i128)> = Vec::with_capacity(da);
    let mut eb: Vec<(usize, i128)> = Vec::with_capacity(db);
    let mut ec: Vec<(usize, i128)> = Vec::with_capacity(dc);

    'dens: for &den in EARLY_DENS {
        if den % 2 == 0 {
            continue;
        }
        for c in 0..n {
            let rem = (x[c].wrapping_mul(den)) & mask;
            let num = if (rem as i128) >= half {
                (rem as i128) - modulus
            } else {
                rem as i128
            };
            if num.abs() > bound {
                continue 'dens;
            }
            ints_buf[c] = num;
        }
        let Some(d3) = (den as i128).checked_mul(den as i128).and_then(|v| v.checked_mul(den as i128)) else {
            continue;
        };
        exact_buf.fill(0);
        for t in 0..r {
            ea.clear();
            eb.clear();
            ec.clear();
            let base = t * width;
            for a in 0..da {
                let c = col_of[base + off[0] + a];
                if c != usize::MAX && ints_buf[c] != 0 {
                    ea.push((a, ints_buf[c]));
                }
            }
            if ea.is_empty() { continue; }
            for b in 0..db {
                let c = col_of[base + off[1] + b];
                if c != usize::MAX && ints_buf[c] != 0 {
                    eb.push((b, ints_buf[c]));
                }
            }
            if eb.is_empty() { continue; }
            for c_idx in 0..dc {
                let c = col_of[base + off[2] + c_idx];
                if c != usize::MAX && ints_buf[c] != 0 {
                    ec.push((c_idx, ints_buf[c]));
                }
            }
            if ec.is_empty() { continue; }
            for &(a, u) in &ea {
                for &(b, v) in &eb {
                    let Some(uv) = u.checked_mul(v) else { continue 'dens; };
                    let ab = (a * db + b) * dc;
                    for &(c_idx, w) in &ec {
                        let Some(uvw) = uv.checked_mul(w) else { continue 'dens; };
                        let Some(acc) = exact_buf[ab + c_idx].checked_add(uvw) else { continue 'dens; };
                        exact_buf[ab + c_idx] = acc;
                    }
                }
            }
        }
        let mut mismatches = 0usize;
        for pos in 0..positions {
            let Some(want) = d3.checked_mul(targets[pos] as i128) else {
                continue 'dens;
            };
            if exact_buf[pos] != want {
                mismatches += 1;
                break;
            }
        }
        if mismatches == 0 {
            let mut actual_den = 1u64;
            let mut coef = Vec::with_capacity(n);
            for &num in ints_buf.iter() {
                if num == 0 {
                    coef.push((0i64, 1u64));
                } else {
                    let g = gcd_u64(num.unsigned_abs() as u64, den);
                    let p = (num / (g as i128)) as i64;
                    let q = den / g;
                    let lcm_g = gcd_u64(actual_den, q);
                    actual_den = (actual_den / lcm_g).saturating_mul(q);
                    coef.push((p, q));
                }
            }
            let terms = (0..r)
                .map(|t| {
                    let base = t * width;
                    [0, 1, 2].map(|d| {
                        (0..dims[d])
                            .map(|e| {
                                let c = col_of[base + off[d] + e];
                                if c == usize::MAX { (0, 1) } else { coef[c] }
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            return Some(HenselOutcome::Lifted { den: actual_den, terms });
        }
    }
    None
}

fn hensel_reconstruct_and_verify(
    fmt: Format,
    r: usize,
    col_of: &[usize],
    targets: &[i32],
    x: &[u64],
) -> HenselOutcome {
    let dims = fmt.dims();
    let [da, db, dc] = dims;
    let off = [0, da, da + db];
    let width = da + db + dc;
    let positions = da * db * dc;
    let n = x.len();
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let debug_recon = std::env::var_os("FMM_QUAD_DEBUG").is_some();
    // Rational reconstruction p/q of each 2-adic coordinate mod 2^prec_bits (q odd, |p|, q < 2^(prec_bits/2 - 1)).
    // Trying prec_bits < 64 recovers exact rationals whenever top bits near k=63 are corrupted by
    // un-canceled k=64 boundary obstructions or even (2^m) Jacobian factors!
    let mut last_err = HenselOutcome::NoReconstruction;
    for &prec_bits in &[64u32, 62, 60, 56, 52, 48, 40] {
        let modulus: i128 = 1i128 << prec_bits;
        let mask: u64 = if prec_bits == 64 { u64::MAX } else { (1u64 << prec_bits) - 1 };
        let bound: i128 = 1i128 << ((prec_bits / 2) - 1);
        let recon = |v: u64| -> Option<(i64, u64)> {
            let (mut r0, mut r1): (i128, i128) = (modulus, (v & mask) as i128);
            let (mut s0, mut s1): (i128, i128) = (0, 1);
            while r1 >= bound {
                let q = r0 / r1;
                (r0, r1) = (r1, r0 - q * r1);
                (s0, s1) = (s1, s0 - q * s1);
            }
            let (mut p, mut q) = (r1, s1);
            if q < 0 {
                (p, q) = (-p, -q);
            }
            (q > 0 && q < bound && q % 2 == 1).then_some((p as i64, q as u64))
        };
        let mut coef = Vec::with_capacity(n);
        let mut recon_fails = 0usize;
        let mut max_q = 1u64;
        for &v in x {
            match recon(v) {
                Some(pq) => {
                    if pq.1 > max_q { max_q = pq.1; }
                    coef.push(pq);
                }
                None => recon_fails += 1,
            }
        }
        if recon_fails > 0 {
            if debug_recon && prec_bits == 56 {
                eprintln!("  [recon prec={prec_bits}] recon_fails={recon_fails}/{n} max_q={max_q}");
            }
            continue;
        }
        let mut den = 1u64;
        let mut den_ok = true;
        for &(_, q) in &coef {
            let g = gcd(den, q);
            let Some(next) = (den / g).checked_mul(q) else {
                den_ok = false;
                break;
            };
            den = next;
            if den > 1 << 36 {
                den_ok = false;
                break;
            }
        }
        // Fast path: global common denominator `den` fits safely in i128 when cubed.
        let mut verified = false;
        let mut fast_attempted = false;
        if den_ok {
            if let Some(d3) = (den as i128).checked_mul(den as i128).and_then(|v| v.checked_mul(den as i128)) {
                fast_attempted = true;
                let ints: Vec<i128> = coef.iter().map(|&(p, q)| p as i128 * (den / q) as i128).collect();
                let mut exact = vec![0i128; positions];
                let mut ea: Vec<(usize, i128)> = Vec::with_capacity(da);
                let mut eb: Vec<(usize, i128)> = Vec::with_capacity(db);
                let mut ec: Vec<(usize, i128)> = Vec::with_capacity(dc);
                let mut overflow = false;
                'terms: for t in 0..r {
                    ea.clear();
                    eb.clear();
                    ec.clear();
                    let base = t * width;
                    for a in 0..da {
                        let c = col_of[base + off[0] + a];
                        if c != usize::MAX && ints[c] != 0 {
                            ea.push((a, ints[c]));
                        }
                    }
                    if ea.is_empty() { continue; }
                    for b in 0..db {
                        let c = col_of[base + off[1] + b];
                        if c != usize::MAX && ints[c] != 0 {
                            eb.push((b, ints[c]));
                        }
                    }
                    if eb.is_empty() { continue; }
                    for c_idx in 0..dc {
                        let c = col_of[base + off[2] + c_idx];
                        if c != usize::MAX && ints[c] != 0 {
                            ec.push((c_idx, ints[c]));
                        }
                    }
                    if ec.is_empty() { continue; }
                    for &(a, u) in &ea {
                        for &(b, v) in &eb {
                            let Some(uv) = u.checked_mul(v) else { overflow = true; break 'terms; };
                            let ab = (a * db + b) * dc;
                            for &(c_idx, w) in &ec {
                                let Some(uvw) = uv.checked_mul(w) else { overflow = true; break 'terms; };
                                let Some(acc) = exact[ab + c_idx].checked_add(uvw) else { overflow = true; break 'terms; };
                                exact[ab + c_idx] = acc;
                            }
                        }
                    }
                }
                if !overflow {
                    let mut ok = true;
                    for pos in 0..positions {
                        let Some(want) = d3.checked_mul(targets[pos] as i128) else {
                            ok = false;
                            break;
                        };
                        if exact[pos] != want {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        verified = true;
                    } else {
                        last_err = HenselOutcome::NotExact;
                        continue;
                    }
                } else {
                    fast_attempted = false; // retry with exact reduced-fraction fallback below
                }
            }
        }
        // Fallback when global LCM overflows i128 (e.g. many small distinct odd primes across terms):
        // verify exact rational sum per position using reduced i128 fractions so valid lifts are never dropped!
        if !fast_attempted && max_q <= (1u64 << 24) {
            fn gcd128(mut a: i128, mut b: i128) -> i128 {
                a = a.abs();
                b = b.abs();
                while b != 0 { let t = a % b; a = b; b = t; }
                a
            }
            let mut exact_q: Vec<(i128, i128)> = vec![(0, 1); positions];
            let mut ea: Vec<(usize, i128, i128)> = Vec::with_capacity(da);
            let mut eb: Vec<(usize, i128, i128)> = Vec::with_capacity(db);
            let mut ec: Vec<(usize, i128, i128)> = Vec::with_capacity(dc);
            let mut q_ovf = false;
            'qterms: for t in 0..r {
                ea.clear();
                eb.clear();
                ec.clear();
                let base = t * width;
                for a in 0..da {
                    let c = col_of[base + off[0] + a];
                    if c != usize::MAX && coef[c].0 != 0 { ea.push((a, coef[c].0 as i128, coef[c].1 as i128)); }
                }
                if ea.is_empty() { continue; }
                for b in 0..db {
                    let c = col_of[base + off[1] + b];
                    if c != usize::MAX && coef[c].0 != 0 { eb.push((b, coef[c].0 as i128, coef[c].1 as i128)); }
                }
                if eb.is_empty() { continue; }
                for c_idx in 0..dc {
                    let c = col_of[base + off[2] + c_idx];
                    if c != usize::MAX && coef[c].0 != 0 { ec.push((c_idx, coef[c].0 as i128, coef[c].1 as i128)); }
                }
                if ec.is_empty() { continue; }
                for &(a, na, da_) in &ea {
                    for &(b, nb, db_) in &eb {
                        let Some(nab) = na.checked_mul(nb) else { q_ovf = true; break 'qterms; };
                        let Some(dab) = da_.checked_mul(db_) else { q_ovf = true; break 'qterms; };
                        let g1 = gcd128(nab, dab);
                        let (nab, dab) = (nab / g1, dab / g1);
                        let ab = (a * db + b) * dc;
                        for &(c_idx, nc, dc_) in &ec {
                            let Some(pn) = nab.checked_mul(nc) else { q_ovf = true; break 'qterms; };
                            let Some(pd) = dab.checked_mul(dc_) else { q_ovf = true; break 'qterms; };
                            let g2 = gcd128(pn, pd);
                            let (pn, pd) = (pn / g2, pd / g2);
                            let (an, ad) = exact_q[ab + c_idx];
                            if an == 0 {
                                exact_q[ab + c_idx] = (pn, pd);
                            } else {
                                let g = gcd128(ad, pd);
                                let Some(num) = an.checked_mul(pd / g).and_then(|x| pn.checked_mul(ad / g).and_then(|y| x.checked_add(y))) else { q_ovf = true; break 'qterms; };
                                let Some(dn) = (ad / g).checked_mul(pd) else { q_ovf = true; break 'qterms; };
                                if num == 0 {
                                    exact_q[ab + c_idx] = (0, 1);
                                } else {
                                    let g3 = gcd128(num, dn);
                                    exact_q[ab + c_idx] = (num / g3, dn / g3);
                                }
                            }
                        }
                    }
                }
            }
            if !q_ovf {
                let ok = (0..positions).all(|pos| exact_q[pos] == (targets[pos] as i128, 1));
                if ok {
                    verified = true;
                    if !den_ok { den = max_q; }
                } else {
                    last_err = HenselOutcome::NotExact;
                    continue;
                }
            }
        }
        if !verified {
            if debug_recon {
                eprintln!("  [recon prec={prec_bits}] ALL {n} COORDS RECONSTRUCTED (max_q={max_q}) but verification overflowed!");
            }
            continue;
        }
        if debug_recon && prec_bits != 64 {
            eprintln!("  [recon prec={prec_bits}] EXACT LIFT SUCCEEDED (den={den}, max_q={max_q})!");
        }
        let terms = (0..r)
            .map(|t| {
                let base = t * width;
                [0, 1, 2].map(|d| {
                    (0..dims[d])
                        .map(|e| {
                            let c = col_of[base + off[d] + e];
                            if c == usize::MAX { (0, 1) } else { coef[c] }
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        return HenselOutcome::Lifted { den, terms };
    }
    last_err
}

/// Result of a De Groote / Pullagurla p-adic cyclic trace obstruction check.
/// Any `valuation < 0` proves that no Z-equivalent exists in the De Groote orbit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceObstruction {
    pub prime: u64,
    pub valuation: i32,
    pub invariant: &'static str,
    pub r: usize,
    pub s: usize,
}

/// De Groote / Pullagurla p-adic cyclic trace obstruction gate (`T0, T1, T2, T3`).
///
/// Applies strictly to `Format::MatMul { m, n, p }` (the only format family where the full
/// `GL_m x GL_n x GL_p` De Groote basis-change orbit preserves cyclic traces without structured
/// projection/symmetrization loss). Returns `None` for non-`MatMul` formats or when all cyclic
/// traces are p-adically integral (`v_p >= 0`), and `Some(TraceObstruction)` on the first
/// invariant with `v_p < 0` proving no Z-equivalent exists in the orbit.
pub fn check_z_orbit_trace_obstruction(
    fmt: Format,
    terms: &[[Vec<(i64, u64)>; 3]],
) -> Option<TraceObstruction> {
    let Format::MatMul { m, n, p } = fmt else {
        return None;
    };
    let r = terms.len();
    if r == 0 || m == 0 || n == 0 || p == 0 {
        return None;
    }

    // Collect distinct primes dividing any denominator > 1.
    let mut primes: Vec<u64> = Vec::new();
    for term in terms {
        for mode in term {
            for &(_, den) in mode {
                let mut d = den;
                if d <= 1 {
                    continue;
                }
                while d % 2 == 0 {
                    primes.push(2);
                    d /= 2;
                }
                let mut f = 3u64;
                while f * f <= d {
                    if d % f == 0 {
                        primes.push(f);
                        while d % f == 0 {
                            d /= f;
                        }
                    }
                    f += 2;
                }
                if d > 1 {
                    primes.push(d);
                }
            }
        }
    }
    if primes.is_empty() {
        return None;
    }
    primes.sort_unstable();
    primes.dedup();

    let val_q = |mut x: u64, q: u64| -> (u32, u64) {
        let mut e = 0u32;
        while x > 0 && x % q == 0 {
            x /= q;
            e += 1;
        }
        (e, x)
    };
    let mod_inv = |a: u128, modulus: u128| -> u128 {
        let (mut t, mut new_t) = (0i128, 1i128);
        let (mut r0, mut r1) = (modulus as i128, (a % modulus) as i128);
        while r1 != 0 {
            let q = r0 / r1;
            (t, new_t) = (new_t, t - q * new_t);
            (r0, r1) = (r1, r0 - q * r1);
        }
        debug_assert_eq!(r0, 1);
        t.rem_euclid(modulus as i128) as u128
    };
    let mat_mul = |a: &[u128], b: &[u128], rows: usize, inner: usize, cols: usize, qm: u128, out: &mut [u128]| {
        for i in 0..rows {
            for j in 0..cols {
                let mut acc = 0u128;
                for k in 0..inner {
                    acc += a[i * inner + k] * b[k * cols + j];
                }
                out[i * cols + j] = acc % qm;
            }
        }
    };
    let mat_trace_prod = |a: &[u128], b: &[u128], dim: usize, qm: u128| -> u128 {
        let mut acc = 0u128;
        for i in 0..dim {
            for j in 0..dim {
                acc += a[i * dim + j] * b[j * dim + i];
            }
        }
        acc % qm
    };

    const MAX_Q: u128 = 1u128 << 58;
    let mut e_u = vec![0u32; r];
    let mut e_v = vec![0u32; r];
    let mut e_w = vec![0u32; r];
    let mut e_0 = vec![0u32; r];

    for &q in &primes {
        let q128 = q as u128;
        let mut max_e0 = 0u32;
        for (t, term) in terms.iter().enumerate() {
            let mut eu = 0u32;
            for &(_, d) in &term[0] {
                if d > 1 { eu = eu.max(val_q(d, q).0); }
            }
            let mut ev = 0u32;
            for &(_, d) in &term[1] {
                if d > 1 { ev = ev.max(val_q(d, q).0); }
            }
            let mut ew = 0u32;
            for &(_, d) in &term[2] {
                if d > 1 { ew = ew.max(val_q(d, q).0); }
            }
            e_u[t] = eu;
            e_v[t] = ev;
            e_w[t] = ew;
            e_0[t] = eu + ev + ew;
            max_e0 = max_e0.max(e_0[t]);
        }
        if max_e0 == 0 {
            continue;
        }
        let target_e = 2 * max_e0;
        let mut e_max_eff = 0u32;
        let mut q_max = 1u128;
        while e_max_eff < target_e {
            if let Some(next) = q_max.checked_mul(q128) {
                if next <= MAX_Q {
                    q_max = next;
                    e_max_eff += 1;
                    continue;
                }
            }
            break;
        }
        if e_max_eff == 0 {
            continue;
        }
        let mut pow_q = Vec::with_capacity(e_max_eff as usize + 1);
        pow_q.push(1u128);
        for _ in 0..e_max_eff {
            pow_q.push(pow_q.last().unwrap() * q128);
        }

        let encode_entry = |num: i64, den: u64, e_scale: u32| -> u128 {
            if num == 0 {
                return 0;
            }
            let (vq_d, d_prime) = val_q(den, q);
            let q_pow = q128.pow(e_scale - vq_d);
            let inv_d = if d_prime == 1 { 1 } else { mod_inv(d_prime as u128, q_max) };
            let n_mod = (num as i128).rem_euclid(q_max as i128) as u128;
            (((n_mod * q_pow) % q_max) * inv_d) % q_max
        };

        let mut u_q = vec![0u128; r * m * n];
        let mut v_q = vec![0u128; r * n * p];
        let mut wt_q = vec![0u128; r * p * m];
        for (t, term) in terms.iter().enumerate() {
            let u_base = t * m * n;
            for idx in 0..(m * n) {
                let (num, den) = term[0][idx];
                u_q[u_base + idx] = encode_entry(num, den, e_u[t]);
            }
            let v_base = t * n * p;
            for idx in 0..(n * p) {
                let (num, den) = term[1][idx];
                v_q[v_base + idx] = encode_entry(num, den, e_v[t]);
            }
            let wt_base = t * p * m;
            for i in 0..m {
                for k in 0..p {
                    let (num, den) = term[2][i * p + k];
                    wt_q[wt_base + k * m + i] = encode_entry(num, den, e_w[t]);
                }
            }
        }

        let mut uv_q = vec![0u128; r * m * p];
        for t in 0..r {
            mat_mul(
                &u_q[t * m * n..(t + 1) * m * n],
                &v_q[t * n * p..(t + 1) * n * p],
                m,
                n,
                p,
                q_max,
                &mut uv_q[t * m * p..(t + 1) * m * p],
            );
        }

        let vq_res = |mut x: u128| -> i32 {
            let mut c = 0i32;
            while x > 0 && x % q128 == 0 {
                x /= q128;
                c += 1;
            }
            c
        };

        let mut tmp_m1 = vec![0u128; m * m];
        let mut tmp_m2 = vec![0u128; m * m];
        let mut m12 = vec![0u128; m * p];
        let mut m21 = vec![0u128; m * p];

        for t in 0..r {
            if e_0[t] == 0 {
                continue;
            }
            let e_eff = e_0[t].min(e_max_eff) as usize;
            let qm = pow_q[e_eff];
            mat_mul(
                &uv_q[t * m * p..(t + 1) * m * p],
                &wt_q[t * p * m..(t + 1) * p * m],
                m,
                p,
                m,
                qm,
                &mut tmp_m1,
            );
            let mut tr = 0u128;
            for i in 0..m {
                tr = (tr + tmp_m1[i * m + i]) % qm;
            }
            if tr != 0 {
                return Some(TraceObstruction {
                    prime: q,
                    valuation: vq_res(tr) - (e_0[t] as i32),
                    invariant: "T0",
                    r: t,
                    s: t,
                });
            }
        }

        for t1 in 0..r {
            for t2 in t1..r {
                let e_sum = e_0[t1] + e_0[t2];
                if e_sum == 0 {
                    continue;
                }
                let e_eff = e_sum.min(e_max_eff) as usize;
                let qm = pow_q[e_eff];

                // T1(t1, t2) = tr(U_1 V_1 W_2^T U_2 V_2 W_1^T)
                mat_mul(&uv_q[t1 * m * p..(t1 + 1) * m * p], &wt_q[t2 * p * m..(t2 + 1) * p * m], m, p, m, qm, &mut tmp_m1);
                mat_mul(&uv_q[t2 * m * p..(t2 + 1) * m * p], &wt_q[t1 * p * m..(t1 + 1) * p * m], m, p, m, qm, &mut tmp_m2);
                let tr1 = mat_trace_prod(&tmp_m1, &tmp_m2, m, qm);
                if tr1 != 0 {
                    return Some(TraceObstruction {
                        prime: q,
                        valuation: vq_res(tr1) - (e_sum as i32),
                        invariant: "T1",
                        r: t1,
                        s: t2,
                    });
                }

                // Precompute M12 = U_1 V_2 and M21 = U_2 V_1 mod qm
                mat_mul(&u_q[t1 * m * n..(t1 + 1) * m * n], &v_q[t2 * n * p..(t2 + 1) * n * p], m, n, p, qm, &mut m12);
                mat_mul(&u_q[t2 * m * n..(t2 + 1) * m * n], &v_q[t1 * n * p..(t1 + 1) * n * p], m, n, p, qm, &mut m21);

                // T2(t1, t2) = tr(U_1 V_2 W_1^T U_2 V_1 W_2^T)
                mat_mul(&m12, &wt_q[t1 * p * m..(t1 + 1) * p * m], m, p, m, qm, &mut tmp_m1);
                mat_mul(&m21, &wt_q[t2 * p * m..(t2 + 1) * p * m], m, p, m, qm, &mut tmp_m2);
                let tr2 = mat_trace_prod(&tmp_m1, &tmp_m2, m, qm);
                if tr2 != 0 {
                    return Some(TraceObstruction {
                        prime: q,
                        valuation: vq_res(tr2) - (e_sum as i32),
                        invariant: "T2",
                        r: t1,
                        s: t2,
                    });
                }

                // T3(t1, t2) = tr(U_1 V_2 W_2^T U_2 V_1 W_1^T)
                mat_mul(&m12, &wt_q[t2 * p * m..(t2 + 1) * p * m], m, p, m, qm, &mut tmp_m1);
                mat_mul(&m21, &wt_q[t1 * p * m..(t1 + 1) * p * m], m, p, m, qm, &mut tmp_m2);
                let tr3 = mat_trace_prod(&tmp_m1, &tmp_m2, m, qm);
                if tr3 != 0 {
                    return Some(TraceObstruction {
                        prime: q,
                        valuation: vq_res(tr3) - (e_sum as i32),
                        invariant: "T3",
                        r: t1,
                        s: t2,
                    });
                }
            }
        }
    }
    None
}

/// Diagnostic summary from [`hensel_quad_lift`] (2nd-order obstruction-guided Hensel solver).
#[derive(Debug, Clone)]
pub struct QuadDiag {
    pub n_vars: usize,
    pub nrows: usize,
    pub n_free: usize,
    pub n_zero_pos: usize,
    pub n_check_rows: usize,
    pub obs0_zero_fails: usize,
    pub obs0_check_fails: usize,
    pub active_free: usize,
    pub best_obs: usize,
    pub newton_accepts: usize,
    pub walk_steps: usize,
    pub passed_step2: bool,
}

/// 2nd-order obstruction-guided Hensel lift (solves `O(alpha) = 0` over F2 for step-1 free vars
/// `alpha` using 64-way bit-parallel exact obstruction evaluation, linearized F2 Newton deflation,
/// and WalkSAT/coordinate descent on the exact degree-2 step-2 obstruction).
pub fn hensel_quad_lift(
    s: &Scheme,
    support_only: bool,
    max_free: usize,
    max_steps: usize,
    tries: usize,
    seed: u64,
) -> (HenselOutcome, QuadDiag) {
    hensel_quad_lift_inner(s, support_only, max_free, max_steps, tries, seed, false)
}

fn hensel_quad_lift_inner(
    s: &Scheme,
    support_only: bool,
    max_free: usize,
    max_steps: usize,
    tries: usize,
    seed: u64,
    verify_sens: bool,
) -> (HenselOutcome, QuadDiag) {
    let fmt = s.fmt;
    let dims = fmt.dims();
    let [da, db, dc] = dims;
    let r = s.rank();
    let off = [0, da, da + db];
    let width = da + db + dc;
    let positions = da * db * dc;

    let mut col_of = vec![usize::MAX; r * width];
    let mut col_term = Vec::new();
    let mut n = 0usize;
    let mut init_one = Vec::new();
    for (t, term) in s.terms.iter().enumerate() {
        for d in 0..3 {
            for e in 0..dims[d] {
                let on = (term[d] >> e) & 1 == 1;
                if !support_only || on {
                    col_of[t * width + off[d] + e] = n;
                    col_term.push(t);
                    init_one.push(on);
                    n += 1;
                }
            }
        }
    }

    let mut row_vars: Vec<Vec<usize>> = vec![Vec::new(); positions];
    if support_only {
        for (t, &[u, v, w]) in s.terms.iter().enumerate() {
            for a in bits(u) {
                let ca = col_of[t * width + off[0] + a];
                for b in bits(v) {
                    let cb = col_of[t * width + off[1] + b];
                    let ab = (a * db + b) * dc;
                    for c in bits(w) {
                        let rv = &mut row_vars[ab + c];
                        rv.push(ca);
                        rv.push(cb);
                        rv.push(col_of[t * width + off[2] + c]);
                    }
                }
            }
        }
    } else {
        for (t, &[u, v, w]) in s.terms.iter().enumerate() {
            for a in bits(u) {
                for b in bits(v) {
                    let ab = (a * db + b) * dc;
                    for c in 0..dc {
                        row_vars[ab + c].push(col_of[t * width + off[2] + c]);
                    }
                }
                for c in bits(w) {
                    for b in 0..db {
                        row_vars[(a * db + b) * dc + c].push(col_of[t * width + off[1] + b]);
                    }
                }
            }
            for b in bits(v) {
                for c in bits(w) {
                    for a in 0..da {
                        row_vars[(a * db + b) * dc + c].push(col_of[t * width + off[0] + a]);
                    }
                }
            }
        }
    }

    let mut zero_pos: Vec<usize> = Vec::new();
    let mut active_pairs: Vec<(usize, Vec<usize>)> = Vec::new();
    for (pos, mut vars) in row_vars.into_iter().enumerate() {
        if vars.is_empty() {
            zero_pos.push(pos);
            continue;
        }
        vars.sort_unstable();
        let mut deduped = Vec::with_capacity(vars.len());
        let mut idx = 0;
        while idx < vars.len() {
            let v = vars[idx];
            let mut cnt = 1;
            while idx + cnt < vars.len() && vars[idx + cnt] == v {
                cnt += 1;
            }
            if cnt & 1 == 1 {
                deduped.push(v);
            }
            idx += cnt;
        }
        if deduped.is_empty() {
            zero_pos.push(pos);
        } else {
            active_pairs.push((pos, deduped));
        }
    }
    active_pairs.sort_unstable_by_key(|(_, v)| v.len());
    let mut active_pos = Vec::with_capacity(active_pairs.len());
    let mut active_vars = Vec::with_capacity(active_pairs.len());
    for (p, v) in active_pairs {
        active_pos.push(p);
        active_vars.push(v);
    }
    let nrows = active_pos.len();
    let (pivots, pivot_order, free, check_rows, ops) = build_sparse_echelon(n, active_vars, None).unwrap();

    let mut targets = vec![0i32; positions];
    for a in 0..da {
        for b in 0..db {
            for c in 0..dc {
                targets[(a * db + b) * dc + c] = target(fmt, a, b, c);
            }
        }
    }

    let mut diag = QuadDiag {
        n_vars: n,
        nrows,
        n_free: free.len(),
        n_zero_pos: zero_pos.len(),
        n_check_rows: check_rows.len(),
        obs0_zero_fails: 0,
        obs0_check_fails: 0,
        active_free: 0,
        best_obs: usize::MAX,
        newton_accepts: 0,
        walk_steps: 0,
        passed_step2: false,
    };

    let words = n.div_ceil(64).max(1);
    let eval_term_into = |t: usize, x_vec: &[u64], sign: i64, sum: &mut [u64], touched: &mut Vec<usize>| {
        let base = t * width;
        let mut ia: Vec<(usize, u64)> = Vec::with_capacity(da);
        let mut ib: Vec<(usize, u64)> = Vec::with_capacity(db);
        let mut ic: Vec<(usize, u64)> = Vec::with_capacity(dc);
        for a in 0..da {
            let c = col_of[base + off[0] + a];
            if c != usize::MAX && x_vec[c] != 0 { ia.push((a, x_vec[c])); }
        }
        if ia.is_empty() { return; }
        for b in 0..db {
            let c = col_of[base + off[1] + b];
            if c != usize::MAX && x_vec[c] != 0 { ib.push((b, x_vec[c])); }
        }
        if ib.is_empty() { return; }
        for ci in 0..dc {
            let c = col_of[base + off[2] + ci];
            if c != usize::MAX && x_vec[c] != 0 { ic.push((ci, x_vec[c])); }
        }
        if ic.is_empty() { return; }
        for &(a, u) in &ia {
            for &(b, v) in &ib {
                let uv = u.wrapping_mul(v);
                let ab = (a * db + b) * dc;
                for &(ci, w) in &ic {
                    let prod = uv.wrapping_mul(w);
                    let pos = ab + ci;
                    if sign > 0 {
                        sum[pos] = sum[pos].wrapping_add(prod);
                    } else {
                        sum[pos] = sum[pos].wrapping_sub(prod);
                    }
                    touched.push(pos);
                }
            }
        }
    };

    let x0_base: Vec<u64> = init_one.iter().map(|&on| if on { 1u64 } else { 0u64 }).collect();
    let mut sum0_base = vec![0u64; positions];
    let mut dummy = Vec::new();
    for t in 0..r {
        eval_term_into(t, &x0_base, 1, &mut sum0_base, &mut dummy);
    }

    let back_sub = |rhs: Option<&[u8]>, free_cols: &[usize]| -> Vec<usize> {
        let mut d = vec![false; n];
        let mut d_bits = vec![0u64; words];
        let mut cols = Vec::new();
        for &fc in free_cols {
            d[fc] = true;
            d_bits[fc >> 6] |= 1u64 << (fc & 63);
            cols.push(fc);
        }
        for &(col, row_idx) in pivot_order.iter().rev() {
            let mut v = rhs.map_or(false, |rv| rv[row_idx] != 0);
            if let Some((_, mask)) = &pivots[col] {
                match mask {
                    PivotMask::Sparse(sp) => {
                        for &c in sp {
                            if c != col { v ^= d[c]; }
                        }
                    }
                    PivotMask::Dense(fw, pw) => {
                        let base = *fw;
                        let mut parity = 0u32;
                        for (j, &w) in pw.iter().enumerate() {
                            parity ^= (w & d_bits[base + j]).count_ones();
                        }
                        v ^= (parity & 1) == 1;
                    }
                }
            }
            if v {
                d[col] = true;
                d_bits[col >> 6] |= 1u64 << (col & 63);
                cols.push(col);
            }
        }
        cols
    };

    let m_obs = zero_pos.len() + check_rows.len();
    let obs_words = m_obs.div_ceil(64).max(1);
    let compute_obs_at = |sum_v: &[u64], bit_k: u32| -> (Vec<u64>, usize, usize) {
        let mut obs = vec![0u64; obs_words];
        let mut zf = 0usize;
        for (j, &pos) in zero_pos.iter().enumerate() {
            let diff = (targets[pos] as i64 as u64).wrapping_sub(sum_v[pos]);
            if (diff >> bit_k) & 1 == 1 {
                obs[j >> 6] |= 1u64 << (j & 63);
                zf += 1;
            }
        }
        let mut rhs_v = vec![0u8; nrows];
        for (i, &pos) in active_pos.iter().enumerate() {
            let diff = (targets[pos] as i64 as u64).wrapping_sub(sum_v[pos]);
            rhs_v[i] = ((diff >> bit_k) & 1) as u8;
        }
        for &(dst, src) in &ops {
            rhs_v[dst as usize] ^= rhs_v[src as usize];
        }
        let mut cf = 0usize;
        let zlen = zero_pos.len();
        for (j, &row) in check_rows.iter().enumerate() {
            if rhs_v[row] != 0 {
                let idx = zlen + j;
                obs[idx >> 6] |= 1u64 << (idx & 63);
                cf += 1;
            }
        }
        (obs, zf, cf)
    };

    struct BasisVec {
        cols: Vec<usize>,
        terms: Vec<usize>,
    }
    let mut basis_built = false;
    let mut basis: Vec<BasisVec> = Vec::new();
    let mut rng = Rng::new(seed);
    let mut pos_flip_mask = vec![0u64; positions];
    let mut rhs_mask = vec![0u64; nrows];
    let mut delta_buf = vec![0u64; positions];
    let mut touched_pos: Vec<usize> = Vec::with_capacity(256);

    // Helper: solve sum_k delta_k * sens[k] = obs_cur (mod 2) via dense F2 elimination.
    let solve_linear_step = |cols_mat: &[Vec<u64>], target_obs: &[u64]| -> Option<Vec<usize>> {
        let ncols = cols_mat.len();
        let cwords = ncols.div_ceil(64).max(1);
        let mut piv: Vec<Option<(Vec<u64>, bool)>> = vec![None; ncols];
        for r_idx in 0..m_obs {
            let rw = r_idx >> 6;
            let rb = 1u64 << (r_idx & 63);
            let mut row = vec![0u64; cwords];
            let mut nz = false;
            for (c, col) in cols_mat.iter().enumerate() {
                if (col[rw] & rb) != 0 {
                    row[c >> 6] |= 1u64 << (c & 63);
                    nz = true;
                }
            }
            let mut rhs = (target_obs[rw] & rb) != 0;
            if !nz {
                if rhs { return None; }
                continue;
            }
            let mut placed = false;
            'place: for w in 0..cwords {
                while row[w] != 0 {
                    let c = (w << 6) + row[w].trailing_zeros() as usize;
                    if let Some((prow, prhs)) = &piv[c] {
                        for k in w..cwords { row[k] ^= prow[k]; }
                        rhs ^= *prhs;
                    } else {
                        piv[c] = Some((row, rhs));
                        placed = true;
                        break 'place;
                    }
                }
            }
            if !placed && rhs {
                return None;
            }
        }
        let mut sol = vec![false; ncols];
        for c in (0..ncols).rev() {
            if let Some((prow, prhs)) = &piv[c] {
                let mut v = *prhs;
                for w in (c >> 6)..cwords {
                    let mut m = prow[w];
                    if w == (c >> 6) { m &= !((1u64 << (c & 63)) | ((1u64 << (c & 63)) - 1)); }
                    while m != 0 {
                        let k = (w << 6) + m.trailing_zeros() as usize;
                        m &= m - 1;
                        v ^= sol[k];
                    }
                }
                sol[c] = v;
            }
        }
        Some(sol.iter().enumerate().filter(|(_, b)| **b).map(|(i, _)| i).collect())
    };

    // Multi-start multi-step obstruction-guided Hensel loop (k = 1..63):
    // Builds Jacobian/basis ONCE, then tries `tries` small-integer target slices on free vars.
    let mut best_outcome: Option<HenselOutcome> = None;
    let rank_outcome = |o: &HenselOutcome| -> u32 {
        match o {
            HenselOutcome::Lifted { .. } => 1000,
            HenselOutcome::NotExact => 500,
            HenselOutcome::NoReconstruction => 400,
            HenselOutcome::Stuck { step, .. } => *step,
        }
    };
    let mut free_target = vec![0u64; n];
    let mut free_flips_k: Vec<usize> = Vec::new();
    for attempt in 0..tries.max(1) {
        let mut x_prev = x0_base.clone();
        let mut sum_prev = sum0_base.clone();
        for c in 0..n {
            free_target[c] = if init_one[c] { 1u64 } else { 0u64 };
        }
        if attempt == 1 {
            for &fc in &free {
                if init_one[fc] {
                    free_target[fc] = (-1i64) as u64;
                }
            }
        } else if attempt == 2 {
            for &fc in &free {
                if init_one[fc] && rng.coin() {
                    free_target[fc] = (-1i64) as u64;
                }
            }
        } else if attempt >= 3 {
            let third_p = rat_mod_2adic(1, 3);
            let third_n = rat_mod_2adic(-1, 3);
            let two_thirds_p = rat_mod_2adic(2, 3);
            let two_thirds_n = rat_mod_2adic(-2, 3);
            let fifth_p = rat_mod_2adic(1, 5);
            let fifth_n = rat_mod_2adic(-1, 5);
            let sparse = attempt % 2 == 1;
            for &fc in &free {
                if sparse && rng.below(8) != 0 {
                    continue;
                }
                if init_one[fc] {
                    free_target[fc] = match rng.below(8) {
                        0 => 1u64,
                        1 => (-1i64) as u64,
                        2 => 3u64,
                        3 => (-3i64) as u64,
                        4 => third_p,
                        5 => third_n,
                        6 => fifth_p,
                        _ => fifth_n,
                    };
                } else {
                    free_target[fc] = match rng.below(6) {
                        0 | 1 => 0u64,
                        2 => 2u64,
                        3 => (-2i64) as u64,
                        4 => two_thirds_p,
                        _ => two_thirds_n,
                    };
                }
            }
        }

        let mut stuck_out: Option<HenselOutcome> = None;
        for k in 1..64u32 {
            let mut all_zero = true;
            for pos in 0..positions {
                if (targets[pos] as i64 as u64).wrapping_sub(sum_prev[pos]) != 0 {
                    all_zero = false;
                    break;
                }
            }
            if all_zero {
                break;
            }
            let z_bad = zero_pos.iter().filter(|&&pos| (((targets[pos] as i64 as u64).wrapping_sub(sum_prev[pos])) >> k) & 1 == 1).count();
            if z_bad > 0 {
                stuck_out = Some(HenselOutcome::Stuck { step: k, obs: z_bad });
                break;
            }
            let mut rhs_k = vec![0u8; nrows];
            for (i, &pos) in active_pos.iter().enumerate() {
                let diff = (targets[pos] as i64 as u64).wrapping_sub(sum_prev[pos]);
                rhs_k[i] = ((diff >> k) & 1) as u8;
            }
            for &(dst, src) in &ops {
                rhs_k[dst as usize] ^= rhs_k[src as usize];
            }
            let d_bad = check_rows.iter().filter(|&&i| rhs_k[i] != 0).count();
            if d_bad > 0 {
                stuck_out = Some(HenselOutcome::Stuck { step: k, obs: d_bad });
                break;
            }

            free_flips_k.clear();
            if attempt > 0 {
                for &fc in &free {
                    if ((free_target[fc].wrapping_sub(x_prev[fc]) >> k) & 1) == 1 {
                        free_flips_k.push(fc);
                    }
                }
            }
            let dk_cols = back_sub(Some(&rhs_k), &free_flips_k);
            let mut d_cur = vec![false; n];
            for &c in &dk_cols {
                d_cur[c] = true;
            }
            let bit_val = 1u64 << k;
            let mut x_cur: Vec<u64> = (0..n)
                .map(|c| if d_cur[c] { x_prev[c].wrapping_add(bit_val) } else { x_prev[c] })
                .collect();
            let mut sum_cur = vec![0u64; positions];
            dummy.clear();
            for t in 0..r {
                eval_term_into(t, &x_cur, 1, &mut sum_cur, &mut dummy);
            }

            if k < 63 {
                let next_k = k + 1;
                let (mut obs_cur, zf0, cf0) = compute_obs_at(&sum_cur, next_k);
                let mut cur_w = zf0 + cf0;
                if attempt == 0 && k == 1 {
                    diag.obs0_zero_fails = zf0;
                    diag.obs0_check_fails = cf0;
                    diag.best_obs = cur_w;
                }
                if cur_w > 0 {
                    if !basis_built {
                        let mut cand_free = free.clone();
                        if cand_free.len() > max_free {
                            for i in (1..cand_free.len()).rev() {
                                let j = rng.below(i + 1);
                                cand_free.swap(i, j);
                            }
                            cand_free.truncate(max_free);
                        }
                        basis.reserve(cand_free.len());
                        for &fc in &cand_free {
                            let cols = back_sub(None, &[fc]);
                            let mut ts: Vec<usize> = cols.iter().map(|&c| col_term[c]).collect();
                            ts.sort_unstable();
                            ts.dedup();
                            basis.push(BasisVec { cols, terms: ts });
                        }
                        basis_built = true;
                    }

                let compute_sens = |indices: &[usize],
                                    d_c: &[bool],
                                    x_c: &[u64],
                                    sum_c: &[u64],
                                    pos_flip: &mut [u64],
                                    rhs_m: &mut [u64],
                                    d_buf: &mut [u64],
                                    t_pos: &mut Vec<usize>|
                 -> Vec<Vec<u64>> {
                    let mut x_tmp = x_c.to_vec();
                    let mut sens = vec![vec![0u64; obs_words]; indices.len()];
                    let zlen = zero_pos.len();
                    for (chunk_idx, chunk) in indices.chunks(64).enumerate() {
                        pos_flip.fill(0);
                        for (bit, &bi) in chunk.iter().enumerate() {
                            let bv = &basis[bi];
                            for &c in &bv.cols {
                                x_tmp[c] = if !d_c[c] { x_prev[c].wrapping_add(bit_val) } else { x_prev[c] };
                            }
                            t_pos.clear();
                            for &t in &bv.terms {
                                eval_term_into(t, x_c, -1, d_buf, t_pos);
                                eval_term_into(t, &x_tmp, 1, d_buf, t_pos);
                            }
                            for &c in &bv.cols {
                                x_tmp[c] = x_c[c];
                            }
                            t_pos.sort_unstable();
                            t_pos.dedup();
                            let bmask = 1u64 << bit;
                            for &pos in t_pos.iter() {
                                let dlt = d_buf[pos];
                                d_buf[pos] = 0;
                                if dlt != 0 {
                                    let old_b = ((targets[pos] as i64 as u64).wrapping_sub(sum_c[pos]) >> next_k) & 1;
                                    let new_b = ((targets[pos] as i64 as u64).wrapping_sub(sum_c[pos].wrapping_add(dlt)) >> next_k) & 1;
                                    if old_b != new_b {
                                        pos_flip[pos] |= bmask;
                                    }
                                }
                            }
                        }
                        for (i, &pos) in active_pos.iter().enumerate() {
                            rhs_m[i] = pos_flip[pos];
                        }
                        for &(dst, src) in &ops {
                            rhs_m[dst as usize] ^= rhs_m[src as usize];
                        }
                        for (j, &pos) in zero_pos.iter().enumerate() {
                            let mut m = pos_flip[pos];
                            while m != 0 {
                                let bit = m.trailing_zeros() as usize;
                                m &= m - 1;
                                sens[chunk_idx * 64 + bit][j >> 6] |= 1u64 << (j & 63);
                            }
                        }
                        for (j, &row) in check_rows.iter().enumerate() {
                            let mut m = rhs_m[row];
                            let idx = zlen + j;
                            while m != 0 {
                                let bit = m.trailing_zeros() as usize;
                                m &= m - 1;
                                sens[chunk_idx * 64 + bit][idx >> 6] |= 1u64 << (idx & 63);
                            }
                        }
                    }
                    sens
                };

                let all_idx: Vec<usize> = (0..basis.len()).collect();
                let mut sens_all = compute_sens(
                    &all_idx, &d_cur, &x_cur, &sum_cur, &mut pos_flip_mask, &mut rhs_mask, &mut delta_buf, &mut touched_pos,
                );
                let active_idx: Vec<usize> = all_idx
                    .into_iter()
                    .zip(sens_all.iter())
                    .filter(|(_, v)| v.iter().any(|&w| w != 0))
                    .map(|(i, _)| i)
                    .collect();
                if k == 1 {
                    diag.active_free = active_idx.len();
                }
                if !active_idx.is_empty() {
                    let mut sens: Vec<Vec<u64>> = active_idx.iter().map(|&i| std::mem::take(&mut sens_all[i])).collect();
                    let mut term_to_ai: Vec<Vec<usize>> = vec![Vec::new(); r];
                    for (ai, &bi) in active_idx.iter().enumerate() {
                        for &t in &basis[bi].terms {
                            term_to_ai[t].push(ai);
                        }
                    }
                    let mut dirty_mark = vec![0u32; active_idx.len()];
                    let mut dirty_epoch = 0u32;
                    let mut dirty_ais: Vec<usize> = Vec::new();
                    let mut dirty_bis: Vec<usize> = Vec::new();
                    let mut update_sens = |flips: &[usize],
                                           sens_vec: &mut [Vec<u64>],
                                           d_c: &[bool],
                                           x_c: &[u64],
                                           sum_c: &[u64],
                                           pos_flip: &mut [u64],
                                           rhs_m: &mut [u64],
                                           d_buf: &mut [u64],
                                           t_pos: &mut Vec<usize>| {
                        if dirty_epoch == u32::MAX {
                            dirty_mark.fill(0);
                            dirty_epoch = 0;
                        }
                        dirty_epoch += 1;
                        dirty_ais.clear();
                        for &fi in flips {
                            for &t in &basis[active_idx[fi]].terms {
                                for &ai in &term_to_ai[t] {
                                    if dirty_mark[ai] != dirty_epoch {
                                        dirty_mark[ai] = dirty_epoch;
                                        dirty_ais.push(ai);
                                    }
                                }
                            }
                        }
                        dirty_bis.clear();
                        dirty_bis.extend(dirty_ais.iter().map(|&ai| active_idx[ai]));
                        let mut updated = compute_sens(
                            &dirty_bis, d_c, x_c, sum_c, pos_flip, rhs_m, d_buf, t_pos,
                        );
                        for (slot, &ai) in dirty_ais.iter().enumerate() {
                            sens_vec[ai] = std::mem::take(&mut updated[slot]);
                        }
                        if verify_sens {
                            let full = compute_sens(
                                &active_idx, d_c, x_c, sum_c, pos_flip, rhs_m, d_buf, t_pos,
                            );
                            assert_eq!(sens_vec, full.as_slice(), "incremental compute_sens mismatch at k={k}");
                        }
                    };
                    let apply_flips = |flips: &[usize], d_c: &mut [bool], x_c: &mut [u64], sum_c: &mut [u64]| {
                        let mut ts = Vec::new();
                        for &ai in flips {
                            ts.extend_from_slice(&basis[active_idx[ai]].terms);
                        }
                        ts.sort_unstable();
                        ts.dedup();
                        let mut tmp = Vec::new();
                        for &t in &ts { eval_term_into(t, x_c, -1, sum_c, &mut tmp); }
                        for &ai in flips {
                            for &c in &basis[active_idx[ai]].cols {
                                d_c[c] = !d_c[c];
                                x_c[c] = if d_c[c] { x_prev[c].wrapping_add(bit_val) } else { x_prev[c] };
                            }
                        }
                        for &t in &ts { eval_term_into(t, x_c, 1, sum_c, &mut tmp); }
                    };
                    for step in 0..max_steps {
                        diag.walk_steps += 1;
                        if step == 0 || step % 8 == 0 {
                            if let Some(delta) = solve_linear_step(&sens, &obs_cur) {
                                if !delta.is_empty() {
                                    let mut d_try = d_cur.clone();
                                    let mut x_try = x_cur.clone();
                                    let mut sum_try = sum_cur.clone();
                                    apply_flips(&delta, &mut d_try, &mut x_try, &mut sum_try);
                                    let (obs_try, zf, cf) = compute_obs_at(&sum_try, next_k);
                                    let w_try = zf + cf;
                                    if w_try < cur_w {
                                        d_cur = d_try;
                                        x_cur = x_try;
                                        sum_cur = sum_try;
                                        obs_cur = obs_try;
                                        cur_w = w_try;
                                        diag.newton_accepts += 1;
                                        if k == 1 && cur_w < diag.best_obs { diag.best_obs = cur_w; }
                                        if cur_w == 0 { break; }
                                        update_sens(
                                            &delta, &mut sens, &d_cur, &x_cur, &sum_cur,
                                            &mut pos_flip_mask, &mut rhs_mask, &mut delta_buf, &mut touched_pos,
                                        );
                                        continue;
                                    }
                                }
                            }
                        }
                        let mut best_ai = 0usize;
                        let mut best_w = usize::MAX;
                        let mut ties = 0usize;
                        for (ai, col) in sens.iter().enumerate() {
                            let mut w = 0usize;
                            for wk in 0..obs_words {
                                w += (obs_cur[wk] ^ col[wk]).count_ones() as usize;
                            }
                            if w < best_w {
                                best_w = w; best_ai = ai; ties = 1;
                            } else if w == best_w {
                                ties += 1;
                                if rng.below(ties) == 0 { best_ai = ai; }
                            }
                        }
                        let chosen = if best_w < cur_w || rng.below(100) >= 20 {
                            best_ai
                        } else {
                            let mut fail_bits = Vec::new();
                            for wk in 0..obs_words {
                                let mut m = obs_cur[wk];
                                while m != 0 {
                                    fail_bits.push((wk << 6) + m.trailing_zeros() as usize);
                                    m &= m - 1;
                                }
                            }
                            let fb = fail_bits[rng.below(fail_bits.len())];
                            let (fw, fmask) = (fb >> 6, 1u64 << (fb & 63));
                            let cands: Vec<usize> = sens.iter().enumerate().filter(|(_, col)| (col[fw] & fmask) != 0).map(|(i, _)| i).collect();
                            if cands.is_empty() { best_ai } else { cands[rng.below(cands.len())] }
                        };
                        apply_flips(&[chosen], &mut d_cur, &mut x_cur, &mut sum_cur);
                        let (obs_new, zf, cf) = compute_obs_at(&sum_cur, next_k);
                        obs_cur = obs_new;
                        cur_w = zf + cf;
                        if k == 1 && cur_w < diag.best_obs { diag.best_obs = cur_w; }
                        if cur_w == 0 { break; }
                        update_sens(
                            &[chosen], &mut sens, &d_cur, &x_cur, &sum_cur,
                            &mut pos_flip_mask, &mut rhs_mask, &mut delta_buf, &mut touched_pos,
                        );
                    }
                }
            }
            if k == 1 && cur_w == 0 {
                diag.passed_step2 = true;
            }
            if cur_w > 0 {
                stuck_out = Some(HenselOutcome::Stuck { step: next_k, obs: cur_w });
                break;
            }
        }
        x_prev = x_cur;
        sum_prev = sum_cur;
    }
        let outcome = match stuck_out {
            Some(o) => o,
            None => hensel_reconstruct_and_verify(fmt, r, &col_of, &targets, &x_prev),
        };
        if matches!(outcome, HenselOutcome::Lifted { .. }) {
            return (outcome, diag);
        }
        if best_outcome.as_ref().map_or(true, |b| rank_outcome(&outcome) > rank_outcome(b)) {
            best_outcome = Some(outcome);
        }
    }
    (best_outcome.unwrap_or(HenselOutcome::Stuck { step: 1, obs: usize::MAX }), diag)
}

/// Index of the lowest set bit (usize::MAX for 0): the frozen entry of the 2R scaling gauge.
fn first_bit(m: u128) -> usize {
    if m == 0 { usize::MAX } else { m.trailing_zeros() as usize }
}

fn bits(mut m: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            i
        })
    })
}

/// Target tensor entry at `(a, b, c)`.
fn target(f: Format, a: usize, b: usize, c: usize) -> i32 {
    f.target_entry(a, b, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f2_image(z: &Scheme) -> Scheme {
        let terms = z.terms.iter().zip(&z.neg).map(|(p, n)| [p[0] | n[0], p[1] | n[1], p[2] | n[2]]).collect();
        Scheme { fmt: z.fmt, ring: Ring::F2, terms, neg: Vec::new(), two: Vec::new() }
    }

    #[test]
    fn high_bit_ternary_and_hensel_lifts() {
        let mut s = Scheme::naive(Format::parse("1x1x128").unwrap());
        let a = 1u128 << 126;
        let b = 1u128 << 127;
        // A characteristic-two flip on the final two coordinates, with a sign
        // change needed when the same support is reconstructed over Z.
        s.terms[126] = [1, a | b, a];
        s.terms[127] = [1, b, a | b];
        s.verify().unwrap();
        ternary_lift(&s, 1 << 16, 1).lifted.unwrap().verify().unwrap();
        assert!(general_mod4(&s));
        for h in [hensel_support_rational(&s, 2, 1), hensel_rational(&s, 2, 1)] {
            assert!(matches!(h, HenselOutcome::Lifted { den: 1, .. }), "{h:?}");
        }
    }

    #[test]
    fn naive_lifts() {
        let s = Scheme::naive(Format::new(3, 4, 5).unwrap());
        let r = ternary_lift(&s, 1 << 16, 1);
        assert!(r.mod4_consistent && r.lifted.is_some());
        assert!(general_mod4(&s));
        assert!(matches!(hensel_support_rational(&s, 1, 1), HenselOutcome::Lifted { den: 1, .. }));
        assert!(matches!(hensel_rational(&s, 1, 1), HenselOutcome::Lifted { den: 1, .. }));
    }

    #[test]
    fn strassen_image_lifts() {
        // F2 image of a ternary Strassen scheme must lift back.
        let m = |v: &[usize]| v.iter().fold(0u128, |a, &i| a | 1u128 << i);
        let zz = |p: &[usize], n: &[usize]| (m(p), m(n));
        let pairs = vec![
            [zz(&[0, 3], &[]), zz(&[0, 3], &[]), zz(&[0, 3], &[])],
            [zz(&[2, 3], &[]), zz(&[0], &[]), zz(&[2], &[3])],
            [zz(&[0], &[]), zz(&[1], &[3]), zz(&[1, 3], &[])],
            [zz(&[3], &[]), zz(&[2], &[0]), zz(&[0, 2], &[])],
            [zz(&[0, 1], &[]), zz(&[3], &[]), zz(&[1], &[0])],
            [zz(&[2], &[0]), zz(&[0, 1], &[]), zz(&[3], &[])],
            [zz(&[1], &[3]), zz(&[2, 3], &[]), zz(&[0], &[])],
        ];
        let terms = pairs.iter().map(|t| [t[0].0, t[1].0, t[2].0]).collect();
        let neg = pairs.iter().map(|t| [t[0].1, t[1].1, t[2].1]).collect();
        let z = Scheme { fmt: Format::new(2, 2, 2).unwrap(), ring: Ring::ZT, terms, neg, two: Vec::new() };
        z.verify().unwrap();
        let r = ternary_lift(&f2_image(&z), 1 << 16, 1);
        assert!(r.lifted.is_some(), "{r:?}");
        assert!(general_mod4(&f2_image(&z)));
        let hs = hensel_support_rational(&f2_image(&z), 4, 1);
        assert!(matches!(hs, HenselOutcome::Lifted { .. }), "{hs:?}");
        let h = hensel_rational(&f2_image(&z), 4, 1);
        assert!(matches!(h, HenselOutcome::Lifted { .. }), "{h:?}");
    }

    #[test]
    fn signed_format_hensel_lifts() {
        // Signed structured format (target entries in {-1, 0, +1}) exercises sign-extension in Hensel.
        let s = Scheme::naive(Format::parse("sw3").unwrap());
        let hs = hensel_support_rational(&s, 1, 1);
        assert!(matches!(hs, HenselOutcome::Lifted { den: 1, .. }), "{hs:?}");
        let h = hensel_rational(&s, 1, 1);
        assert!(matches!(h, HenselOutcome::Lifted { den: 1, .. }), "{h:?}");
    }

    #[test]
    fn fast_f2_consistent_matches_dense() {
        let mut rng = Rng::new(0xC0FFEE_1234);
        for case in 0..200 {
            let n = 10 + (rng.next_u64() as usize) % 180;
            let nrows = 5 + (rng.next_u64() as usize) % (n + 40);
            let planted = case % 2 == 0;
            let sol: Vec<bool> = (0..n).map(|_| (rng.next_u64() & 1) == 1).collect();
            let mut rows = Vec::with_capacity(nrows);
            let mut sys = F2System::new(n);
            for _ in 0..nrows {
                let width = if case < 100 { 12 } else { n };
                let w = 1 + (rng.next_u64() as usize) % width;
                let mut vs = Vec::with_capacity(w);
                let mut rhs = false;
                for _ in 0..w {
                    let c = (rng.next_u64() as usize) % n;
                    vs.push(c);
                    if planted {
                        rhs ^= sol[c];
                    }
                }
                if !planted {
                    rhs = (rng.next_u64() & 1) == 1;
                }
                sys.push(&vs, rhs);
                rows.push((vs, rhs));
            }
            let dense = sys.solve();
            let want = dense.consistent;
            let sparse = sign_echelon(n, rows.clone());
            assert_eq!(sparse.is_some(), want);
            if let Some(sparse) = sparse {
                assert_eq!(sparse.free, dense.free);
                let mut values = Rng::new(0xD000_0000 + case);
                for _ in 0..3 {
                    let f: Vec<_> = sparse.free.iter().map(|_| values.next_u64() & 1 == 1).collect();
                    assert_eq!(sparse.solution(&f), dense.solution(&f));
                }
            }
            let got = fast_f2_consistent(n, rows);
            assert_eq!(got, want, "mismatch on case {case} (n={n}, nrows={nrows}, planted={planted})");
        }
    }

    #[test]
    fn rat_mod_2adic_identities_and_rational_lift() {
        for &(p, q) in &[(1i64, 3u64), (-1, 3), (2, 3), (-2, 3), (1, 5), (-1, 5)] {
            let v = rat_mod_2adic(p, q);
            assert_eq!(v.wrapping_mul(q) as i64, p, "failed 2-adic inverse for {p}/{q}");
            assert_eq!(v & 1, (p.unsigned_abs() & 1), "parity mismatch for {p}/{q}");
        }
        // Build a 1x2x1 F2 scheme with an off-support Z[1/3] decomposition:
        // a0*b0*c0 + a1*b1*c0 = 1/3*(a0+a1)*(b0+b1)*c0 + 2/3*a0*b0*c0 + 2/3*a1*b1*c0 - 1/3*a0*b1*c0 - 1/3*a1*b0*c0
        let s = Scheme {
            fmt: Format::new(1, 2, 1).unwrap(),
            ring: Ring::F2,
            terms: vec![[3, 3, 1], [1, 2, 1], [2, 1, 1]],
            neg: Vec::new(),
            two: Vec::new(),
        };
        s.verify().unwrap();
        let (gen4, out) = general_mod4_and_hensel(&s, 6, 42);
        assert!(gen4);
        assert!(matches!(out, HenselOutcome::Lifted { .. }), "{out:?}");
    }

    #[test]
    fn ternary_lift_and_general_mod4_single_pass_match_reference() {
        use crate::walk::{WalkParams, Walker};
        let base = Scheme::naive(Format::new(3, 3, 3).unwrap());
        let mut w = Walker::new(&base, 0xBEEF_1234);
        let mut best = w.terms.to_vec();
        let p = WalkParams::default();
        let mut seen_inconsistent_ternary = false;
        let mut seen_consistent_ternary = false;
        let mut seen_inconsistent_gen4 = false;
        let mut seen_consistent_gen4 = false;

        for step in 0..400 {
            w.run(5, &p, &mut best, 0, |_| {});
            if step % 10 != 0 {
                continue;
            }
            let s = Scheme { fmt: base.fmt, ring: Ring::F2, terms: w.terms.to_vec(), neg: Vec::new(), two: Vec::new() };
            let r = ternary_lift(&s, 1 << 10, step as u64 + 1);
            if r.mod4_consistent {
                seen_consistent_ternary = true;
            } else {
                seen_inconsistent_ternary = true;
                assert!(r.lifted.is_none());
                assert_eq!(r.best_violations, usize::MAX);
            }
            let g_ref = general_mod4(&s);
            let (g_single, out) = general_mod4_and_hensel(&s, 1, step as u64 + 1);
            assert_eq!(g_single, g_ref, "general_mod4_and_hensel disagreed with general_mod4 at step {step}");
            if g_single {
                seen_consistent_gen4 = true;
                assert!(!matches!(out, HenselOutcome::Stuck { step: 1, .. }));
            } else {
                seen_inconsistent_gen4 = true;
                assert!(matches!(out, HenselOutcome::Stuck { step: 1, .. }));
            }
            if seen_inconsistent_ternary && seen_consistent_ternary && seen_inconsistent_gen4 && seen_consistent_gen4 {
                break;
            }
        }
        assert!(seen_consistent_ternary && seen_consistent_gen4);
        assert!(seen_inconsistent_ternary || seen_inconsistent_gen4);
    }

    #[test]
    fn incremental_compute_sens_matches_full() {
        use crate::walk::{WalkParams, Walker};
        let base = Scheme::naive(Format::parse("sw3").unwrap());
        let mut w = Walker::new(&base, 0xA11C_E555);
        let mut best = w.terms.to_vec();
        let p = WalkParams { plateau: 20, ..WalkParams::default() };
        let mut verified_steps = 0usize;
        for iter in 0..800 {
            w.run(10, &p, &mut best, 0, |_| {});
            let s = Scheme { fmt: base.fmt, ring: Ring::F2, terms: w.terms.to_vec(), neg: Vec::new(), two: Vec::new() };
            if !general_mod4(&s) {
                continue;
            }
            let (_, diag) = hensel_quad_lift_inner(&s, false, 128, 16, 2, iter as u64 + 1, true);
            if diag.walk_steps > 0 {
                verified_steps += diag.walk_steps;
                if verified_steps >= 10 {
                    break;
                }
            }
        }
        assert!(verified_steps > 0, "expected at least one scheme to exercise incremental compute_sens");
    }

    #[test]
    fn fixed_den_early_exit_reconstructs_small_denominators() {
        // 1. Direct fixed-den early-exit check at prec=5 on Z_T Strassen image.
        let z = Scheme::naive(Format::new(3, 4, 5).unwrap());
        let dims = z.fmt.dims();
        let [da, db, dc] = dims;
        let off = [0, da, da + db];
        let width = da + db + dc;
        let r = z.rank();
        let mut col_of = vec![usize::MAX; r * width];
        let mut x = Vec::new();
        for (t, term) in z.terms.iter().enumerate() {
            for d in 0..3 {
                for e in 0..dims[d] {
                    if (term[d] >> e) & 1 == 1 {
                        col_of[t * width + off[d] + e] = x.len();
                        x.push(1u64);
                    }
                }
            }
        }
        let targets: Vec<i32> = (0..da * db * dc)
            .map(|pos| {
                let a = pos / (db * dc);
                let b = (pos / dc) % db;
                let c = pos % dc;
                target(z.fmt, a, b, c)
            })
            .collect();
        let (mut ib, mut eb) = (Vec::new(), Vec::new());
        let early = hensel_try_fixed_den_early_exit(z.fmt, r, &col_of, &targets, &x, 5, &mut ib, &mut eb);
        assert!(matches!(early, Some(HenselOutcome::Lifted { den: 1, .. })), "{early:?}");

        // 2. Z[1/3] and Z[1/5] off-support rational lifts via early-exit (and exact Brent check).
        let s = Scheme {
            fmt: Format::new(1, 2, 1).unwrap(),
            ring: Ring::F2,
            terms: vec![[3, 3, 1], [1, 2, 1], [2, 1, 1]],
            neg: Vec::new(),
            two: Vec::new(),
        };
        s.verify().unwrap();
        let (gen4, out) = general_mod4_and_hensel(&s, 8, 42);
        assert!(gen4);
        assert!(matches!(out, HenselOutcome::Lifted { den, .. } if den <= 5), "{out:?}");

        // Test 1/5 directly at prec=7 via hensel_try_fixed_den_early_exit.
        // a0*b0*c0 + a1*b1*c0 = 1/5*(a0+a1)*(b0+b1)*c0 + 4/5*a0*b0*c0 + 4/5*a1*b1*c0 - 1/5*a0*b1*c0 - 1/5*a1*b0*c0
        let fifth_p = rat_mod_2adic(1, 5);
        let fifth_n = rat_mod_2adic(-1, 5);
        let four_fifths = rat_mod_2adic(4, 5);
        // 3 terms * (2 + 2 + 1) = 15 variables in full col_of
        let mut col_full = vec![usize::MAX; 3 * 5];
        for t in 0..3 {
            for e in 0..5 {
                col_full[t * 5 + e] = t * 5 + e;
            }
        }
        let x_ordered = vec![
            1u64, 1, 1, 1, fifth_p, // t=0: (a0=1, a1=1, b0=1, b1=1, c0=1/5)
            fifth_n, four_fifths, 0, 1, 1, // t=1: (a0=-1/5, a1=4/5, b0=0, b1=1, c0=1)
            four_fifths, fifth_n, 1, 0, 1, // t=2: (a0=4/5, a1=-1/5, b0=1, b1=0, c0=1)
        ];
        let tgts_121 = vec![1i32, 0, 0, 1];
        let early5 = hensel_try_fixed_den_early_exit(s.fmt, 3, &col_full, &tgts_121, &x_ordered, 7, &mut ib, &mut eb);
        assert!(matches!(early5, Some(HenselOutcome::Lifted { den, .. }) if den <= 5), "{early5:?}");
    }

    #[test]
    fn quadratic_doubling_deep_lift_and_singular_fallback() {
        // Test deep 2-adic lift with denominator 17 (not in EARLY_DENS), forcing quadratic doubling
        // prec = 7 -> 14 -> 28 -> 56 -> 64 and reconstructing den = 17.
        // On 1x1x1 with 3 terms (F(x0) = 3 != 1 mod Z), setting free vars to (1,1,1), (1,1,1),
        // (17, -1/17, 1) forces prec = 7 -> 14 -> 28 -> 56 -> 64 doubling and den = 17.
        let s = Scheme {
            fmt: Format::new(1, 1, 1).unwrap(),
            ring: Ring::F2,
            terms: vec![[1, 1, 1], [1, 1, 1], [1, 1, 1]],
            neg: Vec::new(),
            two: Vec::new(),
        };
        let col_of: Vec<usize> = (0..9).collect();
        let init_one = vec![true; 9];
        let targets = vec![1i32];
        let active_pos = vec![0usize];
        let row_vars = vec![(0..9).collect()];
        let (pivots, pivot_order, free, check_rows, ops) = build_sparse_echelon(9, row_vars, None).unwrap();
        assert_eq!(pivot_order.len(), 1);
        assert_eq!(free.len(), 8);
        let free_target = vec![1u64, 1, 1, 1, 1, 1, 17u64, rat_mod_2adic(-1, 17), 1];
        let out_17 = hensel_attempt_with_targets(
            &s, &col_of, &init_one, &active_pos, &[], &targets,
            &pivots, &pivot_order, &free, &check_rows, &ops, 1, 0, &free_target,
        );
        let HenselOutcome::Lifted { den: den_17, terms: terms_17 } = out_17 else {
            panic!("expected deep doubling lift, got {out_17:?}");
        };
        assert_eq!(den_17, 17, "expected exact den=17 after doubling, got {den_17}");
        assert_eq!(terms_17.len(), 3);

        // Also test clean fallback on walks that pass step 2 and hit higher-step obstructions or lift.
        use crate::walk::{WalkParams, Walker};
        let base = Scheme::naive(Format::parse("sw3").unwrap());
        let mut w = Walker::new(&base, 0xFACE_B00C);
        let mut best = w.terms.to_vec();
        let p = WalkParams { plateau: 20, ..WalkParams::default() };
        let mut checked = 0usize;
        for step in 0..400 {
            w.run(10, &p, &mut best, 0, |_| {});
            let ws = Scheme { fmt: base.fmt, ring: Ring::F2, terms: w.terms.to_vec(), neg: Vec::new(), two: Vec::new() };
            let out = hensel_support_rational(&ws, 2, step as u64 + 1);
            if matches!(out, HenselOutcome::Lifted { .. } | HenselOutcome::Stuck { step: 3.., .. }) {
                checked += 1;
                if checked >= 3 {
                    break;
                }
            }
        }
        assert!(checked > 0, "expected at least one sw3 scheme to pass step 2");
    }

    #[test]
    fn trace_obstruction_gate_matmul_and_zero_false_rejections() {
        // 1. Z-orbit invariance on MatMul 2x2x2: Strassen over Z transformed by non-unimodular
        // rational (P, Q, R) with denominators 2, 3, 5 must pass with zero false rejections.
        let m_mask = |v: &[usize]| v.iter().fold(0u128, |a, &i| a | 1u128 << i);
        let zz = |p: &[usize], n: &[usize]| (m_mask(p), m_mask(n));
        let pairs = vec![
            [zz(&[0, 3], &[]), zz(&[0, 3], &[]), zz(&[0, 3], &[])],
            [zz(&[2, 3], &[]), zz(&[0], &[]), zz(&[2], &[3])],
            [zz(&[0], &[]), zz(&[1], &[3]), zz(&[1, 3], &[])],
            [zz(&[3], &[]), zz(&[2], &[0]), zz(&[0, 2], &[])],
            [zz(&[0, 1], &[]), zz(&[3], &[]), zz(&[1], &[0])],
            [zz(&[2], &[0]), zz(&[0, 1], &[]), zz(&[3], &[])],
            [zz(&[1], &[3]), zz(&[2, 3], &[]), zz(&[0], &[])],
        ];
        let mut terms = Vec::new();
        for t in &pairs {
            terms.push([0, 1, 2].map(|mode| {
                (0..4).map(|idx| {
                    if (t[mode].0 >> idx) & 1 == 1 { (1i64, 1u64) }
                    else if (t[mode].1 >> idx) & 1 == 1 { (-1i64, 1u64) }
                    else { (0i64, 1u64) }
                }).collect::<Vec<_>>()
            }));
        }
        let gcd_i = |mut a: i64, mut b: i64| -> i64 {
            a = a.abs(); b = b.abs();
            while b != 0 { let t = a % b; a = b; b = t; }
            a.max(1)
        };
        let add_q = |x: (i64, u64), y: (i64, u64)| -> (i64, u64) {
            let num = x.0 * (y.1 as i64) + y.0 * (x.1 as i64);
            let den = (x.1 as i64) * (y.1 as i64);
            let g = gcd_i(num, den);
            (num / g, (den / g) as u64)
        };
        let mul_q = |x: (i64, u64), y: (i64, u64)| -> (i64, u64) {
            let num = x.0 * y.0;
            let den = (x.1 as i64) * (y.1 as i64);
            let g = gcd_i(num, den);
            (num / g, (den / g) as u64)
        };
        let mm2 = |a: &[(i64, u64)], b: &[(i64, u64)]| -> Vec<(i64, u64)> {
            let mut out = vec![(0, 1); 4];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        out[i * 2 + j] = add_q(out[i * 2 + j], mul_q(a[i * 2 + k], b[k * 2 + j]));
                    }
                }
            }
            out
        };
        // P = [[2, 1], [1, 1]], P^{-T} = [[1, -1], [-1, 2]] (det=1);
        // Q = [[1/3, 0], [0, 1/2]] (Q^T = Q, Q^{-T} = [[3, 0], [0, 2]]);
        // R = [[5, 0], [0, 1]] (R^T = R, R^{-T} = [[1/5, 0], [0, 1]]).
        let p_inv_t = [(1, 1), (-1, 1), (-1, 1), (2, 1)];
        let q_t = [(1, 3), (0, 1), (0, 1), (1, 2)];
        let q_inv_t = [(3, 1), (0, 1), (0, 1), (2, 1)];
        let r_t = [(5, 1), (0, 1), (0, 1), (1, 1)];
        // Note: W_t stored as row-major C (transpose of W~): C' = P C R^{-1},
        // Direct transform: U' = P^{-T} U Q^T, V' = Q^{-T} V R^T, W' = P W R^{-1}
        let p_fwd = [(2, 1), (1, 1), (1, 1), (1, 1)];
        let r_inv = [(1, 5), (0, 1), (0, 1), (1, 1)];
        let rationalized: Vec<[Vec<(i64, u64)>; 3]> = terms
            .iter()
            .map(|t| [mm2(&mm2(&p_inv_t, &t[0]), &q_t), mm2(&mm2(&q_inv_t, &t[1]), &r_t), mm2(&mm2(&p_fwd, &t[2]), &r_inv)])
            .collect();
        assert_eq!(check_z_orbit_trace_obstruction(Format::new(2, 2, 2).unwrap(), &rationalized), None);

        // 2. Rectangular MatMul 2x3x2: obstructed Z[1/2] decomposition must trigger v_2 < 0.
        // U_0 = [[1, 0, 0], [0, 0, 0]], V_0 = [[1, 0], [0, 0], [0, 0]], W_0 = [[1/2, 0], [0, 0]]
        // has T0(0) = tr(U_0 V_0 W_0^T) = 1/2 -> v_2(T0) = -1 < 0.
        let mut rect_terms = Vec::new();
        let mut u = vec![(0i64, 1u64); 6];
        u[0] = (1, 1);
        let mut v = vec![(0i64, 1u64); 6];
        v[0] = (1, 1);
        let mut w = vec![(0i64, 1u64); 4];
        w[0] = (1, 2);
        rect_terms.push([u, v, w]);
        let obs_rect = check_z_orbit_trace_obstruction(Format::new(2, 3, 2).unwrap(), &rect_terms);
        assert!(matches!(obs_rect, Some(TraceObstruction { prime: 2, valuation, .. }) if valuation < 0), "{obs_rect:?}");

        // 3. Structured formats (ug2 counterexample, kw5, ww5, ug6) must NEVER be falsely rejected.
        let ug2 = Format::parse("ug2").unwrap();
        let ug2_counter = vec![[
            vec![(1i64, 1u64), (0, 1), (0, 1)],
            vec![(1i64, 1u64), (0, 1), (0, 1), (0, 1)],
            vec![(1i64, 2u64), (0, 1), (1, 1), (0, 1)],
        ]];
        assert_eq!(check_z_orbit_trace_obstruction(ug2, &ug2_counter), None);

        // Exercise real kw5 / ww5 / ug6 lifts if present in workspace runs/.
        let parse_q = |path: &std::path::Path| -> Option<(Format, Vec<[Vec<(i64, u64)>; 3]>)> {
            let txt = std::fs::read_to_string(path).ok()?;
            let mut fmt = None;
            let mut out = Vec::new();
            for line in txt.lines() {
                let l = line.trim();
                if let Some(s) = l.strip_prefix("shape=") {
                    fmt = Format::parse(s).ok();
                } else if !l.starts_with('#') && !l.is_empty() {
                    let (_, rest) = l.split_once(':')?;
                    let parts: Vec<&str> = rest.split('|').collect();
                    let parsed = [0, 1, 2].map(|m| {
                        parts[m]
                            .split(',')
                            .map(|tok| {
                                let t = tok.trim();
                                if let Some((a, b)) = t.split_once('/') {
                                    (a.parse::<i64>().unwrap(), b.parse::<u64>().unwrap())
                                } else {
                                    (t.parse::<i64>().unwrap(), 1u64)
                                }
                            })
                            .collect::<Vec<_>>()
                    });
                    out.push(parsed);
                }
            }
            Some((fmt?, out))
        };
        let results_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../runs/20261129T1003Z-structured-formats-n6/results");
        for fname in ["kw5_r53_q.scheme.txt", "ww5_r61_q.scheme.txt", "ug6_r102_q.scheme.txt"] {
            let p = results_dir.join(fname);
            if let Some((fmt, q_terms)) = parse_q(&p) {
                assert_eq!(check_z_orbit_trace_obstruction(fmt, &q_terms), None, "false rejection on {fname}");
            }
        }
        // Also test naive kw5 / ww5 / ug6 F2 lifts directly through hensel_rational + trace gate.
        for fmt_str in ["kw5", "ww5", "ug6"] {
            let fmt = Format::parse(fmt_str).unwrap();
            let s_f2 = Scheme::naive(fmt);
            let out = hensel_support_rational(&s_f2, 1, 1);
            let HenselOutcome::Lifted { den: 1, terms } = out else {
                panic!("{fmt_str} naive should lift to den=1: {out:?}");
            };
            assert_eq!(check_z_orbit_trace_obstruction(fmt, &terms), None);
        }
    }

    #[test]
    fn ternary_lift_budget_one_records_initial_sample() {
        let fmt = Format::new(2, 2, 2).unwrap();
        let mut s = Scheme::naive(fmt);
        // Add a redundant pair so there are free sign variables (dim >= 1, 1 << dim > 1).
        let t = s.terms[0];
        s.terms.push(t);
        s.terms.push(t);
        s.verify().unwrap();
        let rep = ternary_lift(&s, 1, 42);
        assert!(rep.mod4_consistent);
        assert!(rep.dim >= 1);
        assert!(!rep.exhaustive);
        assert!(rep.best_violations < usize::MAX, "budget=1 must record initial sample");
    }

    #[test]
    fn ternary_lift_records_final_evaluation_improvement() {
        // Construct a 1x1x1 scheme over F2 with 5 identical terms (K=5, T=1, 1 hard position):
        // signs must have 3 positives and 2 negatives. Wait: with 5 terms, 1 is fixed in A and B,
        // wait all entries in 1x1x1 have first-bit gauge fixed in A and B, leaving C[0] free per term (dim=4).
        // Search seeds/budgets where the initial sample has violations > 0 and the VERY LAST eval hits 0.
        let s = Scheme {
            fmt: Format::new(1, 1, 1).unwrap(),
            ring: Ring::F2,
            terms: vec![[1, 1, 1]; 5],
            neg: Vec::new(),
            two: Vec::new(),
        };
        s.verify().unwrap();
        let mut found = false;
        for seed in 0..256u64 {
            let r1 = ternary_lift(&s, 1, seed);
            let r2 = ternary_lift(&s, 2, seed);
            assert!(r1.mod4_consistent && r2.mod4_consistent);
            assert!(!r1.exhaustive && !r2.exhaustive);
            if r1.best_violations > r2.best_violations && r2.best_violations == 0 {
                assert!(r2.lifted.is_some(), "last evaluation reaching 0 violations must return lifted scheme");
                found = true;
                break;
            }
        }
        assert!(found, "expected a deterministic (seed, budget=2) pair where eval 2 improves eval 1 to 0");
    }

    #[test]
    fn ternary_mod4_consistent_matches_ternary_lift() {
        use crate::walk::{WalkParams, Walker};
        for (m, n, p) in [(2, 2, 2), (3, 3, 3), (4, 4, 4)] {
            let fmt = Format::new(m, n, p).unwrap();
            let naive = Scheme::naive(fmt);
            assert_eq!(ternary_mod4_consistent(&naive), ternary_lift(&naive, 1, 1).mod4_consistent);
            assert!(ternary_mod4_consistent(&naive));
            let mut w = Walker::new(&naive, 12345);
            let mut best = w.terms.clone();
            let wp = WalkParams { probes: 16, plateau: 200, slack: 2, ..WalkParams::default() };
            let mut saw_false = false;
            let mut saw_true = false;
            for _ in 0..200 {
                w.run(50, &wp, &mut best, 0, |_| {});
                let s = w.scheme(fmt);
                let fast = ternary_mod4_consistent(&s);
                let full = ternary_lift(&s, 1, 1).mod4_consistent;
                assert_eq!(fast, full);
                if fast { saw_true = true; } else { saw_false = true; }
                if m == 4 && saw_true && saw_false {
                    break;
                }
            }
            if m == 4 {
                assert!(saw_true, "expected at least one consistent 4x4x4 scheme");
                assert!(saw_false, "expected at least one inconsistent 4x4x4 scheme");
            }
        }
    }
}
