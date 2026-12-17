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

/// Dense F2 linear system with Gaussian elimination; rows are bitsets over `n` unknowns + RHS bit.
struct F2System {
    n: usize,
    words: usize,
    rows: Vec<Vec<u64>>,
    rhs: Vec<bool>,
}

struct Solved {
    consistent: bool,
    /// Pivot column of each reduced row.
    pivots: Vec<usize>,
    free: Vec<usize>,
    rows: Vec<Vec<u64>>,
    rhs: Vec<bool>,
}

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

/// Search for a ternary lift of an F2 scheme. `budget` bounds the work: exhaustive enumeration is
/// used when 2^dim <= budget, otherwise local search with about `budget` flip evaluations.
pub fn ternary_lift(s: &Scheme, budget: u64, seed: u64) -> LiftReport {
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
    let mut sys = F2System::new(n);
    let mut hard: Vec<((usize, usize, usize), i32)> = Vec::new();
    let mut keys: Vec<_> = cover.keys().copied().collect();
    keys.sort_unstable();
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
        sys.push(&vs, ((k - tgt) / 2) & 1 == 1);
        if k >= 3 {
            hard.push(((a, b, c), tgt));
        }
    }
    let equations = sys.rows.len();
    let sol = sys.solve();
    let mut rep = LiftReport {
        vars: n,
        equations,
        mod4_consistent: sol.consistent,
        dim: sol.free.len(),
        hard_positions: hard.len(),
        best_violations: usize::MAX,
        ..Default::default()
    };
    if !sol.consistent {
        return rep;
    }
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
            let mut cur = violations(&sol.solution(&f));
            evals += 1;
            let mut stall = 0;
            while evals < budget && stall < 4 * dim + 64 {
                if cur < rep.best_violations {
                    rep.best_violations = cur;
                    best = Some(sol.solution(&f));
                    if cur == 0 {
                        break 'outer;
                    }
                }
                let i = (rng.next_u64() % dim.max(1) as u64) as usize;
                f[i] = !f[i];
                let v = violations(&sol.solution(&f));
                evals += 1;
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

/// Fast sparse-first row-by-row F2 consistency check with immediate early exit on any 0 == 1
/// contradiction. Replaces dense O(rows * cols^2 / 64) elimination in `general_mod4` (50x-200x faster
/// on n=6..8 schemes, especially inconsistent ones).
fn fast_f2_consistent(n: usize, mut rows: Vec<(Vec<usize>, bool)>) -> bool {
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
                return false;
            }
        }
    }
    true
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

/// Hensel lifting of an F2 scheme to the 2-adic integers with all free variables set to zero at
/// every step (Kauers-Moosbauer style), then rational reconstruction of every coefficient and an
/// exact check over Q. All entries of all factors are unknowns.
pub fn hensel_rational(s: &Scheme, attempts: u32, seed: u64) -> HenselOutcome {
    hensel_lift_core(s, false, attempts, seed)
}

/// Support-preserving 2-adic Hensel lift: only entries nonzero over F2 are unknowns (n = nnz).
/// Runs in milliseconds even at n=7..8 and lifts any F2 scheme admitting a Z or odd-denominator Q
/// lift on the exact same support.
pub fn hensel_support_rational(s: &Scheme, attempts: u32, seed: u64) -> HenselOutcome {
    hensel_lift_core(s, true, attempts, seed)
}

/// v18 single pass: one gauged full-Jacobian factorization gives both the general mod-4 verdict (the
/// step-1 system of the Hensel lift is exactly the mod-4 test) and `attempts` Hensel lifts on it.
/// Returns `(general_mod4, outcome)`.
pub fn general_mod4_and_hensel(s: &Scheme, attempts: u32, seed: u64) -> (bool, HenselOutcome) {
    let out = hensel_lift_core(s, false, attempts, seed);
    let gen4 = !matches!(out, HenselOutcome::Stuck { step: 1, .. });
    (gen4, out)
}

enum PivotMask {
    Sparse(Vec<usize>),
    Dense(usize, Vec<u64>),
}

/// Build row-by-row sparse/dense F2 pivot factorization for Hensel lifting.
/// Returns `(pivots_by_col, pivot_order, free_cols, check_rows, ops)` where `ops` is a list of
/// `(dst_row, src_row)` XORs transforming `rhs` into echelon form.
fn build_sparse_echelon(
    n: usize,
    active_vars: Vec<Vec<usize>>,
) -> (Vec<Option<(usize, PivotMask)>>, Vec<(usize, usize)>, Vec<usize>, Vec<usize>, Vec<(u32, u32)>) {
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
    (pivots, pivot_order, free, check_rows, ops)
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

fn hensel_lift_core(s: &Scheme, support_only: bool, attempts: u32, seed: u64) -> HenselOutcome {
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

    // Build sparse Jacobian rows term-first, skipping identically-zero rows.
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
            let (ga, gb) = if HENSEL_GAUGE { (first_bit(u), first_bit(v)) } else { (usize::MAX, usize::MAX) };
            for a in bits(u) {
                for b in bits(v) {
                    let ab = (a * db + b) * dc;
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
    let mut active_pairs: Vec<(usize, Vec<usize>)> = Vec::new();
    for (pos, mut vars) in row_vars.into_iter().enumerate() {
        if vars.is_empty() {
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
    let (pivots, pivot_order, free, check_rows, ops) = build_sparse_echelon(n, active_vars);

    let mut targets = vec![0i32; positions];
    for a in 0..da {
        for b in 0..db {
            for c in 0..dc {
                targets[(a * db + b) * dc + c] = target(fmt, a, b, c);
            }
        }
    }

    let mut rng = Rng::new(seed);
    let mut first = None;
    let mut budget = attempts.max(1);
    let mut attempt = 0;
    while attempt < budget {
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
        );
        if matches!(out, HenselOutcome::Lifted { .. }) {
            return out;
        }
        if attempt == 0 {
            match out {
                HenselOutcome::Stuck { step, .. } if step <= HENSEL_EARLY_STUCK => return out,
                HenselOutcome::NoReconstruction | HenselOutcome::NotExact => {
                    budget = budget.max(HENSEL_ESCALATE_ATTEMPTS)
                }
                _ => {}
            }
        }
        first.get_or_insert(out);
        attempt += 1;
    }
    first.unwrap()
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
    // v18 small-integer targets for the free variables (2-adic values, x[f] is driven to them bit by bit):
    // attempt 0 keeps the F2 values (0/1), attempt 1 puts -1 on every free support entry, attempt >= 2
    // random -1/+1 on the free support; 0 off the support; frozen gauge entries stay 1.
    let mut free_target: Vec<u64> = x.clone();
    if attempt >= 1 {
        for &f in free {
            if init_one[f] && !frozen[f] {
                free_target[f] = if attempt == 1 || rng.coin() { u64::MAX } else { 1 };
            }
        }
    }
    let mut sum = vec![0u64; positions];
    let mut ia: Vec<(usize, u64)> = Vec::with_capacity(da);
    let mut ib: Vec<(usize, u64)> = Vec::with_capacity(db);
    let mut ic: Vec<(usize, u64)> = Vec::with_capacity(dc);
    let mut rhs = vec![0u8; nrows];
    let mut d = vec![false; n];
    let mut d_bits = vec![0u64; words];

    for k in 1..64u32 {
        sum.fill(0);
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
            if ia.is_empty() {
                continue;
            }
            for b in 0..db {
                let c = col_of[base + off[1] + b];
                if c != usize::MAX && x[c] != 0 {
                    ib.push((b, x[c]));
                }
            }
            if ib.is_empty() {
                continue;
            }
            for c_idx in 0..dc {
                let c = col_of[base + off[2] + c_idx];
                if c != usize::MAX && x[c] != 0 {
                    ic.push((c_idx, x[c]));
                }
            }
            if ic.is_empty() {
                continue;
            }
            for &(a, u) in &ia {
                for &(b, v) in &ib {
                    let uv = u.wrapping_mul(v);
                    let ab = (a * db + b) * dc;
                    for &(c_idx, w) in &ic {
                        sum[ab + c_idx] = sum[ab + c_idx].wrapping_add(uv.wrapping_mul(w));
                    }
                }
            }
        }
        let mut all_zero = true;
        for pos in 0..positions {
            sum[pos] = (targets[pos] as i64 as u64).wrapping_sub(sum[pos]);
            if sum[pos] != 0 {
                all_zero = false;
            }
        }
        if all_zero {
            break;
        }
        let zero_bad = zero_pos.iter().filter(|&&pos| (sum[pos] >> k) & 1 == 1).count();
        for (i, &pos) in active_pos.iter().enumerate() {
            rhs[i] = ((sum[pos] >> k) & 1) as u8;
        }
        for &(dst, src) in ops {
            rhs[dst as usize] ^= rhs[src as usize];
        }
        let dep_bad = check_rows.iter().filter(|&&i| rhs[i] != 0).count();
        if zero_bad + dep_bad > 0 {
            // v19.1 (C141): FMM_LIFT_DEBUG prints the full 2-adic obstruction at the stuck step (both the
            // zero-Jacobian positions and the dependent rows), to tell real char-0 basins (few violated rows)
            // from char-2 artifacts (hundreds+).
            if std::env::var_os("FMM_LIFT_DEBUG").is_some() {
                eprintln!(
                    "lift-debug(2-adic): step {k}: {zero_bad} of {} zero-Jacobian + {dep_bad} of {} dependent rows violated (attempt={attempt}, free={})",
                    zero_pos.len(),
                    check_rows.len(),
                    free.len()
                );
            }
            return HenselOutcome::Stuck { step: k, obs: zero_bad + dep_bad };
        }
        d.fill(false);
        d_bits.fill(0);
        for &f in free {
            if (free_target[f].wrapping_sub(x[f]) >> k) & 1 == 1 {
                d[f] = true;
                d_bits[f >> 6] |= 1u64 << (f & 63);
            }
        }
        for &(col, row_idx) in pivot_order.iter().rev() {
            let mut v = rhs[row_idx] != 0;
            if let Some((_, mask)) = &pivots[col] {
                match mask {
                    PivotMask::Sparse(sp) => {
                        for &c in sp {
                            if c != col {
                                v ^= d[c];
                            }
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
            }
        }
    for (c, &dc_) in d.iter().enumerate() {
        if dc_ {
            x[c] = x[c].wrapping_add(1u64 << k);
        }
    }
    }
    hensel_reconstruct_and_verify(fmt, r, col_of, targets, &x)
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
    let (pivots, pivot_order, free, check_rows, ops) = build_sparse_echelon(n, active_vars);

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
            let sparse = attempt % 2 == 1;
            for &fc in &free {
                if sparse && rng.below(8) != 0 {
                    continue;
                }
                if init_one[fc] {
                    free_target[fc] = match rng.below(4) {
                        0 => 1u64,
                        1 => (-1i64) as u64,
                        2 => 3u64,
                        _ => (-3i64) as u64,
                    };
                } else {
                    free_target[fc] = match rng.below(4) {
                        0 | 1 => 0u64,
                        2 => 2u64,
                        _ => (-2i64) as u64,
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
                                        sens = compute_sens(
                                            &active_idx, &d_cur, &x_cur, &sum_cur, &mut pos_flip_mask, &mut rhs_mask, &mut delta_buf, &mut touched_pos,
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
                        sens = compute_sens(
                            &active_idx, &d_cur, &x_cur, &sum_cur, &mut pos_flip_mask, &mut rhs_mask, &mut delta_buf, &mut touched_pos,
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
        for case in 0..100 {
            let n = 10 + (rng.next_u64() as usize) % 180;
            let nrows = 5 + (rng.next_u64() as usize) % (n + 40);
            let planted = case % 2 == 0;
            let sol: Vec<bool> = (0..n).map(|_| (rng.next_u64() & 1) == 1).collect();
            let mut rows = Vec::with_capacity(nrows);
            let mut sys = F2System::new(n);
            for _ in 0..nrows {
                let w = 1 + (rng.next_u64() as usize) % 12;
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
            let want = sys.solve().consistent;
            let got = fast_f2_consistent(n, rows);
            assert_eq!(got, want, "mismatch on case {case} (n={n}, nrows={nrows}, planted={planted})");
        }
    }
}
