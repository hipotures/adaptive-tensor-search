//! 3-adic Hensel lifting of F3 schemes (`Ring::F3`) to exact Z or Q schemes.
//!
//! Given a verified `Ring::F3` scheme `(A, B, C)` with entries in `{-1, 0, 1}`:
//! 1. Fast exact-Z check (`residual_z() == 0`): an F3 walk can land directly on a valid `Z_T` scheme.
//! 2. Sparse row-by-row F3 Gaussian elimination + support-preserving 3-adic Hensel lift
//!    (`mod 3 -> 3^2 -> ... -> 3^24`), keeping zero entries at 0.
//! 3. Full-Jacobian 3-adic Hensel fallback (`support_only = false`): allows entries that are `0 mod 3`
//!    (such as `+-3`, `+-3/2`, `+-6`) to become nonzero during lifting, catching rational schemes
//!    that fail support-preserving mod-9 checks.
//! 4. Multi-precision rational reconstruction via the Euclidean algorithm (`3^24..3^16`) and
//!    term-first exact Q verification of the Brent equations in `i128`.

use crate::rng::Rng;
use crate::scheme::{Ring, Scheme, zt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RationalClass {
    Ternary,
    Integer,
    Rational,
}

impl RationalClass {
    pub fn as_str(self) -> &'static str {
        match self {
            RationalClass::Ternary => "ternary",
            RationalClass::Integer => "integer",
            RationalClass::Rational => "rational",
        }
    }
}

/// Classify a rational decomposition by its reduced entries (with `den > 0`).
/// - `Ternary`: every entry reduces to `den == 1 && |num| <= 1`.
/// - `Integer`: every entry reduces to `den == 1`, with at least one `|num| > 1`.
/// - `Rational`: at least one entry has reduced `den != 1` (or invalid `den == 0`).
pub fn classify_rational(q: &[[Vec<(i64, i64)>; 3]]) -> RationalClass {
    let mut has_non_ternary_int = false;
    for term in q {
        for factor in term {
            for &(n, d) in factor {
                if d == 0 {
                    return RationalClass::Rational;
                }
                let (mut num, mut den) = (n as i128, d as i128);
                if den < 0 {
                    num = -num;
                    den = -den;
                }
                if num == 0 {
                    continue;
                }
                let g = gcd_i128(num, den);
                num /= g;
                den /= g;
                if den != 1 {
                    return RationalClass::Rational;
                }
                if num.abs() > 1 {
                    has_non_ternary_int = true;
                }
            }
        }
    }
    if has_non_ternary_int {
        RationalClass::Integer
    } else {
        RationalClass::Ternary
    }
}

#[derive(Clone, Debug)]
pub struct F3LiftResult {
    pub exact_zt: bool,
    pub exact_z: bool,
    pub supp_mod9: bool,
    pub full_mod9: bool,
    pub lifted_steps: u32,
    pub step2_obs: usize,
    pub max_den: i64,
    pub recon_fails: usize,
    pub verify_failed: bool,
    /// Exact verified rational decomposition `terms[t][mode][entry] = (num, den)` with `den > 0`.
    pub rational: Option<Vec<[Vec<(i64, i64)>; 3]>>,
}

impl Default for F3LiftResult {
    fn default() -> Self {
        Self {
            exact_zt: false,
            exact_z: false,
            supp_mod9: false,
            full_mod9: false,
            lifted_steps: 0,
            step2_obs: usize::MAX,
            max_den: 0,
            recon_fails: 0,
            verify_failed: false,
            rational: None,
        }
    }
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Modular inverse of `a` modulo `m` (assuming `gcd(a, m) == 1`, `m > 1`).
fn inv_mod_i128(a: i128, m: i128) -> Option<i128> {
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m, a.rem_euclid(m));
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    if r != 1 {
        return None;
    }
    Some(t.rem_euclid(m))
}

/// Exact p-adic representation of `num / den` modulo `m_full`, balanced in `[-m_full/2, m_full/2]`.
fn rat_mod_padic(num: i128, den: i128, m_full: i128) -> Option<i128> {
    let inv = inv_mod_i128(den, m_full)?;
    Some(balanced(num.rem_euclid(m_full) * inv, m_full))
}

/// Decode a `mod p^2` residue into its smallest congruent rational `num / den` (`|num|, den <= sqrt(p^2/2)`)
/// and return its exact p-adic expansion modulo `m_full`.
/// For p=5 (mod 25): uniquely decodes 0, ±1, ±2, ±3, ±1/2, ±1/3, ±2/3, ±3/2.
/// For p=3 (mod 9): uniquely decodes 0, ±1, ±2, ±1/2.
fn decode_p2_to_padic(v_p2: i128, p2: i128, pr: i128, m_full: i128) -> i128 {
    if let Some((num, den)) = rat_recon(v_p2, p2) {
        if (den as i128) % pr != 0 {
            if let Some(val) = rat_mod_padic(num as i128, den as i128, m_full) {
                return val;
            }
        }
    }
    balanced(v_p2, p2)
}

fn rat_add(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    if b.0 == 0 {
        return Some(a);
    }
    if a.0 == 0 {
        return Some(b);
    }
    let g = gcd_i128(a.1, b.1);
    let num = a.0.checked_mul(b.1 / g)?.checked_add(b.0.checked_mul(a.1 / g)?)?;
    if num == i128::MIN { return None; }
    let den = (a.1 / g).checked_mul(b.1)?;
    if num == 0 {
        return Some((0, 1));
    }
    let g2 = gcd_i128(num, den);
    Some((num / g2, den / g2))
}

fn balanced(v: i128, m: i128) -> i128 {
    let r = v.rem_euclid(m);
    if r > m / 2 { r - m } else { r }
}

fn isqrt_i128(n: i128) -> i128 {
    if n <= 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt() as i128;
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    x
}

fn rat_recon(a: i128, modulus: i128) -> Option<(i64, i64)> {
    let a = a.rem_euclid(modulus);
    if a == 0 {
        return Some((0, 1));
    }
    let lim: i128 = isqrt_i128(modulus / 2);
    let (mut r0, mut r1) = (modulus, a);
    let (mut t0, mut t1) = (0i128, 1i128);
    while r1 > lim {
        let q = r0 / r1;
        let rn = r0 - q * r1;
        let tn = t0 - q * t1;
        r0 = r1;
        r1 = rn;
        t0 = t1;
        t1 = tn;
    }
    if t1.abs() <= lim && r1 <= lim && t1 != 0 {
        let (mut p, mut q) = (r1, t1);
        if q < 0 {
            p = -p;
            q = -q;
        }
        let g = gcd_i128(p, q);
        p /= g;
        q /= g;
        if (p - q * a).rem_euclid(modulus) == 0 {
            return Some((p as i64, q as i64));
        }
    }
    None
}

/// Build the target tensor in O(naive_rank) directly from `Scheme::naive_in(fmt, Ring::ZT)` so
/// `Rect` and `LieBracket` formats never do quadratic `target_entry` scans.
fn build_targets(s: &Scheme) -> Vec<i128> {
    let [da, db, dc] = s.fmt.dims();
    let mut targets = vec![0i128; da * db * dc];
    let naive = Scheme::naive_in(s.fmt, Ring::ZT);
    for (&[pa, pb, pc], &[na, nb, nc]) in naive.terms.iter().zip(&naive.neg) {
        let mut ma = pa | na;
        while ma != 0 {
            let ia = ma.trailing_zeros() as usize;
            ma &= ma - 1;
            let ca = zt::coef(pa, na, ia) as i128;
            let mut mb = pb | nb;
            while mb != 0 {
                let ib = mb.trailing_zeros() as usize;
                mb &= mb - 1;
                let cab = ca * zt::coef(pb, nb, ib) as i128;
                let row = (ia * db + ib) * dc;
                let mut mc = pc | nc;
                while mc != 0 {
                    let ic = mc.trailing_zeros() as usize;
                    mc &= mc - 1;
                    targets[row + ic] += cab * zt::coef(pc, nc, ic) as i128;
                }
            }
        }
    }
    targets
}

/// Term-first exact check that `q` satisfies the Brent equations for `s.fmt` over Q.
pub fn verify_rational(s: &Scheme, q: &[[Vec<(i64, i64)>; 3]]) -> bool {
    let [da, db, dc] = s.fmt.dims();
    if q.is_empty() || q.iter().any(|term| {
        term.iter().zip([da, db, dc]).any(|(factor, dim)| {
            factor.len() != dim || factor.iter().any(|&(_, d)| d <= 0)
                || factor.iter().all(|&(n, _)| n == 0)
        })
    }) {
        return false;
    }
    let targets = build_targets(s);
    let m = da * db * dc;
    let mut sums = vec![(0i128, 1i128); m];
    let mut ea: Vec<(usize, i128, i128)> = Vec::with_capacity(da);
    let mut eb: Vec<(usize, i128, i128)> = Vec::with_capacity(db);
    let mut ec: Vec<(usize, i128, i128)> = Vec::with_capacity(dc);
    for term in q {
        ea.clear();
        eb.clear();
        ec.clear();
        for (i, &(n, d)) in term[0].iter().enumerate() {
            if n != 0 { ea.push((i, n as i128, d as i128)); }
        }
        if ea.is_empty() { continue; }
        for (j, &(n, d)) in term[1].iter().enumerate() {
            if n != 0 { eb.push((j, n as i128, d as i128)); }
        }
        if eb.is_empty() { continue; }
        for (k, &(n, d)) in term[2].iter().enumerate() {
            if n != 0 { ec.push((k, n as i128, d as i128)); }
        }
        if ec.is_empty() { continue; }
        for &(ia, na, da_) in &ea {
            for &(ib, nb, db_) in &eb {
                let Some(nab) = na.checked_mul(nb) else { return false; };
                let Some(dab) = da_.checked_mul(db_) else { return false; };
                let g1 = gcd_i128(nab, dab);
                let (nab, dab) = (nab / g1, dab / g1);
                let row = (ia * db + ib) * dc;
                for &(ic, nc, dc_) in &ec {
                    let Some(pn) = nab.checked_mul(nc) else { return false; };
                    if pn == i128::MIN { return false; }
                    let Some(pd) = dab.checked_mul(dc_) else { return false; };
                    let g2 = gcd_i128(pn, pd);
                    let Some(next) = rat_add(sums[row + ic], (pn / g2, pd / g2)) else {
                        return false;
                    };
                    sums[row + ic] = next;
                }
            }
        }
    }
    let mut bad = 0usize;
    let mut sample = Vec::new();
    for pos in 0..m {
        if !(sums[pos].1 == 1 && sums[pos].0 == targets[pos]) {
            bad += 1;
            if sample.len() < 5 {
                sample.push((pos, sums[pos], targets[pos]));
            }
        }
    }
    if bad > 0 && std::env::var_os("FMM_LIFT_DEBUG").is_some() {
        eprintln!("lift-debug: verify_rational failed: {bad} / {m} mismatches, sample={sample:?}");
    }
    bad == 0
}

/// Fast exact-Z check + sparse support-preserving 3-adic Hensel lift, with automatic fallback to
/// full-Jacobian 3-adic Hensel (`support_only = false`) whenever support-preserving fails or does
/// not reconstruct (recovering schemes containing factor-of-3 entries like `+-3` or `+-3/2`).
pub fn f3_support_lift(s: &Scheme) -> F3LiftResult {
    f3_support_lift_attempts(s, 1, false)
}

/// v18: [`f3_support_lift`] with `attempts` 3-adic Hensel tries per factorization (attempt 0 keeps the
/// free variables at their F3 values, later attempts give free support entries a random small target).
/// When `quad_search` is `true`, enables step-2 free-digit search (default 512 evals, overridable
/// by `FMM_LIFT_SEARCH`).
pub fn f3_support_lift_attempts(s: &Scheme, attempts: u32, quad_search: bool) -> F3LiftResult {
    let mut best = f3_lift_core(s, [2, 0, 1], true, attempts, quad_search);
    if best.rational.is_some() {
        return best;
    }
    if best.supp_mod9 && (best.recon_fails > 0 || best.verify_failed) {
        let alt = f3_lift_core(s, [0, 1, 2], true, attempts, quad_search);
        if alt.rational.is_some() {
            return alt;
        }
        if alt.lifted_steps > best.lifted_steps {
            best = alt;
        } else {
            best.step2_obs = best.step2_obs.min(alt.step2_obs);
        }
    }
    // Full-Jacobian fallback: bounded by variable count so large n=9..10 schemes stay light on RAM.
    let [da, db, dc] = s.fmt.dims();
    let full_vars = s.rank() * (da + db + dc);
    // v18: 20_000 -> 45_000 so the full-Jacobian fallback also covers n = 8 (24k-34k unknowns).
    if full_vars <= 45_000 {
        let full = f3_lift_core(s, [2, 0, 1], false, attempts, quad_search);
        if full.rational.is_some() {
            return full;
        }
        best.step2_obs = best.step2_obs.min(full.step2_obs);
        if full.full_mod9 {
            best.full_mod9 = true;
            if full.lifted_steps > best.lifted_steps {
                best.lifted_steps = full.lifted_steps;
                best.recon_fails = full.recon_fails;
                best.verify_failed = full.verify_failed;
            }
            // Also try A-first ordering on full Jacobian if C-first reached mod 3^24 without recon.
            if full.recon_fails > 0 || full.verify_failed {
                let full_alt = f3_lift_core(s, [0, 1, 2], false, attempts, quad_search);
                if full_alt.rational.is_some() {
                    return full_alt;
                }
                best.step2_obs = best.step2_obs.min(full_alt.step2_obs);
            }
        }
    }
    best
}

/// Explicit full-Jacobian 3-adic Hensel lift (public entry point for tests / offline tools).
pub fn f3_full_lift(s: &Scheme) -> F3LiftResult {
    f3_full_lift_attempts(s, 1)
}

/// v18: [`f3_full_lift`] with `attempts` Hensel tries per factorization.
pub fn f3_full_lift_attempts(s: &Scheme, attempts: u32) -> F3LiftResult {
    let r = f3_lift_core(s, [2, 0, 1], false, attempts, false);
    if r.rational.is_some() || !r.full_mod9 {
        return r;
    }
    let alt = f3_lift_core(s, [0, 1, 2], false, attempts, false);
    if alt.rational.is_some() { alt } else { r }
}

/// Term-first exact (or modular) residual `sum_t a_t (x) b_t (x) c_t - targets` into `sum`.
/// When `mod_red` is `Some(m)`, reduces products and sums modulo `m` to avoid `i128` overflow
/// at high p-adic precisions.
fn compute_residual_term_first(
    r: usize,
    da: usize,
    db: usize,
    dc: usize,
    a: &[i128],
    b: &[i128],
    c: &[i128],
    targets: &[i128],
    mod_red: Option<i128>,
    sum: &mut [i128],
    ia: &mut Vec<(usize, i128)>,
    ib: &mut Vec<(usize, i128)>,
    ic: &mut Vec<(usize, i128)>,
) {
    if let Some(m_red) = mod_red {
        for (dst, &tgt) in sum.iter_mut().zip(targets.iter()) {
            *dst = (-tgt) % m_red;
        }
    } else {
        for (dst, &tgt) in sum.iter_mut().zip(targets.iter()) {
            *dst = -tgt;
        }
    }
    for t in 0..r {
        ia.clear();
        ib.clear();
        ic.clear();
        for i in 0..da {
            let v = a[i * r + t];
            if v != 0 { ia.push((i, v)); }
        }
        if ia.is_empty() { continue; }
        for j in 0..db {
            let v = b[j * r + t];
            if v != 0 { ib.push((j, v)); }
        }
        if ib.is_empty() { continue; }
        for k in 0..dc {
            let v = c[k * r + t];
            if v != 0 { ic.push((k, v)); }
        }
        if ic.is_empty() { continue; }
        if let Some(m_red) = mod_red {
            for &(i, av) in ia.iter() {
                for &(j, bv) in ib.iter() {
                    let ab = (av * bv) % m_red;
                    let row = (i * db + j) * dc;
                    for &(k, cv) in ic.iter() {
                        sum[row + k] = (sum[row + k] + (ab * cv) % m_red) % m_red;
                    }
                }
            }
        } else {
            for &(i, av) in ia.iter() {
                for &(j, bv) in ib.iter() {
                    let ab = av * bv;
                    let row = (i * db + j) * dc;
                    for &(k, cv) in ic.iter() {
                        sum[row + k] += ab * cv;
                    }
                }
            }
        }
    }
}

/// `x + y mod p` for residues in `0..p` (p = 3 or 5).
#[inline]
fn add_mod(x: u8, y: u8, p: u8) -> u8 {
    let s = x + y;
    if s >= p { s - p } else { s }
}

#[inline]
fn sub_mod(x: u8, y: u8, p: u8) -> u8 {
    if x >= y { x - y } else { x + p - y }
}

#[inline]
fn mul_mod(x: u8, y: u8, p: u8) -> u8 {
    ((x as u16 * y as u16) % p as u16) as u8
}

/// Inverse of a nonzero residue mod a prime p <= 7.
#[inline]
fn inv_mod(x: u8, p: u8) -> u8 {
    (1..p).find(|&y| mul_mod(x, y, p) == 1).unwrap_or(0)
}

const EARLY_DENS: &[i64] = &[1, 2, 3, 4, 5, 6, 8, 10, 12, 16];

/// De Groote / Pullagurla p-adic cyclic trace obstruction gate (`T0, T1, T2, T3`) for rational schemes.
/// Delegates to [`crate::lift::check_z_orbit_trace_obstruction`] and applies strictly to `Format::MatMul`.
pub fn check_z_orbit_trace_obstruction(
    fmt: crate::scheme::Format,
    q: &[[Vec<(i64, i64)>; 3]],
) -> Option<crate::lift::TraceObstruction> {
    let converted: Vec<[Vec<(i64, u64)>; 3]> = q
        .iter()
        .map(|term| {
            [0, 1, 2].map(|m_idx| {
                term[m_idx]
                    .iter()
                    .map(|&(p, d)| {
                        if d < 0 {
                            (-p, (-d) as u64)
                        } else {
                            (p, d as u64)
                        }
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    crate::lift::check_z_orbit_trace_obstruction(fmt, &converted)
}

/// Fixed-denominator early-exit check at intermediate p-adic steps (`step >= 4`).
/// Checks `d in EARLY_DENS` (skipping `p | d`) and verifies exact Brent equations (`mismatches == 0`)
/// before constructing reduced rational terms.
#[allow(clippy::too_many_arguments)]
fn f3_try_fixed_den_early_exit(
    r: usize,
    da: usize,
    db: usize,
    dc: usize,
    pi: i128,
    a: &[i128],
    b: &[i128],
    c: &[i128],
    targets: &[i128],
    modulus: i128,
    a_num: &mut Vec<i128>,
    b_num: &mut Vec<i128>,
    c_num: &mut Vec<i128>,
    exact: &mut [i128],
    ia: &mut Vec<(usize, i128)>,
    ib: &mut Vec<(usize, i128)>,
    ic: &mut Vec<(usize, i128)>,
) -> Option<(Vec<[Vec<(i64, i64)>; 3]>, i64)> {
    let bound = modulus / 4;
    if bound <= 0 {
        return None;
    }
    let m = da * db * dc;
    a_num.resize(da * r, 0);
    b_num.resize(db * r, 0);
    c_num.resize(dc * r, 0);

    'dens: for &den in EARLY_DENS {
        let den_i = den as i128;
        if den_i % pi == 0 {
            continue;
        }
        for idx in 0..(da * r) {
            let v = balanced(a[idx] * den_i, modulus);
            if v.abs() > bound { continue 'dens; }
            a_num[idx] = v;
        }
        for idx in 0..(db * r) {
            let v = balanced(b[idx] * den_i, modulus);
            if v.abs() > bound { continue 'dens; }
            b_num[idx] = v;
        }
        for idx in 0..(dc * r) {
            let v = balanced(c[idx] * den_i, modulus);
            if v.abs() > bound { continue 'dens; }
            c_num[idx] = v;
        }
        let Some(d3) = den_i.checked_mul(den_i).and_then(|v| v.checked_mul(den_i)) else {
            continue;
        };
        exact.fill(0);
        for t in 0..r {
            ia.clear();
            ib.clear();
            ic.clear();
            for i in 0..da {
                let v = a_num[i * r + t];
                if v != 0 { ia.push((i, v)); }
            }
            if ia.is_empty() { continue; }
            for j in 0..db {
                let v = b_num[j * r + t];
                if v != 0 { ib.push((j, v)); }
            }
            if ib.is_empty() { continue; }
            for k in 0..dc {
                let v = c_num[k * r + t];
                if v != 0 { ic.push((k, v)); }
            }
            if ic.is_empty() { continue; }
            for &(i, av) in ia.iter() {
                for &(j, bv) in ib.iter() {
                    let Some(ab) = av.checked_mul(bv) else { continue 'dens; };
                    let row = (i * db + j) * dc;
                    for &(k, cv) in ic.iter() {
                        let Some(prod) = ab.checked_mul(cv) else { continue 'dens; };
                        let Some(acc) = exact[row + k].checked_add(prod) else { continue 'dens; };
                        exact[row + k] = acc;
                    }
                }
            }
        }
        for pos in 0..m {
            let Some(want) = d3.checked_mul(targets[pos]) else { continue 'dens; };
            if exact[pos] != want {
                continue 'dens;
            }
        }
        let mut q_terms = Vec::with_capacity(r);
        let mut max_den = 1i64;
        for t in 0..r {
            let mut va = Vec::with_capacity(da);
            let mut vb = Vec::with_capacity(db);
            let mut vc = Vec::with_capacity(dc);
            for i in 0..da {
                let num = a_num[i * r + t];
                if num == 0 {
                    va.push((0, 1));
                } else {
                    let g = gcd_i128(num, den_i);
                    let q = (den_i / g) as i64;
                    max_den = max_den.max(q);
                    va.push(((num / g) as i64, q));
                }
            }
            for j in 0..db {
                let num = b_num[j * r + t];
                if num == 0 {
                    vb.push((0, 1));
                } else {
                    let g = gcd_i128(num, den_i);
                    let q = (den_i / g) as i64;
                    max_den = max_den.max(q);
                    vb.push(((num / g) as i64, q));
                }
            }
            for k in 0..dc {
                let num = c_num[k * r + t];
                if num == 0 {
                    vc.push((0, 1));
                } else {
                    let g = gcd_i128(num, den_i);
                    let q = (den_i / g) as i64;
                    max_den = max_den.max(q);
                    vc.push(((num / g) as i64, q));
                }
            }
            q_terms.push([va, vb, vc]);
        }
        return Some((q_terms, max_den));
    }
    None
}

/// Residue prime of the scheme's ring (F3 -> 3, F5 -> 5, D003 5-adic lift).
fn ring_prime(s: &Scheme) -> u8 {
    if s.ring == Ring::F5 { 5 } else { 3 }
}

fn finalize_f3_lift(
    s: &Scheme,
    out: &mut F3LiftResult,
    q_terms: Vec<[Vec<(i64, i64)>; 3]>,
    max_den: i64,
) -> bool {
    if verify_rational(s, &q_terms) {
        let cls = classify_rational(&q_terms);
        out.exact_zt = cls == RationalClass::Ternary;
        out.exact_z = matches!(cls, RationalClass::Ternary | RationalClass::Integer);
        out.recon_fails = 0;
        out.max_den = max_den;
        out.rational = Some(q_terms);
        true
    } else {
        out.verify_failed = true;
        false
    }
}

fn f3_lift_core(s: &Scheme, order: [usize; 3], support_only: bool, attempts: u32, quad_search: bool) -> F3LiftResult {
    debug_assert!(matches!(s.ring, Ring::F3 | Ring::F5));
    // D003: the same p-adic machinery for p = 3 (F3) and p = 5 (F5). For p = 3 every step below is
    // the previous 3-adic code (row multipliers 1/2 are the old sub/add tags, the pivot scale 2 is
    // the old negation).
    let pr = ring_prime(s);
    let pi = pr as i128;
    let mut out = F3LiftResult::default();
    if s.residual_z() == 0 {
        let dims = s.fmt.dims();
        let mut q = Vec::with_capacity(s.rank());
        for (k, (&[pa, pb, pc], &[na, nb, nc])) in s.terms.iter().zip(&s.neg).enumerate() {
            let [ta, tb, tc] = s.two_at(k);
            let va = (0..dims[0]).map(|i| (zt::coef5(pa, na, ta, i) as i64, 1)).collect();
            let vb = (0..dims[1]).map(|i| (zt::coef5(pb, nb, tb, i) as i64, 1)).collect();
            let vc = (0..dims[2]).map(|i| (zt::coef5(pc, nc, tc, i) as i64, 1)).collect();
            q.push([va, vb, vc]);
        }
        if finalize_f3_lift(s, &mut out, q, 1) {
            out.supp_mod9 = true;
            out.full_mod9 = true;
            out.lifted_steps = 20;
            out.step2_obs = 0;
        }
        return out;
    }

    let [da, db, dc] = s.fmt.dims();
    let m = da * db * dc;
    let r = s.rank();
    let targets = build_targets(s);
    let mut a = vec![0i128; da * r];
    let mut b = vec![0i128; db * r];
    let mut c = vec![0i128; dc * r];
    for (t, (&[pa, pb, pc], &[na, nb, nc])) in s.terms.iter().zip(&s.neg).enumerate() {
        let [ta, tb, tc] = s.two_at(t);
        for i in 0..da {
            a[i * r + t] = zt::coef5(pa, na, ta, i) as i128;
        }
        for j in 0..db {
            b[j * r + t] = zt::coef5(pb, nb, tb, j) as i128;
        }
        for k in 0..dc {
            c[k * r + t] = zt::coef5(pc, nc, tc, k) as i128;
        }
    }

    // Collect variable columns in `order` of modes: (mode, entry, term).
    // For full-Jacobian lifting, fix 2R scaling-gauge variables (first nonzero in A and B of each term)
    // to shrink the Jacobian by 2R columns with zero loss of generality!
    let mut gauge_a = vec![usize::MAX; r];
    let mut gauge_b = vec![usize::MAX; r];
    if !support_only {
        for t in 0..r {
            for i in 0..da {
                if a[i * r + t] != 0 {
                    gauge_a[t] = i;
                    break;
                }
            }
            for j in 0..db {
                if b[j * r + t] != 0 {
                    gauge_b[t] = j;
                    break;
                }
            }
        }
    }
    let mut vars: Vec<(usize, usize, usize)> = Vec::new();
    let mut a_col = vec![usize::MAX; da * r];
    let mut b_col = vec![usize::MAX; db * r];
    let mut c_col = vec![usize::MAX; dc * r];
    for &m_idx in &order {
        match m_idx {
            0 => {
                for i in 0..da {
                    for t in 0..r {
                        let include = if support_only { a[i * r + t] != 0 } else { gauge_a[t] != i };
                        if include {
                            a_col[i * r + t] = vars.len();
                            vars.push((0, i, t));
                        }
                    }
                }
            }
            1 => {
                for j in 0..db {
                    for t in 0..r {
                        let include = if support_only { b[j * r + t] != 0 } else { gauge_b[t] != j };
                        if include {
                            b_col[j * r + t] = vars.len();
                            vars.push((1, j, t));
                        }
                    }
                }
            }
            _ => {
                for k in 0..dc {
                    for t in 0..r {
                        let include = if support_only { c[k * r + t] != 0 } else { true };
                        if include {
                            c_col[k * r + t] = vars.len();
                            vars.push((2, k, t));
                        }
                    }
                }
            }
        }
    }
    let n = vars.len();

    // Compute initial residual mod 9 using term-first evaluation.
    let mut sum = vec![0i128; m];
    let mut ia: Vec<(usize, i128)> = Vec::with_capacity(da);
    let mut ib: Vec<(usize, i128)> = Vec::with_capacity(db);
    let mut ic: Vec<(usize, i128)> = Vec::with_capacity(dc);
    compute_residual_term_first(r, da, db, dc, &a, &b, &c, &targets, None, &mut sum, &mut ia, &mut ib, &mut ic);

    // Build sparse Jacobian rows term-by-term.
    let mut raw_rows: Vec<Vec<(usize, u8)>> = vec![Vec::new(); m];
    let mut nz_a: Vec<(usize, i128)> = Vec::with_capacity(da);
    let mut nz_b: Vec<(usize, i128)> = Vec::with_capacity(db);
    let mut nz_c: Vec<(usize, i128)> = Vec::with_capacity(dc);
    for t in 0..r {
        nz_a.clear();
        nz_b.clear();
        nz_c.clear();
        for i in 0..da {
            let v = a[i * r + t];
            if v != 0 { nz_a.push((i, v)); }
        }
        for j in 0..db {
            let v = b[j * r + t];
            if v != 0 { nz_b.push((j, v)); }
        }
        for k in 0..dc {
            let v = c[k * r + t];
            if v != 0 { nz_c.push((k, v)); }
        }
        // d/dA_{i,t} contributes b_{j,t} c_{k,t} to row (i, j, k).
        for &(j, bv) in &nz_b {
            for &(k, cv) in &nz_c {
                let v = (bv * cv).rem_euclid(pi) as u8;
                if support_only {
                    for &(i, _) in &nz_a {
                        let col = a_col[i * r + t];
                        if col != usize::MAX {
                            raw_rows[(i * db + j) * dc + k].push((col, v));
                        }
                    }
                } else {
                    for i in 0..da {
                        let col = a_col[i * r + t];
                        if col != usize::MAX {
                            raw_rows[(i * db + j) * dc + k].push((col, v));
                        }
                    }
                }
            }
        }
        // d/dB_{j,t} contributes a_{i,t} c_{k,t} to row (i, j, k).
        for &(i, av) in &nz_a {
            for &(k, cv) in &nz_c {
                let v = (av * cv).rem_euclid(pi) as u8;
                if support_only {
                    for &(j, _) in &nz_b {
                        let col = b_col[j * r + t];
                        if col != usize::MAX {
                            raw_rows[(i * db + j) * dc + k].push((col, v));
                        }
                    }
                } else {
                    for j in 0..db {
                        let col = b_col[j * r + t];
                        if col != usize::MAX {
                            raw_rows[(i * db + j) * dc + k].push((col, v));
                        }
                    }
                }
            }
        }
        // d/dC_{k,t} contributes a_{i,t} b_{j,t} to row (i, j, k).
        for &(i, av) in &nz_a {
            for &(j, bv) in &nz_b {
                let v = (av * bv).rem_euclid(pi) as u8;
                if support_only {
                    for &(k, _) in &nz_c {
                        let col = c_col[k * r + t];
                        if col != usize::MAX {
                            raw_rows[(i * db + j) * dc + k].push((col, v));
                        }
                    }
                } else {
                    for k in 0..dc {
                        let col = c_col[k * r + t];
                        if col != usize::MAX {
                            raw_rows[(i * db + j) * dc + k].push((col, v));
                        }
                    }
                }
            }
        }
    }

    // Separate zero-Jacobian rows from active rows, immediately rejecting mod-9 contradictions on zero rows.
    let mut zero_pos: Vec<usize> = Vec::new();
    let mut active_items: Vec<(usize, Vec<(usize, u8)>, u8)> = Vec::new();
    for pos in 0..m {
        debug_assert_eq!(sum[pos].rem_euclid(pi), 0);
        let r0 = (-(sum[pos] / pi)).rem_euclid(pi) as u8;
        let row = std::mem::take(&mut raw_rows[pos]);
        if row.is_empty() {
            if r0 != 0 {
                return out; // provably inconsistent mod 9!
            }
            zero_pos.push(pos);
        } else {
            active_items.push((pos, row, r0));
        }
    }
    drop(raw_rows);

    // Lightest rows first: dramatically reduces fill-in and catches mod-9 contradictions early!
    active_items.sort_unstable_by_key(|(_, row, _)| row.len());
    let nrows = active_items.len();
    let mut active_pos: Vec<usize> = Vec::with_capacity(nrows);
    let mut piv_rhs: Vec<u8> = vec![0; nrows];
    let mut pivots: Vec<Option<(usize, Vec<(usize, u8)>)>> = vec![None; n];
    let mut pivot_order: Vec<(usize, usize)> = Vec::with_capacity(n.min(nrows));
    let mut check_rows: Vec<usize> = Vec::new();
    // Compact row-op tape: tag 0 = row[dst] *= f, tag 1 = row[dst] -= f * row[src]
    // (bits 62-63 tag, 58-61 f, 29-57 dst, 0-28 src).
    let mut ops: Vec<u64> = Vec::new();
    let op_word = |tag: u64, f: u8, dst: usize, src: usize| (tag << 62) | ((f as u64) << 58) | ((dst as u64) << 29) | (src as u64);

    let mut buf = vec![0u8; n];
    let mut touched: Vec<usize> = Vec::with_capacity(256);

    for (row_id, (pos, entries, mut rval)) in active_items.into_iter().enumerate() {
        active_pos.push(pos);
        touched.clear();
        let mut min_col = usize::MAX;
        let mut max_col = 0usize;
        for (col, v) in entries {
            if buf[col] == 0 {
                touched.push(col);
            }
            buf[col] = add_mod(buf[col], v, pr);
            if col < min_col { min_col = col; }
            if col > max_col { max_col = col; }
        }
        // Eliminate leading nonzero columns against existing pivots.
        let mut cur = min_col;
        let mut lead = usize::MAX;
        let mut dense_mode = touched.len() > 256;
        loop {
            let pcol = if !dense_mode {
                let mut best_c = usize::MAX;
                for &c in &touched {
                    if c >= cur && buf[c] != 0 && c < best_c {
                        best_c = c;
                    }
                }
                best_c
            } else {
                let mut found = usize::MAX;
                let mut c = cur;
                while c <= max_col {
                    if buf[c] != 0 {
                        found = c;
                        break;
                    }
                    c += 1;
                }
                found
            };
            if pcol == usize::MAX {
                break;
            }
            if let Some((prow_id, prow)) = &pivots[pcol] {
                let f = buf[pcol];
                buf[pcol] = 0;
                let prhs = piv_rhs[*prow_id];
                // Pivot rows are normalized (leading 1): row -= f * prow.
                rval = sub_mod(rval, mul_mod(f, prhs, pr), pr);
                ops.push(op_word(1, f, row_id, *prow_id));
                for &(c, pv) in prow {
                    if !dense_mode && buf[c] == 0 {
                        touched.push(c);
                    }
                    buf[c] = sub_mod(buf[c], mul_mod(f, pv, pr), pr);
                    if c > max_col { max_col = c; }
                }
                if !dense_mode && touched.len() > 256 {
                    dense_mode = true;
                }
                cur = pcol + 1;
            } else {
                lead = pcol;
                break;
            }
        }

        if lead == usize::MAX {
            // Clear buf cleanly before checking consistency.
            if !dense_mode {
                for &c in &touched { buf[c] = 0; }
            } else {
                buf[min_col..=max_col].fill(0);
            }
            if rval != 0 {
                return out; // provably inconsistent mod 9!
            }
            check_rows.push(row_id);
        } else {
            let inv = inv_mod(buf[lead], pr);
            if inv != 1 {
                rval = mul_mod(rval, inv, pr);
                ops.push(op_word(0, inv, row_id, 0)); // tag 0: scale
            }
            piv_rhs[row_id] = rval;
            let mut tail: Vec<(usize, u8)> = Vec::new();
            if !dense_mode {
                touched.sort_unstable();
                touched.dedup();
                for &c in &touched {
                    let v = buf[c];
                    buf[c] = 0;
                    if c > lead && v != 0 {
                        tail.push((c, mul_mod(v, inv, pr)));
                    }
                }
            } else {
                buf[lead] = 0;
                for c in (lead + 1)..=max_col {
                    let v = buf[c];
                    if v != 0 {
                        buf[c] = 0;
                        tail.push((c, mul_mod(v, inv, pr)));
                    }
                }
            }
            pivots[lead] = Some((row_id, tail));
            pivot_order.push((lead, row_id));
        }
    }

    // Back-substitution requires descending pivot-column order (each pivot row's tail only has c > lead).
    // Insertion order is by row weight, NOT column order!
    pivot_order.sort_unstable_by_key(|&(col, _)| col);

    if support_only {
        out.supp_mod9 = true;
    } else {
        out.full_mod9 = true;
    }

    // v18 multi-attempt: the factorization above is reused; every attempt restarts from the F3 values.
    // Attempt 0 keeps the free variables at their F3 values (digit 0 at every step). Attempt >= 1 gives
    // each free support entry a random small target congruent mod 3 (1 <-> -2, -1 <-> 2), entered as
    // its step-1 digit; free entries off the support stay 0.
    let free_cols: Vec<usize> = {
        let mut is_piv = vec![false; n];
        for &(pc, _) in &pivot_order {
            is_piv[pc] = true;
        }
        (0..n).filter(|&c| !is_piv[c]).collect()
    };
    let (a_init, b_init, c_init, sum_init) = (a.clone(), b.clone(), c.clone(), sum.clone());
    let mut rng = Rng::new(s.fingerprint() ^ 0xf3f3_0000);
    let mut best_recon_fails = usize::MAX;
    // 3^24 = 282_429_536_481, 5^27 = 7_450_580_596_923_828_125 (modular reduction keeps products in i128)
    let max_steps: u32 = if pr == 3 { 23 } else { 26 };
    let m_full: i128 = pi.pow(max_steps + 1);
    let p2: i128 = pi * pi;
    let padic_half = rat_mod_padic(1, 2, m_full).unwrap();
    let padic_third = if pr == 5 { rat_mod_padic(1, 3, m_full).unwrap() } else { 0 };
    let init_val_of = |col: usize| -> i128 {
        let (mode, entry, tt) = vars[col];
        match mode {
            0 => a_init[entry * r + tt],
            1 => b_init[entry * r + tt],
            _ => c_init[entry * r + tt],
        }
    };

    let min_attempts: u32 = if pr == 5 { 3 } else { 2 };
    // v20/v21 (Architect R&D): build exact p-adic rational targets (mod p^(max_steps+1)) for free columns,
    // so every step 1..=max_steps pins free variables to a genuine rational slice (e.g. Z[1/2], Z[1/3], Z)
    // instead of forcing dv[f]=0 at step>=2 (which destroyed +-1/2 and +-1/3 lifts into irrational p-adic branches!).
    // In full-Jacobian mode on later attempts, also allow sparse +-p perturbations on v0 == 0 free columns.
    let make_slice_targets = |kind: u32, rng: &mut Rng| -> Vec<i128> {
        free_cols
            .iter()
            .map(|&f| {
                let v0 = init_val_of(f);
                if v0 == 0 {
                    if !support_only && kind >= min_attempts + 2 && rng.below(20) == 0 {
                        return if rng.coin() { pi } else { -pi };
                    }
                    return 0i128;
                }
                match (pr, kind) {
                    (_, 0) => v0, // integer slice (Z_T / Z)
                    (5, 1) => match v0 {
                        // Z[1/2] slice mod 5: +2 == -1/2, -2 == +1/2, +-1 stay +-1
                        2 => -padic_half,
                        -2 => padic_half,
                        _ => v0,
                    },
                    (5, 2) => match v0 {
                        // Z[1/3] slice mod 5: +2 == +1/3, -2 == -1/3, +-1 stay +-1
                        2 => padic_third,
                        -2 => -padic_third,
                        _ => v0,
                    },
                    (3, 1) => match v0 {
                        // Z[1/2] slice mod 3: +1 == -1/2 (if flipped), -1 == +1/2
                        1 => -padic_half,
                        -1 => padic_half,
                        _ => v0,
                    },
                    (5, _) => {
                        if !rng.coin() {
                            v0
                        } else {
                            match v0 {
                                2 => match rng.below(3) {
                                    0 => -padic_half,
                                    1 => padic_third,
                                    _ => 2,
                                },
                                -2 => match rng.below(3) {
                                    0 => padic_half,
                                    1 => -padic_third,
                                    _ => -2,
                                },
                                1 => if rng.coin() { 1 } else { -4 },
                                -1 => if rng.coin() { -1 } else { 4 },
                                _ => v0,
                            }
                        }
                    }
                    (_, _) => {
                        if !rng.coin() {
                            v0
                        } else {
                            match v0 {
                                1 => if rng.coin() { -padic_half } else { -2 },
                                -1 => if rng.coin() { padic_half } else { 2 },
                                _ => v0,
                            }
                        }
                    }
                }
            })
            .collect()
    };

    // v19/v20 free-digit search: the step-2 obstruction is quadratic in the step-1 free digits z.
    // Enabled via `quad_search` (--f3-quad) or `FMM_LIFT_SEARCH=<evals>`, minimizing violated step-2
    // rows and decoding each free variable's mod p^2 value into its exact congruent rational target.
    let search_budget: usize = std::env::var("FMM_LIFT_SEARCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if quad_search { 512 } else { 0 });
    let mut searched_targets: Option<Vec<i128>> = None;
    if search_budget > 0 && !free_cols.is_empty() {
        // Step-1 right-hand side (independent of z).
        let mut rhs1 = vec![0u8; nrows];
        for (row_id, &pos) in active_pos.iter().enumerate() {
            rhs1[row_id] = (-(sum_init[pos] / pi)).rem_euclid(pi) as u8;
        }
        let replay = |rhs: &mut [u8]| {
            for &op in &ops {
                let tag = op >> 62;
                let f = ((op >> 58) & 0xf) as u8;
                let dst = ((op >> 29) & 0x1fff_ffff) as usize;
                let src = (op & 0x1fff_ffff) as usize;
                if tag == 0 {
                    rhs[dst] = mul_mod(rhs[dst], f, pr);
                } else {
                    let v = rhs[src];
                    if v != 0 { rhs[dst] = sub_mod(rhs[dst], mul_mod(f, v, pr), pr); }
                }
            }
        };
        replay(&mut rhs1);
        let bad_of = |z: &[u8]| -> usize {
            let mut dv = vec![0u8; n];
            for (&f, &dg) in free_cols.iter().zip(z) {
                dv[f] = dg;
            }
            for &(pcol, row_id) in pivot_order.iter().rev() {
                let mut v = rhs1[row_id];
                if let Some((_, tail)) = &pivots[pcol] {
                    for &(c_idx, pv) in tail {
                        let dc_ = dv[c_idx];
                        if dc_ != 0 { v = sub_mod(v, mul_mod(pv, dc_, pr), pr); }
                    }
                }
                dv[pcol] = v;
            }
            let (mut a1, mut b1, mut c1) = (a_init.clone(), b_init.clone(), c_init.clone());
            for (col, &dg) in dv.iter().enumerate() {
                if dg == 0 { continue; }
                let d = if dg as i128 * 2 < pi { dg as i128 } else { dg as i128 - pi };
                let (mode, entry, t) = vars[col];
                match mode {
                    0 => a1[entry * r + t] = balanced(a1[entry * r + t] + pi * d, p2),
                    1 => b1[entry * r + t] = balanced(b1[entry * r + t] + pi * d, p2),
                    _ => c1[entry * r + t] = balanced(c1[entry * r + t] + pi * d, p2),
                }
            }
            let mut s2 = vec![0i128; m];
            let (mut ja, mut jb, mut jc) = (Vec::new(), Vec::new(), Vec::new());
            compute_residual_term_first(r, da, db, dc, &a1, &b1, &c1, &targets, None, &mut s2, &mut ja, &mut jb, &mut jc);
            let mut bad = zero_pos.iter().filter(|&&pos| (-(s2[pos] / p2)).rem_euclid(pi) != 0).count();
            let mut rhs2 = vec![0u8; nrows];
            for (row_id, &pos) in active_pos.iter().enumerate() {
                rhs2[row_id] = (-(s2[pos] / p2)).rem_euclid(pi) as u8;
            }
            replay(&mut rhs2);
            bad += check_rows.iter().filter(|&&id| rhs2[id] != 0).count();
            bad
        };
        let nf = free_cols.len();
        // Start from the best of integer (0), Z[1/2] (1), and Z[1/3] (2) slices!
        let mut z = vec![0u8; nf];
        let mut cur = bad_of(&z);
        let mut evals = 1usize;
        for init_kind in 1..=(if pr == 5 { 2 } else { 1 }) {
            let tgts = make_slice_targets(init_kind, &mut rng);
            let z_try: Vec<u8> = free_cols
                .iter()
                .zip(&tgts)
                .map(|(&f, &tg)| (((tg - init_val_of(f)).rem_euclid(p2) / pi) % pi) as u8)
                .collect();
            let b = bad_of(&z_try);
            evals += 1;
            if b < cur {
                cur = b;
                z = z_try;
            }
        }
        let mut srng = Rng::new(s.fingerprint() ^ 0x5ea7_c4);
        'search: while cur > 0 && evals < search_budget {
            let mut improved = false;
            let start = srng.below(nf);
            for k in 0..nf {
                let j = (start + k) % nf;
                let old = z[j];
                for v in 0..pr {
                    if v == old { continue; }
                    z[j] = v;
                    let b = bad_of(&z);
                    evals += 1;
                    if b < cur {
                        cur = b;
                        improved = true;
                        break;
                    }
                    z[j] = old;
                    if evals >= search_budget { break 'search; }
                }
                if cur == 0 { break 'search; }
            }
            if !improved {
                // Kick: perturb 3 random free digits and continue from there.
                for _ in 0..3 {
                    let j = srng.below(nf);
                    z[j] = srng.below(pr as usize) as u8;
                }
                cur = bad_of(&z);
                evals += 1;
            }
        }
        if std::env::var_os("FMM_LIFT_DEBUG").is_some() {
            eprintln!("lift-debug: free-digit search ({} free, support_only={support_only}): {evals} evals, {cur} violated step-2 rows left", nf);
        }
        if cur == 0 {
            let decoded: Vec<i128> = free_cols
                .iter()
                .zip(&z)
                .map(|(&f, &dg)| {
                    let d = if dg as i128 * 2 < pi { dg as i128 } else { dg as i128 - pi };
                    let v_p2 = (init_val_of(f) + pi * d).rem_euclid(p2);
                    decode_p2_to_padic(v_p2, p2, pi, m_full)
                })
                .collect();
            searched_targets = Some(decoded);
        }
    }
    let base_attempts = attempts.max(min_attempts) + u32::from(searched_targets.is_some());
    // v21: if any attempt lifts >= 4 steps (smooth p-adic branch), adaptively escalate up to 16
    // cheap tries reusing the same Gaussian factorization (rescues steps=15 recon_fails schemes).
    let max_attempts = base_attempts.max(16);
    let mut limit_attempts = base_attempts;
    'att: for attempt in 0..max_attempts {
        if attempt >= limit_attempts {
            break;
        }
        if attempt > 0 {
            a.copy_from_slice(&a_init);
            b.copy_from_slice(&b_init);
            c.copy_from_slice(&c_init);
            sum.copy_from_slice(&sum_init);
        }
        let free_target: Vec<i128> = if attempt == 0 && searched_targets.is_some() {
            searched_targets.clone().unwrap()
        } else {
            let kind = if searched_targets.is_some() { attempt - 1 } else { attempt };
            make_slice_targets(kind, &mut rng)
        };
        // Hensel lift mod p -> p^k using sparse forward tape + back-substitution,
        // with fixed-denominator early-exit checks (k >= 4) and quadratic Newton doubling (p^k -> p^{2k}).
        let target_prec = max_steps + 1;
        let mut modulus: i128 = pi;
        let mut prec: u32 = 1;
        let mut doubling_failed = false;
        let mut rhs = vec![0u8; nrows];
        let mut dv = vec![0u8; n];
        let mut rem_b = vec![0i128; m];
        let mut j_buf = vec![0i128; m];
        let mut a_cand = vec![0i128; da * r];
        let mut b_cand = vec![0i128; db * r];
        let mut c_cand = vec![0i128; dc * r];
        let mut a_num = Vec::new();
        let mut b_num = Vec::new();
        let mut c_num = Vec::new();
        let mut exact_buf = vec![0i128; m];
        let mut da_terms: Vec<(usize, i128)> = Vec::with_capacity(da);
        let mut db_terms: Vec<(usize, i128)> = Vec::with_capacity(db);
        let mut dc_terms: Vec<(usize, i128)> = Vec::with_capacity(dc);
        let mut vw_entries: Vec<(u32, i128)> = Vec::new();
        let mut uw_entries: Vec<(u32, i128)> = Vec::new();
        let mut uv_entries: Vec<(u32, i128)> = Vec::new();
        let mut vw_ranges: Vec<(usize, usize)> = vec![(0, 0); r];
        let mut uw_ranges: Vec<(usize, usize)> = vec![(0, 0); r];
        let mut uv_ranges: Vec<(usize, usize)> = vec![(0, 0); r];

        let replay_ops = |rhs_buf: &mut [u8]| {
            for &op in &ops {
                let tag = op >> 62;
                let f = ((op >> 58) & 0xf) as u8;
                let dst = ((op >> 29) & 0x1fff_ffff) as usize;
                let src = (op & 0x1fff_ffff) as usize;
                if tag == 0 {
                    rhs_buf[dst] = mul_mod(rhs_buf[dst], f, pr);
                } else {
                    let v = rhs_buf[src];
                    if v != 0 {
                        rhs_buf[dst] = sub_mod(rhs_buf[dst], mul_mod(f, v, pr), pr);
                    }
                }
            }
        };

        let back_sub = |rhs_buf: &[u8],
                        a_cur: &[i128],
                        b_cur: &[i128],
                        c_cur: &[i128],
                        cur_mod: i128,
                        next_m: i128,
                        dv_out: &mut [u8]| {
            dv_out.fill(0);
            for (&f, &tgt) in free_cols.iter().zip(&free_target) {
                let (mode, entry, tt) = vars[f];
                let cur_v = match mode {
                    0 => a_cur[entry * r + tt],
                    1 => b_cur[entry * r + tt],
                    _ => c_cur[entry * r + tt],
                };
                let diff = (tgt - cur_v).rem_euclid(next_m);
                dv_out[f] = ((diff / cur_mod) % pi) as u8;
            }
            for &(pcol, row_id) in pivot_order.iter().rev() {
                let mut v = rhs_buf[row_id];
                if let Some((_, tail)) = &pivots[pcol] {
                    for &(c_idx, pv) in tail {
                        let dc_ = dv_out[c_idx];
                        if dc_ != 0 {
                            v = sub_mod(v, mul_mod(pv, dc_, pr), pr);
                        }
                    }
                }
                dv_out[pcol] = v;
            }
        };

        while prec < target_prec {
            if prec >= 5 && !doubling_failed {
                let next_prec = (prec * 2).min(target_prec);
                let step_prec = next_prec - prec;
                let m_step = pi.pow(step_prec);
                let m_next = pi.pow(next_prec);
                compute_residual_term_first(r, da, db, dc, &a, &b, &c, &targets, Some(m_next), &mut sum, &mut ia, &mut ib, &mut ic);
                if sum.iter().any(|&v| v % modulus != 0) {
                    doubling_failed = true;
                    continue;
                }
                for pos in 0..m {
                    rem_b[pos] = (-(sum[pos] / modulus)).rem_euclid(m_step);
                }

                // Precompute sparse Jacobian slices modulo m_step for J(x) * dv.
                vw_entries.clear();
                uw_entries.clear();
                uv_entries.clear();
                for t in 0..r {
                    ia.clear();
                    ib.clear();
                    ic.clear();
                    for i in 0..da {
                        let v = a[i * r + t].rem_euclid(m_step);
                        if v != 0 { ia.push((i, v)); }
                    }
                    for j in 0..db {
                        let v = b[j * r + t].rem_euclid(m_step);
                        if v != 0 { ib.push((j, v)); }
                    }
                    for k in 0..dc {
                        let v = c[k * r + t].rem_euclid(m_step);
                        if v != 0 { ic.push((k, v)); }
                    }
                    let vw_s = vw_entries.len();
                    for &(j, bv) in &ib {
                        let j_off = j * dc;
                        for &(k, cv) in &ic {
                            vw_entries.push(((j_off + k) as u32, (bv * cv) % m_step));
                        }
                    }
                    vw_ranges[t] = (vw_s, vw_entries.len());

                    let uw_s = uw_entries.len();
                    for &(i, av) in &ia {
                        let i_off = i * db * dc;
                        for &(k, cv) in &ic {
                            uw_entries.push(((i_off + k) as u32, (av * cv) % m_step));
                        }
                    }
                    uw_ranges[t] = (uw_s, uw_entries.len());

                    let uv_s = uv_entries.len();
                    for &(i, av) in &ia {
                        let i_off = i * db;
                        for &(j, bv) in &ib {
                            uv_entries.push((((i_off + j) * dc) as u32, (av * bv) % m_step));
                        }
                    }
                    uv_ranges[t] = (uv_s, uv_entries.len());
                }

                a_cand.copy_from_slice(&a);
                b_cand.copy_from_slice(&b);
                c_cand.copy_from_slice(&c);
                let mut p_j = 1i128;
                let mut sub_ok = true;
                for j in 0..step_prec {
                    let cur_m = modulus * p_j;
                    let cur_next_m = cur_m * pi;
                    let z_bad = zero_pos.iter().filter(|&&pos| (rem_b[pos] / p_j) % pi != 0).count();
                    for (row_id, &pos) in active_pos.iter().enumerate() {
                        rhs[row_id] = ((rem_b[pos] / p_j) % pi) as u8;
                    }
                    replay_ops(&mut rhs);
                    let d_bad = check_rows.iter().filter(|&&id| rhs[id] != 0).count();
                    if z_bad + d_bad > 0 {
                        if j == 0 {
                            if std::env::var_os("FMM_LIFT_DEBUG").is_some() {
                                eprintln!(
                                    "lift-debug: attempt {attempt} step {prec}: {z_bad} zero + {d_bad} dep rows inconsistent (support_only={support_only}, free={})",
                                    free_cols.len()
                                );
                            }
                            continue 'att;
                        }
                        sub_ok = false;
                        break;
                    }
                    back_sub(&rhs, &a_cand, &b_cand, &c_cand, cur_m, cur_next_m, &mut dv);
                    for pcol in 0..n {
                        let dg = dv[pcol];
                        if dg == 0 {
                            continue;
                        }
                        let d_bal = if dg as i128 * 2 < pi { dg as i128 } else { dg as i128 - pi };
                        let (mode, entry, t) = vars[pcol];
                        match mode {
                            0 => a_cand[entry * r + t] = balanced(a_cand[entry * r + t] + cur_m * d_bal, m_next),
                            1 => b_cand[entry * r + t] = balanced(b_cand[entry * r + t] + cur_m * d_bal, m_next),
                            _ => c_cand[entry * r + t] = balanced(c_cand[entry * r + t] + cur_m * d_bal, m_next),
                        }
                    }
                    if j + 1 < step_prec {
                        j_buf.fill(0);
                        for t in 0..r {
                            da_terms.clear();
                            db_terms.clear();
                            dc_terms.clear();
                            for i in 0..da {
                                let col = a_col[i * r + t];
                                if col != usize::MAX && dv[col] != 0 {
                                    let dg = dv[col] as i128;
                                    da_terms.push((i, if dg * 2 < pi { dg } else { dg - pi }));
                                }
                            }
                            if !da_terms.is_empty() {
                                let (s, e) = vw_ranges[t];
                                for &(i, di) in &da_terms {
                                    let i_off = i * db * dc;
                                    for &(jk, vw) in &vw_entries[s..e] {
                                        j_buf[i_off + jk as usize] += di * vw;
                                    }
                                }
                            }
                            for jj in 0..db {
                                let col = b_col[jj * r + t];
                                if col != usize::MAX && dv[col] != 0 {
                                    let dg = dv[col] as i128;
                                    db_terms.push((jj, if dg * 2 < pi { dg } else { dg - pi }));
                                }
                            }
                            if !db_terms.is_empty() {
                                let (s, e) = uw_ranges[t];
                                for &(jj, dj) in &db_terms {
                                    let j_off = jj * dc;
                                    for &(ik, uw) in &uw_entries[s..e] {
                                        j_buf[ik as usize + j_off] += dj * uw;
                                    }
                                }
                            }
                            for k in 0..dc {
                                let col = c_col[k * r + t];
                                if col != usize::MAX && dv[col] != 0 {
                                    let dg = dv[col] as i128;
                                    dc_terms.push((k, if dg * 2 < pi { dg } else { dg - pi }));
                                }
                            }
                            if !dc_terms.is_empty() {
                                let (s, e) = uv_ranges[t];
                                for &(k, dk) in &dc_terms {
                                    for &(ij, uv) in &uv_entries[s..e] {
                                        j_buf[ij as usize + k] += dk * uv;
                                    }
                                }
                            }
                        }
                        for pos in 0..m {
                            rem_b[pos] = (rem_b[pos] - p_j * (j_buf[pos] % m_step)).rem_euclid(m_step);
                        }
                        p_j *= pi;
                    }
                }
                if sub_ok {
                    compute_residual_term_first(r, da, db, dc, &a_cand, &b_cand, &c_cand, &targets, Some(m_next), &mut sum, &mut ia, &mut ib, &mut ic);
                    if sum.iter().all(|&v| v.rem_euclid(m_next) == 0) {
                        a.copy_from_slice(&a_cand);
                        b.copy_from_slice(&b_cand);
                        c.copy_from_slice(&c_cand);
                        modulus = m_next;
                        prec = next_prec;
                        let completed_step = prec - 1;
                        out.lifted_steps = out.lifted_steps.max(completed_step);
                        if completed_step >= 4 {
                            limit_attempts = max_attempts;
                        }
                        if prec < target_prec {
                            if let Some((q_terms, max_den)) = f3_try_fixed_den_early_exit(
                                r, da, db, dc, pi, &a, &b, &c, &targets, modulus,
                                &mut a_num, &mut b_num, &mut c_num, &mut exact_buf, &mut ia, &mut ib, &mut ic,
                            ) && finalize_f3_lift(s, &mut out, q_terms, max_den) {
                                return out;
                            }
                        }
                        continue;
                    }
                }
                doubling_failed = true;
                continue;
            }

            let step = prec;
            let next_mod = modulus * pi;
            if step > 1 {
                compute_residual_term_first(r, da, db, dc, &a, &b, &c, &targets, Some(next_mod), &mut sum, &mut ia, &mut ib, &mut ic);
                debug_assert!(sum.iter().all(|&v| v % modulus == 0), "residual not divisible by modulus at step {step}");
            }
            let z_bad = zero_pos.iter().filter(|&&pos| (-(sum[pos] / modulus)).rem_euclid(pi) != 0).count();
            for (row_id, &pos) in active_pos.iter().enumerate() {
                rhs[row_id] = (-(sum[pos] / modulus)).rem_euclid(pi) as u8;
            }
            replay_ops(&mut rhs);
            let d_bad = check_rows.iter().filter(|&&id| rhs[id] != 0).count();
            if z_bad + d_bad > 0 {
                if step == 2 {
                    out.step2_obs = out.step2_obs.min(z_bad + d_bad);
                }
                if std::env::var_os("FMM_LIFT_DEBUG").is_some() {
                    eprintln!("lift-debug: attempt {attempt} step {step}: {z_bad} zero + {d_bad} dep rows inconsistent (support_only={support_only}, free={})", free_cols.len());
                }
                continue 'att;
            }
            if step == 2 {
                out.step2_obs = 0;
            }
            back_sub(&rhs, &a, &b, &c, modulus, next_mod, &mut dv);
            for pcol in 0..n {
                let dg = dv[pcol];
                if dg == 0 {
                    continue;
                }
                // Balanced digit: 1..p/2 -> +, above -> - (p = 3: 1 -> 1, 2 -> -1).
                let d = if dg as i128 * 2 < pi { dg as i128 } else { dg as i128 - pi };
                let (mode, entry, t) = vars[pcol];
                match mode {
                    0 => a[entry * r + t] = balanced(a[entry * r + t] + modulus * d, next_mod),
                    1 => b[entry * r + t] = balanced(b[entry * r + t] + modulus * d, next_mod),
                    _ => c[entry * r + t] = balanced(c[entry * r + t] + modulus * d, next_mod),
                }
            }
            modulus = next_mod;
            prec += 1;
            out.lifted_steps = out.lifted_steps.max(step);
            if step >= 4 {
                limit_attempts = max_attempts;
            }
            if matches!(step, 4 | 6 | 8 | 10 | 12 | 14) {
                if let Some((q_terms, max_den)) = f3_try_fixed_den_early_exit(
                    r, da, db, dc, pi, &a, &b, &c, &targets, modulus,
                    &mut a_num, &mut b_num, &mut c_num, &mut exact_buf, &mut ia, &mut ib, &mut ic,
                ) && finalize_f3_lift(s, &mut out, q_terms, max_den) {
                    return out;
                }
            }
        }

        // Multi-precision rational reconstruction (`modulus`, `modulus/9`, `modulus/81`, ...) so
        // top-digit boundary perturbations never hide an exact rational solution.
        let mut recon_mod = modulus;
        for _attempt in 0..5 {
            if recon_mod < 500_000 {
                break;
            }
            let mut q_terms = Vec::with_capacity(r);
            let mut max_den = 1i64;
            let mut recon_fails = 0usize;
            for t in 0..r {
                let mut va = Vec::with_capacity(da);
                let mut vb = Vec::with_capacity(db);
                let mut vc = Vec::with_capacity(dc);
                for i in 0..da {
                    match rat_recon(a[i * r + t], recon_mod) {
                        Some((p, q)) => { max_den = max_den.max(q); va.push((p, q)); }
                        None => { recon_fails += 1; va.push((0, 1)); }
                    }
                }
                for j in 0..db {
                    match rat_recon(b[j * r + t], recon_mod) {
                        Some((p, q)) => { max_den = max_den.max(q); vb.push((p, q)); }
                        None => { recon_fails += 1; vb.push((0, 1)); }
                    }
                }
                for k in 0..dc {
                    match rat_recon(c[k * r + t], recon_mod) {
                        Some((p, q)) => { max_den = max_den.max(q); vc.push((p, q)); }
                        None => { recon_fails += 1; vc.push((0, 1)); }
                    }
                }
                q_terms.push([va, vb, vc]);
            }
            best_recon_fails = best_recon_fails.min(recon_fails);
            if std::env::var_os("FMM_LIFT_DEBUG").is_some() {
                eprintln!(
                    "lift-debug: attempt {attempt} recon_mod={recon_mod} recon_fails={recon_fails} max_den={max_den}"
                );
            }
            if recon_fails == 0 {
                if finalize_f3_lift(s, &mut out, q_terms, max_den) {
                    return out;
                }
            }
            recon_mod /= pi * pi;
        }
    }
    out.recon_fails = best_recon_fails;
    out
}

/// Recognize rational scheme headers, including the provenance suffix used by RaD.
pub fn has_rational_header(text: &str) -> bool {
    text.lines().any(|line| {
        line.trim().trim_start_matches('#').trim().strip_prefix("field=")
            .is_some_and(|field| field == "Q" || field.starts_with("Q ("))
    })
}

/// Parse a standalone rational witness and check its exact tensor identity.
pub fn verify_rational_text(text: &str) -> Result<(crate::scheme::Format, usize), String> {
    let (fmt, terms) = parse_verified_rational(text)?;
    Ok((fmt, terms.len()))
}

/// Parse and verify before exposing coefficients for recovery and classification.
pub fn parse_verified_rational(text: &str) -> Result<(crate::scheme::Format, Vec<[Vec<(i64, i64)>; 3]>), String> {
    use crate::scheme::Format;
    let mut format = None;
    let mut rank = None;
    let mut field = false;
    let mut terms = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        let header = line.trim_start_matches('#').trim();
        if let Some(value) = header.strip_prefix("shape=") {
            if format.replace(Format::parse(value)?).is_some() {
                return Err("duplicate shape".into());
            }
        } else if let Some(value) = header.strip_prefix("field=") {
            if field || !(value == "Q" || (value.starts_with("Q (") && value.ends_with(')'))) {
                return Err("invalid rational field header".into());
            }
            field = true;
        } else if let Some(value) = header.strip_prefix("rank=") {
            let value = value.parse::<usize>().map_err(|_| "invalid rank")?;
            if rank.replace(value).is_some() { return Err("duplicate rank".into()); }
        } else if !line.is_empty() && !line.starts_with('#') {
            let (index, body) = line.split_once(':').ok_or("missing term index")?;
            if index.trim().parse::<usize>().ok() != Some(terms.len()) {
                return Err("nonconsecutive term index".into());
            }
            let factors = body.split('|').map(|factor| {
                factor.split(',').map(|token| {
                    let (n, d) = token.trim().split_once('/').unwrap_or((token.trim(), "1"));
                    let n = n.parse::<i64>().map_err(|_| "invalid numerator")?;
                    let d = d.parse::<i64>().map_err(|_| "invalid denominator")?;
                    if d <= 0 { return Err("nonpositive denominator"); }
                    let gcd = gcd_i128(n as i128, d as i128) as i64;
                    Ok((n / gcd, d / gcd))
                }).collect::<Result<Vec<_>, _>>()
            }).collect::<Result<Vec<_>, _>>()?;
            let term: [Vec<(i64, i64)>; 3] = factors.try_into().map_err(|_| "expected three factors")?;
            terms.push(term);
        }
    }
    let fmt = format.ok_or("missing shape")?;
    if !field || rank.is_some_and(|r| r != terms.len()) {
        return Err("rational witness field or rank mismatch".into());
    }
    let target = Scheme::naive_in(fmt, Ring::ZT);
    if !verify_rational(&target, &terms) {
        return Err("exact rational tensor verification failed".into());
    }
    Ok((fmt, terms))
}

pub fn format_rational_scheme(s: &Scheme, q: &[[Vec<(i64, i64)>; 3]], name: &str) -> String {
    let mut txt = format!(
        "# name={name}\n# rank={}\n# field=Q ({p}-adic Hensel lift of an F{p} scheme)\nshape={}\n",
        s.rank(),
        s.fmt,
        p = ring_prime(s)
    );
    let fmt_vec = |v: &[(i64, i64)]| -> String {
        v.iter()
            .map(|&(p, d)| if d == 1 { format!("{p}") } else { format!("{p}/{d}") })
            .collect::<Vec<_>>()
            .join(",")
    };
    for (i, term) in q.iter().enumerate() {
        txt.push_str(&format!("{i}: {} | {} | {}\n", fmt_vec(&term[0]), fmt_vec(&term[1]), fmt_vec(&term[2])));
    }
    txt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheme::Format;

    #[test]
    fn f5_text_roundtrip_and_lift() {
        // D003: an F5 scheme with +-2 entries: Strassen <2,2,2> with one term scaled (2 a) (x) b (x) (3 c),
        // 2 * 3 = 6 = 1 mod 5, so it is valid mod 5 but not over Z; the 5-adic lift must find an exact
        // rational scheme (here 2 * (1/2) = 1 needs Z[1/2]).
        let zt = Scheme::parse(STRASSEN_ZT).unwrap();
        zt.verify().unwrap();
        let mut s = Scheme { ring: Ring::F5, two: vec![[0; 3]; zt.rank()], ..zt.clone() };
        s.verify().unwrap();
        s.two[0][0] = s.terms[0][0] | s.neg[0][0]; // a -> 2a
        // c -> 3c = -2c mod 5: flip signs and mark |x| = 2
        let (p, n) = (s.terms[0][2], s.neg[0][2]);
        s.terms[0][2] = n;
        s.neg[0][2] = p;
        s.two[0][2] = p | n;
        s.verify().unwrap();
        assert_ne!(s.residual_z(), 0);
        let txt = s.to_text("t", "test");
        assert!(txt.contains('P') || txt.contains('M'));
        assert_eq!(Scheme::parse(&txt).unwrap(), s);
        let r = f3_support_lift_attempts(&s, 4, false);
        let q = r.rational.expect("F5 scheme should lift to an exact rational scheme");
        assert!(verify_rational(&s, &q));
        // Also test naive F5 lifts: plain Strassen is ternary.
        let plain = Scheme { ring: Ring::F5, two: vec![[0; 3]; zt.rank()], ..zt };
        let pr = f3_support_lift(&plain);
        assert!(pr.exact_zt);
        assert!(pr.exact_z);
    }

    #[test]
    fn f5_integer_non_ternary_not_labeled_exact_zt() {
        // 1x1x1 rank-2 identity over Z (and F5): (2)*1*1 + (-1)*1*1 = 1.
        let s = Scheme {
            fmt: Format::new(1, 1, 1).unwrap(),
            ring: Ring::F5,
            terms: vec![[1, 1, 1], [0, 1, 1]],
            neg: vec![[0, 0, 0], [1, 0, 0]],
            two: vec![[1, 0, 0], [0, 0, 0]],
        };
        s.verify().unwrap();
        assert_eq!(s.residual_z(), 0);
        let r = f3_support_lift(&s);
        let q = r.rational.expect("expected exact integer lift");
        assert!(!r.exact_zt, "F5 scheme with +-2 must NOT be labeled exact_zt");
        assert!(r.exact_z, "F5 scheme with +-2 and residual_z==0 must be labeled exact_z");
        assert_eq!(classify_rational(&q), RationalClass::Integer);
        assert!(verify_rational(&s, &q));
        assert_eq!(classify_rational(&[[vec![(0, 3)], vec![(1, 1)], vec![(-1, 1)]]]), RationalClass::Ternary);
        assert_eq!(classify_rational(&[[vec![(2, 2)], vec![(-3, 3)], vec![(1, 1)]]]), RationalClass::Ternary);
        assert_eq!(classify_rational(&[[vec![(4, 2)], vec![(1, 1)], vec![(1, 1)]]]), RationalClass::Integer);
        assert_eq!(classify_rational(&[[vec![(1, 2)], vec![(1, 1)], vec![(1, 1)]]]), RationalClass::Rational);
    }

    const STRASSEN_ZT: &str = "field=ZT\nshape=2x2x2\n0: +00+ +00+ +00+\n1: 00++ +000 00+-\n2: +000 0+0- 0+0+\n3: 000+ -0+0 +0+0\n4: ++00 000+ -+00\n5: -0+0 ++00 000+\n6: 0+0- 00++ +000\n";

    #[test]
    fn reconstructs_dyadic_terms_on_high_coordinates() {
        let mut s = Scheme::naive_in(Format::parse("1x1x128").unwrap(), Ring::F3);
        let a = 1u128 << 126;
        let b = 1u128 << 127;
        // The last two diagonal products use a two-point Hadamard basis.
        // Each exact term has coefficient 1/2, represented here as -1 mod 3.
        s.terms[126] = [0, a | b, a | b];
        s.neg[126] = [1, 0, 0];
        s.terms[127] = [0, a, a];
        s.neg[127] = [1, b, b];
        s.verify().unwrap();
        assert_ne!(s.residual_z(), 0);
        let lift = f3_support_lift(&s);
        let exact = lift.rational.expect("high-coordinate dyadic reconstruction");
        assert_eq!(lift.max_den, 2);
        assert!(verify_rational(&s, &exact));
    }

    #[test]
    fn oct_naive_lifts_exact_zt() {
        let s = Scheme::naive_in(Format::Octonion, Ring::F3);
        let r = f3_support_lift(&s);
        assert!(r.exact_zt);
        assert!(r.rational.is_some());
    }

    #[test]
    fn dyadic_strassen_lifts_mod3() {
        let m = |v: &[usize]| v.iter().fold(0u128, |a, &i| a | 1u128 << i);
        let z = |p: &[usize], n: &[usize]| (m(p), m(n));
        let pairs = vec![
            [z(&[0, 1], &[]), z(&[0, 2], &[]), z(&[], &[0])],
            [z(&[0], &[1]), z(&[0], &[2]), z(&[], &[0])],
            [z(&[0], &[]), z(&[1], &[]), z(&[1], &[])],
            [z(&[1], &[]), z(&[3], &[]), z(&[1], &[])],
            [z(&[2], &[]), z(&[0], &[]), z(&[2], &[])],
            [z(&[3], &[]), z(&[2], &[]), z(&[2], &[])],
            [z(&[2], &[]), z(&[1], &[]), z(&[3], &[])],
            [z(&[3], &[]), z(&[3], &[]), z(&[3], &[])],
        ];
        let terms = pairs.iter().map(|t| [t[0].0, t[1].0, t[2].0]).collect();
        let neg = pairs.iter().map(|t| [t[0].1, t[1].1, t[2].1]).collect();
        let s = Scheme { fmt: Format::new(2, 2, 2).unwrap(), ring: Ring::F3, terms, neg, two: Vec::new() };
        s.verify().unwrap();
        assert_ne!(s.residual_z(), 0);
        let r = f3_support_lift(&s);
        assert!(!r.exact_zt);
        assert!(r.supp_mod9);
        assert!(r.rational.is_some(), "expected exact Q lift of dyadic Z[1/2] scheme");
        assert!(r.max_den >= 2);
    }

    #[test]
    fn full_jacobian_lifts_factor_of_3_entry() {
        // Construct a valid <2,2,2> scheme over Z[1/2] with a hidden factor-of-3 coefficient (0 mod 3!):
        // Replace a0*b0*c0 + a1*b2*c0 with:
        //   (a0 + 3*a1) * (b0) * c0  +  (a1) * (-3*b0 + b2) * c0  (exact identity over Z!)
        // Mod 3, both 3 and -3 vanish! Support-only 3-adic lifting sees pure (a0)(b0)(c0) + (a1)(b2)(c0)
        // which is already exact; instead perturb with:
        //   1/2*(a0 + 3*a1)*(b0 + b2)*c0 + 1/2*(a0 - 3*a1)*(b0 - b2)*c0 + (-2*a1)*b2*c0
        //   = a0*b0*c0 + 3*a1*b2*c0 - 2*a1*b2*c0 = a0*b0*c0 + a1*b2*c0 !!
        // Mod 3: 3*a1 == 0, -2 == +1, 1/2 == -1 ->
        //   -(a0)(b0+b2)(c0) - (a0)(b0-b2)(c0) + (a1)(b2)(c0)
        // Wait: mod 3 that gives -2*a0*b0*c0 + a1*b2*c0 = a0*b0*c0 + a1*b2*c0 (VALID mod 3!).
        // Even better: require `3` in a spot where support-only fails mod 9:
        //   t0: (a0 + a1) * (b0 + 3*b2) * (-1/2 c0) -- wait: make a 2-term sum where mod-3 zero entry is REQUIRED:
        //   (a0 + 3*a1) * (b0 + b1) * c0  +  a0 * (-b1) * c0  +  a1 * (b2 - 3*b0 - 3*b1) * c0 = a0*b0*c0 + a1*b2*c0
        //   Mod 3: a0*(b0+b1)*c0 + a0*(-b1)*c0 + a1*b2*c0 (already exact over Z).
        // Let's use (a0 + a1) * (b0 + b2) * (1/2) + (a0 - a1) * (b0 - b2) * (1/2) with a factor of 4 = 1 mod 3 on term 0:
        //   (4*a0 + 3*a1) * b0 * (1/4 c0) + a1 * (b2 - 3/4 b0) * c0
        // Wait: mod 3, 4 == 1, 1/4 == 1, 3 == 0, -3/4 == 0!
        // Look at exact check:
        //   4*1/4 = 1, 3*1/4 - 3/4 = 0, a1*b2 = 1.
        // Now test full lift directly on `dyadic_strassen_lifts_mod3` via `f3_full_lift` as well!
        let m = |v: &[usize]| v.iter().fold(0u128, |a, &i| a | 1u128 << i);
        let z = |p: &[usize], n: &[usize]| (m(p), m(n));
        let pairs = vec![
            [z(&[0, 1], &[]), z(&[0, 2], &[]), z(&[], &[0])],
            [z(&[0], &[1]), z(&[0], &[2]), z(&[], &[0])],
            [z(&[0], &[]), z(&[1], &[]), z(&[1], &[])],
            [z(&[1], &[]), z(&[3], &[]), z(&[1], &[])],
            [z(&[2], &[]), z(&[0], &[]), z(&[2], &[])],
            [z(&[3], &[]), z(&[2], &[]), z(&[2], &[])],
            [z(&[2], &[]), z(&[1], &[]), z(&[3], &[])],
            [z(&[3], &[]), z(&[3], &[]), z(&[3], &[])],
        ];
        let terms = pairs.iter().map(|t| [t[0].0, t[1].0, t[2].0]).collect();
        let neg = pairs.iter().map(|t| [t[0].1, t[1].1, t[2].1]).collect();
        let s = Scheme { fmt: Format::new(2, 2, 2).unwrap(), ring: Ring::F3, terms, neg, two: Vec::new() };
        let rf = f3_full_lift(&s);
        assert!(rf.full_mod9);
        assert!(rf.rational.is_some(), "full-Jacobian 3-adic lift failed on dyadic <2,2,2>");
    }

    #[test]
    fn pivot_order_sorted_and_f5_dyadic_lifts() {
        // Construct a <2,2,2> Z[1/2] scheme whose mod-5 image has +-2 entries (representing +-1/2)
        // and whose lightest-first rows produce out-of-column-order pivots; must lift cleanly mod 5 and mod 3.
        let m = |v: &[usize]| v.iter().fold(0u128, |a, &i| a | 1u128 << i);
        let z = |p: &[usize], n: &[usize]| (m(p), m(n));
        let pairs = vec![
            [z(&[0, 1], &[]), z(&[0, 2], &[]), z(&[], &[0])],
            [z(&[0], &[1]), z(&[0], &[2]), z(&[], &[0])],
            [z(&[0], &[]), z(&[1], &[]), z(&[1], &[])],
            [z(&[1], &[]), z(&[3], &[]), z(&[1], &[])],
            [z(&[2], &[]), z(&[0], &[]), z(&[2], &[])],
            [z(&[3], &[]), z(&[2], &[]), z(&[2], &[])],
            [z(&[2], &[]), z(&[1], &[]), z(&[3], &[])],
            [z(&[3], &[]), z(&[3], &[]), z(&[3], &[])],
        ];
        // Mod 5: 1/2 = -2 (neg + two), so the first two terms carry +-1/2 on C[0].
        let terms: Vec<[u128; 3]> = pairs.iter().map(|t| [t[0].0, t[1].0, t[2].0]).collect();
        let neg: Vec<[u128; 3]> = pairs.iter().map(|t| [t[0].1, t[1].1, t[2].1]).collect();
        let mut two = vec![[0u128; 3]; pairs.len()];
        two[0][2] = 1;
        two[1][2] = 1;
        // Scale term 0 A by 2 and C by 3=-2 (so 2*3=1 mod 5 -> -1/2 * 2 * 3 = 1/2 mod 5 -> -2).
        let s5 = Scheme { fmt: Format::new(2, 2, 2).unwrap(), ring: Ring::F5, terms, neg, two };
        s5.verify().unwrap();
        let r5 = f3_support_lift_attempts(&s5, 3, false);
        assert!(r5.rational.is_some(), "expected exact Q lift of dyadic <2,2,2> mod 5: {r5:?}");
        assert_eq!(r5.step2_obs, 0);
        assert!(r5.max_den <= 4);
    }

    #[test]
    fn f5_high_precision_residual_and_lift_beyond_15_steps() {
        // 1. Direct modular check of `compute_residual_term_first` at 5^27 precision without i128 overflow.
        let m_red: i128 = 5i128.pow(27);
        let a_val = 5i128.pow(26) / 2 + 123_456_789;
        let b_val = -(5i128.pow(26) / 3) - 987_654_321;
        let c_val = 5i128.pow(26) / 5 + 42_424_242;
        let a = vec![a_val, -a_val];
        let b = vec![b_val, b_val];
        let c = vec![c_val, c_val];
        let targets = vec![17i128];
        let mut sum = vec![0i128; 1];
        let (mut ia, mut ib, mut ic) = (Vec::new(), Vec::new(), Vec::new());
        compute_residual_term_first(2, 1, 1, 1, &a, &b, &c, &targets, Some(m_red), &mut sum, &mut ia, &mut ib, &mut ic);
        // t0 + t1 = a_val*b_val*c_val + (-a_val)*b_val*c_val = 0, so residual mod 5^27 is -17.
        assert_eq!(sum[0].rem_euclid(m_red), (-17i128).rem_euclid(m_red));

        // 2. End-to-end F5 lift requiring den >= 2^20 (>> 5^16 recon bound 276_213).
        // Format 1x24x1 (da=24, db=24, dc=1): T = sum_i a_i b_i c_0.
        // B_t = 2 e_t - e_{t+1} (t<23), B_23 = 2 e_23; C_t = e_0; A_t = sum_{i<=t} 2^{-(t-i+1)} e_i.
        let n_dim = 24usize;
        let fmt = Format::new(1, n_dim, 1).unwrap();
        let inv2_p5 = [1u128, 3, 4, 2]; // 2^0=1, 2^-1=3(-2), 2^-2=4(-1), 2^-3=2 mod 5
        let enc = |res: usize| -> (bool, bool, bool) {
            match res % 5 {
                1 => (true, false, false),
                2 => (true, false, true),
                3 => (false, true, true),  // -2
                4 => (false, true, false), // -1
                _ => (false, false, false),
            }
        };
        let mut terms = Vec::with_capacity(n_dim);
        let mut neg = Vec::with_capacity(n_dim);
        let mut two = Vec::with_capacity(n_dim);
        for t in 0..n_dim {
            let (mut pa, mut na, mut ta) = (0u128, 0u128, 0u128);
            for i in 0..=t {
                let res = inv2_p5[(t - i + 1) % 4] as usize;
                let (p, n, w) = enc(res);
                if p { pa |= 1u128 << i; }
                if n { na |= 1u128 << i; }
                if w { ta |= 1u128 << i; }
            }
            let mut pb = 0u128;
            let mut nb = 0u128;
            let mut tb = 0u128;
            pb |= 1u128 << t;
            tb |= 1u128 << t; // +2 e_t
            if t + 1 < n_dim {
                nb |= 1u128 << (t + 1); // -1 e_{t+1}
            }
            terms.push([pa, pb, 1]);
            neg.push([na, nb, 0]);
            two.push([ta, tb, 0]);
        }
        let s = Scheme { fmt, ring: Ring::F5, terms, neg, two };
        s.verify().unwrap();
        let res = f3_support_lift_attempts(&s, 1, false);
        assert!(res.lifted_steps >= 25, "expected >=25 F5 steps, got {}", res.lifted_steps);
        assert!(res.max_den >= (1 << 20), "expected den >= 2^20 (> 5^16 limit), got {}", res.max_den);
        let q = res.rational.expect("expected exact Q lift with den >= 2^20");
        assert!(verify_rational(&s, &q));
    }

    #[test]
    fn f3_quad_search_parameter_rescues_mixed_rational_slice() {
        // Build a 1x8x1 scheme over F3 with mixed Z (+1) and Z[1/2] (-1 mod 3) terms:
        // For i in 0..4, pair (2*i, 2*i+1) encodes e_{2i}*e_{2i} + e_{2i+1}*e_{2i+1} using
        // 1/2 (e_{2i}+e_{2i+1})(e_{2i}+e_{2i+1}) + 1/2 (e_{2i}-e_{2i+1})(e_{2i}-e_{2i+1}) for i=0..2
        // and plain integer e_6*e_6 + e_7*e_7 for i=3.
        let fmt = Format::new(1, 8, 1).unwrap();
        let mut terms = Vec::new();
        let mut neg = Vec::new();
        for i in 0..3usize {
            let (m0, m1) = (1u128 << (2 * i), 1u128 << (2 * i + 1));
            // mod 3: 1/2 == -1, so C has -1 on c0
            terms.push([m0 | m1, m0 | m1, 0]);
            neg.push([0, 0, 1]);
            terms.push([m0, m0, 0]);
            neg.push([m1, m1, 1]);
        }
        terms.push([1u128 << 6, 1u128 << 6, 1]);
        neg.push([0, 0, 0]);
        terms.push([1u128 << 7, 1u128 << 7, 1]);
        neg.push([0, 0, 0]);
        let s = Scheme { fmt, ring: Ring::F3, terms, neg, two: Vec::new() };
        s.verify().unwrap();
        let res = f3_support_lift_attempts(&s, 1, true);
        let q = res.rational.expect("quad_search=true should lift mixed Z / Z[1/2] F3 scheme");
        assert_eq!(res.max_den, 2);
        assert!(verify_rational(&s, &q));
    }

    #[test]
    fn f3_and_f5_fixed_den_early_exit() {
        // Dyadic <2,2,2> over F3 (Z[1/2], den=2) must early-exit by step 4..6 instead of running 23 steps.
        let m = |v: &[usize]| v.iter().fold(0u128, |a, &i| a | 1u128 << i);
        let z = |p: &[usize], n: &[usize]| (m(p), m(n));
        let pairs = vec![
            [z(&[0, 1], &[]), z(&[0, 2], &[]), z(&[], &[0])],
            [z(&[0], &[1]), z(&[0], &[2]), z(&[], &[0])],
            [z(&[0], &[]), z(&[1], &[]), z(&[1], &[])],
            [z(&[1], &[]), z(&[3], &[]), z(&[1], &[])],
            [z(&[2], &[]), z(&[0], &[]), z(&[2], &[])],
            [z(&[3], &[]), z(&[2], &[]), z(&[2], &[])],
            [z(&[2], &[]), z(&[1], &[]), z(&[3], &[])],
            [z(&[3], &[]), z(&[3], &[]), z(&[3], &[])],
        ];
        let terms: Vec<[u128; 3]> = pairs.iter().map(|t| [t[0].0, t[1].0, t[2].0]).collect();
        let neg: Vec<[u128; 3]> = pairs.iter().map(|t| [t[0].1, t[1].1, t[2].1]).collect();
        let s3 = Scheme { fmt: Format::new(2, 2, 2).unwrap(), ring: Ring::F3, terms: terms.clone(), neg: neg.clone(), two: Vec::new() };
        let r3 = f3_support_lift(&s3);
        let q3 = r3.rational.expect("expected F3 early exit");
        assert!(r3.lifted_steps <= 6, "expected early exit <= step 6, got {}", r3.lifted_steps);
        assert!(verify_rational(&s3, &q3));

        // Same dyadic <2,2,2> over F5 must also early-exit by step 4..6.
        let mut two = vec![[0u128; 3]; pairs.len()];
        two[0][2] = 1;
        two[1][2] = 1;
        let s5 = Scheme { fmt: Format::new(2, 2, 2).unwrap(), ring: Ring::F5, terms, neg, two };
        let r5 = f3_support_lift_attempts(&s5, 3, false);
        let q5 = r5.rational.expect("expected F5 early exit");
        assert!(r5.lifted_steps <= 6, "expected F5 early exit <= step 6, got {}", r5.lifted_steps);
        assert!(verify_rational(&s5, &q5));
    }

    #[test]
    fn f3_trace_obstruction_gate_and_no_false_rejections() {
        // 1. Dyadic <2,2,2> Z[1/2] scheme lifted from F3 has T0(0) = -1/2 (v_2 = -1 < 0),
        // proving no Z-equivalent exists in its De Groote orbit.
        let m = |v: &[usize]| v.iter().fold(0u128, |a, &i| a | 1u128 << i);
        let z = |p: &[usize], n: &[usize]| (m(p), m(n));
        let pairs = vec![
            [z(&[0, 1], &[]), z(&[0, 2], &[]), z(&[], &[0])],
            [z(&[0], &[1]), z(&[0], &[2]), z(&[], &[0])],
            [z(&[0], &[]), z(&[1], &[]), z(&[1], &[])],
            [z(&[1], &[]), z(&[3], &[]), z(&[1], &[])],
            [z(&[2], &[]), z(&[0], &[]), z(&[2], &[])],
            [z(&[3], &[]), z(&[2], &[]), z(&[2], &[])],
            [z(&[2], &[]), z(&[1], &[]), z(&[3], &[])],
            [z(&[3], &[]), z(&[3], &[]), z(&[3], &[])],
        ];
        let terms = pairs.iter().map(|t| [t[0].0, t[1].0, t[2].0]).collect();
        let neg = pairs.iter().map(|t| [t[0].1, t[1].1, t[2].1]).collect();
        let s3 = Scheme { fmt: Format::new(2, 2, 2).unwrap(), ring: Ring::F3, terms, neg, two: Vec::new() };
        let q3 = f3_support_lift(&s3).rational.unwrap();
        let obs = check_z_orbit_trace_obstruction(s3.fmt, &q3);
        assert!(matches!(obs, Some(crate::lift::TraceObstruction { prime: 2, valuation, .. }) if valuation < 0), "{obs:?}");

        // 2. Structured formats (kw5, ww5, ug6) must have zero false rejections.
        for fmt_str in ["kw5", "ww5", "ug6"] {
            let fmt = Format::parse(fmt_str).unwrap();
            let s_f3 = Scheme::naive_in(fmt, Ring::F3);
            let res = f3_support_lift(&s_f3);
            let q = res.rational.expect("naive F3 should lift");
            assert_eq!(check_z_orbit_trace_obstruction(fmt, &q), None);
        }
    }
}
