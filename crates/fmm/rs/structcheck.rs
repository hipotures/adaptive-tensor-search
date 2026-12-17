//! `fmm verify-struct OP N FILE`: independent exact check of a structured scheme (port of the former
//! code/verify_struct_zt.py). The tensor is built here from the matrix definition only; nothing from
//! fmm::scheme is used, so a bug in the search code cannot hide a wrong scheme.
//!
//! OP in ut, gt, st, kt, wt (packed X X^T, flip-cpd generator.py convention) or uu (U*V, both upper
//! triangular): T[alpha, beta, gamma] = sum over j of sign(alpha-entry (i,j)) * sign(beta-entry (k,j))
//! for i <= k, gamma = packed upper index of (i,k).
//! OP = oct (N ignored, use 8): octonion multiplication, T[i, j, k] = coordinate k of e_i e_j, with the
//! product built by Cayley-Dickson doubling (a, b)(c, d) = (ac - conj(d) b, da + b conj(c)) from the reals
//! (`cd_mul`), not from the sign table that the search uses.
//! Accepts fmm ZT text (+,-,0 strings), fmm rational `_q` text (comma-separated fractions, factors
//! split by `|`) and the published flip-cpd format (`m1 = (a1 - a2)(b3)`, `c1 = m1 + 2m3`, 1-based).

use std::collections::HashMap;
use std::ops::{Add, Mul, Neg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q {
    n: i128,
    d: i128,
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn ck(x: Option<i128>) -> i128 {
    x.expect("i128 overflow in exact rational arithmetic")
}

impl Q {
    const ZERO: Q = Q { n: 0, d: 1 };
    const ONE: Q = Q { n: 1, d: 1 };
    fn new(n: i128, d: i128) -> Q {
        let g = gcd(n, d).max(1);
        let s = if d < 0 { -1 } else { 1 };
        Q { n: s * n / g, d: s * d / g }
    }
    fn parse(s: &str) -> Result<Q, String> {
        let s = s.trim();
        let (a, b) = s.split_once('/').unwrap_or((s, "1"));
        let n: i128 = a.trim().trim_start_matches('+').parse().map_err(|e| format!("bad number {s:?}: {e}"))?;
        let d: i128 = b.trim().parse().map_err(|e| format!("bad number {s:?}: {e}"))?;
        if d == 0 {
            return Err(format!("bad number {s:?}: zero denominator"));
        }
        Ok(Q::new(n, d))
    }
}

impl Add for Q {
    type Output = Q;
    fn add(self, o: Q) -> Q {
        let g = gcd(self.d, o.d);
        Q::new(ck(ck(self.n.checked_mul(o.d / g)).checked_add(ck(o.n.checked_mul(self.d / g)))), ck((self.d / g).checked_mul(o.d)))
    }
}

impl Neg for Q {
    type Output = Q;
    fn neg(self) -> Q {
        Q { n: -self.n, d: self.d }
    }
}

impl Mul for Q {
    type Output = Q;
    fn mul(self, o: Q) -> Q {
        let g1 = gcd(self.n, o.d).max(1);
        let g2 = gcd(o.n, self.d).max(1);
        Q::new(ck((self.n / g1).checked_mul(o.n / g2)), ck((self.d / g2).checked_mul(o.d / g1)))
    }
}

type Tensor = HashMap<(usize, usize, usize), Q>;

/// Packed index of the pair (i, j) in the upper triangle including the diagonal (row-major).
fn sym_idx(n: usize, i: usize, j: usize) -> usize {
    let (lo, hi) = (i.min(j), i.max(j));
    lo * (2 * n - lo - 1) / 2 + hi
}

/// (parameter index, sign) of entry (r, c) of the structured matrix X of kind g/u/s/w/k, or None when
/// structurally zero (flip-cpd generator.py convention).
fn pol(kind: u8, n: usize, r: usize, c: usize) -> Option<(usize, i128)> {
    let (lo, hi) = (r.min(c), r.max(c));
    match kind {
        b'g' => Some((r * n + c, 1)),
        b'u' => (c >= r).then(|| (sym_idx(n, r, c), 1)),
        b'l' => (c <= r).then(|| (sym_idx(n, lo, hi), 1)),
        b's' => Some((sym_idx(n, lo, hi), 1)),
        b'w' => Some((sym_idx(n, lo, hi), if r <= c { 1 } else { -1 })),
        _ => (r != c).then(|| (lo * (2 * n - lo - 1) / 2 + (hi - lo - 1), if r < c { 1 } else { -1 })),
    }
}

/// Cayley-Dickson product of two vectors of length 2^k over the integers:
/// (a, b)(c, d) = (ac - conj(d) b, da + b conj(c)), conj negating every coordinate but the first.
fn cd_mul(x: &[i128], y: &[i128]) -> Vec<i128> {
    let n = x.len();
    if n == 1 {
        return vec![x[0] * y[0]];
    }
    let h = n / 2;
    let (a, b) = x.split_at(h);
    let (c, d) = y.split_at(h);
    let conj = |v: &[i128]| -> Vec<i128> { v.iter().enumerate().map(|(i, &t)| if i == 0 { t } else { -t }).collect() };
    let (ac, db) = (cd_mul(a, c), cd_mul(&conj(d), b));
    let (da, bc) = (cd_mul(d, a), cd_mul(b, &conj(c)));
    ac.iter().zip(&db).map(|(p, q)| p - q).chain(da.iter().zip(&bc).map(|(p, q)| p + q)).collect()
}

fn build(op: &str, n: usize) -> Result<Tensor, String> {
    let sym = |i: usize, j: usize| sym_idx(n, i, j);
    let mut t: HashMap<(usize, usize, usize), i128> = HashMap::new();
    match op {
        "oct" => {
            let e = |i: usize| -> Vec<i128> { (0..8).map(|k| (k == i) as i128).collect() };
            for i in 0..8 {
                for j in 0..8 {
                    for (k, &v) in cd_mul(&e(i), &e(j)).iter().enumerate() {
                        if v != 0 {
                            t.insert((i, j, k), v);
                        }
                    }
                }
            }
        }
        "ut" | "gt" | "st" | "kt" | "wt" => {
            let kind = op.as_bytes()[0];
            let pol = |r: usize, c: usize| pol(kind, n, r, c);
            for i in 0..n {
                for k in i..n {
                    for j in 0..n {
                        if let (Some(pa), Some(pb)) = (pol(i, j), pol(k, j)) {
                            *t.entry((pa.0, pb.0, sym(i, k))).or_default() += pa.1 * pb.1;
                        }
                    }
                }
            }
        }
        "uu" => {
            for i in 0..n {
                for j in i..n {
                    for k in j..n {
                        *t.entry((sym(i, j), sym(j, k), sym(i, k))).or_default() += 1;
                    }
                }
            }
        }
        "lie" => {
            for i in 0..n {
                for k in (i + 1)..n {
                    let (c, _) = pol(b'k', n, i, k).unwrap();
                    for j in 0..n {
                        if j == i || j == k { continue; }
                        let (a1, sa1) = pol(b'k', n, i, j).unwrap();
                        let (b1, sb1) = pol(b'k', n, j, k).unwrap();
                        *t.entry((a1, b1, c)).or_default() += sa1 * sb1;
                        *t.entry((b1, a1, c)).or_default() -= sa1 * sb1;
                    }
                }
            }
        }
        s if s.len() == 2 && s.bytes().all(|b| matches!(b, b'g' | b'u' | b'l' | b's' | b'k' | b'w')) => {
            let (ka, kb) = (s.as_bytes()[0], s.as_bytes()[1]);
            for i in 0..n {
                for j in 0..n {
                    if let Some((a, sa)) = pol(ka, n, i, j) {
                        for k in 0..n {
                            if let Some((b, sb)) = pol(kb, n, j, k) {
                                *t.entry((a, b, i * n + k)).or_default() += sa * sb;
                            }
                        }
                    }
                }
            }
        }
        _ => return Err(format!("unsupported op {op:?}")),
    }
    Ok(t.into_iter().filter(|e| e.1 != 0).map(|(k, v)| (k, Q::new(v, 1))).collect())
}

/// Signed terms of a linear form such as `1/2a1 - a3 + 2a10` (variable letter `var`, 1-based index).
fn linear(expr: &str, var: char, dim: usize) -> Result<Vec<Q>, String> {
    let mut v = vec![Q::ZERO; dim];
    let s: String = expr.chars().filter(|c| !c.is_whitespace()).collect();
    let mut start = 0;
    let bytes = s.as_bytes();
    for p in 1..=bytes.len() {
        if p == bytes.len() || ((bytes[p] == b'+' || bytes[p] == b'-') && bytes[p - 1] != b'/') {
            let term = &s[start..p];
            start = p;
            if term.is_empty() {
                continue;
            }
            let (sign, body) = match term.as_bytes()[0] {
                b'-' => (-1, &term[1..]),
                b'+' => (1, &term[1..]),
                _ => (1, term),
            };
            if body == "0" {
                continue;
            }
            let at = body.find(var).ok_or_else(|| format!("term {term:?} has no {var}"))?;
            let coef = if at == 0 { Q::ONE } else { Q::parse(&body[..at])? };
            let idx: usize = body[at + 1..].parse().map_err(|e| format!("term {term:?}: {e}"))?;
            if idx == 0 || idx > dim {
                return Err(format!("term {term:?}: index out of range 1..{dim}"));
            }
            let c = if sign < 0 { -coef } else { coef };
            v[idx - 1] = v[idx - 1] + c;
        }
    }
    Ok(v)
}

fn parse_published(text: &str, dims: [usize; 3]) -> Result<Vec<[Vec<Q>; 3]>, String> {
    let mut ms: Vec<(usize, Vec<Q>, Vec<Q>)> = Vec::new();
    let mut c_lines: Vec<(usize, &str)> = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        let Some((lhs, rhs)) = l.split_once('=') else { continue };
        let lhs = lhs.trim();
        let num = |s: &str| s[1..].parse::<usize>().ok();
        if lhs.starts_with('m') && let Some(r) = num(lhs) {
            // `(A-form)(B-form)`: first group up to the first ')', second group up to the last ')'.
            let rhs = rhs.trim();
            let a_end = rhs.find(')').ok_or("missing ')'")?;
            let a = rhs[..a_end].trim().strip_prefix('(').ok_or("missing '('")?;
            let rest = rhs[a_end + 1..].trim();
            let b = rest.strip_prefix('(').and_then(|x| x.strip_suffix(')')).ok_or("bad second factor")?;
            ms.push((r, linear(a, 'a', dims[0])?, linear(b, 'b', dims[1])?));
        } else if lhs.starts_with('c') && let Some(g) = num(lhs) {
            c_lines.push((g, rhs));
        }
    }
    ms.sort_by_key(|m| m.0);
    let rank = ms.last().map_or(0, |m| m.0);
    let mut cs: HashMap<usize, Vec<Q>> = HashMap::new();
    for (g, rhs) in c_lines {
        cs.insert(g, linear(rhs, 'm', rank)?);
    }
    Ok(ms
        .into_iter()
        .map(|(r, a, b)| {
            let w = (0..dims[2]).map(|g| cs.get(&(g + 1)).and_then(|c| c.get(r - 1)).copied().unwrap_or(Q::ZERO)).collect();
            [a, b, w]
        })
        .collect())
}

fn parse_fmm(text: &str) -> Result<Vec<[Vec<Q>; 3]>, String> {
    let mut terms = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with("shape=") {
            continue;
        }
        let Some((_, rest)) = l.split_once(':') else { continue };
        let f: Vec<Vec<Q>> = if rest.contains('|') {
            rest.split('|').map(|s| s.trim().split(',').map(Q::parse).collect::<Result<_, _>>()).collect::<Result<_, _>>()?
        } else {
            rest.split_whitespace()
                .map(|s| {
                    s.chars()
                        .map(|ch| match ch {
                            '+' => Ok(Q::ONE),
                            '-' => Ok(-Q::ONE),
                            '0' => Ok(Q::ZERO),
                            _ => Err(format!("bad ZT character {ch:?}")),
                        })
                        .collect()
                })
                .collect::<Result<_, _>>()?
        };
        let [a, b, c]: [Vec<Q>; 3] = f.try_into().map_err(|_| format!("expected 3 factors: {l}"))?;
        terms.push([a, b, c]);
    }
    Ok(terms)
}

/// `fmm struct-symmetry OP N`: lists the signed-permutation symmetries of a structured tensor whose three
/// modes all have the packed pair basis {(x,y): x <= y} (ops st, ut, wt, uu). A candidate is
/// (sigma, pi, d): sigma permutes the three modes, pi permutes the matrix indices 0..n-1, d in {+-1}^n;
/// basis pair (x,y) maps to sorted(pi x, pi y) with sign d_x d_y in every mode. The candidate is a
/// symmetry when the transformed entry set equals the tensor exactly. Exhaustive: 6 * n! * 2^n candidates.
pub fn symmetry_main(args: &[String]) -> i32 {
    let [op, n] = args else {
        eprintln!("usage: fmm struct-symmetry OP N   (OP in st, ut, wt, uu)");
        return 2;
    };
    if !["st", "ut", "wt", "uu"].contains(&op.as_str()) {
        eprintln!("struct-symmetry: OP must be st, ut, wt or uu (all modes in the packed pair basis)");
        return 2;
    }
    let n: usize = match n.parse() {
        Ok(v) if (2..=7).contains(&v) => v,
        _ => {
            eprintln!("struct-symmetry: N must be 2..7");
            return 2;
        }
    };
    let t = match build(op, n) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("struct-symmetry: {e}");
            return 2;
        }
    };
    let sym = |i: usize, j: usize| {
        let (lo, hi) = (i.min(j), i.max(j));
        lo * (2 * n - lo - 1) / 2 + hi
    };
    let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
    let entries: Vec<([usize; 3], i128)> = t.iter().map(|(&(a, b, c), q)| ([a, b, c], q.n)).collect();
    assert!(t.values().all(|q| q.d == 1), "tensor entries must be integers");
    let sigmas: [[usize; 3]; 6] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [1, 0, 2], [0, 2, 1], [2, 1, 0]];
    let names = ["id", "cyc(012)", "cyc(021)", "swap01", "swap12", "swap02"];
    // all permutations of 0..n
    let mut perms: Vec<Vec<usize>> = Vec::new();
    let mut p: Vec<usize> = (0..n).collect();
    loop {
        perms.push(p.clone());
        let Some(i) = (0..n - 1).rev().find(|&i| p[i] < p[i + 1]) else { break };
        let j = (i + 1..n).rev().find(|&j| p[j] > p[i]).unwrap();
        p.swap(i, j);
        p[i + 1..].reverse();
    }
    let mut found: Vec<(usize, Vec<usize>, u32)> = Vec::new();
    let mut count_by_sigma = [0usize; 6];
    let mut map = vec![(0usize, 0i128); pairs.len()];
    for perm in &perms {
        for dmask in 0u32..(1 << n) {
            let d = |x: usize| if dmask >> x & 1 == 1 { -1i128 } else { 1 };
            for (k, &(x, y)) in pairs.iter().enumerate() {
                map[k] = (sym(perm[x], perm[y]), d(x) * d(y));
            }
            for (si, s) in sigmas.iter().enumerate() {
                let ok = entries.iter().all(|(idx, v)| {
                    let mut new = [0usize; 3];
                    let mut sign = *v;
                    for m in 0..3 {
                        let (to, sg) = map[idx[m]];
                        new[s[m]] = to;
                        sign *= sg;
                    }
                    t.get(&(new[0], new[1], new[2])).is_some_and(|q| q.n == sign)
                });
                if ok {
                    count_by_sigma[si] += 1;
                    found.push((si, perm.clone(), dmask));
                }
            }
        }
    }
    let total = found.len();
    println!(
        "{op}{n}: nnz={} candidates={} symmetries={total} (as (sigma,pi,d) triples; d and -d act identically, so the acting group has order {})",
        entries.len(),
        6 * perms.len() * (1 << n),
        total / 2
    );
    for (si, name) in names.iter().enumerate() {
        println!("  sigma={name:9} count={}", count_by_sigma[si]);
    }
    let mut shown = 0;
    for (si, perm, dmask) in &found {
        if *dmask & 1 == 0 && !(perm.iter().enumerate().all(|(i, &v)| i == v) && *si == 0) && shown < 24 {
            let signs: String = (0..n).map(|x| if dmask >> x & 1 == 1 { '-' } else { '+' }).collect();
            println!("  example: sigma={} pi={:?} d={signs}", names[*si], perm);
            shown += 1;
        }
    }
    0
}

/// `fmm koszul-bound OP N [MAXDIM]`: Koszul-Young flattening lower bounds (Landsberg-Ottaviani) for the
/// border rank (hence the rank) over C of a structured tensor, or of the n x n matrix multiplication
/// tensor (OP = mm, sanity check: M_2 gives 6). Mode A is projected by a random integer map
/// phi: A -> C^(2p+1); the matrix T_A^{^p}: L^p C^(2p+1) (x) B* -> L^(p+1) C^(2p+1) (x) C has
/// rank <= R * binom(2p,p) for a tensor of rank R, so R >= ceil(rank / binom(2p,p)). The rank is computed
/// modulo the prime 4294967291; a rank mod p never exceeds the rank over Q, so the bound stays valid.
pub fn koszul_main(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("usage: fmm koszul-bound OP N [MAXDIM]   (OP in ut, gt, st, kt, wt, uu, oct, mm)");
        return 2;
    }
    let op = args[0].as_str();
    let n: usize = args[1].parse().unwrap_or(0);
    let maxdim: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3000);
    let ent: Vec<([usize; 3], i128)> = if op == "mm" {
        let mut v = Vec::new();
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    v.push(([i * n + j, j * n + k, k * n + i], 1));
                }
            }
        }
        v
    } else {
        match build(op, n) {
            Ok(t) => t.iter().map(|(&(a, b, c), q)| ([a, b, c], q.n)).collect(),
            Err(e) => {
                eprintln!("koszul-bound: {e}");
                return 2;
            }
        }
    };
    const P: u64 = 4_294_967_291;
    let md = |v: i128| (v.rem_euclid(P as i128)) as u64;
    let dims: Vec<usize> = (0..3).map(|m| ent.iter().map(|e| e.0[m] + 1).max().unwrap_or(0)).collect();
    let binom = |a: usize, b: usize| -> usize { (0..b).fold(1usize, |acc, i| acc * (a - i) / (i + 1)) };
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % P
    };
    let mut best = 0usize;
    println!("{op}{n}: dims={dims:?} nnz={}", ent.len());
    for ma in 0..3 {
        let (mb, mc) = ((ma + 1) % 3, (ma + 2) % 3);
        let (da, db, dc) = (dims[ma], dims[mb], dims[mc]);
        let mut p = 0;
        while 2 * p + 1 <= da && binom(2 * p + 1, p) * db.max(dc) <= maxdim {
            let k = 2 * p + 1;
            let subs = |q: usize| -> Vec<u32> { (0u32..1 << k).filter(|s| s.count_ones() as usize == q).collect() };
            let (sp, sq) = (subs(p), subs(p + 1));
            let mut idx = vec![0usize; 1 << k];
            for (i, &s) in sq.iter().enumerate() {
                idx[s as usize] = i;
            }
            let mut rank = 0;
            for _trial in 0..2 {
                let phi: Vec<Vec<u64>> = (0..k).map(|_| (0..da).map(|_| next()).collect()).collect();
                let mut sl = vec![vec![0u64; db * dc]; k];
                for (e, v) in &ent {
                    let v = md(*v);
                    for j in 0..k {
                        let x = &mut sl[j][e[mb] * dc + e[mc]];
                        *x = (*x + phi[j][e[ma]] * v % P) % P;
                    }
                }
                let (rows, cols) = (sq.len() * dc, sp.len() * db);
                let mut m = vec![vec![0u64; cols]; rows];
                for (si, &s) in sp.iter().enumerate() {
                    for j in 0..k {
                        if s >> j & 1 == 1 {
                            continue;
                        }
                        let neg = (s & ((1 << j) - 1)).count_ones() % 2 == 1;
                        let t = idx[(s | 1 << j) as usize];
                        for b in 0..db {
                            for c in 0..dc {
                                let v = sl[j][b * dc + c];
                                let v = if neg { (P - v) % P } else { v };
                                let x = &mut m[t * dc + c][si * db + b];
                                *x = (*x + v) % P;
                            }
                        }
                    }
                }
                rank = rank.max(rank_mod(m, P));
            }
            let den = binom(2 * p, p);
            let bound = rank.div_ceil(den);
            best = best.max(bound);
            println!("  modeA={ma} p={p} matrix={}x{} rank={rank} /binom={den} -> bound {bound}", sq.len() * dc, sp.len() * db);
            p += 1;
        }
    }
    println!("{op}{n}: best Koszul-Young lower bound (border rank over C) = {best}");
    0
}

fn rank_mod(mut m: Vec<Vec<u64>>, p: u64) -> usize {
    let pw = |mut b: u64, mut e: u64| {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = r * b % p;
            }
            b = b * b % p;
            e >>= 1;
        }
        r
    };
    let (rows, cols) = (m.len(), m.first().map_or(0, |r| r.len()));
    let mut r = 0;
    for c in 0..cols {
        let Some(piv) = (r..rows).find(|&i| m[i][c] != 0) else { continue };
        m.swap(r, piv);
        let inv = pw(m[r][c], p - 2);
        let prow: Vec<u64> = m[r].iter().map(|&x| x * inv % p).collect();
        for i in r + 1..rows {
            let f = m[i][c];
            if f != 0 {
                for (x, &y) in m[i][c..].iter_mut().zip(&prow[c..]) {
                    *x = (*x + (p - f) * y) % p;
                }
            }
        }
        r += 1;
        if r == rows {
            break;
        }
    }
    r
}

fn kind_dim(k: u8, n: usize) -> usize {
    match k {
        b'g' => n * n,
        b'k' => n * (n - 1) / 2,
        _ => n * (n + 1) / 2,
    }
}

fn mode_dims(op: &str, n: usize) -> [usize; 3] {
    let s = n * (n + 1) / 2;
    let b = op.as_bytes();
    if op == "oct" {
        [8, 8, 8]
    } else if op == "uu" {
        [s, s, s]
    } else if op == "lie" {
        let dk = n * n.saturating_sub(1) / 2;
        [dk, dk, dk]
    } else if b.len() == 2 && b[1] == b't' {
        let d = kind_dim(b[0], n);
        [d, d, s]
    } else if b.len() == 2 {
        [kind_dim(b[0], n), kind_dim(b[1], n), n * n]
    } else {
        [s, s, s]
    }
}

/// Parses an fmm (ZT or `_q`) or published flip-cpd scheme text into rank-one terms [u, v, w].
fn load_terms(op: &str, n: usize, text: &str) -> Result<Vec<[Vec<Q>; 3]>, String> {
    let published = text.lines().any(|l| {
        let l = l.trim_start();
        l.starts_with("m1") && l[2..].trim_start().starts_with('=')
    });
    if published { parse_published(text, mode_dims(op, n)) } else { parse_fmm(text) }
}

fn lcm(a: i128, b: i128) -> i128 {
    ck((a / gcd(a, b)).checked_mul(b))
}

/// `fmm emit-lean OP N SCHEME.txt NAME`: prints a Lean 4 module (core library only, no Mathlib) for the
/// `StructuredMM` library of github.com/hipotures/conjectures. Each rational term u (x) v (x) w is written
/// as c * U (x) V (x) W with integer U = du*u, V = dv*v, W = dw*w (du, dv, dw = lcm of the factor's
/// denominators) and c = D / (du*dv*dw), D = lcm over terms of du*dv*dw. The module states, and the kernel
/// checks by `decide`, that the sum of the terms equals D * T, where T (StructuredMM.Basic) is built from
/// the matrix definition alone. Nothing from this program enters the statement except the term list.
pub fn lean_main(args: &[String]) -> i32 {
    let [op, n, path, name] = args else {
        eprintln!("usage: fmm emit-lean OP N SCHEME.txt LEAN_NAME   (OP in st, ut, wt, kt, gt, uu, oct, or a product XY with X, Y in g, u, s, w, k)");
        return 2;
    };
    let run = || -> Result<String, String> {
        let n: usize = n.parse().map_err(|e| format!("N: {e}"))?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let terms = load_terms(op, n, &text)?;
        let [da, db, dc] = mode_dims(op, n);
        for t in &terms {
            if t[0].len() != da || t[1].len() != db || t[2].len() != dc {
                return Err(format!("factor lengths {}/{}/{} do not match modes {da}/{db}/{dc}", t[0].len(), t[1].len(), t[2].len()));
            }
        }
        let oct = op == "oct";
        // Lean `StructuredMM.Kind` of a flip-cpd matrix-kind letter (lower triangular `l` has none).
        let lean_kind = |b: u8| -> Option<&'static str> {
            match b {
                b'g' => Some(".general"),
                b'u' => Some(".upper"),
                b's' => Some(".symm"),
                b'w' => Some(".skewDiag"),
                b'k' => Some(".skew"),
                _ => None,
            }
        };
        // Two-letter product X(a) * Y(b) with all n^2 outputs (`StructuredMM.Product`, `TP`).
        let prod = match op.as_bytes() {
            [a, b] if *b != b't' && op != "uu" => match (lean_kind(*a), lean_kind(*b)) {
                (Some(ka), Some(kb)) => Some(format!("{ka} {kb}")),
                _ => return Err(format!("unsupported op {op:?} (no Lean kind for one of its letters)")),
            },
            _ => None,
        };
        let (kind, tr) = match op.as_str() {
            _ if prod.is_some() => ("", false),
            "oct" => ("", false),
            "st" => (".symm", true),
            "ut" => (".upper", true),
            "uu" => (".upper", false),
            "wt" => (".skewDiag", true),
            "kt" => (".skew", true),
            "gt" => (".general", true),
            _ => return Err(format!("unsupported op {op:?}")),
        };
        let den = |f: &Vec<Q>| f.iter().fold(1i128, |acc, q| lcm(acc, q.d));
        let dens: Vec<[i128; 3]> = terms.iter().map(|t| [den(&t[0]), den(&t[1]), den(&t[2])]).collect();
        let d_all = dens.iter().fold(1i128, |acc, d| lcm(acc, ck(ck(d[0].checked_mul(d[1])).checked_mul(d[2]))));
        let sparse = |f: &Vec<Q>, d: i128| -> String {
            let e: Vec<String> = f
                .iter()
                .enumerate()
                .filter(|(_, q)| q.n != 0)
                .map(|(i, q)| format!("({i}, {})", ck(q.n.checked_mul(d / q.d))))
                .collect();
            format!("[{}]", e.join(", "))
        };
        let rank = terms.len();
        let file = std::path::Path::new(path).file_name().map_or(path.clone(), |f| f.to_string_lossy().into_owned());
        let ring = if d_all == 1 { "ℤ".to_string() } else { format!("ℤ[1/{d_all}]") };
        let lib = if oct { "OctonionMM" } else { "StructuredMM" };
        let label = if oct { op.to_string() } else { format!("{op}{n}") };
        // An F3 scheme (`# field=F3`, entries 0, 1, -1) is certified modulo 3 (`IsSchemeMod`).
        let f3 = oct && text.lines().any(|l| l.trim() == "# field=F3");
        if f3 && d_all != 1 {
            return Err("F3 scheme with denominators".into());
        }
        let tn = if prod.is_some() { "TP" } else { "T" };
        let what = if f3 {
            format!("# `{label}`: rank {rank} over 𝔽₃\n\nGenerated by `fmm emit-lean {op} {n} {file} {name}`.\nThe {rank} terms `c • u ⊗ v ⊗ w` below (entries 0, ±1) sum to `T` modulo 3 in every entry,\nso over 𝔽₃ the tensor `T` has rank at most {rank}. The kernel checks every entry.\n-/")
        } else {
            format!("# `{label}`: rank {rank} over {ring}\n\nGenerated by `fmm emit-lean {op} {n} {file} {name}`.\nThe sum of the {rank} integer terms `c • u ⊗ v ⊗ w` below equals `{d_all} • {tn}`, so over ℚ\n`{tn} = ∑ (c / {d_all}) • u ⊗ v ⊗ w` has rank at most {rank}. The kernel checks every entry.\n-/")
        };
        let targs = match &prod {
            Some(kk) => format!("{n} {kk} "),
            None if oct => String::new(),
            None => format!("{n} {kind} {tr} "),
        };
        let (tname, sname, module) = if prod.is_some() { ("TP", "IsSchemeP", "Product") } else { ("T", "IsScheme", "Basic") };
        let (pred, suffix) = if f3 { (format!("IsSchemeMod {da} {db} {dc} 3"), "_mod3") } else { (format!("{sname} {targs}{da} {db} {dc} {d_all}"), "") };
        let mut o = format!(
            "import {lib}.{module}\n\n/-!\n{what}\n\nnamespace {lib}\n\n/-- The {rank} terms `⟨c, u, v, w⟩` (sparse factors: `(index, coefficient)`). -/\ndef {name} : List Term := [\n"
        );
        let rows: Vec<String> = terms
            .iter()
            .zip(&dens)
            .map(|(t, d)| {
                let c = d_all / ck(ck(d[0].checked_mul(d[1])).checked_mul(d[2]));
                format!("  ⟨{c}, {}, {}, {}⟩", sparse(&t[0], d[0]), sparse(&t[1], d[1]), sparse(&t[2], d[2]))
            })
            .collect();
        o += &rows.join(",\n");
        // One kernel check per output entry gamma keeps the kernel's reduction cache (peak memory) small.
        o += "]\n\n";
        for g in 0..dc {
            o += &format!(
                "theorem {name}_out{g} : ∀ α, α < {da} → ∀ β, β < {db} →\n    {} := by decide +kernel\n\n",
                if f3 { format!("(eval {name} α β {g} - T α β {g}) % 3 = 0") } else { format!("eval {name} α β {g} = {d_all} * {tname} {targs}α β {g}") }
            );
        }
        let cases: String = (0..dc).map(|g| format!("  | {g}, _ => exact {name}_out{g}\n")).collect();
        o += &format!(
            "theorem {name}_isScheme : {pred} {name} := by\n  refine ⟨by decide +kernel, ?_⟩\n  intro γ hγ\n  match γ, hγ with\n{cases}  | _ + {dc}, h => exact absurd h (by omega)\n\ntheorem"
        );
        o += &format!(
            " {label}_rank_le_{rank}{suffix} :\n    ∃ s : List Term, s.length = {rank} ∧ {pred} s :=\n  ⟨{name}, rfl, {name}_isScheme⟩\n\nend {lib}\n"
        );
        Ok(o)
    };
    match run() {
        Ok(s) => {
            print!("{s}");
            0
        }
        Err(e) => {
            eprintln!("emit-lean: {e}");
            2
        }
    }
}

/// `fmm to-f3 OP N SCHEME.txt`: converts a verified integer/3-adic-integral scheme (e.g. a published
/// flip-cpd file) into an `fmm` F3 scheme text (`0/+/-` mod 3) printed to stdout.
pub fn to_f3_main(args: &[String]) -> i32 {
    let [op, n, path] = args else {
        eprintln!("usage: fmm to-f3 OP N SCHEME.txt");
        return 2;
    };
    let run = || -> Result<String, String> {
        let n: usize = n.parse().map_err(|e| format!("N: {e}"))?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let terms = load_terms(op, n, &text)?;
        let mut o = format!("# name={op}{n}_pub_f3\n# rank={}\n# field=F3\nshape={op}{n}\n", terms.len());
        let mod3 = |q: Q| -> Result<char, String> {
            let d = q.d.rem_euclid(3);
            if d == 0 {
                return Err(format!("denominator {} divisible by 3", q.d));
            }
            let r = (q.n * d).rem_euclid(3); // d^-1 == d mod 3 for d in {1, 2}
            Ok(match r {
                0 => '0',
                1 => '+',
                _ => '-',
            })
        };
        for (i, t) in terms.iter().enumerate() {
            let mut parts = Vec::with_capacity(3);
            for f in t {
                let mut s = String::with_capacity(f.len());
                for &q in f {
                    s.push(mod3(q)?);
                }
                parts.push(s);
            }
            o.push_str(&format!("{i}: {} {} {}\n", parts[0], parts[1], parts[2]));
        }
        Ok(o)
    };
    match run() {
        Ok(s) => {
            print!("{s}");
            0
        }
        Err(e) => {
            eprintln!("to-f3: {e}");
            2
        }
    }
}

/// `fmm block6 OP RING DIAG3 GG3`: embeds verified 3x3 schemes into a 2x(3x3) block 6x6 warm start
/// for `gt` (114), `ug` (114), or `kg` (152) in `RING` (`f2`, `zt`, `f3`).
pub fn block6_main(args: &[String]) -> i32 {
    let [op, ring_s, diag_p, gg_p] = args else {
        eprintln!("usage: fmm block6 (gt|ug|kg) (f2|zt|f3) DIAG3.txt GG3.txt");
        return 2;
    };
    let run = || -> Result<String, String> {
        let ring = fmm::scheme::Ring::parse(ring_s)?;
        let d_terms = load_terms(op, 3, &std::fs::read_to_string(diag_p).map_err(|e| format!("{diag_p}: {e}"))?)?;
        let g_terms = load_terms("gg", 3, &std::fs::read_to_string(gg_p).map_err(|e| format!("{gg_p}: {e}"))?)?;
        let dims = mode_dims(op, 6);
        let g6 = |bi: usize, bj: usize, r: usize, c: usize| (bi * 3 + r) * 6 + (bj * 3 + c);
        let u6 = |bi: usize, bj: usize, r: usize, c: usize| {
            let (rr, cc) = (bi * 3 + r, bj * 3 + c);
            fmm::scheme::ut_idx(6, rr, cc)
        };
        let k6 = |bi: usize, bj: usize, r: usize, c: usize| -> (usize, i128) {
            let (rr, cc) = (bi * 3 + r, bj * 3 + c);
            if rr < cc { (rr * (11 - rr) / 2 + (cc - rr - 1), 1) } else { (cc * (11 - cc) / 2 + (rr - cc - 1), -1) }
        };
        let u3_pair = |idx: usize| fmm::scheme::ut_pair(3, idx);
        let k3_pair = |idx: usize| -> (usize, usize) { [(0, 1), (0, 2), (1, 2)][idx] };

        let mut out: Vec<[Vec<Q>; 3]> = Vec::new();
        let mut push_mapped = |src: &[[Vec<Q>; 3]],
                               fa: &dyn Fn(usize) -> (usize, i128),
                               fb: &dyn Fn(usize) -> (usize, i128),
                               fc: &dyn Fn(usize) -> (usize, i128)| {
            for [a, b, c] in src {
                let mut va = vec![Q::ZERO; dims[0]];
                let mut vb = vec![Q::ZERO; dims[1]];
                let mut vc = vec![Q::ZERO; dims[2]];
                for (i, &q) in a.iter().enumerate() {
                    if q.n != 0 { let (j, s) = fa(i); va[j] = va[j] + Q::new(q.n * s, q.d); }
                }
                for (i, &q) in b.iter().enumerate() {
                    if q.n != 0 { let (j, s) = fb(i); vb[j] = vb[j] + Q::new(q.n * s, q.d); }
                }
                for (i, &q) in c.iter().enumerate() {
                    if q.n != 0 { let (j, s) = fc(i); vc[j] = vc[j] + Q::new(q.n * s, q.d); }
                }
                out.push([va, vb, vc]);
            }
        };

        match op.as_str() {
            "gt" => {
                for bi in 0..2 {
                    for b in 0..2 {
                        push_mapped(
                            &d_terms,
                            &|i| (g6(bi, b, i / 3, i % 3), 1),
                            &|i| (g6(bi, b, i / 3, i % 3), 1),
                            &|i| { let (r, c) = u3_pair(i); (u6(bi, bi, r, c), 1) },
                        );
                    }
                }
                for b in 0..2 {
                    push_mapped(
                        &g_terms,
                        &|i| (g6(0, b, i / 3, i % 3), 1),
                        &|i| (g6(1, b, i % 3, i / 3), 1), // G_{1,b}^T
                        &|i| (u6(0, 1, i / 3, i % 3), 1),
                    );
                }
            }
            "ug" => {
                for bi in 0..2 {
                    for bj in 0..2 {
                        push_mapped(
                            &d_terms,
                            &|i| { let (r, c) = u3_pair(i); (u6(bi, bi, r, c), 1) },
                            &|i| (g6(bi, bj, i / 3, i % 3), 1),
                            &|i| (g6(bi, bj, i / 3, i % 3), 1),
                        );
                    }
                }
                for bj in 0..2 {
                    push_mapped(
                        &g_terms,
                        &|i| (u6(0, 1, i / 3, i % 3), 1),
                        &|i| (g6(1, bj, i / 3, i % 3), 1),
                        &|i| (g6(0, bj, i / 3, i % 3), 1),
                    );
                }
            }
            "kg" => {
                for bi in 0..2 {
                    for bj in 0..2 {
                        push_mapped(
                            &d_terms,
                            &|i| { let (r, c) = k3_pair(i); k6(bi, bi, r, c) },
                            &|i| (g6(bi, bj, i / 3, i % 3), 1),
                            &|i| (g6(bi, bj, i / 3, i % 3), 1),
                        );
                    }
                }
                for bj in 0..2 {
                    push_mapped(
                        &g_terms,
                        &|i| k6(0, 1, i / 3, i % 3),
                        &|i| (g6(1, bj, i / 3, i % 3), 1),
                        &|i| (g6(0, bj, i / 3, i % 3), 1),
                    );
                    push_mapped(
                        &g_terms,
                        &|i| { let (idx, sg) = k6(0, 1, i % 3, i / 3); (idx, -sg) }, // -K01^T
                        &|i| (g6(0, bj, i / 3, i % 3), 1),
                        &|i| (g6(1, bj, i / 3, i % 3), 1),
                    );
                }
            }
            _ => return Err(format!("unsupported block6 op {op:?}")),
        }

        let fmt = fmm::scheme::Format::parse(&format!("{op}6"))?;
        let mut terms = Vec::with_capacity(out.len());
        let mut neg = if ring.is_signed() { Vec::with_capacity(out.len()) } else { Vec::new() };
        for [a, b, c] in &out {
            let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
            for (d, v) in [a, b, c].iter().enumerate() {
                for (i, &q) in v.iter().enumerate() {
                    if q.n == 0 { continue; }
                    match ring {
                        fmm::scheme::Ring::F2 => {
                            if q.d % 2 == 0 { return Err(format!("even denominator {} for F2", q.d)); }
                            if q.n.rem_euclid(2) != 0 { tp[d] |= 1u128 << i; }
                        }
                        fmm::scheme::Ring::ZT => {
                            if q.d != 1 || q.n.abs() > 1 { return Err(format!("non-ternary entry {}/{} for ZT", q.n, q.d)); }
                            if q.n > 0 { tp[d] |= 1u128 << i; } else { tn[d] |= 1u128 << i; }
                        }
                        fmm::scheme::Ring::F5 => return Err("block6 does not emit F5 schemes".into()),
                        fmm::scheme::Ring::F3 => {
                            let dd = q.d.rem_euclid(3);
                            if dd == 0 { return Err(format!("denominator {} divisible by 3", q.d)); }
                            match (q.n * dd).rem_euclid(3) {
                                1 => tp[d] |= 1u128 << i,
                                2 => tn[d] |= 1u128 << i,
                                _ => {}
                            }
                        }
                    }
                }
            }
            terms.push(tp);
            if ring.is_signed() { neg.push(tn); }
        }
        let s = fmm::scheme::Scheme { fmt, ring, terms, neg, two: Vec::new() };
        s.verify()?;
        Ok(s.to_text(&format!("{op}6_block_r{}", s.rank()), "fmm block6"))
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("block6: {e}"); 2 }
    }
}

/// Parses a Lille Maple `MxNxP_tensor.mpl` (`TriadSet([Triad([Matrix(m,n), Matrix(n,p), Matrix(p,m)])...])`)
/// into rank `r` `<m,n,p>` terms `[A(m*n), B(n*p), C(m*p)]` and verifies exact `<m,n,p>` Brent equations over Q.
fn parse_triadset_mpl(m: usize, n: usize, p: usize, text: &str) -> Result<Vec<[Vec<Q>; 3]>, String> {
    let Some(tpos) = text.find("TriadSet(") else { return Err("missing TriadSet(".into()); };
    let mut rest = &text[tpos..];
    let mut mats: Vec<(usize, usize, Vec<Q>)> = Vec::new();
    while let Some(pos) = rest.find("Matrix(") {
        rest = &rest[pos + 7..];
        let Some(c1) = rest.find(',') else { return Err("bad Matrix header".into()); };
        let rows: usize = rest[..c1].trim().parse().map_err(|e| format!("rows: {e}"))?;
        rest = &rest[c1 + 1..];
        let Some(c2) = rest.find(',') else { return Err("bad Matrix header".into()); };
        let cols: usize = rest[..c2].trim().parse().map_err(|e| format!("cols: {e}"))?;
        rest = &rest[c2 + 1..];
        let Some(s0) = rest.find("[[") else { return Err("missing [[".into()); };
        let Some(e0) = rest[s0..].find("]]") else { return Err("missing ]]".into()); };
        let body = &rest[s0 + 2..s0 + e0];
        let mut flat = Vec::with_capacity(rows * cols);
        for row_s in body.split("],[") {
            for tok in row_s.split(',') {
                flat.push(Q::parse(tok.trim())?);
            }
        }
        if flat.len() != rows * cols {
            return Err(format!("flat len {} != {}*{}", flat.len(), rows, cols));
        }
        mats.push((rows, cols, flat));
        rest = &rest[s0 + e0 + 2..];
    }
    if mats.is_empty() || mats.len() % 3 != 0 {
        return Err(format!("expected 3*r Matrix(...) entries, got {}", mats.len()));
    }
    let (da, db, dc) = (m * n, n * p, m * p);
    let mut terms = Vec::with_capacity(mats.len() / 3);
    for ch in mats.chunks(3) {
        if (ch[0].0, ch[0].1) != (m, n) || (ch[1].0, ch[1].1) != (n, p) || (ch[2].0, ch[2].1) != (p, m) {
            return Err(format!("unexpected Triad dims {:?} {:?} {:?} for <{m},{n},{p}>", (ch[0].0, ch[0].1), (ch[1].0, ch[1].1), (ch[2].0, ch[2].1)));
        }
        let a = ch[0].2.clone();
        let b = ch[1].2.clone();
        let mut c = vec![Q::ZERO; dc];
        for k in 0..p {
            for i in 0..m {
                c[i * p + k] = ch[2].2[k * m + i];
            }
        }
        terms.push([a, b, c]);
    }
    let mut got = vec![Q::ZERO; da * db * dc];
    for [a, b, c] in &terms {
        for (ia, &qa) in a.iter().enumerate() {
            if qa.n == 0 { continue; }
            for (ib, &qb) in b.iter().enumerate() {
                if qb.n == 0 { continue; }
                let qab = qa * qb;
                let base = (ia * db + ib) * dc;
                for (ic, &qc) in c.iter().enumerate() {
                    if qc.n != 0 { got[base + ic] = got[base + ic] + qab * qc; }
                }
            }
        }
    }
    for i in 0..m {
        for j in 0..n {
            for k in 0..p {
                let idx = ((i * n + j) * db + (j * p + k)) * dc + (i * p + k);
                got[idx] = got[idx] + (-Q::ONE);
            }
        }
    }
    let bad = got.iter().filter(|q| q.n != 0).count();
    if bad != 0 {
        return Err(format!("TriadSet <{m},{n},{p}> Brent equations failed at {bad} entries"));
    }
    Ok(terms)
}

fn parse_lrp_3x3x6(text: &str) -> Result<Vec<[Vec<Q>; 3]>, String> {
    parse_triadset_mpl(3, 3, 6, text)
}

/// `fmm mpl-to-f3 M N P FILE.mpl`: verifies a Lille `TriadSet` `<M,N,P>` scheme over Q,
/// reduces it mod 3 (scaling any term whose factor has a denominator divisible by 3 if needed is not
/// attempted; returns an error if 3 divides a denominator), verifies mod 3, and prints F3 scheme text.
pub fn mpl_to_f3_main(args: &[String]) -> i32 {
    let [ms, ns, ps, path] = args else {
        eprintln!("usage: fmm mpl-to-f3 M N P FILE.mpl");
        return 2;
    };
    let run = || -> Result<String, String> {
        let m: usize = ms.parse().map_err(|e| format!("M: {e}"))?;
        let n: usize = ns.parse().map_err(|e| format!("N: {e}"))?;
        let p: usize = ps.parse().map_err(|e| format!("P: {e}"))?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let raw = parse_triadset_mpl(m, n, p, &text)?;
        let fmt = fmm::scheme::Format::new(m, n, p)?;
        let (mut terms, mut neg) = (Vec::with_capacity(raw.len()), Vec::with_capacity(raw.len()));
        for [a, b, c] in &raw {
            let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
            for (d, v) in [a, b, c].iter().enumerate() {
                for (i, &q) in v.iter().enumerate() {
                    if q.n == 0 { continue; }
                    let dd = q.d.rem_euclid(3);
                    if dd == 0 { return Err(format!("denominator {} divisible by 3", q.d)); }
                    match (q.n * dd).rem_euclid(3) {
                        1 => tp[d] |= 1u128 << i,
                        2 => tn[d] |= 1u128 << i,
                        _ => {}
                    }
                }
            }
            terms.push(tp);
            neg.push(tn);
        }
        let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F3, terms, neg, two: Vec::new() };
        s.verify()?;
        Ok(s.to_text(&format!("{m}x{n}x{p}_lille_r{}", s.rank()), "fmm mpl-to-f3"))
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("mpl-to-f3: {e}"); 2 }
    }
}

/// `fmm block6-s40 (gt|ug) (q|f3) DIAG3.txt SMIRNOV40_LRP.mpl`: builds exact rank-108 (4*17 + 40)
/// `gt6` (SYRK) or `ug6` (TRMM) scheme over Q (dyadic Z[1/8]) or F3.
pub fn block6_s40_main(args: &[String]) -> i32 {
    let [op, mode, diag_p, lrp_p] = args else {
        eprintln!("usage: fmm block6-s40 (gt|ug) (q|f3) DIAG3.txt SMIRNOV40_LRP.mpl");
        return 2;
    };
    let run = || -> Result<String, String> {
        let d_terms = load_terms(op, 3, &std::fs::read_to_string(diag_p).map_err(|e| format!("{diag_p}: {e}"))?)?;
        let s40 = parse_lrp_3x3x6(&std::fs::read_to_string(lrp_p).map_err(|e| format!("{lrp_p}: {e}"))?)?;
        let dims = mode_dims(op, 6);
        let g6 = |bi: usize, bj: usize, r: usize, c: usize| (bi * 3 + r) * 6 + (bj * 3 + c);
        let u6 = |bi: usize, bj: usize, r: usize, c: usize| fmm::scheme::ut_idx(6, bi * 3 + r, bj * 3 + c);
        let u3_pair = |idx: usize| fmm::scheme::ut_pair(3, idx);
        let mut out: Vec<[Vec<Q>; 3]> = Vec::new();
        let mut push_mapped = |src: &[[Vec<Q>; 3]],
                               fa: &dyn Fn(usize) -> usize,
                               fb: &dyn Fn(usize) -> usize,
                               fc: &dyn Fn(usize) -> usize| {
            for [a, b, c] in src {
                let (mut va, mut vb, mut vc) = (vec![Q::ZERO; dims[0]], vec![Q::ZERO; dims[1]], vec![Q::ZERO; dims[2]]);
                for (i, &q) in a.iter().enumerate() { if q.n != 0 { let j = fa(i); va[j] = va[j] + q; } }
                for (i, &q) in b.iter().enumerate() { if q.n != 0 { let j = fb(i); vb[j] = vb[j] + q; } }
                for (i, &q) in c.iter().enumerate() { if q.n != 0 { let j = fc(i); vc[j] = vc[j] + q; } }
                out.push([va, vb, vc]);
            }
        };
        match op.as_str() {
            "ug" => {
                for bi in 0..2 {
                    for bj in 0..2 {
                        push_mapped(
                            &d_terms,
                            &|i| { let (r, c) = u3_pair(i); u6(bi, bi, r, c) },
                            &|i| g6(bi, bj, i / 3, i % 3),
                            &|i| g6(bi, bj, i / 3, i % 3),
                        );
                    }
                }
                // U01 (3x3) * [G10, G11] (3x6) -> [C00, C01] (3x6)
                push_mapped(
                    &s40,
                    &|i| u6(0, 1, i / 3, i % 3),
                    &|i| { let (r, c) = (i / 6, i % 6); g6(1, c / 3, r, c % 3) },
                    &|i| { let (r, c) = (i / 6, i % 6); g6(0, c / 3, r, c % 3) },
                );
            }
            "gt" => {
                for bi in 0..2 {
                    for b in 0..2 {
                        push_mapped(
                            &d_terms,
                            &|i| g6(bi, b, i / 3, i % 3),
                            &|i| g6(bi, b, i / 3, i % 3),
                            &|i| { let (r, c) = u3_pair(i); u6(bi, bi, r, c) },
                        );
                    }
                }
                // Cyclic trace symmetry: sum_t A_t(x) B_t(y) C_t(z) = sum_{i,j,k} x_{ij} y_{jk} z_{ik}
                // Swap roles to compute [G00,G01](3x6) * [G10,G11]^T(6x3) -> C01(3x3):
                // C01[j, i] = sum_k G0[j, k] * G1[i, k], i.e. G0[j,k] is B(3x6), G1[i,k] is C(3x6), C01[j,i] is A^T(3x3)!
                for [a, b, c] in &s40 {
                    let (mut va, mut vb, mut vc) = (vec![Q::ZERO; dims[0]], vec![Q::ZERO; dims[1]], vec![Q::ZERO; dims[2]]);
                    for (idx, &q) in b.iter().enumerate() {
                        if q.n != 0 { let (j, k) = (idx / 6, idx % 6); let pos = g6(0, k / 3, j, k % 3); va[pos] = va[pos] + q; }
                    }
                    for (idx, &q) in c.iter().enumerate() {
                        if q.n != 0 { let (i, k) = (idx / 6, idx % 6); let pos = g6(1, k / 3, i, k % 3); vb[pos] = vb[pos] + q; }
                    }
                    for (idx, &q) in a.iter().enumerate() {
                        if q.n != 0 { let (i, j) = (idx / 3, idx % 3); let pos = u6(0, 1, j, i); vc[pos] = vc[pos] + q; }
                    }
                    out.push([va, vb, vc]);
                }
            }
            _ => return Err(format!("unsupported op {op:?}")),
        }
        // Verify exact Q Brent equations against build(op, 6)!
        let want = build(op, 6)?;
        let mut got: Tensor = HashMap::new();
        for [a, b, c] in &out {
            let nz = |v: &Vec<Q>| v.iter().enumerate().filter(|x| x.1.n != 0).map(|(i, &q)| (i, q)).collect::<Vec<_>>();
            let (ia, ib, ic) = (nz(a), nz(b), nz(c));
            for &(x, vx) in &ia {
                for &(y, vy) in &ib {
                    let xy = vx * vy;
                    for &(z, vz) in &ic {
                        let e = got.entry((x, y, z)).or_insert(Q::ZERO);
                        *e = *e + xy * vz;
                    }
                }
            }
        }
        got.retain(|_, v| v.n != 0);
        if got != want {
            return Err(format!("block6-s40 {op}6 exact Q verification failed!"));
        }
        if mode == "f3" {
            let fmt = fmm::scheme::Format::parse(&format!("{op}6"))?;
            let (mut terms, mut neg) = (Vec::with_capacity(out.len()), Vec::with_capacity(out.len()));
            for [a, b, c] in &out {
                let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
                for (d, v) in [a, b, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        let dd = q.d.rem_euclid(3);
                        if dd == 0 { return Err(format!("den {} div by 3", q.d)); }
                        match (q.n * dd).rem_euclid(3) {
                            1 => tp[d] |= 1u128 << i,
                            2 => tn[d] |= 1u128 << i,
                            _ => {}
                        }
                    }
                }
                terms.push(tp);
                neg.push(tn);
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F3, terms, neg, two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{op}6_s40_r{}", s.rank()), "fmm block6-s40"));
        }
        // Output exact Q scheme in fmm rational format (same as f3lift / hensel _q.txt)
        let mut s = format!("# name={op}6_r{}_q\n# rank={}\n# field=Q\n# source=fmm block6-s40 (Smirnov <3,3,6>:40 + 4*{op}3:17)\nshape={op}6\n", out.len(), out.len());
        let fmt_vec = |v: &Vec<Q>| -> String {
            v.iter().map(|q| if q.d == 1 { format!("{}", q.n) } else { format!("{}/{}", q.n, q.d) }).collect::<Vec<_>>().join(",")
        };
        for (i, [a, b, c]) in out.iter().enumerate() {
            s.push_str(&format!("{i}: {} | {} | {}\n", fmt_vec(a), fmt_vec(b), fmt_vec(c)));
        }
        Ok(s)
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("block6-s40: {e}"); 2 }
    }
}

/// `fmm block8 (uu|ut|st|kt|wt|uu10) (q|f2|f3) DIAG.txt XG.txt [GT.txt]`: builds exact 2x(m x m)
/// block structured scheme (`m=4` -> `n=8`, or `uu10` -> `m=5, n=10`) over Q/Z, F2, or F3.
pub fn block8_main(args: &[String]) -> i32 {
    if args.len() < 4 || args.len() > 5 {
        eprintln!("usage: fmm block8 (uu|ut|st|kt|wt|uu10) (q|f2|f3) DIAG.txt XG.txt [GT.txt]");
        return 2;
    }
    let (raw_op, mode, diag_p, xg_p) = (&args[0], &args[1], &args[2], &args[3]);
    let gt_p = args.get(4);
    let run = || -> Result<String, String> {
        let (op, m) = match raw_op.as_str() {
            "uu10" => ("uu", 5usize),
            "ut10" => ("ut", 5usize),
            "st10" => ("st", 5usize),
            "kt10" => ("kt", 5usize),
            "wt10" => ("wt", 5usize),
            s => (s, 4usize),
        };
        let n = 2 * m;
        let xg_op = match op {
            "uu" | "ut" => "ug",
            "st" => "sg",
            "kt" => "kg",
            "wt" => "wg",
            _ => return Err(format!("unsupported block8 op {raw_op:?}")),
        };
        let d_terms = load_terms(op, m, &std::fs::read_to_string(diag_p).map_err(|e| format!("{diag_p}: {e}"))?)?;
        let xg_terms = load_terms(xg_op, m, &std::fs::read_to_string(xg_p).map_err(|e| format!("{xg_p}: {e}"))?)?;
        let gt_terms = if op != "uu" {
            let p = gt_p.ok_or_else(|| format!("block8 {op} requires GT{m}.txt"))?;
            load_terms("gt", m, &std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)?
        } else {
            Vec::new()
        };
        let dims = mode_dims(op, n);
        let kind = op.as_bytes()[0];
        let u_pair = |idx: usize| fmm::scheme::ut_pair(m, idx);
        let k_pair = |idx: usize| -> (usize, usize) {
            let mut k = 0usize;
            for r in 0..m {
                for c in (r + 1)..m {
                    if k == idx {
                        return (r, c);
                    }
                    k += 1;
                }
            }
            unreachable!("skew index out of range")
        };
        let x_pair = |idx: usize| if kind == b'k' { k_pair(idx) } else { u_pair(idx) };
        let pn = |bi: usize, bj: usize, r: usize, c: usize| -> (usize, i128) {
            pol(kind, n, bi * m + r, bj * m + c).expect("non-zero block entry")
        };
        let cn = |bi: usize, bj: usize, r: usize, c: usize| -> (usize, i128) {
            (sym_idx(n, bi * m + r, bj * m + c), 1)
        };
        let mut out: Vec<[Vec<Q>; 3]> = Vec::new();
        let mut push_mapped = |src: &[[Vec<Q>; 3]],
                               swap_ab: bool,
                               fa: &dyn Fn(usize) -> (usize, i128),
                               fb: &dyn Fn(usize) -> (usize, i128),
                               fc: &dyn Fn(usize) -> (usize, i128)| {
            for [a, b, c] in src {
                let (mut va, mut vb, mut vc) = (vec![Q::ZERO; dims[0]], vec![Q::ZERO; dims[1]], vec![Q::ZERO; dims[2]]);
                let (sa, sb) = if swap_ab { (b, a) } else { (a, b) };
                for (i, &q) in sa.iter().enumerate() {
                    if q.n != 0 { let (j, s) = fa(i); va[j] = va[j] + Q::new(q.n * s, q.d); }
                }
                for (i, &q) in sb.iter().enumerate() {
                    if q.n != 0 { let (j, s) = fb(i); vb[j] = vb[j] + Q::new(q.n * s, q.d); }
                }
                for (i, &q) in c.iter().enumerate() {
                    if q.n != 0 { let (j, s) = fc(i); vc[j] = vc[j] + Q::new(q.n * s, q.d); }
                }
                out.push([va, vb, vc]);
            }
        };
        // Diagonal blocks C00 and C11 from DIAG:
        for bi in 0..2 {
            push_mapped(
                &d_terms, false,
                &|i| { let (r, c) = x_pair(i); pn(bi, bi, r, c) },
                &|i| { let (r, c) = x_pair(i); pn(bi, bi, r, c) },
                &|i| { let (r, c) = u_pair(i); cn(bi, bi, r, c) },
            );
        }
        match op {
            "uu" => {
                // C01 = X00*Y01 + X01*Y11
                push_mapped(
                    &xg_terms, false,
                    &|i| { let (r, c) = u_pair(i); pn(0, 0, r, c) },
                    &|i| pn(0, 1, i / m, i % m),
                    &|i| cn(0, 1, i / m, i % m),
                );
                // X01*Y11 via order-reversal: A[r,c]=Y11[m-1-c,m-1-r] (upper), B[r,c]=X01[m-1-c,m-1-r]
                push_mapped(
                    &xg_terms, true,
                    &|i| pn(0, 1, m - 1 - (i % m), m - 1 - (i / m)),
                    &|i| { let (r, c) = u_pair(i); pn(1, 1, m - 1 - c, m - 1 - r) },
                    &|i| cn(0, 1, m - 1 - (i % m), m - 1 - (i / m)),
                );
            }
            "ut" => {
                // C00 += X01*Y01^T (gt)
                push_mapped(
                    &gt_terms, false,
                    &|i| pn(0, 1, i / m, i % m),
                    &|i| pn(0, 1, i / m, i % m),
                    &|i| { let (r, c) = u_pair(i); cn(0, 0, r, c) },
                );
                // C01 = X01*Y11^T = (Y11*X01^T)^T (ug with swapped A/B)
                push_mapped(
                    &xg_terms, true,
                    &|i| pn(0, 1, i % m, i / m),
                    &|i| { let (r, c) = u_pair(i); pn(1, 1, r, c) },
                    &|i| cn(0, 1, i % m, i / m),
                );
            }
            "st" | "kt" | "wt" => {
                let eps: i128 = if kind == b's' { 1 } else { -1 };
                // C00 += X01*Y01^T (gt)
                push_mapped(
                    &gt_terms, false,
                    &|i| pn(0, 1, i / m, i % m),
                    &|i| pn(0, 1, i / m, i % m),
                    &|i| { let (r, c) = u_pair(i); cn(0, 0, r, c) },
                );
                // C11 += X01^T*Y01 (gt with transposed inputs)
                push_mapped(
                    &gt_terms, false,
                    &|i| pn(0, 1, i % m, i / m),
                    &|i| pn(0, 1, i % m, i / m),
                    &|i| { let (r, c) = u_pair(i); cn(1, 1, r, c) },
                );
                // C01 = eps*X00*Y01 + (Y11*X01^T)^T
                push_mapped(
                    &xg_terms, false,
                    &|i| { let (r, c) = x_pair(i); pn(0, 0, r, c) },
                    &|i| pn(0, 1, i / m, i % m),
                    &|i| { let (j, s) = cn(0, 1, i / m, i % m); (j, s * eps) },
                );
                push_mapped(
                    &xg_terms, true,
                    &|i| pn(0, 1, i % m, i / m),
                    &|i| { let (r, c) = x_pair(i); pn(1, 1, r, c) },
                    &|i| cn(0, 1, i % m, i / m),
                );
            }
            _ => unreachable!(),
        }
        // Verify exact Q Brent equations against build(op, n)!
        let want = build(op, n)?;
        let mut got: Tensor = HashMap::new();
        for [a, b, c] in &out {
            let nz = |v: &Vec<Q>| v.iter().enumerate().filter(|x| x.1.n != 0).map(|(i, &q)| (i, q)).collect::<Vec<_>>();
            let (ia, ib, ic) = (nz(a), nz(b), nz(c));
            for &(x, vx) in &ia {
                for &(y, vy) in &ib {
                    let xy = vx * vy;
                    for &(z, vz) in &ic {
                        let e = got.entry((x, y, z)).or_insert(Q::ZERO);
                        *e = *e + xy * vz;
                    }
                }
            }
        }
        got.retain(|_, v| v.n != 0);
        if got != want {
            return Err(format!("block8 {op}{n} exact Q verification failed!"));
        }
        if mode == "f2" {
            let fmt = fmm::scheme::Format::parse(&format!("{op}{n}"))?;
            let mut terms = Vec::with_capacity(out.len());
            for [a, b, c] in &out {
                let mut tp = [0u128; 3];
                for (d, v) in [a, b, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        if q.d % 2 == 0 { return Err(format!("even den {}", q.d)); }
                        if q.n.rem_euclid(2) != 0 { tp[d] |= 1u128 << i; }
                    }
                }
                if tp[0] != 0 && tp[1] != 0 && tp[2] != 0 { terms.push(tp); }
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F2, terms, neg: Vec::new(), two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{op}{n}_block_r{}", s.rank()), "fmm block8"));
        }
        if mode == "f3" {
            let fmt = fmm::scheme::Format::parse(&format!("{op}{n}"))?;
            let (mut terms, mut neg) = (Vec::with_capacity(out.len()), Vec::with_capacity(out.len()));
            for [a, b, c] in &out {
                let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
                for (d, v) in [a, b, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        let dd = q.d.rem_euclid(3);
                        if dd == 0 { return Err(format!("den {} div by 3", q.d)); }
                        match (q.n * dd).rem_euclid(3) {
                            1 => tp[d] |= 1u128 << i,
                            2 => tn[d] |= 1u128 << i,
                            _ => {}
                        }
                    }
                }
                terms.push(tp);
                neg.push(tn);
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F3, terms, neg, two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{op}{n}_block_r{}", s.rank()), "fmm block8"));
        }
        let mut s = format!("# name={op}{n}_r{}_q\n# rank={}\n# field=Q\n# source=fmm block8 (2x({m}x{m}))\nshape={op}{n}\n", out.len(), out.len());
        let fmt_vec = |v: &Vec<Q>| -> String {
            v.iter().map(|q| if q.d == 1 { format!("{}", q.n) } else { format!("{}/{}", q.n, q.d) }).collect::<Vec<_>>().join(",")
        };
        for (i, [a, b, c]) in out.iter().enumerate() {
            s.push_str(&format!("{i}: {} | {} | {}\n", fmt_vec(a), fmt_vec(b), fmt_vec(c)));
        }
        Ok(s)
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("block8: {e}"); 2 }
    }
}

/// `fmm border OP N (q|zt|f2|f3) BASE.txt`: embeds an exact `(OP, N-1)` scheme into `(OP, N)`
/// and appends minimal `(a, b)`-grouped exact rank-1 border terms for row/column `N-1`.
pub fn border_main(args: &[String]) -> i32 {
    if args.len() != 4 {
        eprintln!("usage: fmm border OP N (q|zt|f2|f3) BASE.txt");
        return 2;
    }
    let (op, n_s, mode, base_p) = (args[0].as_str(), args[1].as_str(), args[2].as_str(), args[3].as_str());
    let run = || -> Result<String, String> {
        let n: usize = n_s.parse().map_err(|e| format!("N: {e}"))?;
        if n < 3 {
            return Err("border requires N >= 3".into());
        }
        let b = op.as_bytes();
        if b.len() != 2 {
            return Err(format!("unsupported border op {op:?}"));
        }
        let kinds = if op == "uu" {
            [b'u', b'u', b'u']
        } else if b[1] == b't' {
            [b[0], b[0], b's']
        } else {
            [b[0], b[1], b'g']
        };
        let m = n - 1;
        let d_old = mode_dims(op, m);
        let d_new = mode_dims(op, n);
        let mut map = [vec![usize::MAX; d_old[0]], vec![usize::MAX; d_old[1]], vec![usize::MAX; d_old[2]]];
        for mode_i in 0..3 {
            for r in 0..m {
                for c in 0..m {
                    if let Some((oi, os)) = pol(kinds[mode_i], m, r, c) {
                        let (ni, ns) = pol(kinds[mode_i], n, r, c).ok_or("embedding mismatch")?;
                        if os != ns {
                            return Err("embedding sign mismatch".into());
                        }
                        map[mode_i][oi] = ni;
                    }
                }
            }
            if map[mode_i].contains(&usize::MAX) {
                return Err(format!("incomplete embedding for mode {mode_i}"));
            }
        }
        let base_terms = load_terms(op, m, &std::fs::read_to_string(base_p).map_err(|e| format!("{base_p}: {e}"))?)?;
        let mut out: Vec<[Vec<Q>; 3]> = Vec::with_capacity(base_terms.len() + 140);
        for [a, b_v, c] in &base_terms {
            let (mut va, mut vb, mut vc) = (vec![Q::ZERO; d_new[0]], vec![Q::ZERO; d_new[1]], vec![Q::ZERO; d_new[2]]);
            for (i, &q) in a.iter().enumerate() { if q.n != 0 { va[map[0][i]] = q; } }
            for (i, &q) in b_v.iter().enumerate() { if q.n != 0 { vb[map[1][i]] = q; } }
            for (i, &q) in c.iter().enumerate() { if q.n != 0 { vc[map[2][i]] = q; } }
            out.push([va, vb, vc]);
        }
        let expand = |terms: &[[Vec<Q>; 3]]| -> Tensor {
            let mut got: Tensor = HashMap::new();
            for [a, b_v, c] in terms {
                let nz = |v: &Vec<Q>| v.iter().enumerate().filter(|x| x.1.n != 0).map(|(i, &q)| (i, q)).collect::<Vec<_>>();
                let (ia, ib, ic) = (nz(a), nz(b_v), nz(c));
                for &(x, vx) in &ia {
                    for &(y, vy) in &ib {
                        let xy = vx * vy;
                        for &(z, vz) in &ic {
                            let e = got.entry((x, y, z)).or_insert(Q::ZERO);
                            *e = *e + xy * vz;
                        }
                    }
                }
            }
            got.retain(|_, v| v.n != 0);
            got
        };
        let want = build(op, n)?;
        let got_base = expand(&out);
        let mut by_ab: std::collections::BTreeMap<(usize, usize), Vec<(usize, Q)>> = std::collections::BTreeMap::new();
        for (&(x, y, z), &wv) in &want {
            let gv = got_base.get(&(x, y, z)).copied().unwrap_or(Q::ZERO);
            let diff = wv + (-gv);
            if diff.n != 0 {
                by_ab.entry((x, y)).or_default().push((z, diff));
            }
        }
        for (&(x, y, z), &gv) in &got_base {
            if !want.contains_key(&(x, y, z)) && gv.n != 0 {
                by_ab.entry((x, y)).or_default().push((z, -gv));
            }
        }
        for ((x, y), cs) in by_ab {
            let (mut va, mut vb, mut vc) = (vec![Q::ZERO; d_new[0]], vec![Q::ZERO; d_new[1]], vec![Q::ZERO; d_new[2]]);
            va[x] = Q::ONE;
            vb[y] = Q::ONE;
            for (z, v) in cs {
                vc[z] = vc[z] + v;
            }
            out.push([va, vb, vc]);
        }
        if expand(&out) != want {
            return Err(format!("border {op}{n} exact Q verification failed!"));
        }
        if mode == "f2" {
            let fmt = fmm::scheme::Format::parse(&format!("{op}{n}"))?;
            let mut terms = Vec::with_capacity(out.len());
            for [a, b_v, c] in &out {
                let mut tp = [0u128; 3];
                for (d, v) in [a, b_v, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        if q.d % 2 == 0 { return Err(format!("even den {}", q.d)); }
                        if q.n.rem_euclid(2) != 0 { tp[d] |= 1u128 << i; }
                    }
                }
                if tp[0] != 0 && tp[1] != 0 && tp[2] != 0 { terms.push(tp); }
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F2, terms, neg: Vec::new(), two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{op}{n}_border_r{}", s.rank()), "fmm border"));
        }
        if mode == "zt" || mode == "f3" {
            let fmt = fmm::scheme::Format::parse(&format!("{op}{n}"))?;
            let (mut terms, mut neg) = (Vec::with_capacity(out.len()), Vec::with_capacity(out.len()));
            for [a, b_v, c] in &out {
                let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
                for (d, v) in [a, b_v, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        if mode == "zt" {
                            if q.d != 1 || q.n.abs() != 1 { return Err(format!("non-ternary entry {}/{}", q.n, q.d)); }
                            if q.n == 1 { tp[d] |= 1u128 << i; } else { tn[d] |= 1u128 << i; }
                        } else {
                            let dd = q.d.rem_euclid(3);
                            if dd == 0 { return Err(format!("den {} div by 3", q.d)); }
                            match (q.n * dd).rem_euclid(3) {
                                1 => tp[d] |= 1u128 << i,
                                2 => tn[d] |= 1u128 << i,
                                _ => {}
                            }
                        }
                    }
                }
                terms.push(tp);
                neg.push(tn);
            }
            let ring = if mode == "zt" { fmm::scheme::Ring::ZT } else { fmm::scheme::Ring::F3 };
            let s = fmm::scheme::Scheme { fmt, ring, terms, neg, two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{op}{n}_border_r{}", s.rank()), "fmm border"));
        }
        let mut s = format!("# name={op}{n}_r{}_q\n# rank={}\n# field=Q\n# source=fmm border ({op}{m}+1)\nshape={op}{n}\n", out.len(), out.len());
        let fmt_vec = |v: &Vec<Q>| -> String {
            v.iter().map(|q| if q.d == 1 { format!("{}", q.n) } else { format!("{}/{}", q.n, q.d) }).collect::<Vec<_>>().join(",")
        };
        for (i, [a, b_v, c]) in out.iter().enumerate() {
            s.push_str(&format!("{i}: {} | {} | {}\n", fmt_vec(a), fmt_vec(b_v), fmt_vec(c)));
        }
        Ok(s)
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("border: {e}"); 2 }
    }
}

/// `fmm block8-wide [--g4 G4.txt] (ug|gt|ul) (q|f2|f3) SUB4.txt [UL4.txt]`: 2x(4x4) block
/// construction using either exact 4x4 Strassen (49 Z_T) or a supplied `<4,4,4>` scheme `--g4`
/// (e.g. Dumas-Pernet-Sedoglavic 48 over Z[1/2]) plus 4x4 structured sub-schemes.
pub fn block8_wide_main(args: &[String]) -> i32 {
    let mut g4_p: Option<&str> = None;
    let mut pos: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--g4" && i + 1 < args.len() {
            g4_p = Some(args[i + 1].as_str());
            i += 2;
        } else {
            pos.push(args[i].as_str());
            i += 1;
        }
    }
    if pos.len() < 3 || pos.len() > 4 {
        eprintln!("usage: fmm block8-wide [--g4 G4.txt] (ug|gt|ul) (q|f2|f3) SUB4.txt [UL4.txt]");
        return 2;
    }
    let (op, mode, sub_p) = (pos[0], pos[1], pos[2]);
    let ul4_p = pos.get(3).copied();
    let run = || -> Result<String, String> {
        let m = 4usize;
        let n = 8usize;
        let s4: Vec<[Vec<Q>; 3]> = if let Some(p) = g4_p {
            let loaded = load_terms("gg", m, &std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)?;
            verify_exact_q("gg", m, &loaded)?;
            loaded
        } else {
            // Exact 2x2 Strassen (7 terms), row-major [00, 01, 10, 11], then Kronecker product -> 4x4 (49 terms).
            let s2: [([i128; 4], [i128; 4], [i128; 4]); 7] = [
                ([1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]),
                ([0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, -1]),
                ([1, 0, 0, 0], [0, 1, 0, -1], [0, 1, 0, 1]),
                ([0, 0, 0, 1], [-1, 0, 1, 0], [1, 0, 1, 0]),
                ([1, 1, 0, 0], [0, 0, 0, 1], [-1, 1, 0, 0]),
                ([-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]),
                ([0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]),
            ];
            let mut v: Vec<[Vec<Q>; 3]> = Vec::with_capacity(49);
            for (a1, b1, c1) in &s2 {
                for (a2, b2, c2) in &s2 {
                    let (mut va, mut vb, mut vc) = (vec![Q::ZERO; 16], vec![Q::ZERO; 16], vec![Q::ZERO; 16]);
                    for r1 in 0..2 { for c_1 in 0..2 { for r2 in 0..2 { for c_2 in 0..2 {
                        let idx = (r1 * 2 + r2) * 4 + (c_1 * 2 + c_2);
                        va[idx] = Q::new(a1[r1 * 2 + c_1] * a2[r2 * 2 + c_2], 1);
                        vb[idx] = Q::new(b1[r1 * 2 + c_1] * b2[r2 * 2 + c_2], 1);
                        vc[idx] = Q::new(c1[r1 * 2 + c_1] * c2[r2 * 2 + c_2], 1);
                    }}}}
                    v.push([va, vb, vc]);
                }
            }
            v
        };
        let dims = mode_dims(op, n);
        let u_pair = |idx: usize| fmm::scheme::ut_pair(m, idx);
        let l_pair = |idx: usize| { let (r, c) = fmm::scheme::ut_pair(m, idx); (c, r) };
        let mut out: Vec<[Vec<Q>; 3]> = Vec::new();
        let mut push = |src: &[[Vec<Q>; 3]],
                        swap_ab: bool,
                        fa: &dyn Fn(usize) -> (usize, i128),
                        fb: &dyn Fn(usize) -> (usize, i128),
                        fc: &dyn Fn(usize) -> (usize, i128)| {
            for [a, b, c] in src {
                let (mut va, mut vb, mut vc) = (vec![Q::ZERO; dims[0]], vec![Q::ZERO; dims[1]], vec![Q::ZERO; dims[2]]);
                let (sa, sb) = if swap_ab { (b, a) } else { (a, b) };
                for (i, &q) in sa.iter().enumerate() { if q.n != 0 { let (j, s) = fa(i); va[j] = va[j] + Q::new(q.n * s, q.d); } }
                for (i, &q) in sb.iter().enumerate() { if q.n != 0 { let (j, s) = fb(i); vb[j] = vb[j] + Q::new(q.n * s, q.d); } }
                for (i, &q) in c.iter().enumerate() { if q.n != 0 { let (j, s) = fc(i); vc[j] = vc[j] + Q::new(q.n * s, q.d); } }
                out.push([va, vb, vc]);
            }
        };
        let gn = |bi: usize, bj: usize, r: usize, c: usize| -> (usize, i128) { ((bi * m + r) * n + (bj * m + c), 1) };
        let un = |bi: usize, bj: usize, r: usize, c: usize| -> (usize, i128) { pol(b'u', n, bi * m + r, bj * m + c).unwrap() };
        let ln = |bi: usize, bj: usize, r: usize, c: usize| -> (usize, i128) { pol(b'l', n, bi * m + r, bj * m + c).unwrap() };
        let sn = |bi: usize, bj: usize, r: usize, c: usize| -> (usize, i128) { (sym_idx(n, bi * m + r, bj * m + c), 1) };
        match op {
            "ug" => {
                let ug4 = load_terms("ug", m, &std::fs::read_to_string(sub_p).map_err(|e| format!("{sub_p}: {e}"))?)?;
                for bj in 0..2 {
                    // C_{0,bj} = U00*B_{0,bj} + G01*B_{1,bj}
                    push(&ug4, false,
                        &|i| { let (r, c) = u_pair(i); un(0, 0, r, c) },
                        &|i| gn(0, bj, i / m, i % m),
                        &|i| gn(0, bj, i / m, i % m));
                    push(&s4, false,
                        &|i| un(0, 1, i / m, i % m),
                        &|i| gn(1, bj, i / m, i % m),
                        &|i| gn(0, bj, i / m, i % m));
                    // C_{1,bj} = U11*B_{1,bj}
                    push(&ug4, false,
                        &|i| { let (r, c) = u_pair(i); un(1, 1, r, c) },
                        &|i| gn(1, bj, i / m, i % m),
                        &|i| gn(1, bj, i / m, i % m));
                }
            }
            "gt" => {
                let gt4 = load_terms("gt", m, &std::fs::read_to_string(sub_p).map_err(|e| format!("{sub_p}: {e}"))?)?;
                for bi in 0..2 {
                    for bk in 0..2 {
                        push(&gt4, false,
                            &|i| gn(bi, bk, i / m, i % m),
                            &|i| gn(bi, bk, i / m, i % m),
                            &|i| { let (r, c) = u_pair(i); sn(bi, bi, r, c) });
                    }
                }
                // C01 = A00*B10^T + A01*B11^T
                for bk in 0..2 {
                    push(&s4, false,
                        &|i| gn(0, bk, i / m, i % m),
                        &|i| gn(1, bk, i % m, i / m),
                        &|i| sn(0, 1, i / m, i % m));
                }
            }
            "ul" => {
                let ug4 = load_terms("ug", m, &std::fs::read_to_string(sub_p).map_err(|e| format!("{sub_p}: {e}"))?)?;
                let p = ul4_p.ok_or("block8-wide ul requires UL4.txt")?;
                let ul4 = load_terms("ul", m, &std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)?;
                // C00 = U00*L00 + G01*G10, C11 = U11*L11
                for bi in 0..2 {
                    push(&ul4, false,
                        &|i| { let (r, c) = u_pair(i); un(bi, bi, r, c) },
                        &|i| { let (r, c) = l_pair(i); ln(bi, bi, r, c) },
                        &|i| gn(bi, bi, i / m, i % m));
                }
                push(&s4, false,
                    &|i| un(0, 1, i / m, i % m),
                    &|i| ln(1, 0, i / m, i % m),
                    &|i| gn(0, 0, i / m, i % m));
                // C10 = U11*G10
                push(&ug4, false,
                    &|i| { let (r, c) = u_pair(i); un(1, 1, r, c) },
                    &|i| ln(1, 0, i / m, i % m),
                    &|i| gn(1, 0, i / m, i % m));
                // C01 = G01*L11 = (L11^T * G01^T)^T (ug4 with transposed inputs/output and swapped A/B)
                push(&ug4, true,
                    &|i| un(0, 1, i % m, i / m),
                    &|i| { let (r, c) = u_pair(i); ln(1, 1, c, r) },
                    &|i| gn(0, 1, i % m, i / m));
            }
            "kk" => {
                let kg4 = load_terms("kg", m, &std::fs::read_to_string(sub_p).map_err(|e| format!("{sub_p}: {e}"))?)?;
                let p = ul4_p.ok_or("block8-wide kk requires KK4.txt")?;
                let kk4 = load_terms("kk", m, &std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)?;
                let k4_pair = |idx: usize| -> (usize, usize) { [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)][idx] };
                let kn = |bi: usize, bj: usize, r: usize, c: usize| -> (usize, i128) { pol(b'k', n, bi * m + r, bj * m + c).unwrap() };
                // C00 = K00*K'00 + G01*(-G'01^T), C11 = (-G01^T)*G'01 + K11*K'11
                for bi in 0..2 {
                    push(&kk4, false,
                        &|i| { let (r, c) = k4_pair(i); kn(bi, bi, r, c) },
                        &|i| { let (r, c) = k4_pair(i); kn(bi, bi, r, c) },
                        &|i| gn(bi, bi, i / m, i % m));
                    push(&s4, false,
                        &|i| kn(bi, 1 - bi, i / m, i % m),
                        &|i| kn(1 - bi, bi, i / m, i % m),
                        &|i| gn(bi, bi, i / m, i % m));
                }
                // C01 = K00*G'01 + G01*K'11; C10 = (-G01^T)*K'00 + K11*(-G'01^T)
                for bi in 0..2 {
                    let bj = 1 - bi;
                    // K_{bi,bi} * B_{bi,bj}
                    push(&kg4, false,
                        &|i| { let (r, c) = k4_pair(i); kn(bi, bi, r, c) },
                        &|i| kn(bi, bj, i / m, i % m),
                        &|i| gn(bi, bj, i / m, i % m));
                    // A_{bi,bj} * K'_{bj,bj} = -(K'_{bj,bj} * A_{bi,bj}^T)^T
                    push(&kg4, true,
                        &|i| kn(bi, bj, i % m, i / m),
                        &|i| { let (r, c) = k4_pair(i); let (j, s) = kn(bj, bj, r, c); (j, -s) },
                        &|i| gn(bi, bj, i % m, i / m));
                }
            }
            _ => return Err(format!("unsupported block8-wide op {op:?}")),
        }
        let want = build(op, n)?;
        let mut got: Tensor = HashMap::new();
        for [a, b, c] in &out {
            let nz = |v: &Vec<Q>| v.iter().enumerate().filter(|x| x.1.n != 0).map(|(i, &q)| (i, q)).collect::<Vec<_>>();
            let (ia, ib, ic) = (nz(a), nz(b), nz(c));
            for &(x, vx) in &ia {
                for &(y, vy) in &ib {
                    let xy = vx * vy;
                    for &(z, vz) in &ic {
                        let e = got.entry((x, y, z)).or_insert(Q::ZERO);
                        *e = *e + xy * vz;
                    }
                }
            }
        }
        got.retain(|_, v| v.n != 0);
        if got != want {
            return Err(format!("block8-wide {op}8 exact Q verification failed!"));
        }
        if mode == "f2" {
            let fmt = fmm::scheme::Format::parse(&format!("{op}8"))?;
            let mut terms = Vec::with_capacity(out.len());
            for [a, b, c] in &out {
                let mut tp = [0u128; 3];
                for (d, v) in [a, b, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        if q.d % 2 == 0 { return Err(format!("even den {}", q.d)); }
                        if q.n.rem_euclid(2) != 0 { tp[d] |= 1u128 << i; }
                    }
                }
                if tp[0] != 0 && tp[1] != 0 && tp[2] != 0 { terms.push(tp); }
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F2, terms, neg: Vec::new(), two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{op}8_block_r{}", s.rank()), "fmm block8-wide"));
        }
        if mode == "f3" {
            let fmt = fmm::scheme::Format::parse(&format!("{op}8"))?;
            let (mut terms, mut neg) = (Vec::with_capacity(out.len()), Vec::with_capacity(out.len()));
            for [a, b, c] in &out {
                let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
                for (d, v) in [a, b, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        let dd = q.d.rem_euclid(3);
                        if dd == 0 { return Err(format!("den {} div by 3", q.d)); }
                        match (q.n * dd).rem_euclid(3) {
                            1 => tp[d] |= 1u128 << i,
                            2 => tn[d] |= 1u128 << i,
                            _ => {}
                        }
                    }
                }
                terms.push(tp);
                neg.push(tn);
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F3, terms, neg, two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{op}8_block_r{}", s.rank()), "fmm block8-wide"));
        }
        let g4_tag = if g4_p.is_some() { format!("g4 r{}", s4.len()) } else { "Strassen 49".to_string() };
        let ring_tag = if g4_p.is_some() { "q" } else { "z" };
        let mut s = format!("# name={op}8_r{}_{ring_tag}\n# rank={}\n# field=Q\n# source=fmm block8-wide (2x(4x4) + {g4_tag})\nshape={op}8\n", out.len(), out.len());
        let fmt_vec = |v: &Vec<Q>| -> String {
            v.iter().map(|q| if q.d == 1 { format!("{}", q.n) } else { format!("{}/{}", q.n, q.d) }).collect::<Vec<_>>().join(",")
        };
        for (i, [a, b, c]) in out.iter().enumerate() {
            s.push_str(&format!("{i}: {} | {} | {}\n", fmt_vec(a), fmt_vec(b), fmt_vec(c)));
        }
        Ok(s)
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("block8-wide: {e}"); 2 }
    }
}

/// `fmm st-tower N`: explicit closed-form rank C(N+2, 3) = N^2 + C(N, 3) bilinear algorithm for
/// symmetric matrix multiplication (upper triangle, `st_N`) over Z[1/2] (denominators <= 2) for any N >= 1.
///
/// Proof summary:
///   1. Subtract the C(N, 3) rank-1 triple terms for 0 <= i < j < k < N:
///        T_{i,j,k} = (A_{i,k} + (-1)^{k-j-1} A_{i,j}) (B_{j,k} - B_{i,k})
///                    * (C_{i,j} + (-1)^{k-j-1} C_{i,k} + (-1)^{k-j} C_{j,k}).
///      Every 3-distinct-index monomial A_{p,r} B_{q,r} cancels, leaving a direct sum of N independent
///      row-r bilinear systems on x_t = A_{r,t}, y_t = B_{r,t}.
///   2. Let L be the N x N lower-triangular matrix L_{k,k} = 1, L_{k,t} = 2 (t < k), whose inverse has
///      (L^{-1})_{t,t} = 1, (L^{-1})_{t,k} = 2 (-1)^{t-k} (t > k). Setting u_k = row k of L and
///      v_k = row k of L^{-T}, we have sum_k u_k v_k^T = I_N and the half-step tail
///        T_s = (1/2) u_s v_s^T + sum_{k > s} u_k v_k^T
///      satisfies (T_s)_{a,b} = 0 for all a < s < b, giving an exact rank-N decomposition for every row r.
fn st_tower_terms(n: usize) -> Vec<[Vec<Q>; 3]> {
    let d = n * (n + 1) / 2;
    let sym = |i: usize, j: usize| sym_idx(n, i, j);
    let sign = |e: usize| -> i128 { if e % 2 == 0 { 1 } else { -1 } };
    let q_int = |v: i128| Q::new(v, 1);
    let q_half = |num: i128| Q::new(num, 2);

    let mut terms: Vec<[Vec<Q>; 3]> =
        Vec::with_capacity(n * n + n * n.saturating_sub(1) * n.saturating_sub(2) / 6);

    // 1. N^2 row-staircase terms P_{r,k} (0 <= r, k < N)
    for r in 0..n {
        for k in 0..n {
            let mut a = vec![Q::ZERO; d];
            let mut b = vec![Q::ZERO; d];
            let mut c = vec![Q::ZERO; d];
            for t in 0..k {
                a[sym(r, t)] = q_int(2);
            }
            a[sym(r, k)] = q_int(1);
            b[sym(r, k)] = q_int(1);
            for t in (k + 1)..n {
                b[sym(r, t)] = q_int(2 * sign(t - k));
            }
            if k == r {
                c[sym(r, r)] = q_int(1);
            } else if k > r {
                for s in r..k {
                    c[sym(r, s)] = q_int(1);
                }
                c[sym(r, k)] = q_half(1);
            } else {
                c[sym(k, r)] = q_half(sign(r - k));
                for s in (k + 1)..=r {
                    c[sym(s, r)] = q_int(sign(r - s));
                }
            }
            terms.push([a, b, c]);
        }
    }

    // 2. C(N, 3) triple terms T_{i,j,k} (0 <= i < j < k < N)
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let mut a = vec![Q::ZERO; d];
                let mut b = vec![Q::ZERO; d];
                let mut c = vec![Q::ZERO; d];
                let s1 = sign(k - j - 1);
                let s2 = sign(k - j);
                a[sym(i, k)] = q_int(1);
                a[sym(i, j)] = q_int(s1);
                b[sym(j, k)] = q_int(1);
                b[sym(i, k)] = q_int(-1);
                c[sym(i, j)] = q_int(1);
                c[sym(i, k)] = q_int(s1);
                c[sym(j, k)] = q_int(s2);
                terms.push([a, b, c]);
            }
        }
    }
    terms
}

fn verify_exact_q(op: &str, n: usize, terms: &[[Vec<Q>; 3]]) -> Result<(), String> {
    let want = build(op, n)?;
    let mut got: HashMap<(usize, usize, usize), Q> = HashMap::new();
    for [a, b, c] in terms {
        let ia: Vec<(usize, Q)> = a.iter().enumerate().filter(|(_, q)| q.n != 0).map(|(i, &q)| (i, q)).collect();
        let ib: Vec<(usize, Q)> = b.iter().enumerate().filter(|(_, q)| q.n != 0).map(|(i, &q)| (i, q)).collect();
        let ic: Vec<(usize, Q)> = c.iter().enumerate().filter(|(_, q)| q.n != 0).map(|(i, &q)| (i, q)).collect();
        for &(x, vx) in &ia {
            for &(y, vy) in &ib {
                let xy = vx * vy;
                for &(z, vz) in &ic {
                    let e = got.entry((x, y, z)).or_insert(Q::ZERO);
                    *e = *e + xy * vz;
                }
            }
        }
    }
    got.retain(|_, v| v.n != 0);
    if got != want {
        return Err(format!("{op}{n} exact Q verification failed!"));
    }
    Ok(())
}

pub fn st_tower_main(args: &[String]) -> i32 {
    let [n_str] = args else {
        eprintln!("usage: fmm st-tower N");
        return 2;
    };
    let run = || -> Result<String, String> {
        let n: usize = n_str.parse().map_err(|_| format!("invalid N: {n_str:?}"))?;
        if n < 1 {
            return Err("N must be >= 1".into());
        }
        let terms = st_tower_terms(n);
        verify_exact_q("st", n, &terms)?;
        let mut s = format!(
            "# name=st{n}_r{}_q\n# rank={}\n# field=Q\n# ring=Z[1/2]\n# source=fmm st-tower {n} (closed-form C(n+2,3) = n^2 + C(n,3) over Z[1/2], den<=2)\nshape=st{n}\n",
            terms.len(),
            terms.len()
        );
        let fmt_vec = |v: &Vec<Q>| -> String {
            v.iter().map(|q| if q.d == 1 { format!("{}", q.n) } else { format!("{}/{}", q.n, q.d) }).collect::<Vec<_>>().join(",")
        };
        for (idx, [a, b, c]) in terms.iter().enumerate() {
            s.push_str(&format!("{idx}: {} | {} | {}\n", fmt_vec(a), fmt_vec(b), fmt_vec(c)));
        }
        Ok(s)
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("st-tower: {e}"); 2 }
    }
}

/// `fmm ss-tower N`: explicit closed-form rank 2*C(N+2, 3) - N bilinear algorithm for full symmetric
/// matrix multiplication `ss_N` (A*B, A and B symmetric, all N^2 outputs) over Z[1/2] (den <= 2).
/// Combines `st-tower(A, B)` for upper triangle + diagonal (C(N+2,3) terms) with `st-tower(B, A)`
/// for strict lower triangle (dropping the N pure-diagonal P_{r,r} terms).
pub fn ss_tower_main(args: &[String]) -> i32 {
    let [n_str] = args else {
        eprintln!("usage: fmm ss-tower N");
        return 2;
    };
    let run = || -> Result<String, String> {
        let n: usize = n_str.parse().map_err(|_| format!("invalid N: {n_str:?}"))?;
        if n < 1 {
            return Err("N must be >= 1".into());
        }
        let st = st_tower_terms(n);
        let mut terms: Vec<[Vec<Q>; 3]> = Vec::with_capacity(2 * st.len() - n);

        // Upper triangle + diagonal: st_tower(A, B) into C[i*n + j] for i <= j
        for [a, b, c_sym] in &st {
            let mut c = vec![Q::ZERO; n * n];
            let mut p = 0;
            for i in 0..n {
                for j in i..n {
                    c[i * n + j] = c_sym[p];
                    p += 1;
                }
            }
            terms.push([a.clone(), b.clone(), c]);
        }

        // Strict lower triangle: st_tower(B, A) into C[j*n + i] for i < j (skipping pure-diagonal terms)
        for [a, b, c_sym] in &st {
            let mut c = vec![Q::ZERO; n * n];
            let mut p = 0;
            let mut alive = false;
            for i in 0..n {
                for j in i..n {
                    if i < j && c_sym[p].n != 0 {
                        c[j * n + i] = c_sym[p];
                        alive = true;
                    }
                    p += 1;
                }
            }
            if alive {
                terms.push([b.clone(), a.clone(), c]);
            }
        }

        verify_exact_q("ss", n, &terms)?;
        let mut s = format!(
            "# name=ss{n}_r{}_q\n# rank={}\n# field=Q\n# ring=Z[1/2]\n# source=fmm ss-tower {n} (closed-form 2*C(n+2,3)-n over Z[1/2], den<=2)\nshape=ss{n}\n",
            terms.len(),
            terms.len()
        );
        let fmt_vec = |v: &Vec<Q>| -> String {
            v.iter().map(|q| if q.d == 1 { format!("{}", q.n) } else { format!("{}/{}", q.n, q.d) }).collect::<Vec<_>>().join(",")
        };
        for (idx, [a, b, c]) in terms.iter().enumerate() {
            s.push_str(&format!("{idx}: {} | {} | {}\n", fmt_vec(a), fmt_vec(b), fmt_vec(c)));
        }
        Ok(s)
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("ss-tower: {e}"); 2 }
    }
}

fn format_assembled_scheme(op: &str, n: usize, terms: &[[Vec<Q>; 3]], source: &str) -> String {
    let all_zt = terms.iter().all(|t| t.iter().all(|v| v.iter().all(|q| q.d == 1 && q.n.abs() <= 1)));
    let max_den = terms.iter().flat_map(|t| t.iter().flat_map(|v| v.iter().map(|q| q.d))).max().unwrap_or(1);
    let pow2 = max_den > 0 && (max_den & (max_den - 1)) == 0;
    if all_zt {
        let mut s = format!(
            "# name={op}{n}_r{}_zt\n# rank={}\n# field=ZT\n# ring=ZT\n# source={source}\nshape={op}{n}\n",
            terms.len(),
            terms.len()
        );
        let fmt_zt = |v: &Vec<Q>| -> String {
            v.iter().map(|q| if q.n > 0 { '+' } else if q.n < 0 { '-' } else { '0' }).collect()
        };
        for (idx, [a, b, c]) in terms.iter().enumerate() {
            s.push_str(&format!("{idx}: {} {} {}\n", fmt_zt(a), fmt_zt(b), fmt_zt(c)));
        }
        s
    } else {
        let ring = if max_den == 1 { "Z" } else if pow2 { "Z[1/2]" } else { "Q" };
        let tag = if max_den == 1 { "z" } else { "q" };
        let mut s = format!(
            "# name={op}{n}_r{}_{tag}\n# rank={}\n# field=Q\n# ring={ring}\n# source={source}\nshape={op}{n}\n",
            terms.len(),
            terms.len()
        );
        let fmt_q = |v: &Vec<Q>| -> String {
            v.iter().map(|q| if q.d == 1 { format!("{}", q.n) } else { format!("{}/{}", q.n, q.d) }).collect::<Vec<_>>().join(",")
        };
        for (idx, [a, b, c]) in terms.iter().enumerate() {
            s.push_str(&format!("{idx}: {} | {} | {}\n", fmt_q(a), fmt_q(b), fmt_q(c)));
        }
        s
    }
}

/// `fmm assemble OP N SPLIT FILE...`:
///   - `ug|gt N M UG_TOP G_MID UG_BOT` (N = M + K): assembles `ugN` (or `gtN` via mode 0<->2 swap)
///     from `ug<M>x<N>`, `<M,K,N>`, and `ug<K>x<N>`.
///   - `ul N M UL_TOP GGL_MID UGL_BOT` (N = M + K): assembles `ulN` from `ul<M>`, `ggl<M>x<K>x<M>`, `ugl<K>x<M>`.
///   - `us|uw|uk N M UGX_TOP GGX_MID UGX_BOT` (N = M + K): assembles `usN`/`uwN`/`ukN`
///     from `ug<x><M>x<K>`, `gg<x><M>x<K>x<M>`, `ug<x><K>x<M>`.
///   - `uu|ut N M UU_TOP UG_TOP UG_BOT_T UU_BOT` (N = M + K): assembles `uuN` (or `utN` via mode 0<->2 swap)
///     from `uu<M>`, `ug<M>x<K>`, `ug<K>x<M>`, `uu<K>`.
pub fn assemble_main(args: &[String]) -> i32 {
    let run = || -> Result<String, String> {
        if args.len() < 6 {
            return Err("usage: fmm assemble (ug|gt|ul|us|uw|uk|uu|ut) N SPLIT FILES...".into());
        }
        let op = args[0].as_str();
        let n: usize = args[1].parse().map_err(|_| format!("invalid N: {}", args[1]))?;
        let m: usize = args[2].parse().map_err(|_| format!("invalid SPLIT: {}", args[2]))?;
        if m == 0 || m >= n {
            return Err(format!("SPLIT={m} must satisfy 0 < SPLIT < N={n}"));
        }
        let k = n - m;
        let load = |p: &str| -> Result<Vec<[Vec<Q>; 3]>, String> {
            let txt = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
            parse_fmm(&txt)
        };
        let ut_i = |sz: usize, r: usize, c: usize| -> usize { fmm::scheme::ut_idx(sz, r, c) };
        let ut_p = |sz: usize, idx: usize| -> (usize, usize) { fmm::scheme::ut_pair(sz, idx) };
        let mut terms: Vec<[Vec<Q>; 3]> = Vec::new();
        let push_mapped_signed = |out: &mut Vec<[Vec<Q>; 3]>,
                                  src: &[[Vec<Q>; 3]],
                                  dims: [usize; 3],
                                  swap_ab: bool,
                                  fa: &dyn Fn(usize) -> (usize, i128),
                                  fb: &dyn Fn(usize) -> (usize, i128),
                                  fc: &dyn Fn(usize) -> (usize, i128)| {
            for t in src {
                let mut a = vec![Q::ZERO; dims[0]];
                let mut b = vec![Q::ZERO; dims[1]];
                let mut c = vec![Q::ZERO; dims[2]];
                let (sa, sb) = if swap_ab { (&t[1], &t[0]) } else { (&t[0], &t[1]) };
                for (i, &q) in sa.iter().enumerate() {
                    if q.n != 0 { let (dst, sg) = fa(i); a[dst] = a[dst] + Q::new(q.n * sg, q.d); }
                }
                for (i, &q) in sb.iter().enumerate() {
                    if q.n != 0 { let (dst, sg) = fb(i); b[dst] = b[dst] + Q::new(q.n * sg, q.d); }
                }
                for (i, &q) in t[2].iter().enumerate() {
                    if q.n != 0 { let (dst, sg) = fc(i); c[dst] = c[dst] + Q::new(q.n * sg, q.d); }
                }
                out.push([a, b, c]);
            }
        };
        let push_mapped = |out: &mut Vec<[Vec<Q>; 3]>,
                           src: &[[Vec<Q>; 3]],
                           dims: [usize; 3],
                           swap_ab: bool,
                           fa: &dyn Fn(usize) -> usize,
                           fb: &dyn Fn(usize) -> usize,
                           fc: &dyn Fn(usize) -> usize| {
            push_mapped_signed(out, src, dims, swap_ab, &|i| (fa(i), 1), &|i| (fb(i), 1), &|i| (fc(i), 1));
        };

        let check_op = match op {
            "ug" | "gt" => {
                if args.len() != 6 {
                    return Err("usage: fmm assemble ug|gt N M UG_TOP G_MID UG_BOT".into());
                }
                let dims = [n * (n + 1) / 2, n * n, n * n];
                let ug_top = load(&args[3])?;
                let g_mid = load(&args[4])?;
                let ug_bot = load(&args[5])?;
                push_mapped(&mut terms, &ug_top, dims, false,
                    &|i| { let (r, c) = ut_p(m, i); ut_i(n, r, c) },
                    &|i| i,
                    &|i| i);
                push_mapped(&mut terms, &g_mid, dims, false,
                    &|i| ut_i(n, i / k, m + (i % k)),
                    &|i| (m + i / n) * n + (i % n),
                    &|i| i);
                push_mapped(&mut terms, &ug_bot, dims, false,
                    &|i| { let (r, c) = ut_p(k, i); ut_i(n, m + r, m + c) },
                    &|i| (m + i / n) * n + (i % n),
                    &|i| (m + i / n) * n + (i % n));
                if op == "gt" {
                    for t in &mut terms { t.swap(0, 2); }
                    "gt"
                } else {
                    "ug"
                }
            }
            "ul" => {
                if args.len() != 6 {
                    return Err("usage: fmm assemble ul N M UL_TOP GGL_MID UGL_BOT".into());
                }
                let dims = [n * (n + 1) / 2, n * (n + 1) / 2, n * n];
                let ul_top = load(&args[3])?;
                let ggl_mid = load(&args[4])?;
                let ugl_bot = load(&args[5])?;
                let map_b_gl = |i: usize| -> usize {
                    if i < k * m {
                        let (j, col) = (i / m, i % m);
                        ut_i(n, col, m + j)
                    } else {
                        let (col, j) = ut_p(k, i - k * m);
                        ut_i(n, m + col, m + j)
                    }
                };
                push_mapped(&mut terms, &ul_top, dims, false,
                    &|i| { let (r, c) = ut_p(m, i); ut_i(n, r, c) },
                    &|i| { let (col, row) = ut_p(m, i); ut_i(n, col, row) },
                    &|i| (i / m) * n + (i % m));
                push_mapped(&mut terms, &ggl_mid, dims, false,
                    &|i| ut_i(n, i / k, m + (i % k)),
                    &map_b_gl,
                    &|i| i);
                push_mapped(&mut terms, &ugl_bot, dims, false,
                    &|i| { let (r, c) = ut_p(k, i); ut_i(n, m + r, m + c) },
                    &map_b_gl,
                    &|i| (m + i / n) * n + (i % n));
                "ul"
            }
            "us" | "uw" | "uk" => {
                if args.len() != 6 {
                    return Err("usage: fmm assemble (us|uw|uk) N M UGX_TOP GGX_MID UGX_BOT".into());
                }
                let xk = match op {
                    "us" => fmm::scheme::Kind::S,
                    "uw" => fmm::scheme::Kind::W,
                    _ => fmm::scheme::Kind::K,
                };
                let dims = [n * (n + 1) / 2, xk.params(n), n * n];
                let ugx_top = load(&args[3])?;
                let ggx_mid = load(&args[4])?;
                let ugx_bot = load(&args[5])?;
                let x_pair = |sz: usize, idx: usize| -> (usize, usize) {
                    if xk == fmm::scheme::Kind::K {
                        fmm::scheme::skew_pair(sz, idx)
                    } else {
                        ut_p(sz, idx)
                    }
                };
                let pol_n = |r: usize, c: usize| -> (usize, i128) {
                    let (idx, sg) = xk.pol(n, r, c).unwrap();
                    (idx, sg as i128)
                };
                let map_b_top = |i: usize| -> (usize, i128) {
                    if i < m * k {
                        pol_n(i / k, m + (i % k))
                    } else {
                        let (r, c) = x_pair(m, i - m * k);
                        pol_n(r, c)
                    }
                };
                let map_b_bot = |i: usize| -> (usize, i128) {
                    if i < k * m {
                        pol_n(m + (i / m), i % m)
                    } else {
                        let (r, c) = x_pair(k, i - k * m);
                        pol_n(m + r, m + c)
                    }
                };
                push_mapped_signed(&mut terms, &ugx_top, dims, false,
                    &|i| { let (r, c) = ut_p(m, i); (ut_i(n, r, c), 1) },
                    &map_b_top,
                    &|i| {
                        let (row, col) = (i / n, i % n);
                        let dst_c = if col < k { m + col } else { col - k };
                        (row * n + dst_c, 1)
                    });
                push_mapped_signed(&mut terms, &ggx_mid, dims, false,
                    &|i| (ut_i(n, i / k, m + (i % k)), 1),
                    &map_b_bot,
                    &|i| (i, 1));
                push_mapped_signed(&mut terms, &ugx_bot, dims, false,
                    &|i| { let (r, c) = ut_p(k, i); (ut_i(n, m + r, m + c), 1) },
                    &map_b_bot,
                    &|i| (m * n + i, 1));
                op
            }
            "uu" | "ut" => {
                if args.len() != 7 {
                    return Err("usage: fmm assemble uu|ut N M UU_TOP UG_TOP UG_BOT_T UU_BOT".into());
                }
                let d = n * (n + 1) / 2;
                let dims = [d, d, d];
                let uu_top = load(&args[3])?;
                let ug_top = load(&args[4])?;
                let ug_bot_t = load(&args[5])?;
                let uu_bot = load(&args[6])?;
                push_mapped(&mut terms, &uu_top, dims, false,
                    &|i| { let (r, c) = ut_p(m, i); ut_i(n, r, c) },
                    &|i| { let (r, c) = ut_p(m, i); ut_i(n, r, c) },
                    &|i| { let (r, c) = ut_p(m, i); ut_i(n, r, c) });
                push_mapped(&mut terms, &ug_top, dims, false,
                    &|i| { let (r, c) = ut_p(m, i); ut_i(n, r, c) },
                    &|i| ut_i(n, i / k, m + (i % k)),
                    &|i| ut_i(n, i / k, m + (i % k)));
                push_mapped(&mut terms, &ug_bot_t, dims, true,
                    &|i| ut_i(n, i % m, m + (k - 1 - i / m)),
                    &|i| { let (r, c) = ut_p(k, i); ut_i(n, m + (k - 1 - c), m + (k - 1 - r)) },
                    &|i| ut_i(n, i % m, m + (k - 1 - i / m)));
                push_mapped(&mut terms, &uu_bot, dims, false,
                    &|i| { let (r, c) = ut_p(k, i); ut_i(n, m + r, m + c) },
                    &|i| { let (r, c) = ut_p(k, i); ut_i(n, m + r, m + c) },
                    &|i| { let (r, c) = ut_p(k, i); ut_i(n, m + r, m + c) });
                if op == "ut" {
                    for t in &mut terms { t.swap(0, 2); }
                    "ut"
                } else {
                    "uu"
                }
            }
            _ => return Err(format!("unsupported assemble op {op:?}")),
        };
        verify_exact_q(check_op, n, &terms)?;
        let src = format!("fmm assemble {} (exact Q/ZT verified)", args.join(" "));
        Ok(format_assembled_scheme(check_op, n, &terms, &src))
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("assemble: {e}"); 2 }
    }
}

/// `fmm rect-seed KIND ... MODE`: builds a verified side-by-side block-sum starting scheme (`f2`, `f3`, or `zt`)
/// for rectangular 32-bit formats (`ug<M>x<P1+P2>`, `<M,K,P1+P2>`, `ugl<M>x<P1>`, `ggl<M>x<K>x<P1>`).
pub fn rect_seed_main(args: &[String]) -> i32 {
    let run = || -> Result<String, String> {
        if args.len() < 6 {
            return Err("usage: fmm rect-seed (ug M P1 P2 F1 F2 | mm M K P1 P2 F1 F2 | ugl M P1 UG UL | ggl M K P1 G UGK) (f2|f3|zt)".into());
        }
        let kind = args[0].as_str();
        let mode = args.last().unwrap().as_str();
        let load = |p: &str| -> Result<Vec<[Vec<Q>; 3]>, String> {
            let txt = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
            parse_fmm(&txt)
        };
        let mut terms: Vec<[Vec<Q>; 3]> = Vec::new();
        let push_mapped = |out: &mut Vec<[Vec<Q>; 3]>,
                           src: &[[Vec<Q>; 3]],
                           dims: [usize; 3],
                           swap_ab: bool,
                           fa: &dyn Fn(usize) -> usize,
                           fb: &dyn Fn(usize) -> usize,
                           fc: &dyn Fn(usize) -> usize| {
            for t in src {
                let mut a = vec![Q::ZERO; dims[0]];
                let mut b = vec![Q::ZERO; dims[1]];
                let mut c = vec![Q::ZERO; dims[2]];
                let (sa, sb) = if swap_ab { (&t[1], &t[0]) } else { (&t[0], &t[1]) };
                for (i, &q) in sa.iter().enumerate() {
                    if q.n != 0 { let dst = fa(i); a[dst] = a[dst] + q; }
                }
                for (i, &q) in sb.iter().enumerate() {
                    if q.n != 0 { let dst = fb(i); b[dst] = b[dst] + q; }
                }
                for (i, &q) in t[2].iter().enumerate() {
                    if q.n != 0 { let dst = fc(i); c[dst] = c[dst] + q; }
                }
                out.push([a, b, c]);
            }
        };
        let fmt_str = match kind {
            "ug" => {
                let m: usize = args[1].parse().map_err(|_| "bad M")?;
                let p1: usize = args[2].parse().map_err(|_| "bad P1")?;
                let p2: usize = args[3].parse().map_err(|_| "bad P2")?;
                let p = p1 + p2;
                let dims = [m * (m + 1) / 2, m * p, m * p];
                let s1 = load(&args[4])?;
                let s2 = load(&args[5])?;
                push_mapped(&mut terms, &s1, dims, false,
                    &|i| i,
                    &|i| (i / p1) * p + (i % p1),
                    &|i| (i / p1) * p + (i % p1));
                push_mapped(&mut terms, &s2, dims, false,
                    &|i| i,
                    &|i| (i / p2) * p + p1 + (i % p2),
                    &|i| (i / p2) * p + p1 + (i % p2));
                format!("ug{m}x{p}")
            }
            "mm" => {
                let m: usize = args[1].parse().map_err(|_| "bad M")?;
                let k: usize = args[2].parse().map_err(|_| "bad K")?;
                let p1: usize = args[3].parse().map_err(|_| "bad P1")?;
                let p2: usize = args[4].parse().map_err(|_| "bad P2")?;
                let p = p1 + p2;
                let dims = [m * k, k * p, m * p];
                let s1 = load(&args[5])?;
                let s2 = load(&args[6])?;
                push_mapped(&mut terms, &s1, dims, false,
                    &|i| i,
                    &|i| (i / p1) * p + (i % p1),
                    &|i| (i / p1) * p + (i % p1));
                push_mapped(&mut terms, &s2, dims, false,
                    &|i| i,
                    &|i| (i / p2) * p + p1 + (i % p2),
                    &|i| (i / p2) * p + p1 + (i % p2));
                format!("{m}x{k}x{p}")
            }
            "ugl" => {
                let m: usize = args[1].parse().map_err(|_| "bad M")?;
                let p1: usize = args[2].parse().map_err(|_| "bad P1")?;
                let p_tot = p1 + m;
                let g_off = m * p1;
                let dims = [m * (m + 1) / 2, g_off + m * (m + 1) / 2, m * p_tot];
                let sg = load(&args[3])?;
                let sl = load(&args[4])?;
                push_mapped(&mut terms, &sg, dims, false,
                    &|i| i,
                    &|i| i,
                    &|i| (i / p1) * p_tot + (i % p1));
                push_mapped(&mut terms, &sl, dims, false,
                    &|i| i,
                    &|i| g_off + i,
                    &|i| (i / m) * p_tot + p1 + (i % m));
                format!("ugl{m}x{p1}")
            }
            "ugs" | "ugw" | "ugk" => {
                let xk = match kind {
                    "ugs" => fmm::scheme::Kind::S,
                    "ugw" => fmm::scheme::Kind::W,
                    _ => fmm::scheme::Kind::K,
                };
                let m: usize = args[1].parse().map_err(|_| "bad M")?;
                let p1: usize = args[2].parse().map_err(|_| "bad P1")?;
                let p_tot = p1 + m;
                let g_off = m * p1;
                let dims = [m * (m + 1) / 2, g_off + xk.params(m), m * p_tot];
                let sg = load(&args[3])?;
                let sx = load(&args[4])?;
                push_mapped(&mut terms, &sg, dims, false,
                    &|i| i,
                    &|i| i,
                    &|i| (i / p1) * p_tot + (i % p1));
                push_mapped(&mut terms, &sx, dims, false,
                    &|i| i,
                    &|i| g_off + i,
                    &|i| (i / m) * p_tot + p1 + (i % m));
                format!("{kind}{m}x{p1}")
            }
            "ggl" => {
                let m: usize = args[1].parse().map_err(|_| "bad M")?;
                let k: usize = args[2].parse().map_err(|_| "bad K")?;
                let p1: usize = args[3].parse().map_err(|_| "bad P1")?;
                let p_tot = p1 + k;
                let g_off = k * p1;
                let dims = [m * k, g_off + k * (k + 1) / 2, m * p_tot];
                let sg = load(&args[4])?;
                let su = load(&args[5])?; // ug<k>x<m> computing L^T * G^T = (G * L)^T!
                push_mapped(&mut terms, &sg, dims, false,
                    &|i| i,
                    &|i| i,
                    &|i| (i / p1) * p_tot + (i % p1));
                // G * L: (L^T * G^T)_{col, i} = sum_{j >= col} L_{j, col} * G_{i, j}
                // L^T is upper-triangular with L^T[col, j] = L[j, col] = ut_idx(k, col, j)!
                // So ug<k>x<m> applied to (A_u = L^T, B_u = G^T) gives C_u[col, i] = (G*L)[i, col]!
                push_mapped(&mut terms, &su, dims, true,
                    &|i| (i % m) * k + (i / m),
                    &|i| g_off + i,
                    &|i| (i % m) * p_tot + p1 + (i / m));
                format!("ggl{m}x{k}x{p1}")
            }
            _ => return Err(format!("unsupported rect-seed kind {kind:?}")),
        };
        let fmt = fmm::scheme::Format::parse(&fmt_str)?;
        if mode == "f2" {
            let mut f2_terms = Vec::with_capacity(terms.len());
            for [a, b, c] in &terms {
                let mut tp = [0u128; 3];
                for (d, v) in [a, b, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        if q.d % 2 == 0 { return Err(format!("even den {} cannot reduce mod 2", q.d)); }
                        if q.n.rem_euclid(2) != 0 { tp[d] |= 1u128 << i; }
                    }
                }
                if tp[0] != 0 && tp[1] != 0 && tp[2] != 0 { f2_terms.push(tp); }
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F2, terms: f2_terms, neg: Vec::new(), two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{fmt_str}_seed_r{}", s.rank()), "fmm rect-seed"));
        }
        if mode == "f3" {
            let (mut pos, mut neg) = (Vec::with_capacity(terms.len()), Vec::with_capacity(terms.len()));
            for [a, b, c] in &terms {
                let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
                for (d, v) in [a, b, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        let dd = q.d.rem_euclid(3);
                        if dd == 0 { return Err(format!("den {} div by 3", q.d)); }
                        match (q.n * dd).rem_euclid(3) {
                            1 => tp[d] |= 1u128 << i,
                            2 => tn[d] |= 1u128 << i,
                            _ => {}
                        }
                    }
                }
                if (tp[0] | tn[0]) != 0 && (tp[1] | tn[1]) != 0 && (tp[2] | tn[2]) != 0 {
                    pos.push(tp);
                    neg.push(tn);
                }
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::F3, terms: pos, neg, two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{fmt_str}_seed_r{}", s.rank()), "fmm rect-seed"));
        }
        if mode == "zt" {
            let (mut pos, mut neg) = (Vec::with_capacity(terms.len()), Vec::with_capacity(terms.len()));
            for [a, b, c] in &terms {
                let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
                for (d, v) in [a, b, c].iter().enumerate() {
                    for (i, &q) in v.iter().enumerate() {
                        if q.n == 0 { continue; }
                        if q.d != 1 || q.n.abs() > 1 { return Err(format!("non-ZT entry {}/{}", q.n, q.d)); }
                        if q.n > 0 { tp[d] |= 1u128 << i; } else { tn[d] |= 1u128 << i; }
                    }
                }
                pos.push(tp);
                neg.push(tn);
            }
            let s = fmm::scheme::Scheme { fmt, ring: fmm::scheme::Ring::ZT, terms: pos, neg, two: Vec::new() };
            s.verify()?;
            return Ok(s.to_text(&format!("{fmt_str}_seed_r{}", s.rank()), "fmm rect-seed"));
        }
        Err(format!("unsupported mode {mode:?}, expected f2|f3|zt"))
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("rect-seed: {e}"); 2 }
    }
}

/// `fmm kt-residual N`: inspects the residual tensor after subtracting C(N, 3) skew-symmetric
/// triple aggregates `T_{i,j,k}(s1)` from `kt_N`, verifying decoupling into N row tensors of
/// size `(N-1) x (N-1) x N` and printing per-row residual slice matrices for algebraic analysis.
pub fn kt_residual_main(args: &[String]) -> i32 {
    let run = || -> Result<(), String> {
        let [n_str] = args else { return Err("usage: fmm kt-residual N".into()); };
        let n: usize = n_str.parse().map_err(|_| format!("invalid N: {n_str:?}"))?;
        let d_k = n * (n - 1) / 2;
        let d_s = n * (n + 1) / 2;
        let want = build("kt", n)?;
        let sign = |e: usize| -> i128 { if e % 2 == 0 { 1 } else { -1 } };
        let k_idx = |i: usize, j: usize| -> (usize, i128) { pol(b'k', n, i, j).unwrap() };
        let s_idx = |i: usize, j: usize| -> usize { sym_idx(n, i, j) };
        for (name, mode) in [("alt_k-j-1", 0usize), ("const_plus1", 1), ("alt_i+j+k", 2)] {
            let mut rem = want.clone();
            for i in 0..n {
                for j in (i + 1)..n {
                    for k in (j + 1)..n {
                        let s1 = match mode {
                            0 => sign(k - j - 1),
                            1 => 1,
                            _ => sign(i + j + k),
                        };
                        let mut a = vec![Q::ZERO; d_k];
                        let mut b = vec![Q::ZERO; d_k];
                        let mut c = vec![Q::ZERO; d_s];
                        let (aik, _) = k_idx(i, k);
                        let (aij, _) = k_idx(i, j);
                        let (bjk, _) = k_idx(j, k);
                        a[aik] = Q::new(1, 1);
                        a[aij] = Q::new(s1, 1);
                        b[bjk] = Q::new(1, 1);
                        b[aik] = Q::new(1, 1);
                        c[s_idx(i, j)] = Q::new(1, 1);
                        c[s_idx(i, k)] = Q::new(-s1, 1);
                        c[s_idx(j, k)] = Q::new(s1, 1);
                        for (x, &vx) in a.iter().enumerate().filter(|(_, q)| q.n != 0) {
                            for (y, &vy) in b.iter().enumerate().filter(|(_, q)| q.n != 0) {
                                let xy = vx * vy;
                                for (z, &vz) in c.iter().enumerate().filter(|(_, q)| q.n != 0) {
                                    let p = xy * vz;
                                    let e = rem.entry((x, y, z)).or_insert(Q::ZERO);
                                    *e = *e + Q::new(-p.n, p.d);
                                }
                            }
                        }
                    }
                }
            }
            rem.retain(|_, v| v.n != 0);
            // Count any remaining 3-distinct-index monomials (should be 0!)
            let mut cross = 0usize;
            let mut shared_2 = 0usize;
            for (&(x, y, z), _) in &rem {
                let mut ka = (0, 0);
                let mut kb = (0, 0);
                for p in 0..n {
                    for q in (p + 1)..n {
                        if k_idx(p, q).0 == x { ka = (p, q); }
                        if k_idx(p, q).0 == y { kb = (p, q); }
                    }
                }
                let (ci, ck) = fmm::scheme::ut_pair(n, z);
                let mut common = 0;
                for r in 0..n {
                    if (r == ka.0 || r == ka.1) && (r == kb.0 || r == kb.1) && (r == ci || r == ck) {
                        common += 1;
                    }
                }
                if common == 0 { cross += 1; } else if common == 2 { shared_2 += 1; }
            }
            println!("kt{n} triple-mode={name}: C(n,3)={} rem_nnz={} cross_3idx={cross} ambiguous_2row={shared_2}",
                n * n.saturating_sub(1) * n.saturating_sub(2) / 6, rem.len());
        }
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => { eprintln!("kt-residual: {e}"); 2 }
    }
}

/// Inner 2x2 exact pure-ZT bilinear schemes in full 2x2 matrix coordinates `[r*2 + c]`.
/// Each entry is `([a00,a01,a10,a11], [b00,b01,b10,b11], [c00,c01,c10,c11])` over `{-1, 0, +1}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Inner2 {
    UU2,     // U*U -> U (rank 4)
    UL2,     // U*L -> G (rank 5)
    UGtoU2,  // U*G -> U (rank 5)
    GUtoU2,  // G*U -> U (rank 5)
    UG2,     // U*G -> G (rank 6)
    GU2,     // G*U -> G (rank 6)
    GL2,     // G*L -> G (rank 6)
    GT2,     // G*G -> U (rank 6)
    GG2,     // G*G -> G (rank 7, Strassen pure Z_T)
}

impl Inner2 {
    fn rank(self) -> usize {
        match self {
            Inner2::UU2 => 4,
            Inner2::UL2 | Inner2::UGtoU2 | Inner2::GUtoU2 => 5,
            Inner2::UG2 | Inner2::GU2 | Inner2::GL2 | Inner2::GT2 => 6,
            Inner2::GG2 => 7,
        }
    }

    fn terms(self) -> &'static [([i128; 4], [i128; 4], [i128; 4])] {
        // Indices: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
        const UU2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            ([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]),
            ([1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]),
            ([0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]),
        ];
        const UL2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            ([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]),
            ([0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 0]),
            ([0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]),
        ];
        const UG_TO_U2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            ([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]),
            ([1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]),
            ([0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]),
        ];
        const GU_TO_U2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            ([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]),
            ([1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]),
            ([0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]),
            ([0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]),
        ];
        const UG2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            ([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]),
            ([1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]),
            ([0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 0]),
            ([0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]),
        ];
        const GU2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            ([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]),
            ([1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]),
            ([0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0]),
            ([0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]),
            ([0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]),
        ];
        const GL2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            ([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]),
            ([0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0]),
            ([0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 0]),
            ([0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]),
        ];
        const GT2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            ([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]),
            ([1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]),
            ([0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]),
            ([0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]),
            ([0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]),
        ];
        const GG2: &[([i128; 4], [i128; 4], [i128; 4])] = &[
            // Strassen <2,2,2>:7 over pure Z_T:
            ([1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]),
            ([0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, -1]),
            ([1, 0, 0, 0], [0, 1, 0, -1], [0, 1, 0, 1]),
            ([0, 0, 0, 1], [-1, 0, 1, 0], [1, 0, 1, 0]),
            ([1, 1, 0, 0], [0, 0, 0, 1], [-1, 1, 0, 0]),
            ([-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]),
            ([0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]),
        ];
        match self {
            Inner2::UU2 => UU2,
            Inner2::UL2 => UL2,
            Inner2::UGtoU2 => UG_TO_U2,
            Inner2::GUtoU2 => GU_TO_U2,
            Inner2::UG2 => UG2,
            Inner2::GU2 => GU2,
            Inner2::GL2 => GL2,
            Inner2::GT2 => GT2,
            Inner2::GG2 => GG2,
        }
    }
}

fn is_diag_only_ut(m: usize, v: &[Q]) -> bool {
    let mut any = false;
    for i in 0..m {
        for j in i..m {
            if v[sym_idx(m, i, j)].n != 0 {
                any = true;
                if i != j {
                    return false;
                }
            }
        }
    }
    any
}

fn classify_block_rev_term(base_op: &str, m: usize, term: &[Vec<Q>; 3]) -> Inner2 {
    let a_diag = is_diag_only_ut(m, &term[0]);
    match base_op {
        "ug" => {
            if a_diag { Inner2::UG2 } else { Inner2::GG2 }
        }
        "ul" => {
            // Note: in our convention `pol(b'l', m, r, c)` maps `(r, c)` (`r >= c`) to `sym_idx(m, c, r)`,
            // so diagonal entries of `L` are still exactly `sym_idx(m, i, i)`.
            let b_diag = is_diag_only_ut(m, &term[1]);
            match (a_diag, b_diag) {
                (true, true) => Inner2::UL2,
                (true, false) => Inner2::UG2,
                (false, true) => Inner2::GL2,
                (false, false) => Inner2::GG2,
            }
        }
        "uu" => {
            let b_diag = is_diag_only_ut(m, &term[1]);
            let c_diag = is_diag_only_ut(m, &term[2]);
            match (a_diag, b_diag, c_diag) {
                (true, true, _) => Inner2::UU2,
                (true, false, true) => Inner2::UGtoU2,
                (false, true, true) => Inner2::GUtoU2,
                (true, false, false) => Inner2::UG2,
                (false, true, false) => Inner2::GU2,
                (false, false, true) => Inner2::GT2,
                (false, false, false) => Inner2::GG2,
            }
        }
        _ => Inner2::GG2,
    }
}

fn block_rev_expand(op: &str, m: usize, outer: &[[Vec<Q>; 3]]) -> Result<(Vec<[Vec<Q>; 3]>, String), String> {
    let (base_op, swap_ac) = match op {
        "ug" => ("ug", false),
        "gt" => ("ug", true),
        "ul" => ("ul", false),
        "uu" => ("uu", false),
        "ut" => ("uu", true),
        _ => return Err(format!("block-rev supports op in ug|gt|ul|uu|ut, got {op:?}")),
    };
    let (ka, kb, kc): (u8, u8, u8) = match base_op {
        "ug" => (b'u', b'g', b'g'),
        "ul" => (b'u', b'l', b'g'),
        "uu" => (b'u', b'u', b'u'),
        _ => unreachable!(),
    };
    let n = 2 * m;
    let dims = mode_dims(base_op, n);
    let unpack_outer = |kind: u8, vec: &[Q]| -> Vec<(usize, usize, Q)> {
        let mut out = Vec::new();
        for i in 0..m {
            for j in 0..m {
                if let Some((idx, sg)) = pol(kind, m, i, j) {
                    let q = vec[idx];
                    if q.n != 0 {
                        out.push((i, j, if sg < 0 { -q } else { q }));
                    }
                }
            }
        }
        out
    };
    let mut counts = [0usize; 9];
    let mut terms: Vec<[Vec<Q>; 3]> = Vec::new();
    for oterm in outer {
        let inner = classify_block_rev_term(base_op, m, oterm);
        counts[inner as usize] += 1;
        let oa = unpack_outer(ka, &oterm[0]);
        let ob = unpack_outer(kb, &oterm[1]);
        let oc = unpack_outer(kc, &oterm[2]);
        for &(ua, vb, wc) in inner.terms() {
            let mut ga = vec![Q::ZERO; dims[0]];
            let mut gb = vec![Q::ZERO; dims[1]];
            let mut gc = vec![Q::ZERO; dims[2]];
            for &(bi, bj, q) in &oa {
                for r in 0..2 {
                    for s in 0..2 {
                        let coef = ua[r * 2 + s];
                        if coef == 0 { continue; }
                        if let Some((gi, sg)) = pol(ka, n, 2 * bi + r, 2 * bj + s) {
                            ga[gi] = ga[gi] + q * Q::new(coef * sg, 1);
                        }
                    }
                }
            }
            for &(bi, bj, q) in &ob {
                for r in 0..2 {
                    for s in 0..2 {
                        let coef = vb[r * 2 + s];
                        if coef == 0 { continue; }
                        if let Some((gi, sg)) = pol(kb, n, 2 * bi + r, 2 * bj + s) {
                            gb[gi] = gb[gi] + q * Q::new(coef * sg, 1);
                        }
                    }
                }
            }
            for &(bi, bj, q) in &oc {
                for r in 0..2 {
                    for s in 0..2 {
                        let coef = wc[r * 2 + s];
                        if coef == 0 { continue; }
                        if let Some((gi, sg)) = pol(kc, n, 2 * bi + r, 2 * bj + s) {
                            gc[gi] = gc[gi] + q * Q::new(coef * sg, 1);
                        }
                    }
                }
            }
            if ga.iter().any(|q| q.n != 0) && gb.iter().any(|q| q.n != 0) && gc.iter().any(|q| q.n != 0) {
                if swap_ac {
                    terms.push([gc, gb, ga]);
                } else {
                    terms.push([ga, gb, gc]);
                }
            }
        }
    }
    let stats = format!(
        "outer_rank={} -> {op}{n}_rank={} (uu2={} ul2={} ug2u={} gu2u={} ug2={} gu2={} gl2={} gt2={} gg2={})",
        outer.len(), terms.len(),
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7], counts[8]
    );
    Ok((terms, stats))
}

/// `fmm block-rev (ug|gt|ul|uu|ut) M OUTER_FILE`: reverse outer-blocking (`M x M (x) 2 x 2 -> 2M x 2M`)
/// classifying each outer term into exact 2x2 pure-Z_T inner schemes (`uu2=4, ul2/ug2u/gu2u=5, ug2/gu2/gl2/gt2=6, gg2=7`),
/// verifying exactness (`mismatches=0`) and printing the resulting `2M x 2M` scheme to stdout.
pub fn block_rev_main(args: &[String]) -> i32 {
    let [op, m_str, path] = args else {
        eprintln!("usage: fmm block-rev (ug|gt|ul|uu|ut) M OUTER_FILE");
        return 2;
    };
    let run = || -> Result<String, String> {
        let m: usize = m_str.parse().map_err(|_| format!("invalid M: {m_str:?}"))?;
        let base_op = match op.as_str() {
            "ug" | "gt" => "ug",
            "ul" => "ul",
            "uu" | "ut" => "uu",
            _ => return Err(format!("unsupported block-rev op {op:?}")),
        };
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let outer = load_terms(base_op, m, &text)?;
        verify_exact_q(base_op, m, &outer)?;
        let (terms, stats) = block_rev_expand(op, m, &outer)?;
        let n = 2 * m;
        verify_exact_q(op, n, &terms)?;
        eprintln!("block-rev OK: {stats}");
        let src = format!("fmm block-rev {op} {m} {path} ({stats})");
        Ok(format_assembled_scheme(op, n, &terms, &src))
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("block-rev: {e}"); 2 }
    }
}

/// `fmm block-rev-scan (ug|ul|uu) M FILE...`: fast weighted reverse-blocking cost report for a list of outer schemes.
pub fn block_rev_scan_main(args: &[String]) -> i32 {
    if args.len() < 3 {
        eprintln!("usage: fmm block-rev-scan (ug|ul|uu) M FILE...");
        return 2;
    }
    let op = args[0].as_str();
    let m: usize = match args[1].parse() {
        Ok(v) => v,
        Err(_) => { eprintln!("invalid M: {}", args[1]); return 2; }
    };
    for path in &args[2..] {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => { eprintln!("{path}: {e}"); continue; }
        };
        match load_terms(op, m, &text) {
            Ok(outer) => {
                let mut counts = [0usize; 9];
                let mut cost = 0usize;
                for t in &outer {
                    let k = classify_block_rev_term(op, m, t);
                    counts[k as usize] += 1;
                    cost += k.rank();
                }
                println!(
                    "{cost}\t{op}{}\touter={}\tuu2={}\tul2={}\tug2u={}\tgu2u={}\tug2={}\tgu2={}\tgl2={}\tgt2={}\tgg2={}\t{path}",
                    2 * m, outer.len(),
                    counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7], counts[8]
                );
            }
            Err(e) => eprintln!("{path}: parse error: {e}"),
        }
    }
    0
}

/// Closed-form pure-Z_T 1-column matrix-vector product `X_n * v` for `X` in `K` (rank `n(n+1)/2 - 1`),
/// `S` (rank `n(n+1)/2`), or `W` (rank `n(n+1)/2`). Returns `[a_vec, b_vec (len n), c_vec (len n)]`.
fn analytic_panel_1col(kind: u8, n: usize) -> Vec<[Vec<Q>; 3]> {
    let da = kind_dim(kind, n);
    let mut terms = Vec::new();
    match kind {
        b'k' => {
            // Pair terms (0 <= i < j < n): K_{i,j} * (v_j - v_i) -> e_i + e_j - e_{n-1} (or e_i if j == n-1)
            for i in 0..n {
                for j in (i + 1)..n {
                    let (idx, _) = pol(b'k', n, i, j).unwrap();
                    let mut a = vec![Q::ZERO; da];
                    let mut b = vec![Q::ZERO; n];
                    let mut c = vec![Q::ZERO; n];
                    a[idx] = Q::ONE;
                    b[i] = -Q::ONE;
                    b[j] = Q::ONE;
                    c[i] = Q::ONE;
                    if j < n - 1 {
                        c[j] = Q::ONE;
                        c[n - 1] = -Q::ONE;
                    }
                    terms.push([a, b, c]);
                }
            }
            // Row-sum correction terms (0 <= i < n - 1): (sum_{j>i} K_{i,j} - sum_{j<i} K_{j,i}) * v_i -> e_i - e_{n-1}
            for i in 0..(n - 1) {
                let mut a = vec![Q::ZERO; da];
                let mut b = vec![Q::ZERO; n];
                let mut c = vec![Q::ZERO; n];
                for j in 0..n {
                    if let Some((idx, sg)) = pol(b'k', n, i, j) {
                        a[idx] = Q::new(sg, 1);
                    }
                }
                b[i] = Q::ONE;
                c[i] = Q::ONE;
                c[n - 1] = -Q::ONE;
                terms.push([a, b, c]);
            }
        }
        b's' => {
            // Pair terms (0 <= i < j < n): S_{i,j} * (v_i + v_j) -> e_i + e_j
            for i in 0..n {
                for j in (i + 1)..n {
                    let (idx, _) = pol(b's', n, i, j).unwrap();
                    let mut a = vec![Q::ZERO; da];
                    let mut b = vec![Q::ZERO; n];
                    let mut c = vec![Q::ZERO; n];
                    a[idx] = Q::ONE;
                    b[i] = Q::ONE;
                    b[j] = Q::ONE;
                    c[i] = Q::ONE;
                    c[j] = Q::ONE;
                    terms.push([a, b, c]);
                }
            }
            // Diagonal correction terms (0 <= i < n): (S_{i,i} - sum_{j!=i} S_{i,j}) * v_i -> e_i
            for i in 0..n {
                let mut a = vec![Q::ZERO; da];
                let mut b = vec![Q::ZERO; n];
                let mut c = vec![Q::ZERO; n];
                for j in 0..n {
                    let (idx, _) = pol(b's', n, i, j).unwrap();
                    a[idx] = if i == j { Q::ONE } else { -Q::ONE };
                }
                b[i] = Q::ONE;
                c[i] = Q::ONE;
                terms.push([a, b, c]);
            }
        }
        b'w' => {
            // Pair terms (0 <= i < j < n): W_{i,j} * (v_i + v_j) -> e_i - e_j
            for i in 0..n {
                for j in (i + 1)..n {
                    let (idx, _) = pol(b'w', n, i, j).unwrap();
                    let mut a = vec![Q::ZERO; da];
                    let mut b = vec![Q::ZERO; n];
                    let mut c = vec![Q::ZERO; n];
                    a[idx] = Q::ONE;
                    b[i] = Q::ONE;
                    b[j] = Q::ONE;
                    c[i] = Q::ONE;
                    c[j] = -Q::ONE;
                    terms.push([a, b, c]);
                }
            }
            // Diagonal correction terms (0 <= i < n): (W_{i,i} - sum_{j>i} W_{i,j} + sum_{j<i} W_{j,i}) * v_i -> e_i
            for i in 0..n {
                let mut a = vec![Q::ZERO; da];
                let mut b = vec![Q::ZERO; n];
                let mut c = vec![Q::ZERO; n];
                for j in 0..n {
                    let (idx, sg) = pol(b'w', n, i, j).unwrap();
                    a[idx] = if i == j { Q::ONE } else { Q::new(-sg, 1) };
                }
                b[i] = Q::ONE;
                c[i] = Q::ONE;
                terms.push([a, b, c]);
            }
        }
        _ => unreachable!(),
    }
    terms
}

/// `fmm tile-cols (kg|sg|wg) N P1 FILE1 [P2 FILE2 ...]`:
/// Tiles verified column-panel schemes (`kg<N>x<P>`, `sg<N>x<P>`, `wg<N>x<P>`) horizontally into a full
/// `kgN`/`sgN`/`wgN` scheme. Passing `1 auto` inserts a closed-form pure-Z_T 1-column panel
/// (`n(n+1)/2 - 1` for `kg`, `n(n+1)/2` for `sg`/`wg`). Independently verifies `mismatches=0`.
pub fn tile_cols_main(args: &[String]) -> i32 {
    let run = || -> Result<String, String> {
        if args.len() < 4 || (args.len() - 2) % 2 != 0 {
            return Err("usage: fmm tile-cols (kg|sg|wg) N P1 FILE1 [P2 FILE2 ... | 1 auto]".into());
        }
        let op = args[0].as_str();
        let kind = match op {
            "kg" => b'k',
            "sg" => b's',
            "wg" => b'w',
            _ => return Err(format!("tile-cols supports op in kg|sg|wg, got {op:?}")),
        };
        let n: usize = args[1].parse().map_err(|_| format!("invalid N: {}", args[1]))?;
        let da = kind_dim(kind, n);
        let mut col_off = 0usize;
        let mut out: Vec<[Vec<Q>; 3]> = Vec::new();
        for pair in args[2..].chunks_exact(2) {
            let p: usize = pair[0].parse().map_err(|_| format!("invalid panel width: {}", pair[0]))?;
            let path = pair[1].as_str();
            let panel = if path == "auto" {
                if p != 1 {
                    return Err("auto panel only supports width P=1".into());
                }
                analytic_panel_1col(kind, n)
            } else {
                let txt = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                parse_fmm(&txt)?
            };
            for [pa, pb, pc] in &panel {
                if pa.len() != da || pb.len() != n * p || pc.len() != n * p {
                    return Err(format!("{path}: panel dims [{},{},{}] != expected [{da},{},{}]", pa.len(), pb.len(), pc.len(), n * p, n * p));
                }
                let mut b = vec![Q::ZERO; n * n];
                let mut c = vec![Q::ZERO; n * n];
                for row in 0..n {
                    for k in 0..p {
                        b[row * n + col_off + k] = pb[row * p + k];
                        c[row * n + col_off + k] = pc[row * p + k];
                    }
                }
                out.push([pa.clone(), b, c]);
            }
            col_off += p;
        }
        if col_off != n {
            return Err(format!("sum of panel widths {col_off} != N={n}"));
        }
        verify_exact_q(op, n, &out)?;
        let src = format!("fmm tile-cols {}", args.join(" "));
        Ok(format_assembled_scheme(op, n, &out, &src))
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("tile-cols: {e}"); 2 }
    }
}

/// Solomonik-Demmel exact bilinear decomposition of the skew-symmetric anticommutator `{K, K'} = K K' + K' K`
/// of rank `C(n, 3) + 3 * C(n, 2)` over Z (all outputs packed as full `n x n` symmetric matrix entries).
fn sd_anticomm_terms(n: usize) -> Vec<[Vec<Q>; 3]> {
    let dk = n * n.saturating_sub(1) / 2;
    let k_idx = |i: usize, j: usize| -> (usize, i128) { pol(b'k', n, i, j).unwrap() };
    let mut terms = Vec::with_capacity(n * n.saturating_sub(1) * n.saturating_sub(2) / 6 + 3 * dk);
    let add_sym_c = |c: &mut [Q], i: usize, j: usize, v: Q| {
        c[i * n + j] = c[i * n + j] + v;
        if i != j {
            c[j * n + i] = c[j * n + i] + v;
        }
    };
    // 1. C(n, 3) symmetric triple terms for 0 <= i < j < k < n:
    //    (K_{i,j} + K_{j,k} - K_{i,k}) * (K'_{i,j} + K'_{j,k} - K'_{i,k}) * (C_{i,j} + C_{j,k} + C_{i,k})
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let mut a = vec![Q::ZERO; dk];
                let mut b = vec![Q::ZERO; dk];
                let mut c = vec![Q::ZERO; n * n];
                let (eij, _) = k_idx(i, j);
                let (ejk, _) = k_idx(j, k);
                let (eik, _) = k_idx(i, k);
                a[eij] = Q::ONE;
                a[ejk] = Q::ONE;
                a[eik] = -Q::ONE;
                b[eij] = Q::ONE;
                b[ejk] = Q::ONE;
                b[eik] = -Q::ONE;
                add_sym_c(&mut c, i, j, Q::ONE);
                add_sym_c(&mut c, j, k, Q::ONE);
                add_sym_c(&mut c, i, k, Q::ONE);
                terms.push([a, b, c]);
            }
        }
    }
    // 2. 3 * C(n, 2) edge correction terms for 0 <= i < j < n:
    for i in 0..n {
        for j in (i + 1)..n {
            let (eij, _) = k_idx(i, j);
            // Term 1: K_{i,j} * K'_{i,j} * (-2 C_{i,i} - 2 C_{j,j} - (n-2) C_{i,j} - sum_{k!=i,j} (C_{i,k} + C_{j,k}))
            {
                let mut a = vec![Q::ZERO; dk];
                let mut b = vec![Q::ZERO; dk];
                let mut c = vec![Q::ZERO; n * n];
                a[eij] = Q::ONE;
                b[eij] = Q::ONE;
                add_sym_c(&mut c, i, i, Q::new(-2, 1));
                add_sym_c(&mut c, j, j, Q::new(-2, 1));
                if n > 2 {
                    add_sym_c(&mut c, i, j, Q::new(-((n as i128) - 2), 1));
                }
                for k in 0..n {
                    if k != i && k != j {
                        add_sym_c(&mut c, i, k, -Q::ONE);
                        add_sym_c(&mut c, j, k, -Q::ONE);
                    }
                }
                terms.push([a, b, c]);
            }
            // Vector v_{i,j} = sum_{k != i, j} (K_{j,k} - K_{i,k})
            let mut vdiff = vec![Q::ZERO; dk];
            for k in 0..n {
                if k != i && k != j {
                    let (ejk, sjk) = k_idx(j, k);
                    let (eik, sik) = k_idx(i, k);
                    vdiff[ejk] = vdiff[ejk] + Q::new(sjk, 1);
                    vdiff[eik] = vdiff[eik] + Q::new(-sik, 1);
                }
            }
            // Term 2: -K_{i,j} * vdiff(K') * C_{i,j}
            {
                let mut a = vec![Q::ZERO; dk];
                let mut c = vec![Q::ZERO; n * n];
                a[eij] = -Q::ONE;
                add_sym_c(&mut c, i, j, Q::ONE);
                terms.push([a, vdiff.clone(), c]);
            }
            // Term 3: -vdiff(K) * K'_{i,j} * C_{i,j}
            {
                let mut b = vec![Q::ZERO; dk];
                let mut c = vec![Q::ZERO; n * n];
                b[eij] = -Q::ONE;
                add_sym_c(&mut c, i, j, Q::ONE);
                terms.push([vdiff, b, c]);
            }
        }
    }
    terms
}

/// `fmm assemble-kk N LIE_FILE`: assembles full skew-symmetric matrix product `K * K'` (`kkN`) via
/// Jordan-Lie splitting `K K' = (1/2) {K, K'} + (1/2) [K, K']`, combining the closed-form
/// Solomonik-Demmel anticommutator (`C(N,3) + 3 C(N,2)`) with a verified `lieN` Lie-bracket scheme.
pub fn assemble_kk_main(args: &[String]) -> i32 {
    let [n_str, path] = args else {
        eprintln!("usage: fmm assemble-kk N LIE_FILE");
        return 2;
    };
    let run = || -> Result<String, String> {
        let n: usize = n_str.parse().map_err(|_| format!("invalid N: {n_str:?}"))?;
        let dk = n * n.saturating_sub(1) / 2;
        let txt = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let lie = load_terms("lie", n, &txt)?;
        verify_exact_q("lie", n, &lie)?;
        let half = Q::new(1, 2);
        let mut out = sd_anticomm_terms(n);
        for [_, _, c] in &mut out {
            for q in c.iter_mut() {
                if q.n != 0 { *q = *q * half; }
            }
        }
        for [a, b, c_lie] in &lie {
            if a.len() != dk || b.len() != dk || c_lie.len() != dk {
                return Err(format!("{path}: lie{n} factor len mismatch"));
            }
            let mut c = vec![Q::ZERO; n * n];
            for i in 0..n {
                for j in (i + 1)..n {
                    let (idx, _) = pol(b'k', n, i, j).unwrap();
                    let v = c_lie[idx];
                    if v.n != 0 {
                        let hv = v * half;
                        c[i * n + j] = hv;
                        c[j * n + i] = -hv;
                    }
                }
            }
            out.push([a.clone(), b.clone(), c]);
        }
        verify_exact_q("kk", n, &out)?;
        let src = format!("fmm assemble-kk {n} {path} (SD-anticomm {} + lie{n} {} = {})", out.len() - lie.len(), lie.len(), out.len());
        Ok(format_assembled_scheme("kk", n, &out, &src))
    };
    match run() {
        Ok(s) => { print!("{s}"); 0 }
        Err(e) => { eprintln!("assemble-kk: {e}"); 2 }
    }
}

/// Returns 0 when the scheme matches the tensor, 1 otherwise (printed summary line as before).
pub fn main(args: &[String]) -> i32 {
    let [op, n, path] = args else {
        eprintln!("usage: fmm verify-struct OP N SCHEME.txt   (OP in ut, gt, st, kt, wt, uu, oct, or a product XY with X, Y in g, u, l, s, w, k)");
        return 2;
    };
    let run = || -> Result<i32, String> {
        let n: usize = n.parse().map_err(|e| format!("N: {e}"))?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let terms = load_terms(op, n, &text)?;
        let want = build(op, n)?;
        let mut got: Tensor = HashMap::new();
        for [a, b, c] in &terms {
            let nz = |v: &Vec<Q>| v.iter().enumerate().filter(|x| !x.1.n.eq(&0)).map(|(i, &q)| (i, q)).collect::<Vec<_>>();
            let (ia, ib, ic) = (nz(a), nz(b), nz(c));
            for &(x, vx) in &ia {
                for &(y, vy) in &ib {
                    let p = vx * vy;
                    for &(z, vz) in &ic {
                        let e = got.entry((x, y, z)).or_insert(Q::ZERO);
                        *e = *e + p * vz;
                    }
                }
            }
        }
        got.retain(|_, v| v.n != 0);
        let keys: std::collections::HashSet<_> = got.keys().chain(want.keys()).collect();
        // `# field=F3` files are schemes over F3 (entries 0, 1, -1 read as integers): compare modulo 3.
        let f3 = text.lines().any(|l| l.trim() == "# field=F3");
        let differs = |a: Q, b: Q| if f3 { a.d != 1 || b.d != 1 || (a.n - b.n).rem_euclid(3) != 0 } else { a != b };
        let bad = keys.iter().filter(|k| differs(got.get(k).copied().unwrap_or(Q::ZERO), want.get(k).copied().unwrap_or(Q::ZERO))).count();
        let nnz: usize = terms.iter().flat_map(|t| t.iter()).map(|f| f.iter().filter(|q| q.n != 0).count()).sum();
        let mut dens: Vec<i128> = terms.iter().flat_map(|t| t.iter()).flat_map(|f| f.iter().map(|q| q.d)).collect();
        dens.sort_unstable();
        dens.dedup();
        let shown: Vec<String> = dens.iter().take(8).map(|d| d.to_string()).collect();
        // `naive` = nonzero entries of the tensor (one product each); `maxden` = largest entry denominator;
        // `lcmden` = lcm of all entry denominators (the scheme is exact over Z[1/lcmden]).
        // These come after `mismatches=` so that scripts parsing the earlier fields are unaffected.
        println!(
            "{path}: op={op} n={n} rank={} nnz={nnz} denominators=[{}]{}{} mismatches={bad} naive={} maxden={} lcmden={}",
            terms.len(),
            shown.join(", "),
            if dens.len() > 8 { "..." } else { "" },
            if f3 { " (compared modulo 3)" } else { "" },
            want.len(),
            dens.last().copied().unwrap_or(1),
            dens.iter().fold(1i128, |a, &d| lcm(a, d))
        );
        Ok(if bad > 0 { 1 } else { 0 })
    };
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("verify-struct: {e}");
            2
        }
    }
}

// ------------------------------------------------------------------------------------------------
// `fmm showcase-struct DATA_DIR OUT_DIR`: the README images of the structured-products paper in
// github.com/hipotures/conjectures (results/structured-matrix-products-n6). Ranks and the st6 term
// map are read from the scheme files in DATA_DIR and naive counts from the tensors built here; the
// previous values and lower bounds are the constants of Tables 1 and 2 of the paper. Colours follow
// the dark surface of the repository's other showcase images.

const BG: &str = "#191919";
const INK: &str = "#efefef";
const INK2: &str = "#9c9c9c";
const GRID: &str = "#383838";
const WELL: &str = "#262626";
const BLUE: &str = "#338ced";
const ORANGE: &str = "#e76624";
const AQUA: &str = "#00a888";

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn svg_open(w: f64, h: f64, title: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}pt\" height=\"{h}pt\" viewBox=\"0 0 {w} {h}\" font-family=\"DejaVu Sans, Helvetica, Arial, sans-serif\">\n<title>{}</title>\n<rect width=\"{w}\" height=\"{h}\" fill=\"{BG}\"/>\n",
        esc(title)
    )
}

fn txt(x: f64, y: f64, size: f64, fill: &str, anchor: &str, s: &str) -> String {
    format!("<text x=\"{x:.1}\" y=\"{y:.1}\" font-size=\"{size}\" fill=\"{fill}\" text-anchor=\"{anchor}\">{}</text>\n", esc(s))
}

/// Horizontal bar from the baseline x0, square at the baseline and rounded (4 px) at the data end.
fn hbar(x0: f64, y: f64, w: f64, h: f64, fill: &str) -> String {
    let r = 4f64.min(h / 2.0).min(w);
    format!(
        "<path d=\"M{x0:.1},{y:.1} h{:.1} a{r},{r} 0 0 1 {r},{r} v{:.1} a{r},{r} 0 0 1 -{r},{r} h-{:.1} z\" fill=\"{fill}\"/>\n",
        w - r,
        h - 2.0 * r,
        w - r
    )
}

fn scheme_file(dir: &str, file: &str, op: &str, n: usize) -> Result<Vec<[Vec<Q>; 3]>, String> {
    let path = format!("{dir}/{file}");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    load_terms(op, n, &text)
}

fn chart_bounds(dir: &str) -> Result<String, String> {
    // (label, op, n, file, ring, previous, previous note, best lower bound)
    let rows: [(&str, &str, usize, &str, &str, Option<u32>, u32); 6] = [
        ("st6", "st", 6, "st6_r56_q.scheme.txt", "ℤ[1/2]", Some(63), 35),
        ("wt6", "wt", 6, "wt6_r68_q.scheme.txt", "ℤ[1/14]", Some(77), 35),
        ("kt6", "kt", 6, "kt6_r57_q.scheme.txt", "ℤ", None, 26),
        ("ut6", "ut", 6, "ut6_r49_zt.scheme.txt", "{−1, 0, 1}", Some(50), 30),
        ("uu6", "uu", 6, "uu6_r50_zt.scheme.txt", "{−1, 0, 1}", Some(51), 36),
        ("wt5", "wt", 5, "wt5_r41_zt.scheme.txt", "{−1, 0, 1}; over ℚ 40 is known", Some(44), 24),
    ];
    let (w, h) = (504.0, 302.0);
    let (x0, x1, vmax) = (120.0, 470.0, 80.0);
    let sx = |v: f64| x0 + v / vmax * (x1 - x0);
    let (top, rh) = (62.0, 35.0);
    let mut o = svg_open(w, h, "Rank upper bounds for the six tensors");
    o += &txt(12.0, 20.0, 12.0, INK, "start", "Multiplications: previous schemes and this work");
    o += &hbar(12.0, 31.0, 14.0, 8.0, ORANGE);
    o += &txt(30.0, 38.5, 9.5, INK2, "start", "previous (n = 5: catalog; n = 6: announced)");
    o += &hbar(262.0, 31.0, 14.0, 8.0, BLUE);
    o += &txt(280.0, 38.5, 9.5, INK2, "start", "this work");
    o += &format!("<line x1=\"340\" y1=\"29\" x2=\"340\" y2=\"41\" stroke=\"{INK}\" stroke-width=\"1.5\" stroke-dasharray=\"3 2\"/>\n");
    o += &txt(346.0, 38.5, 9.5, INK2, "start", "best lower bound");
    let bottom = top + rh * rows.len() as f64;
    for t in (0..=80).step_by(20) {
        let x = sx(t as f64);
        o += &format!("<line x1=\"{x:.1}\" y1=\"{:.1}\" x2=\"{x:.1}\" y2=\"{bottom:.1}\" stroke=\"{GRID}\" stroke-width=\"1\"/>\n", top - 4.0);
        o += &txt(x, bottom + 12.0, 9.0, INK2, "middle", &t.to_string());
    }
    o += &txt((x0 + x1) / 2.0, bottom + 25.0, 9.0, INK2, "middle", "number of multiplications (tensor rank upper bound)");
    for (k, (label, op, n, file, ring, prev, lb)) in rows.iter().enumerate() {
        let y = top + rh * k as f64;
        let terms = scheme_file(dir, file, op, *n)?;
        let naive = build(op, *n)?.len();
        o += &txt(x0 - 8.0, y + 15.0, 11.0, INK, "end", label);
        o += &txt(x0 - 8.0, y + 27.0, 8.5, INK2, "end", &format!("naive {naive}"));
        match prev {
            Some(p) => {
                o += &hbar(x0, y + 4.0, sx(*p as f64) - x0, 11.0, ORANGE);
                o += &txt(sx(*p as f64) + 4.0, y + 13.0, 9.0, INK2, "start", &p.to_string());
            }
            None => o += &txt(x0 + 4.0, y + 13.0, 9.0, INK2, "start", "none published"),
        }
        let r = terms.len() as f64;
        o += &hbar(x0, y + 17.0, sx(r) - x0, 11.0, BLUE);
        o += &txt(sx(r) + 4.0, y + 26.0, 9.0, INK, "start", &format!("{} ({ring})", terms.len()));
        let xl = sx(*lb as f64);
        o += &format!("<line x1=\"{xl:.1}\" y1=\"{:.1}\" x2=\"{xl:.1}\" y2=\"{:.1}\" stroke=\"{INK}\" stroke-width=\"1.5\" stroke-dasharray=\"3 2\"/>\n", y + 1.0, y + 31.0);
    }
    o += "</svg>\n";
    Ok(o)
}

fn chart_st_family(dir: &str) -> Result<String, String> {
    let st6 = scheme_file(dir, "st6_r56_q.scheme.txt", "st", 6)?.len() as f64;
    let ns = [2usize, 3, 4, 5, 6];
    let upper = [4.0, 10.0, 20.0, 35.0, st6]; // n <= 5: catalog of Khoruzhii, Gelss, Pokutta (over Q)
    let lower: [(usize, f64); 4] = [(3, 9.0), (4, 16.0), (5, 24.0), (6, 35.0)]; // Koszul-Young, Table 2
    let mut naive = Vec::new();
    for &n in &ns {
        naive.push(build("st", n)?.len() as f64);
    }
    let binom = |n: usize| ((n + 2) * (n + 1) * n / 6) as f64;
    let (w, h) = (504.0, 302.0);
    let (x0, x1, y0, y1, vmax) = (48.0, 372.0, 62.0, 262.0, 130.0);
    let sx = |n: usize| x0 + (n - 2) as f64 / 4.0 * (x1 - x0);
    let sy = |v: f64| y1 - v / vmax * (y1 - y0);
    let mut o = svg_open(w, h, "The symmetric family st_n");
    o += &txt(12.0, 20.0, 12.0, INK, "start", "st\u{2099}: product of two symmetric n×n matrices (upper triangle)");
    o += &format!("<circle cx=\"18\" cy=\"35\" r=\"4\" fill=\"{BLUE}\"/>\n");
    o += &txt(26.0, 38.5, 9.5, INK2, "start", "best known scheme");
    o += &format!("<line x1=\"132\" y1=\"35\" x2=\"148\" y2=\"35\" stroke=\"{ORANGE}\" stroke-width=\"2\"/>\n");
    o += &txt(152.0, 38.5, 9.5, INK2, "start", "C(n+2, 3)");
    o += &format!("<circle cx=\"216\" cy=\"35\" r=\"3.5\" fill=\"none\" stroke=\"{INK2}\" stroke-width=\"1.5\"/>\n");
    o += &txt(224.0, 38.5, 9.5, INK2, "start", "naive");
    o += &format!("<circle cx=\"268\" cy=\"35\" r=\"4\" fill=\"{AQUA}\"/>\n");
    o += &txt(276.0, 38.5, 9.5, INK2, "start", "Koszul–Young lower bound");
    for t in (0..=125).step_by(25) {
        let y = sy(t as f64);
        o += &format!("<line x1=\"{x0}\" y1=\"{y:.1}\" x2=\"{x1}\" y2=\"{y:.1}\" stroke=\"{GRID}\" stroke-width=\"1\"/>\n");
        o += &txt(x0 - 6.0, y + 3.0, 9.0, INK2, "end", &t.to_string());
    }
    for &n in &ns {
        o += &txt(sx(n), y1 + 14.0, 9.0, INK2, "middle", &format!("n = {n}"));
    }
    let poly = |vals: &[(usize, f64)]| vals.iter().map(|&(n, v)| format!("{:.1},{:.1}", sx(n), sy(v))).collect::<Vec<_>>().join(" ");
    let nv: Vec<(usize, f64)> = ns.iter().copied().zip(naive.iter().copied()).collect();
    o += &format!("<polyline points=\"{}\" fill=\"none\" stroke=\"{INK2}\" stroke-width=\"1.5\"/>\n", poly(&nv));
    for &(n, v) in &nv {
        o += &format!("<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.5\" fill=\"{BG}\" stroke=\"{INK2}\" stroke-width=\"1.5\"/>\n", sx(n), sy(v));
    }
    // Continuous curve x(x+1)(x+2)/6 for x in [2, 6], through the integer points C(n+2, 3).
    let curve: String = (0..=40)
        .map(|k| {
            let x = 2.0 + k as f64 / 10.0;
            format!("{:.1},{:.1}", x0 + k as f64 / 40.0 * (x1 - x0), sy(x * (x + 1.0) * (x + 2.0) / 6.0))
        })
        .collect::<Vec<_>>()
        .join(" ");
    o += &format!("<polyline points=\"{curve}\" fill=\"none\" stroke=\"{ORANGE}\" stroke-width=\"2\"/>\n");
    for &(n, v) in &lower {
        o += &format!("<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4\" fill=\"{AQUA}\" stroke=\"{BG}\" stroke-width=\"2\"/>\n", sx(n), sy(v));
    }
    for (k, &n) in ns.iter().enumerate() {
        debug_assert_eq!(binom(n), upper[k]);
        let (x, y) = (sx(n), sy(upper[k]));
        o += &format!("<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"4.5\" fill=\"{BLUE}\" stroke=\"{BG}\" stroke-width=\"2\"/>\n");
        if (3..6).contains(&n) {
            o += &txt(x + 8.0, y + 13.0, 9.0, INK, "start", &format!("{}", upper[k]));
        }
    }
    let xl = x1 + 12.0;
    o += &txt(xl, sy(126.0) + 3.0, 9.0, INK2, "start", "naive 126");
    o += &txt(xl, sy(56.0) + 3.0, 9.0, INK, "start", "56 = C(8, 3), this work");
    o += &txt(xl, sy(35.0) + 3.0, 9.0, INK2, "start", "≥ 35 (lower bound)");
    o += &txt(xl, sy(56.0) + 15.0, 8.5, INK2, "start", "n ≤ 5: published catalog");
    o += "</svg>\n";
    Ok(o)
}

fn chart_st6_terms(dir: &str) -> Result<String, String> {
    let terms = scheme_file(dir, "st6_r56_q.scheme.txt", "st", 6)?;
    let (w, h) = (504.0, 340.0);
    let (left, top, pitch_x, pitch_y, gap) = (62.0, 52.0, 7.75, 4.0, 8.0);
    let mut o = svg_open(w, h, "The 56 products of the st6 scheme");
    o += &txt(12.0, 20.0, 12.0, INK, "start", &format!("st6: {} products m = (u·a)(v·b); entry γ of AB is Σ w[γ]·m", terms.len()));
    o += &format!("<rect x=\"12\" y=\"30\" width=\"9\" height=\"9\" fill=\"{BLUE}\"/>\n");
    o += &txt(25.0, 38.5, 9.5, INK2, "start", "positive coefficient");
    o += &format!("<rect x=\"128\" y=\"30\" width=\"9\" height=\"9\" fill=\"{ORANGE}\"/>\n");
    o += &txt(141.0, 38.5, 9.5, INK2, "start", "negative coefficient (magnitudes not shown)");
    let names = ["u: 21 entries of A", "v: 21 entries of B", "w: 21 entries of AB"];
    let ncols = terms.len() as f64;
    for (b, name) in names.iter().enumerate() {
        let by = top + b as f64 * (21.0 * pitch_y + gap);
        o += &format!("<rect x=\"{left}\" y=\"{by:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{WELL}\"/>\n", ncols * pitch_x, 21.0 * pitch_y);
        let words: Vec<&str> = name.splitn(2, ": ").collect();
        o += &txt(left - 6.0, by + 21.0 * pitch_y / 2.0 - 1.0, 11.0, INK, "end", words[0]);
        o += &txt(left - 6.0, by + 21.0 * pitch_y / 2.0 + 10.0, 7.5, INK2, "end", words[1].trim_start_matches("21 entries of "));
        for (r, t) in terms.iter().enumerate() {
            for (i, q) in t[b].iter().enumerate() {
                if q.n == 0 {
                    continue;
                }
                let fill = if q.n > 0 { BLUE } else { ORANGE };
                o += &format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{fill}\"/>\n",
                    left + r as f64 * pitch_x + 0.5,
                    by + i as f64 * pitch_y + 0.5,
                    pitch_x - 1.0,
                    pitch_y - 1.0
                );
            }
        }
    }
    let bottom = top + 3.0 * 21.0 * pitch_y + 2.0 * gap;
    o += &txt(left + ncols * pitch_x / 2.0, bottom + 14.0, 9.0, INK2, "middle", &format!("product r = 1, …, {}", terms.len()));
    o += "</svg>\n";
    Ok(o)
}

pub fn showcase_main(args: &[String]) -> i32 {
    let [dir, out] = args else {
        eprintln!("usage: fmm showcase-struct DATA_DIR OUT_DIR");
        return 2;
    };
    let run = || -> Result<(), String> {
        std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
        for (name, svg) in [("bounds.svg", chart_bounds(dir)?), ("st_family.svg", chart_st_family(dir)?), ("st6_terms.svg", chart_st6_terms(dir)?)] {
            let p = format!("{out}/{name}");
            std::fs::write(&p, svg).map_err(|e| format!("{p}: {e}"))?;
            println!("wrote {p}");
        }
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("showcase-struct: {e}");
            2
        }
    }
}

// ------------------------------------------------------------------------------------------------
// `fmm showcase-oct DATA_DIR OUT_DIR`: the README images of the octonion paper in
// github.com/hipotures/conjectures (results/octonion-multiplication-rank-25). Ranks and the term map
// are read from the scheme files in DATA_DIR, the multiplication table from `cd_mul`; previous
// bounds are those cited in the paper.

const OCT25: &str = "oct_r25_z12.scheme.txt";
const OCT30: &str = "oct_r30_zt.scheme.txt";

fn chart_oct_bounds(dir: &str) -> Result<String, String> {
    let r25 = scheme_file(dir, OCT25, "oct", 8)?.len() as u32;
    let r30 = scheme_file(dir, OCT30, "oct", 8)?.len() as u32;
    let naive = build("oct", 8)?.len() as u32;
    // (label, note, rank, this work, explicit)
    let rows: [(&str, &str, u32, bool, bool); 5] = [
        ("naive", "8 × 8 products", naive, false, true),
        ("Cariow–Cariowa", "2015, explicit", 30, false, true),
        ("this work", "explicit over ℤ, coefficients 0, ±1", r30, true, true),
        ("Jain", "2026, exists over ℝ, not explicit", 25, false, false),
        ("this work", "explicit over ℤ[1/2]", r25, true, true),
    ];
    let (w, h) = (504.0, 272.0);
    let (x0, x1, vmax) = (196.0, 474.0, 70.0);
    let sx = |v: f64| x0 + v / vmax * (x1 - x0);
    let (top, rh) = (62.0, 30.0);
    let mut o = svg_open(w, h, "Upper and lower bounds for the rank of octonion multiplication");
    o += &txt(12.0, 20.0, 12.0, INK, "start", "Real multiplications for one octonion product");
    o += &hbar(12.0, 31.0, 14.0, 8.0, ORANGE);
    o += &txt(30.0, 38.5, 9.5, INK2, "start", "previous");
    o += &hbar(92.0, 31.0, 14.0, 8.0, BLUE);
    o += &txt(110.0, 38.5, 9.5, INK2, "start", "this work");
    o += &format!("<line x1=\"176\" y1=\"29\" x2=\"176\" y2=\"41\" stroke=\"{INK}\" stroke-width=\"1.5\" stroke-dasharray=\"3 2\"/>\n");
    o += &txt(182.0, 38.5, 9.5, INK2, "start", "lower bound 18 over ℝ (Jain 2026)");
    let bottom = top + rh * rows.len() as f64;
    for t in (0..=70).step_by(10) {
        let x = sx(t as f64);
        o += &format!("<line x1=\"{x:.1}\" y1=\"{:.1}\" x2=\"{x:.1}\" y2=\"{bottom:.1}\" stroke=\"{GRID}\" stroke-width=\"1\"/>\n", top - 4.0);
        o += &txt(x, bottom + 12.0, 9.0, INK2, "middle", &t.to_string());
    }
    o += &txt((x0 + x1) / 2.0, bottom + 25.0, 9.0, INK2, "middle", "tensor rank upper bound");
    for (k, (label, note, r, ours, explicit)) in rows.iter().enumerate() {
        let y = top + rh * k as f64;
        o += &txt(x0 - 8.0, y + 12.0, 11.0, INK, "end", label);
        o += &txt(x0 - 8.0, y + 23.0, 8.0, INK2, "end", note);
        let fill = if *ours { BLUE } else if *label == "naive" { INK2 } else { ORANGE };
        let bw = sx(*r as f64) - x0;
        if *explicit {
            o += &hbar(x0, y + 7.0, bw, 13.0, fill);
        } else {
            // Existence only: outlined bar.
            o += &format!(
                "<rect x=\"{x0:.1}\" y=\"{:.1}\" width=\"{bw:.1}\" height=\"12\" rx=\"3\" fill=\"none\" stroke=\"{fill}\" stroke-width=\"1.5\" stroke-dasharray=\"4 2\"/>\n",
                y + 7.5
            );
        }
        o += &txt(sx(*r as f64) + 5.0, y + 17.5, 10.0, if *ours { INK } else { INK2 }, "start", &r.to_string());
    }
    let xl = sx(18.0);
    o += &format!("<line x1=\"{xl:.1}\" y1=\"{:.1}\" x2=\"{xl:.1}\" y2=\"{bottom:.1}\" stroke=\"{INK}\" stroke-width=\"1.5\" stroke-dasharray=\"3 2\"/>\n", top - 4.0);
    o += "</svg>\n";
    Ok(o)
}

fn chart_oct_table() -> String {
    let e = |i: usize| -> Vec<i128> { (0..8).map(|k| (k == i) as i128).collect() };
    let (w, h) = (504.0, 300.0);
    let (left, top, c) = (60.0, 62.0, 26.0);
    let mut o = svg_open(w, h, "Octonion multiplication table");
    o += &txt(12.0, 20.0, 12.0, INK, "start", "The tensor: e_i · e_j = ± e_k (Cayley–Dickson doubling)");
    o += &format!("<rect x=\"12\" y=\"30\" width=\"9\" height=\"9\" fill=\"{BLUE}\"/>\n");
    o += &txt(25.0, 38.5, 9.5, INK2, "start", "+ e_k");
    o += &format!("<rect x=\"66\" y=\"30\" width=\"9\" height=\"9\" fill=\"{ORANGE}\"/>\n");
    o += &txt(79.0, 38.5, 9.5, INK2, "start", "− e_k (cell shows k)");
    for i in 0..8 {
        o += &txt(left - 8.0, top + c * i as f64 + c / 2.0 + 3.5, 10.0, INK2, "end", &format!("e{i}"));
        o += &txt(left + c * i as f64 + c / 2.0, top - 6.0, 10.0, INK2, "middle", &format!("e{i}"));
        for j in 0..8 {
            let p = cd_mul(&e(i), &e(j));
            let (k, v) = p.iter().enumerate().find(|x| *x.1 != 0).map(|(k, &v)| (k, v)).unwrap();
            let (x, y) = (left + c * j as f64, top + c * i as f64);
            let fill = if v > 0 { BLUE } else { ORANGE };
            o += &format!("<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"2\" fill=\"{fill}\"/>\n", x + 1.0, y + 1.0, c - 2.0, c - 2.0);
            o += &txt(x + c / 2.0, y + c / 2.0 + 3.5, 10.0, BG, "middle", &k.to_string());
        }
    }
    o += &txt(left - 8.0, top + 8.0 * c + 16.0, 9.0, INK2, "end", "row · column");
    o += &txt(left + 8.0 * c + 14.0, top + 12.0, 9.0, INK2, "start", "e0 = 1; every other");
    o += &txt(left + 8.0 * c + 14.0, top + 24.0, 9.0, INK2, "start", "e_i squares to −1;");
    o += &txt(left + 8.0 * c + 14.0, top + 36.0, 9.0, INK2, "start", "k = i XOR j");
    o += "</svg>\n";
    o
}

fn chart_oct_terms(dir: &str) -> Result<String, String> {
    let terms = scheme_file(dir, OCT25, "oct", 8)?;
    let (w, h) = (504.0, 300.0);
    let (left, top, px, py, gap) = (96.0, 58.0, 15.0, 8.5, 10.0);
    let mut o = svg_open(w, h, "The 25 products of the rank-25 octonion scheme");
    o += &txt(12.0, 20.0, 12.0, INK, "start", &format!("{} products m = (u·x)(v·y); coordinate k of xy is Σ w[k]·m", terms.len()));
    let mut lx = 12.0;
    for (label, fill, op) in [("2", BLUE, 1.0), ("1", BLUE, 0.7), ("½", BLUE, 0.4), ("−½", ORANGE, 0.4), ("−1", ORANGE, 0.7), ("−2", ORANGE, 1.0)] {
        o += &format!("<rect x=\"{lx}\" y=\"30\" width=\"9\" height=\"9\" fill=\"{fill}\" fill-opacity=\"{op}\"/>\n");
        o += &txt(lx + 13.0, 38.5, 9.5, INK2, "start", label);
        lx += 40.0;
    }
    let names = ["u", "v", "w"];
    let notes = ["factor x", "factor y", "product xy"];
    let ncols = terms.len() as f64;
    for b in 0..3 {
        let by = top + b as f64 * (8.0 * py + gap);
        o += &format!("<rect x=\"{left}\" y=\"{by:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{WELL}\"/>\n", ncols * px, 8.0 * py);
        o += &txt(left - 6.0, by + 4.0 * py - 1.0, 11.0, INK, "end", names[b]);
        o += &txt(left - 6.0, by + 4.0 * py + 10.0, 7.5, INK2, "end", notes[b]);
        for (r, t) in terms.iter().enumerate() {
            for (i, q) in t[b].iter().enumerate() {
                if q.n == 0 {
                    continue;
                }
                // Opacity by magnitude (Q is in lowest terms): 1/2, 1, 2 and more.
                let op = match (q.n.abs(), q.d) {
                    (1, 2) => 0.4,
                    (1, 1) => 0.7,
                    _ => 1.0,
                };
                let fill = if q.n > 0 { BLUE } else { ORANGE };
                o += &format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{fill}\" fill-opacity=\"{op}\"/>\n",
                    left + r as f64 * px + 0.5,
                    by + i as f64 * py + 0.5,
                    px - 1.0,
                    py - 1.0
                );
            }
        }
    }
    let bottom = top + 3.0 * 8.0 * py + 2.0 * gap;
    o += &txt(left + ncols * px / 2.0, bottom + 14.0, 9.0, INK2, "middle", &format!("product r = 1, …, {}", terms.len()));
    o += "</svg>\n";
    Ok(o)
}

pub fn showcase_oct_main(args: &[String]) -> i32 {
    let [dir, out] = args else {
        eprintln!("usage: fmm showcase-oct DATA_DIR OUT_DIR");
        return 2;
    };
    let run = || -> Result<(), String> {
        std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
        for (name, svg) in [("bounds.svg", chart_oct_bounds(dir)?), ("table.svg", chart_oct_table()), ("terms.svg", chart_oct_terms(dir)?)] {
            let p = format!("{out}/{name}");
            std::fs::write(&p, svg).map_err(|e| format!("{p}: {e}"))?;
            println!("wrote {p}");
        }
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("showcase-oct: {e}");
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Cayley-Dickson tensor equals the sign table used by the search (`fmm::scheme::OCTO_SIGN`).
    #[test]
    fn octonion_doubling_matches_sign_table() {
        let t = build("oct", 8).unwrap();
        assert_eq!(t.len(), 64);
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(t[&(i, j, i ^ j)], Q::new(fmm::scheme::OCTO_SIGN[i][j] as i128, 1), "e{i} e{j}");
            }
        }
        // Composition: N(xy) = N(x) N(y) on integer witnesses.
        let x: Vec<i128> = vec![2, 3, 5, 7, -11, 13, -17, 19];
        let y: Vec<i128> = vec![-23, 29, 31, -37, 41, -43, 47, 53];
        let n = |v: &[i128]| v.iter().map(|a| a * a).sum::<i128>();
        assert_eq!(n(&cd_mul(&x, &y)), n(&x) * n(&y));
        assert_ne!(cd_mul(&x, &y), cd_mul(&y, &x));
    }

    #[test]
    fn sd_anticomm_plus_lie_matches_kk() {
        let half = Q::new(1, 2);
        for n in [4usize, 5, 6] {
            let dk = n * (n - 1) / 2;
            let mut terms = sd_anticomm_terms(n);
            assert_eq!(terms.len(), n * (n - 1) * (n - 2) / 6 + 3 * dk);
            for [_, _, c] in &mut terms {
                for q in c.iter_mut() {
                    if q.n != 0 { *q = *q * half; }
                }
            }
            for (ea, eb, ec, sg) in fmm::scheme::lie_entries(n) {
                let mut a = vec![Q::ZERO; dk];
                let mut b = vec![Q::ZERO; dk];
                let mut c = vec![Q::ZERO; n * n];
                a[ea] = Q::ONE;
                b[eb] = Q::ONE;
                // Find (i, j) with i < j corresponding to ec
                'find: for i in 0..n {
                    for j in (i + 1)..n {
                        if pol(b'k', n, i, j).unwrap().0 == ec {
                            let hv = Q::new(sg as i128, 2);
                            c[i * n + j] = hv;
                            c[j * n + i] = -hv;
                            break 'find;
                        }
                    }
                }
                terms.push([a, b, c]);
            }
            verify_exact_q("kk", n, &terms).expect("Jordan-Lie assembly failed");
        }
    }

    #[test]
    fn block_rev_naive_outer_verifies() {
        // Verify reverse outer-blocking M=2 (2x2 outer x 2x2 inner -> 4x4) for all 5 supported ops!
        for (op, base) in [("ug", "ug"), ("gt", "ug"), ("ul", "ul"), ("uu", "uu"), ("ut", "uu")] {
            let dims = mode_dims(base, 2);
            let want = build(base, 2).unwrap();
            let mut outer = Vec::new();
            for (&(ia, ib, ic), &val) in &want {
                let mut a = vec![Q::ZERO; dims[0]];
                let mut b = vec![Q::ZERO; dims[1]];
                let mut c = vec![Q::ZERO; dims[2]];
                a[ia] = Q::ONE;
                b[ib] = Q::ONE;
                c[ic] = val;
                outer.push([a, b, c]);
            }
            let (expanded, _) = block_rev_expand(op, 2, &outer).unwrap();
            verify_exact_q(op, 4, &expanded).unwrap_or_else(|e| panic!("block_rev {op}4 failed: {e}"));
        }
    }

    #[test]
    fn analytic_panel_1col_tiles_exact() {
        for (op, kind, expect_per_col) in [("kg", b'k', 20usize), ("sg", b's', 21), ("wg", b'w', 21)] {
            let n = 6usize;
            let col = analytic_panel_1col(kind, n);
            assert_eq!(col.len(), expect_per_col);
            let mut out = Vec::new();
            for c_off in 0..n {
                for [pa, pb, pc] in &col {
                    let mut b = vec![Q::ZERO; n * n];
                    let mut c = vec![Q::ZERO; n * n];
                    for row in 0..n {
                        b[row * n + c_off] = pb[row];
                        c[row * n + c_off] = pc[row];
                    }
                    out.push([pa.clone(), b, c]);
                }
            }
            verify_exact_q(op, n, &out).unwrap_or_else(|e| panic!("tile_cols {op}{n} failed: {e}"));
        }
    }
}
