//! Pure-Rust algebraic utilities migrated from RaD:
//! - `restrict`: exact index restriction (`n -> n-1`) for all structured matrix ops
//! - `border-extend`: exact orientation-matched total-order border extension (`n -> n+1`) for `ss`, `sw`, `ww`
//! - `reduce-mod`: exact characteristic-0 (`ZT` / `Q`) reduction to `F2`, `F3`, or `F5` seed files
//! - `twin`: exact isomorphic twin derivation (`uu <-> ut`, `ug <-> gt`) for `ZT` and `Q` schemes

use anyhow::{bail, Context, Result};
use fmm::{
    f3lift,
    scheme::{Format, Ring, Scheme},
};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    fs,
    path::Path,
};

// ---------------------------------------------------------------------------
// Minimal exact BigUint / BigInt / BigRat (base 10^9, zero external crates)
// ---------------------------------------------------------------------------

const BASE: u64 = 1_000_000_000;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BigUint {
    /// Little-endian limbs in `0..BASE`; empty means zero; no trailing zeros.
    limbs: Vec<u32>,
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }
    pub(crate) fn one() -> Self {
        Self { limbs: vec![1] }
    }
    pub(crate) fn from_u128(mut v: u128) -> Self {
        let mut limbs = Vec::new();
        while v > 0 {
            limbs.push((v % BASE as u128) as u32);
            v /= BASE as u128;
        }
        Self { limbs }
    }
    pub(crate) fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }
    fn is_one(&self) -> bool {
        self.limbs.len() == 1 && self.limbs[0] == 1
    }
    pub(crate) fn to_u128(&self) -> Option<u128> {
        let mut v = 0u128;
        for &l in self.limbs.iter().rev() {
            v = v.checked_mul(BASE as u128)?.checked_add(l as u128)?;
        }
        Some(v)
    }
    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }
    fn cmp_mag(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }
    fn add_mag(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let s = carry
                + self.limbs.get(i).copied().unwrap_or(0) as u64
                + other.limbs.get(i).copied().unwrap_or(0) as u64;
            if s >= BASE {
                out.push((s - BASE) as u32);
                carry = 1;
            } else {
                out.push(s as u32);
                carry = 0;
            }
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        Self { limbs: out }
    }
    /// Assumes `self >= other`.
    fn sub_mag(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for i in 0..self.limbs.len() {
            let mut d = self.limbs[i] as i64
                - other.limbs.get(i).copied().unwrap_or(0) as i64
                - borrow;
            if d < 0 {
                d += BASE as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u32);
        }
        let mut r = Self { limbs: out };
        r.trim();
        r
    }
    fn mul_small(&self, k: u64) -> Self {
        if self.is_zero() || k == 0 {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.limbs.len() + 2);
        let mut carry = 0u128;
        for &l in &self.limbs {
            let p = l as u128 * k as u128 + carry;
            out.push((p % BASE as u128) as u32);
            carry = p / BASE as u128;
        }
        while carry > 0 {
            out.push((carry % BASE as u128) as u32);
            carry /= BASE as u128;
        }
        Self { limbs: out }
    }
    fn mul_mag(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in other.limbs.iter().enumerate() {
                let v = out[i + j] + a as u64 * b as u64 + carry;
                out[i + j] = v % BASE;
                carry = v / BASE;
            }
            out[i + other.limbs.len()] += carry;
        }
        let mut limbs = Vec::with_capacity(out.len());
        let mut carry = 0u64;
        for v in out {
            let s = v + carry;
            limbs.push((s % BASE) as u32);
            carry = s / BASE;
        }
        while carry > 0 {
            limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
        let mut r = Self { limbs };
        r.trim();
        r
    }
    fn div_rem(&self, d: &Self) -> (Self, Self) {
        assert!(!d.is_zero(), "division by zero");
        if self.cmp_mag(d) == Ordering::Less {
            return (Self::zero(), self.clone());
        }
        if let (Some(a), Some(b)) = (self.to_u128(), d.to_u128()) {
            return (Self::from_u128(a / b), Self::from_u128(a % b));
        }
        let mut rem = Self::zero();
        let mut q = vec![0u32; self.limbs.len()];
        for i in (0..self.limbs.len()).rev() {
            if !rem.is_zero() {
                rem.limbs.insert(0, self.limbs[i]);
            } else if self.limbs[i] != 0 {
                rem.limbs.push(self.limbs[i]);
            }
            if rem.cmp_mag(d) == Ordering::Less {
                continue;
            }
            let (mut lo, mut hi) = (1u64, BASE - 1);
            let mut best = 1u64;
            while lo <= hi {
                let mid = (lo + hi) / 2;
                let prod = d.mul_small(mid);
                if prod.cmp_mag(&rem) != Ordering::Greater {
                    best = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            q[i] = best as u32;
            rem = rem.sub_mag(&d.mul_small(best));
        }
        let mut quot = Self { limbs: q };
        quot.trim();
        (quot, rem)
    }
    fn gcd(mut a: Self, mut b: Self) -> Self {
        while !b.is_zero() {
            if let (Some(mut x), Some(mut y)) = (a.to_u128(), b.to_u128()) {
                while y != 0 {
                    let t = x % y;
                    x = y;
                    y = t;
                }
                return Self::from_u128(x);
            }
            let (_, r) = a.div_rem(&b);
            a = b;
            b = r;
        }
        a
    }
    fn from_decimal(s: &str) -> Result<Self> {
        let s = s.trim();
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            bail!("invalid unsigned integer {s:?}");
        }
        let s = s.trim_start_matches('0');
        if s.is_empty() {
            return Ok(Self::zero());
        }
        let mut limbs = Vec::new();
        let bytes = s.as_bytes();
        let mut end = bytes.len();
        while end > 0 {
            let start = end.saturating_sub(9);
            let chunk = std::str::from_utf8(&bytes[start..end])?.parse::<u32>()?;
            limbs.push(chunk);
            end = start;
        }
        let mut r = Self { limbs };
        r.trim();
        Ok(r)
    }
    pub(crate) fn to_decimal(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let mut s = self.limbs.last().unwrap().to_string();
        for &l in self.limbs.iter().rev().skip(1) {
            s.push_str(&format!("{l:09}"));
        }
        s
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BigRat {
    pub(crate) neg: bool,
    pub(crate) num: BigUint,
    pub(crate) den: BigUint,
}

impl BigRat {
    pub(crate) fn zero() -> Self {
        Self {
            neg: false,
            num: BigUint::zero(),
            den: BigUint::one(),
        }
    }
    pub(crate) fn one() -> Self {
        Self {
            neg: false,
            num: BigUint::one(),
            den: BigUint::one(),
        }
    }
    pub(crate) fn from_i64(v: i64) -> Self {
        Self {
            neg: v < 0,
            num: BigUint::from_u128((v as i128).unsigned_abs()),
            den: BigUint::one(),
        }
    }
    pub(crate) fn is_zero(&self) -> bool {
        self.num.is_zero()
    }
    pub(crate) fn is_zt(&self) -> bool {
        self.is_zero() || (self.num.is_one() && self.den.is_one())
    }
    pub(crate) fn to_i64(&self) -> Option<i64> {
        if !self.den.is_one() {
            return None;
        }
        let v = self.num.to_u128()?;
        if self.neg {
            if v == (i64::MAX as u128) + 1 {
                Some(i64::MIN)
            } else {
                i64::try_from(v).ok().map(|x| -x)
            }
        } else {
            i64::try_from(v).ok()
        }
    }
    fn normalized(mut neg: bool, num: BigUint, den: BigUint) -> Self {
        if num.is_zero() {
            return Self::zero();
        }
        assert!(!den.is_zero(), "rational denominator cannot be zero");
        let g = BigUint::gcd(num.clone(), den.clone());
        let (num, _) = num.div_rem(&g);
        let (den, _) = den.div_rem(&g);
        if num.is_zero() {
            neg = false;
        }
        Self { neg, num, den }
    }
    pub(crate) fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        let (ns, ds) = s.split_once('/').unwrap_or((s, "1"));
        let parse_signed = |t: &str| -> Result<(bool, BigUint)> {
            let t = t.trim();
            if let Some(rest) = t.strip_prefix('-') {
                Ok((true, BigUint::from_decimal(rest)?))
            } else if let Some(rest) = t.strip_prefix('+') {
                Ok((false, BigUint::from_decimal(rest)?))
            } else {
                Ok((false, BigUint::from_decimal(t)?))
            }
        };
        let (nn, num) = parse_signed(ns)?;
        let (dn, den) = parse_signed(ds)?;
        if den.is_zero() {
            bail!("zero denominator in {s:?}");
        }
        Ok(Self::normalized(nn ^ dn, num, den))
    }
    pub(crate) fn neg(&self) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                num: self.num.clone(),
                den: self.den.clone(),
            }
        }
    }
    pub(crate) fn add(&self, o: &Self) -> Self {
        if self.is_zero() {
            return o.clone();
        }
        if o.is_zero() {
            return self.clone();
        }
        let g = BigUint::gcd(self.den.clone(), o.den.clone());
        let (d1, _) = self.den.div_rem(&g);
        let (d2, _) = o.den.div_rem(&g);
        let a = self.num.mul_mag(&d2);
        let b = o.num.mul_mag(&d1);
        let den = d1.mul_mag(&o.den);
        if self.neg == o.neg {
            Self::normalized(self.neg, a.add_mag(&b), den)
        } else {
            match a.cmp_mag(&b) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self::normalized(self.neg, a.sub_mag(&b), den),
                Ordering::Less => Self::normalized(o.neg, b.sub_mag(&a), den),
            }
        }
    }
    pub(crate) fn sub(&self, o: &Self) -> Self {
        self.add(&o.neg())
    }
    pub(crate) fn mul(&self, o: &Self) -> Self {
        if self.is_zero() || o.is_zero() {
            return Self::zero();
        }
        let g1 = BigUint::gcd(self.num.clone(), o.den.clone());
        let g2 = BigUint::gcd(o.num.clone(), self.den.clone());
        let (n1, _) = self.num.div_rem(&g1);
        let (d2, _) = o.den.div_rem(&g1);
        let (n2, _) = o.num.div_rem(&g2);
        let (d1, _) = self.den.div_rem(&g2);
        Self {
            neg: self.neg ^ o.neg,
            num: n1.mul_mag(&n2),
            den: d1.mul_mag(&d2),
        }
    }
    pub(crate) fn div(&self, o: &Self) -> Self {
        assert!(!o.is_zero(), "division by zero");
        let inv = BigRat {
            neg: o.neg,
            num: o.den.clone(),
            den: o.num.clone(),
        };
        self.mul(&inv)
    }
    pub(crate) fn lcm_den(a: &BigUint, b: &BigUint) -> BigUint {
        if a.is_zero() || b.is_zero() {
            return BigUint::zero();
        }
        let g = BigUint::gcd(a.clone(), b.clone());
        let (da, _) = a.div_rem(&g);
        da.mul_mag(b)
    }
    pub(crate) fn from_uint(u: BigUint) -> Self {
        if u.is_zero() { Self::zero() } else { Self { neg: false, num: u, den: BigUint::one() } }
    }
    fn mod_prime(&self, p: u64) -> Option<u64> {
        let p128 = p as u128;
        let rem_u = |x: &BigUint| -> u64 {
            let mut r = 0u128;
            for &l in x.limbs.iter().rev() {
                r = (r * BASE as u128 + l as u128) % p128;
            }
            r as u64
        };
        let d = rem_u(&self.den);
        if d == 0 {
            return None;
        }
        let n = rem_u(&self.num);
        let mut v = (n as u128 * mod_pow(d, p - 2, p) as u128 % p128) as u64;
        if self.neg && v != 0 {
            v = p - v;
        }
        Some(v)
    }
}

impl fmt::Display for BigRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return write!(f, "0");
        }
        if self.neg {
            write!(f, "-")?;
        }
        write!(f, "{}", self.num.to_decimal())?;
        if !self.den.is_one() {
            write!(f, "/{}", self.den.to_decimal())?;
        }
        Ok(())
    }
}

fn mod_pow(a: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1u128;
    let mut b = (a % m) as u128;
    let mm = m as u128;
    while e > 0 {
        if e & 1 == 1 {
            r = r * b % mm;
        }
        b = b * b % mm;
        e >>= 1;
    }
    r as u64
}

// ---------------------------------------------------------------------------
// Shared structured-format helpers
// ---------------------------------------------------------------------------

const ALL_OPS: [&str; 21] = [
    "uu", "ut", "st", "kt", "wt", "ul", "us", "uw", "uk", "ug", "gt", "sg", "wg", "kg", "ss", "sw",
    "ww", "sk", "kk", "sl", "kw",
];

fn coords(kind: char, n: usize) -> Vec<(usize, usize)> {
    match kind {
        'g' => (0..n).flat_map(|r| (0..n).map(move |c| (r, c))).collect(),
        'k' => (0..n)
            .flat_map(|lo| (lo + 1..n).map(move |hi| (lo, hi)))
            .collect(),
        // u, l, s, w share upper-triangular symmetric packing (lo <= hi)
        _ => (0..n)
            .flat_map(|lo| (lo..n).map(move |hi| (lo, hi)))
            .collect(),
    }
}

fn remap(kind: char, n: usize, drop: usize) -> (Vec<Option<usize>>, usize) {
    let old = coords(kind, n);
    let new_coords = coords(kind, n - 1);
    let new_index: HashMap<(usize, usize), usize> = new_coords
        .iter()
        .enumerate()
        .map(|(i, &rc)| (rc, i))
        .collect();
    let map = old
        .into_iter()
        .map(|(r, c)| {
            if r == drop || c == drop {
                None
            } else {
                Some(new_index[&(r - usize::from(r > drop), c - usize::from(c > drop))])
            }
        })
        .collect();
    (map, new_coords.len())
}

fn restrict_maps(op: &str, n: usize, drop: usize) -> Result<[(Vec<Option<usize>>, usize); 3]> {
    if !ALL_OPS.contains(&op) {
        bail!("unsupported op {op:?}; expected one of {}", ALL_OPS.join(", "));
    }
    if n < 2 || drop >= n {
        bail!("need n >= 2 and 0 <= drop < n (got n={n}, drop={drop})");
    }
    let b = op.as_bytes();
    let k0 = b[0] as char;
    let k1 = b[1] as char;
    if op == "uu" {
        Ok([remap('s', n, drop), remap('s', n, drop), remap('s', n, drop)])
    } else if k1 == 't' {
        Ok([remap(k0, n, drop), remap(k0, n, drop), remap('s', n, drop)])
    } else {
        Ok([remap(k0, n, drop), remap(k1, n, drop), remap('g', n, drop)])
    }
}

pub(crate) fn parse_format_op_n(s: &str) -> Result<(String, usize)> {
    if s.len() < 3 {
        bail!("invalid structured format {s:?}");
    }
    let op = &s[..2];
    let n: usize = s[2..].parse().context("invalid structured format size")?;
    if !ALL_OPS.contains(&op) {
        bail!("unsupported structured op {op:?}");
    }
    Ok((op.to_string(), n))
}

pub(crate) fn is_zero_token(tok: &str) -> bool {
    let t = tok.trim();
    t.is_empty() || t == "0" || t == "0/1" || t == "-0" || t == "+0"
}

/// Restrict a scheme text (ZT, F2/F3/F5, or Q) of `op(n)` to `op(n-1)` by dropping index `drop`.
pub fn restrict_text(text: &str, op: &str, n: usize, drop: usize, source_name: &str) -> Result<(String, usize)> {
    let maps = restrict_maps(op, n, drop)?;
    let mut header = Vec::new();
    let mut out_terms = Vec::new();
    let mut saw_shape = false;
    let mut is_f2 = false;
    let mut is_rational = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with("# name=") || line.starts_with("# rank=") || line.starts_with("# source=") {
            continue;
        }
        if let Some(f) = line.trim_start_matches('#').trim().strip_prefix("field=") {
            let fv = f.trim();
            if fv.eq_ignore_ascii_case("F2") {
                is_f2 = true;
            }
            if fv == "Q" || fv.starts_with("Q (") {
                is_rational = true;
            }
            header.push(line.to_string());
            continue;
        }
        if line.starts_with("shape=") {
            saw_shape = true;
            header.push(format!("# source=restriction of {source_name} (index {drop} of {n} deleted, ats restrict)"));
            header.push(format!("shape={op}{}", n - 1));
            continue;
        }
        if let Some((idx, body)) = line.split_once(':') {
            if idx.trim().parse::<usize>().is_ok() {
                let body = body.trim();
                let rational = is_rational || body.contains('|');
                let facs: Vec<&str> = if rational {
                    body.split('|').collect()
                } else {
                    body.split_whitespace().collect()
                };
                if facs.len() != 3 {
                    bail!("expected three factors in line {line:?}");
                }
                let mut res = Vec::with_capacity(3);
                let mut keep = true;
                for d in 0..3 {
                    let (mp, size) = &maps[d];
                    if is_f2 && !rational {
                        let mask = u128::from_str_radix(facs[d].trim(), 16)
                            .with_context(|| format!("invalid F2 hex factor {:?}", facs[d]))?;
                        let mut out_mask = 0u128;
                        for (p, slot) in mp.iter().enumerate() {
                            if let Some(np) = slot {
                                if (mask >> p) & 1 != 0 {
                                    out_mask |= 1u128 << np;
                                }
                            }
                        }
                        if out_mask == 0 {
                            keep = false;
                        }
                        res.push(format!("{out_mask:x}"));
                    } else if rational {
                        let cells: Vec<&str> = facs[d].split(',').map(str::trim).collect();
                        if cells.len() != mp.len() {
                            bail!("factor {d} has {} entries, expected {} for {op}{n}", cells.len(), mp.len());
                        }
                        let mut v = vec!["0".to_string(); *size];
                        for (p, c) in cells.into_iter().enumerate() {
                            if let Some(np) = mp[p] {
                                v[np] = c.to_string();
                            }
                        }
                        if v.iter().all(|x| is_zero_token(x)) {
                            keep = false;
                        }
                        res.push(v.join(","));
                    } else {
                        let cells: Vec<char> = facs[d].chars().collect();
                        if cells.len() != mp.len() {
                            bail!("factor {d} has {} chars, expected {} for {op}{n}", cells.len(), mp.len());
                        }
                        let mut v = vec!['0'; *size];
                        for (p, c) in cells.into_iter().enumerate() {
                            if let Some(np) = mp[p] {
                                v[np] = c;
                            }
                        }
                        if v.iter().all(|&c| c == '0') {
                            keep = false;
                        }
                        res.push(v.into_iter().collect());
                    }
                }
                if keep {
                    out_terms.push(res.join(if rational { " | " } else { " " }));
                }
                continue;
            }
        }
        if out_terms.is_empty() {
            header.push(line.to_string());
        }
    }
    if !saw_shape {
        bail!("input scheme missing shape= header");
    }
    let rank = out_terms.len();
    let mut out = String::new();
    for h in header {
        out.push_str(&h);
        out.push('\n');
    }
    // Insert rank line right after shape line (or comment header) for cleanliness
    for (i, t) in out_terms.iter().enumerate() {
        out.push_str(&format!("{i}: {t}\n"));
    }
    // Verify independently
    verify_any_text(&out).context("restricted scheme failed independent verification")?;
    Ok((out, rank))
}

/// Independently verify a `ZT`, `F2`, `F3`, `F5`, or `Q` scheme text.
pub fn verify_any_text(text: &str) -> Result<(Format, usize, String)> {
    if f3lift::has_rational_header(text) {
        let (fmt, rank) = f3lift::verify_rational_text(text).map_err(anyhow::Error::msg)?;
        Ok((fmt, rank, "Q".to_string()))
    } else {
        let s = Scheme::parse(text).map_err(anyhow::Error::msg)?;
        s.verify().map_err(anyhow::Error::msg)?;
        Ok((s.fmt, s.rank(), s.ring.name().to_string()))
    }
}

/// Derive exact isomorphic twin (`uu <-> ut`, `ug <-> gt`) for `ZT`, `F2`, `F3`, `F5`, or `Q`.
pub fn twin_text(text: &str, source_name: &str) -> Result<(String, String, usize)> {
    let mut shape = None;
    let mut is_rational = false;
    let mut out_lines = Vec::new();
    let mut rank = 0usize;
    let mut target_fmt = None;
    for raw in text.lines() {
        let line = raw.trim();
        let hdr = line.trim_start_matches('#').trim();
        if let Some(f) = hdr.strip_prefix("field=") {
            let fv = f.trim();
            if fv == "Q" || fv.starts_with("Q (") {
                is_rational = true;
            }
            out_lines.push(line.to_string());
            continue;
        }
        if line.starts_with("# name=") || line.starts_with("# source=") {
            continue;
        }
        if let Some(s) = hdr.strip_prefix("shape=") {
            let (op, n) = parse_format_op_n(s.trim())?;
            let twin_op = match op.as_str() {
                "uu" => "ut",
                "ut" => "uu",
                "ug" => "gt",
                "gt" => "ug",
                _ => bail!("format {s} has no isomorphic twin (supported: uu<->ut, ug<->gt)"),
            };
            let tf = format!("{twin_op}{n}");
            shape = Some(s.trim().to_string());
            target_fmt = Some(tf.clone());
            out_lines.push(format!("# source=isomorphic twin of {source_name} ({} -> {tf}, ats twin)", s.trim()));
            out_lines.push(format!("shape={tf}"));
            continue;
        }
        if let Some((idx, body)) = line.split_once(':') {
            if idx.trim().parse::<usize>().is_ok() {
                let body = body.trim();
                let rational = is_rational || body.contains('|');
                let mut facs: Vec<&str> = if rational {
                    body.split('|').map(str::trim).collect()
                } else {
                    body.split_whitespace().collect()
                };
                if facs.len() != 3 {
                    bail!("expected three factors in line {line:?}");
                }
                facs.swap(0, 2);
                out_lines.push(format!(
                    "{}: {}",
                    idx.trim(),
                    facs.join(if rational { " | " } else { " " })
                ));
                rank += 1;
                continue;
            }
        }
        out_lines.push(line.to_string());
    }
    if shape.is_none() {
        bail!("input scheme missing shape= header");
    }
    let out = format!("{}\n", out_lines.join("\n"));
    verify_any_text(&out).context("twin scheme failed independent verification")?;
    Ok((out, target_fmt.unwrap(), rank))
}

/// Reduce a verified characteristic-0 (`ZT` or `Q` with `gcd(den, p) == 1`) scheme to `F2`, `F3`, or `F5`.
pub fn reduce_mod_text(text: &str, ring: Ring, source_name: &str) -> Result<(String, usize)> {
    if ring == Ring::ZT {
        bail!("reduce-mod target ring must be f2, f3, or f5");
    }
    let p = ring.modulus() as u64;
    if f3lift::has_rational_header(text) {
        let mut fmt = None;
        let mut terms_q: Vec<[Vec<BigRat>; 3]> = Vec::new();
        for raw in text.lines() {
            let line = raw.trim();
            let hdr = line.trim_start_matches('#').trim();
            if let Some(s) = hdr.strip_prefix("shape=") {
                fmt = Some(Format::parse(s.trim()).map_err(anyhow::Error::msg)?);
                continue;
            }
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (_, body) = line.split_once(':').context("missing term index")?;
            let facs: Vec<&str> = body.split('|').collect();
            if facs.len() != 3 {
                bail!("expected three factors in rational term {line:?}");
            }
            let mut arr: [Vec<BigRat>; 3] = Default::default();
            for d in 0..3 {
                arr[d] = facs[d]
                    .split(',')
                    .map(BigRat::parse)
                    .collect::<Result<Vec<_>>>()?;
            }
            terms_q.push(arr);
        }
        let fmt = fmt.context("missing shape= header")?;
        let mut scheme = Scheme {
            fmt,
            ring,
            terms: Vec::with_capacity(terms_q.len()),
            neg: if ring == Ring::F2 { Vec::new() } else { Vec::with_capacity(terms_q.len()) },
            two: if ring == Ring::F5 { Vec::with_capacity(terms_q.len()) } else { Vec::new() },
        };
        for term in &terms_q {
            let (mut tp, mut tn, mut tt) = ([0u128; 3], [0u128; 3], [0u128; 3]);
            for d in 0..3 {
                for (i, v) in term[d].iter().enumerate() {
                    let r = v.mod_prime(p).with_context(|| {
                        format!("denominator divisible by {p} at entry {v}")
                    })?;
                    let bit = 1u128 << i;
                    match (ring, r) {
                        (_, 0) => {}
                        (Ring::F2, 1) => tp[d] |= bit,
                        (Ring::F3, 1) => tp[d] |= bit,
                        (Ring::F3, 2) => tn[d] |= bit,
                        (Ring::F5, 1) => tp[d] |= bit,
                        (Ring::F5, 4) => tn[d] |= bit,
                        (Ring::F5, 2) => {
                            tp[d] |= bit;
                            tt[d] |= bit;
                        }
                        (Ring::F5, 3) => {
                            tn[d] |= bit;
                            tt[d] |= bit;
                        }
                        _ => bail!("unexpected residue {r} mod {p}"),
                    }
                }
            }
            scheme.terms.push(tp);
            if ring != Ring::F2 {
                scheme.neg.push(tn);
            }
            if ring == Ring::F5 {
                scheme.two.push(tt);
            }
        }
        scheme.verify().map_err(anyhow::Error::msg)?;
        let out = scheme.to_text(
            &format!("{}_mod{p}", fmt),
            &format!("mod-{p} reduction of {source_name} (ats reduce-mod)"),
        );
        Ok((out, scheme.rank()))
    } else {
        let src = Scheme::parse(text).map_err(anyhow::Error::msg)?;
        src.verify().map_err(anyhow::Error::msg)?;
        if src.ring != Ring::ZT {
            bail!("reduce-mod requires a ZT or Q input scheme (got {})", src.ring.name());
        }
        let mut out_s = Scheme {
            fmt: src.fmt,
            ring,
            terms: Vec::with_capacity(src.rank()),
            neg: if ring == Ring::F2 { Vec::new() } else { Vec::with_capacity(src.rank()) },
            two: if ring == Ring::F5 { Vec::with_capacity(src.rank()) } else { Vec::new() },
        };
        for (tp, tn) in src.terms.iter().zip(&src.neg) {
            match ring {
                Ring::F2 => out_s.terms.push([tp[0] | tn[0], tp[1] | tn[1], tp[2] | tn[2]]),
                Ring::F3 => {
                    out_s.terms.push(*tp);
                    out_s.neg.push(*tn);
                }
                Ring::F5 => {
                    out_s.terms.push(*tp);
                    out_s.neg.push(*tn);
                    out_s.two.push([0; 3]);
                }
                Ring::ZT => unreachable!(),
            }
        }
        out_s.verify().map_err(anyhow::Error::msg)?;
        let out = out_s.to_text(
            &format!("{}_mod{p}", src.fmt),
            &format!("mod-{p} reduction of {source_name} (ats reduce-mod)"),
        );
        Ok((out, out_s.rank()))
    }
}

// ---------------------------------------------------------------------------
// Exact orientation-matched border extension for ss, sw, ww (n -> n+1)
// ---------------------------------------------------------------------------

type SparseVec = BTreeMap<usize, BigRat>;
type RatTerm = [SparseVec; 3];

fn op_eps(op: &str) -> Result<(i64, i64)> {
    match op {
        "ss" => Ok((1, 1)),
        "sw" => Ok((1, -1)),
        "ww" => Ok((-1, -1)),
        _ => bail!("border-extend supports ss, sw, ww (got {op:?})"),
    }
}

pub(crate) fn pair_index_sym(n: usize) -> (HashMap<(usize, usize), usize>, Vec<(usize, usize)>) {
    let mut map = HashMap::new();
    let mut rev = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in i..n {
            let k = rev.len();
            map.insert((i, j), k);
            rev.push((i, j));
        }
    }
    (map, rev)
}

fn true_prod(op: &str, n: usize, pa: (usize, usize), pb: (usize, usize)) -> Result<BTreeMap<usize, i64>> {
    let (ea, eb) = op_eps(op)?;
    let mut oa = vec![(pa.0, pa.1, 1i64)];
    if pa.0 != pa.1 {
        oa.push((pa.1, pa.0, ea));
    }
    let mut ob = vec![(pb.0, pb.1, 1i64)];
    if pb.0 != pb.1 {
        ob.push((pb.1, pb.0, eb));
    }
    let mut out = BTreeMap::new();
    for (r1, c1, s1) in oa {
        for (r2, c2, s2) in &ob {
            if c1 == *r2 {
                let k = n * r1 + *c2;
                let e = out.entry(k).or_insert(0);
                *e += s1 * *s2;
                if *e == 0 {
                    out.remove(&k);
                }
            }
        }
    }
    Ok(out)
}

fn load_rat_terms(text: &str) -> Result<Vec<RatTerm>> {
    let mut terms = Vec::new();
    let is_rat_hdr = f3lift::has_rational_header(text);
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("shape=") || line.starts_with("op=") {
            continue;
        }
        let body = line.split_once(':').map(|(_, r)| r.trim()).unwrap_or(line);
        let rational = is_rat_hdr || body.contains('|');
        let facs: Vec<&str> = if rational {
            body.split('|').map(str::trim).collect()
        } else {
            body.split_whitespace().collect()
        };
        if facs.len() != 3 {
            continue;
        }
        let mut arr: [SparseVec; 3] = Default::default();
        for d in 0..3 {
            if rational || facs[d].contains(',') {
                for (i, tok) in facs[d].split(',').enumerate() {
                    let v = BigRat::parse(tok)?;
                    if !v.is_zero() {
                        arr[d].insert(i, v);
                    }
                }
            } else {
                for (i, ch) in facs[d].chars().enumerate() {
                    match ch {
                        '+' => { arr[d].insert(i, BigRat::one()); }
                        '-' => { arr[d].insert(i, BigRat::from_i64(-1)); }
                        '0' | '.' => {}
                        _ => bail!("invalid ZT character {ch:?}"),
                    }
                }
            }
        }
        terms.push(arr);
    }
    Ok(terms)
}

fn add_rat(v: &mut SparseVec, k: usize, val: BigRat) {
    if val.is_zero() {
        return;
    }
    let next = match v.get(&k) {
        Some(old) => old.add(&val),
        None => val,
    };
    if next.is_zero() {
        v.remove(&k);
    } else {
        v.insert(k, next);
    }
}

/// Exact row-space / column-space tracker over `F_p` for solving `A * x = e_idx` quickly.
const MOD_P: u64 = 1_000_000_007;
struct ModSpanSolver {
    /// pivot_row -> (reduced_row_vector_in_space, coeff_vector_in_indep_col_ids)
    piv: HashMap<usize, (Vec<(usize, u64)>, Vec<(usize, u64)>)>,
}

impl ModSpanSolver {
    fn new(terms: &[RatTerm], mode: usize, nc: usize) -> Result<Self> {
        let mut piv: HashMap<usize, (Vec<(usize, u64)>, Vec<(usize, u64)>)> = HashMap::new();
        for (j, t) in terms.iter().enumerate() {
            let mut work: BTreeMap<usize, u64> = BTreeMap::new();
            let mut comb: BTreeMap<usize, u64> = BTreeMap::new();
            comb.insert(j, 1);
            for (&bi, bv) in &t[mode] {
                let bm = bv.mod_prime(MOD_P).context("coefficient divisible by MOD_P")?;
                let base = bi * nc;
                for (&ci, cv) in &t[2] {
                    let cm = cv.mod_prime(MOD_P).context("coefficient divisible by MOD_P")?;
                    let val = (bm as u128 * cm as u128 % MOD_P as u128) as u64;
                    if val != 0 {
                        work.insert(base + ci, val);
                    }
                }
            }
            loop {
                let Some((&pr, &pv)) = work.iter().next() else {
                    break;
                };
                if let Some((prow, pcomb)) = piv.get(&pr) {
                    let factor = MOD_P - pv;
                    for &(rr, rv) in prow {
                        let e = work.entry(rr).or_insert(0);
                        *e = (*e + (factor as u128 * rv as u128 % MOD_P as u128) as u64) % MOD_P;
                        if *e == 0 {
                            work.remove(&rr);
                        }
                    }
                    for &(cc, cv) in pcomb {
                        let e = comb.entry(cc).or_insert(0);
                        *e = (*e + (factor as u128 * cv as u128 % MOD_P as u128) as u64) % MOD_P;
                        if *e == 0 {
                            comb.remove(&cc);
                        }
                    }
                } else {
                    let inv = mod_pow(pv, MOD_P - 2, MOD_P);
                    let wv: Vec<(usize, u64)> = work
                        .into_iter()
                        .map(|(rr, rv)| (rr, (rv as u128 * inv as u128 % MOD_P as u128) as u64))
                        .collect();
                    let cv: Vec<(usize, u64)> = comb
                        .into_iter()
                        .map(|(cc, rv)| (cc, (rv as u128 * inv as u128 % MOD_P as u128) as u64))
                        .collect();
                    piv.insert(pr, (wv, cv));
                    break;
                }
            }
        }
        Ok(Self { piv })
    }

    /// Return `Some(support_cols)` if `e_idx` lies in the column span mod `MOD_P`, else `None`.
    fn solve_unit(&self, idx: usize) -> Option<Vec<usize>> {
        let mut work: BTreeMap<usize, u64> = BTreeMap::new();
        work.insert(idx, 1);
        let mut comb: BTreeMap<usize, u64> = BTreeMap::new();
        loop {
            let Some((&pr, &pv)) = work.iter().next() else {
                return Some(comb.into_keys().collect());
            };
            let (prow, pcomb) = self.piv.get(&pr)?;
            let factor = MOD_P - pv;
            for &(rr, rv) in prow {
                let e = work.entry(rr).or_insert(0);
                *e = (*e + (factor as u128 * rv as u128 % MOD_P as u128) as u64) % MOD_P;
                if *e == 0 {
                    work.remove(&rr);
                }
            }
            for &(cc, cv) in pcomb {
                let e = comb.entry(cc).or_insert(0);
                *e = (*e + (factor as u128 * cv as u128 % MOD_P as u128) as u64) % MOD_P;
                if *e == 0 {
                    comb.remove(&cc);
                }
            }
        }
    }
}

fn exact_sparse_rref_solve(basis_cols: &[BTreeMap<usize, BigRat>], target_row: usize) -> Option<Vec<BigRat>> {
    let mut rows_set: BTreeSet<usize> = BTreeSet::new();
    rows_set.insert(target_row);
    for col in basis_cols {
        rows_set.extend(col.keys().copied());
    }
    let row_map: HashMap<usize, usize> = rows_set
        .iter()
        .enumerate()
        .map(|(i, &r)| (r, i))
        .collect();
    let m = rows_set.len();
    let k = basis_cols.len();
    let mut a: Vec<BTreeMap<usize, BigRat>> = vec![BTreeMap::new(); m];
    for (j, col) in basis_cols.iter().enumerate() {
        for (&r, v) in col {
            if !v.is_zero() {
                a[row_map[&r]].insert(j, v.clone());
            }
        }
    }
    let mut b: Vec<BigRat> = vec![BigRat::zero(); m];
    b[row_map[&target_row]] = BigRat::one();
    let mut piv_col_for_row: Vec<(usize, usize)> = Vec::new();
    let mut cur = 0usize;
    for c in 0..k {
        let Some(piv) = (cur..m).find(|&i| a[i].contains_key(&c)) else {
            continue;
        };
        a.swap(cur, piv);
        b.swap(cur, piv);
        let pv = a[cur][&c].clone();
        let rc: BTreeMap<usize, BigRat> = a[cur]
            .iter()
            .map(|(&j, v)| (j, v.div(&pv)))
            .collect();
        let bc = b[cur].div(&pv);
        a[cur] = rc.clone();
        b[cur] = bc.clone();
        for i in 0..m {
            if i == cur {
                continue;
            }
            let Some(f) = a[i].get(&c).cloned() else {
                continue;
            };
            for (&j, vj) in &rc {
                let next = match a[i].get(&j) {
                    Some(old) => old.sub(&f.mul(vj)),
                    None => f.mul(vj).neg(),
                };
                if next.is_zero() {
                    a[i].remove(&j);
                } else {
                    a[i].insert(j, next);
                }
            }
            b[i] = b[i].sub(&f.mul(&bc));
        }
        piv_col_for_row.push((cur, c));
        cur += 1;
    }
    if (cur..m).any(|i| !b[i].is_zero()) {
        return None;
    }
    let mut x = vec![BigRat::zero(); k];
    for (r, c) in piv_col_for_row {
        x[c] = b[r].clone();
    }
    Some(x)
}

fn find_single_basis_sols(
    terms: &[RatTerm],
    mode: usize,
    nc: usize,
    targets: &[(usize, usize)],
    span: &ModSpanSolver,
) -> Result<HashMap<(usize, usize), BTreeMap<usize, BigRat>>> {
    let mut sols = HashMap::new();
    for &(bi, ci) in targets {
        // Fast path: exact single-term match
        let mut hit = None;
        for (ti, t) in terms.iter().enumerate() {
            if t[mode].len() == 1 && t[2].len() == 1 {
                if let (Some(bm), Some(cm)) = (t[mode].get(&bi), t[2].get(&ci)) {
                    hit = Some((ti, BigRat::one().div(&bm.mul(cm))));
                    break;
                }
            }
        }
        if let Some((ti, coeff)) = hit {
            let mut m = BTreeMap::new();
            m.insert(ti, coeff);
            sols.insert((bi, ci), m);
            continue;
        }
        let idx = bi * nc + ci;
        let cand = span
            .solve_unit(idx)
            .with_context(|| format!("target ({bi}, {ci}) not in mode-{mode} x W span"))?;
        let mut cols = Vec::with_capacity(cand.len());
        for &ti in &cand {
            let mut col = BTreeMap::new();
            for (&b0, bv) in &terms[ti][mode] {
                let base = b0 * nc;
                for (&c0, cv) in &terms[ti][2] {
                    let prod = bv.mul(cv);
                    if !prod.is_zero() {
                        col.insert(base + c0, prod);
                    }
                }
            }
            cols.push(col);
        }
        let x = exact_sparse_rref_solve(&cols, idx)
            .with_context(|| format!("exact rational sparse solve failed for ({bi}, {ci})"))?;
        let mut m = BTreeMap::new();
        for (j, val) in x.into_iter().enumerate() {
            if !val.is_zero() {
                m.insert(cand[j], val);
            }
        }
        sols.insert((bi, ci), m);
    }
    Ok(sols)
}

fn extend_one(op: &str, n: usize, terms: Vec<RatTerm>) -> Result<Vec<RatTerm>> {
    let (eps_a, eps_b) = op_eps(op)?;
    let b1 = -eps_a * eps_b;
    let a2 = -eps_a;
    let (pidx_n, ip_n) = pair_index_sym(n);
    let (pidx_n1, ip_n1) = pair_index_sym(n + 1);
    let nc_n = n * n;
    let n1 = n + 1;

    // Step 0: Detect exact orientation tournament using exact modular span
    let span_vw = ModSpanSolver::new(&terms, 1, nc_n)?;
    let span_uw = ModSpanSolver::new(&terms, 0, nc_n)?;
    let mut out_deg = vec![0usize; n];
    let mut edges = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let bi = pidx_n[&(i, j)];
            let std_ok = span_vw.solve_unit(bi * nc_n + n * i + j).is_some()
                && span_uw.solve_unit(bi * nc_n + n * j + i).is_some();
            let swp_ok = span_vw.solve_unit(bi * nc_n + n * j + i).is_some()
                && span_uw.solve_unit(bi * nc_n + n * i + j).is_some();
            if std_ok {
                out_deg[i] += 1;
                edges.push((i, j));
            } else if swp_ok {
                out_deg[j] += 1;
                edges.push((j, i));
            } else {
                bail!("pair ({i}, {j}) is not orient-matched in VW/UW");
            }
        }
    }
    let mut sorted_deg = out_deg.clone();
    sorted_deg.sort();
    let expected: Vec<usize> = (0..n).collect();
    if sorted_deg != expected {
        bail!("orientation tournament is not a total order: out_deg={out_deg:?}");
    }
    let mut pi: Vec<usize> = (0..n).collect();
    pi.sort_by_key(|&x| std::cmp::Reverse(out_deg[x]));
    let mut pos = vec![0usize; n];
    for (k, &v) in pi.iter().enumerate() {
        pos[v] = k;
    }
    if edges.iter().any(|&(u, v)| pos[u] >= pos[v]) {
        bail!("orientation tournament contains a back edge");
    }

    // Relabel into canonical total order so every (i < j) is 'std'
    let relabel_b = |d: &SparseVec, eps: i64| -> SparseVec {
        let mut res = BTreeMap::new();
        for (&k, v) in d {
            let (oi, oj) = ip_n[k];
            let (ni, nj) = (pos[oi], pos[oj]);
            if ni <= nj {
                res.insert(pidx_n[&(ni, nj)], v.clone());
            } else {
                res.insert(pidx_n[&(nj, ni)], if eps == 1 { v.clone() } else { v.neg() });
            }
        }
        res
    };
    let relabel_c = |d: &SparseVec| -> SparseVec {
        d.iter()
            .map(|(&k, v)| (n * pos[k / n] + pos[k % n], v.clone()))
            .collect()
    };
    let terms: Vec<RatTerm> = terms
        .iter()
        .map(|t| [relabel_b(&t[0], eps_a), relabel_b(&t[1], eps_b), relabel_c(&t[2])])
        .collect();

    // Recompute spans after relabelling and solve exact rational representations
    let span_vw = ModSpanSolver::new(&terms, 1, nc_n)?;
    let span_uw = ModSpanSolver::new(&terms, 0, nc_n)?;
    let mut pairs = Vec::new();
    let mut t_vw = Vec::new();
    let mut t_uw = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            pairs.push((i, j));
            let bi = pidx_n[&(i, j)];
            t_vw.push((bi, n * i + j));
            t_uw.push((bi, n * j + i));
        }
    }
    let sol_vw = find_single_basis_sols(&terms, 1, nc_n, &t_vw, &span_vw)?;
    let sol_uw = find_single_basis_sols(&terms, 0, nc_n, &t_uw, &span_uw)?;

    // Lift existing terms into (n+1) indexing
    let lift_b = |d: &SparseVec| -> SparseVec {
        d.iter().map(|(&k, v)| (pidx_n1[&ip_n[k]], v.clone())).collect()
    };
    let lift_c = |d: &SparseVec| -> SparseVec {
        d.iter().map(|(&k, v)| ((k / n) * n1 + (k % n), v.clone())).collect()
    };
    let mut out: Vec<RatTerm> = terms
        .iter()
        .map(|t| [lift_b(&t[0]), lift_b(&t[1]), lift_c(&t[2])])
        .collect();

    // Step 1: Add 2*C(n,2) triple terms (T1, T2) and absorb inner leaks into border entries
    for (i, j) in pairs {
        let a1 = if i % 2 == 0 { 1i64 } else { -1 };
        let b2 = a1;
        let (c1, c2, c3) = (a1 * eps_b, -1i64, -a1 * eps_b);
        let (d1, d2, d3) = (-eps_a, b2 * eps_b, -b2);
        let bij = pidx_n1[&(i, j)];
        let bij_n = pidx_n[&(i, j)];
        let ain = pidx_n1[&(i, n)];
        let ajn = pidx_n1[&(j, n)];

        let mut t1_a = BTreeMap::new();
        t1_a.insert(ajn, BigRat::one());
        t1_a.insert(ain, BigRat::from_i64(a1));
        let mut t1_b = BTreeMap::new();
        t1_b.insert(ajn, BigRat::one());
        t1_b.insert(bij, BigRat::from_i64(b1));
        let mut t1_c = BTreeMap::new();
        t1_c.insert(n1 * i + j, BigRat::from_i64(c1));
        t1_c.insert(n1 * n + i, BigRat::from_i64(c2));
        t1_c.insert(n1 * n + j, BigRat::from_i64(c3));
        out.push([t1_a, t1_b, t1_c]);

        let coeff_v = BigRat::from_i64(-b1 * c1);
        for (&ti, av) in &sol_vw[&(bij_n, n * i + j)] {
            let avc = av.mul(&coeff_v);
            add_rat(&mut out[ti][0], ajn, avc.clone());
            add_rat(&mut out[ti][0], ain, avc.mul(&BigRat::from_i64(a1)));
        }

        let mut t2_a = BTreeMap::new();
        t2_a.insert(ajn, BigRat::one());
        t2_a.insert(bij, BigRat::from_i64(a2));
        let mut t2_b = BTreeMap::new();
        t2_b.insert(ajn, BigRat::one());
        t2_b.insert(ain, BigRat::from_i64(b2));
        let mut t2_c = BTreeMap::new();
        t2_c.insert(n1 * i + n, BigRat::from_i64(d1));
        t2_c.insert(n1 * j + i, BigRat::from_i64(d2));
        t2_c.insert(n1 * j + n, BigRat::from_i64(d3));
        out.push([t2_a, t2_b, t2_c]);

        let coeff_u = BigRat::from_i64(-a2 * d2);
        for (&ti, bv) in &sol_uw[&(bij_n, n * j + i)] {
            let bvc = bv.mul(&coeff_u);
            add_rat(&mut out[ti][1], ajn, bvc.clone());
            add_rat(&mut out[ti][1], ain, bvc.mul(&BigRat::from_i64(b2)));
        }
    }

    // Step 2: Add diagonal (1) + row-prefix telescoping (n) terms
    let ann = pidx_n1[&(n, n)];
    let w_pair = |r: usize, v: usize| -> SparseVec {
        let mut m = BTreeMap::new();
        m.insert(n1 * r + v, BigRat::from_i64(eps_b));
        m.insert(n1 * v + r, BigRat::one());
        m
    };
    let mut c_diag = BTreeMap::new();
    c_diag.insert(n1 * n + n, BigRat::one());
    for (k, v) in w_pair(n, 0) {
        add_rat(&mut c_diag, k, v.neg());
    }
    let mut a_diag = BTreeMap::new();
    a_diag.insert(ann, BigRat::one());
    let mut b_diag = BTreeMap::new();
    b_diag.insert(ann, BigRat::one());
    out.push([a_diag, b_diag, c_diag]);

    for m in 0..n {
        let mut a_p = BTreeMap::new();
        let mut b_p = BTreeMap::new();
        a_p.insert(ann, BigRat::one());
        b_p.insert(ann, BigRat::one());
        for u in 0..=m {
            a_p.insert(pidx_n1[&(u, n)], BigRat::one());
            b_p.insert(pidx_n1[&(u, n)], BigRat::one());
        }
        let mut c_p = w_pair(n, m);
        if m + 1 < n {
            for (k, v) in w_pair(n, m + 1) {
                add_rat(&mut c_p, k, v.neg());
            }
        }
        out.push([a_p, b_p, c_p]);
    }

    // Step 3: Exact residual computation and closing 2n single-entry + n pair-residual terms
    let mut acc: HashMap<(usize, usize), SparseVec> = HashMap::new();
    for t in &out {
        for (&ia, va) in &t[0] {
            for (&ib, vb) in &t[1] {
                let vab = va.mul(vb);
                let slot = acc.entry((ia, ib)).or_default();
                for (&ic, vc) in &t[2] {
                    add_rat(slot, ic, vab.mul(vc));
                }
            }
        }
    }
    let mut res_a_single: BTreeMap<usize, SparseVec> = BTreeMap::new();
    let mut res_b_single: BTreeMap<usize, SparseVec> = BTreeMap::new();
    let mut res_pair: BTreeMap<usize, SparseVec> = BTreeMap::new();
    for (ia, &pa) in ip_n1.iter().enumerate() {
        for (ib, &pb) in ip_n1.iter().enumerate() {
            let tp = true_prod(op, n1, pa, pb)?;
            let ac = acc.get(&(ia, ib));
            let mut keys: BTreeSet<usize> = tp.keys().copied().collect();
            if let Some(m) = ac {
                keys.extend(m.keys().copied());
            }
            let mut diff = BTreeMap::new();
            for ic in keys {
                let tv = BigRat::from_i64(tp.get(&ic).copied().unwrap_or(0));
                let av = ac.and_then(|m| m.get(&ic)).cloned().unwrap_or_else(BigRat::zero);
                let d = tv.sub(&av);
                if !d.is_zero() {
                    diff.insert(ic, d);
                }
            }
            if diff.is_empty() {
                continue;
            }
            let pa_b = pa.1 == n;
            let pb_b = pb.1 == n;
            if pa_b && pb_b && pa == pb && pa.0 < n {
                res_pair.insert(pa.0, diff);
                continue;
            }
            if !pa_b && !pb_b {
                bail!("internal error: inner residual leaked at {pa:?} * {pb:?}");
            }
            for (ic, val) in diff {
                if pa_b && pa.0 < n && ic == n1 * n + pa.0 {
                    add_rat(res_a_single.entry(pa.0).or_default(), ib, val);
                } else if pb_b && pb.0 < n && ic == n1 * pb.0 + n {
                    add_rat(res_b_single.entry(pb.0).or_default(), ia, val);
                } else {
                    bail!(
                        "unexpected residual at {pa:?} * {pb:?} -> ({}, {}) = {val}",
                        ic / n1,
                        ic % n1
                    );
                }
            }
        }
    }
    for r in 0..n {
        let arn = pidx_n1[&(r, n)];
        if let Some(ra) = res_a_single.remove(&r) {
            let mut a = BTreeMap::new();
            a.insert(arn, BigRat::one());
            let mut c = BTreeMap::new();
            c.insert(n1 * n + r, BigRat::one());
            out.push([a, ra, c]);
        }
        if let Some(rb) = res_b_single.remove(&r) {
            let mut b = BTreeMap::new();
            b.insert(arn, BigRat::one());
            let mut c = BTreeMap::new();
            c.insert(n1 * r + n, BigRat::one());
            out.push([rb, b, c]);
        }
        if let Some(rp) = res_pair.remove(&r) {
            let mut a = BTreeMap::new();
            a.insert(arn, BigRat::one());
            let mut b = BTreeMap::new();
            b.insert(arn, BigRat::one());
            out.push([a, b, rp]);
        }
    }
    Ok(out)
}

fn format_extended(op: &str, n: usize, terms: &[RatTerm], comment: &str) -> String {
    let nb = n * (n + 1) / 2;
    let nc = n * n;
    let is_zt = terms
        .iter()
        .all(|t| t.iter().all(|v| v.values().all(BigRat::is_zt)));
    let mut s = format!("# {comment}\n# rank={}\n# field={}\nshape={op}{n}\n", terms.len(), if is_zt { "ZT" } else { "Q" });
    for (idx, t) in terms.iter().enumerate() {
        let dims = [nb, nb, nc];
        if is_zt {
            let mut parts = Vec::with_capacity(3);
            for d in 0..3 {
                let mut f = String::with_capacity(dims[d]);
                for i in 0..dims[d] {
                    match t[d].get(&i).and_then(BigRat::to_i64).unwrap_or(0) {
                        1 => f.push('+'),
                        -1 => f.push('-'),
                        _ => f.push('0'),
                    }
                }
                parts.push(f);
            }
            s.push_str(&format!("{idx}: {}\n", parts.join(" ")));
        } else {
            let mut parts = Vec::with_capacity(3);
            for d in 0..3 {
                let mut vals = Vec::with_capacity(dims[d]);
                for i in 0..dims[d] {
                    vals.push(
                        t[d].get(&i)
                            .map(ToString::to_string)
                            .unwrap_or_else(|| "0".to_string()),
                    );
                }
                parts.push(vals.join(","));
            }
            s.push_str(&format!("{idx}: {}\n", parts.join(" | ")));
        }
    }
    s
}

pub fn border_extend_text(text: &str, op: &str, start_n: usize, steps: usize, source_name: &str) -> Result<(String, usize, usize, String)> {
    if steps == 0 {
        bail!("--steps must be >= 1");
    }
    let _ = op_eps(op)?;
    let mut terms = load_rat_terms(text)?;
    let mut n = start_n;
    for _ in 0..steps {
        terms = extend_one(op, n, terms)?;
        n += 1;
    }
    let out = format_extended(
        op,
        n,
        &terms,
        &format!("ats border-extend from {source_name} (n={start_n}->{n}, +{steps} steps)"),
    );
    let (_, rank, ring) = verify_any_text(&out).context("border-extended scheme failed independent verification")?;
    Ok((out, n, rank, ring))
}

// ---------------------------------------------------------------------------
// CLI entrypoints
// ---------------------------------------------------------------------------

pub fn cmd_restrict(input: &Path, op: Option<&str>, n: Option<usize>, drop: Option<usize>, drop_all: bool, out: Option<&Path>) -> Result<()> {
    let text = fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    let (op_s, n_val) = match (op, n) {
        (Some(o), Some(nv)) => (o.to_string(), nv),
        _ => {
            let shape = text
                .lines()
                .find_map(|l| l.trim().trim_start_matches('#').trim().strip_prefix("shape="))
                .context("could not infer format; pass --op and --n")?;
            parse_format_op_n(shape.trim())?
        }
    };
    let src_name = input.file_name().and_then(|s| s.to_str()).unwrap_or("input");
    if drop_all {
        if drop.is_some() {
            bail!("cannot specify both --drop and --drop-all");
        }
        let mut best: Option<(usize, usize, String)> = None;
        for m in 0..n_val {
            let (res, rank) = restrict_text(&text, &op_s, n_val, m, src_name)?;
            println!("drop={m}\t{op_s}{}\trank={rank}", n_val - 1);
            if best.as_ref().is_none_or(|(br, _, _)| rank < *br) {
                best = Some((rank, m, res));
            }
        }
        let (br, bm, btxt) = best.context("no restriction produced")?;
        println!("best: drop={bm} -> {op_s}{} rank={br} (verified OK)", n_val - 1);
        if let Some(p) = out {
            crate::core::atomic_write(p, btxt.as_bytes())?;
            println!("wrote {}", p.display());
        }
        Ok(())
    } else {
        let m = drop.context("pass --drop <M> or --drop-all")?;
        let (res, rank) = restrict_text(&text, &op_s, n_val, m, src_name)?;
        println!("restricted {op_s}{n_val} -> {op_s}{} (drop={m}): rank={rank} (verified OK)", n_val - 1);
        if let Some(p) = out {
            crate::core::atomic_write(p, res.as_bytes())?;
            println!("wrote {}", p.display());
        } else {
            print!("{res}");
        }
        Ok(())
    }
}

pub fn cmd_border_extend(input: &Path, op: Option<&str>, n: Option<usize>, steps: usize, out: &Path) -> Result<()> {
    let text = fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    let (op_s, n_val) = match (op, n) {
        (Some(o), Some(nv)) => (o.to_string(), nv),
        _ => {
            let shape = text
                .lines()
                .find_map(|l| l.trim().trim_start_matches('#').trim().strip_prefix("shape="))
                .context("could not infer format; pass --op and --n")?;
            parse_format_op_n(shape.trim())?
        }
    };
    let src_name = input.file_name().and_then(|s| s.to_str()).unwrap_or("input");
    let (res, final_n, rank, ring) = border_extend_text(&text, &op_s, n_val, steps, src_name)?;
    crate::core::atomic_write(out, res.as_bytes())?;
    println!("extended {op_s}{n_val} -> {op_s}{final_n}: rank={rank} ring={ring} (verified OK) -> {}", out.display());
    Ok(())
}

pub fn cmd_reduce_mod(input: &Path, ring: crate::core::SearchRing, out: &Path) -> Result<()> {
    let text = fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    let src_name = input.file_name().and_then(|s| s.to_str()).unwrap_or("input");
    let (res, rank) = reduce_mod_text(&text, ring.engine(), src_name)?;
    crate::core::atomic_write(out, res.as_bytes())?;
    println!("reduced {src_name} -> {} rank={rank} (verified OK) -> {}", ring.name(), out.display());
    Ok(())
}

pub fn cmd_twin(input: &Path, out: &Path) -> Result<()> {
    let text = fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    let src_name = input.file_name().and_then(|s| s.to_str()).unwrap_or("input");
    let (res, tf, rank) = twin_text(&text, src_name)?;
    crate::core::atomic_write(out, res.as_bytes())?;
    println!("derived twin {tf} rank={rank} (verified OK) -> {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bigrat_arithmetic() {
        let a = BigRat::parse("-7/15").unwrap();
        let b = BigRat::parse("4/21").unwrap();
        assert_eq!(a.add(&b).to_string(), "-29/105");
        assert_eq!(a.mul(&b).to_string(), "-4/45");
        assert_eq!(a.div(&b).to_string(), "-49/20");
        assert_eq!(BigRat::parse("1/2").unwrap().mod_prime(3).unwrap(), 2);
        assert!(BigRat::parse("1/3").unwrap().mod_prime(3).is_none());
    }

    #[test]
    fn restrict_all_families_roundtrip() {
        for fmt in ["uu5", "ut4", "st4", "wt4", "ss4", "sw4", "ww4", "kk4", "sk4", "uk4", "ug4", "gt4"] {
            let f = Format::parse(fmt).unwrap();
            let s = Scheme::naive_in(f, Ring::ZT);
            let txt = s.to_text("naive", "test");
            let (op, n) = parse_format_op_n(fmt).unwrap();
            let (res, rank) = restrict_text(&txt, &op, n, 0, "naive").unwrap();
            let want = Scheme::naive_in(Format::parse(&format!("{op}{}", n - 1)).unwrap(), Ring::ZT).rank();
            assert_eq!(rank, want, "failed for {fmt}");
            assert!(verify_any_text(&res).is_ok());
        }
    }

    #[test]
    fn reduce_mod_and_twin_roundtrip() {
        let ug = Scheme::naive_in(Format::parse("ug4").unwrap(), Ring::ZT);
        let txt = ug.to_text("ug4", "test");
        let (twin, tf, rank) = twin_text(&txt, "ug4").unwrap();
        assert_eq!(tf, "gt4");
        assert_eq!(rank, ug.rank());
        assert!(verify_any_text(&twin).is_ok());
        for ring in [Ring::F2, Ring::F3, Ring::F5] {
            let (mtxt, mrank) = reduce_mod_text(&txt, ring, "ug4").unwrap();
            assert_eq!(mrank, ug.rank());
            let parsed = Scheme::parse(&mtxt).unwrap();
            assert_eq!(parsed.ring, ring);
            parsed.verify().unwrap();
        }
    }
}
