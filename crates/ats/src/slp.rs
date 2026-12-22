//! Pure-Rust PLinOpt `.sms`/`.slp` auditing, exact Tellegen transposition,
//! randomized Boyar-Peralta XOR-SLP synthesis, and square/rectangular F2
//! alternative-basis (CoB) optimization.

use crate::algebra::{BigRat, BigUint};
use crate::telemetry::{self, Publisher};
use anyhow::{bail, Context, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub(crate) struct SmsMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) kind: char,
    /// Row-major dense entries (exact rationals; small matrices <= 64x64).
    pub(crate) data: Vec<BigRat>,
}

impl SmsMatrix {
    pub(crate) fn from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        Self::parse(&text)
    }

    pub(crate) fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#'));
        let hdr = lines.next().context("empty .sms file")?;
        let parts: Vec<&str> = hdr.split_whitespace().collect();
        if parts.len() < 3 {
            bail!("invalid .sms header: {hdr:?}");
        }
        let rows: usize = parts[0].parse().context("invalid .sms rows")?;
        let cols: usize = parts[1].parse().context("invalid .sms cols")?;
        let kind = parts[2].chars().next().context("empty .sms kind")?;
        if rows == 0 || cols == 0 {
            bail!("zero dimension in .sms header: {rows}x{cols}");
        }
        if rows.saturating_mul(cols) > 1_000_000 {
            bail!(".sms matrix too large for dense representation: {rows}x{cols}");
        }
        let mut data = vec![BigRat::zero(); rows * cols];
        for line in lines {
            let tok: Vec<&str> = line.split_whitespace().collect();
            if tok.len() < 3 {
                bail!("invalid .sms entry: {line:?}");
            }
            let r: usize = tok[0].parse().context("invalid .sms row index")?;
            let c: usize = tok[1].parse().context("invalid .sms col index")?;
            if r == 0 && c == 0 {
                break;
            }
            if r == 0 || r > rows || c == 0 || c > cols {
                bail!(".sms index out of range: ({r},{c}) for {rows}x{cols}");
            }
            let val = BigRat::parse(tok[2]).with_context(|| format!("invalid .sms value {:?}", tok[2]))?;
            data[(r - 1) * cols + (c - 1)] = val;
        }
        Ok(Self { rows, cols, kind, data })
    }

    pub(crate) fn at(&self, r: usize, c: usize) -> &BigRat {
        &self.data[r * self.cols + c]
    }

    pub(crate) fn nnz(&self) -> usize {
        self.data.iter().filter(|x| !x.is_zero()).count()
    }

    pub(crate) fn transpose(&self) -> Self {
        let mut data = vec![BigRat::zero(); self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                data[c * self.rows + r] = self.at(r, c).clone();
            }
        }
        Self { rows: self.cols, cols: self.rows, kind: self.kind, data }
    }

    pub(crate) fn to_f2_rows(&self) -> Result<Vec<u64>> {
        if self.cols > 64 {
            bail!("F2 row bitmask requires cols <= 64, got {}", self.cols);
        }
        let mut out = vec![0u64; self.rows];
        for r in 0..self.rows {
            let mut mask = 0u64;
            for c in 0..self.cols {
                let v = self.at(r, c);
                let i = v.to_i64().with_context(|| {
                    format!("non-integer entry at ({},{}) cannot be reduced mod 2", r + 1, c + 1)
                })?;
                if i.rem_euclid(2) == 1 {
                    mask |= 1u64 << c;
                }
            }
            out[r] = mask;
        }
        Ok(out)
    }

    pub(crate) fn from_f2_rows(cols: usize, rows_bits: &[u64]) -> Self {
        let rows = rows_bits.len();
        let mut data = vec![BigRat::zero(); rows * cols];
        for (r, &mask) in rows_bits.iter().enumerate() {
            for c in 0..cols {
                if (mask >> c) & 1 == 1 {
                    data[r * cols + c] = BigRat::one();
                }
            }
        }
        Self { rows, cols, kind: 'M', data }
    }

    pub(crate) fn write_sms(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out = format!("{} {} {}\n", self.rows, self.cols, self.kind);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = self.at(r, c);
                if !v.is_zero() {
                    out.push_str(&format!("{} {} {}\n", r + 1, c + 1, fmt_rat(v)));
                }
            }
        }
        out.push_str("0 0 0\n");
        fs::write(path, out).with_context(|| format!("failed to write {}", path.display()))
    }

    /// Count distinct nonzero rows (up to sign over Q; exact over F2) and canonical rows.
    pub(crate) fn row_stats_f2(rows_bits: &[u64]) -> (usize, usize) {
        let mut uniq = HashSet::new();
        let mut canon = HashSet::new();
        for &m in rows_bits {
            if m == 0 {
                continue;
            }
            uniq.insert(m);
            if m.count_ones() == 1 {
                canon.insert(m);
            }
        }
        (uniq.len(), canon.len())
    }

    pub(crate) fn row_stats_q(&self) -> (usize, usize) {
        let mut uniq: HashSet<Vec<BigRat>> = HashSet::new();
        let mut canon: HashSet<usize> = HashSet::new();
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let Some(first) = row.iter().find(|x| !x.is_zero()) else {
                continue;
            };
            let inv = BigRat::one().div(first);
            let norm: Vec<BigRat> = row.iter().map(|x| x.mul(&inv)).collect();
            let nz: Vec<usize> = norm
                .iter()
                .enumerate()
                .filter_map(|(c, x)| if x.is_zero() { None } else { Some(c) })
                .collect();
            if nz.len() == 1 {
                canon.insert(nz[0]);
            }
            uniq.insert(norm);
        }
        (uniq.len(), canon.len())
    }
}

fn fmt_rat(r: &BigRat) -> String {
    if r.is_zero() {
        return "0".to_string();
    }
    let s = if r.neg { "-" } else { "" };
    if r.den == BigUint::one() {
        format!("{s}{}", r.num.to_decimal())
    } else {
        format!("{s}{}/{}", r.num.to_decimal(), r.den.to_decimal())
    }
}

fn is_unit_rat(r: &BigRat) -> bool {
    r.den == BigUint::one() && r.num == BigUint::one()
}

/// Counts for a straight-line program (strict accounting: binary +/-, non-unit scalings, unary neg).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlpStats {
    pub(crate) add_sub: usize,
    pub(crate) scalings: usize,
    pub(crate) unary_neg: usize,
}

impl SlpStats {
    pub(crate) fn total(&self) -> usize {
        self.add_sub + self.scalings + self.unary_neg
    }
}

// --- SLP recursive-descent parser & symbolic evaluator ---

enum Expr {
    Var(String),
    Const(BigRat),
    Neg(Box<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            if op == b'+' || op == b'-' {
                self.pos += 1;
                let rhs = self.parse_term()?;
                lhs = Expr::Bin(op as char, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = self.peek() {
            if op == b'*' || op == b'/' {
                self.pos += 1;
                let rhs = self.parse_unary()?;
                lhs = Expr::Bin(op as char, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                Ok(Expr::Neg(Box::new(inner)))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b'(') => {
                self.pos += 1;
                let e = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    bail!("missing ')' in SLP expression");
                }
                self.pos += 1;
                Ok(e)
            }
            Some(b) if b.is_ascii_digit() => {
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])?;
                Ok(Expr::Const(BigRat::parse(s)?))
            }
            Some(b) if b.is_ascii_alphabetic() || b == b'_' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let name = std::str::from_utf8(&self.bytes[start..self.pos])?.to_string();
                Ok(Expr::Var(name))
            }
            other => bail!("unexpected token in SLP expression: {:?}", other.map(|x| x as char)),
        }
    }
}

fn eval_q(
    e: &Expr,
    env: &HashMap<String, Vec<BigRat>>,
    n_in: usize,
    stats: &mut SlpStats,
) -> Result<Vec<BigRat>> {
    match e {
        Expr::Var(name) => env
            .get(name)
            .cloned()
            .with_context(|| format!("undefined variable {name:?} in SLP")),
        Expr::Const(_) => bail!("bare constant vector not supported in linear SLP"),
        Expr::Neg(inner) => {
            if let Expr::Const(_) = inner.as_ref() {
                bail!("bare constant negation not supported in linear SLP");
            }
            let v = eval_q(inner, env, n_in, stats)?;
            stats.unary_neg += 1;
            Ok(v.into_iter().map(|x| x.neg()).collect())
        }
        Expr::Bin(op, lhs, rhs) => match op {
            '+' | '-' => {
                let l = eval_q(lhs, env, n_in, stats)?;
                let r = eval_q(rhs, env, n_in, stats)?;
                stats.add_sub += 1;
                Ok((0..n_in)
                    .map(|i| if *op == '+' { l[i].add(&r[i]) } else { l[i].sub(&r[i]) })
                    .collect())
            }
            '*' => {
                let (c, vec_e) = match (lhs.as_ref(), rhs.as_ref()) {
                    (Expr::Const(c), v) => (c.clone(), v),
                    (v, Expr::Const(c)) => (c.clone(), v),
                    (Expr::Neg(inner), v) => {
                        if let Expr::Const(c) = inner.as_ref() {
                            (c.neg(), v)
                        } else {
                            bail!("nonlinear '*' in SLP")
                        }
                    }
                    (v, Expr::Neg(inner)) => {
                        if let Expr::Const(c) = inner.as_ref() {
                            (c.neg(), v)
                        } else {
                            bail!("nonlinear '*' in SLP")
                        }
                    }
                    _ => bail!("nonlinear '*' in SLP"),
                };
                let v = eval_q(vec_e, env, n_in, stats)?;
                if !is_unit_rat(&c) && !c.is_zero() {
                    stats.scalings += 1;
                } else if c.neg && c.num == BigUint::one() && c.den == BigUint::one() {
                    stats.unary_neg += 1;
                }
                Ok(v.into_iter().map(|x| x.mul(&c)).collect())
            }
            '/' => {
                let c = match rhs.as_ref() {
                    Expr::Const(c) => c.clone(),
                    Expr::Neg(inner) => match inner.as_ref() {
                        Expr::Const(c) => c.neg(),
                        _ => bail!("non-constant divisor in SLP"),
                    },
                    _ => bail!("non-constant divisor in SLP"),
                };
                let v = eval_q(lhs, env, n_in, stats)?;
                if !is_unit_rat(&c) {
                    stats.scalings += 1;
                } else if c.neg && c.num == BigUint::one() && c.den == BigUint::one() {
                    stats.unary_neg += 1;
                }
                Ok(v.into_iter().map(|x| x.div(&c)).collect())
            }
            _ => bail!("unknown operator {op}"),
        },
    }
}

fn eval_f2(
    e: &Expr,
    env: &HashMap<String, u64>,
    stats: &mut SlpStats,
) -> Result<u64> {
    match e {
        Expr::Var(name) => env
            .get(name)
            .copied()
            .with_context(|| format!("undefined variable {name:?} in SLP")),
        Expr::Const(_) => bail!("bare constant in F2 SLP"),
        Expr::Neg(inner) => {
            // Over F2 negation is identity, but count it strictly if written explicitly.
            stats.unary_neg += 1;
            eval_f2(inner, env, stats)
        }
        Expr::Bin('+' | '-', lhs, rhs) => {
            let l = eval_f2(lhs, env, stats)?;
            let r = eval_f2(rhs, env, stats)?;
            stats.add_sub += 1;
            Ok(l ^ r)
        }
        Expr::Bin('*', _, _) | Expr::Bin('/', _, _) => {
            bail!("scaling operator not supported in F2 SLP")
        }
        Expr::Bin(op, _, _) => bail!("unknown operator {op}"),
    }
}

pub(crate) fn verify_slp_file_q(slp_path: &Path, mat: &SmsMatrix) -> Result<SlpStats> {
    let text = fs::read_to_string(slp_path)
        .with_context(|| format!("failed to read {}", slp_path.display()))?;
    let mut env: HashMap<String, Vec<BigRat>> = HashMap::new();
    for i in 0..mat.cols {
        let mut e = vec![BigRat::zero(); mat.cols];
        e[i] = BigRat::one();
        env.insert(format!("i{i}"), e);
    }
    let mut stats = SlpStats::default();
    for raw in text.split(';') {
        let stmt = raw.trim();
        if stmt.is_empty() || stmt.starts_with('#') {
            continue;
        }
        let (lhs, rhs) = stmt
            .split_once(":=")
            .with_context(|| format!("missing ':=' in SLP statement {stmt:?}"))?;
        let lhs = lhs.trim();
        let mut p = Parser::new(rhs);
        let expr = p.parse_expr()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            bail!("trailing characters in SLP statement: {stmt:?}");
        }
        let val = eval_q(&expr, &env, mat.cols, &mut stats)?;
        env.insert(lhs.to_string(), val);
    }
    for r in 0..mat.rows {
        let name = format!("o{r}");
        let got = env.get(&name).with_context(|| format!("missing output {name} in {}", slp_path.display()))?;
        let want = &mat.data[r * mat.cols..(r + 1) * mat.cols];
        if got != want {
            bail!("SLP mismatch at row {name} in {}", slp_path.display());
        }
    }
    Ok(stats)
}

pub(crate) fn verify_slp_text_f2(text: &str, n_in: usize, target_rows: &[u64]) -> Result<SlpStats> {
    let mut env: HashMap<String, u64> = HashMap::new();
    for i in 0..n_in {
        env.insert(format!("i{i}"), 1u64 << i);
    }
    let mut stats = SlpStats::default();
    for raw in text.split(';') {
        let stmt = raw.trim();
        if stmt.is_empty() || stmt.starts_with('#') {
            continue;
        }
        let (lhs, rhs) = stmt
            .split_once(":=")
            .with_context(|| format!("missing ':=' in SLP statement {stmt:?}"))?;
        let lhs = lhs.trim();
        let mut p = Parser::new(rhs);
        let expr = p.parse_expr()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            bail!("trailing characters in SLP statement: {stmt:?}");
        }
        let val = eval_f2(&expr, &env, &mut stats)?;
        env.insert(lhs.to_string(), val);
    }
    for (r, &want) in target_rows.iter().enumerate() {
        let name = format!("o{r}");
        let got = if want == 0 {
            env.get(&name).copied().unwrap_or(0)
        } else {
            *env.get(&name).with_context(|| format!("missing output {name}"))?
        };
        if got != want {
            bail!("F2 SLP mismatch at {name}: got {got:#x}, want {want:#x}");
        }
    }
    Ok(stats)
}

// --- Exact Brent tensor verification ---

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum COrder {
    RowMajor,
    ColMajor,
}

fn verify_brent_f2_order(
    l: &[u64],
    r: &[u64],
    p_rows: &[u64],
    m: usize,
    k: usize,
    p: usize,
    order: COrder,
) -> usize {
    let rank = l.len();
    let ab_cols = m * k;
    let bc_cols = k * p;
    let c_rows = m * p;
    let mut mismatches = 0usize;
    for a in 0..ab_cols {
        let ai = a / k;
        let aj = a % k;
        for b in 0..bc_cols {
            let bi = b / p;
            let bj = b % p;
            let target_c = if aj == bi {
                let ci = ai;
                let cj = bj;
                Some(match order {
                    COrder::RowMajor => ci * p + cj,
                    COrder::ColMajor => cj * m + ci,
                })
            } else {
                None
            };
            for c in 0..c_rows {
                let mut acc = 0u64;
                for t in 0..rank {
                    let la = (l[t] >> a) & 1;
                    let rb = (r[t] >> b) & 1;
                    let pc = (p_rows[c] >> t) & 1;
                    acc ^= la & rb & pc;
                }
                let want = if target_c == Some(c) { 1 } else { 0 };
                if acc != want {
                    mismatches += 1;
                }
            }
        }
    }
    mismatches
}

pub(crate) fn verify_brent_f2(
    l: &[u64],
    r: &[u64],
    p_rows: &[u64],
    m: usize,
    k: usize,
    p: usize,
) -> Result<COrder> {
    if verify_brent_f2_order(l, r, p_rows, m, k, p, COrder::RowMajor) == 0 {
        return Ok(COrder::RowMajor);
    }
    if verify_brent_f2_order(l, r, p_rows, m, k, p, COrder::ColMajor) == 0 {
        return Ok(COrder::ColMajor);
    }
    bail!("Brent equations failed over F2 for <{m},{k},{p}:{}>", l.len())
}

pub(crate) fn verify_brent_q(
    l: &SmsMatrix,
    r: &SmsMatrix,
    p_mat: &SmsMatrix,
    m: usize,
    k: usize,
    p: usize,
) -> Result<COrder> {
    let rank = l.rows;
    for order in [COrder::RowMajor, COrder::ColMajor] {
        let mut ok = true;
        'outer: for a in 0..(m * k) {
            let ai = a / k;
            let aj = a % k;
            for b in 0..(k * p) {
                let bi = b / p;
                let bj = b % p;
                let target_c = if aj == bi {
                    Some(match order {
                        COrder::RowMajor => ai * p + bj,
                        COrder::ColMajor => bj * m + ai,
                    })
                } else {
                    None
                };
                for c in 0..(m * p) {
                    let mut acc = BigRat::zero();
                    for t in 0..rank {
                        let la = l.at(t, a);
                        if la.is_zero() {
                            continue;
                        }
                        let rb = r.at(t, b);
                        if rb.is_zero() {
                            continue;
                        }
                        let pc = p_mat.at(c, t);
                        if pc.is_zero() {
                            continue;
                        }
                        acc = acc.add(&la.mul(rb).mul(pc));
                    }
                    let want = if target_c == Some(c) { BigRat::one() } else { BigRat::zero() };
                    if acc != want {
                        ok = false;
                        break 'outer;
                    }
                }
            }
        }
        if ok {
            return Ok(order);
        }
    }
    bail!("Brent equations failed over Q for <{m},{k},{p}:{rank}>")
}

// --- Linear F2 circuits, pruning, emission, and exact Tellegen transposition ---

#[derive(Clone, Debug)]
pub(crate) struct F2Circuit {
    pub(crate) n_in: usize,
    /// Each gate `g` is index `n_in + g`, computed as `gates[g].0 ^ gates[g].1`.
    pub(crate) gates: Vec<(usize, usize)>,
    /// Output signal index for each target row (None means constant 0).
    pub(crate) outputs: Vec<Option<usize>>,
}

impl F2Circuit {
    pub(crate) fn prune(&self) -> Self {
        let total = self.n_in + self.gates.len();
        let mut live = vec![false; total];
        let mut stack = Vec::new();
        for &out in &self.outputs {
            if let Some(s) = out {
                if s >= self.n_in && !live[s] {
                    live[s] = true;
                    stack.push(s);
                }
            }
        }
        while let Some(s) = stack.pop() {
            let (a, b) = self.gates[s - self.n_in];
            if a >= self.n_in && !live[a] {
                live[a] = true;
                stack.push(a);
            }
            if b >= self.n_in && !live[b] {
                live[b] = true;
                stack.push(b);
            }
        }
        let mut remap = vec![usize::MAX; total];
        for i in 0..self.n_in {
            remap[i] = i;
        }
        let mut new_gates = Vec::new();
        for g in 0..self.gates.len() {
            let sig = self.n_in + g;
            if live[sig] {
                let (a, b) = self.gates[g];
                remap[sig] = self.n_in + new_gates.len();
                new_gates.push((remap[a], remap[b]));
            }
        }
        let new_outputs = self.outputs.iter().map(|o| o.map(|s| remap[s])).collect();
        Self { n_in: self.n_in, gates: new_gates, outputs: new_outputs }
    }

    pub(crate) fn gate_count(&self) -> usize {
        self.gates.len()
    }

    pub(crate) fn to_slp_string(&self) -> String {
        let sig_is_out: HashMap<usize, Vec<usize>> = {
            let mut m: HashMap<usize, Vec<usize>> = HashMap::new();
            for (r, &o) in self.outputs.iter().enumerate() {
                if let Some(s) = o {
                    m.entry(s).or_default().push(r);
                }
            }
            m
        };
        let mut names: Vec<String> = (0..self.n_in).map(|i| format!("i{i}")).collect();
        let mut lines = Vec::new();
        let mut out_written = vec![false; self.outputs.len()];
        for (g, &(a, b)) in self.gates.iter().enumerate() {
            let sig = self.n_in + g;
            let name = if let Some(outs) = sig_is_out.get(&sig) {
                let n = format!("o{}", outs[0]);
                out_written[outs[0]] = true;
                n
            } else {
                format!("x{g}")
            };
            lines.push(format!("{name}:={}+{};", names[a], names[b]));
            names.push(name);
        }
        for (r, &o) in self.outputs.iter().enumerate() {
            if out_written[r] {
                continue;
            }
            if let Some(s) = o {
                lines.push(format!("o{r}:={};", names[s]));
            }
        }
        lines.join("\n") + "\n"
    }

    /// Exact Tellegen transposition of a linear F2 circuit computing y = M x (r outputs, d inputs)
    /// into PLinOpt SLP computing x' = M^T y' (d outputs, r inputs).
    pub(crate) fn transpose_to_slp(&self) -> String {
        let n_in = self.n_in;
        let n_gates = self.gates.len();
        let n_out = self.outputs.len();
        let total = n_in + n_gates;

        // Gather adjoint terms for every signal s in 0..total.
        // Each term is a variable name (i<r> or y<g>).
        let mut terms: Vec<Vec<String>> = vec![Vec::new(); total];
        for (r, &o) in self.outputs.iter().enumerate() {
            if let Some(s) = o {
                terms[s].push(format!("i{r}"));
            }
        }
        let mut lines = Vec::new();
        for g in (0..n_gates).rev() {
            let sig = n_in + g;
            let ts = std::mem::take(&mut terms[sig]);
            if ts.is_empty() {
                continue;
            }
            let var = if ts.len() == 1 {
                ts[0].clone()
            } else {
                let name = format!("y{g}");
                lines.push(format!("{name}:={};", ts.join("+")));
                name
            };
            let (a, b) = self.gates[g];
            terms[a].push(var.clone());
            terms[b].push(var);
        }
        for i in 0..n_in {
            let ts = std::mem::take(&mut terms[i]);
            if !ts.is_empty() {
                lines.push(format!("o{i}:={};", ts.join("+")));
            }
        }
        // Sanity: no unused output warning
        let _ = n_out;
        lines.join("\n") + "\n"
    }
}

/// Boyar-Peralta randomized XOR-SLP optimizer with exact 2^n_in distance table (n_in <= 16).
pub(crate) struct BpConfig {
    pub(crate) runs: usize,
    pub(crate) slack: u8,
    pub(crate) prob: f64,
    pub(crate) seed: u64,
    pub(crate) threads: usize,
}

fn update_dist_inplace(dist: &mut [u8], s: usize) {
    debug_assert!(s != 0 && s < dist.len());
    let msb = 1usize << (usize::BITS - 1 - s.leading_zeros());
    let n = dist.len();
    // Visit each unordered pair (v, v^s) exactly once: those with (v & msb) == 0.
    let mut v = 0usize;
    while v < n {
        let block_end = (v | (msb - 1)) + 1;
        for u in v..block_end {
            let w = u ^ s;
            let a = dist[u];
            let b = dist[w];
            let nb = b.saturating_add(1);
            let na = a.saturating_add(1);
            if nb < a {
                dist[u] = nb;
            }
            if na < b {
                dist[w] = na;
            }
        }
        v = block_end + msb;
    }
}

pub(crate) fn bp_once_f2(n_in: usize, targets: &[u64], cfg: &BpConfig, rng: &mut StdRng) -> F2Circuit {
    assert!(n_in <= 16, "exact BP distance table requires n_in <= 16");
    let tbl_len = 1usize << n_in;
    let mut dist = vec![0u8; tbl_len];
    for (v, d) in dist.iter_mut().enumerate().skip(1) {
        *d = (v.count_ones() as u8).saturating_sub(1);
    }
    let mut base: Vec<u16> = (0..n_in).map(|i| 1u16 << i).collect();
    let mut gates: Vec<(usize, usize)> = Vec::new();
    let mut sig_idx: HashMap<u16, usize> = HashMap::new();
    for (i, &b) in base.iter().enumerate() {
        sig_idx.insert(b, i);
    }

    // Deduplicate nonzero targets
    let mut rem_targets: Vec<u16> = Vec::new();
    let mut seen_t: HashSet<u16> = HashSet::new();
    for &t in targets {
        let t16 = t as u16;
        if t16 != 0 && !sig_idx.contains_key(&t16) && seen_t.insert(t16) {
            rem_targets.push(t16);
        }
    }

    // Track distances of remaining targets
    let mut tdist: Vec<u8> = rem_targets.iter().map(|&t| dist[t as usize]).collect();

    while !rem_targets.is_empty() {
        // Easy case: any remaining target is at distance 1 (sum of 2 base signals)
        if let Some(pos) = tdist.iter().position(|&d| d == 1) {
            let t = rem_targets[pos];
            // Find pair (i, j) with base[i] ^ base[j] == t
            let mut found = None;
            for i in 0..base.len() {
                let need = t ^ base[i];
                if let Some(&j) = sig_idx.get(&need) {
                    if i != j {
                        found = Some((i, j));
                        break;
                    }
                }
            }
            let (i, j) = found.expect("distance 1 target must be a pair sum");
            let new_idx = base.len();
            base.push(t);
            gates.push((i, j));
            sig_idx.insert(t, new_idx);
            update_dist_inplace(&mut dist, t as usize);
            rem_targets.swap_remove(pos);
            tdist.swap_remove(pos);
            for k in 0..rem_targets.len() {
                let nd = dist[rem_targets[k] as usize];
                tdist[k] = nd;
            }
            continue;
        }

        // General BP step: evaluate candidate pair sums s = base[i] ^ base[j]
        let cur_sum: usize = tdist.iter().map(|&d| d as usize).sum();
        let mut best_sum = usize::MAX;
        let mut best_sq = 0usize;
        let mut best_pair = (0usize, 1usize, 0u16);
        let mut candidates: Vec<(usize, usize, usize, u16)> = Vec::new();
        let use_rand = cfg.slack > 0 && cfg.prob > 0.0 && rng.gen::<f64>() < cfg.prob;
        let mut seen_cand: HashSet<u16> = HashSet::with_capacity(base.len() * 4);

        for i in 0..base.len() {
            for j in (i + 1)..base.len() {
                let s = base[i] ^ base[j];
                if s == 0 || sig_idx.contains_key(&s) || !seen_cand.insert(s) {
                    continue;
                }
                let mut nsum = 0usize;
                let mut nsq = 0usize;
                let su = s as usize;
                for k in 0..rem_targets.len() {
                    let old_d = tdist[k];
                    let alt_d = dist[(rem_targets[k] as usize) ^ su].saturating_add(1);
                    let nd = if alt_d < old_d { alt_d } else { old_d } as usize;
                    nsum += nd;
                    nsq += nd * nd;
                }
                if nsum >= cur_sum {
                    continue;
                }
                if use_rand {
                    if nsum <= best_sum.saturating_add(cfg.slack as usize) {
                        candidates.push((nsum, i, j, s));
                    }
                    if nsum < best_sum {
                        best_sum = nsum;
                        best_pair = (i, j, s);
                    }
                } else if nsum < best_sum || (nsum == best_sum && nsq > best_sq) {
                    best_sum = nsum;
                    best_sq = nsq;
                    best_pair = (i, j, s);
                }
            }
        }

        let (i, j, s) = if use_rand && !candidates.is_empty() {
            let cutoff = best_sum + cfg.slack as usize;
            let good: Vec<_> = candidates.into_iter().filter(|c| c.0 <= cutoff).collect();
            let pick = &good[rng.gen_range(0..good.len())];
            (pick.1, pick.2, pick.3)
        } else if best_sum < usize::MAX {
            best_pair
        } else {
            // Fallback: halve a highest-distance target by picking any two of its base bits.
            let pos = tdist.iter().enumerate().max_by_key(|&(_, &d)| d).unwrap().0;
            let t = rem_targets[pos];
            let mut bits = Vec::new();
            for b in 0..n_in {
                if (t >> b) & 1 == 1 {
                    bits.push(b);
                }
            }
            let s = base[bits[0]] ^ base[bits[1]];
            (bits[0], bits[1], s)
        };

        let new_idx = base.len();
        base.push(s);
        gates.push((i, j));
        sig_idx.insert(s, new_idx);
        update_dist_inplace(&mut dist, s as usize);
        let mut k = 0;
        while k < rem_targets.len() {
            if rem_targets[k] == s {
                rem_targets.swap_remove(k);
                tdist.swap_remove(k);
            } else {
                tdist[k] = dist[rem_targets[k] as usize];
                k += 1;
            }
        }
    }

    let outputs = targets
        .iter()
        .map(|&t| if t == 0 { None } else { Some(sig_idx[&(t as u16)]) })
        .collect();
    F2Circuit { n_in, gates, outputs }.prune()
}

pub(crate) fn bp_optimize_f2(n_in: usize, targets: &[u64], cfg: &BpConfig) -> F2Circuit {
    let threads = cfg.threads.max(1).min(cfg.runs.max(1));
    let runs = cfg.runs.max(1);
    let next = AtomicUsize::new(0);
    let results: Vec<F2Circuit> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let next = &next;
            handles.push(scope.spawn(move || {
                let mut best: Option<F2Circuit> = None;
                loop {
                    let id = next.fetch_add(1, Ordering::Relaxed);
                    if id >= runs {
                        break;
                    }
                    let mut rng = StdRng::seed_from_u64(
                        cfg.seed.wrapping_add((id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(tid as u64),
                    );
                    let run_cfg = if id == 0 {
                        BpConfig { runs: 1, slack: 0, prob: 0.0, seed: 0, threads: 1 }
                    } else {
                        BpConfig { runs: 1, slack: cfg.slack, prob: cfg.prob, seed: 0, threads: 1 }
                    };
                    let c = bp_once_f2(n_in, targets, &run_cfg, &mut rng);
                    if best.as_ref().map_or(true, |b| c.gate_count() < b.gate_count()) {
                        best = Some(c);
                    }
                }
                best
            }));
        }
        handles.into_iter().filter_map(|h| h.join().unwrap()).collect()
    });
    results.into_iter().min_by_key(F2Circuit::gate_count).unwrap()
}

/// Fast greedy-intersection XOR-SLP optimizer for arbitrary n_in <= 64 (used for rectangular d > 16).
pub(crate) fn greedy_xor_f2(n_in: usize, targets: &[u64], runs: usize, seed: u64) -> F2Circuit {
    let mut best: Option<F2Circuit> = None;
    for run in 0..runs.max(1) {
        let mut rng = StdRng::seed_from_u64(seed.wrapping_add((run as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)));
        let mut gates: Vec<(usize, usize)> = Vec::new();
        // Current active signal representation for each unique target.
        // Maintain list of unique nonzero targets not yet solved (popcount > 1).
        let mut uniq: Vec<u64> = Vec::new();
        let mut uniq_map: HashMap<u64, usize> = HashMap::new();
        for &t in targets {
            if t != 0 && !uniq_map.contains_key(&t) {
                let id = uniq.len();
                uniq_map.insert(t, id);
                uniq.push(t);
            }
        }
        // Represent each target as a bitmask over currently available signals (initially 0..n_in).
        let mut cur: Vec<u128> = uniq.iter().map(|&t| t as u128).collect();
        let mut sig_val: Vec<u64> = (0..n_in).map(|i| 1u64 << i).collect();
        let mut sig_map: HashMap<u64, usize> = HashMap::new();
        for (i, &v) in sig_val.iter().enumerate() {
            sig_map.insert(v, i);
        }
        let mut n_sig = n_in;

        while cur.iter().any(|&m| m.count_ones() > 1) {
            if n_sig >= 128 {
                break;
            }
            // Count occurrences of every pair (a, b) of signals inside target expressions.
            let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
            for &m in &cur {
                if m.count_ones() <= 1 {
                    continue;
                }
                let mut bits = Vec::new();
                let mut tmp = m;
                while tmp != 0 {
                    let b = tmp.trailing_zeros() as usize;
                    bits.push(b);
                    tmp &= tmp - 1;
                }
                for i in 0..bits.len() {
                    for j in (i + 1)..bits.len() {
                        *counts.entry((bits[i], bits[j])).or_insert(0) += 1;
                    }
                }
            }
            let max_c = counts.values().copied().max().unwrap_or(1);
            let top: Vec<(usize, usize)> = counts
                .into_iter()
                .filter(|&(_, c)| c == max_c || (run > 0 && c + 1 >= max_c && max_c > 2))
                .map(|(p, _)| p)
                .collect();
            let (a, b) = if run == 0 {
                top[0]
            } else {
                top[rng.gen_range(0..top.len())]
            };
            let new_bit = 1u128 << n_sig;
            let new_val = sig_val[a] ^ sig_val[b];
            gates.push((a, b));
            sig_val.push(new_val);
            sig_map.entry(new_val).or_insert(n_sig);
            let pair_mask = (1u128 << a) | (1u128 << b);
            for m in &mut cur {
                if (*m & pair_mask) == pair_mask {
                    *m = (*m ^ pair_mask) | new_bit;
                }
            }
            n_sig += 1;
        }
        // Fallback if n_sig hit 128 (finish remaining targets directly using raw input bits)
        for (idx, &t) in uniq.iter().enumerate() {
            if cur[idx].count_ones() > 1 {
                let mut rem = t;
                let first = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let mut acc = first;
                while rem != 0 {
                    let b = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let val = sig_val[acc] ^ sig_val[b];
                    if let Some(&existing) = sig_map.get(&val) {
                        acc = existing;
                    } else {
                        let new_id = sig_val.len();
                        gates.push((acc, b));
                        sig_val.push(val);
                        sig_map.insert(val, new_id);
                        acc = new_id;
                    }
                }
                cur[idx] = 1u128 << acc.min(127);
                if acc >= 128 {
                    // Use exact index map directly via a side table
                    let _ = acc;
                }
            }
        }
        let mut final_sig_map: HashMap<u64, usize> = HashMap::new();
        for (i, &v) in sig_val.iter().enumerate() {
            final_sig_map.entry(v).or_insert(i);
        }
        let outputs: Vec<Option<usize>> = targets
            .iter()
            .map(|&t| if t == 0 { None } else { final_sig_map.get(&t).copied() })
            .collect();
        if outputs.iter().zip(targets).all(|(o, &t)| t == 0 || o.is_some()) {
            let circ = F2Circuit { n_in, gates, outputs }.prune();
            if best.as_ref().map_or(true, |b| circ.gate_count() < b.gate_count()) {
                best = Some(circ);
            }
        }
    }
    best.expect("greedy_xor_f2 must produce a valid circuit")
}

// --- GF(2) linear algebra helpers (16x16) ---

fn invert_f2_16(rows: &[u16; 16]) -> Option<[u16; 16]> {
    let mut a = *rows;
    let mut inv = [0u16; 16];
    for i in 0..16 {
        inv[i] = 1u16 << i;
    }
    for col in 0..16 {
        let piv = (col..16).find(|&r| (a[r] >> col) & 1 == 1)?;
        if piv != col {
            a.swap(piv, col);
            inv.swap(piv, col);
        }
        let ar = a[col];
        let ir = inv[col];
        for r in 0..16 {
            if r != col && (a[r] >> col) & 1 == 1 {
                a[r] ^= ar;
                inv[r] ^= ir;
            }
        }
    }
    Some(inv)
}

fn matmul_f2_m16(m_rows: &[u16], b_inv: &[u16; 16]) -> Vec<u16> {
    m_rows
        .iter()
        .map(|&r| {
            let mut out = 0u16;
            let mut x = r;
            while x != 0 {
                let c = x.trailing_zeros() as usize;
                out ^= b_inv[c];
                x &= x - 1;
            }
            out
        })
        .collect()
}

fn transpose_f2_16(rows: &[u16; 16]) -> [u16; 16] {
    let mut out = [0u16; 16];
    for (r, &m) in rows.iter().enumerate() {
        for c in 0..16 {
            if (m >> c) & 1 == 1 {
                out[c] |= 1u16 << r;
            }
        }
    }
    out
}

/// Apply elementary 1-row basis swap: row `r_idx` (must have bit `slot` == 1) replaces basis slot `slot`.
fn basis_swap_weight(m_alt: &[u16], slot: usize, r_idx: usize) -> usize {
    let mask = m_alt[r_idx] ^ (1u16 << slot);
    let mut w = 0usize;
    for (idx, &v) in m_alt.iter().enumerate() {
        let nv = if idx == r_idx {
            1u16 << slot
        } else if (v >> slot) & 1 == 1 {
            v ^ mask
        } else {
            v
        };
        let pop = nv.count_ones() as usize;
        if pop > 1 {
            w += pop;
        }
    }
    w
}

fn apply_basis_swap(m_alt: &mut [u16], basis_rows: &mut [usize; 16], slot: usize, r_idx: usize) {
    let mask = m_alt[r_idx] ^ (1u16 << slot);
    for (idx, v) in m_alt.iter_mut().enumerate() {
        if idx == r_idx {
            *v = 1u16 << slot;
        } else if (*v >> slot) & 1 == 1 {
            *v ^= mask;
        }
    }
    basis_rows[slot] = r_idx;
}

pub(crate) fn write_atomic_text(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", telemetry::id()));
    let mut f = fs::OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let res = (|| -> Result<()> {
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

pub(crate) fn write_atomic_sms(mat: &SmsMatrix, path: &Path) -> Result<()> {
    let mut out = format!("{} {} {}\n", mat.rows, mat.cols, mat.kind);
    for r in 0..mat.rows {
        for c in 0..mat.cols {
            let v = mat.at(r, c);
            if !v.is_zero() {
                out.push_str(&format!("{} {} {}\n", r + 1, c + 1, fmt_rat(v)));
            }
        }
    }
    out.push_str("0 0 0\n");
    write_atomic_text(path, &out)
}

fn stop_requested() -> bool {
    Path::new(".a2/stop").exists()
}

fn register_a2_mv_experiment(experiment_id: &str) -> Result<()> {
    if let Ok(run_id) = std::env::var("A2_RUN_ID") {
        if !run_id.trim().is_empty() {
            let p = Path::new(".a2/mv-experiment");
            write_atomic_text(p, &format!("{} {experiment_id}\n", run_id.trim()))?;
        }
    }
    Ok(())
}

fn cob_f2_definition(experiment_id: &str, title: &str, d: usize, rank: usize, floor_core: usize, source: &str) -> Value {
    let num = |id: &str, label: &str, unit: &str, nullable: bool, precision: u64| {
        json!({"id": id, "type": "number", "label": label, "unit": unit, "nullable": nullable, "precision": precision})
    };
    let int_dim = |id: &str, label: &str, min: u64| {
        json!({"id": id, "type": "integer", "domain": "discrete", "min": min, "quantization": 1, "label": label})
    };
    let mut def = json!({
        "protocol_version": 1,
        "experiment_id": experiment_id,
        "version": 1,
        "title": title,
        "description": format!("Alternative-basis F2 CoB search (d={d}, rank={rank}, distinct-row floor={floor_core}) on {source}. Verified exact Brent + all 6 SLPs at every checkpoint."),
        "datasets": [
            {
                "id": "cob-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 1),
                    int_dim("best_core", "Best core XORs", 0),
                    num("best_c", "Leading constant C", "", false, 6),
                    int_dim("best_l", "L core XORs", 0),
                    int_dim("best_r", "R core XORs", 0),
                    int_dim("best_p", "P core XORs", 0),
                    int_dim("best_cob", "CoB XORs", 0),
                    int_dim("best_one_shot", "One-shot n=4 XORs", 0),
                    int_dim("bases_evaluated", "Bases evaluated", 0),
                    num("bases_per_s", "Bases/s", "bases/s", true, 1)
                ]
            },
            {
                "id": "cob-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    int_dim("best_core", "Best core XORs", 0),
                    int_dim("floor_core", "Exact distinct-row floor", 0),
                    int_dim("gap_to_floor", "Gap to floor", 0),
                    num("best_c", "Leading constant C", "", false, 6),
                    {"id": "best_c_exact", "type": "string", "label": "Exact C"},
                    int_dim("best_l", "L core XORs", 0),
                    int_dim("best_r", "R core XORs", 0),
                    int_dim("best_p", "P core XORs", 0),
                    int_dim("best_cob", "CoB XORs", 0),
                    int_dim("best_one_shot", "One-shot n=4 XORs", 0),
                    int_dim("bases_evaluated", "Bases evaluated", 0),
                    num("bases_per_s", "Bases/s", "bases/s", true, 1),
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "cob-legs-v1",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "leg", "type": "string", "domain": "categorical", "label": "Leg"},
                    int_dim("core_ops", "Core XORs", 0),
                    int_dim("floor_ops", "Floor XORs", 0),
                    int_dim("gap_ops", "Slack vs floor", 0),
                    int_dim("cob_ops", "CoB XORs", 0)
                ]
            }
        ],
        "widgets": [
            {"id": "kpi-summary", "title": "Current verified best", "kind": "table", "datasets": ["cob-kpis-v1"]},
            {"id": "leg-breakdown", "title": "Per-leg core vs floor & CoB", "kind": "table", "datasets": ["cob-legs-v1"]},
            {
                "id": "core-progress",
                "title": "Best verified core XORs",
                "kind": "chart",
                "datasets": ["cob-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": {"type": "value", "scale": true, "minInterval": 1, "name": "XORs"},
                    "series": [{
                        "name": "Best core XORs",
                        "type": "line",
                        "step": "end",
                        "showSymbol": true,
                        "encode": {"x": "elapsed_s", "y": "best_core"},
                        "markLine": {"silent": true, "symbol": "none", "data": [{"yAxis": floor_core, "name": "Floor"}]}
                    }]
                }
            },
            {
                "id": "c-progress",
                "title": "Leading constant C (and rate)",
                "kind": "chart",
                "datasets": ["cob-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "name": "C"},
                        {"type": "value", "position": "right", "min": 0, "name": "bases/s"}
                    ],
                    "series": [
                        {"name": "Leading constant C", "type": "line", "step": "end", "showSymbol": true, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "best_c"}},
                        {"name": "Bases/s", "type": "line", "showSymbol": false, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "bases_per_s"}}
                    ]
                }
            }
        ],
        "layout": [
            {
                "title": format!("4x4:{rank} F2 CoB (d={d})"),
                "panels": [
                    {"title": "Current verified best", "columns": 1, "widgets": ["kpi-summary"]},
                    {"title": "Per-leg breakdown", "columns": 1, "widgets": ["leg-breakdown"]},
                    {"title": "Convergence", "columns": 2, "widgets": ["core-progress", "c-progress"]}
                ]
            }
        ]
    });
    if let Ok(sess) = std::env::var("A2_SESSION") {
        if mv_protocol::valid_id(&sess) {
            def["session"] = json!({
                "id": sess,
                "title": title,
                "group_id": "cob-f2",
                "group_title": "4x4 F2 CoB"
            });
        }
    }
    def
}

fn naive_excess_u16(m_alt: &[u16]) -> usize {
    let mut s = 0usize;
    for &v in m_alt {
        let p = v.count_ones() as usize;
        if p > 1 {
            s += p - 1;
        }
    }
    s
}

#[derive(Clone)]
struct SqLegBest {
    gates: usize,
    cob_w: usize,
    m_alt: Vec<u16>,
    b_mat: [u16; 16],
    alt_circ: F2Circuit,
}

#[derive(Clone)]
struct RectLegBest {
    gates: usize,
    resid_excess: usize,
    cob_w: usize,
    m_alt: Vec<u64>,
    cob_rows: Vec<u16>,
    alt_circ: F2Circuit,
}

fn random_invertible_basis(m_rows: &[u16], rng: &mut StdRng) -> ([usize; 16], [u16; 16], [u16; 16]) {
    let r = m_rows.len();
    let mut perm: Vec<usize> = (0..r).collect();
    for i in (1..r).rev() {
        let j = rng.gen_range(0..=i);
        perm.swap(i, j);
    }
    let mut basis_rows = [0usize; 16];
    let mut basis_mat = [0u16; 16];
    let mut rank = 0usize;
    let mut piv_rows = [0u16; 16];
    for &idx in &perm {
        let mut v = m_rows[idx];
        for p in 0..rank {
            let lsb = piv_rows[p].trailing_zeros();
            if (v >> lsb) & 1 == 1 {
                v ^= piv_rows[p];
            }
        }
        if v != 0 {
            piv_rows[rank] = v;
            basis_mat[rank] = m_rows[idx];
            basis_rows[rank] = idx;
            rank += 1;
            if rank == 16 {
                break;
            }
        }
    }
    assert_eq!(rank, 16, "matrix must have full rank 16");
    let b_inv = invert_f2_16(&basis_mat).expect("basis must be invertible");
    (basis_rows, basis_mat, b_inv)
}

/// Run one parallel chunk of square d=16 basis exploration for a single leg.
fn search_sq_chunk(
    m_rows: &[u16],
    batch_restarts: usize,
    swaps: usize,
    threads: usize,
    seed: u64,
    current_best_gates: usize,
) -> (Option<SqLegBest>, usize) {
    let r = m_rows.len();
    let threads = threads.max(1).min(batch_restarts.max(1));
    let next = AtomicUsize::new(0);
    let results: Vec<(Option<SqLegBest>, usize)> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let next = &next;
            handles.push(scope.spawn(move || {
                let mut evaluated = 0usize;
                let mut local_top: Vec<(usize, [usize; 16], Vec<u16>)> = Vec::new();
                loop {
                    let id = next.fetch_add(1, Ordering::Relaxed);
                    if id >= batch_restarts {
                        break;
                    }
                    let mut rng = StdRng::seed_from_u64(
                        seed.wrapping_add((id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(tid as u64),
                    );
                    let (mut basis_rows, _, b_inv) = random_invertible_basis(m_rows, &mut rng);
                    let mut m_alt = matmul_f2_m16(m_rows, &b_inv);
                    let mut cur_w = naive_excess_u16(&m_alt);
                    let mut stagnant = 0usize;
                    for _ in 0..swaps {
                        let slot = rng.gen_range(0..16);
                        let mut best_r = None;
                        let mut best_w = cur_w;
                        for cand in 0..r {
                            if basis_rows.contains(&cand) || (m_alt[cand] >> slot) & 1 == 0 {
                                continue;
                            }
                            let nw = basis_swap_weight(&m_alt, slot, cand);
                            if nw < best_w || (nw == best_w && rng.gen_bool(0.05)) {
                                best_w = nw;
                                best_r = Some(cand);
                            }
                        }
                        if let Some(cand) = best_r {
                            let improved = best_w < cur_w;
                            apply_basis_swap(&mut m_alt, &mut basis_rows, slot, cand);
                            cur_w = best_w;
                            if improved {
                                stagnant = 0;
                            } else {
                                stagnant += 1;
                            }
                        } else {
                            stagnant += 1;
                        }
                        if stagnant > 80 {
                            break;
                        }
                    }
                    evaluated += 1;
                    // Track up to 3 best distinct-weight candidates per worker
                    if local_top.len() < 3 || cur_w < local_top.last().unwrap().0 {
                        local_top.push((cur_w, basis_rows, m_alt));
                        local_top.sort_by_key(|x| x.0);
                        local_top.truncate(3);
                    }
                }
                // Score each local winner with actual randomized Boyar-Peralta!
                let mut best: Option<SqLegBest> = None;
                let mut rng = StdRng::seed_from_u64(seed ^ 0xBEEF_CAFE ^ (tid as u64));
                let bp_cfg = BpConfig { runs: 1, slack: 1, prob: 0.4, seed: 0, threads: 1 };
                for (_, basis_rows, m_alt) in local_top {
                    let targets_u64: Vec<u64> = m_alt.iter().map(|&x| x as u64).collect();
                    // 1 deterministic + 2 randomized BP trials per candidate basis
                    let mut best_c = bp_once_f2(16, &targets_u64, &BpConfig { runs: 1, slack: 0, prob: 0.0, seed: 0, threads: 1 }, &mut rng);
                    for _ in 0..2 {
                        let c = bp_once_f2(16, &targets_u64, &bp_cfg, &mut rng);
                        if c.gate_count() < best_c.gate_count() {
                            best_c = c;
                        }
                    }
                    let mut b_mat = [0u16; 16];
                    for (i, &ri) in basis_rows.iter().enumerate() {
                        b_mat[i] = m_rows[ri];
                    }
                    let cob_w: usize = b_mat.iter().map(|&x| x.count_ones() as usize).sum();
                    let g = best_c.gate_count();
                    if g <= current_best_gates.saturating_add(2)
                        && best.as_ref().map_or(true, |b| (g, cob_w) < (b.gates, b.cob_w))
                    {
                        best = Some(SqLegBest { gates: g, cob_w, m_alt, b_mat, alt_circ: best_c });
                    }
                }
                (best, evaluated)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut total_eval = 0usize;
    let mut best: Option<SqLegBest> = None;
    for (b, e) in results {
        total_eval += e;
        if let Some(cand) = b {
            if best.as_ref().map_or(true, |cur| (cand.gates, cand.cob_w) < (cur.gates, cur.cob_w)) {
                best = Some(cand);
            }
        }
    }
    (best, total_eval)
}

fn eval_rect_basis(
    m_rows: &[u16],
    base_alt: &[u16],
    b_rows: &[usize; 16],
    extras: &[usize],
) -> (usize, Vec<u64>, Vec<u16>) {
    let r = m_rows.len();
    let extra_k = extras.len();
    let d = 16 + extra_k;
    let extra_vecs: Vec<u16> = extras.iter().map(|&i| base_alt[i]).collect();

    let mut cob_rows = Vec::with_capacity(d);
    let mut row_to_slot = vec![usize::MAX; r];
    for (slot, &ri) in b_rows.iter().enumerate() {
        cob_rows.push(m_rows[ri]);
        row_to_slot[ri] = slot;
    }
    for (j, &ri) in extras.iter().enumerate() {
        cob_rows.push(m_rows[ri]);
        row_to_slot[ri] = 16 + j;
    }

    let exact_span = extra_k <= 10;
    let mut span: Vec<(u16, u16)> = Vec::new();
    if exact_span {
        let n_sub = 1usize << extra_k;
        span.reserve(n_sub);
        span.push((0, 0));
        for mask in 1..n_sub {
            let lsb = mask.trailing_zeros() as usize;
            let prev = span[mask ^ (1 << lsb)];
            span.push((prev.0 ^ extra_vecs[lsb], mask as u16));
        }
    }

    let mut m_alt = vec![0u64; r];
    let mut resid_excess = 0usize;
    for i in 0..r {
        if row_to_slot[i] != usize::MAX {
            m_alt[i] = 1u64 << row_to_slot[i];
            continue;
        }
        let target = base_alt[i];
        let (mask, w) = if exact_span {
            let mut best_w = usize::MAX;
            let mut best_mask = 0u64;
            for &(sv, emask) in &span {
                let rem = target ^ sv;
                let w = rem.count_ones() as usize + emask.count_ones() as usize;
                if w < best_w {
                    best_w = w;
                    best_mask = (rem as u64) | ((emask as u64) << 16);
                }
            }
            (best_mask, best_w)
        } else {
            let mut rem = target;
            let mut emask = 0u64;
            // Two-pass reduction: 1-vector flips, then 2-vector flips if stuck above weight 2.
            loop {
                let cur = rem.count_ones() as usize + emask.count_ones() as usize;
                if cur <= 2 {
                    break;
                }
                let mut best_j = None;
                let mut best_nw = cur;
                for j in 0..extra_k {
                    let nrem = rem ^ extra_vecs[j];
                    let nemask = emask ^ (1u64 << j);
                    let nw = nrem.count_ones() as usize + nemask.count_ones() as usize;
                    if nw < best_nw {
                        best_nw = nw;
                        best_j = Some(j);
                    }
                }
                if let Some(j) = best_j {
                    rem ^= extra_vecs[j];
                    emask ^= 1u64 << j;
                    continue;
                }
                // Try 2-vector flips when no single flip improves.
                let mut best_pair = None;
                for j1 in 0..extra_k {
                    let r1 = rem ^ extra_vecs[j1];
                    let e1 = emask ^ (1u64 << j1);
                    for j2 in (j1 + 1)..extra_k {
                        let nrem = r1 ^ extra_vecs[j2];
                        let nemask = e1 ^ (1u64 << j2);
                        let nw = nrem.count_ones() as usize + nemask.count_ones() as usize;
                        if nw < best_nw {
                            best_nw = nw;
                            best_pair = Some((j1, j2));
                        }
                    }
                }
                if let Some((j1, j2)) = best_pair {
                    rem ^= extra_vecs[j1] ^ extra_vecs[j2];
                    emask ^= (1u64 << j1) | (1u64 << j2);
                } else {
                    break;
                }
            }
            let mask = (rem as u64) | (emask << 16);
            (mask, mask.count_ones() as usize)
        };
        m_alt[i] = mask;
        if w > 1 {
            resid_excess += w - 1;
        }
    }
    (resid_excess, m_alt, cob_rows)
}

/// Run one parallel chunk of rectangular d-dimensional (17..=32) basis search with local extra-row swaps.
fn search_rect_chunk(
    m_rows: &[u16],
    d: usize,
    batch_restarts: usize,
    swaps: usize,
    threads: usize,
    seed: u64,
    current_best_gates: usize,
) -> (Option<RectLegBest>, usize) {
    let r = m_rows.len();
    let extra_k = d - 16;
    let threads = threads.max(1).min(batch_restarts.max(1));
    let next = AtomicUsize::new(0);

    let results: Vec<(Option<RectLegBest>, usize)> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let next = &next;
            handles.push(scope.spawn(move || {
                let mut evaluated = 0usize;
                let mut best: Option<RectLegBest> = None;
                let mut best_excess = usize::MAX;
                let mut best_state: Option<(Vec<u64>, Vec<u16>, usize)> = None;
                loop {
                    let id = next.fetch_add(1, Ordering::Relaxed);
                    if id >= batch_restarts {
                        break;
                    }
                    let mut rng = StdRng::seed_from_u64(
                        seed.wrapping_add((id as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)).wrapping_add(tid as u64),
                    );
                    let (b_rows, _, b_inv) = random_invertible_basis(m_rows, &mut rng);
                    let base_alt = matmul_f2_m16(m_rows, &b_inv);
                    let mut chosen = vec![false; r];
                    for &ri in &b_rows {
                        chosen[ri] = true;
                    }
                    let mut remaining: Vec<usize> = (0..r).filter(|&i| !chosen[i]).collect();
                    remaining.sort_by_key(|&i| std::cmp::Reverse(base_alt[i].count_ones()));
                    let mut extras: Vec<usize> = Vec::with_capacity(extra_k);
                    for _ in 0..extra_k {
                        let pool = remaining.len().min(extra_k + 10);
                        let pick = rng.gen_range(0..pool);
                        let ri = remaining.remove(pick);
                        chosen[ri] = true;
                        extras.push(ri);
                    }
                    let (mut cur_ex, mut cur_alt, mut cur_cob) = eval_rect_basis(m_rows, &base_alt, &b_rows, &extras);
                    // Local 1-row swap improvement on the extra_k rows.
                    let max_swaps = swaps.min(64);
                    for _ in 0..max_swaps {
                        if cur_ex == r - d || remaining.is_empty() {
                            break;
                        }
                        let ei = rng.gen_range(0..extra_k);
                        let rj = rng.gen_range(0..remaining.len());
                        let old_e = extras[ei];
                        let new_e = remaining[rj];
                        extras[ei] = new_e;
                        let (nex, nalt, ncob) = eval_rect_basis(m_rows, &base_alt, &b_rows, &extras);
                        if nex < cur_ex || (nex == cur_ex && rng.gen_bool(0.05)) {
                            remaining[rj] = old_e;
                            cur_ex = nex;
                            cur_alt = nalt;
                            cur_cob = ncob;
                        } else {
                            extras[ei] = old_e;
                        }
                    }
                    evaluated += 1;
                    if cur_ex < best_excess {
                        best_excess = cur_ex;
                        best_state = Some((cur_alt, cur_cob, cur_ex));
                    }
                }
                if let Some((m_alt, cob_rows, resid_excess)) = best_state {
                    let circ = greedy_xor_f2(d, &m_alt, 16, seed ^ (tid as u64));
                    let cob_w: usize = cob_rows.iter().map(|&x| x.count_ones() as usize).sum();
                    let g = circ.gate_count();
                    if g <= current_best_gates.saturating_add(4) {
                        best = Some(RectLegBest { gates: g, resid_excess, cob_w, m_alt, cob_rows, alt_circ: circ });
                    }
                }
                (best, evaluated)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut total_eval = 0usize;
    let mut best: Option<RectLegBest> = None;
    for (b, e) in results {
        total_eval += e;
        if let Some(cand) = b {
            if best.as_ref().map_or(true, |cur| (cand.gates, cand.cob_w) < (cur.gates, cur.cob_w)) {
                best = Some(cand);
            }
        }
    }
    (best, total_eval)
}

#[derive(Clone, Debug)]
pub(crate) struct CobF2Config {
    pub(crate) prefix: PathBuf,
    pub(crate) d: usize,
    pub(crate) restarts: usize,
    pub(crate) swaps: usize,
    pub(crate) bp_runs: usize,
    pub(crate) threads: usize,
    pub(crate) seed: u64,
    pub(crate) time_budget_s: f64,
    pub(crate) telemetry_interval_s: f64,
    pub(crate) visualis_spool: Option<PathBuf>,
    pub(crate) no_telemetry: bool,
    pub(crate) experiment_id: Option<String>,
    pub(crate) out_prefix: Option<PathBuf>,
}

fn emit_cob_telemetry(
    pub_opt: &Option<Publisher>,
    status: &str,
    elapsed_s: f64,
    d: usize,
    rank: usize,
    l_core: usize,
    r_core: usize,
    p_core: usize,
    l_cob: usize,
    r_cob: usize,
    p_cob: usize,
    bases_evaluated: usize,
    c_num: u64,
    c_den: u64,
    c_val: f64,
) {
    let Some(publisher) = pub_opt.as_ref() else { return };
    let core_tot = l_core + r_core + p_core;
    let cob_tot = l_cob + r_cob + p_cob;
    let one_shot = core_tot + cob_tot;
    let floor_leg = rank - d;
    let floor_p = 2 * (rank - d);
    let floor_core = 4 * (rank - d);
    let bps = if elapsed_s > 0.0 { Some(bases_evaluated as f64 / elapsed_s) } else { None };
    let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
    let mut ds = Map::new();
    ds.insert("cob-progress-v1".into(), json!([{
        "time": telemetry::now(),
        "elapsed_s": elapsed_s,
        "best_core": core_tot,
        "best_c": c_val,
        "best_l": l_core,
        "best_r": r_core,
        "best_p": p_core,
        "best_cob": cob_tot,
        "best_one_shot": one_shot,
        "bases_evaluated": bases_evaluated,
        "bases_per_s": bps
    }]));
    ds.insert("cob-kpis-v1".into(), json!([{
        "best_core": core_tot,
        "floor_core": floor_core,
        "gap_to_floor": core_tot.saturating_sub(floor_core),
        "best_c": c_val,
        "best_c_exact": format!("{c_num}/{c_den}"),
        "best_l": l_core,
        "best_r": r_core,
        "best_p": p_core,
        "best_cob": cob_tot,
        "best_one_shot": one_shot,
        "bases_evaluated": bases_evaluated,
        "bases_per_s": bps,
        "a2_run_id": a2_run_id
    }]));
    ds.insert("cob-legs-v1".into(), json!([
        {"leg": "L", "core_ops": l_core, "floor_ops": floor_leg, "gap_ops": l_core.saturating_sub(floor_leg), "cob_ops": l_cob},
        {"leg": "R", "core_ops": r_core, "floor_ops": floor_leg, "gap_ops": r_core.saturating_sub(floor_leg), "cob_ops": r_cob},
        {"leg": "P", "core_ops": p_core, "floor_ops": floor_p, "gap_ops": p_core.saturating_sub(floor_p), "cob_ops": p_cob}
    ]));
    publisher.emit(ds, status);
}

#[allow(clippy::too_many_arguments)]
fn checkpoint_sq(
    out_prefix: Option<&Path>,
    rank: usize,
    lf16: &[u16],
    rf16: &[u16],
    ptf16: &[u16],
    bl: &SqLegBest,
    br: &SqLegBest,
    bp: &SqLegBest,
    bp_runs: usize,
    threads: usize,
    seed: u64,
    elapsed_s: f64,
    bases_evaluated: usize,
) -> Result<(usize, usize, usize, usize, usize, usize, u64, u64, f64)> {
    let recom_l = matmul_f2_16_rect(&bl.m_alt, &bl.b_mat);
    let recom_r = matmul_f2_16_rect(&br.m_alt, &br.b_mat);
    let recom_pt = matmul_f2_16_rect(&bp.m_alt, &bp.b_mat);
    if recom_l != lf16 || recom_r != rf16 || recom_pt != ptf16 {
        bail!("CoB factorization mismatch");
    }
    let bp_cfg = BpConfig { runs: bp_runs.max(16), slack: 1, prob: 0.5, seed, threads };
    let cob_l_u64: Vec<u64> = bl.b_mat.iter().map(|&x| x as u64).collect();
    let cob_r_u64: Vec<u64> = br.b_mat.iter().map(|&x| x as u64).collect();
    let cob_p = transpose_f2_16(&bp.b_mat);
    let cob_p_u64: Vec<u64> = cob_p.iter().map(|&x| x as u64).collect();
    let cl_cob = bp_optimize_f2(16, &cob_l_u64, &bp_cfg);
    let cr_cob = bp_optimize_f2(16, &cob_r_u64, &bp_cfg);
    let cp_cob = bp_optimize_f2(16, &cob_p_u64, &bp_cfg);

    let mut alt_p_rows = vec![0u64; 16];
    for (t, &mask) in bp.m_alt.iter().enumerate() {
        for c in 0..16 {
            if (mask >> c) & 1 == 1 {
                alt_p_rows[c] |= 1u64 << t;
            }
        }
    }
    let slp_alt_l = bl.alt_circ.to_slp_string();
    let slp_alt_r = br.alt_circ.to_slp_string();
    let slp_alt_p = bp.alt_circ.transpose_to_slp();
    let slp_cob_l = cl_cob.to_slp_string();
    let slp_cob_r = cr_cob.to_slp_string();
    let slp_cob_p = cp_cob.to_slp_string();
    let alt_l_u64: Vec<u64> = bl.m_alt.iter().map(|&x| x as u64).collect();
    let alt_r_u64: Vec<u64> = br.m_alt.iter().map(|&x| x as u64).collect();

    let st_al = verify_slp_text_f2(&slp_alt_l, 16, &alt_l_u64)?;
    let st_ar = verify_slp_text_f2(&slp_alt_r, 16, &alt_r_u64)?;
    let st_ap = verify_slp_text_f2(&slp_alt_p, rank, &alt_p_rows)?;
    let st_cl = verify_slp_text_f2(&slp_cob_l, 16, &cob_l_u64)?;
    let st_cr = verify_slp_text_f2(&slp_cob_r, 16, &cob_r_u64)?;
    let st_cp = verify_slp_text_f2(&slp_cob_p, 16, &cob_p_u64)?;

    let core_tot = st_al.total() + st_ar.total() + st_ap.total();
    let cob_tot = st_cl.total() + st_cr.total() + st_cp.total();
    let (cn, cd, cf) = exact_c(&[(core_tot, rank - 16)]);

    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &alt_l_u64), Path::new(&format!("{base}-16ALT_L.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &alt_r_u64), Path::new(&format!("{base}-16ALT_R.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(rank, &alt_p_rows), Path::new(&format!("{base}-16ALT_P.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_l_u64), Path::new(&format!("{base}-16CoB_L.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_r_u64), Path::new(&format!("{base}-16CoB_R.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_p_u64), Path::new(&format!("{base}-16CoB_P.sms")))?;
        write_atomic_text(Path::new(&format!("{base}-16ALT_L.slp")), &slp_alt_l)?;
        write_atomic_text(Path::new(&format!("{base}-16ALT_R.slp")), &slp_alt_r)?;
        write_atomic_text(Path::new(&format!("{base}-16ALT_P.slp")), &slp_alt_p)?;
        write_atomic_text(Path::new(&format!("{base}-16CoB_L.slp")), &slp_cob_l)?;
        write_atomic_text(Path::new(&format!("{base}-16CoB_R.slp")), &slp_cob_r)?;
        write_atomic_text(Path::new(&format!("{base}-16CoB_P.slp")), &slp_cob_p)?;
        let summary = json!({
            "utc": telemetry::now(), "rank": rank, "d": 16,
            "core_L": st_al.total(), "core_R": st_ar.total(), "core_P": st_ap.total(), "core_Pt": bp.alt_circ.gate_count(),
            "core_total": core_tot, "c_exact": format!("{cn}/{cd}"), "c": cf,
            "cob_L": st_cl.total(), "cob_R": st_cr.total(), "cob_P": st_cp.total(), "cob_total": cob_tot,
            "one_shot_n4": core_tot + cob_tot, "elapsed_s": elapsed_s, "bases_evaluated": bases_evaluated
        });
        write_atomic_text(Path::new(&format!("{base}-16-best.json")), &(serde_json::to_string_pretty(&summary)? + "\n"))?;
    }
    Ok((st_al.total(), st_ar.total(), st_ap.total(), st_cl.total(), st_cr.total(), st_cp.total(), cn, cd, cf))
}

#[allow(clippy::too_many_arguments)]
fn checkpoint_rect(
    out_prefix: Option<&Path>,
    d: usize,
    rank: usize,
    lf16: &[u16],
    rf16: &[u16],
    ptf16: &[u16],
    bl: &RectLegBest,
    br: &RectLegBest,
    bp: &RectLegBest,
    bp_runs: usize,
    threads: usize,
    seed: u64,
    elapsed_s: f64,
    bases_evaluated: usize,
) -> Result<(usize, usize, usize, usize, usize, usize, u64, u64, f64)> {
    let recom_l = matmul_f2_rect_d(&bl.m_alt, &bl.cob_rows);
    let recom_r = matmul_f2_rect_d(&br.m_alt, &br.cob_rows);
    let recom_pt = matmul_f2_rect_d(&bp.m_alt, &bp.cob_rows);
    if recom_l != lf16 || recom_r != rf16 || recom_pt != ptf16 {
        bail!("rectangular CoB factorization mismatch");
    }
    let bp_cfg = BpConfig { runs: bp_runs.max(16), slack: 1, prob: 0.4, seed, threads };
    let cob_l_u64: Vec<u64> = bl.cob_rows.iter().map(|&x| x as u64).collect();
    let cob_r_u64: Vec<u64> = br.cob_rows.iter().map(|&x| x as u64).collect();
    let cob_pt_u64: Vec<u64> = bp.cob_rows.iter().map(|&x| x as u64).collect();
    let cl_cob = bp_optimize_f2(16, &cob_l_u64, &bp_cfg);
    let cr_cob = bp_optimize_f2(16, &cob_r_u64, &bp_cfg);
    let cpt_cob = bp_optimize_f2(16, &cob_pt_u64, &bp_cfg);

    let mut alt_p_rows = vec![0u64; d];
    for (t, &mask) in bp.m_alt.iter().enumerate() {
        for c in 0..d {
            if (mask >> c) & 1 == 1 {
                alt_p_rows[c] |= 1u64 << t;
            }
        }
    }
    let mut cob_p_rows = vec![0u64; 16];
    for (j, &mask) in bp.cob_rows.iter().enumerate() {
        for c in 0..16 {
            if (mask >> c) & 1 == 1 {
                cob_p_rows[c] |= 1u64 << j;
            }
        }
    }

    let slp_alt_l = bl.alt_circ.to_slp_string();
    let slp_alt_r = br.alt_circ.to_slp_string();
    let slp_alt_p = bp.alt_circ.transpose_to_slp();
    let slp_cob_l = cl_cob.to_slp_string();
    let slp_cob_r = cr_cob.to_slp_string();
    let slp_cob_p = cpt_cob.transpose_to_slp();

    let st_al = verify_slp_text_f2(&slp_alt_l, d, &bl.m_alt)?;
    let st_ar = verify_slp_text_f2(&slp_alt_r, d, &br.m_alt)?;
    let st_ap = verify_slp_text_f2(&slp_alt_p, rank, &alt_p_rows)?;
    let st_cl = verify_slp_text_f2(&slp_cob_l, 16, &cob_l_u64)?;
    let st_cr = verify_slp_text_f2(&slp_cob_r, 16, &cob_r_u64)?;
    let st_cp = verify_slp_text_f2(&slp_cob_p, d, &cob_p_rows)?;

    let core_tot = st_al.total() + st_ar.total() + st_ap.total();
    let cob_tot = st_cl.total() + st_cr.total() + st_cp.total();
    let (cn, cd, cf) = exact_c(&[
        (st_al.total(), rank - d),
        (st_ar.total(), rank - d),
        (st_ap.total(), rank - d),
    ]);

    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        write_atomic_sms(&SmsMatrix::from_f2_rows(d, &bl.m_alt), Path::new(&format!("{base}-{d}ALT_L.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(d, &br.m_alt), Path::new(&format!("{base}-{d}ALT_R.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(rank, &alt_p_rows), Path::new(&format!("{base}-{d}ALT_P.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_l_u64), Path::new(&format!("{base}-{d}CoB_L.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_r_u64), Path::new(&format!("{base}-{d}CoB_R.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(d, &cob_p_rows), Path::new(&format!("{base}-{d}CoB_P.sms")))?;
        write_atomic_text(Path::new(&format!("{base}-{d}ALT_L.slp")), &slp_alt_l)?;
        write_atomic_text(Path::new(&format!("{base}-{d}ALT_R.slp")), &slp_alt_r)?;
        write_atomic_text(Path::new(&format!("{base}-{d}ALT_P.slp")), &slp_alt_p)?;
        write_atomic_text(Path::new(&format!("{base}-{d}CoB_L.slp")), &slp_cob_l)?;
        write_atomic_text(Path::new(&format!("{base}-{d}CoB_R.slp")), &slp_cob_r)?;
        write_atomic_text(Path::new(&format!("{base}-{d}CoB_P.slp")), &slp_cob_p)?;
        let summary = json!({
            "utc": telemetry::now(), "rank": rank, "d": d,
            "core_L": st_al.total(), "core_R": st_ar.total(), "core_P": st_ap.total(), "core_Pt": bp.alt_circ.gate_count(),
            "core_total": core_tot, "c_exact": format!("{cn}/{cd}"), "c": cf,
            "cob_L": st_cl.total(), "cob_R": st_cr.total(), "cob_P": st_cp.total(), "cob_total": cob_tot,
            "one_shot_n4": core_tot + cob_tot, "elapsed_s": elapsed_s, "bases_evaluated": bases_evaluated
        });
        write_atomic_text(Path::new(&format!("{base}-{d}-best.json")), &(serde_json::to_string_pretty(&summary)? + "\n"))?;
    }
    Ok((st_al.total(), st_ar.total(), st_ap.total(), st_cl.total(), st_cr.total(), st_cp.total(), cn, cd, cf))
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn exact_c(items: &[(usize, usize)]) -> (u64, u64, f64) {
    // 1 + sum(num / den)
    let mut num = 1u64;
    let mut den = 1u64;
    for &(n, d) in items {
        let g = gcd_u64(den, d as u64);
        let new_den = den / g * (d as u64);
        let new_num = num * (d as u64 / g) + (n as u64) * (den / g);
        let g2 = gcd_u64(new_num, new_den);
        num = new_num / g2;
        den = new_den / g2;
    }
    (num, den, num as f64 / den as f64)
}

fn load_triple(prefix: &Path) -> Result<(SmsMatrix, SmsMatrix, SmsMatrix)> {
    let base = prefix.to_string_lossy();
    let l = SmsMatrix::from_file(Path::new(&format!("{base}_L.sms")))?;
    let r = SmsMatrix::from_file(Path::new(&format!("{base}_R.sms")))?;
    let p = SmsMatrix::from_file(Path::new(&format!("{base}_P.sms")))?;
    Ok((l, r, p))
}

fn dims_from_16(cols: usize) -> Result<(usize, usize, usize)> {
    match cols {
        4 => Ok((2, 2, 2)),
        9 => Ok((3, 3, 3)),
        16 => Ok((4, 4, 4)),
        _ => bail!("cannot infer (m,k,p) from cols={cols}; pass --dims"),
    }
}

pub(crate) fn cmd_slp_audit(prefix: &Path, ring: &str) -> Result<()> {
    let base = prefix.to_string_lossy();
    let (l, r, p) = load_triple(prefix)?;
    let (m, k, pp) = dims_from_16(l.cols)?;
    let rank = l.rows;
    let m_out = m * pp;
    match ring {
        "f2" => {
            let lf = l.to_f2_rows()?;
            let rf = r.to_f2_rows()?;
            let pf = p.to_f2_rows()?;
            let pt = p.transpose().to_f2_rows()?;
            let order = verify_brent_f2(&lf, &rf, &pf, m, k, pp)?;
            let (dl, cl) = SmsMatrix::row_stats_f2(&lf);
            let (dr, cr) = SmsMatrix::row_stats_f2(&rf);
            let (dp, cp) = SmsMatrix::row_stats_f2(&pt);
            let fl_l = dl - cl;
            let fl_r = dr - cr;
            let fl_p = (dp - cp) + (rank - m_out);
            let sq_floor = dl + dr + dp + rank - 4 * m_out;
            println!("AUDIT {base} ring=F2 dims=<{m},{k},{pp}:{rank}> c_order={order:?} BRENT=OK");
            println!("  L: {}x{} nnz={} distinct={dl} canon={cl} std_floor={fl_l}", l.rows, l.cols, l.nnz());
            println!("  R: {}x{} nnz={} distinct={dr} canon={cr} std_floor={fl_r}", r.rows, r.cols, r.nnz());
            println!("  P: {}x{} nnz={} distinct_Pt={dp} canon_Pt={cp} std_floor={fl_p}", p.rows, p.cols, p.nnz());
            println!("  floors: std_fixed={} sq_cob_d16={sq_floor}", fl_l + fl_r + fl_p);
            let mut total = 0usize;
            let mut have_all = true;
            for leg in ["L", "R", "P"] {
                let sp_buf = PathBuf::from(format!("{base}_{leg}.slp"));
                let sp = sp_buf.as_path();
                if sp.exists() {
                    let text = fs::read_to_string(sp)?;
                    let (n_in, target) = if leg == "L" {
                        (l.cols, lf.as_slice())
                    } else if leg == "R" {
                        (r.cols, rf.as_slice())
                    } else {
                        (p.cols, pf.as_slice())
                    };
                    let st = verify_slp_text_f2(&text, n_in, target)?;
                    println!("  SLP {leg}: total={} (add_sub={} scalings={} unary_neg={}) VERIFIED", st.total(), st.add_sub, st.scalings, st.unary_neg);
                    total += st.total();
                } else {
                    have_all = false;
                }
            }
            if have_all {
                let (cn, cd, cf) = exact_c(&[(total, rank - m_out)]);
                println!("  TOTAL={total} slack_vs_fixed=+{} C={cn}/{cd} ({cf:.6})", total.saturating_sub(fl_l + fl_r + fl_p));
            }
        }
        "q" => {
            let order = verify_brent_q(&l, &r, &p, m, k, pp)?;
            let (dl, cl) = l.row_stats_q();
            let (dr, cr) = r.row_stats_q();
            let (dp, cp) = p.transpose().row_stats_q();
            let fl_l = dl - cl;
            let fl_r = dr - cr;
            let fl_p = (dp - cp) + (rank - m_out);
            let sq_floor = dl + dr + dp + rank - 4 * m_out;
            println!("AUDIT {base} ring=Q dims=<{m},{k},{pp}:{rank}> c_order={order:?} BRENT=OK");
            println!("  L: {}x{} nnz={} distinct={dl} canon={cl} std_floor={fl_l}", l.rows, l.cols, l.nnz());
            println!("  R: {}x{} nnz={} distinct={dr} canon={cr} std_floor={fl_r}", r.rows, r.cols, r.nnz());
            println!("  P: {}x{} nnz={} distinct_Pt={dp} canon_Pt={cp} std_floor={fl_p}", p.rows, p.cols, p.nnz());
            println!("  floors: std_fixed={} sq_cob_d16={sq_floor}", fl_l + fl_r + fl_p);
            let mut total = 0usize;
            let mut total_add = 0usize;
            let mut total_sc = 0usize;
            let mut total_neg = 0usize;
            let mut have_all = true;
            for (leg, mat) in [("L", &l), ("R", &r), ("P", &p)] {
                let sp_buf = PathBuf::from(format!("{base}_{leg}.slp"));
                let sp = sp_buf.as_path();
                if sp.exists() {
                    let st = verify_slp_file_q(sp, mat)?;
                    println!("  SLP {leg}: total={} (add_sub={} scalings={} unary_neg={}) VERIFIED", st.total(), st.add_sub, st.scalings, st.unary_neg);
                    total += st.total();
                    total_add += st.add_sub;
                    total_sc += st.scalings;
                    total_neg += st.unary_neg;
                } else {
                    have_all = false;
                }
            }
            if have_all {
                let (cn, cd, cf) = exact_c(&[(total, rank - m_out)]);
                println!("  TOTAL={total} (add_sub={total_add} scalings={total_sc} unary_neg={total_neg}) slack_vs_fixed=+{} C={cn}/{cd} ({cf:.6})", total.saturating_sub(fl_l + fl_r + fl_p));
            }
        }
        _ => bail!("unsupported ring {ring:?}; use f2 or q"),
    }
    Ok(())
}

pub(crate) fn cmd_slp_bp_f2(
    prefix: &Path,
    out_prefix: Option<&Path>,
    runs: usize,
    slack: u8,
    prob: f64,
    seed: u64,
    threads: usize,
) -> Result<()> {
    let (l, r, p) = load_triple(prefix)?;
    let (m, k, pp) = dims_from_16(l.cols)?;
    let rank = l.rows;
    let m_out = m * pp;
    let lf = l.to_f2_rows()?;
    let rf = r.to_f2_rows()?;
    let pf = p.to_f2_rows()?;
    let ptf = p.transpose().to_f2_rows()?;
    verify_brent_f2(&lf, &rf, &pf, m, k, pp)?;

    let cfg = BpConfig { runs, slack, prob, seed, threads };
    let cl = bp_optimize_f2(l.cols, &lf, &cfg);
    let cr = bp_optimize_f2(r.cols, &rf, &cfg);
    let cpt = bp_optimize_f2(p.rows, &ptf, &cfg);

    let slp_l = cl.to_slp_string();
    let slp_r = cr.to_slp_string();
    let slp_p = cpt.transpose_to_slp();

    let st_l = verify_slp_text_f2(&slp_l, l.cols, &lf)?;
    let st_r = verify_slp_text_f2(&slp_r, r.cols, &rf)?;
    let st_p = verify_slp_text_f2(&slp_p, p.cols, &pf)?;
    let total = st_l.total() + st_r.total() + st_p.total();
    let (cn, cd, cf) = exact_c(&[(total, rank - m_out)]);
    println!(
        "BP-F2 <{m},{k},{pp}:{rank}> L={} R={} P={} (Pt={}) TOTAL={total} C={cn}/{cd} ({cf:.6}) VERIFIED",
        st_l.total(),
        st_r.total(),
        st_p.total(),
        cpt.gate_count()
    );
    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        if let Some(parent) = op.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(format!("{base}_L.slp"), slp_l)?;
        fs::write(format!("{base}_R.slp"), slp_r)?;
        fs::write(format!("{base}_P.slp"), slp_p)?;
        println!("wrote {base}_{{L,R,P}}.slp");
    }
    Ok(())
}

pub(crate) fn cmd_cob_f2(cfg: CobF2Config) -> Result<()> {
    let (l, r, p) = load_triple(&cfg.prefix)?;
    let (m, k, pp) = dims_from_16(l.cols)?;
    let rank = l.rows;
    let m_out = m * pp;
    if m_out != 16 {
        bail!("cob-f2 currently targets 4x4 (m*p=16), got {m_out}");
    }
    let d = cfg.d;
    if d < 16 || d > 32 || d >= rank {
        bail!("--d must be in 16..min(32,{rank}), got {d}");
    }
    let lf = l.to_f2_rows()?;
    let rf = r.to_f2_rows()?;
    let pf = p.to_f2_rows()?;
    let ptf = p.transpose().to_f2_rows()?;
    verify_brent_f2(&lf, &rf, &pf, m, k, pp)?;

    let lf16: Vec<u16> = lf.iter().map(|&x| x as u16).collect();
    let rf16: Vec<u16> = rf.iter().map(|&x| x as u16).collect();
    let ptf16: Vec<u16> = ptf.iter().map(|&x| x as u16).collect();

    let floor_core = 4 * (rank - d);
    let start = Instant::now();
    let telemetry_interval = Duration::from_secs_f64(cfg.telemetry_interval_s.max(5.0));
    let mut last_telemetry = Instant::now() - telemetry_interval;
    let use_budget = cfg.time_budget_s > 0.0;
    let deadline = if use_budget {
        Some(start + Duration::from_secs_f64(cfg.time_budget_s))
    } else {
        None
    };
    let batch_size = if use_budget { (cfg.threads.max(1) * 16).min(512) } else { cfg.restarts.max(1) };

    // Optional Visualis v1 publisher (explicit spool, or VISUALIS_SPOOL / MV_SPOOL).
    let spool_opt = if cfg.no_telemetry {
        None
    } else if cfg.visualis_spool.is_some() {
        cfg.visualis_spool.clone()
    } else if use_budget {
        telemetry::configured_spool()?
    } else {
        None
    };
    let publisher: Option<Publisher> = if let Some(ref spool) = spool_opt {
        let eid = cfg
            .experiment_id
            .clone()
            .unwrap_or_else(|| format!("cob-f2-r{rank}-d{d}-{}", &telemetry::id()[..12]));
        if !mv_protocol::valid_id(&eid) {
            bail!("invalid --experiment-id {eid:?}");
        }
        register_a2_mv_experiment(&eid)?;
        let src_name = cfg
            .prefix
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "scheme".into());
        let title = format!("4x4:{rank} F2 CoB d={d} · {src_name}");
        let def = cob_f2_definition(&eid, &title, d, rank, floor_core, &src_name);
        println!("[VISUALIS] spool={} experiment_id={eid}", spool.display());
        Some(Publisher::open_with_initial(spool, def, Map::new())?)
    } else {
        None
    };

    let mut bases_evaluated = 0usize;
    let mut chunk_idx = 0u64;
    let mut stopped = false;

    let floor_leg = rank - 16;
    if d == 16 {
        let mut best_l: Option<SqLegBest> = None;
        let mut best_r: Option<SqLegBest> = None;
        let mut best_p: Option<SqLegBest> = None;
        let mut last_summary: Option<(usize, usize, usize, usize, usize, usize, u64, u64, f64)> = None;

        loop {
            let chunk_seed = cfg.seed.wrapping_add(chunk_idx.wrapping_mul(0x517C_C1B7_2722_0A95));
            let l_done = best_l.as_ref().is_some_and(|b| b.gates == floor_leg);
            let r_done = best_r.as_ref().is_some_and(|b| b.gates == floor_leg);
            let p_done = best_p.as_ref().is_some_and(|b| b.gates == floor_leg);
            let (cand_l, ev_l) = if l_done {
                (None, 0)
            } else {
                search_sq_chunk(&lf16, batch_size, cfg.swaps, cfg.threads, chunk_seed, best_l.as_ref().map_or(usize::MAX, |b| b.gates))
            };
            let (cand_r, ev_r) = if r_done {
                (None, 0)
            } else {
                search_sq_chunk(&rf16, batch_size, cfg.swaps, cfg.threads, chunk_seed ^ 0x1111, best_r.as_ref().map_or(usize::MAX, |b| b.gates))
            };
            let (cand_p, ev_p) = if p_done {
                (None, 0)
            } else {
                search_sq_chunk(&ptf16, batch_size, cfg.swaps, cfg.threads, chunk_seed ^ 0x2222, best_p.as_ref().map_or(usize::MAX, |b| b.gates))
            };
            bases_evaluated += ev_l + ev_r + ev_p;

            let mut improved = false;
            if let Some(c) = cand_l {
                if best_l.as_ref().map_or(true, |b| (c.gates, c.cob_w) < (b.gates, b.cob_w)) {
                    best_l = Some(c);
                    improved = true;
                }
            }
            if let Some(c) = cand_r {
                if best_r.as_ref().map_or(true, |b| (c.gates, c.cob_w) < (b.gates, b.cob_w)) {
                    best_r = Some(c);
                    improved = true;
                }
            }
            if let Some(c) = cand_p {
                if best_p.as_ref().map_or(true, |b| (c.gates, c.cob_w) < (b.gates, b.cob_w)) {
                    best_p = Some(c);
                    improved = true;
                }
            }

            let elapsed_s = start.elapsed().as_secs_f64();
            if improved && best_l.is_some() && best_r.is_some() && best_p.is_some() {
                let s = checkpoint_sq(
                    cfg.out_prefix.as_deref(),
                    rank,
                    &lf16,
                    &rf16,
                    &ptf16,
                    best_l.as_ref().unwrap(),
                    best_r.as_ref().unwrap(),
                    best_p.as_ref().unwrap(),
                    cfg.bp_runs,
                    cfg.threads,
                    chunk_seed ^ 0x3333,
                    elapsed_s,
                    bases_evaluated,
                )?;
                println!(
                    "[{}] t={elapsed_s:.1}s eval={bases_evaluated} SQ d=16 CORE={} (L={} R={} P={}) C={}/{} ({:.6}) COB={} ONE_SHOT={}",
                    telemetry::now(), s.0 + s.1 + s.2, s.0, s.1, s.2, s.6, s.7, s.8, s.3 + s.4 + s.5, s.0 + s.1 + s.2 + s.3 + s.4 + s.5
                );
                last_summary = Some(s);
            }

            if let Some(s) = last_summary {
                if last_telemetry.elapsed() >= telemetry_interval {
                    emit_cob_telemetry(&publisher, "running", elapsed_s, d, rank, s.0, s.1, s.2, s.3, s.4, s.5, bases_evaluated, s.6, s.7, s.8);
                    last_telemetry = Instant::now();
                }
            }

            chunk_idx += 1;
            if stop_requested() {
                stopped = true;
                break;
            }
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    break;
                }
            } else {
                break;
            }
        }

        if let Some(s) = last_summary {
            let status = if stopped { "stopped" } else { "completed" };
            emit_cob_telemetry(&publisher, status, start.elapsed().as_secs_f64(), d, rank, s.0, s.1, s.2, s.3, s.4, s.5, bases_evaluated, s.6, s.7, s.8);
            println!("COB-F2 SQ d=16 <{m},{k},{pp}:{rank}> {status} VERIFIED (Brent + all 6 SLPs)");
            println!("  CORE: L={} R={} P={} TOTAL={} C={}/{} ({:.6})", s.0, s.1, s.2, s.0 + s.1 + s.2, s.6, s.7, s.8);
            println!("  COB:  L={} R={} P={} TOTAL={} ONE_SHOT_N4={}", s.3, s.4, s.5, s.3 + s.4 + s.5, s.0 + s.1 + s.2 + s.3 + s.4 + s.5);
        }
        drop(publisher);
        if stopped {
            std::process::exit(75);
        }
        return Ok(());
    }

    // Rectangular d = 17..=32
    let floor_leg = rank - d;
    let mut best_l: Option<RectLegBest> = None;
    let mut best_r: Option<RectLegBest> = None;
    let mut best_p: Option<RectLegBest> = None;
    let mut last_summary: Option<(usize, usize, usize, usize, usize, usize, u64, u64, f64)> = None;

    loop {
        let chunk_seed = cfg.seed.wrapping_add(chunk_idx.wrapping_mul(0x517C_C1B7_2722_0A95));
        let l_done = best_l.as_ref().is_some_and(|b| b.gates == floor_leg);
        let r_done = best_r.as_ref().is_some_and(|b| b.gates == floor_leg);
        let p_done = best_p.as_ref().is_some_and(|b| b.gates == floor_leg);
        let (cand_l, ev_l) = if l_done {
            (None, 0)
        } else {
            search_rect_chunk(&lf16, d, batch_size, cfg.swaps, cfg.threads, chunk_seed, best_l.as_ref().map_or(usize::MAX, |b| b.gates))
        };
        let (cand_r, ev_r) = if r_done {
            (None, 0)
        } else {
            search_rect_chunk(&rf16, d, batch_size, cfg.swaps, cfg.threads, chunk_seed ^ 0x1111, best_r.as_ref().map_or(usize::MAX, |b| b.gates))
        };
        let (cand_p, ev_p) = if p_done {
            (None, 0)
        } else {
            search_rect_chunk(&ptf16, d, batch_size, cfg.swaps, cfg.threads, chunk_seed ^ 0x2222, best_p.as_ref().map_or(usize::MAX, |b| b.gates))
        };
        bases_evaluated += ev_l + ev_r + ev_p;

        let mut improved = false;
        if let Some(c) = cand_l {
            if best_l.as_ref().map_or(true, |b| (c.gates, c.resid_excess, c.cob_w) < (b.gates, b.resid_excess, b.cob_w)) {
                best_l = Some(c);
                improved = true;
            }
        }
        if let Some(c) = cand_r {
            if best_r.as_ref().map_or(true, |b| (c.gates, c.resid_excess, c.cob_w) < (b.gates, b.resid_excess, b.cob_w)) {
                best_r = Some(c);
                improved = true;
            }
        }
        if let Some(c) = cand_p {
            if best_p.as_ref().map_or(true, |b| (c.gates, c.resid_excess, c.cob_w) < (b.gates, b.resid_excess, b.cob_w)) {
                best_p = Some(c);
                improved = true;
            }
        }

        let elapsed_s = start.elapsed().as_secs_f64();
        if improved && best_l.is_some() && best_r.is_some() && best_p.is_some() {
            let s = checkpoint_rect(
                cfg.out_prefix.as_deref(),
                d,
                rank,
                &lf16,
                &rf16,
                &ptf16,
                best_l.as_ref().unwrap(),
                best_r.as_ref().unwrap(),
                best_p.as_ref().unwrap(),
                cfg.bp_runs,
                cfg.threads,
                chunk_seed ^ 0x3333,
                elapsed_s,
                bases_evaluated,
            )?;
            println!(
                "[{}] t={elapsed_s:.1}s eval={bases_evaluated} RECT d={d} CORE={} (L={} R={} P={}) C={}/{} ({:.6}) COB={} ONE_SHOT={}",
                telemetry::now(), s.0 + s.1 + s.2, s.0, s.1, s.2, s.6, s.7, s.8, s.3 + s.4 + s.5, s.0 + s.1 + s.2 + s.3 + s.4 + s.5
            );
            last_summary = Some(s);
        }

        if let Some(s) = last_summary {
            if last_telemetry.elapsed() >= telemetry_interval {
                emit_cob_telemetry(&publisher, "running", elapsed_s, d, rank, s.0, s.1, s.2, s.3, s.4, s.5, bases_evaluated, s.6, s.7, s.8);
                last_telemetry = Instant::now();
            }
        }

        chunk_idx += 1;
        if stop_requested() {
            stopped = true;
            break;
        }
        if let Some(s) = last_summary {
            if s.0 + s.1 + s.2 == floor_core {
                println!("[{}] HIT EXACT FLOOR {floor_core} (C=5.000000)!", telemetry::now());
                break;
            }
        }
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        } else {
            break;
        }
    }

    if let Some(s) = last_summary {
        let status = if stopped { "stopped" } else { "completed" };
        emit_cob_telemetry(&publisher, status, start.elapsed().as_secs_f64(), d, rank, s.0, s.1, s.2, s.3, s.4, s.5, bases_evaluated, s.6, s.7, s.8);
        println!("COB-F2 RECT d={d} <{m},{k},{pp}:{rank}> {status} VERIFIED (Brent + all 6 SLPs)");
        println!("  CORE: L={} R={} P={} TOTAL={} C={}/{} ({:.6})", s.0, s.1, s.2, s.0 + s.1 + s.2, s.6, s.7, s.8);
        println!("  COB:  L={} R={} P={} TOTAL={} ONE_SHOT_N4={}", s.3, s.4, s.5, s.3 + s.4 + s.5, s.0 + s.1 + s.2 + s.3 + s.4 + s.5);
    }
    drop(publisher);
    if stopped {
        std::process::exit(75);
    }
    Ok(())
}

fn rank_f2_u16(vecs: &[u16]) -> usize {
    let mut piv = [0u16; 16];
    let mut rk = 0usize;
    for &v in vecs {
        let mut x = v;
        for &p in &piv[..rk] {
            let lsb = p.trailing_zeros();
            if (x >> lsb) & 1 == 1 {
                x ^= p;
            }
        }
        if x != 0 {
            piv[rk] = x;
            rk += 1;
            if rk == 16 {
                return 16;
            }
        }
    }
    rk
}

/// Exact reverse-peeling triangle-DAG solver for a single (R x 16) F2 matrix M.
/// Returns up to `keep` distinct minimum-d (S_indices, forward_ops=(u,a,b), d, q)
/// solutions with exact q = R - d gates (0 slack) and rank(M[S]) == 16.
fn find_best_exact_triangle_dags(
    m_rows: &[u16],
    trials: usize,
    keep: usize,
    seed: u64,
) -> Result<Vec<(Vec<usize>, Vec<(usize, usize, usize)>, usize, usize)>> {
    let n = m_rows.len();
    if n > 64 {
        bail!("exact triangle-DAG subset mask supports up to 64 rows, got {n}");
    }
    let mut idx_map: HashMap<u16, usize> = HashMap::with_capacity(n);
    for (i, &v) in m_rows.iter().enumerate() {
        idx_map.insert(v, i);
    }
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            if let Some(&k) = idx_map.get(&(m_rows[i] ^ m_rows[j])) {
                if k > j {
                    adj[i].push((j, k));
                    adj[j].push((i, k));
                    adj[k].push((i, j));
                }
            }
        }
    }

    let mut best_d = usize::MAX;
    let mut seen: HashMap<u64, (usize, Vec<usize>, Vec<(usize, usize, usize)>)> = HashMap::new();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut rem_buf: Vec<u16> = Vec::with_capacity(n);

    for t in 0..trials.max(1) {
        let mut alive = vec![true; n];
        let mut rev_ops: Vec<(usize, usize, usize)> = Vec::new();
        loop {
            let mut cands: Vec<(usize, u32, usize, usize, usize)> = Vec::new();
            for u in 0..n {
                if !alive[u] {
                    continue;
                }
                for &(a, b) in &adj[u] {
                    if alive[a] && alive[b] {
                        let score = if t % 3 == 0 {
                            adj[u].len()
                        } else if t % 3 == 1 {
                            // Prefer keeping low-weight rows inside S to reduce CoB cost.
                            100usize.saturating_sub(m_rows[u].count_ones() as usize)
                        } else {
                            0
                        };
                        cands.push((score, rng.gen::<u32>(), u, a, b));
                        break;
                    }
                }
            }
            if cands.is_empty() {
                break;
            }
            cands.sort_unstable();
            let mut peeled = false;
            for (_, _, u, a, b) in cands {
                rem_buf.clear();
                for (i, &ok) in alive.iter().enumerate() {
                    if ok && i != u {
                        rem_buf.push(m_rows[i]);
                    }
                }
                if rank_f2_u16(&rem_buf) == 16 {
                    alive[u] = false;
                    rev_ops.push((u, a, b));
                    peeled = true;
                    break;
                }
            }
            if !peeled {
                break;
            }
        }
        let mut s_mask = 0u64;
        let mut s_idx: Vec<usize> = Vec::new();
        let mut cob_nnz = 0usize;
        for (i, &ok) in alive.iter().enumerate() {
            if ok {
                s_mask |= 1u64 << i;
                s_idx.push(i);
                cob_nnz += m_rows[i].count_ones() as usize;
            }
        }
        let d = s_idx.len();
        if d < best_d {
            best_d = d;
            seen.clear();
        }
        if d == best_d && !seen.contains_key(&s_mask) {
            rev_ops.reverse();
            seen.insert(s_mask, (cob_nnz, s_idx, rev_ops));
        }
    }

    if seen.is_empty() {
        bail!("failed to build triangle DAG");
    }
    let mut cands: Vec<(usize, Vec<usize>, Vec<(usize, usize, usize)>)> =
        seen.into_values().collect();
    cands.sort_by_key(|c| c.0);
    // Keep lowest-nnz subsets plus a few spread-out subsets in case denser S shares more subexpressions.
    let k = keep.max(1);
    let mut out: Vec<(Vec<usize>, Vec<(usize, usize, usize)>, usize, usize)> = Vec::new();
    let take_front = k.min(cands.len());
    for (_, s_idx, ops) in cands.drain(..take_front) {
        let d = s_idx.len();
        let q = ops.len();
        debug_assert_eq!(d + q, n);
        out.push((s_idx, ops, d, q));
    }
    Ok(out)
}

fn select_best_exact_dag_leg(
    m_rows: &[u16],
    trials: usize,
    bp_runs: usize,
    threads: usize,
    seed: u64,
) -> Result<(Vec<u64>, Vec<u16>, F2Circuit, F2Circuit, usize, usize)> {
    let keep = 48usize;
    let cands = find_best_exact_triangle_dags(m_rows, trials, keep, seed)?;
    let screen_runs = bp_runs.min(48).max(16);
    let mut best_cob: Option<(usize, usize, Vec<usize>, Vec<(usize, usize, usize)>, F2Circuit)> =
        None;
    for (ci, (s_idx, ops, d, _q)) in cands.into_iter().enumerate() {
        let cob_u64: Vec<u64> = s_idx.iter().map(|&i| m_rows[i] as u64).collect();
        let cfg = BpConfig {
            runs: screen_runs,
            slack: 1,
            prob: 0.4,
            seed: seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul((ci as u64) + 1),
            threads,
        };
        let circ = bp_optimize_f2(16, &cob_u64, &cfg);
        let c_ops = circ.gate_count();
        let c_nnz: usize = cob_u64.iter().map(|x| x.count_ones() as usize).sum();
        if best_cob.as_ref().map_or(true, |b| (c_ops, c_nnz) < (b.0, b.1)) {
            best_cob = Some((c_ops, c_nnz, s_idx, ops, circ));
        }
        let _ = d;
    }
    let (_, _, s_idx, ops, mut best_circ) = best_cob.context("no exact DAG candidate selected")?;
    let (alt, cob, alt_circ) = build_exact_dag_leg(m_rows, &s_idx, &ops)?;
    let cob_u64: Vec<u64> = cob.iter().map(|&x| x as u64).collect();
    if bp_runs > screen_runs {
        let polish_cfg = BpConfig {
            runs: bp_runs,
            slack: 1,
            prob: 0.4,
            seed: seed ^ 0x3333,
            threads,
        };
        let polished = bp_optimize_f2(16, &cob_u64, &polish_cfg);
        if polished.gate_count() < best_circ.gate_count() {
            best_circ = polished;
        }
    }
    let d = s_idx.len();
    let q = ops.len();
    Ok((alt, cob, alt_circ, best_circ, d, q))
}

fn build_exact_dag_leg(
    m_rows: &[u16],
    s_idx: &[usize],
    ops: &[(usize, usize, usize)],
) -> Result<(Vec<u64>, Vec<u16>, F2Circuit)> {
    let n = m_rows.len();
    let d = s_idx.len();
    let mut cob_rows: Vec<u16> = Vec::with_capacity(d);
    let mut sig_of: Vec<Option<usize>> = vec![None; n];
    let mut alt_rows: Vec<u64> = vec![0u64; n];
    for (slot, &ri) in s_idx.iter().enumerate() {
        cob_rows.push(m_rows[ri]);
        sig_of[ri] = Some(slot);
        alt_rows[ri] = 1u64 << slot;
    }
    let mut gates: Vec<(usize, usize)> = Vec::with_capacity(ops.len());
    for &(u, a, b) in ops {
        let sa = sig_of[a].context("DAG input a not ready")?;
        let sb = sig_of[b].context("DAG input b not ready")?;
        let new_sig = d + gates.len();
        gates.push((sa, sb));
        sig_of[u] = Some(new_sig);
        alt_rows[u] = alt_rows[a] ^ alt_rows[b];
        if (m_rows[a] ^ m_rows[b]) != m_rows[u] {
            bail!("triangle DAG invariant failed at row {u}");
        }
    }
    let outputs: Vec<Option<usize>> = (0..n).map(|i| sig_of[i]).collect();
    if outputs.iter().any(Option::is_none) {
        bail!("triangle DAG missed an output row");
    }
    let circ = F2Circuit { n_in: d, gates, outputs }.prune();
    Ok((alt_rows, cob_rows, circ))
}

/// Exact mixed-dimension rectangular F2 CoB via reverse-peeling triangle DAGs:
/// guarantees C = 1 + q_L/(R-d_L) + q_R/(R-d_R) + q_P/(R-d_P) = 5.000000 exactly!
pub(crate) fn cmd_cob_exact_f2(
    prefix: &Path,
    trials: usize,
    bp_runs: usize,
    threads: usize,
    seed: u64,
    out_prefix: Option<&Path>,
) -> Result<()> {
    let (l, r, p) = load_triple(prefix)?;
    let (m, k, pp) = dims_from_16(l.cols)?;
    let rank = l.rows;
    let m_out = m * pp;
    if m_out != 16 {
        bail!("cob-exact-f2 targets 4x4 (m*p=16), got {m_out}");
    }
    let lf = l.to_f2_rows()?;
    let rf = r.to_f2_rows()?;
    let pf = p.to_f2_rows()?;
    let ptf = p.transpose().to_f2_rows()?;
    verify_brent_f2(&lf, &rf, &pf, m, k, pp)?;

    let lf16: Vec<u16> = lf.iter().map(|&x| x as u16).collect();
    let rf16: Vec<u16> = rf.iter().map(|&x| x as u16).collect();
    let ptf16: Vec<u16> = ptf.iter().map(|&x| x as u16).collect();

    let (alt_l, cob_l, cl_alt, cl_cob, dl, ql) =
        select_best_exact_dag_leg(&lf16, trials, bp_runs, threads, seed)?;
    let (alt_r, cob_r, cr_alt, cr_cob, dr, qr) =
        select_best_exact_dag_leg(&rf16, trials, bp_runs, threads, seed ^ 0x1111)?;
    let (alt_pt, cob_pt, cpt_alt, cpt_cob, dp, qp_t) =
        select_best_exact_dag_leg(&ptf16, trials, bp_runs, threads, seed ^ 0x2222)?;

    if matmul_f2_rect_d(&alt_l, &cob_l) != lf16
        || matmul_f2_rect_d(&alt_r, &cob_r) != rf16
        || matmul_f2_rect_d(&alt_pt, &cob_pt) != ptf16
    {
        bail!("exact triangle-DAG factorization mismatch");
    }

    let cob_l_u64: Vec<u64> = cob_l.iter().map(|&x| x as u64).collect();
    let cob_r_u64: Vec<u64> = cob_r.iter().map(|&x| x as u64).collect();

    let mut alt_p_rows = vec![0u64; dp];
    for (t, &mask) in alt_pt.iter().enumerate() {
        for c in 0..dp {
            if (mask >> c) & 1 == 1 {
                alt_p_rows[c] |= 1u64 << t;
            }
        }
    }
    let mut cob_p_rows = vec![0u64; 16];
    for (j, &mask) in cob_pt.iter().enumerate() {
        for c in 0..16 {
            if (mask >> c) & 1 == 1 {
                cob_p_rows[c] |= 1u64 << j;
            }
        }
    }

    let slp_alt_l = cl_alt.to_slp_string();
    let slp_alt_r = cr_alt.to_slp_string();
    let slp_alt_p = cpt_alt.transpose_to_slp();
    let slp_cob_l = cl_cob.to_slp_string();
    let slp_cob_r = cr_cob.to_slp_string();
    let slp_cob_p = cpt_cob.transpose_to_slp();

    let st_al = verify_slp_text_f2(&slp_alt_l, dl, &alt_l)?;
    let st_ar = verify_slp_text_f2(&slp_alt_r, dr, &alt_r)?;
    let st_ap = verify_slp_text_f2(&slp_alt_p, rank, &alt_p_rows)?;
    let st_cl = verify_slp_text_f2(&slp_cob_l, 16, &cob_l_u64)?;
    let st_cr = verify_slp_text_f2(&slp_cob_r, 16, &cob_r_u64)?;
    let st_cp = verify_slp_text_f2(&slp_cob_p, dp, &cob_p_rows)?;

    let core_tot = st_al.total() + st_ar.total() + st_ap.total();
    let cob_tot = st_cl.total() + st_cr.total() + st_cp.total();
    let (cn, cd, cf) = exact_c(&[
        (st_al.total(), rank - dl),
        (st_ar.total(), rank - dr),
        (st_ap.total(), rank - dp),
    ]);
    println!("EXACT-COB-F2 <{m},{k},{pp}:{rank}> d=({dl},{dr},{dp}) VERIFIED (Brent + all 6 SLPs)");
    println!(
        "  CORE: L={} (d={dl}, q={ql}) R={} (d={dr}, q={qr}) P={} (d={dp}, Pt={qp_t}) TOTAL={core_tot} C={cn}/{cd} ({cf:.6})",
        st_al.total(), st_ar.total(), st_ap.total()
    );
    println!(
        "  COB:  L={} R={} P={} TOTAL={cob_tot} ONE_SHOT_N4={}",
        st_cl.total(), st_cr.total(), st_cp.total(), core_tot + cob_tot
    );

    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        write_atomic_sms(&SmsMatrix::from_f2_rows(dl, &alt_l), Path::new(&format!("{base}-ALT_L.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(dr, &alt_r), Path::new(&format!("{base}-ALT_R.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(rank, &alt_p_rows), Path::new(&format!("{base}-ALT_P.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_l_u64), Path::new(&format!("{base}-CoB_L.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_r_u64), Path::new(&format!("{base}-CoB_R.sms")))?;
        write_atomic_sms(&SmsMatrix::from_f2_rows(dp, &cob_p_rows), Path::new(&format!("{base}-CoB_P.sms")))?;
        write_atomic_text(Path::new(&format!("{base}-ALT_L.slp")), &slp_alt_l)?;
        write_atomic_text(Path::new(&format!("{base}-ALT_R.slp")), &slp_alt_r)?;
        write_atomic_text(Path::new(&format!("{base}-ALT_P.slp")), &slp_alt_p)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_L.slp")), &slp_cob_l)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_R.slp")), &slp_cob_r)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_P.slp")), &slp_cob_p)?;
        let summary = json!({
            "utc": telemetry::now(), "rank": rank, "d": [dl, dr, dp],
            "core_L": st_al.total(), "core_R": st_ar.total(), "core_P": st_ap.total(), "core_Pt": qp_t,
            "core_total": core_tot, "c_exact": format!("{cn}/{cd}"), "c": cf,
            "cob_L": st_cl.total(), "cob_R": st_cr.total(), "cob_P": st_cp.total(), "cob_total": cob_tot,
            "one_shot_n4": core_tot + cob_tot
        });
        write_atomic_text(Path::new(&format!("{base}-summary.json")), &(serde_json::to_string_pretty(&summary)? + "\n"))?;
        println!("wrote {base}-{{ALT,CoB}}_{{L,R,P}}.{{sms,slp}} + summary.json");
    }
    Ok(())
}

fn matmul_f2_16_rect(alt: &[u16], cob: &[u16; 16]) -> Vec<u16> {
    alt.iter()
        .map(|&row| {
            let mut out = 0u16;
            let mut x = row;
            while x != 0 {
                let c = x.trailing_zeros() as usize;
                out ^= cob[c];
                x &= x - 1;
            }
            out
        })
        .collect()
}

fn matmul_f2_rect_d(alt: &[u64], cob: &[u16]) -> Vec<u16> {
    alt.iter()
        .map(|&row| {
            let mut out = 0u16;
            let mut x = row;
            while x != 0 {
                let c = x.trailing_zeros() as usize;
                out ^= cob[c];
                x &= x - 1;
            }
            out
        })
        .collect()
}

fn inv_gl4_f2(m: [u8; 4]) -> Option<[u8; 4]> {
    let mut a = m;
    let mut inv = [1u8, 2, 4, 8];
    for col in 0..4 {
        let mut piv = None;
        for r in col..4 {
            if ((a[r] >> col) & 1) == 1 {
                piv = Some(r);
                break;
            }
        }
        let p = piv?;
        a.swap(col, p);
        inv.swap(col, p);
        for r in 0..4 {
            if r != col && ((a[r] >> col) & 1) == 1 {
                a[r] ^= a[col];
                inv[r] ^= inv[col];
            }
        }
    }
    Some(inv)
}

fn rand_gl4_f2(rng: &mut StdRng) -> ([u8; 4], [u8; 4]) {
    loop {
        let m = [
            rng.gen::<u8>() & 0xf,
            rng.gen::<u8>() & 0xf,
            rng.gen::<u8>() & 0xf,
            rng.gen::<u8>() & 0xf,
        ];
        if let Some(inv) = inv_gl4_f2(m) {
            return (m, inv);
        }
    }
}

fn transp_gl4_f2(m: [u8; 4]) -> [u8; 4] {
    let mut t = [0u8; 4];
    for r in 0..4 {
        for c in 0..4 {
            if ((m[r] >> c) & 1) == 1 {
                t[c] |= 1u8 << r;
            }
        }
    }
    t
}

/// Build the 16x16 F2 matrix M = A kron B (rows are 16-bit masks) such that
/// for a row vector v representing a 4x4 matrix V (RowMajor), v * M represents A^T V B.
/// Specifically, index (i*4+j, i'*4+j') = A[i,i'] & B[j,j'].
fn kron_4x4_f2(a: [u8; 4], b: [u8; 4]) -> [u16; 16] {
    let mut out = [0u16; 16];
    for i in 0..4 {
        for j in 0..4 {
            let mut row = 0u16;
            for ip in 0..4 {
                if ((a[i] >> ip) & 1) == 1 {
                    row |= (b[j] as u16) << (ip * 4);
                }
            }
            out[i * 4 + j] = row;
        }
    }
    out
}

#[inline]
fn vec_mul_16_f2(v: u16, m: &[u16; 16]) -> u16 {
    let mut out = 0u16;
    let mut x = v;
    while x != 0 {
        let bit = x.trailing_zeros() as usize;
        out ^= m[bit];
        x &= x - 1;
    }
    out
}

fn all_gl4_f2() -> Vec<([u8; 4], [u8; 4])> {
    let mut out = Vec::with_capacity(20160);
    for r0 in 1u8..16 {
        for r1 in 1u8..16 {
            if r1 == r0 { continue; }
            let span1 = r0 ^ r1;
            for r2 in 1u8..16 {
                if r2 == r0 || r2 == r1 || r2 == span1 { continue; }
                let s02 = r0 ^ r2;
                let s12 = r1 ^ r2;
                let s012 = span1 ^ r2;
                for r3 in 1u8..16 {
                    if r3 == r0 || r3 == r1 || r3 == span1 || r3 == r2 || r3 == s02 || r3 == s12 || r3 == s012 {
                        continue;
                    }
                    let m = [r0, r1, r2, r3];
                    let inv = inv_gl4_f2(m).expect("full-rank 4x4 F2 matrix must be invertible");
                    out.push((m, inv));
                }
            }
        }
    }
    out
}

#[inline]
fn cob_metrics_f2(rows: &[u16], m: &[u16; 16]) -> (usize, usize) {
    let mut nnz = 0usize;
    let mut canon = 0usize;
    for &row in rows {
        let v = vec_mul_16_f2(row, m);
        let w = v.count_ones() as usize;
        nnz += w;
        if w == 1 {
            canon += 1;
        }
    }
    (nnz, canon)
}

/// Sweep GL_4(F_2)^3 isotropies on top of an exact C = 5/1 triangle-DAG factorization
/// to minimize CoB XOR count (and ONE_SHOT_N4) while keeping exact C = 5/1 invariant!
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_cob_iso_f2(
    prefix: &Path,
    time_budget_s: u64,
    threads: usize,
    bp_runs: usize,
    seed: u64,
    coord_descent: bool,
    top_k: usize,
    visualis_spool: Option<&Path>,
    no_telemetry: bool,
    experiment_id: Option<&str>,
    out_prefix: Option<&Path>,
) -> Result<()> {
    let (l, r, p) = load_triple(prefix)?;
    let (m, k, pp) = dims_from_16(l.cols)?;
    let rank = l.rows;
    if m * pp != 16 || k != 4 {
        bail!("cob-iso-f2 targets 4x4 matrix multiplication");
    }
    let lf: Vec<u16> = l.to_f2_rows()?.into_iter().map(|x| x as u16).collect();
    let rf: Vec<u16> = r.to_f2_rows()?.into_iter().map(|x| x as u16).collect();
    let pf = p.to_f2_rows()?;
    let ptf: Vec<u16> = p.transpose().to_f2_rows()?.into_iter().map(|x| x as u16).collect();
    verify_brent_f2(&lf.iter().map(|&x| x as u64).collect::<Vec<_>>(), &rf.iter().map(|&x| x as u64).collect::<Vec<_>>(), &pf, 4, 4, 4)?;

    let (alt_l, cob_l, cl_alt, cl_cob0, dl, ql) =
        select_best_exact_dag_leg(&lf, 10_000, bp_runs.max(128), threads, seed)?;
    let (alt_r, cob_r, cr_alt, cr_cob0, dr, qr) =
        select_best_exact_dag_leg(&rf, 10_000, bp_runs.max(128), threads, seed ^ 0x1111)?;
    let (alt_pt, cob_pt, cpt_alt, cpt_cob0, dp, qp_t) =
        select_best_exact_dag_leg(&ptf, 10_000, bp_runs.max(128), threads, seed ^ 0x2222)?;

    let p_tell = dp.saturating_sub(16);
    let core_tot = cl_alt.gate_count() + cr_alt.gate_count() + cpt_alt.gate_count() + (rank - dp);
    let init_cob = cl_cob0.gate_count() + cr_cob0.gate_count() + cpt_cob0.gate_count() + p_tell;
    let init_nnz: usize = cob_l.iter().chain(cob_r.iter()).chain(cob_pt.iter()).map(|x| x.count_ones() as usize).sum();
    let (cn, cd, cf) = exact_c(&[(ql, rank - dl), (qr, rank - dr), (qp_t + (rank - dp), rank - dp)]);
    println!(
        "COB-ISO-F2 init <4,4,4:{rank}> d=({dl},{dr},{dp}) CORE={core_tot} C={cn}/{cd} ({cf:.6}) COB={init_cob} ONE_SHOT={} nnz={init_nnz}",
        core_tot + init_cob
    );

    let slp_alt_l = cl_alt.to_slp_string();
    let slp_alt_r = cr_alt.to_slp_string();
    let slp_alt_p = cpt_alt.transpose_to_slp();

    let best_cob = AtomicUsize::new(init_cob);
    let best_nnz = AtomicUsize::new(init_nnz);
    let total_eval = AtomicUsize::new(0);
    let stop_flag = std::sync::atomic::AtomicBool::new(false);
    let start = Instant::now();
    let deadline = start + Duration::from_secs(time_budget_s.max(1));
    let stop_path = out_prefix.and_then(|op| op.parent()).and_then(|d| d.parent()).map(|s| s.join(".a2/stop"));

    // Optional Visualis v1 publisher (explicit spool, or VISUALIS_SPOOL / MV_SPOOL).
    let spool_opt = if no_telemetry {
        None
    } else if let Some(sp) = visualis_spool {
        Some(sp.to_path_buf())
    } else {
        telemetry::configured_spool()?
    };
    let publisher: Option<Publisher> = if let Some(ref spool) = spool_opt {
        let eid = experiment_id
            .map(str::to_string)
            .or_else(|| std::env::var("A2_RUN_ID").ok().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| format!("cob-iso-f2-{}", telemetry::id()));
        let title = format!("4x4:{rank} F2 Isotropy Sweep (CORE={core_tot}, C={cn}/{cd})");
        let def = cob_f2_definition(&eid, &title, dl, rank, core_tot, &prefix.display().to_string());
        let p = Publisher::open_definition(spool, def)?;
        register_a2_mv_experiment(&eid)?;
        Some(p)
    } else {
        None
    };
    let emit_iso_mv = |status: &str, el: f64, cob_now: usize, ev_now: usize| {
        emit_cob_telemetry(
            &publisher,
            status,
            el,
            dl,
            rank,
            ql,
            qr,
            qp_t + (rank - dp),
            0,
            0,
            cob_now,
            ev_now,
            cn,
            cd,
            cf,
        );
    };
    emit_iso_mv("running", 0.0, init_cob, 0);
    let last_mv_ms = std::sync::atomic::AtomicU64::new(0);

    let save_winner = |ml: &[u16; 16], mr: &[u16; 16], mp: &[u16; 16], eval_n: usize, cl_c: &F2Circuit, cr_c: &F2Circuit, cp_c: &F2Circuit| -> Result<()> {
        let lp: Vec<u16> = lf.iter().map(|&x| vec_mul_16_f2(x, ml)).collect();
        let rp: Vec<u16> = rf.iter().map(|&x| vec_mul_16_f2(x, mr)).collect();
        let ptp: Vec<u16> = ptf.iter().map(|&x| vec_mul_16_f2(x, mp)).collect();
        let mut pp_rows = vec![0u64; 16];
        for (t, &mask) in ptp.iter().enumerate() {
            for c in 0..16 {
                if (mask >> c) & 1 == 1 {
                    pp_rows[c] |= 1u64 << t;
                }
            }
        }
        verify_brent_f2(
            &lp.iter().map(|&x| x as u64).collect::<Vec<_>>(),
            &rp.iter().map(|&x| x as u64).collect::<Vec<_>>(),
            &pp_rows,
            4, 4, 4,
        )?;
        let cob_lp: Vec<u64> = cob_l.iter().map(|&x| vec_mul_16_f2(x, ml) as u64).collect();
        let cob_rp: Vec<u64> = cob_r.iter().map(|&x| vec_mul_16_f2(x, mr) as u64).collect();
        let cob_ptp: Vec<u16> = cob_pt.iter().map(|&x| vec_mul_16_f2(x, mp)).collect();
        let mut cob_p_rows = vec![0u64; 16];
        for (j, &mask) in cob_ptp.iter().enumerate() {
            for c in 0..16 {
                if (mask >> c) & 1 == 1 {
                    cob_p_rows[c] |= 1u64 << j;
                }
            }
        }
        let mut alt_p_rows = vec![0u64; dp];
        for (t, &mask) in alt_pt.iter().enumerate() {
            for c in 0..dp {
                if (mask >> c) & 1 == 1 {
                    alt_p_rows[c] |= 1u64 << t;
                }
            }
        }
        let s_cl = cl_c.to_slp_string();
        let s_cr = cr_c.to_slp_string();
        let s_cp = cp_c.transpose_to_slp();
        let st_cl = verify_slp_text_f2(&s_cl, 16, &cob_lp)?;
        let st_cr = verify_slp_text_f2(&s_cr, 16, &cob_rp)?;
        let st_cp = verify_slp_text_f2(&s_cp, dp, &cob_p_rows)?;
        let ct = st_cl.total() + st_cr.total() + st_cp.total();
        let t_el = start.elapsed().as_secs_f64();
        println!(
            "[{}] t={t_el:.1}s iso={eval_n} d=({dl},{dr},{dp}) CORE={core_tot} C={cn}/{cd} COB={ct} (L={} R={} P={}) ONE_SHOT_N4={}",
            telemetry::now(), st_cl.total(), st_cr.total(), st_cp.total(), core_tot + ct
        );
        if let Some(op) = out_prefix {
            let base = op.to_string_lossy();
            write_atomic_sms(&SmsMatrix::from_f2_rows(dl, &alt_l), Path::new(&format!("{base}-ALT_L.sms")))?;
            write_atomic_sms(&SmsMatrix::from_f2_rows(dr, &alt_r), Path::new(&format!("{base}-ALT_R.sms")))?;
            write_atomic_sms(&SmsMatrix::from_f2_rows(rank, &alt_p_rows), Path::new(&format!("{base}-ALT_P.sms")))?;
            write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_lp), Path::new(&format!("{base}-CoB_L.sms")))?;
            write_atomic_sms(&SmsMatrix::from_f2_rows(16, &cob_rp), Path::new(&format!("{base}-CoB_R.sms")))?;
            write_atomic_sms(&SmsMatrix::from_f2_rows(dp, &cob_p_rows), Path::new(&format!("{base}-CoB_P.sms")))?;
            write_atomic_text(Path::new(&format!("{base}-ALT_L.slp")), &slp_alt_l)?;
            write_atomic_text(Path::new(&format!("{base}-ALT_R.slp")), &slp_alt_r)?;
            write_atomic_text(Path::new(&format!("{base}-ALT_P.slp")), &slp_alt_p)?;
            write_atomic_text(Path::new(&format!("{base}-CoB_L.slp")), &s_cl)?;
            write_atomic_text(Path::new(&format!("{base}-CoB_R.slp")), &s_cr)?;
            write_atomic_text(Path::new(&format!("{base}-CoB_P.slp")), &s_cp)?;
            let summary = json!({
                "utc": telemetry::now(), "rank": rank, "d": [dl, dr, dp],
                "core_L": ql, "core_R": qr, "core_P": qp_t + (rank - dp), "core_Pt": qp_t,
                "core_total": core_tot, "c_exact": format!("{cn}/{cd}"), "c": cf,
                "cob_L": st_cl.total(), "cob_R": st_cr.total(), "cob_P": st_cp.total(), "cob_total": ct,
                "one_shot_n4": core_tot + ct, "isotropies_evaluated": eval_n, "elapsed_s": t_el
            });
            write_atomic_text(Path::new(&format!("{base}-best.json")), &(serde_json::to_string_pretty(&summary)? + "\n"))?;
        }
        Ok(())
    };

    let nt = threads.max(1);
    let save_lock = std::sync::Mutex::new(());
    let mut stopped_by_a2 = false;

    if coord_descent {
        let gl4 = all_gl4_f2();
        let n_gl4 = gl4.len();
        let k_keep = top_k.clamp(16, 1024);
        let screen_runs = 32usize;
        let pol_runs = bp_runs.max(128);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut restarts = 0usize;
        println!(
            "COB-ISO-F2 coord-descent: |GL4(F2)|={n_gl4} top_k={k_keep} threads={nt} bp_runs={pol_runs} budget={time_budget_s}s"
        );
        let check_stop = || -> bool {
            if Instant::now() >= deadline {
                return true;
            }
            if let Some(sp) = stop_path.as_deref() {
                if sp.exists() {
                    return true;
                }
            }
            false
        };
        let eval_triple = |x: [u8; 4], xi: [u8; 4], y: [u8; 4], yi: [u8; 4], z: [u8; 4], zi: [u8; 4], runs: usize, s0: u64| {
            let ml = kron_4x4_f2(x, y);
            let mr = kron_4x4_f2(transp_gl4_f2(yi), z);
            let mp = kron_4x4_f2(transp_gl4_f2(xi), transp_gl4_f2(zi));
            let bl: Vec<u64> = cob_l.iter().map(|&r| vec_mul_16_f2(r, &ml) as u64).collect();
            let br: Vec<u64> = cob_r.iter().map(|&r| vec_mul_16_f2(r, &mr) as u64).collect();
            let bp: Vec<u64> = cob_pt.iter().map(|&r| vec_mul_16_f2(r, &mp) as u64).collect();
            let cl = bp_optimize_f2(16, &bl, &BpConfig { runs, slack: 1, prob: 0.4, seed: s0, threads: 1 });
            let cr = bp_optimize_f2(16, &br, &BpConfig { runs, slack: 1, prob: 0.4, seed: s0 ^ 0x1111, threads: 1 });
            let cp = bp_optimize_f2(16, &bp, &BpConfig { runs, slack: 1, prob: 0.4, seed: s0 ^ 0x2222, threads: 1 });
            let nnz = bl.iter().chain(br.iter()).chain(bp.iter()).map(|v| v.count_ones() as usize).sum::<usize>();
            (ml, mr, mp, cl, cr, cp, nnz)
        };
        let select_candidates = |axis: usize, cur_x: [u8; 4], cur_xi: [u8; 4], cur_y: [u8; 4], cur_yi: [u8; 4], cur_z: [u8; 4], cur_zi: [u8; 4]| -> Vec<usize> {
            let chunk = (n_gl4 + nt - 1) / nt;
            let mut scored_lists = Vec::new();
            let tx_yi = transp_gl4_f2(cur_yi);
            let tx_xi = transp_gl4_f2(cur_xi);
            let tx_zi = transp_gl4_f2(cur_zi);
            thread::scope(|s| {
                let mut hs = Vec::new();
                for tid in 0..nt {
                    let lo = tid * chunk;
                    let hi = (lo + chunk).min(n_gl4);
                    if lo >= hi { continue; }
                    let gl4_ref = &gl4;
                    let cl_ref = &cob_l;
                    let cr_ref = &cob_r;
                    let cp_ref = &cob_pt;
                    hs.push(s.spawn(move || {
                        let mut out: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(hi - lo);
                        for idx in lo..hi {
                            let (m, mi) = gl4_ref[idx];
                            let (s_comb, s_pri, s_sec) = match axis {
                                0 => {
                                    // Optimize X (CoB_P weight 3, CoB_L weight 1)
                                    let ml = kron_4x4_f2(m, cur_y);
                                    let mp = kron_4x4_f2(transp_gl4_f2(mi), tx_zi);
                                    let (nl, cnl) = cob_metrics_f2(cl_ref, &ml);
                                    let (np, cnp) = cob_metrics_f2(cp_ref, &mp);
                                    let sl = nl - cnl;
                                    let sp = np - cnp;
                                    (3 * sp + sl, sp, sl)
                                }
                                1 => {
                                    // Optimize Z (CoB_P weight 3, CoB_R weight 1)
                                    let mr = kron_4x4_f2(tx_yi, m);
                                    let mp = kron_4x4_f2(tx_xi, transp_gl4_f2(mi));
                                    let (nr, cnr) = cob_metrics_f2(cr_ref, &mr);
                                    let (np, cnp) = cob_metrics_f2(cp_ref, &mp);
                                    let sr = nr - cnr;
                                    let sp = np - cnp;
                                    (3 * sp + sr, sp, sr)
                                }
                                _ => {
                                    // Optimize Y (CoB_P invariant; minimize CoB_L + CoB_R)
                                    let ml = kron_4x4_f2(cur_x, m);
                                    let mr = kron_4x4_f2(transp_gl4_f2(mi), cur_z);
                                    let (nl, cnl) = cob_metrics_f2(cl_ref, &ml);
                                    let (nr, cnr) = cob_metrics_f2(cr_ref, &mr);
                                    let sl = nl - cnl;
                                    let sr = nr - cnr;
                                    (sl + sr, sl, sr)
                                }
                            };
                            out.push((s_comb, s_pri, s_sec, idx));
                        }
                        out
                    }));
                }
                for h in hs {
                    scored_lists.extend(h.join().unwrap());
                }
            });
            let mut keep = std::collections::BTreeSet::new();
            let third = (k_keep / 3).max(16);
            scored_lists.sort_unstable_by_key(|t| (t.0, t.1, t.3));
            for t in scored_lists.iter().take(k_keep.saturating_sub(third)) {
                keep.insert(t.3);
            }
            scored_lists.sort_unstable_by_key(|t| (t.1, t.0, t.3));
            for t in scored_lists.iter().take(third) {
                keep.insert(t.3);
            }
            scored_lists.sort_unstable_by_key(|t| (t.2, t.0, t.3));
            for t in scored_lists.iter().take(third / 2) {
                keep.insert(t.3);
            }
            keep.into_iter().collect()
        };

        while !check_stop() {
            let (mut cur_x, mut cur_xi, mut cur_y, mut cur_yi, mut cur_z, mut cur_zi) = if restarts == 0 {
                let id = [1u8, 2, 4, 8];
                (id, id, id, id, id, id)
            } else {
                let (x, xi) = gl4[rng.gen_range(0..n_gl4)];
                let (y, yi) = gl4[rng.gen_range(0..n_gl4)];
                let (z, zi) = gl4[rng.gen_range(0..n_gl4)];
                (x, xi, y, yi, z, zi)
            };
            let (_, _, _, cl0, cr0, cp0, nnz0) = eval_triple(cur_x, cur_xi, cur_y, cur_yi, cur_z, cur_zi, screen_runs, rng.gen());
            let mut cur_cl = cl0.gate_count();
            let mut cur_cr = cr0.gate_count();
            let mut cur_cp = cp0.gate_count();
            let mut cur_tot = cur_cl + cur_cr + cur_cp + p_tell;
            best_nnz.fetch_min(nnz0, Ordering::Relaxed);
            if cur_tot < best_cob.load(Ordering::Relaxed) {
                let (ml, mr, mp, clp, crp, cpp, _) = eval_triple(cur_x, cur_xi, cur_y, cur_yi, cur_z, cur_zi, pol_runs, rng.gen());
                let ptot = clp.gate_count() + crp.gate_count() + cpp.gate_count() + p_tell;
                if ptot < best_cob.load(Ordering::Relaxed) {
                    best_cob.store(ptot, Ordering::Relaxed);
                    save_winner(&ml, &mr, &mp, total_eval.load(Ordering::Relaxed), &clp, &crp, &cpp)?;
                }
            }

            for _round in 0..6 {
                if check_stop() { break; }
                let mut improved_round = false;
                for axis in [0usize, 1usize, 2usize] {
                    if check_stop() { break; }
                    let cands = select_candidates(axis, cur_x, cur_xi, cur_y, cur_yi, cur_z, cur_zi);
                    total_eval.fetch_add(n_gl4, Ordering::Relaxed);
                    let base_seed: u64 = rng.gen();
                    let mut best_cand: Option<(usize, usize, usize, usize, usize)> = None;
                    let chunk = (cands.len() + nt - 1) / nt;
                    thread::scope(|s| {
                        let mut hs = Vec::new();
                        for tid in 0..nt {
                            let lo = tid * chunk;
                            let hi = (lo + chunk).min(cands.len());
                            if lo >= hi { continue; }
                            let c_slice = &cands[lo..hi];
                            let gl4_ref = &gl4;
                            let cl_ref = &cob_l;
                            let cr_ref = &cob_r;
                            let cp_ref = &cob_pt;
                            let tx_yi = transp_gl4_f2(cur_yi);
                            let tx_xi = transp_gl4_f2(cur_xi);
                            let tx_zi = transp_gl4_f2(cur_zi);
                            hs.push(s.spawn(move || {
                                let mut local_best: Option<(usize, usize, usize, usize, usize)> = None;
                                for (k, &idx) in c_slice.iter().enumerate() {
                                    let (m, mi) = gl4_ref[idx];
                                    let sd = base_seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul((lo + k + 1) as u64);
                                    let (ncl, ncr, ncp) = match axis {
                                        0 => {
                                            let ml = kron_4x4_f2(m, cur_y);
                                            let mp = kron_4x4_f2(transp_gl4_f2(mi), tx_zi);
                                            let bl: Vec<u64> = cl_ref.iter().map(|&r| vec_mul_16_f2(r, &ml) as u64).collect();
                                            let bp: Vec<u64> = cp_ref.iter().map(|&r| vec_mul_16_f2(r, &mp) as u64).collect();
                                            let gl = bp_optimize_f2(16, &bl, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd, threads: 1 }).gate_count();
                                            let gp = bp_optimize_f2(16, &bp, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd ^ 0x55, threads: 1 }).gate_count();
                                            (gl, cur_cr, gp)
                                        }
                                        1 => {
                                            let mr = kron_4x4_f2(tx_yi, m);
                                            let mp = kron_4x4_f2(tx_xi, transp_gl4_f2(mi));
                                            let br: Vec<u64> = cr_ref.iter().map(|&r| vec_mul_16_f2(r, &mr) as u64).collect();
                                            let bp: Vec<u64> = cp_ref.iter().map(|&r| vec_mul_16_f2(r, &mp) as u64).collect();
                                            let gr = bp_optimize_f2(16, &br, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd, threads: 1 }).gate_count();
                                            let gp = bp_optimize_f2(16, &bp, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd ^ 0x55, threads: 1 }).gate_count();
                                            (cur_cl, gr, gp)
                                        }
                                        _ => {
                                            let ml = kron_4x4_f2(cur_x, m);
                                            let mr = kron_4x4_f2(transp_gl4_f2(mi), cur_z);
                                            let bl: Vec<u64> = cl_ref.iter().map(|&r| vec_mul_16_f2(r, &ml) as u64).collect();
                                            let br: Vec<u64> = cr_ref.iter().map(|&r| vec_mul_16_f2(r, &mr) as u64).collect();
                                            let gl = bp_optimize_f2(16, &bl, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd, threads: 1 }).gate_count();
                                            let gr = bp_optimize_f2(16, &br, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd ^ 0x55, threads: 1 }).gate_count();
                                            (gl, gr, cur_cp)
                                        }
                                    };
                                    let tot = ncl + ncr + ncp + p_tell;
                                    if local_best.map_or(true, |b| (tot, ncp) < (b.0, b.3)) {
                                        local_best = Some((tot, ncl, ncr, ncp, idx));
                                    }
                                }
                                local_best
                            }));
                        }
                        for h in hs {
                            if let Some(lb) = h.join().unwrap() {
                                if best_cand.map_or(true, |b| (lb.0, lb.3) < (b.0, b.3)) {
                                    best_cand = Some(lb);
                                }
                            }
                        }
                    });
                    if let Some((tot, ncl, ncr, ncp, idx)) = best_cand {
                        if tot < cur_tot {
                            let (m, mi) = gl4[idx];
                            match axis {
                                0 => { cur_x = m; cur_xi = mi; }
                                1 => { cur_z = m; cur_zi = mi; }
                                _ => { cur_y = m; cur_yi = mi; }
                            }
                            cur_cl = ncl;
                            cur_cr = ncr;
                            cur_cp = ncp;
                            cur_tot = tot;
                            improved_round = true;
                        }
                        if tot <= best_cob.load(Ordering::Relaxed) + 2 {
                            let (m, mi) = gl4[idx];
                            let (tx, txi, ty, tyi, tz, tzi) = match axis {
                                0 => (m, mi, cur_y, cur_yi, cur_z, cur_zi),
                                1 => (cur_x, cur_xi, cur_y, cur_yi, m, mi),
                                _ => (cur_x, cur_xi, m, mi, cur_z, cur_zi),
                            };
                            let (ml, mr, mp, clp, crp, cpp, nnz) =
                                eval_triple(tx, txi, ty, tyi, tz, tzi, pol_runs, rng.gen());
                            best_nnz.fetch_min(nnz, Ordering::Relaxed);
                            let ptot = clp.gate_count() + crp.gate_count() + cpp.gate_count() + p_tell;
                            if ptot < best_cob.load(Ordering::Relaxed) {
                                best_cob.store(ptot, Ordering::Relaxed);
                                save_winner(&ml, &mr, &mp, total_eval.load(Ordering::Relaxed), &clp, &crp, &cpp)?;
                            }
                        }
                    }
                }
                if !improved_round {
                    break;
                }
            }
            restarts += 1;
            let now_ms = start.elapsed().as_millis() as u64;
            if now_ms.saturating_sub(last_mv_ms.load(Ordering::Relaxed)) >= 30_000 {
                last_mv_ms.store(now_ms, Ordering::Relaxed);
                emit_iso_mv("running", start.elapsed().as_secs_f64(), best_cob.load(Ordering::Relaxed), total_eval.load(Ordering::Relaxed));
            }
            if restarts == 1 || (restarts & 31) == 0 {
                let el = start.elapsed().as_secs_f64();
                let ev = total_eval.load(Ordering::Relaxed);
                println!(
                    "COB-ISO-F2 cd progress: restarts={restarts} t={el:.1}s scored={ev} best_COB={} best_ONE_SHOT_N4={} cur_restart_tot={cur_tot}",
                    best_cob.load(Ordering::Relaxed),
                    core_tot + best_cob.load(Ordering::Relaxed)
                );
            }
        }
        if let Some(sp) = stop_path.as_deref() {
            if sp.exists() {
                stopped_by_a2 = true;
            }
        }
        let eval_tot = total_eval.load(Ordering::Relaxed);
        let el = start.elapsed().as_secs_f64();
        emit_iso_mv(if stopped_by_a2 { "stopped" } else { "completed" }, el, best_cob.load(Ordering::Relaxed), eval_tot);
        drop(publisher);
        println!(
            "COB-ISO-F2 done: mode=coord-descent restarts={restarts} t={el:.1}s scored={eval_tot} ({:.0}/s) best_COB={} best_ONE_SHOT_N4={} best_nnz={}",
            eval_tot as f64 / el.max(1e-6),
            best_cob.load(Ordering::Relaxed),
            core_tot + best_cob.load(Ordering::Relaxed),
            best_nnz.load(Ordering::Relaxed)
        );
        if stopped_by_a2 {
            std::process::exit(75);
        }
        return Ok(());
    }

    thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..nt {
            let cob_l_ref = &cob_l;
            let cob_r_ref = &cob_r;
            let cob_pt_ref = &cob_pt;
            let best_cob_ref = &best_cob;
            let best_nnz_ref = &best_nnz;
            let total_eval_ref = &total_eval;
            let stop_ref = &stop_flag;
            let save_lock_ref = &save_lock;
            let stop_path_ref = &stop_path;
            let pub_ref = &publisher;
            let last_mv_ms_ref = &last_mv_ms;
            handles.push(s.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul((tid as u64) + 1));
                let mut local_eval = 0usize;
                let mut bp_buf_l = vec![0u64; dl];
                let mut bp_buf_r = vec![0u64; dr];
                let mut bp_buf_p = vec![0u64; dp];
                let mut cur_x = [1u8, 2, 4, 8];
                let mut cur_y = [1u8, 2, 4, 8];
                let mut cur_z = [1u8, 2, 4, 8];
                let mut local_best_nnz = init_nnz;
                while !stop_ref.load(Ordering::Relaxed) {
                    if (local_eval & 0x3ff) == 0 {
                        if Instant::now() >= deadline {
                            stop_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                        if tid == 0 {
                            if let Some(sp) = stop_path_ref.as_deref() {
                                if sp.exists() {
                                    stop_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                    // Mix full random GL4^3 jumps with local elementary moves around low-nnz points.
                    let ((x, xi), (y, yi), (z, zi)) = if (local_eval & 3) == 0 {
                        (rand_gl4_f2(&mut rng), rand_gl4_f2(&mut rng), rand_gl4_f2(&mut rng))
                    } else {
                        let step = |m: [u8; 4], rng: &mut StdRng| -> ([u8; 4], [u8; 4]) {
                            let mut nm = m;
                            let r1 = rng.gen_range(0..4);
                            let mut r2 = rng.gen_range(0..4);
                            if r1 == r2 { r2 = (r2 + 1) & 3; }
                            nm[r1] ^= nm[r2];
                            let inv = inv_gl4_f2(nm).unwrap();
                            (nm, inv)
                        };
                        match rng.gen_range(0..3) {
                            0 => {
                                let (nx, nxi) = step(cur_x, &mut rng);
                                ((nx, nxi), (cur_y, inv_gl4_f2(cur_y).unwrap()), (cur_z, inv_gl4_f2(cur_z).unwrap()))
                            }
                            1 => {
                                let (ny, nyi) = step(cur_y, &mut rng);
                                ((cur_x, inv_gl4_f2(cur_x).unwrap()), (ny, nyi), (cur_z, inv_gl4_f2(cur_z).unwrap()))
                            }
                            _ => {
                                let (nz, nzi) = step(cur_z, &mut rng);
                                ((cur_x, inv_gl4_f2(cur_x).unwrap()), (cur_y, inv_gl4_f2(cur_y).unwrap()), (nz, nzi))
                            }
                        }
                    };
                    // Exact Brent invariance:
                    //   M_L = X kron Y,  M_R = Y^{-T} kron Z,  M_P = X^{-T} kron Z^{-T}.
                    let ml = kron_4x4_f2(x, y);
                    let mr = kron_4x4_f2(transp_gl4_f2(yi), z);
                    let mp = kron_4x4_f2(transp_gl4_f2(xi), transp_gl4_f2(zi));

                    let mut nnz = 0usize;
                    for (i, &row) in cob_l_ref.iter().enumerate() {
                        let v = vec_mul_16_f2(row, &ml);
                        bp_buf_l[i] = v as u64;
                        nnz += v.count_ones() as usize;
                    }
                    for (i, &row) in cob_r_ref.iter().enumerate() {
                        let v = vec_mul_16_f2(row, &mr);
                        bp_buf_r[i] = v as u64;
                        nnz += v.count_ones() as usize;
                    }
                    for (i, &row) in cob_pt_ref.iter().enumerate() {
                        let v = vec_mul_16_f2(row, &mp);
                        bp_buf_p[i] = v as u64;
                        nnz += v.count_ones() as usize;
                    }
                    local_eval += 1;

                    let cur_min_nnz = best_nnz_ref.load(Ordering::Relaxed);
                    // Always start from cur when nnz is tight; also escape occasionally.
                    if (nnz <= local_best_nnz + 8) || (local_eval & 0x7f) == 0 {
                        cur_x = x; cur_y = y; cur_z = z;
                        if nnz < local_best_nnz {
                            local_best_nnz = nnz;
                        }
                    }
                    // Screen BP on any low-nnz candidate (and periodically at moderate nnz so shared subexpressions aren't missed).
                    if nnz <= cur_min_nnz + 40 || ((local_eval & 0x3f) == 0 && nnz <= cur_min_nnz + 90) {
                        if nnz < cur_min_nnz {
                            best_nnz_ref.fetch_min(nnz, Ordering::Relaxed);
                        }
                        let screen_cfg = BpConfig { runs: 16, slack: 1, prob: 0.4, seed: rng.gen(), threads: 1 };
                        let cl_s = bp_optimize_f2(16, &bp_buf_l, &screen_cfg);
                        let cr_s = bp_optimize_f2(16, &bp_buf_r, &screen_cfg);
                        let cp_s = bp_optimize_f2(16, &bp_buf_p, &screen_cfg);
                        let tot = cl_s.gate_count() + cr_s.gate_count() + cp_s.gate_count() + p_tell;
                        if tot <= best_cob_ref.load(Ordering::Relaxed) + 2 {
                            let pol_cfg = BpConfig { runs: bp_runs.max(128), slack: 1, prob: 0.4, seed: rng.gen(), threads: 1 };
                            let cl_p = bp_optimize_f2(16, &bp_buf_l, &pol_cfg);
                            let cr_p = bp_optimize_f2(16, &bp_buf_r, &pol_cfg);
                            let cp_p = bp_optimize_f2(16, &bp_buf_p, &pol_cfg);
                            let ptot = cl_p.gate_count() + cr_p.gate_count() + cp_p.gate_count() + p_tell;
                            let prev = best_cob_ref.load(Ordering::Relaxed);
                            if ptot < prev {
                                let _g = save_lock_ref.lock().unwrap();
                                if ptot < best_cob_ref.load(Ordering::Relaxed) {
                                    best_cob_ref.store(ptot, Ordering::Relaxed);
                                    let n_now = total_eval_ref.load(Ordering::Relaxed) + local_eval;
                                    if let Err(e) = save_winner(&ml, &mr, &mp, n_now, &cl_p, &cr_p, &cp_p) {
                                        eprintln!("save_winner error: {e}");
                                    }
                                }
                            }
                        }
                    }
                    if (local_eval & 0x3fff) == 0 {
                        total_eval_ref.fetch_add(0x4000, Ordering::Relaxed);
                        if tid == 0 {
                            let now_ms = start.elapsed().as_millis() as u64;
                            if now_ms.saturating_sub(last_mv_ms_ref.load(Ordering::Relaxed)) >= 30_000 {
                                last_mv_ms_ref.store(now_ms, Ordering::Relaxed);
                                emit_cob_telemetry(
                                    pub_ref,
                                    "running",
                                    start.elapsed().as_secs_f64(),
                                    dl,
                                    rank,
                                    ql,
                                    qr,
                                    qp_t + (rank - dp),
                                    0,
                                    0,
                                    best_cob_ref.load(Ordering::Relaxed),
                                    total_eval_ref.load(Ordering::Relaxed),
                                    cn,
                                    cd,
                                    cf,
                                );
                            }
                        }
                    }
                }
                total_eval_ref.fetch_add(local_eval & 0x3fff, Ordering::Relaxed);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    if let Some(sp) = stop_path.as_deref() {
        if sp.exists() {
            stopped_by_a2 = true;
        }
    }
    let eval_tot = total_eval.load(Ordering::Relaxed);
    let el = start.elapsed().as_secs_f64();
    emit_iso_mv(if stopped_by_a2 { "stopped" } else { "completed" }, el, best_cob.load(Ordering::Relaxed), eval_tot);
    drop(publisher);
    println!(
        "COB-ISO-F2 done: t={el:.1}s iso={eval_tot} ({:.0}/s) best_COB={} best_ONE_SHOT_N4={} best_nnz={}",
        eval_tot as f64 / el.max(1e-6),
        best_cob.load(Ordering::Relaxed),
        core_tot + best_cob.load(Ordering::Relaxed),
        best_nnz.load(Ordering::Relaxed)
    );
    if stopped_by_a2 {
        std::process::exit(75);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bp_and_tellegen_roundtrip_f2() {
        // Random 12x8 F2 matrix
        let mut rng = StdRng::seed_from_u64(42);
        let targets: Vec<u64> = (0..12).map(|_| rng.gen_range(1u64..(1u64 << 8))).collect();
        let cfg = BpConfig { runs: 16, slack: 1, prob: 0.4, seed: 7, threads: 1 };
        let circ = bp_optimize_f2(8, &targets, &cfg);
        let slp = circ.to_slp_string();
        let st = verify_slp_text_f2(&slp, 8, &targets).unwrap();
        assert_eq!(st.total(), circ.gate_count());
        assert_eq!(st.scalings, 0);
        assert_eq!(st.unary_neg, 0);

        // Transpose targets (8 x 12)
        let mut t_rows = vec![0u64; 8];
        for (r, &m) in targets.iter().enumerate() {
            for c in 0..8 {
                if (m >> c) & 1 == 1 {
                    t_rows[c] |= 1u64 << r;
                }
            }
        }
        let tslp = circ.transpose_to_slp();
        let tst = verify_slp_text_f2(&tslp, 12, &t_rows).unwrap();
        // Tellegen bound: g + r - d
        assert!(tst.total() <= circ.gate_count() + 12 - 8);
    }

    #[test]
    fn update_dist_matches_bruteforce() {
        let n = 6;
        let mut dist = vec![0u8; 1 << n];
        for (v, d) in dist.iter_mut().enumerate().skip(1) {
            *d = (v.count_ones() as u8) - 1;
        }
        for s in [0b001011usize, 0b110100, 0b010101] {
            let mut want = dist.clone();
            for v in 0..(1 << n) {
                want[v] = want[v].min(dist[v ^ s].saturating_add(1));
            }
            update_dist_inplace(&mut dist, s);
            assert_eq!(dist, want);
        }
    }

    #[test]
    fn parse_and_verify_q_slp() {
        let mat = SmsMatrix::parse("2 3 R\n1 1 1/2\n1 2 -1/2\n2 1 1\n2 3 1\n0 0 0\n").unwrap();
        let tmp = std::env::temp_dir().join("ats_slp_test_q.slp");
        fs::write(&tmp, "o0:=(i0-i1)/2;\no1:=i0+i2;\n").unwrap();
        let st = verify_slp_file_q(&tmp, &mat).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(st, SlpStats { add_sub: 2, scalings: 1, unary_neg: 0 });
    }

    #[test]
    fn cob_f2_visualis_definition_and_measurement_validate() {
        let mut def = cob_f2_definition("cob-f2-test", "4x4:47 F2 CoB d=16", 16, 47, 124, "test");
        def["session"] = json!({
            "id": "cob-f2-session-test",
            "title": "4x4:47 F2 CoB d=16",
            "group_id": "cob-f2",
            "group_title": "4x4 F2 CoB"
        });
        mv_protocol::validate_definition(&def).unwrap();
        let m = json!({
            "protocol_version": 1,
            "experiment_id": "cob-f2-test",
            "measurement_id": telemetry::id(),
            "definition_version": 1,
            "observed_at": telemetry::now(),
            "status": "completed",
            "datasets": {
                "cob-progress-v1": [{
                    "time": telemetry::now(), "elapsed_s": 10.5,
                    "best_core": 148, "best_c": 179.0/31.0,
                    "best_l": 36, "best_r": 42, "best_p": 70,
                    "best_cob": 60, "best_one_shot": 208,
                    "bases_evaluated": 1200, "bases_per_s": 114.2
                }],
                "cob-kpis-v1": [{
                    "best_core": 148, "floor_core": 124, "gap_to_floor": 24,
                    "best_c": 179.0/31.0, "best_c_exact": "179/31",
                    "best_l": 36, "best_r": 42, "best_p": 70,
                    "best_cob": 60, "best_one_shot": 208,
                    "bases_evaluated": 1200, "bases_per_s": 114.2, "a2_run_id": ""
                }],
                "cob-legs-v1": [
                    {"leg": "L", "core_ops": 36, "floor_ops": 31, "gap_ops": 5, "cob_ops": 20},
                    {"leg": "R", "core_ops": 42, "floor_ops": 31, "gap_ops": 11, "cob_ops": 20},
                    {"leg": "P", "core_ops": 70, "floor_ops": 62, "gap_ops": 8, "cob_ops": 20}
                ]
            }
        });
        mv_protocol::validate_measurement(&m, &def).unwrap();
    }
}
