//! Additional pure-Rust algebraic & recombination utilities ported from RaD:
//! - `zero-diag`: project `w` input modes onto `k` (`wt->kt`, `uw->uk`, `sw->sk`, `ww->kk`, `wg->kg`)
//! - `proj-ug-rect`: project square `ugN` ZT schemes onto rectangular `ug{m}x{N}` across all `C(N, m)` subsets
//! - `ug-rect-lift`: exact mod-4 GF(2) ternary sign-lift for rectangular `ug(p, c)` in `small_fg` format
//! - `recomb`: uneven general and structure-aware block recombination with exact `prune_and_merge_terms`

use crate::algebra::{is_zero_token, pair_index_sym, parse_format_op_n, verify_any_text, BigRat, BigUint};
use anyhow::{bail, Context, Result};
use fmm::scheme::{Format, Kind, Ring, Scheme};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs,
    path::Path,
};

// ---------------------------------------------------------------------------
// 1. zero-diag: w -> k diagonal-zeroing projection (zero_diag_w_to_k.py)
// ---------------------------------------------------------------------------

pub fn zero_diag_text(text: &str, op: &str, n: usize, source_name: &str) -> Result<(String, String, usize)> {
    if op.len() != 2 || !op.contains('w') {
        bail!("op must contain 'w' (wt, uw, sw, ww, wg), got {op:?}");
    }
    let b = op.as_bytes();
    let (ka, kb) = if b[1] == b't' { (b[0] as char, b[0] as char) } else { (b[0] as char, b[1] as char) };
    let new_op: String = op.chars().map(|c| if c == 'w' { 'k' } else { c }).collect();
    let keep: Vec<bool> = (0..n)
        .flat_map(|lo| (lo..n).map(move |hi| lo != hi))
        .collect();
    let mut header = Vec::new();
    let mut out_terms = Vec::new();
    let mut is_f2 = false;
    let mut is_rational = false;
    let mut saw_shape = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with("# name=") || line.starts_with("# rank=") || line.starts_with("# source=") {
            continue;
        }
        if let Some(f) = line.trim_start_matches('#').trim().strip_prefix("field=") {
            let fv = f.trim();
            is_f2 = fv.eq_ignore_ascii_case("F2");
            is_rational = fv == "Q" || fv.starts_with("Q (");
            header.push(line.to_string());
            continue;
        }
        if line.starts_with("shape=") {
            saw_shape = true;
            header.push(format!("# source=diagonal-zeroing projection of {source_name} (D=0, ats zero-diag)"));
            header.push(format!("shape={new_op}{n}"));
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
                let mut alive = true;
                for (d, kind) in [ka, kb, 'g'].into_iter().enumerate() {
                    let drop_diag = d < 2 && kind == 'w';
                    if is_f2 && !rational {
                        let mask = u128::from_str_radix(facs[d].trim(), 16)
                            .with_context(|| format!("invalid F2 hex factor {:?}", facs[d]))?;
                        let out_mask = if drop_diag {
                            let mut nm = 0u128;
                            let mut dst = 0usize;
                            for (p, &k) in keep.iter().enumerate() {
                                if k {
                                    if (mask >> p) & 1 != 0 {
                                        nm |= 1u128 << dst;
                                    }
                                    dst += 1;
                                }
                            }
                            nm
                        } else {
                            mask
                        };
                        if out_mask == 0 {
                            alive = false;
                        }
                        res.push(format!("{out_mask:x}"));
                    } else if rational {
                        let mut cells: Vec<&str> = facs[d].split(',').map(str::trim).collect();
                        if drop_diag {
                            if cells.len() != keep.len() {
                                bail!("factor {d} has {} entries, expected {} for w{n}", cells.len(), keep.len());
                            }
                            cells = cells.into_iter().zip(&keep).filter(|&(_, &k)| k).map(|(c, _)| c).collect();
                        }
                        if cells.iter().all(|c| is_zero_token(c)) {
                            alive = false;
                        }
                        res.push(cells.join(","));
                    } else {
                        let mut cells: Vec<char> = facs[d].chars().collect();
                        if drop_diag {
                            if cells.len() != keep.len() {
                                bail!("factor {d} has {} chars, expected {} for w{n}", cells.len(), keep.len());
                            }
                            cells = cells.into_iter().zip(&keep).filter(|&(_, &k)| k).map(|(c, _)| c).collect();
                        }
                        if cells.iter().all(|&c| c == '0') {
                            alive = false;
                        }
                        res.push(cells.into_iter().collect());
                    }
                }
                if alive {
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
    for (i, t) in out_terms.iter().enumerate() {
        out.push_str(&format!("{i}: {t}\n"));
    }
    verify_any_text(&out).context("zero-diag output failed independent verification")?;
    Ok((out, format!("{new_op}{n}"), rank))
}

pub fn cmd_zero_diag(input: &Path, op: Option<&str>, n: Option<usize>, out: &Path) -> Result<()> {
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
    let (res, new_fmt, rank) = zero_diag_text(&text, &op_s, n_val, src_name)?;
    crate::core::atomic_write(out, res.as_bytes())?;
    println!("projected {op_s}{n_val} -> {new_fmt} (D=0): rank={rank} (verified OK) -> {}", out.display());
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. proj-ug-rect: project ugN ZT -> ug{m}x{N} (proj_ug_rect.py)
// ---------------------------------------------------------------------------

fn ut_idx(n: usize, i: usize, j: usize) -> usize {
    i * (2 * n - i - 1) / 2 + j
}

fn combinations(n: usize, m: usize, start: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if cur.len() == m {
        out.push(cur.clone());
        return;
    }
    let need = m - cur.len();
    for i in start..=(n - need) {
        cur.push(i);
        combinations(n, m, i + 1, cur, out);
        cur.pop();
    }
}

fn project_ug(terms: &[[Vec<char>; 3]], n: usize, idx: &[usize]) -> Vec<[String; 3]> {
    let m = idx.len();
    let mut pos = vec![0usize; n];
    for (k, &v) in idx.iter().enumerate() {
        pos[v] = k;
    }
    let na = m * (m + 1) / 2;
    let nb = m * n;
    let mut amap = Vec::with_capacity(na);
    for &i in idx {
        for &j in idx {
            if i <= j {
                amap.push((ut_idx(n, i, j), ut_idx(m, pos[i], pos[j])));
            }
        }
    }
    let mut rmap = Vec::with_capacity(nb);
    for &j in idx {
        for k in 0..n {
            rmap.push((j * n + k, pos[j] * n + k));
        }
    }
    let mut out = Vec::new();
    for t in terms {
        let mut fa = vec!['0'; na];
        let mut fb = vec!['0'; nb];
        let mut fc = vec!['0'; nb];
        for &(src, dst) in &amap {
            fa[dst] = t[0][src];
        }
        for &(src, dst) in &rmap {
            fb[dst] = t[1][src];
            fc[dst] = t[2][src];
        }
        if fa.iter().all(|&c| c == '0') || fb.iter().all(|&c| c == '0') || fc.iter().all(|&c| c == '0') {
            continue;
        }
        out.push([
            fa.into_iter().collect(),
            fb.into_iter().collect(),
            fc.into_iter().collect(),
        ]);
    }
    out
}

pub fn cmd_proj_ug_rect(input: &Path, m: usize, keep: usize, out_dir: &Path) -> Result<()> {
    let text = fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    let mut shape = None;
    let mut terms: Vec<[Vec<char>; 3]> = Vec::new();
    for raw in text.lines() {
        let s = raw.trim();
        if let Some(sh) = s.trim_start_matches('#').trim().strip_prefix("shape=") {
            shape = Some(sh.trim().to_string());
            continue;
        }
        if let Some((idx, body)) = s.split_once(':') {
            if idx.trim().parse::<usize>().is_ok() {
                let parts: Vec<&str> = body.split_whitespace().collect();
                if parts.len() != 3 {
                    bail!("expected 3 ZT factors in {s:?}");
                }
                let mut arr: [Vec<char>; 3] = Default::default();
                for d in 0..3 {
                    if !parts[d].chars().all(|c| matches!(c, '+' | '-' | '0')) {
                        bail!("proj-ug-rect supports pure ZT (+,-,0) schemes only");
                    }
                    arr[d] = parts[d].chars().collect();
                }
                terms.push(arr);
            }
        }
    }
    let sh = shape.context("missing shape= header")?;
    let (op, n) = parse_format_op_n(&sh)?;
    if op != "ug" {
        bail!("expected square ugN scheme, got {sh}");
    }
    if m == 0 || m >= n {
        bail!("need 1 <= m < n (got m={m}, n={n})");
    }
    let mut subsets = Vec::new();
    combinations(n, m, 0, &mut Vec::new(), &mut subsets);
    let mut results: Vec<(usize, Vec<usize>, Vec<[String; 3]>)> = subsets
        .into_iter()
        .map(|idx| {
            let p = project_ug(&terms, n, &idx);
            (p.len(), idx, p)
        })
        .collect();
    results.sort_by_key(|(r, idx, _)| (*r, idx.clone()));
    let naive = m * (m + 1) / 2 * n;
    let src_name = input.file_name().and_then(|s| s.to_str()).unwrap_or("input");
    println!(
        "# {src_name}: ug{n} rank {} -> ug{m}x{n} over {} subsets: min={}, median={}, max={} (naive={naive})",
        terms.len(),
        results.len(),
        results.first().map(|x| x.0).unwrap_or(0),
        results.get(results.len() / 2).map(|x| x.0).unwrap_or(0),
        results.last().map(|x| x.0).unwrap_or(0),
    );
    fs::create_dir_all(out_dir)?;
    let mut seen: HashSet<Vec<[String; 3]>> = HashSet::new();
    let mut kept = 0usize;
    for (rank, idx, mut p) in results {
        let mut key = p.clone();
        key.sort();
        if !seen.insert(key) {
            continue;
        }
        let idx_str: String = idx.iter().map(ToString::to_string).collect();
        let name = format!("ug{m}x{n}_r{rank}_proj_{idx_str}");
        let mut txt = format!(
            "# name={name}\n# rank={rank}\n# field=ZT\n# source=ats proj-ug-rect from {src_name} I={idx:?}\nshape=ug{m}x{n}\n"
        );
        for (i, [a, b, c]) in p.drain(..).enumerate() {
            txt.push_str(&format!("{i}: {a} {b} {c}\n"));
        }
        let parsed = Scheme::parse(&txt).map_err(anyhow::Error::msg)?;
        parsed.verify().map_err(anyhow::Error::msg)?;
        let path = out_dir.join(format!("{name}.zt.txt"));
        crate::core::atomic_write(&path, txt.as_bytes())?;
        println!("{rank}\tI={idx:?}\tok\t{}", path.display());
        kept += 1;
        if kept >= keep {
            break;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. ug-rect-lift: exact mod-4 GF(2) sign-lift for ug(p, c) (ug_rect_zt_lift.py)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct BitRow {
    words: Vec<u64>,
    rhs: u8,
}

impl BitRow {
    fn new(nwords: usize, rhs: u8) -> Self {
        Self { words: vec![0; nwords], rhs: rhs & 1 }
    }
    fn flip(&mut self, bit: usize) {
        self.words[bit / 64] ^= 1u64 << (bit % 64);
    }
    fn xor_with(&mut self, other: &Self) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a ^= *b;
        }
        self.rhs ^= other.rhs;
    }
    fn highest_bit(&self) -> Option<usize> {
        for (wi, &w) in self.words.iter().enumerate().rev() {
            if w != 0 {
                return Some(wi * 64 + (63 - w.leading_zeros() as usize));
            }
        }
        None
    }
}

fn ug_target_tensor(p: usize, c: usize) -> (usize, usize, usize, HashMap<(usize, usize, usize), i32>) {
    let (_, sc) = pair_index_sym(p);
    let da = sc.len();
    let db = p * c;
    let dc = p * c;
    let mut td = HashMap::new();
    for (ai, &(r, k)) in sc.iter().enumerate() {
        for col in 0..c {
            *td.entry((ai, k * c + col, r * c + col)).or_insert(0) += 1;
        }
    }
    (da, db, dc, td)
}

pub fn ug_rect_mod4_lift(p: usize, c: usize, f2_terms: &[[Vec<i8>; 3]]) -> Result<Vec<[Vec<i8>; 3]>> {
    let (_, _, _, td) = ug_target_tensor(p, c);
    let mut var_idx: HashMap<(usize, usize, usize), usize> = HashMap::new();
    let mut tc: HashMap<(usize, usize, usize), i32> = HashMap::new();
    let mut tri_map: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::new();

    for (ti, t) in f2_terms.iter().enumerate() {
        for (mi, vec) in t.iter().enumerate() {
            for (idx, &val) in vec.iter().enumerate() {
                if val != 0 {
                    let id = var_idx.len();
                    var_idx.insert((ti, mi, idx), id);
                }
            }
        }
        let ua: Vec<usize> = t[0].iter().enumerate().filter(|(_, &v)| v != 0).map(|(i, _)| i).collect();
        let vb: Vec<usize> = t[1].iter().enumerate().filter(|(_, &v)| v != 0).map(|(i, _)| i).collect();
        let wc: Vec<usize> = t[2].iter().enumerate().filter(|(_, &v)| v != 0).map(|(i, _)| i).collect();
        for &a in &ua {
            for &b in &vb {
                for &ci in &wc {
                    let k = (a, b, ci);
                    *tc.entry(k).or_insert(0) += 1;
                    tri_map.entry(k).or_default().push(ti);
                }
            }
        }
    }
    let nvars = var_idx.len();
    let nwords = nvars.div_ceil(64).max(1);
    let mut all_keys: BTreeSet<(usize, usize, usize)> = td.keys().copied().collect();
    all_keys.extend(tc.keys().copied());

    let mut piv: BTreeMap<usize, BitRow> = BTreeMap::new();
    for k in all_keys {
        let diff = tc.get(&k).copied().unwrap_or(0) - td.get(&k).copied().unwrap_or(0);
        if diff % 2 != 0 {
            bail!("input is not valid mod 2 at {k:?}: diff={diff}");
        }
        let mut row = BitRow::new(nwords, ((diff / 2) & 1) as u8);
        if let Some(ts) = tri_map.get(&k) {
            for &ti in ts {
                row.flip(var_idx[&(ti, 0, k.0)]);
                row.flip(var_idx[&(ti, 1, k.1)]);
                row.flip(var_idx[&(ti, 2, k.2)]);
            }
        }
        loop {
            match row.highest_bit() {
                Some(b) => {
                    if let Some(pr) = piv.get(&b) {
                        row.xor_with(pr);
                    } else {
                        piv.insert(b, row);
                        break;
                    }
                }
                None => {
                    if row.rhs != 0 {
                        bail!("mod-4 sign lift inconsistent for ug({p},{c})");
                    }
                    break;
                }
            }
        }
    }
    let mut x = vec![0u8; nvars];
    for (&b, row) in &piv {
        let mut val = row.rhs;
        for wi in 0..nwords {
            let mut w = row.words[wi];
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let idx = wi * 64 + tz;
                if idx != b {
                    val ^= x[idx];
                }
                w &= w - 1;
            }
        }
        x[b] = val;
    }
    let mut lifted = Vec::with_capacity(f2_terms.len());
    for (ti, t) in f2_terms.iter().enumerate() {
        let mut out_t: [Vec<i8>; 3] = Default::default();
        for d in 0..3 {
            out_t[d] = t[d]
                .iter()
                .enumerate()
                .map(|(i, &v)| if v == 0 { 0 } else if x[var_idx[&(ti, d, i)]] != 0 { -1 } else { 1 })
                .collect();
        }
        lifted.push(out_t);
    }
    // Exact verification over Z
    let mut tz: HashMap<(usize, usize, usize), i32> = HashMap::new();
    for t in &lifted {
        for (a, &va) in t[0].iter().enumerate().filter(|(_, &v)| v != 0) {
            for (b, &vb) in t[1].iter().enumerate().filter(|(_, &v)| v != 0) {
                let ab = va as i32 * vb as i32;
                for (ci, &vc) in t[2].iter().enumerate().filter(|(_, &v)| v != 0) {
                    *tz.entry((a, b, ci)).or_insert(0) += ab * vc as i32;
                }
            }
        }
    }
    let mut keys: HashSet<(usize, usize, usize)> = td.keys().copied().collect();
    keys.extend(tz.keys().copied());
    let mism = keys
        .into_iter()
        .filter(|k| td.get(k).copied().unwrap_or(0) != tz.get(k).copied().unwrap_or(0))
        .count();
    if mism != 0 {
        bail!("mod-4 lift failed exact Z verification: mismatches={mism}");
    }
    Ok(lifted)
}

pub fn cmd_ug_rect_lift(p: usize, c: usize, f2_in: &Path, out: &Path) -> Result<()> {
    let text = fs::read_to_string(f2_in).with_context(|| format!("reading {}", f2_in.display()))?;
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let hdr = lines.next().context("empty small_fg file")?;
    let shape_tok = hdr
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("shape="))
        .context("missing shape= in small_fg header")?;
    let dims: Vec<usize> = shape_tok
        .split('x')
        .map(|s| s.parse::<usize>().context("invalid shape dim"))
        .collect::<Result<_>>()?;
    if dims.len() != 3 {
        bail!("expected da x db x dc shape, got {shape_tok:?}");
    }
    let (exp_da, exp_db, exp_dc) = (p * (p + 1) / 2, p * c, p * c);
    if (dims[0], dims[1], dims[2]) != (exp_da, exp_db, exp_dc) {
        bail!("shape mismatch {:?} != ({exp_da}, {exp_db}, {exp_dc})", dims);
    }
    let mut terms = Vec::new();
    for line in lines {
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() != 3 {
            bail!("expected 3 '|' separated vectors in {line:?}");
        }
        let mut arr: [Vec<i8>; 3] = Default::default();
        for d in 0..3 {
            arr[d] = parts[d]
                .split(',')
                .map(|s| s.trim().parse::<i8>().context("invalid 0/1 entry"))
                .collect::<Result<_>>()?;
            if arr[d].len() != dims[d] {
                bail!("vector length mismatch in mode {d}");
            }
        }
        terms.push(arr);
    }
    let lifted = ug_rect_mod4_lift(p, c, &terms)?;
    let mut txt = format!(
        "# name=ug_{p}x{c}_r{}_zt\n# field=ZT\n# format=ug({p},{c})\nshape={exp_da}x{exp_db}x{exp_dc} rank={}\n",
        lifted.len(),
        lifted.len()
    );
    for (i, t) in lifted.iter().enumerate() {
        let enc = |v: &[i8]| -> String {
            v.iter()
                .map(|&x| match x { 1 => '+', -1 => '-', _ => '0' })
                .collect()
        };
        txt.push_str(&format!("{i}: {} {} {}\n", enc(&t[0]), enc(&t[1]), enc(&t[2])));
    }
    crate::core::atomic_write(out, txt.as_bytes())?;
    let nnz: usize = lifted.iter().flat_map(|t| t.iter()).flat_map(|v| v.iter()).filter(|&&x| x != 0).count();
    println!("wrote {}: ug({p},{c}) rank={} nnz={nnz} mismatches=0", out.display(), lifted.len());
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. recomb: uneven general & structure-aware recombination
//    (core engines of uneven_recomb.py + structured_recomb.py)
// ---------------------------------------------------------------------------

type SparseQ = BTreeMap<usize, BigRat>;
type QTerm = [SparseQ; 3];

fn add_q(m: &mut SparseQ, k: usize, v: BigRat) {
    if v.is_zero() {
        return;
    }
    let next = match m.get(&k) {
        Some(old) => old.add(&v),
        None => v,
    };
    if next.is_zero() {
        m.remove(&k);
    } else {
        m.insert(k, next);
    }
}

fn builtin_strassen_222() -> ([usize; 3], Vec<QTerm>) {
    let mk = |a: &[(usize, i64)], b: &[(usize, i64)], c: &[(usize, i64)]| -> QTerm {
        [
            a.iter().map(|&(i, v)| (i, BigRat::from_i64(v))).collect(),
            b.iter().map(|&(i, v)| (i, BigRat::from_i64(v))).collect(),
            c.iter().map(|&(i, v)| (i, BigRat::from_i64(v))).collect(),
        ]
    };
    (
        [2, 2, 2],
        vec![
            mk(&[(0, 1), (3, 1)], &[(0, 1), (3, 1)], &[(0, 1), (3, 1)]),
            mk(&[(2, 1), (3, 1)], &[(0, 1)], &[(2, 1), (3, -1)]),
            mk(&[(0, 1)], &[(1, 1), (3, -1)], &[(1, 1), (3, 1)]),
            mk(&[(3, 1)], &[(2, 1), (0, -1)], &[(0, 1), (2, 1)]),
            mk(&[(0, 1), (1, 1)], &[(3, 1)], &[(0, -1), (1, 1)]),
            mk(&[(2, 1), (0, -1)], &[(0, 1), (1, 1)], &[(3, 1)]),
            mk(&[(1, 1), (3, -1)], &[(2, 1), (3, 1)], &[(0, 1)]),
        ],
    )
}

fn builtin_winograd_222() -> ([usize; 3], Vec<QTerm>) {
    let mk = |a: &[(usize, i64)], b: &[(usize, i64)], c: &[(usize, i64)]| -> QTerm {
        [
            a.iter().map(|&(i, v)| (i, BigRat::from_i64(v))).collect(),
            b.iter().map(|&(i, v)| (i, BigRat::from_i64(v))).collect(),
            c.iter().map(|&(i, v)| (i, BigRat::from_i64(v))).collect(),
        ]
    };
    (
        [2, 2, 2],
        vec![
            mk(&[(0, 1)], &[(0, 1)], &[(0, 1), (1, 1), (2, 1), (3, 1)]),
            mk(&[(1, 1)], &[(2, 1)], &[(0, 1)]),
            mk(&[(0, 1), (1, 1), (2, -1), (3, -1)], &[(3, 1)], &[(1, 1)]),
            mk(&[(3, 1)], &[(0, 1), (1, -1), (2, -1), (3, 1)], &[(2, -1)]),
            mk(&[(2, 1), (3, 1)], &[(0, -1), (1, 1)], &[(1, 1), (3, 1)]),
            mk(&[(0, -1), (2, 1), (3, 1)], &[(0, 1), (1, -1), (3, 1)], &[(1, 1), (2, 1), (3, 1)]),
            mk(&[(0, 1), (2, -1)], &[(1, -1), (3, 1)], &[(2, 1), (3, 1)]),
        ],
    )
}

fn load_general_scheme_file(path: &Path) -> Result<([usize; 3], Vec<QTerm>)> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut dims = None;
    let mut terms = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        let hdr = line.trim_start_matches('#').trim();
        if let Some(sh) = hdr.strip_prefix("shape=") {
            let parts: Vec<usize> = sh
                .split_whitespace()
                .next()
                .unwrap_or("")
                .split('x')
                .map(|s| s.parse::<usize>().context("invalid shape dim"))
                .collect::<Result<_>>()?;
            if parts.len() != 3 {
                bail!("expected MxKxP shape in {}, got {sh}", path.display());
            }
            dims = Some([parts[0], parts[1], parts[2]]);
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let body = line.split_once(':').map(|(_, r)| r.trim()).unwrap_or(line);
        let rational = body.contains('|');
        let facs: Vec<&str> = if rational {
            body.split('|').map(str::trim).collect()
        } else {
            body.split_whitespace().collect()
        };
        if facs.len() != 3 {
            continue;
        }
        let mut arr: QTerm = Default::default();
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
                        _ => bail!("invalid ZT character {ch:?} in {}", path.display()),
                    }
                }
            }
        }
        terms.push(arr);
    }
    Ok((dims.context("missing shape= header")?, terms))
}

fn naive_general(m: usize, k: usize, p: usize) -> Vec<QTerm> {
    let mut out = Vec::with_capacity(m * k * p);
    for i in 0..m {
        for j in 0..k {
            for l in 0..p {
                let mut u = BTreeMap::new();
                let mut v = BTreeMap::new();
                let mut w = BTreeMap::new();
                u.insert(i * k + j, BigRat::one());
                v.insert(j * p + l, BigRat::one());
                w.insert(i * p + l, BigRat::one());
                out.push([u, v, w]);
            }
        }
    }
    out
}

fn canon_vec(v: &SparseQ) -> (Vec<(usize, BigRat)>, BigRat) {
    let (&_, scale) = v.iter().next().expect("nonempty factor");
    let norm = v.iter().map(|(&i, c)| (i, c.div(scale))).collect();
    (norm, scale.clone())
}

fn clear_den(items: &[(usize, BigRat)]) -> (SparseQ, BigRat) {
    let mut lcm = BigUint::from_u128(1);
    for (_, c) in items {
        lcm = BigRat::lcm_den(&lcm, &c.den);
    }
    let lf = BigRat::from_uint(lcm);
    let d: SparseQ = items.iter().map(|(i, c)| (*i, c.mul(&lf))).collect();
    (d, BigRat::one().div(&lf))
}

pub fn prune_and_merge_terms(terms: Vec<QTerm>) -> (Vec<QTerm>, usize, usize) {
    let before = terms.len();
    let mut cur: Vec<QTerm> = terms
        .into_iter()
        .filter(|t| !t[0].is_empty() && !t[1].is_empty() && !t[2].is_empty())
        .collect();
    let dropped_zero = before - cur.len();
    let mut merged = 0usize;
    let mut changed = true;
    while changed {
        changed = false;
        for free_mode in [2usize, 1, 0] {
            let other: Vec<usize> = [0, 1, 2].into_iter().filter(|&x| x != free_mode).collect();
            let (m1, m2) = (other[0], other[1]);
            let mut groups: BTreeMap<(Vec<(usize, BigRat)>, Vec<(usize, BigRat)>), Vec<(SparseQ, BigRat)>> =
                BTreeMap::new();
            for t in &cur {
                let (k1, s1) = canon_vec(&t[m1]);
                let (k2, s2) = canon_vec(&t[m2]);
                groups.entry((k1, k2)).or_default().push((t[free_mode].clone(), s1.mul(&s2)));
            }
            if groups.values().any(|g| g.len() > 1) {
                let mut nxt = Vec::new();
                for ((k1, k2), entries) in groups {
                    if entries.len() > 1 {
                        merged += entries.len() - 1;
                        changed = true;
                    }
                    let mut acc = BTreeMap::new();
                    for (vec, sc) in entries {
                        for (idx, val) in vec {
                            add_q(&mut acc, idx, val.mul(&sc));
                        }
                    }
                    if acc.is_empty() {
                        merged += 1;
                        changed = true;
                        continue;
                    }
                    let (d1, inv1) = clear_den(&k1);
                    let (d2, inv2) = clear_den(&k2);
                    let sf = inv1.mul(&inv2);
                    let acc: SparseQ = acc.into_iter().map(|(i, c)| (i, c.mul(&sf))).collect();
                    let mut tnew: QTerm = Default::default();
                    tnew[m1] = d1;
                    tnew[m2] = d2;
                    tnew[free_mode] = acc;
                    nxt.push(tnew);
                }
                cur = nxt;
            }
        }
    }
    (cur, dropped_zero, merged)
}

fn format_q_scheme(shape: &str, terms: &[QTerm], comment: &str, dims: [usize; 3]) -> String {
    let is_zt = terms.iter().all(|t| t.iter().all(|v| v.values().all(BigRat::is_zt)));
    let mut s = format!(
        "# {comment}\n# rank={}\n# field={}\nshape={shape}\n",
        terms.len(),
        if is_zt { "ZT" } else { "Q" }
    );
    for (idx, t) in terms.iter().enumerate() {
        if is_zt {
            let parts: Vec<String> = (0..3)
                .map(|d| {
                    (0..dims[d])
                        .map(|i| match t[d].get(&i).and_then(BigRat::to_i64).unwrap_or(0) {
                            1 => '+',
                            -1 => '-',
                            _ => '0',
                        })
                        .collect()
                })
                .collect();
            s.push_str(&format!("{idx}: {}\n", parts.join(" ")));
        } else {
            let parts: Vec<String> = (0..3)
                .map(|d| {
                    (0..dims[d])
                        .map(|i| t[d].get(&i).map(ToString::to_string).unwrap_or_else(|| "0".to_string()))
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .collect();
            s.push_str(&format!("{idx}: {}\n", parts.join(" | ")));
        }
    }
    s
}

fn parse_parts(s: &str, expected: usize) -> Result<Vec<usize>> {
    let parts: Vec<usize> = s
        .split(',')
        .map(|t| t.trim().parse::<usize>().context("invalid partition size"))
        .collect::<Result<_>>()?;
    if parts.len() != expected || parts.iter().any(|&x| x == 0) {
        bail!("expected {expected} positive partition sizes in {s:?}");
    }
    Ok(parts)
}

fn kind_from_char(ch: char) -> Result<Kind> {
    match ch {
        'g' => Ok(Kind::G),
        'u' => Ok(Kind::U),
        'l' => Ok(Kind::L),
        's' => Ok(Kind::S),
        'w' => Ok(Kind::W),
        'k' => Ok(Kind::K),
        _ => bail!("unsupported matrix kind {ch:?}"),
    }
}

fn kind_transpose(k: Kind) -> Kind {
    match k {
        Kind::U => Kind::L,
        Kind::L => Kind::U,
        other => other,
    }
}

fn classify_outer_factor(mat: &BTreeMap<(usize, usize), BigRat>, kind: Kind, transp: bool) -> (BTreeMap<(usize, usize), BigRat>, Kind, bool) {
    let eff = if transp { kind_transpose(kind) } else { kind };
    let kept: BTreeMap<(usize, usize), BigRat> = match eff {
        Kind::U => mat.iter().filter(|(&(i, j), v)| i <= j && !v.is_zero()).map(|(&k, v)| (k, v.clone())).collect(),
        Kind::L => mat.iter().filter(|(&(i, j), v)| i >= j && !v.is_zero()).map(|(&k, v)| (k, v.clone())).collect(),
        _ => mat.iter().filter(|(_, v)| !v.is_zero()).map(|(&k, v)| (k, v.clone())).collect(),
    };
    if kept.is_empty() {
        return (kept, eff, true);
    }
    if kept.keys().all(|&(i, j)| i == j) {
        return (kept, eff, false);
    }
    match eff {
        Kind::G => (kept, Kind::G, false),
        Kind::U | Kind::L => (kept, Kind::G, false),
        Kind::S | Kind::K | Kind::W => {
            let is_sym = kept.iter().all(|(&(i, j), v)| kept.get(&(j, i)) == Some(v));
            let is_skew = kept.iter().all(|(&(i, j), v)| i != j && kept.get(&(j, i)).map(BigRat::neg).as_ref() == Some(v));
            let has_diag = kept.keys().any(|&(i, j)| i == j);
            let out_k = if is_sym {
                eff
            } else if is_skew {
                match eff {
                    Kind::S => Kind::K,
                    _ => Kind::S,
                }
            } else {
                Kind::G
            };
            let out_k = if out_k == Kind::W && !has_diag { Kind::K } else { out_k };
            (kept, out_k, false)
        }
    }
}

fn load_outer(name: &str) -> Result<([usize; 3], Vec<QTerm>)> {
    match name {
        "strassen" => Ok(builtin_strassen_222()),
        "winograd" => Ok(builtin_winograd_222()),
        other => load_general_scheme_file(Path::new(other)),
    }
}

fn load_inner_general(inner_dir: Option<&Path>, m: usize, k: usize, p: usize) -> Result<Vec<QTerm>> {
    if let Some(dir) = inner_dir {
        let pth = dir.join(format!("{m}x{k}x{p}.scheme.txt"));
        if pth.is_file() {
            let (sh, t) = load_general_scheme_file(&pth)?;
            if sh == [m, k, p] {
                return Ok(t);
            }
        }
    }
    Ok(naive_general(m, k, p))
}

fn offsets(parts: &[usize]) -> Vec<usize> {
    let mut off = Vec::with_capacity(parts.len());
    let mut s = 0usize;
    for &p in parts {
        off.push(s);
        s += p;
    }
    off
}

fn verify_general_exact(dims: [usize; 3], terms: &[QTerm]) -> Result<()> {
    let [m, k, p] = dims;
    let mut got: HashMap<(usize, usize, usize), BigRat> = HashMap::new();
    for t in terms {
        for (&a, ca) in &t[0] {
            for (&b, cb) in &t[1] {
                let ab = ca.mul(cb);
                for (&c, cc) in &t[2] {
                    let e = got.entry((a, b, c)).or_insert_with(BigRat::zero);
                    *e = e.add(&ab.mul(cc));
                }
            }
        }
    }
    let mut want: HashMap<(usize, usize, usize), i64> = HashMap::new();
    for i in 0..m {
        for j in 0..k {
            for l in 0..p {
                want.insert((i * k + j, j * p + l, i * p + l), 1);
            }
        }
    }
    let mut keys: HashSet<(usize, usize, usize)> = want.keys().copied().collect();
    keys.extend(got.keys().copied());
    for key in keys {
        let w = BigRat::from_i64(want.get(&key).copied().unwrap_or(0));
        let g = got.get(&key).cloned().unwrap_or_else(BigRat::zero);
        if w != g {
            bail!("general MM verification failed at {key:?}: want={w}, got={g}");
        }
    }
    Ok(())
}

pub fn cmd_recomb(
    mode: &str,
    outer_name: &str,
    op: Option<&str>,
    m_parts_s: &str,
    k_parts_s: &str,
    p_parts_s: &str,
    inner_dir: Option<&Path>,
    out: &Path,
) -> Result<()> {
    let (outer_shape, outer_terms) = load_outer(outer_name)?;
    let [no, ko, po] = outer_shape;
    let m_parts = parse_parts(m_parts_s, no)?;
    let k_parts = parse_parts(k_parts_s, ko)?;
    let p_parts = parse_parts(p_parts_s, po)?;
    let m_off = offsets(&m_parts);
    let k_off = offsets(&k_parts);
    let p_off = offsets(&p_parts);

    match mode {
        "general" => {
            let (big_m, big_k, big_p): (usize, usize, usize) =
                (m_parts.iter().sum(), k_parts.iter().sum(), p_parts.iter().sum());
            let mut raw = Vec::new();
            for t in &outer_terms {
                let oa: Vec<(usize, usize, &BigRat)> = t[0].iter().map(|(&i, v)| (i / ko, i % ko, v)).collect();
                let ob: Vec<(usize, usize, &BigRat)> = t[1].iter().map(|(&i, v)| (i / po, i % po, v)).collect();
                let oc: Vec<(usize, usize, &BigRat)> = t[2].iter().map(|(&i, v)| (i / po, i % po, v)).collect();
                let ma = oa.iter().map(|&(i, _, _)| m_parts[i]).max().unwrap_or(0);
                let mc = oc.iter().map(|&(i, _, _)| m_parts[i]).max().unwrap_or(0);
                let ka = oa.iter().map(|&(_, j, _)| k_parts[j]).max().unwrap_or(0);
                let kb = ob.iter().map(|&(j, _, _)| k_parts[j]).max().unwrap_or(0);
                let pb = ob.iter().map(|&(_, l, _)| p_parts[l]).max().unwrap_or(0);
                let pc = oc.iter().map(|&(_, l, _)| p_parts[l]).max().unwrap_or(0);
                let (bm, bk, bp) = (ma.min(mc), ka.min(kb), pb.min(pc));
                if bm == 0 || bk == 0 || bp == 0 {
                    continue;
                }
                let inner = load_inner_general(inner_dir, bm, bk, bp)?;
                for it in inner {
                    let (mut gu, mut gv, mut gw) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
                    for (&idx, val) in &it[0] {
                        let (r, s) = (idx / bk, idx % bk);
                        for &(bi, bj, oval) in &oa {
                            if r < m_parts[bi] && s < k_parts[bj] {
                                add_q(&mut gu, (m_off[bi] + r) * big_k + (k_off[bj] + s), oval.mul(val));
                            }
                        }
                    }
                    for (&idx, val) in &it[1] {
                        let (s, c) = (idx / bp, idx % bp);
                        for &(bj, bl, oval) in &ob {
                            if s < k_parts[bj] && c < p_parts[bl] {
                                add_q(&mut gv, (k_off[bj] + s) * big_p + (p_off[bl] + c), oval.mul(val));
                            }
                        }
                    }
                    for (&idx, val) in &it[2] {
                        let (r, c) = (idx / bp, idx % bp);
                        for &(bi, bl, oval) in &oc {
                            if r < m_parts[bi] && c < p_parts[bl] {
                                add_q(&mut gw, (m_off[bi] + r) * big_p + (p_off[bl] + c), oval.mul(val));
                            }
                        }
                    }
                    if !gu.is_empty() && !gv.is_empty() && !gw.is_empty() {
                        raw.push([gu, gv, gw]);
                    }
                }
            }
            let (terms, dropped, merged) = prune_and_merge_terms(raw);
            verify_general_exact([big_m, big_k, big_p], &terms)?;
            let txt = format_q_scheme(
                &format!("{big_m}x{big_k}x{big_p}"),
                &terms,
                &format!("ats recomb general outer={outer_name} m={m_parts:?} k={k_parts:?} p={p_parts:?}"),
                [big_m * big_k, big_k * big_p, big_m * big_p],
            );
            crate::core::atomic_write(out, txt.as_bytes())?;
            println!(
                "recomb general {big_m}x{big_k}x{big_p}: rank={} (dropped_zero={dropped}, merged={merged}, verified OK) -> {}",
                terms.len(),
                out.display()
            );
            Ok(())
        }
        "struct" => {
            let op = op.context("--op is required for --mode struct")?;
            if op.len() != 2 {
                bail!("invalid structured op {op:?}");
            }
            let b = op.as_bytes();
            let ka_op = kind_from_char(b[0] as char)?;
            let transp_b = b[1] == b't';
            let kb_op = if transp_b { ka_op } else { kind_from_char(b[1] as char)? };
            let triu_out = transp_b || op == "uu";
            let big_n: usize = m_parts.iter().sum();
            let k_sum: usize = k_parts.iter().sum();
            let p_sum: usize = p_parts.iter().sum();
            if k_sum != big_n || p_sum != big_n {
                bail!("structured recombination requires sum(m)=sum(k)=sum(p)=N (got {big_n}, {k_sum}, {p_sum})");
            }
            let mut raw = Vec::new();
            for t in &outer_terms {
                let u_m: BTreeMap<(usize, usize), BigRat> = t[0].iter().map(|(&i, v)| ((i / ko, i % ko), v.clone())).collect();
                let v_m: BTreeMap<(usize, usize), BigRat> = t[1].iter().map(|(&i, v)| ((i / po, i % po), v.clone())).collect();
                let w_m: BTreeMap<(usize, usize), BigRat> = t[2].iter().map(|(&i, v)| ((i / po, i % po), v.clone())).collect();
                let (u_k, _, dead_u) = if ka_op == Kind::G { (u_m.clone(), Kind::G, u_m.is_empty()) } else { classify_outer_factor(&u_m, ka_op, false) };
                let (v_k, _, dead_v) = if kb_op == Kind::G { (v_m.clone(), Kind::G, v_m.is_empty()) } else { classify_outer_factor(&v_m, kb_op, transp_b) };
                let w_k: BTreeMap<(usize, usize), BigRat> = if triu_out {
                    w_m.into_iter().filter(|&((i, l), _)| i <= l).collect()
                } else {
                    w_m
                };
                if dead_u || dead_v || w_k.is_empty() {
                    continue;
                }
                let ma = u_k.keys().map(|&(i, _)| m_parts[i]).max().unwrap_or(0);
                let ka_sz = u_k.keys().map(|&(_, j)| k_parts[j]).max().unwrap_or(0);
                let kb_sz = v_k.keys().map(|&(j, _)| k_parts[j]).max().unwrap_or(0);
                let pb = v_k.keys().map(|&(_, l)| p_parts[l]).max().unwrap_or(0);
                let mc = w_k.keys().map(|&(i, _)| m_parts[i]).max().unwrap_or(0);
                let pc = w_k.keys().map(|&(_, l)| p_parts[l]).max().unwrap_or(0);
                let (bm, bk, bp) = (ma.min(mc), ka_sz.min(kb_sz), pb.min(pc));
                if bm == 0 || bk == 0 || bp == 0 {
                    continue;
                }
                // Inner exact general multiplication mapped through global structured packing
                let inner = load_inner_general(inner_dir, bm, bk, bp)?;
                for it in inner {
                    let (mut gu, mut gv, mut gw) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
                    for (&idx, iv) in &it[0] {
                        let (r, s) = (idx / bk, idx % bk);
                        for (&(bi, bj), ov) in &u_k {
                            if r < m_parts[bi] && s < k_parts[bj] {
                                if let Some((pidx, sign)) = ka_op.pol(big_n, m_off[bi] + r, k_off[bj] + s) {
                                    add_q(&mut gu, pidx, ov.mul(iv).mul(&BigRat::from_i64(sign as i64)));
                                }
                            }
                        }
                    }
                    for (&idx, iv) in &it[1] {
                        let (s, c) = (idx / bp, idx % bp);
                        for (&(bj, bl), ov) in &v_k {
                            if s < k_parts[bj] && c < p_parts[bl] {
                                let (br, bc) = if transp_b {
                                    (p_off[bl] + c, k_off[bj] + s)
                                } else {
                                    (k_off[bj] + s, p_off[bl] + c)
                                };
                                if let Some((pidx, sign)) = kb_op.pol(big_n, br, bc) {
                                    add_q(&mut gv, pidx, ov.mul(iv).mul(&BigRat::from_i64(sign as i64)));
                                }
                            }
                        }
                    }
                    for (&idx, iv) in &it[2] {
                        let (r, c) = (idx / bp, idx % bp);
                        for (&(bi, bl), ov) in &w_k {
                            if r < m_parts[bi] && c < p_parts[bl] {
                                let (gr, gc) = (m_off[bi] + r, p_off[bl] + c);
                                let out_idx = if triu_out {
                                    if gr > gc { continue; }
                                    ut_idx(big_n, gr, gc)
                                } else {
                                    gr * big_n + gc
                                };
                                add_q(&mut gw, out_idx, ov.mul(iv));
                            }
                        }
                    }
                    if !gu.is_empty() && !gv.is_empty() && !gw.is_empty() {
                        raw.push([gu, gv, gw]);
                    }
                }
            }
            let (terms, dropped, merged) = prune_and_merge_terms(raw);
            let shape = format!("{op}{big_n}");
            let dims = Format::parse(&shape).map_err(anyhow::Error::msg)?.dims();
            let txt = format_q_scheme(
                &shape,
                &terms,
                &format!("ats recomb struct op={op} outer={outer_name} m={m_parts:?} k={k_parts:?} p={p_parts:?}"),
                dims,
            );
            verify_any_text(&txt).context("recombined structured scheme failed independent verification")?;
            crate::core::atomic_write(out, txt.as_bytes())?;
            println!(
                "recomb struct {shape}: rank={} (dropped_zero={dropped}, merged={merged}, verified OK) -> {}",
                terms.len(),
                out.display()
            );
            Ok(())
        }
        other => bail!("--mode must be 'general' or 'struct' (got {other:?})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_diag_all_w_families() {
        for (op, n) in [("wt", 4), ("uw", 4), ("sw", 4), ("ww", 4), ("wg", 4)] {
            let s = Scheme::naive_in(Format::parse(&format!("{op}{n}")).unwrap(), Ring::ZT);
            let (out, new_fmt, rank) = zero_diag_text(&s.to_text(op, "test"), op, n, "test").unwrap();
            let want_op: String = op.chars().map(|c| if c == 'w' { 'k' } else { c }).collect();
            assert_eq!(new_fmt, format!("{want_op}{n}"));
            let want_rank = Scheme::naive_in(Format::parse(&new_fmt).unwrap(), Ring::ZT).rank();
            assert_eq!(rank, want_rank);
            assert!(verify_any_text(&out).is_ok());
        }
    }

    #[test]
    fn proj_ug_roundtrip() {
        let s = Scheme::naive_in(Format::parse("ug4").unwrap(), Ring::ZT);
        let mut terms = Vec::new();
        for line in s.to_text("ug4", "test").lines() {
            if let Some((idx, body)) = line.split_once(':') {
                if idx.trim().parse::<usize>().is_ok() {
                    let p: Vec<&str> = body.split_whitespace().collect();
                    terms.push([p[0].chars().collect(), p[1].chars().collect(), p[2].chars().collect()]);
                }
            }
        }
        let proj = project_ug(&terms, 4, &[0, 1, 2]);
        assert_eq!(proj.len(), 3 * 4 / 2 * 4);
    }

    #[test]
    fn ug_rect_lift_trivial() {
        let (da, db, dc, td) = ug_target_tensor(2, 2);
        let mut f2_terms = Vec::new();
        for (a, b, c) in td.keys().copied() {
            let mut u = vec![0i8; da];
            let mut v = vec![0i8; db];
            let mut w = vec![0i8; dc];
            u[a] = 1; v[b] = 1; w[c] = 1;
            f2_terms.push([u, v, w]);
        }
        let lifted = ug_rect_mod4_lift(2, 2, &f2_terms).unwrap();
        assert_eq!(lifted.len(), 6);
    }

    #[test]
    fn recomb_general_and_struct_strassen() {
        verify_general_exact([2, 2, 2], &builtin_strassen_222().1).unwrap();
        verify_general_exact([2, 2, 2], &builtin_winograd_222().1).unwrap();
        let tmp = std::env::temp_dir().join(format!("ats-recomb-{}", crate::telemetry::id()));
        fs::create_dir_all(&tmp).unwrap();
        let g_out = tmp.join("g444.scheme.txt");
        cmd_recomb("general", "strassen", None, "2,2", "2,2", "2,2", None, &g_out).unwrap();
        let s_out = tmp.join("st4.scheme.txt");
        cmd_recomb("struct", "strassen", Some("st"), "2,2", "2,2", "2,2", None, &s_out).unwrap();
        let (_, r, _) = verify_any_text(&fs::read_to_string(&s_out).unwrap()).unwrap();
        assert!(r <= 49);
        let u_out = tmp.join("uu5.scheme.txt");
        cmd_recomb("struct", "winograd", Some("uu"), "2,3", "2,3", "2,3", None, &u_out).unwrap();
        let (_, ur, _) = verify_any_text(&fs::read_to_string(&u_out).unwrap()).unwrap();
        assert!(ur > 0);
        fs::remove_dir_all(tmp).unwrap();
    }
}
