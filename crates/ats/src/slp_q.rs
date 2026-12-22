//! Pure-Rust signed Greedy-Intersections + Exact Sub-row Peeling linear-SLP optimizer
//! over exact integers (and dyadic Z[1/2] matrices), with zero-unary-negation tracking
//! and exact BigRat verification.

use crate::algebra::BigRat;
use crate::slp::SmsMatrix;
use anyhow::{bail, Context, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[derive(Clone, Debug)]
struct Gate {
    a: usize,
    b: usize,
    /// +1 for a + b, -1 for a - b.
    sign: i8,
}

#[derive(Clone, Debug)]
struct QCircuit {
    n_in: usize,
    gates: Vec<Gate>,
    /// For each target row: (signal_id, sign in {+1, -1}).
    outputs: Vec<(usize, i8)>,
    /// Optional per-output power-of-two shift exponent: output = 2^shift * signal.
    out_shifts: Vec<i32>,
}

impl QCircuit {
    fn gate_count(&self) -> usize {
        let adds = self.gates.len();
        let shifts = self.out_shifts.iter().filter(|&&s| s != 0).count();
        adds + shifts
    }

    fn unary_neg_count(&self) -> usize {
        self.outputs.iter().filter(|&&(_, s)| s < 0).count()
    }

    /// Prune unreachable gates and emit valid PLinOpt `.slp` syntax.
    fn prune_and_format(&self, allow_row_sign: bool) -> (String, usize, usize, usize, Vec<i8>) {
        let n_in = self.n_in;
        let mut needed = vec![false; n_in + self.gates.len()];
        for &(sig, _) in &self.outputs {
            if sig < needed.len() {
                needed[sig] = true;
            }
        }
        for i in (0..self.gates.len()).rev() {
            if needed[n_in + i] {
                needed[self.gates[i].a] = true;
                needed[self.gates[i].b] = true;
            }
        }
        let mut remap = vec![usize::MAX; n_in + self.gates.len()];
        for i in 0..n_in {
            remap[i] = i;
        }
        let mut used_gates = Vec::new();
        for (i, g) in self.gates.iter().enumerate() {
            if needed[n_in + i] {
                remap[n_in + i] = n_in + used_gates.len();
                used_gates.push(Gate { a: remap[g.a], b: remap[g.b], sign: g.sign });
            }
        }

        // Count how many outputs directly reference each pruned gate (to name output gates `o{k}` when unique).
        let mut out_name_for_sig: HashMap<usize, usize> = HashMap::new();
        let mut out_signs = Vec::with_capacity(self.outputs.len());
        let mut lines = Vec::new();
        let var_name = |sig: usize, map: &HashMap<usize, usize>| -> String {
            if sig < n_in {
                format!("i{sig}")
            } else if let Some(&oi) = map.get(&sig) {
                format!("o{oi}")
            } else {
                format!("t{}", sig - n_in)
            }
        };

        // Only fold gate directly into `o{k}` if exact sign (+1) and zero shift and first output using it.
        for (oi, &(orig_sig, sgn)) in self.outputs.iter().enumerate() {
            let sig = remap[orig_sig];
            let sh = self.out_shifts.get(oi).copied().unwrap_or(0);
            let eff_sgn = if allow_row_sign { 1 } else { sgn };
            if sig >= n_in && sh == 0 && eff_sgn > 0 && !out_name_for_sig.contains_key(&sig) {
                out_name_for_sig.insert(sig, oi);
            }
        }

        let mut shifts_cnt = 0usize;
        let mut unary_cnt = 0usize;
        for (i, g) in used_gates.iter().enumerate() {
            let sig = n_in + i;
            let lhs = var_name(sig, &out_name_for_sig);
            let a = var_name(g.a, &out_name_for_sig);
            let b = var_name(g.b, &out_name_for_sig);
            let op = if g.sign >= 0 { '+' } else { '-' };
            lines.push(format!("{lhs}:={a}{op}{b};"));
        }

        for (oi, &(orig_sig, sgn)) in self.outputs.iter().enumerate() {
            let sig = remap[orig_sig];
            let sh = self.out_shifts.get(oi).copied().unwrap_or(0);
            let eff_sgn = if allow_row_sign { 1 } else { sgn };
            out_signs.push(sgn);
            if sh == 0 && eff_sgn > 0 && out_name_for_sig.get(&sig) == Some(&oi) {
                continue;
            }
            let src = var_name(sig, &out_name_for_sig);
            if sh == 0 {
                if eff_sgn < 0 {
                    lines.push(format!("o{oi}:=-{src};"));
                    unary_cnt += 1;
                } else {
                    lines.push(format!("o{oi}:={src};"));
                }
            } else if sh > 0 {
                let mult = 1i64 << sh;
                if eff_sgn < 0 {
                    unary_cnt += 1;
                    lines.push(format!("o{oi}:=-{mult}*{src};"));
                } else {
                    lines.push(format!("o{oi}:={mult}*{src};"));
                }
                shifts_cnt += 1;
            } else {
                let div = 1i64 << (-sh);
                if eff_sgn < 0 {
                    unary_cnt += 1;
                    lines.push(format!("o{oi}:=-{src}/{div};"));
                } else {
                    lines.push(format!("o{oi}:={src}/{div};"));
                }
                shifts_cnt += 1;
            }
        }
        (lines.join("\n") + "\n", used_gates.len(), shifts_cnt, unary_cnt, out_signs)
    }
}

/// Convert an SmsMatrix into integer rows by factoring out a per-row power-of-two shift.
/// Returns (int_rows, row_shifts) such that row[r] = 2^{row_shifts[r]} * int_rows[r].
fn matrix_to_dyadic_int_rows(m: &SmsMatrix) -> Result<(Vec<Vec<i64>>, Vec<i32>)> {
    let mut rows = Vec::with_capacity(m.rows);
    let mut shifts = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        let mut max_pow = 0i32;
        for c in 0..m.cols {
            let v = m.at(r, c);
            if v.is_zero() {
                continue;
            }
            let mut den = i64::try_from(v.den.to_u128().context("non-u128 denominator")?)
                .context("non-i64 denominator in matrix")?;
            let mut p = 0i32;
            while den > 1 {
                if den % 2 != 0 {
                    bail!("entry ({},{}) denominator {den} is not a power of 2", r + 1, c + 1);
                }
                den /= 2;
                p += 1;
            }
            if p > max_pow {
                max_pow = p;
            }
        }
        let scale = 1i64 << max_pow;
        let mut irow = vec![0i64; m.cols];
        for c in 0..m.cols {
            let v = m.at(r, c);
            if !v.is_zero() {
                let mag = i64::try_from(v.num.to_u128().context("non-u128 numerator")?)
                    .context("non-i64 numerator in matrix")?;
                let num = if v.neg { -mag } else { mag };
                let den = i64::try_from(v.den.to_u128().context("non-u128 denominator")?)
                    .context("non-i64 denominator in matrix")?;
                irow[c] = num * (scale / den);
            }
        }
        rows.push(irow);
        shifts.push(-max_pow);
    }
    Ok((rows, shifts))
}

#[inline]
fn row_l1(row: &[(usize, i64)]) -> i64 {
    row.iter().map(|&(_, c)| c.abs()).sum()
}

/// Apply substitution x_new = x_a + sign * x_b to a sparse sorted row in place.
/// Returns the L1 reduction achieved (>= 0).
fn substitute_row(row: &mut Vec<(usize, i64)>, a: usize, b: usize, sign: i8, new_id: usize) -> i64 {
    let mut ca = 0i64;
    let mut cb = 0i64;
    let mut ia = usize::MAX;
    let mut ib = usize::MAX;
    for (idx, &(col, val)) in row.iter().enumerate() {
        if col == a {
            ca = val;
            ia = idx;
        } else if col == b {
            cb = val;
            ib = idx;
        }
    }
    if ia == usize::MAX || ib == usize::MAX {
        return 0;
    }
    // We want to pull out k * (x_a + sign * x_b).
    // Matching condition: sign(ca) * sign(cb) == sign.
    let prod_sign = (if ca > 0 { 1i8 } else { -1i8 }) * (if cb > 0 { 1i8 } else { -1i8 });
    if prod_sign != sign {
        return 0;
    }
    let k = if ca > 0 {
        ca.min(cb.abs())
    } else {
        -ca.abs().min(cb.abs())
    };
    // Update row: ca -= k, cb -= sign * k, push (new_id, k).
    row[ia].1 = ca - k;
    row[ib].1 = cb - (sign as i64) * k;
    let mut out_k = k;
    // Remove zeros (from larger index to smaller).
    if ia > ib {
        if row[ia].1 == 0 { row.remove(ia); }
        if row[ib].1 == 0 { row.remove(ib); }
    } else {
        if row[ib].1 == 0 { row.remove(ib); }
        if row[ia].1 == 0 { row.remove(ia); }
    }
    if let Some(pos) = row.iter().position(|&(c, _)| c == new_id) {
        row[pos].1 += out_k;
        if row[pos].1 == 0 {
            row.remove(pos);
        }
    } else {
        if out_k != 0 {
            row.push((new_id, out_k));
            row.sort_unstable_by_key(|&(c, _)| c);
        }
    }
    let _ = &mut out_k;
    k.abs()
}

fn rank_mod_p(rows: &[Vec<i64>], alive: &[bool], skip: usize, n_in: usize) -> usize {
    const P: i64 = 1_000_000_007;
    fn mod_inv(mut a: i64) -> i64 {
        let mut e = P - 2;
        let mut res = 1i64;
        a = a.rem_euclid(P);
        while e > 0 {
            if e & 1 == 1 {
                res = (res as i128 * a as i128 % P as i128) as i64;
            }
            a = (a as i128 * a as i128 % P as i128) as i64;
            e >>= 1;
        }
        res
    }
    let mut piv: Vec<(usize, Vec<i64>)> = Vec::with_capacity(n_in);
    for (r, row) in rows.iter().enumerate() {
        if !alive[r] || r == skip {
            continue;
        }
        let mut x: Vec<i64> = row.iter().map(|&v| v.rem_euclid(P)).collect();
        for (col, pr) in &piv {
            let f = x[*col];
            if f != 0 {
                for j in *col..n_in {
                    x[j] = (x[j] as i128 - f as i128 * pr[j] as i128).rem_euclid(P as i128) as i64;
                }
            }
        }
        if let Some((col, &val)) = x.iter().enumerate().find(|(_, &v)| v != 0) {
            let inv = mod_inv(val);
            for j in col..n_in {
                x[j] = (x[j] as i128 * inv as i128 % P as i128) as i64;
            }
            piv.push((col, x));
            if piv.len() == n_in {
                return n_in;
            }
        }
    }
    piv.len()
}

/// Find exact signed triangles r_u = sign_a * r_a + sign_b * r_b among rows (all ±1 coeffs).
fn find_exact_triangles(rows: &[Vec<i64>]) -> Vec<Vec<(usize, usize, i8, i8)>> {
    let n = rows.len();
    let mut canon_map: HashMap<Vec<i64>, (usize, i8)> = HashMap::with_capacity(n);
    for (i, r) in rows.iter().enumerate() {
        if let Some(&v) = r.iter().find(|&&x| x != 0) {
            let sgn = if v > 0 { 1i8 } else { -1i8 };
            let cr: Vec<i64> = if sgn > 0 { r.clone() } else { r.iter().map(|&x| -x).collect() };
            canon_map.insert(cr, (i, sgn));
        }
    }
    let mut adj: Vec<Vec<(usize, usize, i8, i8)>> = vec![Vec::new(); n];
    let n_in = rows[0].len();
    let mut buf = vec![0i64; n_in];
    for i in 0..n {
        for j in (i + 1)..n {
            for sgn_j in [1i8, -1i8] {
                let mut nz = None;
                for c in 0..n_in {
                    let v = rows[i][c] + (sgn_j as i64) * rows[j][c];
                    buf[c] = v;
                    if nz.is_none() && v != 0 {
                        nz = Some(v);
                    }
                }
                let Some(fv) = nz else { continue };
                let sgn_w = if fv > 0 { 1i8 } else { -1i8 };
                if sgn_w < 0 {
                    for c in 0..n_in {
                        buf[c] = -buf[c];
                    }
                }
                if let Some(&(k, sk)) = canon_map.get(&buf) {
                    if k > j {
                        // We have: rows[i] + sgn_j * rows[j] == (sgn_w * sk) * rows[k]
                        // => rows[k] = (sgn_w * sk) * rows[i] + (sgn_w * sk * sgn_j) * rows[j]
                        let t = sgn_w * sk;
                        adj[k].push((i, j, t, t * sgn_j));
                        // => rows[i] = t * rows[k] - sgn_j * rows[j]
                        adj[i].push((k, j, t, -sgn_j));
                        // => rows[j] = (t * sgn_j) * rows[k] - sgn_j * rows[i]
                        adj[j].push((k, i, t * sgn_j, -sgn_j));
                    }
                }
            }
        }
    }
    adj
}

/// Reverse-peel exact triangles preserving full column rank, returning:
/// (kept_indices, peeled_ops_in_forward_order=(u, a, b, sa, sb)).
fn peel_triangles_once(
    rows: &[Vec<i64>],
    adj: &[Vec<(usize, usize, i8, i8)>],
    rng: &mut StdRng,
) -> (Vec<usize>, Vec<(usize, usize, usize, i8, i8)>) {
    let n = rows.len();
    let n_in = rows[0].len();
    let mut alive = vec![true; n];
    let mut rev_ops = Vec::new();
    let mut cands = Vec::new();
    loop {
        cands.clear();
        for u in 0..n {
            if !alive[u] {
                continue;
            }
            let nnz_u = rows[u].iter().filter(|&&x| x != 0).count();
            let is_canon = nnz_u == 1 && rows[u].iter().all(|&x| x == 0 || x.abs() == 1);
            // Keep canonical (weight-1) rows alive so the base matrix is as cheap as possible!
            let canon_pen = if is_canon { 1000usize } else { 0usize };
            for &(a, b, sa, sb) in &adj[u] {
                if alive[a] && alive[b] {
                    cands.push((canon_pen + adj[u].len(), rng.gen::<u32>(), u, a, b, sa, sb));
                    break;
                }
            }
        }
        if cands.is_empty() {
            break;
        }
        cands.sort_unstable();
        let mut did = false;
        for (_, _, u, a, b, sa, sb) in &cands {
            if rank_mod_p(rows, &alive, *u, n_in) == n_in {
                alive[*u] = false;
                rev_ops.push((*u, *a, *b, *sa, *sb));
                did = true;
                break;
            }
        }
        if !did {
            break;
        }
    }
    rev_ops.reverse();
    let kept: Vec<usize> = (0..n).filter(|&i| alive[i]).collect();
    (kept, rev_ops)
}

fn solve_once_signed_gi(
    n_in: usize,
    init_rows: &[Vec<i64>],
    out_shifts: &[i32],
    adj: &[Vec<(usize, usize, i8, i8)>],
    do_peel: bool,
    rng: &mut StdRng,
    top_k: usize,
    finish_bonus: i32,
    use_doubling: bool,
    best_limit: usize,
) -> Option<QCircuit> {
    let n_out = init_rows.len();
    let (kept_idx, peeled_ops) = if do_peel && adj.iter().any(|v| !v.is_empty()) {
        peel_triangles_once(init_rows, adj, rng)
    } else {
        ((0..n_out).collect(), Vec::new())
    };
    let mut active_flag = vec![false; n_out];
    for &ri in &kept_idx {
        active_flag[ri] = true;
    }

    let mut rows: Vec<Vec<(usize, i64)>> = Vec::with_capacity(n_out);
    let mut done: Vec<Option<(usize, i8)>> = vec![None; n_out];
    let mut remaining = 0usize;

    for (r, ir) in init_rows.iter().enumerate() {
        let mut sparse = Vec::new();
        for (c, &v) in ir.iter().enumerate() {
            if v != 0 {
                sparse.push((c, v));
            }
        }
        if sparse.is_empty() {
            return None;
        }
        if !active_flag[r] {
            rows.push(sparse);
            continue;
        }
        if sparse.len() == 1 && sparse[0].1.abs() == 1 {
            done[r] = Some((sparse[0].0, if sparse[0].1 > 0 { 1 } else { -1 }));
        } else {
            remaining += 1;
        }
        rows.push(sparse);
    }

    let mut gates: Vec<Gate> = Vec::with_capacity(64);
    let mut pair_scores: HashMap<(usize, usize, i8), i32> = HashMap::with_capacity(1024);
    let mut finish_hits: HashMap<(usize, usize, i8), i32> = HashMap::with_capacity(128);
    let mut cands: Vec<(i32, u32, usize, usize, i8)> = Vec::with_capacity(256);

    // Pre-register any duplicate active rows as we complete them!
    while remaining > 0 {
        if gates.len() + peeled_ops.len() >= best_limit {
            return None;
        }
        // Check if any row can be immediately completed by a single gate (L1 == 2, or (len==1, |c|==2)).
        let mut direct_done = false;
        let mut single_two: Option<(usize, usize, i8)> = None;
        pair_scores.clear();
        finish_hits.clear();

        for (r, row) in rows.iter().enumerate() {
            if !active_flag[r] || done[r].is_some() {
                continue;
            }
            let l1 = row_l1(row);
            if row.len() == 1 && row[0].1.abs() == 2 {
                single_two = Some((r, row[0].0, if row[0].1 > 0 { 1 } else { -1 }));
                if use_doubling {
                    break;
                }
            }
            if l1 == 2 && row.len() == 2 {
                let (a, ca) = row[0];
                let (b, cb) = row[1];
                let sign = if (ca > 0) == (cb > 0) { 1i8 } else { -1i8 };
                let key = (a, b, sign);
                *pair_scores.entry(key).or_insert(0) += 1;
                *finish_hits.entry(key).or_insert(0) += 1;
                continue;
            }
            let m = row.len();
            for i in 0..m {
                let (a, ca) = row[i];
                for j in (i + 1)..m {
                    let (b, cb) = row[j];
                    let sign = if (ca > 0) == (cb > 0) { 1i8 } else { -1i8 };
                    let gain = ca.abs().min(cb.abs()) as i32;
                    let key = if a < b { (a, b, sign) } else { (b, a, sign) };
                    *pair_scores.entry(key).or_insert(0) += gain;
                }
            }
        }

        // Fast path: emit doubling only if explicitly enabled and no multi-use pair hits score >= 2.
        if let Some((r, a, sgn)) = single_two {
            let max_pair = pair_scores.values().copied().max().unwrap_or(0);
            if max_pair < 2 {
                let new_id = n_in + gates.len();
                gates.push(Gate { a, b: a, sign: 1 });
                done[r] = Some((new_id, sgn));
                remaining -= 1;
                // Substitute 2*a -> new_id in any other row with |c_a| >= 2.
                for (rj, row) in rows.iter_mut().enumerate() {
                    if !active_flag[rj] || done[rj].is_some() {
                        continue;
                    }
                    if let Some(pos) = row.iter().position(|&(c, v)| c == a && v.abs() >= 2) {
                        let k = row[pos].1 / 2;
                        row[pos].1 -= 2 * k;
                        if row[pos].1 == 0 {
                            row.remove(pos);
                        }
                        row.push((new_id, k));
                        row.sort_unstable_by_key(|&(c, _)| c);
                        if row.len() == 1 && row[0].1.abs() == 1 {
                            done[rj] = Some((row[0].0, if row[0].1 > 0 { 1 } else { -1 }));
                            remaining -= 1;
                        }
                    }
                }
                direct_done = true;
            }
        }
        if direct_done {
            continue;
        }

        cands.clear();
        for (&(a, b, sign), &sc) in &pair_scores {
            let fh = finish_hits.get(&(a, b, sign)).copied().unwrap_or(0);
            let total = sc * 100 + fh * finish_bonus;
            if total > 0 {
                cands.push((total, rng.gen::<u32>(), a, b, sign));
            }
        }
        if cands.is_empty() {
            // Handle any remaining |coeff| >= 2 entry with doubling.
            let mut doubled = false;
            for (r, row) in rows.iter_mut().enumerate() {
                if !active_flag[r] || done[r].is_some() {
                    continue;
                }
                if let Some(pos) = row.iter().position(|&(_, v)| v.abs() >= 2) {
                    let a = row[pos].0;
                    let new_id = n_in + gates.len();
                    gates.push(Gate { a, b: a, sign: 1 });
                    for (rj, r2) in rows.iter_mut().enumerate() {
                        if !active_flag[rj] || done[rj].is_some() {
                            continue;
                        }
                        if let Some(p2) = r2.iter().position(|&(c, v)| c == a && v.abs() >= 2) {
                            let k = r2[p2].1 / 2;
                            r2[p2].1 -= 2 * k;
                            if r2[p2].1 == 0 {
                                r2.remove(p2);
                            }
                            r2.push((new_id, k));
                            r2.sort_unstable_by_key(|&(c, _)| c);
                            if r2.len() == 1 && r2[0].1.abs() == 1 {
                                done[rj] = Some((r2[0].0, if r2[0].1 > 0 { 1 } else { -1 }));
                                remaining -= 1;
                            }
                        }
                    }
                    doubled = true;
                    break;
                }
            }
            if !doubled {
                return None;
            }
            continue;
        }

        // Keep top_k candidates randomly.
        cands.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
        let pick_max = top_k.min(cands.len());
        let chosen = if pick_max == 1 {
            cands[0]
        } else {
            // Bias slightly toward higher score.
            let r1 = rng.gen_range(0..pick_max);
            let r2 = rng.gen_range(0..pick_max);
            cands[r1.min(r2)]
        };
        let (_, _, a, b, sign) = chosen;
        let new_id = n_in + gates.len();
        gates.push(Gate { a, b, sign });

        for (rj, row) in rows.iter_mut().enumerate() {
            if !active_flag[rj] || done[rj].is_some() {
                continue;
            }
            let red = substitute_row(row, a, b, sign, new_id);
            if red > 0 && row.len() == 1 && row[0].1.abs() == 1 {
                done[rj] = Some((row[0].0, if row[0].1 > 0 { 1 } else { -1 }));
                remaining -= 1;
            }
        }
    }

    // Reconstruct peeled triangle rows: r_u = sa * r_a + sb * r_b
    for &(u, a, b, sa, sb) in &peeled_ops {
        let (sig_a, sgn_a) = done[a]?;
        let (sig_b, sgn_b) = done[b]?;
        let eff_a = sa * sgn_a;
        let eff_b = sb * sgn_b;
        let new_id = n_in + gates.len();
        let (ga, gb, gsign, out_sgn) = if eff_a > 0 && eff_b > 0 {
            (sig_a, sig_b, 1i8, 1i8)
        } else if eff_a > 0 && eff_b < 0 {
            (sig_a, sig_b, -1i8, 1i8)
        } else if eff_a < 0 && eff_b > 0 {
            (sig_b, sig_a, -1i8, 1i8)
        } else {
            (sig_a, sig_b, 1i8, -1i8)
        };
        gates.push(Gate { a: ga, b: gb, sign: gsign });
        done[u] = Some((new_id, out_sgn));
    }

    let outputs: Vec<(usize, i8)> = done.into_iter().map(|o| o.unwrap()).collect();
    Some(QCircuit {
        n_in,
        gates,
        outputs,
        out_shifts: out_shifts.to_vec(),
    })
}

fn verify_circuit_exact_q(circ: &QCircuit, mat: &SmsMatrix, allow_row_sign: bool) -> Result<()> {
    let n_in = circ.n_in;
    if n_in != mat.cols {
        bail!("input dim mismatch: circuit {n_in} vs matrix {}", mat.cols);
    }
    let mut vals: Vec<Vec<BigRat>> = Vec::with_capacity(n_in + circ.gates.len());
    for i in 0..n_in {
        let mut e = vec![BigRat::zero(); n_in];
        e[i] = BigRat::one();
        vals.push(e);
    }
    for g in &circ.gates {
        let mut v = vec![BigRat::zero(); n_in];
        for c in 0..n_in {
            v[c] = if g.sign >= 0 {
                vals[g.a][c].add(&vals[g.b][c])
            } else {
                vals[g.a][c].sub(&vals[g.b][c])
            };
        }
        vals.push(v);
    }
    for (r, &(sig, sgn)) in circ.outputs.iter().enumerate() {
        let sh = circ.out_shifts.get(r).copied().unwrap_or(0);
        let factor = if sh == 0 {
            BigRat::from_i64(sgn as i64)
        } else if sh > 0 {
            BigRat::from_i64((sgn as i64) * (1i64 << sh))
        } else {
            BigRat::from_i64(sgn as i64).div(&BigRat::from_i64(1i64 << (-sh)))
        };
        let mut match_pos = true;
        let mut match_neg = true;
        for c in 0..n_in {
            let got = vals[sig][c].mul(&factor);
            let exp = mat.at(r, c);
            if got != *exp {
                match_pos = false;
            }
            if got.neg() != *exp {
                match_neg = false;
            }
        }
        if !match_pos && !(allow_row_sign && match_neg) {
            bail!("exact Q circuit verification failed on row {r}");
        }
    }
    Ok(())
}

pub(crate) fn cmd_slp_opt_q(
    matrix_path: &Path,
    transpose: bool,
    trials: usize,
    threads: usize,
    seed: u64,
    allow_row_sign: bool,
    out_slp: Option<&Path>,
) -> Result<()> {
    let raw = SmsMatrix::from_file(matrix_path)?;
    let mat = if transpose { raw.transpose() } else { raw };
    let (int_rows, out_shifts) = matrix_to_dyadic_int_rows(&mat)?;
    let n_in = mat.cols;
    let shifts_base = out_shifts.iter().filter(|&&s| s != 0).count();
    let adj = find_exact_triangles(&int_rows);
    let tri_count: usize = adj.iter().map(|v| v.len()).sum::<usize>() / 3;
    let best_adds = AtomicUsize::new(usize::MAX);
    let nt = threads.max(1).min(trials.max(1));
    let per_thread = (trials.max(1) + nt - 1) / nt;

    let winners: Vec<Option<QCircuit>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..nt {
            let start = tid * per_thread;
            let end = ((tid + 1) * per_thread).min(trials.max(1));
            let rows_ref = &int_rows;
            let shifts_ref = &out_shifts;
            let adj_ref = &adj;
            let best_ref = &best_adds;
            handles.push(s.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul((tid as u64) + 1));
                let mut local_best: Option<QCircuit> = None;
                let mut local_len = usize::MAX;
                for t in start..end {
                    let top_k = match t % 5 {
                        0 => 1,
                        1 => 2,
                        2 => 3,
                        3 => 5,
                        _ => 8,
                    };
                    let finish_bonus = match (t / 5) % 4 {
                        0 => 0,
                        1 => 25,
                        2 => 80,
                        _ => 150,
                    };
                    let use_doubling = (t & 1) == 0;
                    let do_peel = (t % 3) != 0;
                    let limit = best_ref.load(Ordering::Relaxed);
                    if let Some(c) = solve_once_signed_gi(
                        n_in,
                        rows_ref,
                        shifts_ref,
                        adj_ref,
                        do_peel,
                        &mut rng,
                        top_k,
                        finish_bonus,
                        use_doubling,
                        limit,
                    ) {
                        let g = c.gates.len();
                        if g < local_len {
                            local_len = g;
                            best_ref.fetch_min(g, Ordering::Relaxed);
                            local_best = Some(c);
                        }
                    }
                }
                local_best
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let best = winners
        .into_iter()
        .flatten()
        .min_by_key(|c| c.gates.len())
        .context("slp-opt-q failed to find a valid circuit")?;

    verify_circuit_exact_q(&best, &mat, allow_row_sign)?;
    let (slp_text, adds, shifts, unary, _) = best.prune_and_format(allow_row_sign);
    let tot = adds + shifts + if allow_row_sign { 0 } else { unary };
    println!(
        "SLP-OPT-Q {} ({}x{}{}) VERIFIED: adds={adds} shifts={shifts} unary_neg={} total={tot} (trials={trials}, tris={tri_count}, base_shifts={shifts_base})",
        matrix_path.display(),
        mat.rows,
        mat.cols,
        if transpose { ", transposed" } else { "" },
        if allow_row_sign { 0 } else { best.unary_neg_count() }
    );
    if let Some(out) = out_slp {
        if let Some(p) = out.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(out, &slp_text)?;
        println!("wrote {}", out.display());
    }
    Ok(())
}

// ---------- Exact Q / Z[1/2] alternative-basis (CoB) search ----------

const MOD_P: i128 = 1_000_000_007;

#[inline]
fn mod_norm(x: i128) -> i128 {
    let r = x % MOD_P;
    if r < 0 { r + MOD_P } else { r }
}

fn mod_pow(mut a: i128, mut e: i128) -> i128 {
    let mut r = 1i128;
    a = mod_norm(a);
    while e > 0 {
        if (e & 1) == 1 {
            r = (r * a) % MOD_P;
        }
        a = (a * a) % MOD_P;
        e >>= 1;
    }
    r
}

#[inline]
fn mod_inv(a: i128) -> i128 {
    mod_pow(a, MOD_P - 2)
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn canon_int_vec(v: &[i64]) -> Option<Vec<i64>> {
    let first = v.iter().find(|&&x| x != 0).copied()?;
    let mut g = 0i64;
    for &x in v {
        if x != 0 {
            g = if g == 0 { x.abs() } else { gcd_i64(g, x) };
        }
    }
    let sgn = if first < 0 { -1i64 } else { 1i64 };
    Some(v.iter().map(|&x| (x / g) * sgn).collect())
}

fn build_h_vectors(m_int: &[Vec<i64>]) -> Vec<(Vec<i64>, usize)> {
    let mut map: HashMap<Vec<i64>, usize> = HashMap::new();
    let n = m_int.len();
    let k = m_int[0].len();
    let mut tmp = vec![0i64; k];
    for i in 0..n {
        for j in (i + 1)..n {
            for sgn in [1i64, -1i64] {
                let mut nz = false;
                for c in 0..k {
                    tmp[c] = m_int[i][c] + sgn * m_int[j][c];
                    if tmp[c] != 0 { nz = true; }
                }
                if nz {
                    if let Some(cv) = canon_int_vec(&tmp) {
                        *map.entry(cv).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    let mut out: Vec<(Vec<i64>, usize)> = map.into_iter().filter(|(_, cnt)| *cnt >= 2).collect();
    out.sort_by_key(|(v, cnt)| (std::cmp::Reverse(*cnt), v.iter().filter(|&&x| x != 0).count()));
    out
}

/// Convert exact BigRat matrix to scaled integer rows M * 2^scale_exp (returns rows and shift).
fn rat_matrix_to_dyadic_scaled(mat: &SmsMatrix) -> Result<(Vec<Vec<i64>>, u32)> {
    let mut max_exp = 0u32;
    for val in &mat.data {
        if val.is_zero() { continue; }
        let mut d = val.den.to_u128().context("denominator overflow in cob-q")?;
        if !d.is_power_of_two() {
            bail!("cob-q requires dyadic (power-of-two) denominators, got den={d}");
        }
        let mut e = 0u32;
        while d > 1 { d >>= 1; e += 1; }
        if e > max_exp { max_exp = e; }
    }
    let scale = 1i128 << max_exp;
    let mut rows = vec![vec![0i64; mat.cols]; mat.rows];
    for r in 0..mat.rows {
        for c in 0..mat.cols {
            let val = &mat.data[r * mat.cols + c];
            if val.is_zero() { continue; }
            let n = val.num.to_u128().context("numerator overflow in cob-q")? as i128;
            let d = val.den.to_u128().context("denominator overflow in cob-q")? as i128;
            let sv = (n * (scale / d)) * if val.neg { -1 } else { 1 };
            rows[r][c] = i64::try_from(sv).context("scaled entry overflows i64")?;
        }
    }
    Ok((rows, max_exp))
}

/// Given M (m x k) and CoB (d x k) with rank k, compute ALT (m x d) integer matrix
/// such that ALT * CoB == M (modulo small greedy simplifications along extra CoB rows).
/// Returns None if rank(CoB) < k or if exact integer representation fails.
fn factor_alt_fast_int(m_int: &[Vec<i64>], cob_int: &[Vec<i64>], k: usize) -> Option<Vec<Vec<i64>>> {
    let m = m_int.len();
    let d = cob_int.len();
    if d < k { return None; }
    // Pick k linearly independent rows of CoB (mod P) for basis B_inv.
    let mut basis_idx = Vec::with_capacity(k);
    let mut a = vec![vec![0i128; 2 * k]; k];
    let mut rref_rows: Vec<Vec<i128>> = Vec::with_capacity(k);
    let mut piv_cols: Vec<usize> = Vec::with_capacity(k);
    for idx in 0..d {
        let mut row: Vec<i128> = cob_int[idx].iter().map(|&x| mod_norm(x as i128)).collect();
        for (ri, &pc) in piv_cols.iter().enumerate() {
            if row[pc] != 0 {
                let f = row[pc];
                for c in 0..k {
                    row[c] = mod_norm(row[c] - f * rref_rows[ri][c]);
                }
            }
        }
        if let Some(pc) = (0..k).find(|&c| row[c] != 0) {
            let inv = mod_inv(row[pc]);
            for x in &mut row {
                *x = (*x * inv) % MOD_P;
            }
            rref_rows.push(row);
            piv_cols.push(pc);
            basis_idx.push(idx);
            if basis_idx.len() == k {
                break;
            }
        }
    }
    if basis_idx.len() < k {
        return None;
    }
    // Invert the k x k basis matrix mod P.
    for (i, &bi) in basis_idx.iter().enumerate() {
        for c in 0..k {
            a[i][c] = mod_norm(cob_int[bi][c] as i128);
            a[i][k + c] = if i == c { 1 } else { 0 };
        }
    }
    for col in 0..k {
        let piv = (col..k).find(|&r| a[r][col] != 0)?;
        a.swap(col, piv);
        let inv = mod_inv(a[col][col]);
        for c in 0..(2 * k) {
            a[col][c] = (a[col][c] * inv) % MOD_P;
        }
        for r in 0..k {
            if r != col && a[r][col] != 0 {
                let f = a[r][col];
                for c in 0..(2 * k) {
                    a[r][c] = mod_norm(a[r][c] - f * a[col][c]);
                }
            }
        }
    }
    let inv_b: Vec<Vec<i128>> = a.iter().map(|r| r[k..].to_vec()).collect();
    // Express a vector v in terms of basis_idx (mod P), mapping small values to [-64..64].
    let express = |v: &[i64]| -> Option<Vec<i64>> {
        let mut out = vec![0i64; k];
        for j in 0..k {
            let mut acc = 0i128;
            for c in 0..k {
                acc = (acc + mod_norm(v[c] as i128) * inv_b[c][j]) % MOD_P;
            }
            let signed = if acc > MOD_P / 2 { acc - MOD_P } else { acc };
            if signed.abs() > 8 {
                return None;
            }
            out[j] = signed as i64;
        }
        Some(out)
    };
    // Exact check helper: sum out[j]*cob[basis_idx[j]] == v?
    let exact_ok = |coeffs: &[i64], v: &[i64]| -> bool {
        for c in 0..k {
            let mut s = 0i128;
            for j in 0..k {
                s += (coeffs[j] as i128) * (cob_int[basis_idx[j]][c] as i128);
            }
            if s != v[c] as i128 {
                return false;
            }
        }
        true
    };
    // Map exact +-rows of CoB for immediate canonical hits.
    let mut cob_map: HashMap<Vec<i64>, (usize, i64)> = HashMap::with_capacity(d);
    let mut extra_expr: Vec<(usize, Vec<i64>)> = Vec::new();
    for j in 0..d {
        if let Some(cv) = canon_int_vec(&cob_int[j]) {
            if cob_int[j] == cv {
                cob_map.entry(cv).or_insert((j, 1));
            } else if cob_int[j].iter().zip(&cv).all(|(&x, &y)| x == -y) {
                cob_map.entry(cv).or_insert((j, -1));
            }
        }
        if !basis_idx.contains(&j) {
            if let Some(ej) = express(&cob_int[j]) {
                if exact_ok(&ej, &cob_int[j]) {
                    extra_expr.push((j, ej));
                }
            }
        }
    }

    let mut alt = vec![vec![0i64; d]; m];
    for i in 0..m {
        // Direct canonical match against any row of CoB?
        if let Some(cv) = canon_int_vec(&m_int[i]) {
            if let Some(&(j, sgn)) = cob_map.get(&cv) {
                // Only if exact scale == +-1
                let eq_pos = m_int[i].iter().zip(&cob_int[j]).all(|(&a, &b)| a == b);
                let eq_neg = m_int[i].iter().zip(&cob_int[j]).all(|(&a, &b)| a == -b);
                if eq_pos {
                    alt[i][j] = 1;
                    continue;
                } else if eq_neg {
                    alt[i][j] = -1;
                    continue;
                }
                let _ = sgn;
            }
        }
        let mut c16 = express(&m_int[i])?;
        if !exact_ok(&c16, &m_int[i]) {
            return None;
        }
        // Greedy 1-step reduction using extra CoB rows (keeps exactness by construction!).
        let mut row = vec![0i64; d];
        for (slot, &bj) in basis_idx.iter().enumerate() {
            row[bj] = c16[slot];
        }
        let cur_cost = |r: &[i64]| -> i64 {
            r.iter().filter(|&&x| x != 0).map(|&x| x.abs() * 2 + 1).sum()
        };
        let mut cc = cur_cost(&row);
        for _ in 0..4 {
            let mut improved = false;
            for &(ej_col, ref ej_vec) in &extra_expr {
                for sgn in [1i64, -1i64] {
                    // try row' = row + sgn*(e_ej_col - sum ej_vec[slot]*e_bj)
                    let mut cand = row.clone();
                    cand[ej_col] += sgn;
                    for (slot, &bj) in basis_idx.iter().enumerate() {
                        cand[bj] -= sgn * ej_vec[slot];
                    }
                    let nc = cur_cost(&cand);
                    if nc < cc && cand.iter().all(|&x| x.abs() <= 4) {
                        row = cand;
                        cc = nc;
                        improved = true;
                    }
                }
            }
            if !improved { break; }
        }
        let _ = &mut c16;
        alt[i] = row;
    }
    Some(alt)
}

fn verify_alt_cob_exact_q(alt: &SmsMatrix, cob: &SmsMatrix, m: &SmsMatrix) -> Result<()> {
    if alt.rows != m.rows || alt.cols != cob.rows || cob.cols != m.cols {
        bail!("dimension mismatch in ALT*CoB == M");
    }
    for i in 0..m.rows {
        for j in 0..m.cols {
            let mut acc = BigRat::zero();
            for t in 0..alt.cols {
                acc = acc.add(&alt.data[i * alt.cols + t].mul(&cob.data[t * cob.cols + j]));
            }
            if acc != m.data[i * m.cols + j] {
                bail!("ALT*CoB != M at ({i},{j})");
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_cob_q(
    matrix_path: &Path,
    transpose: bool,
    cob_init_path: Option<&Path>,
    d: usize,
    time_budget_s: u64,
    threads: usize,
    seed: u64,
    out_prefix: Option<&Path>,
) -> Result<()> {
    use crate::slp::{write_atomic_sms, write_atomic_text};
    use serde_json::json;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let raw = SmsMatrix::from_file(matrix_path)?;
    let mat = if transpose { raw.transpose() } else { raw };
    let (m_int, scale_exp) = rat_matrix_to_dyadic_scaled(&mat)?;
    let m_rows = mat.rows;
    let k = mat.cols;
    if d < k || d >= m_rows {
        bail!("require {k} <= d < {m_rows}, got d={d}");
    }
    let scale_rat = BigRat::from_i64(1i64 << scale_exp);
    let h_vecs = build_h_vectors(&m_int);
    let h4_count = h_vecs.iter().filter(|(_, c)| *c >= 4).count();
    let mut pool: Vec<Vec<i64>> = Vec::with_capacity(m_rows + h_vecs.len());
    for r in &m_int {
        pool.push(r.clone());
    }
    for (hv, _) in &h_vecs {
        pool.push(hv.clone());
    }
    // Scale cob_init if provided (using exact mat scale_exp).
    let cob_init: Option<Vec<Vec<i64>>> = if let Some(cp) = cob_init_path {
        let cm = SmsMatrix::from_file(cp)?;
        if cm.rows != d || cm.cols != k {
            bail!("cob_init dims {}x{} != {d}x{k}", cm.rows, cm.cols);
        }
        let mut rows = vec![vec![0i64; k]; d];
        for r in 0..d {
            for c in 0..k {
                let v = cm.data[r * k + c].mul(&scale_rat);
                rows[r][c] = v.to_i64().context("cob_init entry not integer at matrix scale")?;
            }
        }
        Some(rows)
    } else {
        None
    };

    let rem_dim = m_rows - d;
    println!(
        "COB-Q start {} ({m_rows}x{k}) d={d} (R-d={rem_dim}) pool={} (M={m_rows}, H={}, H4={h4_count}) threads={threads} budget={time_budget_s}s",
        matrix_path.display(), pool.len(), h_vecs.len()
    );

    // Best tracked as (best_q, best_canon) minimizing q / (m_rows - d).
    let best_q = AtomicUsize::new(usize::MAX);
    let total_eval = AtomicUsize::new(0);
    let stop_flag = AtomicBool::new(false);
    let save_lock = std::sync::Mutex::new(());
    let start = Instant::now();
    let deadline = start + Duration::from_secs(time_budget_s.max(1));
    let stop_path = out_prefix.and_then(|op| op.parent()).and_then(|dir| dir.parent()).map(|s| s.join(".a2/stop"));

    // Evaluate cob_init immediately if present.
    if let Some(ref ci) = cob_init {
        if let Some(alt_i) = factor_alt_fast_int(&m_int, ci, k) {
            let zero_shifts = vec![0i32; m_rows];
            let adj = find_exact_triangles(&alt_i);
            let mut rng = StdRng::seed_from_u64(seed);
            for t in 0..64 {
                if let Some(c) = solve_once_signed_gi(
                    d, &alt_i, &zero_shifts, &adj, (t % 3) != 0, &mut rng,
                    [1, 2, 3, 5, 8][t % 5], [0, 25, 80, 150][(t / 5) % 4], (t & 1) == 0, best_q.load(Ordering::Relaxed),
                ) {
                    let q = c.gates.len();
                    if q < best_q.load(Ordering::Relaxed) {
                        best_q.store(q, Ordering::Relaxed);
                        println!("COB-Q init VERIFIED: d={d} q={q} C_leg={:.6} ({q}/{rem_dim})", q as f64 / rem_dim as f64);
                    }
                }
            }
        }
    }

    let nt = threads.max(1);
    thread::scope(|s| {
        let mut hs = Vec::new();
        for tid in 0..nt {
            let m_ref = &m_int;
            let mat_ref = &mat;
            let pool_ref = &pool;
            let h4_ref = h4_count;
            let ci_ref = &cob_init;
            let bq_ref = &best_q;
            let te_ref = &total_eval;
            let stop_ref = &stop_flag;
            let lock_ref = &save_lock;
            let sp_ref = &stop_path;
            let sr_ref = &scale_rat;
            hs.push(s.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul((tid as u64) + 1));
                let mut cur_cob: Vec<Vec<i64>> = if let Some(ci) = ci_ref {
                    ci.clone()
                } else {
                    let mut idxs: Vec<usize> = (0..m_rows).collect();
                    for i in (1..idxs.len()).rev() {
                        let j = rng.gen_range(0..=i);
                        idxs.swap(i, j);
                    }
                    idxs.into_iter().take(d).map(|i| pool_ref[i].clone()).collect()
                };
                let mut local_eval = 0usize;
                let mut local_best_q = bq_ref.load(Ordering::Relaxed);
                let zero_shifts = vec![0i32; m_rows];
                while !stop_ref.load(Ordering::Relaxed) {
                    if (local_eval & 0x3f) == 0 {
                        if Instant::now() >= deadline {
                            stop_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                        if tid == 0 {
                            if let Some(sp) = sp_ref.as_deref() {
                                if sp.exists() {
                                    stop_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                    // Mutate 1..3 rows of cur_cob (or full random restart periodically).
                    let mut cand = if (local_eval & 0x1ff) == 0 {
                        let mut idxs: Vec<usize> = (0..m_rows).collect();
                        for i in (1..idxs.len()).rev() {
                            let j = rng.gen_range(0..=i);
                            idxs.swap(i, j);
                        }
                        let mut c: Vec<Vec<i64>> = idxs.into_iter().take(d).map(|i| pool_ref[i].clone()).collect();
                        let kh = rng.gen_range(0..=(d - k).min(6).min(h4_ref.max(1)));
                        for slot in 0..kh {
                            let hi = m_rows + rng.gen_range(0..h4_ref.max(1));
                            if hi < pool_ref.len() {
                                c[d - 1 - slot] = pool_ref[hi].clone();
                            }
                        }
                        c
                    } else {
                        let mut c = cur_cob.clone();
                        let swaps = rng.gen_range(1..=3);
                        for _ in 0..swaps {
                            let pos = rng.gen_range(0..d);
                            let pick_h = rng.gen_bool(0.35) && pool_ref.len() > m_rows;
                            let ni = if pick_h {
                                let lim = if rng.gen_bool(0.7) && h4_ref > 0 { h4_ref } else { pool_ref.len() - m_rows };
                                m_rows + rng.gen_range(0..lim)
                            } else {
                                rng.gen_range(0..m_rows)
                            };
                            c[pos] = pool_ref[ni].clone();
                        }
                        c
                    };
                    local_eval += 1;
                    // Quick dedup check on rows of cand.
                    let mut dup = false;
                    for i in 0..d {
                        for j in (i + 1)..d {
                            if cand[i] == cand[j] { dup = true; break; }
                        }
                        if dup { break; }
                    }
                    if dup { continue; }
                    let Some(alt_i) = factor_alt_fast_int(m_ref, &cand, k) else { continue };
                    let nnz: usize = alt_i.iter().flat_map(|r| r.iter()).filter(|&&x| x != 0).count();
                    let cur_bq = bq_ref.load(Ordering::Relaxed);
                    // Only run GI on promisingly sparse factorizations.
                    if nnz > 240 && cur_bq < usize::MAX / 2 {
                        continue;
                    }
                    let adj = find_exact_triangles(&alt_i);
                    let mut best_local_c: Option<QCircuit> = None;
                    let mut best_local_g = usize::MAX;
                    for t in 0..8 {
                        if let Some(c) = solve_once_signed_gi(
                            d, &alt_i, &zero_shifts, &adj, (t % 3) != 0, &mut rng,
                            [1, 2, 3, 5, 8][t % 5], [0, 25, 80, 150][(t / 5) % 4], (t & 1) == 0,
                            best_local_g.min(cur_bq.saturating_add(4)),
                        ) {
                            let g = c.gates.len();
                            if g < best_local_g {
                                best_local_g = g;
                                best_local_c = Some(c);
                            }
                        }
                    }
                    if let Some(c) = best_local_c {
                        let g = c.gates.len();
                        let save_cob = cand.clone();
                        if g <= local_best_q + 2 {
                            cur_cob = cand;
                            if g < local_best_q {
                                local_best_q = g;
                            }
                        }
                        if g < bq_ref.load(Ordering::Relaxed) {
                            let _guard = lock_ref.lock().unwrap();
                            if g < bq_ref.load(Ordering::Relaxed) {
                                // Build exact BigRat SmsMatrix for ALT & CoB and verify!
                                let mut alt_data = vec![BigRat::zero(); m_rows * d];
                                for i in 0..m_rows {
                                    for j in 0..d {
                                        if alt_i[i][j] != 0 {
                                            alt_data[i * d + j] = BigRat::from_i64(alt_i[i][j]);
                                        }
                                    }
                                }
                                let mut cob_data = vec![BigRat::zero(); d * k];
                                for i in 0..d {
                                    for j in 0..k {
                                        if save_cob[i][j] != 0 {
                                            cob_data[i * k + j] = BigRat::from_i64(save_cob[i][j]).div(sr_ref);
                                        }
                                    }
                                }
                                let alt_sms = SmsMatrix { rows: m_rows, cols: d, kind: 'Q', data: alt_data };
                                let cob_sms = SmsMatrix { rows: d, cols: k, kind: 'Q', data: cob_data };
                                if verify_alt_cob_exact_q(&alt_sms, &cob_sms, mat_ref).is_ok()
                                    && verify_circuit_exact_q(&c, &alt_sms, true).is_ok()
                                {
                                    bq_ref.store(g, Ordering::Relaxed);
                                    let (slp_text, adds, shifts, _, _) = c.prune_and_format(true);
                                    let q_tot = adds + shifts;
                                    let el = start.elapsed().as_secs_f64();
                                    let ev = te_ref.load(Ordering::Relaxed) + local_eval;
                                    let canon = alt_i.iter().filter(|r| r.iter().filter(|&&x| x != 0).count() == 1).count();
                                    println!(
                                        "[t={el:.1}s eval={ev}] COB-Q BEST d={d} q={q_tot} (adds={adds} shifts={shifts} canon={canon}) C_leg={:.6} ({q_tot}/{rem_dim})",
                                        q_tot as f64 / rem_dim as f64
                                    );
                                    if let Some(op) = out_prefix {
                                        let base = op.to_string_lossy();
                                        let _ = write_atomic_sms(&alt_sms, Path::new(&format!("{base}-d{d}ALT.sms")));
                                        let _ = write_atomic_sms(&cob_sms, Path::new(&format!("{base}-d{d}CoB.sms")));
                                        let _ = write_atomic_text(Path::new(&format!("{base}-d{d}ALT.slp")), &slp_text);
                                        let summary = json!({
                                            "rank": m_rows, "d": d, "rem_dim": rem_dim,
                                            "q_total": q_tot, "adds": adds, "shifts": shifts, "canon": canon,
                                            "c_leg_exact": format!("{q_tot}/{rem_dim}"),
                                            "c_leg": q_tot as f64 / rem_dim as f64,
                                            "evals": ev, "elapsed_s": el
                                        });
                                        let _ = write_atomic_text(Path::new(&format!("{base}-d{d}-best.json")), &(serde_json::to_string_pretty(&summary).unwrap() + "\n"));
                                    }
                                }
                            }
                        }
                    }
                    if (local_eval & 0xff) == 0 {
                        te_ref.fetch_add(0x100, Ordering::Relaxed);
                    }
                }
                te_ref.fetch_add(local_eval & 0xff, Ordering::Relaxed);
            }));
        }
        for h in hs { h.join().unwrap(); }
    });
    let ev = total_eval.load(Ordering::Relaxed);
    let el = start.elapsed().as_secs_f64();
    let bq = best_q.load(Ordering::Relaxed);
    println!("COB-Q done: t={el:.1}s eval={ev} ({:.0}/s) best_q={bq} C_leg={:.6}", ev as f64 / el.max(1e-6), bq as f64 / rem_dim as f64);
    if stop_path.as_deref().is_some_and(|p| p.exists()) {
        std::process::exit(75);
    }
    Ok(())
}
