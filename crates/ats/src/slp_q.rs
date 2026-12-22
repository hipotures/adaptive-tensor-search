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
