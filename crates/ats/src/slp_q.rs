//! Pure-Rust signed Greedy-Intersections + Exact Sub-row Peeling linear-SLP optimizer
//! over exact integers (and dyadic Z[1/2] matrices), with zero-unary-negation tracking
//! and exact BigRat verification.

use crate::algebra::BigRat;
use crate::slp::{write_atomic_sms, write_atomic_text, SmsMatrix};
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

        // When allow_row_sign is false, flip subtraction gates whose outputs only ever need sign -1
        // (replacing a - b with b - a) to eliminate unnecessary unary negations at zero gate cost.
        let mut eff_outputs = self.outputs.clone();
        if !allow_row_sign {
            let mut neg_only = vec![0u8; used_gates.len()]; // bit 0 = used +, bit 1 = used -
            let mut used_in_gate = vec![false; used_gates.len()];
            for g in &used_gates {
                if g.a >= n_in { used_in_gate[g.a - n_in] = true; }
                if g.b >= n_in { used_in_gate[g.b - n_in] = true; }
            }
            for &(orig_sig, sgn) in &eff_outputs {
                let sig = remap[orig_sig];
                if sig >= n_in {
                    let gi = sig - n_in;
                    neg_only[gi] |= if sgn < 0 { 2 } else { 1 };
                }
            }
            let mut flipped = vec![false; used_gates.len()];
            for gi in 0..used_gates.len() {
                if used_gates[gi].sign < 0 && !used_in_gate[gi] && neg_only[gi] == 2 {
                    let a = used_gates[gi].a;
                    let b = used_gates[gi].b;
                    used_gates[gi].a = b;
                    used_gates[gi].b = a;
                    flipped[gi] = true;
                }
            }
            for item in &mut eff_outputs {
                let sig = remap[item.0];
                if sig >= n_in && flipped[sig - n_in] {
                    item.1 = 1;
                }
            }
        }

        // Only fold gate directly into `o{k}` if exact sign (+1) and zero shift and first output using it.
        for (oi, &(orig_sig, sgn)) in eff_outputs.iter().enumerate() {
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

        for (oi, &(orig_sig, sgn)) in eff_outputs.iter().enumerate() {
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
                    let cand = if (t & 1) == 1 {
                        solve_once_signed_bp(
                            n_in,
                            rows_ref,
                            shifts_ref,
                            allow_row_sign,
                            &mut rng,
                            [1, 2, 3, 4][t % 4],
                            limit.saturating_add(if allow_row_sign { 0 } else { 8 }),
                        )
                    } else {
                        solve_once_signed_gi(
                            n_in,
                            rows_ref,
                            shifts_ref,
                            adj_ref,
                            do_peel,
                            &mut rng,
                            top_k,
                            finish_bonus,
                            use_doubling,
                            limit.saturating_add(if allow_row_sign { 0 } else { 8 }),
                        )
                    };
                    if let Some(c) = cand {
                        let (_, a_cnt, sh_cnt, u_cnt, _) = c.prune_and_format(allow_row_sign);
                        let score = a_cnt + sh_cnt + if allow_row_sign { 0 } else { u_cnt };
                        if score < local_len {
                            local_len = score;
                            best_ref.fetch_min(score, Ordering::Relaxed);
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
        .min_by_key(|c| {
            let (_, a_cnt, sh_cnt, u_cnt, _) = c.prune_and_format(allow_row_sign);
            let u = if allow_row_sign { 0 } else { u_cnt };
            (a_cnt + sh_cnt + u, u)
        })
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
        if allow_row_sign { 0 } else { unary }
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
    // Map exact +-rows of CoB (sign-normalized, NOT gcd-divided!) for immediate canonical hits.
    let sign_norm = |v: &[i64]| -> Option<Vec<i64>> {
        let first = v.iter().find(|&&x| x != 0).copied()?;
        if first > 0 {
            Some(v.to_vec())
        } else {
            Some(v.iter().map(|&x| -x).collect())
        }
    };
    let mut cob_map: HashMap<Vec<i64>, (usize, i64)> = HashMap::with_capacity(d);
    let mut extra_expr: Vec<(usize, Vec<i64>)> = Vec::new();
    for j in 0..d {
        if let Some(sv) = sign_norm(&cob_int[j]) {
            let sgn = if cob_int[j] == sv { 1 } else { -1 };
            cob_map.entry(sv).or_insert((j, sgn));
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
        if let Some(sv) = sign_norm(&m_int[i]) {
            if let Some(&(j, _)) = cob_map.get(&sv) {
                let eq_pos = m_int[i].iter().zip(&cob_int[j]).all(|(&a, &b)| a == b);
                let eq_neg = m_int[i].iter().zip(&cob_int[j]).all(|(&a, &b)| a == -b);
                if eq_pos {
                    alt[i][j] = 1;
                    continue;
                } else if eq_neg {
                    alt[i][j] = -1;
                    continue;
                }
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
fn cob_q_definition(
    experiment_id: &str,
    title: &str,
    session_id_override: Option<&str>,
    session_title: &str,
    group_id: &str,
    group_title: &str,
    d: usize,
    rank: usize,
    rem_dim: usize,
    source: &str,
    bp_mode: bool,
) -> serde_json::Value {
    use serde_json::json;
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
        "description": format!("Exact Q/Z[1/2] CoB search (d={d}, R={rank}, R-d={rem_dim}, bp={bp_mode}) on {source}. Verified exact BigRat ALT*CoB==M and SLP at every winner."),
        "datasets": [
            {
                "id": "cobq-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 1),
                    int_dim("best_q", "Best leg ops q", 0),
                    num("best_c_leg", "Best C_leg", "", false, 6),
                    int_dim("best_canon", "Canonical rows", 0),
                    int_dim("evals", "Evaluations", 0),
                    num("evals_per_s", "Eval/s", "eval/s", true, 1)
                ]
            },
            {
                "id": "cobq-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    int_dim("best_q", "Best leg ops q", 0),
                    int_dim("floor_q", "Distinct-row floor (R-d)", 0),
                    int_dim("gap_to_floor", "Slack vs floor", 0),
                    num("best_c_leg", "Best C_leg", "", false, 6),
                    {"id": "best_c_exact", "type": "string", "label": "Exact C_leg"},
                    int_dim("best_canon", "Canonical rows", 0),
                    int_dim("evals", "Evaluations", 0),
                    num("evals_per_s", "Eval/s", "eval/s", true, 1),
                    {"id": "status", "type": "string", "label": "Status"},
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "trial-identity",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "ring", "type": "string", "label": "Ring"},
                    {"id": "tensor", "type": "string", "label": "Tensor"},
                    int_dim("start_rank", "Start ops q", 0),
                    int_dim("target_rank", "Target ops q", 0),
                    {"id": "policies", "type": "string", "label": "Policy"},
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "summary",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "policy", "type": "string", "label": "Policy"},
                    int_dim("start_rank", "Start ops q", 0),
                    int_dim("best_rank", "Best ops q", 0),
                    int_dim("target", "Target ops q", 0),
                    num("wall_s", "Wall time", "s", false, 1)
                ]
            }
        ],
        "widgets": [
            {"id": "kpi-summary", "title": "Current verified best", "kind": "table", "datasets": ["cobq-kpis-v1"]},
            {
                "id": "q-progress",
                "title": "Best verified leg operations q (vs R-d floor)",
                "kind": "chart",
                "datasets": ["cobq-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "minInterval": 1, "name": "Ops q"},
                        {"type": "value", "position": "right", "min": 0, "name": "eval/s"}
                    ],
                    "series": [
                        {
                            "name": "Best q",
                            "type": "line",
                            "step": "end",
                            "showSymbol": true,
                            "yAxisIndex": 0,
                            "encode": {"x": "elapsed_s", "y": "best_q"},
                            "markLine": {"silent": true, "symbol": "none", "data": [{"yAxis": rem_dim, "name": "Floor R-d"}]}
                        },
                        {
                            "name": "Eval/s",
                            "type": "line",
                            "showSymbol": false,
                            "yAxisIndex": 1,
                            "encode": {"x": "elapsed_s", "y": "evals_per_s"}
                        }
                    ]
                }
            }
        ],
        "layout": [
            {
                "title": format!("{title} (d={d})"),
                "panels": [
                    {"title": "Current verified best", "columns": 1, "widgets": ["kpi-summary"]},
                    {"title": "Convergence", "columns": 1, "widgets": ["q-progress"]}
                ]
            }
        ]
    });
    let sess_opt = session_id_override
        .map(str::to_string)
        .or_else(|| std::env::var("A2_SESSION").ok());
    if let Some(sess) = sess_opt {
        if mv_protocol::valid_id(&sess) {
            def["session"] = json!({
                "id": sess,
                "title": session_title,
                "group_id": group_id,
                "group_title": group_title
            });
        }
    }
    def
}

#[allow(clippy::too_many_arguments)]
fn emit_cob_q_telemetry(
    pub_opt: &Option<crate::telemetry::Publisher>,
    status: &str,
    elapsed_s: f64,
    rem_dim: usize,
    start_q: usize,
    best_q: usize,
    target_q: usize,
    ring_label: &str,
    tensor_label: &str,
    policy_label: &str,
    best_canon: usize,
    evals: usize,
) {
    let Some(publisher) = pub_opt.as_ref() else { return };
    if best_q == usize::MAX {
        return;
    }
    let init_q = if start_q == usize::MAX { best_q } else { start_q };
    let eps = if elapsed_s > 0.0 { Some(evals as f64 / elapsed_s) } else { None };
    let c_val = best_q as f64 / rem_dim as f64;
    let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
    let mut ds = serde_json::Map::new();
    ds.insert("cobq-progress-v1".into(), serde_json::json!([{
        "time": crate::telemetry::now(),
        "elapsed_s": elapsed_s,
        "best_q": best_q,
        "best_c_leg": c_val,
        "best_canon": best_canon,
        "evals": evals,
        "evals_per_s": eps
    }]));
    ds.insert("cobq-kpis-v1".into(), serde_json::json!([{
        "best_q": best_q,
        "floor_q": rem_dim,
        "gap_to_floor": best_q.saturating_sub(rem_dim),
        "best_c_leg": c_val,
        "best_c_exact": format!("{best_q}/{rem_dim}"),
        "best_canon": best_canon,
        "evals": evals,
        "evals_per_s": eps,
        "status": status,
        "a2_run_id": a2_run_id
    }]));
    ds.insert("trial-identity".into(), serde_json::json!([{
        "ring": ring_label,
        "tensor": tensor_label,
        "start_rank": init_q,
        "target_rank": target_q,
        "policies": policy_label,
        "a2_run_id": a2_run_id
    }]));
    ds.insert("summary".into(), serde_json::json!([{
        "policy": policy_label,
        "start_rank": init_q,
        "best_rank": best_q,
        "target": target_q,
        "wall_s": elapsed_s
    }]));
    publisher.emit(ds, status);
}

/// Fast signed Boyar-Peralta linear-SLP heuristic over exact integers for small-to-medium
/// matrices (e.g. 48x16 4x4:48 ALT). Exact dist=0 / dist=1 zero-waste closure + L1 drop scoring.
fn solve_once_signed_bp(
    n_in: usize,
    targets_in: &[Vec<i64>],
    out_shifts: &[i32],
    allow_row_sign: bool,
    rng: &mut StdRng,
    top_k: usize,
    cutoff: usize,
) -> Option<QCircuit> {
    let m = targets_in.len();
    let mut base: Vec<Vec<i64>> = Vec::with_capacity(n_in + 128);
    let mut base_map: HashMap<Vec<i64>, usize> = HashMap::with_capacity(n_in + 128);
    for j in 0..n_in {
        let mut e = vec![0i64; n_in];
        e[j] = 1;
        base_map.insert(e.clone(), j);
        base.push(e);
    }
    // Canonicalize targets up to sign if allow_row_sign.
    let mut t_vecs: Vec<Vec<i64>> = Vec::with_capacity(m);
    let mut t_sign: Vec<i8> = vec![1; m];
    for r in 0..m {
        let row = &targets_in[r];
        if allow_row_sign {
            let sgn = row.iter().find(|&&v| v != 0).map(|&v| if v > 0 { 1i8 } else { -1i8 }).unwrap_or(1i8);
            t_sign[r] = sgn;
            t_vecs.push(row.iter().map(|&v| v * sgn as i64).collect());
        } else {
            t_vecs.push(row.clone());
        }
    }
    let vec_key = |v: &[i64]| -> (Vec<i64>, i8) {
        let sgn = v.iter().find(|&&x| x != 0).map(|&x| if x > 0 { 1i8 } else { -1i8 }).unwrap_or(1i8);
        (v.iter().map(|&x| x * sgn as i64).collect(), sgn)
    };
    let mut gates: Vec<Gate> = Vec::new();
    let mut outputs: Vec<(usize, i8)> = vec![(0, 1); m];
    let mut done = vec![false; m];
    let mut rem_targets = 0usize;
    // Fast initial exact match + dist initialization (L1 norm - 1 upper bound, 1 if achievable in 1 op).
    let mut dist = vec![0usize; m];
    let mut max_abs = 1i64;
    for r in 0..m {
        let (ck, sgn) = vec_key(&t_vecs[r]);
        if ck.iter().all(|&x| x == 0) {
            done[r] = true;
            continue;
        }
        for &v in &ck {
            let av = v.abs();
            if av > max_abs { max_abs = av; }
        }
        if let Some(&idx) = base_map.get(&ck) {
            done[r] = true;
            outputs[r] = (idx, if allow_row_sign { t_sign[r] * sgn } else { sgn });
        } else {
            let l1: i64 = ck.iter().map(|x| x.abs()).sum();
            dist[r] = (l1 as usize).saturating_sub(1);
            rem_targets += 1;
        }
    }
    let cap_abs = (max_abs * 2).max(4);
    let mut cand_buf = vec![0i64; n_in];
    let mut tmp_key = vec![0i64; n_in];
    // Map each unsolved target canonical key -> indices.
    let mut t_lookup: HashMap<Vec<i64>, Vec<(usize, i8)>> = HashMap::new();
    for r in 0..m {
        if !done[r] {
            let (ck, sgn) = vec_key(&t_vecs[r]);
            t_lookup.entry(ck).or_default().push((r, sgn));
        }
    }

    let add_wire = |v: Vec<i64>, a: usize, b: usize, sign: i8, base: &mut Vec<Vec<i64>>, base_map: &mut HashMap<Vec<i64>, usize>, gates: &mut Vec<Gate>, done: &mut [bool], outputs: &mut [(usize, i8)], t_lookup: &mut HashMap<Vec<i64>, Vec<(usize, i8)>>, rem_targets: &mut usize| {
        let wid = base.len();
        let (ck, ksgn) = {
            let sgn = v.iter().find(|&&x| x != 0).map(|&x| if x > 0 { 1i8 } else { -1i8 }).unwrap_or(1i8);
            (v.iter().map(|&x| x * sgn as i64).collect::<Vec<i64>>(), sgn)
        };
        let (ga, gb, gsign, wsgn) = if ksgn >= 0 {
            (a, b, sign, 1i8)
        } else if sign < 0 {
            (b, a, -1i8, 1i8)
        } else {
            (a, b, 1i8, -1i8)
        };
        gates.push(Gate { a: ga, b: gb, sign: gsign });
        base_map.insert(ck.clone(), wid);
        base.push(ck.clone());
        if let Some(hits) = t_lookup.remove(&ck) {
            for (r, tsgn) in hits {
                if !done[r] {
                    done[r] = true;
                    *rem_targets -= 1;
                    // ck == tsgn * t_vecs[r] and wire == wsgn * ck -> t_vecs[r] == wsgn * tsgn * wire
                    let os = if allow_row_sign { t_sign[r] * tsgn * wsgn } else { tsgn * wsgn };
                    outputs[r] = (wid, os);
                }
            }
        }
    };

    while rem_targets > 0 {
        if gates.len() >= cutoff {
            return None;
        }
        // Step 1: exact dist=1 check (any unsolved target == b_i +/- b_j).
        let nb = base.len();
        let mut d1_cands: Vec<(usize, usize, i8)> = Vec::new();
        for i in 0..nb {
            for j in i..nb {
                // a + b
                let mut ok_p = true;
                let mut fnz_p = 0i64;
                for c in 0..n_in {
                    let vv = base[i][c] + base[j][c];
                    if vv.abs() > cap_abs { ok_p = false; break; }
                    cand_buf[c] = vv;
                    if fnz_p == 0 && vv != 0 { fnz_p = vv; }
                }
                if ok_p && fnz_p != 0 {
                    for c in 0..n_in { tmp_key[c] = cand_buf[c] * fnz_p.signum(); }
                    if t_lookup.contains_key(&tmp_key) {
                        d1_cands.push((i, j, 1));
                    }
                }
                if i == j { continue; }
                // a - b
                let mut ok_m = true;
                let mut fnz_m = 0i64;
                for c in 0..n_in {
                    let vv = base[i][c] - base[j][c];
                    if vv.abs() > cap_abs { ok_m = false; break; }
                    cand_buf[c] = vv;
                    if fnz_m == 0 && vv != 0 { fnz_m = vv; }
                }
                if ok_m && fnz_m != 0 {
                    for c in 0..n_in { tmp_key[c] = cand_buf[c] * fnz_m.signum(); }
                    if t_lookup.contains_key(&tmp_key) {
                        d1_cands.push((i, j, -1));
                    }
                }
            }
        }
        if !d1_cands.is_empty() {
            let (a, b, sgn) = d1_cands[rng.gen_range(0..d1_cands.len())];
            let v: Vec<i64> = (0..n_in).map(|c| base[a][c] + (sgn as i64) * base[b][c]).collect();
            add_wire(v, a, b, sgn, &mut base, &mut base_map, &mut gates, &mut done, &mut outputs, &mut t_lookup, &mut rem_targets);
            continue;
        }
        // Step 2: Boyar-Peralta scoring of candidate new wires b_i +/- b_j.
        // Score = count of targets reduced to dist=1 + L1 drop proxy (sum of max(0, |t[c]| - |t[c] - s*cand[c]|)).
        let unsolved: Vec<usize> = (0..m).filter(|&r| !done[r]).collect();
        let mut best_cands: Vec<(i64, usize, usize, i8)> = Vec::new();
        // Fast pair sampling if nb is large.
        let sample_all = nb <= 36;
        let max_pairs = if sample_all { usize::MAX } else { 420 };
        let mut tried = 0usize;
        'outer: for i in 0..nb {
            for j in (i + 1)..nb {
                if !sample_all && rng.gen_bool(0.45) { continue; }
                for &sgn in &[1i8, -1i8] {
                    let mut ok = true;
                    let mut fnz = 0i64;
                    let mut c_l1 = 0i64;
                    for c in 0..n_in {
                        let vv = base[i][c] + (sgn as i64) * base[j][c];
                        let av = vv.abs();
                        if av > max_abs { ok = false; break; }
                        cand_buf[c] = vv;
                        c_l1 += av;
                        if fnz == 0 && vv != 0 { fnz = vv; }
                    }
                    if !ok || fnz == 0 || c_l1 < 2 { continue; }
                    for c in 0..n_in { tmp_key[c] = cand_buf[c] * fnz.signum(); }
                    if base_map.contains_key(&tmp_key) { continue; }
                    // Score how many unsolved targets match (tmp_key +/- b) or shrink in L1 norm when tmp_key is added/subtracted.
                    let mut score = 0i64;
                    for &r in &unsolved {
                        let tr = &t_vecs[r];
                        let mut dp = 0i64;
                        let mut dm = 0i64;
                        for c in 0..n_in {
                            let tc = tr[c];
                            let kc = tmp_key[c];
                            let at = tc.abs();
                            dp += at - (tc - kc).abs();
                            dm += at - (tc + kc).abs();
                        }
                        let gain = dp.max(dm);
                        if gain > 0 {
                            let rem_l1 = tr.iter().map(|x| x.abs()).sum::<i64>() - gain;
                            score += gain * 4;
                            if rem_l1 <= 1 {
                                score += 60; // nearly exact hit!
                            } else if rem_l1 == 2 {
                                score += 20;
                            }
                        }
                    }
                    if score > 0 {
                        if best_cands.len() < top_k {
                            best_cands.push((score, i, j, sgn));
                            best_cands.sort_unstable_by(|x, y| y.0.cmp(&x.0));
                        } else if score > best_cands[top_k - 1].0 {
                            best_cands[top_k - 1] = (score, i, j, sgn);
                            best_cands.sort_unstable_by(|x, y| y.0.cmp(&x.0));
                        }
                    }
                    tried += 1;
                    if tried >= max_pairs { break 'outer; }
                }
            }
        }
        if best_cands.is_empty() {
            // Guaranteed progress fallback: peel one nonzero coordinate from the first unsolved target.
            let r = unsolved[0];
            let tr = &t_vecs[r];
            let nz_cols: Vec<usize> = (0..n_in).filter(|&c| tr[c] != 0).collect();
            if nz_cols.len() < 2 {
                // Single scaled entry: build by doubling base[c0].
                let c0 = nz_cols[0];
                let v: Vec<i64> = (0..n_in).map(|c| if c == c0 { 2 } else { 0 }).collect();
                add_wire(v, c0, c0, 1, &mut base, &mut base_map, &mut gates, &mut done, &mut outputs, &mut t_lookup, &mut rem_targets);
            } else {
                let (c0, c1) = (nz_cols[0], nz_cols[1]);
                let sgn = if (tr[c0] > 0) == (tr[c1] > 0) { 1i8 } else { -1i8 };
                let v: Vec<i64> = (0..n_in).map(|c| base[c0][c] + (sgn as i64) * base[c1][c]).collect();
                add_wire(v, c0, c1, sgn, &mut base, &mut base_map, &mut gates, &mut done, &mut outputs, &mut t_lookup, &mut rem_targets);
            }
        } else {
            let pick = if best_cands.len() == 1 { 0 } else { rng.gen_range(0..best_cands.len().min(top_k.max(1))) };
            let (_, a, b, sgn) = best_cands[pick];
            let v: Vec<i64> = (0..n_in).map(|c| base[a][c] + (sgn as i64) * base[b][c]).collect();
            add_wire(v, a, b, sgn, &mut base, &mut base_map, &mut gates, &mut done, &mut outputs, &mut t_lookup, &mut rem_targets);
        }
    }
    Some(QCircuit { n_in, gates, outputs, out_shifts: out_shifts.to_vec() })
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
    bp_mode: bool,
    visualis_spool: Option<&Path>,
    no_telemetry: bool,
    experiment_id: Option<&str>,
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

    // Optional Visualis v1 publisher (explicit spool, or VISUALIS_SPOOL / MV_SPOOL).
    let spool_opt = if no_telemetry {
        None
    } else if let Some(sp) = visualis_spool {
        Some(sp.to_path_buf())
    } else {
        crate::telemetry::configured_spool()?
    };
    let publisher: Option<crate::telemetry::Publisher> = if let Some(ref spool) = spool_opt {
        let eid = experiment_id
            .map(str::to_string)
            .or_else(|| std::env::var("A2_RUN_ID").ok().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| format!("cob-q-d{d}-{}", crate::telemetry::id()));
        let title = format!("4x4:{m_rows} Z[1/2] CoB d={d} ({})", matrix_path.file_name().and_then(|s| s.to_str()).unwrap_or("M"));
        let def = cob_q_definition(&eid, &title, None, &title, "cob-q", "4x4 Z[1/2] CoB", d, m_rows, rem_dim, &matrix_path.display().to_string(), bp_mode);
        let p = crate::telemetry::Publisher::open_definition(spool, def)?;
        if let Ok(run_id) = std::env::var("A2_RUN_ID") {
            if !run_id.trim().is_empty() {
                let _ = write_atomic_text(Path::new(".a2/mv-experiment"), &format!("{} {eid}\n", run_id.trim()));
            }
        }
        Some(p)
    } else {
        None
    };

    // Best tracked as (best_q, best_canon) minimizing q / (m_rows - d).
    let best_q = AtomicUsize::new(usize::MAX);
    let best_canon = AtomicUsize::new(0);
    let total_eval = AtomicUsize::new(0);
    let stop_flag = AtomicBool::new(false);
    let save_lock = std::sync::Mutex::new(());
    let start = Instant::now();
    let deadline = start + Duration::from_secs(time_budget_s.max(1));
    let stop_path = out_prefix.and_then(|op| op.parent()).and_then(|dir| dir.parent()).map(|s| s.join(".a2/stop"));
    let last_mv_ns = std::sync::atomic::AtomicU64::new(0);

    // Evaluate cob_init immediately if present; fail loudly if it does not factor M exactly.
    if let Some(ref ci) = cob_init {
        let Some(alt_i) = factor_alt_fast_int(&m_int, ci, k) else {
            bail!(
                "cob_init {} failed exact integer factorization ALT*CoB==M (rank < {k} or coefficient |c| > 8 at scale 2^{scale_exp})",
                cob_init_path.map(|p| p.display().to_string()).unwrap_or_default()
            );
        };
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
                if ci[i][j] != 0 {
                    cob_data[i * k + j] = BigRat::from_i64(ci[i][j]).div(&scale_rat);
                }
            }
        }
        let alt_sms = SmsMatrix { rows: m_rows, cols: d, kind: 'Q', data: alt_data };
        let cob_sms = SmsMatrix { rows: d, cols: k, kind: 'Q', data: cob_data };
        verify_alt_cob_exact_q(&alt_sms, &cob_sms, &mat)
            .context("cob_init failed exact BigRat verification ALT*CoB==M")?;
        let zero_shifts = vec![0i32; m_rows];
        let adj = find_exact_triangles(&alt_i);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut init_best: Option<QCircuit> = None;
        for t in 0..64 {
            if let Some(c) = solve_once_signed_gi(
                d, &alt_i, &zero_shifts, &adj, (t % 3) != 0, &mut rng,
                [1, 2, 3, 5, 8][t % 5], [0, 25, 80, 150][(t / 5) % 4], (t & 1) == 0, best_q.load(Ordering::Relaxed),
            ) {
                let q = c.gates.len();
                if q < best_q.load(Ordering::Relaxed) {
                    best_q.store(q, Ordering::Relaxed);
                    init_best = Some(c);
                }
            }
        }
        if bp_mode {
            for t in 0..32 {
                let topk = [1, 2, 3, 4][t % 4];
                if let Some(c) = solve_once_signed_bp(
                    d, &alt_i, &zero_shifts, true, &mut rng, topk, best_q.load(Ordering::Relaxed),
                ) {
                    let q = c.gates.len();
                    if q < best_q.load(Ordering::Relaxed) {
                        best_q.store(q, Ordering::Relaxed);
                        init_best = Some(c);
                    }
                }
            }
        }
        let canon = alt_i.iter().filter(|r| r.iter().filter(|&&x| x != 0).count() == 1).count();
        best_canon.store(canon, Ordering::Relaxed);
        if let Some(c) = init_best {
            verify_circuit_exact_q(&c, &alt_sms, true)
                .context("cob_init initial SLP verification failed")?;
            let (slp_text, adds, shifts, _, _) = c.prune_and_format(true);
            let q_tot = adds + shifts;
            best_q.store(q_tot, Ordering::Relaxed);
            println!(
                "COB-Q init VERIFIED: d={d} q={q_tot} (adds={adds} shifts={shifts} canon={canon}) C_leg={:.6} ({q_tot}/{rem_dim})",
                q_tot as f64 / rem_dim as f64
            );
            emit_cob_q_telemetry(&publisher, "running", start.elapsed().as_secs_f64(), rem_dim, q_tot, q_tot, rem_dim, "Z[1/2]", &format!("{m_rows}x{k}"), "cob-q", canon, 0);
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
                    "evals": 0, "elapsed_s": start.elapsed().as_secs_f64(),
                    "from_init": true
                });
                let _ = write_atomic_text(Path::new(&format!("{base}-d{d}-best.json")), &(serde_json::to_string_pretty(&summary).unwrap() + "\n"));
            }
        } else {
            println!("COB-Q init FACTORED & VERIFIED: d={d} canon={canon} (no initial circuit found within budget)");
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
            let bc_ref = &best_canon;
            let te_ref = &total_eval;
            let stop_ref = &stop_flag;
            let lock_ref = &save_lock;
            let sp_ref = &stop_path;
            let sr_ref = &scale_rat;
            let pub_ref = &publisher;
            let lmv_ref = &last_mv_ns;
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
                            let now_ms = start.elapsed().as_millis() as u64;
                            let prev_ms = lmv_ref.load(Ordering::Relaxed);
                            if now_ms.saturating_sub(prev_ms) >= 30_000 {
                                lmv_ref.store(now_ms, Ordering::Relaxed);
                                emit_cob_q_telemetry(
                                    pub_ref,
                                    "running",
                                    start.elapsed().as_secs_f64(),
                                    rem_dim,
                                    bq_ref.load(Ordering::Relaxed),
                                    bq_ref.load(Ordering::Relaxed),
                                    rem_dim,
                                    "Z[1/2]",
                                    &format!("{m_rows}x{k}"),
                                    "cob-q",
                                    bc_ref.load(Ordering::Relaxed),
                                    te_ref.load(Ordering::Relaxed),
                                );
                            }
                        }
                    }
                    // Mutate 1..3 rows of cur_cob (or full random restart periodically).
                    let cand = if (local_eval & 0x1ff) == 0 {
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
                    if (local_eval & 0xff) == 0 {
                        te_ref.fetch_add(0x100, Ordering::Relaxed);
                    }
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
                    let gi_trials = if bp_mode { 4 } else { 8 };
                    for t in 0..gi_trials {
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
                    if bp_mode {
                        for t in 0..6 {
                            let topk = [1, 2, 3, 4][t % 4];
                            if let Some(c) = solve_once_signed_bp(
                                d, &alt_i, &zero_shifts, true, &mut rng, topk,
                                best_local_g.min(cur_bq.saturating_add(6)),
                            ) {
                                let g = c.gates.len();
                                if g < best_local_g {
                                    best_local_g = g;
                                    best_local_c = Some(c);
                                }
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
                                    bc_ref.store(canon, Ordering::Relaxed);
                                    println!(
                                        "[t={el:.1}s eval={ev}] COB-Q BEST d={d} q={q_tot} (adds={adds} shifts={shifts} canon={canon}) C_leg={:.6} ({q_tot}/{rem_dim})",
                                        q_tot as f64 / rem_dim as f64
                                    );
                                    emit_cob_q_telemetry(pub_ref, "running", el, rem_dim, q_tot, q_tot, rem_dim, "Z[1/2]", &format!("{m_rows}x{k}"), "cob-q", canon, ev);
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
                }
                te_ref.fetch_add(local_eval & 0xff, Ordering::Relaxed);
            }));
        }
        for h in hs { h.join().unwrap(); }
    });
    let ev = total_eval.load(Ordering::Relaxed);
    let el = start.elapsed().as_secs_f64();
    let bq = best_q.load(Ordering::Relaxed);
    let bc = best_canon.load(Ordering::Relaxed);
    let stopped = stop_path.as_deref().is_some_and(|p| p.exists());
    emit_cob_q_telemetry(&publisher, if stopped { "stopped" } else { "completed" }, el, rem_dim, bq, bq, rem_dim, "Z[1/2]", &format!("{m_rows}x{k}"), "cob-q", bc, ev);
    drop(publisher);
    println!("COB-Q done: t={el:.1}s eval={ev} ({:.0}/s) best_q={bq} C_leg={:.6}", ev as f64 / el.max(1e-6), bq as f64 / rem_dim as f64);
    if stopped {
        std::process::exit(75);
    }
    Ok(())
}

// ============================================================================
// Exact Z_T reverse-peeling triangle-DAG alternative-basis builder (4x4:R)
// ============================================================================

fn parse_zt_scheme_4x4(path: &Path) -> Result<(usize, [Vec<Vec<i64>>; 3])> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut legs: [Vec<Vec<i64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut shape_ok = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(sh) = line.strip_prefix("shape=") {
            if sh.trim() != "4x4x4" {
                bail!("expected shape=4x4x4, got {sh}");
            }
            shape_ok = true;
            continue;
        }
        let (_, rest) = line
            .split_once(':')
            .with_context(|| format!("bad scheme line: {line}"))?;
        let parts: Vec<&str> = rest.split_whitespace().collect();
        if parts.len() != 3 {
            bail!("expected 3 legs on line: {line}");
        }
        for m in 0..3 {
            if parts[m].len() != 16 {
                bail!("expected 16 chars in leg {m}: {}", parts[m]);
            }
            let row: Vec<i64> = parts[m]
                .chars()
                .map(|c| match c {
                    '0' => Ok(0i64),
                    '+' => Ok(1i64),
                    '-' => Ok(-1i64),
                    _ => bail!("non-ternary char '{c}' in leg {m}"),
                })
                .collect::<Result<_>>()?;
            legs[m].push(row);
        }
    }
    if !shape_ok {
        bail!("missing shape=4x4x4 header in {}", path.display());
    }
    let rank = legs[0].len();
    if rank == 0 {
        bail!("empty scheme {}", path.display());
    }
    Ok((rank, legs))
}

fn transpose_4x4_rows(rows: &[Vec<i64>]) -> Vec<Vec<i64>> {
    rows.iter()
        .map(|r| {
            let mut out = vec![0i64; 16];
            for i in 0..4 {
                for j in 0..4 {
                    out[j * 4 + i] = r[i * 4 + j];
                }
            }
            out
        })
        .collect()
}

fn verify_brent_4x4_int(l: &[Vec<i64>], r: &[Vec<i64>], p: &[Vec<i64>]) -> Result<()> {
    let rank = l.len();
    if r.len() != rank || p.len() != rank {
        bail!("mismatched ranks in Brent check");
    }
    // Check sum_t L[t, i*4+k] * R[t, kp*4+j] * P[t, ip*4+jp] == delta(i,ip)*delta(k,kp)*delta(j,jp)
    for i in 0..4 {
        for k in 0..4 {
            let a = i * 4 + k;
            for kp in 0..4 {
                for j in 0..4 {
                    let b = kp * 4 + j;
                    for ip in 0..4 {
                        for jp in 0..4 {
                            let c = ip * 4 + jp;
                            let mut s = 0i64;
                            for t in 0..rank {
                                s += l[t][a] * r[t][b] * p[t][c];
                            }
                            let want = if i == ip && k == kp && j == jp { 1 } else { 0 };
                            if s != want {
                                bail!(
                                    "Brent mismatch at ({i},{k})x({kp},{j})->({ip},{jp}): got {s}, want {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Canonical representation up to sign: returns (keys, row_to_key, row_to_sign).
fn canonicalize_rows_zt(rows: &[Vec<i64>]) -> (Vec<Vec<i64>>, Vec<usize>, Vec<i8>) {
    let mut keys: Vec<Vec<i64>> = Vec::new();
    let mut key_map: HashMap<Vec<i64>, usize> = HashMap::new();
    let mut row_to_key = Vec::with_capacity(rows.len());
    let mut row_to_sign = Vec::with_capacity(rows.len());
    for r in rows {
        let sgn = r
            .iter()
            .find(|&&v| v != 0)
            .map(|&v| if v > 0 { 1i8 } else { -1i8 })
            .unwrap_or(1i8);
        let key: Vec<i64> = r.iter().map(|&v| v * sgn as i64).collect();
        let idx = if let Some(&i) = key_map.get(&key) {
            i
        } else {
            let i = keys.len();
            key_map.insert(key.clone(), i);
            keys.push(key);
            i
        };
        row_to_key.push(idx);
        row_to_sign.push(sgn);
    }
    (keys, row_to_key, row_to_sign)
}

/// Find all unordered exact Z_T triangles (a, b, c) with a < b < c where
/// keys[a] + s * keys[b] == s_c * keys[c] (all coordinates in {-1, 0, 1}).
fn find_zt_triangles(keys: &[Vec<i64>]) -> Vec<(usize, usize, usize)> {
    let u = keys.len();
    let dim = keys[0].len();
    let mut kmap: HashMap<Vec<i64>, usize> = HashMap::with_capacity(u);
    for (i, k) in keys.iter().enumerate() {
        kmap.insert(k.clone(), i);
    }
    let mut tris: Vec<(usize, usize, usize)> = Vec::new();
    let mut seen: std::collections::HashSet<(usize, usize, usize)> = std::collections::HashSet::new();
    let mut sm = vec![0i64; dim];
    let mut cr = vec![0i64; dim];
    for i in 0..u {
        for j in (i + 1)..u {
            for &s in &[1i64, -1i64] {
                let mut ok = true;
                let mut first_nz = 0i64;
                for t in 0..dim {
                    let v = keys[i][t] + s * keys[j][t];
                    if v < -1 || v > 1 {
                        ok = false;
                        break;
                    }
                    sm[t] = v;
                    if first_nz == 0 && v != 0 {
                        first_nz = v;
                    }
                }
                if !ok || first_nz == 0 {
                    continue;
                }
                for t in 0..dim {
                    cr[t] = sm[t] * first_nz;
                }
                if let Some(&k) = kmap.get(&cr) {
                    if k != i && k != j {
                        let mut tri = [i, j, k];
                        tri.sort_unstable();
                        let tup = (tri[0], tri[1], tri[2]);
                        if seen.insert(tup) {
                            tris.push(tup);
                        }
                    }
                }
            }
        }
    }
    tris
}

/// Relation keys[rem] == s_a * keys[a] + s_b * keys[b].
#[derive(Clone, Copy, Debug)]
struct ZtPeelStep {
    rem: usize,
    a: usize,
    b: usize,
    s_a: i8,
    s_b: i8,
}

fn zt_relation_signs(keys: &[Vec<i64>], rem: usize, a: usize, b: usize) -> (i8, i8) {
    let dim = keys[0].len();
    for &s_a in &[1i8, -1i8] {
        for &s_b in &[1i8, -1i8] {
            let mut ok = true;
            for t in 0..dim {
                if keys[rem][t] != (s_a as i64) * keys[a][t] + (s_b as i64) * keys[b][t] {
                    ok = false;
                    break;
                }
            }
            if ok {
                return (s_a, s_b);
            }
        }
    }
    unreachable!("triangle vertices must satisfy a +/- b = +/- c");
}

fn peel_zt_best(keys: &[Vec<i64>], tris: &[(usize, usize, usize)], trials: usize, seed: u64) -> (Vec<usize>, Vec<ZtPeelStep>) {
    let u = keys.len();
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); u];
    for (ti, &(a, b, c)) in tris.iter().enumerate() {
        inc[a].push(ti);
        inc[b].push(ti);
        inc[c].push(ti);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut best_d = u;
    let mut best_steps: Vec<ZtPeelStep> = Vec::new();
    let mut best_alive = vec![true; u];
    for mode in 0..trials.max(1) {
        let mut alive = vec![true; u];
        let mut deg = vec![0usize; u];
        let mut steps: Vec<ZtPeelStep> = Vec::new();
        let mut rem_cnt = u;
        loop {
            deg.fill(0);
            for &(a, b, c) in tris {
                if alive[a] && alive[b] && alive[c] {
                    deg[a] += 1;
                    deg[b] += 1;
                    deg[c] += 1;
                }
            }
            let cands: Vec<usize> = (0..u).filter(|&v| deg[v] > 0).collect();
            if cands.is_empty() {
                break;
            }
            let pick = if mode == 0 {
                *cands.iter().min_by_key(|&&v| (deg[v], v)).unwrap()
            } else if mode == 1 {
                *cands.iter().max_by_key(|&&v| (deg[v], std::cmp::Reverse(v))).unwrap()
            } else {
                // Inverse-degree-squared weighted pick favors breaking minimal triangles.
                let weights: Vec<f64> = cands.iter().map(|&v| 1.0 / ((deg[v] as f64) * (deg[v] as f64))).collect();
                let sum: f64 = weights.iter().sum();
                let mut draw = rng.gen::<f64>() * sum;
                let mut chosen = cands[cands.len() - 1];
                for (idx, &w) in weights.iter().enumerate() {
                    if draw <= w {
                        chosen = cands[idx];
                        break;
                    }
                    draw -= w;
                }
                chosen
            };
            let mut active_tris = Vec::new();
            for &ti in &inc[pick] {
                let (a, b, c) = tris[ti];
                if alive[a] && alive[b] && alive[c] {
                    active_tris.push((a, b, c));
                }
            }
            let (a, b, c) = if mode < 2 {
                active_tris[0]
            } else {
                active_tris[rng.gen_range(0..active_tris.len())]
            };
            let (x, y) = if a == pick { (b, c) } else if b == pick { (a, c) } else { (a, b) };
            let (s_x, s_y) = zt_relation_signs(keys, pick, x, y);
            steps.push(ZtPeelStep { rem: pick, a: x, b: y, s_a: s_x, s_b: s_y });
            alive[pick] = false;
            rem_cnt -= 1;
        }
        if rem_cnt < best_d {
            best_d = rem_cnt;
            best_steps = steps;
            best_alive = alive;
        }
    }
    let base_keys: Vec<usize> = (0..u).filter(|&v| best_alive[v]).collect();
    (base_keys, best_steps)
}

fn mat_i64_to_sms(mat: &[Vec<i64>]) -> SmsMatrix {
    let rows = mat.len();
    let cols = mat[0].len();
    let mut data = vec![BigRat::zero(); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            if mat[r][c] != 0 {
                data[r * cols + c] = BigRat::from_i64(mat[r][c]);
            }
        }
    }
    SmsMatrix { rows, cols, kind: 'Q', data }
}

fn mat_mul_i64(a: &[Vec<i64>], b: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let m = a.len();
    let k = a[0].len();
    let n = b[0].len();
    assert_eq!(k, b.len());
    let mut out = vec![vec![0i64; n]; m];
    for i in 0..m {
        for t in 0..k {
            let av = a[i][t];
            if av == 0 {
                continue;
            }
            for j in 0..n {
                out[i][j] += av * b[t][j];
            }
        }
    }
    out
}

/// Evaluate a strict PLinOpt `.slp` (only binary +/- and copy, 0 shifts, 0 unary negations)
/// over exact i64 and return (matrix, adds_subs, shifts, unary_negs).
fn eval_slp_strict_int(slp: &str, m: usize, n: usize) -> Result<(Vec<Vec<i64>>, usize, usize, usize)> {
    let mut env: HashMap<String, Vec<i64>> = HashMap::new();
    for j in 0..n {
        let mut v = vec![0i64; n];
        v[j] = 1;
        env.insert(format!("i{j}"), v);
    }
    let mut adds = 0usize;
    let shifts = 0usize;
    let mut uneg = 0usize;
    for raw in slp.lines() {
        let l = raw.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let body = l.strip_suffix(';').with_context(|| format!("missing ';' in {l}"))?;
        let (lhs, rhs) = body.split_once(":=").with_context(|| format!("missing ':=' in {l}"))?;
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        let val = if let Some((a, b)) = rhs.split_once('+') {
            adds += 1;
            let va = env.get(a.trim()).with_context(|| format!("undef {a}"))?;
            let vb = env.get(b.trim()).with_context(|| format!("undef {b}"))?;
            (0..n).map(|j| va[j] + vb[j]).collect()
        } else if let Some(rest) = rhs.strip_prefix('-') {
            uneg += 1;
            let va = env.get(rest.trim()).with_context(|| format!("undef {rest}"))?;
            (0..n).map(|j| -va[j]).collect()
        } else if let Some((a, b)) = rhs.split_once('-') {
            adds += 1;
            let va = env.get(a.trim()).with_context(|| format!("undef {a}"))?;
            let vb = env.get(b.trim()).with_context(|| format!("undef {b}"))?;
            (0..n).map(|j| va[j] - vb[j]).collect()
        } else if rhs.contains('*') || rhs.contains('/') {
            bail!("unexpected shift/scaling in strict Z SLP: {l}");
        } else {
            env.get(rhs).with_context(|| format!("undef {rhs}"))?.clone()
        };
        env.insert(lhs.to_string(), val);
    }
    let mut out = Vec::with_capacity(m);
    for i in 0..m {
        let name = format!("o{i}");
        out.push(env.get(&name).with_context(|| format!("missing output {name}"))?.clone());
    }
    Ok((out, adds, shifts, uneg))
}

fn build_input_alt_zt(
    rank: usize,
    keys: &[Vec<i64>],
    row_to_key: &[usize],
    row_to_sign: &mut [i8],
    p_sign: &mut [i8],
    base_keys: &[usize],
    peel_steps: &[ZtPeelStep],
) -> (Vec<Vec<i64>>, Vec<Vec<i64>>, String) {
    let u = keys.len();
    let d = base_keys.len();
    let k_dim = keys[0].len();
    let mut cob = vec![vec![0i64; k_dim]; d];
    let mut wire_name = vec![String::new(); u];
    let mut wire_sign = vec![1i8; u];
    let mut key_vec = vec![vec![0i64; d]; u];
    for (j, &bk) in base_keys.iter().enumerate() {
        cob[j] = keys[bk].clone();
        wire_name[bk] = format!("i{j}");
        wire_sign[bk] = 1;
        key_vec[bk][j] = 1;
    }
    let mut lines = Vec::new();
    // Build peeled wires in reverse peeling order; avoid unary negations by flipping wire_sign if both terms negative.
    for (si, st) in peel_steps.iter().rev().enumerate() {
        let ea = st.s_a * wire_sign[st.a];
        let eb = st.s_b * wire_sign[st.b];
        let tname = format!("t{si}");
        let (ws, expr) = match (ea, eb) {
            (1, 1) => (1i8, format!("{}+{}", wire_name[st.a], wire_name[st.b])),
            (1, -1) => (1i8, format!("{}-{}", wire_name[st.a], wire_name[st.b])),
            (-1, 1) => (1i8, format!("{}-{}", wire_name[st.b], wire_name[st.a])),
            (-1, -1) => (-1i8, format!("{}+{}", wire_name[st.a], wire_name[st.b])),
            _ => unreachable!(),
        };
        lines.push(format!("{tname}:={expr};"));
        wire_name[st.rem] = tname;
        wire_sign[st.rem] = ws;
        for j in 0..d {
            key_vec[st.rem][j] =
                (ws as i64) * ((ea as i64) * key_vec[st.a][j] + (eb as i64) * key_vec[st.b][j]);
        }
    }
    // Emit outputs o0..o{rank-1}; absorb sign mismatch between row_to_sign[t] and wire_sign[key] into P[t].
    let mut alt = vec![vec![0i64; d]; rank];
    for t in 0..rank {
        let key = row_to_key[t];
        let want = row_to_sign[t];
        let got = wire_sign[key];
        if want != got {
            row_to_sign[t] = got;
            p_sign[t] = -p_sign[t];
        }
        lines.push(format!("o{t}:={};", wire_name[key]));
        alt[t] = key_vec[key].clone();
    }
    (alt, cob, lines.join("\n") + "\n")
}

fn build_output_alt_zt_tellegen(
    rank: usize,
    keys: &[Vec<i64>],
    row_to_key: &[usize],
    p_sign: &[i8],
    base_keys: &[usize],
    peel_steps: &[ZtPeelStep],
) -> (Vec<Vec<i64>>, Vec<Vec<i64>>, String) {
    let u = keys.len();
    let d = base_keys.len();
    let k_dim = keys[0].len();
    let mut groups: Vec<Vec<(usize, i8)>> = vec![Vec::new(); u];
    for t in 0..rank {
        groups[row_to_key[t]].push((t, p_sign[t]));
    }
    let mut lines = Vec::new();
    let mut tmp_id = 0usize;
    let mut acc_name = vec![String::new(); u];
    let mut acc_sign = vec![1i8; u];
    let mut acc_vec = vec![vec![0i64; rank]; u];
    // Step 1: accumulate duplicates sharing the same canonical key (rank - u additions, 0 unary negations).
    for k in 0..u {
        let g = &mut groups[k];
        if g.is_empty() {
            panic!("unused canonical key {k} in P");
        }
        let has_pos = g.iter().any(|&(_, s)| s > 0);
        if has_pos {
            let pos_i = g.iter().position(|&(_, s)| s > 0).unwrap();
            g.swap(0, pos_i);
            acc_sign[k] = 1;
        } else {
            acc_sign[k] = -1;
        }
        let (t0, s0) = g[0];
        let mut cur = format!("i{t0}");
        acc_vec[k][t0] = s0 as i64 * acc_sign[k] as i64; // always +1
        for &(tm, sm) in &g[1..] {
            let eff = sm * acc_sign[k];
            let nt = format!("t{tmp_id}");
            tmp_id += 1;
            let op = if eff > 0 { '+' } else { '-' };
            lines.push(format!("{nt}:={cur}{op}i{tm};"));
            acc_vec[k][tm] += eff as i64;
            cur = nt;
        }
        acc_name[k] = cur;
    }
    // Step 2: reverse-walk peeling steps (2*(u - d) additions, 0 unary negations).
    for st in peel_steps {
        let rname = acc_name[st.rem].clone();
        let rs = acc_sign[st.rem];
        for &(dst, s_dst) in &[(st.a, st.s_a), (st.b, st.s_b)] {
            let eff = acc_sign[dst] * rs * s_dst;
            let nt = format!("t{tmp_id}");
            tmp_id += 1;
            let op = if eff > 0 { '+' } else { '-' };
            lines.push(format!("{nt}:={}{op}{rname};", acc_name[dst]));
            for col in 0..rank {
                acc_vec[dst][col] += (eff as i64) * acc_vec[st.rem][col];
            }
            acc_name[dst] = nt;
        }
    }
    // Step 3: emit outputs o0..o{d-1} and CoB_P (16 x d).
    let mut alt = vec![vec![0i64; rank]; d];
    let mut cob = vec![vec![0i64; d]; k_dim];
    for (j, &bk) in base_keys.iter().enumerate() {
        lines.push(format!("o{j}:={};", acc_name[bk]));
        alt[j] = acc_vec[bk].clone();
        for r in 0..k_dim {
            cob[r][j] = (acc_sign[bk] as i64) * keys[bk][r];
        }
    }
    (alt, cob, lines.join("\n") + "\n")
}

fn opt_cob_mat_q(mat: &SmsMatrix, transpose: bool, trials: usize, threads: usize, seed: u64) -> Result<(String, usize, usize)> {
    let work_mat = if transpose { mat.transpose() } else { mat.clone() };
    let (rows, shifts) = matrix_to_dyadic_int_rows(&work_mat)?;
    let n_in = work_mat.cols;
    let adj = find_exact_triangles(&rows);
    let best_g = std::sync::Arc::new(AtomicUsize::new(usize::MAX));
    let best_c: std::sync::Arc<std::sync::Mutex<Option<QCircuit>>> = std::sync::Arc::new(std::sync::Mutex::new(None));
    let nt = threads.max(1);
    let per = (trials.max(nt) + nt - 1) / nt;
    thread::scope(|s| {
        let mut hs = Vec::new();
        for tid in 0..nt {
            let r_ref = &rows;
            let sh_ref = &shifts;
            let adj_ref = &adj;
            let bg = std::sync::Arc::clone(&best_g);
            let bc = std::sync::Arc::clone(&best_c);
            hs.push(s.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed.wrapping_add((tid as u64 + 1) * 0x9E37_79B9_7F4A_7C15));
                for t in 0..per {
                    let cur = bg.load(Ordering::Relaxed);
                    if let Some(c) = solve_once_signed_gi(
                        n_in, r_ref, sh_ref, adj_ref, (t % 3) != 0, &mut rng,
                        [1, 2, 3, 5, 8][t % 5], [0, 20, 60, 140][(t / 5) % 4], (t & 1) == 0,
                        cur,
                    ) {
                        let g = c.gate_count();
                        if g < bg.load(Ordering::Relaxed) {
                            let mut guard = bc.lock().unwrap();
                            if g < bg.load(Ordering::Relaxed) {
                                bg.store(g, Ordering::Relaxed);
                                *guard = Some(c);
                            }
                        }
                    }
                }
            }));
        }
        for h in hs { h.join().unwrap(); }
    });
    let best_circ = best_c.lock().unwrap().take().context("no valid SLP found for CoB")?;
    let (slp_text, adds, shifts_cnt, uneg, _) = best_circ.prune_and_format(false);
    verify_circuit_exact_q(&best_circ, &work_mat, false)?;
    Ok((slp_text, adds + shifts_cnt, uneg))
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_cob_exact_zt(
    scheme: &Path,
    p_mode: &str,
    peel_p: bool,
    trials: usize,
    bp_trials: usize,
    threads: usize,
    seed: u64,
    out_prefix: Option<&Path>,
) -> Result<()> {
    let (rank, raw_legs) = parse_zt_scheme_4x4(scheme)?;
    verify_brent_4x4_int(&raw_legs[0], &raw_legs[1], &raw_legs[2])?;
    let uniq_cnts: [usize; 3] = [
        canonicalize_rows_zt(&raw_legs[0]).0.len(),
        canonicalize_rows_zt(&raw_legs[1]).0.len(),
        canonicalize_rows_zt(&raw_legs[2]).0.len(),
    ];
    let tri_cnts: [usize; 3] = [
        find_zt_triangles(&canonicalize_rows_zt(&raw_legs[0]).0).len(),
        find_zt_triangles(&canonicalize_rows_zt(&raw_legs[1]).0).len(),
        find_zt_triangles(&canonicalize_rows_zt(&raw_legs[2]).0).len(),
    ];
    let p_idx: usize = match p_mode {
        "auto" => (0..3).min_by_key(|&i| (uniq_cnts[i], tri_cnts[i])).unwrap(),
        "0" => 0,
        "1" => 1,
        "2" => 2,
        other => bail!("invalid --p-mode {other}, expected auto|0|1|2"),
    };
    // Exact cyclic symmetry preserving non-commutative 4x4 Brent tensor:
    // p_idx=2: (A, B, C)
    // p_idx=0: (B, C^T, A^T)
    // p_idx=1: (C^T, A, B^T)
    let (l_mat, r_mat, p_mat) = match p_idx {
        2 => (raw_legs[0].clone(), raw_legs[1].clone(), raw_legs[2].clone()),
        0 => (raw_legs[1].clone(), transpose_4x4_rows(&raw_legs[2]), transpose_4x4_rows(&raw_legs[0])),
        1 => (transpose_4x4_rows(&raw_legs[2]), raw_legs[0].clone(), transpose_4x4_rows(&raw_legs[1])),
        _ => unreachable!(),
    };
    verify_brent_4x4_int(&l_mat, &r_mat, &p_mat)?;

    let (l_keys, l_rk, mut l_rs) = canonicalize_rows_zt(&l_mat);
    let (r_keys, r_rk, mut r_rs) = canonicalize_rows_zt(&r_mat);
    let (p_keys, p_rk, p_rs_orig) = canonicalize_rows_zt(&p_mat);
    let l_tris = find_zt_triangles(&l_keys);
    let r_tris = find_zt_triangles(&r_keys);
    let p_tris = find_zt_triangles(&p_keys);

    let (l_base, l_steps) = peel_zt_best(&l_keys, &l_tris, trials, seed.wrapping_add(11));
    let (r_base, r_steps) = peel_zt_best(&r_keys, &r_tris, trials, seed.wrapping_add(23));
    let (p_base, p_steps) = if peel_p {
        peel_zt_best(&p_keys, &p_tris, trials, seed.wrapping_add(37))
    } else {
        ((0..p_keys.len()).collect(), Vec::new())
    };

    let mut p_rs = p_rs_orig;
    let (alt_l, cob_l, slp_alt_l) = build_input_alt_zt(rank, &l_keys, &l_rk, &mut l_rs, &mut p_rs, &l_base, &l_steps);
    let (alt_r, cob_r, slp_alt_r) = build_input_alt_zt(rank, &r_keys, &r_rk, &mut r_rs, &mut p_rs, &r_base, &r_steps);
    let (alt_p, cob_p, slp_alt_p) = build_output_alt_zt_tellegen(rank, &p_keys, &p_rk, &p_rs, &p_base, &p_steps);

    let (dl, dr, dp) = (l_base.len(), r_base.len(), p_base.len());
    // Independent exact integer verification of ALT SLPs + factorizations + Brent equations!
    let (eval_al, ql, sh_l, un_l) = eval_slp_strict_int(&slp_alt_l, rank, dl)?;
    let (eval_ar, qr, sh_r, un_r) = eval_slp_strict_int(&slp_alt_r, rank, dr)?;
    let (eval_ap, qp, sh_p, un_p) = eval_slp_strict_int(&slp_alt_p, dp, rank)?;
    if eval_al != alt_l || eval_ar != alt_r || eval_ap != alt_p {
        bail!("ALT SLP exact integer evaluation mismatch");
    }
    if sh_l != 0 || sh_r != 0 || sh_p != 0 || un_l != 0 || un_r != 0 || un_p != 0 {
        bail!("unexpected shift/unary negation in ALT SLPs");
    }
    let rec_l = mat_mul_i64(&alt_l, &cob_l);
    let rec_r = mat_mul_i64(&alt_r, &cob_r);
    let rec_p_t = mat_mul_i64(&cob_p, &alt_p);
    let mut rec_p = vec![vec![0i64; 16]; rank];
    for t in 0..rank {
        for r in 0..16 {
            rec_p[t][r] = rec_p_t[r][t];
        }
    }
    verify_brent_4x4_int(&rec_l, &rec_r, &rec_p)?;

    let core = ql + qr + qp;
    let c_num = (rank - dl) * (rank - dr) * (rank - dp)
        + ql * (rank - dr) * (rank - dp)
        + qr * (rank - dl) * (rank - dp)
        + qp * (rank - dl) * (rank - dr);
    let c_den = (rank - dl) * (rank - dr) * (rank - dp);
    let g_c = gcd_i64(c_num as i64, c_den as i64) as usize;
    let c_exact = format!("{}/{}", c_num / g_c, c_den / g_c);
    let c_val = c_num as f64 / c_den as f64;

    println!(
        "COB-EXACT-ZT VERIFIED {}: rank={rank} p_mode={p_idx} peel_p={peel_p} uniq=({},{},{}) d=({dl},{dr},{dp}) CORE={core} ({ql}+{qr}+{qp}) C={c_exact} ({c_val:.6}) shifts=0 uneg=0",
        scheme.display(), l_keys.len(), r_keys.len(), p_keys.len()
    );

    let alt_l_sms = mat_i64_to_sms(&alt_l);
    let alt_r_sms = mat_i64_to_sms(&alt_r);
    let alt_p_sms = mat_i64_to_sms(&alt_p);
    let cob_l_sms = mat_i64_to_sms(&cob_l);
    let cob_r_sms = mat_i64_to_sms(&cob_r);
    let cob_p_sms = mat_i64_to_sms(&cob_p);

    let (slp_cl, cl_ops, cl_uneg) = opt_cob_mat_q(&cob_l_sms, false, bp_trials, threads, seed.wrapping_add(101))?;
    let (slp_cr, cr_ops, cr_uneg) = opt_cob_mat_q(&cob_r_sms, false, bp_trials, threads, seed.wrapping_add(202))?;
    // For CoB_P (16 x d_P), optimize direct and report (also compare transpose + Tellegen overhead d_P - 16).
    let (slp_cp_dir, cp_dir, cp_uneg) = opt_cob_mat_q(&cob_p_sms, false, bp_trials, threads, seed.wrapping_add(303))?;
    let (slp_cp_tr, cp_tr_ops, _) = opt_cob_mat_q(&cob_p_sms, true, bp_trials, threads, seed.wrapping_add(404))?;
    let cp_tellegen = cp_tr_ops + (dp - 16);
    let (cp_best, cp_method) = if cp_dir <= cp_tellegen { (cp_dir, "direct") } else { (cp_tellegen, "tellegen") };
    let cob_tot = cl_ops + cr_ops + cp_best;
    let one_shot = core + cob_tot;
    println!(
        "  CoB SLPs: L={cl_ops} (uneg={cl_uneg}), R={cr_ops} (uneg={cr_uneg}), P={cp_best} ({cp_method}: direct={cp_dir} uneg={cp_uneg}, tellegen={cp_tellegen}={cp_tr_ops}+{}); COB={cob_tot} ONE_SHOT_N4={one_shot}",
        dp - 16
    );
    // Print exact F_total(4^k) table vs Karstadt-Schwartz^2 and PLinOpt 49_156.
    println!("  k    n       F_total      F_KS2      vs_KS2     F_PL156    vs_PL156");
    let mut r_pow = 1f64;
    let mut dl_pow = 1f64;
    let mut dr_pow = 1f64;
    let mut dp_pow = 1f64;
    let mut s_pow = 1f64;
    for k in 1..=10usize {
        r_pow *= rank as f64;
        dl_pow *= dl as f64;
        dr_pow *= dr as f64;
        dp_pow *= dp as f64;
        s_pow *= 16.0;
        let f_core = 1.0 * r_pow
            + (ql as f64 / (rank - dl) as f64) * (r_pow - dl_pow)
            + (qr as f64 / (rank - dr) as f64) * (r_pow - dr_pow)
            + (qp as f64 / (rank - dp) as f64) * (r_pow - dp_pow);
        let f_cob = (cl_ops as f64 / (dl - 16) as f64) * (dl_pow - s_pow)
            + (cr_ops as f64 / (dr - 16) as f64) * (dr_pow - s_pow)
            + (cp_best as f64 / (dp - 16) as f64) * (dp_pow - s_pow);
        let f_tot = f_core + f_cob;
        let f_ks2 = 5.0 * r_pow - 4.0 * s_pow + 6.0 * (k as f64) * s_pow;
        let f_pl = (63.0 / 11.0) * r_pow - (52.0 / 11.0) * s_pow;
        println!(
            "  {k:<2} {:>8} {:>10.0} {:>10.0} {:>+8.2}% {:>10.0} {:>+8.2}%",
            4u64.pow(k as u32), f_tot, f_ks2, 100.0 * (f_tot / f_ks2 - 1.0), f_pl, 100.0 * (f_tot / f_pl - 1.0)
        );
    }

    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        write_atomic_sms(&alt_l_sms, Path::new(&format!("{base}-ALT_L.sms")))?;
        write_atomic_sms(&alt_r_sms, Path::new(&format!("{base}-ALT_R.sms")))?;
        write_atomic_sms(&alt_p_sms, Path::new(&format!("{base}-ALT_P.sms")))?;
        write_atomic_sms(&cob_l_sms, Path::new(&format!("{base}-CoB_L.sms")))?;
        write_atomic_sms(&cob_r_sms, Path::new(&format!("{base}-CoB_R.sms")))?;
        write_atomic_sms(&cob_p_sms, Path::new(&format!("{base}-CoB_P.sms")))?;
        write_atomic_text(Path::new(&format!("{base}-ALT_L.slp")), &slp_alt_l)?;
        write_atomic_text(Path::new(&format!("{base}-ALT_R.slp")), &slp_alt_r)?;
        write_atomic_text(Path::new(&format!("{base}-ALT_P.slp")), &slp_alt_p)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_L.slp")), &slp_cl)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_R.slp")), &slp_cr)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_P.slp")), &slp_cp_dir)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_PT.slp")), &slp_cp_tr)?;
        let summary = serde_json::json!({
            "scheme": scheme.file_name().and_then(|s| s.to_str()).unwrap_or(""),
            "rank": rank,
            "ring": "Z",
            "p_mode": p_idx,
            "peel_p": peel_p,
            "uniq": [l_keys.len(), r_keys.len(), p_keys.len()],
            "tri": [l_tris.len(), r_tris.len(), p_tris.len()],
            "d": [dl, dr, dp],
            "core_ops": core,
            "core_split": [ql, qr, qp],
            "shifts": 0,
            "unary_neg_alt": 0,
            "c_exact": c_exact,
            "c": c_val,
            "cob_ops": cob_tot,
            "cob_split": [cl_ops, cr_ops, cp_best],
            "cob_p_method": cp_method,
            "cob_p_direct": cp_dir,
            "cob_p_tellegen": cp_tellegen,
            "cob_p_transpose_ops": cp_tr_ops,
            "one_shot_n4": one_shot,
            "verified": "cob-exact-zt (exact i64 Brent + ALT SLP eval + BigRat CoB SLP eval)"
        });
        write_atomic_text(Path::new(&format!("{base}-summary.json")), &(serde_json::to_string_pretty(&summary)? + "\n"))?;
    }
    Ok(())
}

// ============================================================================
// Ambient-16D exact diff-frequency BP (zero kernel freezing for d > k)
// ============================================================================

type Vec16 = [i64; 32];

#[inline]
fn sign_norm16(v: Vec16) -> Option<(Vec16, i8)> {
    let mut sgn = 0i8;
    for &x in &v {
        if x != 0 {
            sgn = if x > 0 { 1 } else { -1 };
            break;
        }
    }
    if sgn == 0 {
        return None;
    }
    if sgn > 0 {
        Some((v, 1))
    } else {
        let mut out = [0i64; 32];
        for c in 0..32 {
            out[c] = -v[c];
        }
        Some((out, -1))
    }
}

#[inline]
fn add16(a: &Vec16, b: &Vec16) -> Vec16 {
    let mut o = [0i64; 32];
    for c in 0..32 { o[c] = a[c] + b[c]; }
    o
}

#[inline]
fn sub16(a: &Vec16, b: &Vec16) -> Vec16 {
    let mut o = [0i64; 32];
    for c in 0..32 { o[c] = a[c] - b[c]; }
    o
}

#[inline]
fn l1_16(a: &Vec16) -> i64 {
    a.iter().map(|x| x.abs()).sum()
}

fn to_vec16(row: &[i64]) -> Vec16 {
    let mut out = [0i64; 32];
    for (c, &v) in row.iter().take(32).enumerate() {
        out[c] = v;
    }
    out
}

/// Fast ambient-16D signed Boyar-Peralta solver with exact dist=1 closure and
/// dist=2 diff-frequency scoring. NEVER freezes ker(CoB^T).
fn solve_once_ambient_16d(
    cob_rows: &[Vec16],
    targets: &[Vec16],
    rng: &mut StdRng,
    top_k: usize,
    allow_subopt: bool,
    cutoff: usize,
) -> Option<QCircuit> {
    let d = cob_rows.len();
    let m = targets.len();
    let mut vecs: Vec<Vec16> = Vec::with_capacity(d + cutoff.min(128));
    let mut vec_sign: Vec<i8> = Vec::with_capacity(d + cutoff.min(128));
    let mut vset: HashMap<Vec16, usize> = HashMap::with_capacity(d + 64);
    for (j, &r) in cob_rows.iter().enumerate() {
        if let Some((nv, sgn)) = sign_norm16(r) {
            if !vset.contains_key(&nv) {
                vset.insert(nv, j);
            }
            vecs.push(nv);
            vec_sign.push(sgn);
        } else {
            vecs.push([0i64; 32]);
            vec_sign.push(1);
        }
    }

    let mut outputs: Vec<(usize, i8)> = vec![(0, 1); m];
    let mut unsolved: HashMap<Vec16, Vec<(usize, i8)>> = HashMap::with_capacity(m);
    for (r, &t) in targets.iter().enumerate() {
        let Some((nt, tsgn)) = sign_norm16(t) else {
            return None;
        };
        if let Some(&idx) = vset.get(&nt) {
            outputs[r] = (idx, tsgn * vec_sign[idx]);
        } else {
            unsolved.entry(nt).or_default().push((r, tsgn));
        }
    }

    let mut pair_map: HashMap<Vec16, (usize, usize, i8)> = HashMap::with_capacity((d + 32) * (d + 32));
    for i in 0..vecs.len() {
        if vecs[i] == [0i64; 32] { continue; }
        for j in 0..i {
            if vecs[j] == [0i64; 32] { continue; }
            if let Some((sp, _)) = sign_norm16(add16(&vecs[i], &vecs[j])) {
                if !vset.contains_key(&sp) {
                    pair_map.entry(sp).or_insert((i, j, 1));
                }
            }
            if let Some((sm, _)) = sign_norm16(sub16(&vecs[i], &vecs[j])) {
                if !vset.contains_key(&sm) {
                    pair_map.entry(sm).or_insert((i, j, -1));
                }
            }
        }
    }

    let mut gates: Vec<Gate> = Vec::with_capacity(cutoff.min(64));
    let mut d1_buf: Vec<Vec16> = Vec::with_capacity(32);
    let mut hits: HashMap<Vec16, usize> = HashMap::with_capacity(256);

    let emit_wire = |nv: Vec16,
                     a: usize,
                     b: usize,
                     sgn: i8,
                     vecs: &mut Vec<Vec16>,
                     vec_sign: &mut Vec<i8>,
                     vset: &mut HashMap<Vec16, usize>,
                     gates: &mut Vec<Gate>,
                     pair_map: &mut HashMap<Vec16, (usize, usize, i8)>,
                     unsolved: &mut HashMap<Vec16, Vec<(usize, i8)>>,
                     outputs: &mut [(usize, i8)]| {
        let idx = vecs.len();
        let raw = if sgn >= 0 { add16(&vecs[a], &vecs[b]) } else { sub16(&vecs[a], &vecs[b]) };
        let (_, rsgn) = sign_norm16(raw).unwrap();
        let ca = rsgn * vec_sign[a];
        let cb = rsgn * sgn * vec_sign[b];
        let (ga, gb, gsign, wsgn) = match (ca, cb) {
            (1, 1) => (a, b, 1i8, 1i8),
            (1, -1) => (a, b, -1i8, 1i8),
            (-1, 1) => (b, a, -1i8, 1i8),
            (-1, -1) => (a, b, 1i8, -1i8),
            _ => unreachable!(),
        };
        gates.push(Gate { a: ga, b: gb, sign: gsign });
        vecs.push(nv);
        vec_sign.push(wsgn);
        vset.insert(nv, idx);
        pair_map.remove(&nv);
        if let Some(tgts) = unsolved.remove(&nv) {
            for (r, tsgn) in tgts {
                outputs[r] = (idx, tsgn * wsgn);
            }
        }
        let vn = vecs[idx];
        for j in 0..idx {
            if vecs[j] == [0i64; 32] { continue; }
            if let Some((sp, _)) = sign_norm16(add16(&vn, &vecs[j])) {
                if !vset.contains_key(&sp) {
                    pair_map.entry(sp).or_insert((idx, j, 1));
                }
            }
            if let Some((sm, _)) = sign_norm16(sub16(&vn, &vecs[j])) {
                if !vset.contains_key(&sm) {
                    pair_map.entry(sm).or_insert((idx, j, -1));
                }
            }
        }
    };

    while !unsolved.is_empty() {
        if gates.len() >= cutoff {
            return None;
        }
        d1_buf.clear();
        for &tv in unsolved.keys() {
            if pair_map.contains_key(&tv) {
                d1_buf.push(tv);
            }
        }
        if !d1_buf.is_empty() {
            let pick = if d1_buf.len() == 1 { d1_buf[0] } else { d1_buf[rng.gen_range(0..d1_buf.len())] };
            let (a, b, sgn) = pair_map[&pick];
            emit_wire(pick, a, b, sgn, &mut vecs, &mut vec_sign, &mut vset, &mut gates, &mut pair_map, &mut unsolved, &mut outputs);
            continue;
        }

        hits.clear();
        for &tv in unsolved.keys() {
            for vj in &vecs {
                if *vj == [0i64; 32] { continue; }
                if let Some((dp, _)) = sign_norm16(add16(&tv, vj)) {
                    if pair_map.contains_key(&dp) {
                        *hits.entry(dp).or_insert(0) += 1;
                    }
                }
                if let Some((dm, _)) = sign_norm16(sub16(&tv, vj)) {
                    if pair_map.contains_key(&dm) {
                        *hits.entry(dm).or_insert(0) += 1;
                    }
                }
            }
        }
        if !hits.is_empty() {
            let mut scored: Vec<(usize, Vec16)> = hits.iter().map(|(&k, &sc)| (sc, k)).collect();
            scored.sort_unstable_by(|x, y| y.0.cmp(&x.0));
            let best_sc = scored[0].0;
            let min_sc = if allow_subopt { best_sc.saturating_sub(1).max(1) } else { best_sc };
            let mut end = 0usize;
            while end < scored.len() && end < top_k.max(1) && scored[end].0 >= min_sc {
                end += 1;
            }
            let chosen = if end <= 1 { scored[0].1 } else { scored[rng.gen_range(0..end)].1 };
            let (a, b, sgn) = pair_map[&chosen];
            emit_wire(chosen, a, b, sgn, &mut vecs, &mut vec_sign, &mut vset, &mut gates, &mut pair_map, &mut unsolved, &mut outputs);
            continue;
        }

        let (&best_tv, _) = unsolved.iter().min_by_key(|(v, _)| l1_16(v))?;
        let best_l1 = l1_16(&best_tv);
        let mut cands3: Vec<(i64, Vec16)> = Vec::new();
        for &pk in pair_map.keys() {
            if l1_16(&pk) > best_l1 + 6 { continue; }
            let d1v = l1_16(&sub16(&best_tv, &pk)).min(l1_16(&add16(&best_tv, &pk)));
            if d1v < best_l1 {
                cands3.push((d1v, pk));
            }
        }
        if cands3.is_empty() {
            return None;
        }
        cands3.sort_unstable_by_key(|x| x.0);
        let lim = top_k.max(1).min(cands3.len());
        let chosen = if lim == 1 { cands3[0].1 } else { cands3[rng.gen_range(0..lim)].1 };
        let (a, b, sgn) = pair_map[&chosen];
        emit_wire(chosen, a, b, sgn, &mut vecs, &mut vec_sign, &mut vset, &mut gates, &mut pair_map, &mut unsolved, &mut outputs);
    }

    Some(QCircuit {
        n_in: d,
        gates,
        outputs,
        out_shifts: vec![0i32; m],
    })
}

/// Replay a QCircuit on CoB basis rows e_0..e_{d-1} to recover the exact integer ALT matrix.
fn circuit_to_alt_sms(circ: &QCircuit, m_rows: usize, d: usize) -> SmsMatrix {
    let mut basis: Vec<Vec<i64>> = Vec::with_capacity(d + circ.gates.len());
    for j in 0..d {
        let mut e = vec![0i64; d];
        e[j] = 1;
        basis.push(e);
    }
    for g in &circ.gates {
        let mut v = vec![0i64; d];
        for c in 0..d {
            v[c] = if g.sign >= 0 { basis[g.a][c] + basis[g.b][c] } else { basis[g.a][c] - basis[g.b][c] };
        }
        basis.push(v);
    }
    let mut data = vec![BigRat::zero(); m_rows * d];
    for (r, &(sig, sgn)) in circ.outputs.iter().enumerate() {
        for c in 0..d {
            let val = basis[sig][c] * (sgn as i64);
            if val != 0 {
                data[r * d + c] = BigRat::from_i64(val);
            }
        }
    }
    SmsMatrix { rows: m_rows, cols: d, kind: 'Q', data }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_cob_ambient_q(
    matrix_path: &Path,
    transpose: bool,
    cob_init_path: Option<&Path>,
    fixed_cob: bool,
    d: usize,
    eval_only: bool,
    trials: usize,
    time_budget_s: u64,
    threads: usize,
    seed: u64,
    visualis_spool: Option<&Path>,
    no_telemetry: bool,
    experiment_id: Option<&str>,
    title_override: Option<&str>,
    session_title_override: Option<&str>,
    session_id_override: Option<&str>,
    group_title_override: Option<&str>,
    tensor_override: Option<&str>,
    target_override: Option<usize>,
    out_prefix: Option<&Path>,
) -> Result<()> {
    use serde_json::json;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let raw = SmsMatrix::from_file(matrix_path)?;
    let mat = if transpose { raw.transpose() } else { raw };
    let (m_int, scale_exp) = rat_matrix_to_dyadic_scaled(&mat)?;
    let m_rows = mat.rows;
    let k = mat.cols;
    if k > 32 {
        bail!("cob-ambient-q supports cols <= 32, got {k}");
    }
    if d < k || d >= m_rows {
        bail!("require {k} <= d < {m_rows}, got d={d}");
    }
    let scale_rat = BigRat::from_i64(1i64 << scale_exp);
    let m_v16: Vec<Vec16> = m_int.iter().map(|r| to_vec16(r)).collect();

    let cob_init: Option<Vec<Vec16>> = if let Some(cp) = cob_init_path {
        let cm = SmsMatrix::from_file(cp)?;
        if cm.rows != d || cm.cols != k {
            bail!("cob_init dims {}x{} != {d}x{k}", cm.rows, cm.cols);
        }
        let mut rows = Vec::with_capacity(d);
        for r in 0..d {
            let mut v = [0i64; 32];
            for c in 0..k {
                let sv = cm.data[r * k + c].mul(&scale_rat);
                v[c] = sv.to_i64().context("cob_init entry not integer at matrix scale")?;
            }
            rows.push(v);
        }
        Some(rows)
    } else {
        None
    };

    if fixed_cob && cob_init.is_none() {
        bail!("--fixed-cob requires --cob-init");
    }
    let rem_dim = m_rows - d;
    if eval_only {
        let ci = cob_init.as_ref().context("--eval-only requires --cob-init")?;
        let t0 = Instant::now();
        let best_q = AtomicUsize::new(usize::MAX);
        let best_circ: std::sync::Mutex<Option<QCircuit>> = std::sync::Mutex::new(None);
        let nt = threads.max(1).min(trials.max(1));
        let per = (trials.max(1) + nt - 1) / nt;
        thread::scope(|s| {
            let mut hs = Vec::new();
            for tid in 0..nt {
                let bq = &best_q;
                let bc = &best_circ;
                let ci_ref = ci;
                let m_ref = &m_v16;
                hs.push(s.spawn(move || {
                    let mut rng = StdRng::seed_from_u64(seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul(tid as u64 + 1));
                    for t in 0..per {
                        let cur = bq.load(Ordering::Relaxed);
                        let topk = [1, 2, 3, 5, 8, 12][t % 6];
                        if let Some(c) = solve_once_ambient_16d(ci_ref, m_ref, &mut rng, topk, (t & 1) == 0, cur) {
                            let q = c.gates.len();
                            if q < bq.load(Ordering::Relaxed) {
                                let mut g = bc.lock().unwrap();
                                if q < bq.load(Ordering::Relaxed) {
                                    bq.store(q, Ordering::Relaxed);
                                    *g = Some(c);
                                }
                            }
                        }
                    }
                }));
            }
            for h in hs { h.join().unwrap(); }
        });
        let circ = best_circ.into_inner().unwrap().context("ambient-16D failed to synthesize a circuit")?;
        let alt_sms = circuit_to_alt_sms(&circ, m_rows, d);
        let mut cob_data = vec![BigRat::zero(); d * k];
        for i in 0..d {
            for j in 0..k {
                if ci[i][j] != 0 {
                    cob_data[i * k + j] = BigRat::from_i64(ci[i][j]).div(&scale_rat);
                }
            }
        }
        let cob_sms = SmsMatrix { rows: d, cols: k, kind: 'Q', data: cob_data };
        verify_alt_cob_exact_q(&alt_sms, &cob_sms, &mat)?;
        verify_circuit_exact_q(&circ, &alt_sms, true)?;
        let (slp_text, adds, shifts, _, _) = circ.prune_and_format(true);
        let q_tot = adds + shifts;
        let canon = (0..m_rows).filter(|&r| (0..d).filter(|&c| !alt_sms.data[r * d + c].is_zero()).count() == 1).count();
        println!(
            "COB-AMBIENT-Q EVAL VERIFIED {}: d={d} q={q_tot} (adds={adds} shifts={shifts} canon={canon}) C_leg={:.6} ({q_tot}/{rem_dim}) trials={trials} t={:.2}s",
            matrix_path.display(), q_tot as f64 / rem_dim as f64, t0.elapsed().as_secs_f64()
        );
        if let Some(op) = out_prefix {
            let base = op.to_string_lossy();
            write_atomic_sms(&alt_sms, Path::new(&format!("{base}-d{d}ALT.sms")))?;
            write_atomic_sms(&cob_sms, Path::new(&format!("{base}-d{d}CoB.sms")))?;
            write_atomic_text(Path::new(&format!("{base}-d{d}ALT.slp")), &slp_text)?;
            let summary = json!({
                "rank": m_rows, "d": d, "rem_dim": rem_dim,
                "q_total": q_tot, "adds": adds, "shifts": shifts, "canon": canon,
                "c_leg_exact": format!("{q_tot}/{rem_dim}"),
                "c_leg": q_tot as f64 / rem_dim as f64,
                "trials": trials, "elapsed_s": t0.elapsed().as_secs_f64(),
                "mode": "ambient-16d-eval"
            });
            write_atomic_text(Path::new(&format!("{base}-d{d}-best.json")), &(serde_json::to_string_pretty(&summary)? + "\n"))?;
        }
        return Ok(());
    }

    let mut h_map: HashMap<Vec16, usize> = HashMap::new();
    for i in 0..m_rows {
        for j in (i + 1)..m_rows {
            if let Some((sp, _)) = sign_norm16(add16(&m_v16[i], &m_v16[j])) {
                *h_map.entry(sp).or_insert(0) += 1;
            }
            if let Some((sm, _)) = sign_norm16(sub16(&m_v16[i], &m_v16[j])) {
                *h_map.entry(sm).or_insert(0) += 1;
            }
        }
    }
    let mut h_sorted: Vec<(Vec16, usize)> = h_map.into_iter().filter(|(_, c)| *c >= 2).collect();
    h_sorted.sort_unstable_by_key(|(v, c)| (std::cmp::Reverse(*c), l1_16(v)));
    let h4_count = h_sorted.iter().filter(|(_, c)| *c >= 4).count();
    let mut pool: Vec<Vec16> = Vec::with_capacity(m_rows + h_sorted.len());
    for &r in &m_v16 {
        if let Some((nv, _)) = sign_norm16(r) {
            if !pool.contains(&nv) {
                pool.push(nv);
            }
        }
    }
    let m_pool = pool.len();
    for (hv, _) in &h_sorted {
        if !pool.contains(hv) {
            pool.push(*hv);
        }
    }

    println!(
        "COB-AMBIENT-Q start {} ({m_rows}x{k}) d={d} (R-d={rem_dim}) pool={} (M={m_pool}, H={}, H4={h4_count}) threads={threads} budget={time_budget_s}s",
        matrix_path.display(), pool.len(), h_sorted.len()
    );

    let spool_opt = if no_telemetry {
        None
    } else if let Some(sp) = visualis_spool {
        Some(sp.to_path_buf())
    } else {
        crate::telemetry::configured_spool()?
    };
    let ring_label = if scale_exp == 0 { "Z" } else { "Z[1/2]" };
    let default_tensor = format!("{m_rows}x{k}");
    let tensor_label = tensor_override.unwrap_or(&default_tensor);
    let target_q = target_override.unwrap_or(rem_dim);
    let policy_label = if fixed_cob { "ambient-bp-fixed" } else { "ambient-bp-cob" };
    let publisher: Option<crate::telemetry::Publisher> = if let Some(ref spool) = spool_opt {
        let eid = experiment_id
            .map(str::to_string)
            .or_else(|| std::env::var("A2_RUN_ID").ok().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| format!("cob-ambient-q-d{d}-{}", crate::telemetry::id()));
        let fname = matrix_path.file_name().and_then(|s| s.to_str()).unwrap_or("M");
        let default_title = format!("{m_rows}x{k} {ring_label} CoB (d={d}, {fname})");
        let title = title_override.unwrap_or(&default_title);
        let sess_title = session_title_override.unwrap_or(title);
        let (gid, default_gtitle) = if scale_exp == 0 {
            ("cob-z", "Z CoB Polish")
        } else {
            ("cob-q", "Z[1/2] CoB")
        };
        let gtitle = group_title_override.unwrap_or(default_gtitle);
        let def = cob_q_definition(&eid, title, session_id_override, sess_title, gid, gtitle, d, m_rows, rem_dim, &matrix_path.display().to_string(), true);
        let p = crate::telemetry::Publisher::open_definition(spool, def)?;
        if let Ok(run_id) = std::env::var("A2_RUN_ID") {
            if !run_id.trim().is_empty() {
                let _ = write_atomic_text(Path::new(".a2/mv-experiment"), &format!("{} {eid}\n", run_id.trim()));
            }
        }
        Some(p)
    } else {
        None
    };

    let start_q = AtomicUsize::new(usize::MAX);
    let best_q = AtomicUsize::new(usize::MAX);
    let best_canon = AtomicUsize::new(0);
    let total_eval = AtomicUsize::new(0);
    let stop_flag = AtomicBool::new(false);
    let save_lock = std::sync::Mutex::new(());
    let start = Instant::now();
    let deadline = start + Duration::from_secs(time_budget_s.max(1));
    let stop_path = out_prefix.and_then(|op| op.parent()).and_then(|dir| dir.parent()).map(|s| s.join(".a2/stop"));
    let last_mv_ns = std::sync::atomic::AtomicU64::new(0);

    if let Some(ref ci) = cob_init {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut init_best: Option<QCircuit> = None;
        for t in 0..64 {
            let cur = best_q.load(Ordering::Relaxed);
            if let Some(c) = solve_once_ambient_16d(ci, &m_v16, &mut rng, [1, 2, 3, 5, 8][t % 5], (t & 1) == 0, cur) {
                let q = c.gates.len();
                if q < cur {
                    best_q.store(q, Ordering::Relaxed);
                    init_best = Some(c);
                }
            }
        }
        if let Some(c) = init_best {
            let alt_sms = circuit_to_alt_sms(&c, m_rows, d);
            let mut cob_data = vec![BigRat::zero(); d * k];
            for i in 0..d {
                for j in 0..k {
                    if ci[i][j] != 0 {
                        cob_data[i * k + j] = BigRat::from_i64(ci[i][j]).div(&scale_rat);
                    }
                }
            }
            let cob_sms = SmsMatrix { rows: d, cols: k, kind: 'Q', data: cob_data };
            verify_alt_cob_exact_q(&alt_sms, &cob_sms, &mat).context("ambient cob_init ALT*CoB==M failed")?;
            verify_circuit_exact_q(&c, &alt_sms, true).context("ambient cob_init SLP failed")?;
            let (slp_text, adds, shifts, _, _) = c.prune_and_format(true);
            let q_tot = adds + shifts;
            let _ = start_q.compare_exchange(usize::MAX, q_tot, Ordering::Relaxed, Ordering::Relaxed);
            best_q.store(q_tot, Ordering::Relaxed);
            let canon = (0..m_rows).filter(|&r| (0..d).filter(|&cc| !alt_sms.data[r * d + cc].is_zero()).count() == 1).count();
            best_canon.store(canon, Ordering::Relaxed);
            println!(
                "COB-AMBIENT-Q init VERIFIED: d={d} q={q_tot} (adds={adds} shifts={shifts} canon={canon}) C_leg={:.6} ({q_tot}/{rem_dim})",
                q_tot as f64 / rem_dim as f64
            );
            emit_cob_q_telemetry(&publisher, "running", start.elapsed().as_secs_f64(), rem_dim, start_q.load(Ordering::Relaxed), q_tot, target_q, ring_label, tensor_label, policy_label, canon, 0);
            if let Some(op) = out_prefix {
                let base = op.to_string_lossy();
                let _ = write_atomic_sms(&alt_sms, Path::new(&format!("{base}-d{d}ALT.sms")));
                let _ = write_atomic_sms(&cob_sms, Path::new(&format!("{base}-d{d}CoB.sms")));
                let _ = write_atomic_text(Path::new(&format!("{base}-d{d}ALT.slp")), &slp_text);
            }
        }
    }

    let nt = threads.max(1);
    thread::scope(|s| {
        let mut hs = Vec::new();
        for tid in 0..nt {
            let m_ref = &m_v16;
            let mat_ref = &mat;
            let pool_ref = &pool;
            let ci_ref = &cob_init;
            let sq_ref = &start_q;
            let bq_ref = &best_q;
            let bc_ref = &best_canon;
            let te_ref = &total_eval;
            let stop_ref = &stop_flag;
            let lock_ref = &save_lock;
            let sp_ref = &stop_path;
            let sr_ref = &scale_rat;
            let pub_ref = &publisher;
            let lmv_ref = &last_mv_ns;
            hs.push(s.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul(tid as u64 + 1));
                let mut cur_cob: Vec<Vec16> = if let Some(ci) = ci_ref {
                    ci.clone()
                } else {
                    let mut idxs: Vec<usize> = (0..m_pool).collect();
                    for i in (1..idxs.len()).rev() {
                        let j = rng.gen_range(0..=i);
                        idxs.swap(i, j);
                    }
                    idxs.into_iter().take(d).map(|i| pool_ref[i]).collect()
                };
                let mut local_eval = 0usize;
                let mut local_best_q = bq_ref.load(Ordering::Relaxed);
                while !stop_ref.load(Ordering::Relaxed) {
                    if (local_eval & 0xf) == 0 {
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
                            let now_ms = start.elapsed().as_millis() as u64;
                            let prev_ms = lmv_ref.load(Ordering::Relaxed);
                            if now_ms.saturating_sub(prev_ms) >= 30_000 {
                                lmv_ref.store(now_ms, Ordering::Relaxed);
                                emit_cob_q_telemetry(
                                    pub_ref, "running", start.elapsed().as_secs_f64(), rem_dim,
                                    sq_ref.load(Ordering::Relaxed), bq_ref.load(Ordering::Relaxed),
                                    target_q, ring_label, tensor_label, policy_label,
                                    bc_ref.load(Ordering::Relaxed), te_ref.load(Ordering::Relaxed),
                                );
                            }
                        }
                    }
                    let cand = if fixed_cob {
                        ci_ref.as_ref().unwrap().clone()
                    } else if (local_eval & 0x1ff) == 0 {
                        if let Some(ci) = ci_ref {
                            if rng.gen_bool(0.5) {
                                let mut c = ci.clone();
                                let pos = rng.gen_range(0..d);
                                let ni = rng.gen_range(0..pool_ref.len());
                                c[pos] = pool_ref[ni];
                                c
                            } else {
                                let mut idxs: Vec<usize> = (0..m_pool).collect();
                                for i in (1..idxs.len()).rev() {
                                    let j = rng.gen_range(0..=i);
                                    idxs.swap(i, j);
                                }
                                idxs.into_iter().take(d).map(|i| pool_ref[i]).collect()
                            }
                        } else {
                            let mut idxs: Vec<usize> = (0..m_pool).collect();
                            for i in (1..idxs.len()).rev() {
                                let j = rng.gen_range(0..=i);
                                idxs.swap(i, j);
                            }
                            idxs.into_iter().take(d).map(|i| pool_ref[i]).collect()
                        }
                    } else {
                        let mut c = cur_cob.clone();
                        let swaps = rng.gen_range(1..=2);
                        for _ in 0..swaps {
                            let pos = rng.gen_range(0..d);
                            let pick_h = rng.gen_bool(0.35) && pool_ref.len() > m_pool;
                            let ni = if pick_h {
                                let h_len = pool_ref.len() - m_pool;
                                let lim = if rng.gen_bool(0.7) && h4_count > 0 { h4_count.min(h_len) } else { h_len };
                                m_pool + rng.gen_range(0..lim)
                            } else {
                                rng.gen_range(0..m_pool)
                            };
                            c[pos] = pool_ref[ni];
                        }
                        c
                    };
                    local_eval += 1;
                    if (local_eval & 0x3ff) == 0 {
                        te_ref.fetch_add(0x400, Ordering::Relaxed);
                    }
                    if !fixed_cob {
                        let mut dup = false;
                        for i in 0..d {
                            for j in (i + 1)..d {
                                if cand[i] == cand[j] { dup = true; break; }
                            }
                            if dup { break; }
                        }
                        if dup { continue; }
                    }
                    let cur_bq = bq_ref.load(Ordering::Relaxed);
                    let mut best_c: Option<QCircuit> = None;
                    if fixed_cob {
                        let tie_k = [1, 2, 3, 5, 8, 13][rng.gen_range(0..6)];
                        let rev = rng.gen_bool(0.5);
                        if let Some(c) = solve_once_ambient_16d(&cand, m_ref, &mut rng, tie_k, rev, cur_bq) {
                            best_c = Some(c);
                        }
                    } else {
                        let mut best_g = usize::MAX;
                        let cutoff = cur_bq.saturating_add(4);
                        for t in 0..4 {
                            if let Some(c) = solve_once_ambient_16d(&cand, m_ref, &mut rng, [1, 2, 3, 5][t], (t & 1) == 0, best_g.min(cutoff)) {
                                let g = c.gates.len();
                                if g < best_g {
                                    best_g = g;
                                    best_c = Some(c);
                                }
                            }
                        }
                    }
                    if let Some(c) = best_c {
                        let g = c.gates.len();
                        if g <= local_best_q + 2 {
                            cur_cob = cand.clone();
                            if g < local_best_q {
                                local_best_q = g;
                            }
                        }
                        if g < bq_ref.load(Ordering::Relaxed) {
                            let mut win_c = c;
                            let mut win_g = g;
                            if !fixed_cob {
                                for t in 0..16 {
                                    if let Some(c2) = solve_once_ambient_16d(&cand, m_ref, &mut rng, [1, 2, 3, 5, 8][t % 5], (t & 1) == 0, win_g) {
                                        if c2.gates.len() < win_g {
                                            win_g = c2.gates.len();
                                            win_c = c2;
                                        }
                                    }
                                }
                            }
                            let _guard = lock_ref.lock().unwrap();
                            if win_g < bq_ref.load(Ordering::Relaxed) {
                                let alt_sms = circuit_to_alt_sms(&win_c, m_rows, d);
                                let mut cob_data = vec![BigRat::zero(); d * k];
                                for i in 0..d {
                                    for j in 0..k {
                                        if cand[i][j] != 0 {
                                            cob_data[i * k + j] = BigRat::from_i64(cand[i][j]).div(sr_ref);
                                        }
                                    }
                                }
                                let cob_sms = SmsMatrix { rows: d, cols: k, kind: 'Q', data: cob_data };
                                if verify_alt_cob_exact_q(&alt_sms, &cob_sms, mat_ref).is_ok()
                                    && verify_circuit_exact_q(&win_c, &alt_sms, true).is_ok()
                                {
                                    let (slp_text, adds, shifts, _, _) = win_c.prune_and_format(true);
                                    let q_tot = adds + shifts;
                                    let _ = sq_ref.compare_exchange(usize::MAX, q_tot, Ordering::Relaxed, Ordering::Relaxed);
                                    bq_ref.store(q_tot, Ordering::Relaxed);
                                    let el = start.elapsed().as_secs_f64();
                                    let ev = te_ref.load(Ordering::Relaxed) + (local_eval & 0x3ff);
                                    let canon = (0..m_rows).filter(|&r| (0..d).filter(|&cc| !alt_sms.data[r * d + cc].is_zero()).count() == 1).count();
                                    bc_ref.store(canon, Ordering::Relaxed);
                                    println!(
                                        "[t={el:.1}s eval={ev}] COB-AMBIENT-Q BEST d={d} q={q_tot} (adds={adds} shifts={shifts} canon={canon}) C_leg={:.6} ({q_tot}/{rem_dim})",
                                        q_tot as f64 / rem_dim as f64
                                    );
                                    emit_cob_q_telemetry(pub_ref, "running", el, rem_dim, sq_ref.load(Ordering::Relaxed), q_tot, target_q, ring_label, tensor_label, policy_label, canon, ev);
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
                                            "evals": ev, "elapsed_s": el,
                                            "mode": "ambient-16d"
                                        });
                                        let _ = write_atomic_text(Path::new(&format!("{base}-d{d}-best.json")), &(serde_json::to_string_pretty(&summary).unwrap() + "\n"));
                                    }
                                }
                            }
                        }
                    }
                }
                te_ref.fetch_add(local_eval & 0x3ff, Ordering::Relaxed);
            }));
        }
        for h in hs { h.join().unwrap(); }
    });
    let ev = total_eval.load(Ordering::Relaxed);
    let el = start.elapsed().as_secs_f64();
    let bq = best_q.load(Ordering::Relaxed);
    let bc = best_canon.load(Ordering::Relaxed);
    let stopped = stop_path.as_deref().is_some_and(|p| p.exists());
    emit_cob_q_telemetry(&publisher, if stopped { "stopped" } else { "completed" }, el, rem_dim, start_q.load(Ordering::Relaxed), bq, target_q, ring_label, tensor_label, policy_label, bc, ev);
    drop(publisher);
    println!("COB-AMBIENT-Q done: t={el:.1}s eval={ev} ({:.0}/s) best_q={bq} C_leg={:.6}", ev as f64 / el.max(1e-6), bq as f64 / rem_dim as f64);
    if stopped {
        std::process::exit(75);
    }
    Ok(())
}
