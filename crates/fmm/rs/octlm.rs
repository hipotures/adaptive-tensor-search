//! Hybrid ALS + dual Levenberg-Marquardt solver over R for the 8x8x8 Cayley-Dickson octonion
//! multiplication tensor T_O (Agent Opus Proposal 5: decide real rank 24 vs calibrated rank 25).
//!
//! Usage:
//!   fmm oct-lm RANK STARTS [--threads N] [--seed S] [--out PATH] [--lm-steps K] [--als-steps K]

use fmm::rng::Rng;
use fmm::scheme::Format;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const D: usize = 8;
const M: usize = 512;

/// Nonzero entries (a, b, c, val) of T_O (64 entries in {-1, +1}).
fn oct_entries() -> Vec<(usize, usize, usize, f64)> {
    let fmt = Format::parse("oct").unwrap();
    let mut out = Vec::with_capacity(64);
    for a in 0..D {
        for b in 0..D {
            for c in 0..D {
                let v = fmt.target_entry(a, b, c);
                if v != 0 {
                    out.push((a, b, c, v as f64));
                }
            }
        }
    }
    out
}

fn oct_dense() -> [f64; M] {
    let mut t = [0.0f64; M];
    for (a, b, c, v) in oct_entries() {
        t[(a * D + b) * D + c] = v;
    }
    t
}

/// Box-Muller standard normal from Rng.
fn randn(rng: &mut Rng) -> f64 {
    let u1: f64 = ((rng.next_u64() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64);
    let u2: f64 = ((rng.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// In-place Cholesky factorization A = L L^T on lower triangle of an n x n row-major SPD matrix.
fn cholesky(a: &mut [f64], n: usize) -> bool {
    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let mut sum = a[row_i + j];
            for k in 0..j {
                sum -= a[row_i + k] * a[row_j + k];
            }
            if i == j {
                if sum <= 1e-30 || !sum.is_finite() {
                    return false;
                }
                a[row_i + j] = sum.sqrt();
            } else {
                a[row_i + j] = sum / a[row_j + j];
            }
        }
    }
    true
}

/// Solve (L L^T) x = b in-place using lower-triangular Cholesky factor `l` (n x n row-major).
fn cholesky_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let row_i = i * n;
        let mut s = b[i];
        for k in 0..i {
            s -= l[row_i + k] * b[k];
        }
        b[i] = s / l[row_i + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

/// Rebalance column norms so ||u_r|| = ||v_r|| = ||w_r||, returning max_r (||u_r||*||v_r||*||w_r||).
fn rebalance(u: &mut [f64], v: &mut [f64], w: &mut [f64], r: usize) -> f64 {
    let mut max_term = 0.0f64;
    for k in 0..r {
        let mut nu = 0.0;
        let mut nv = 0.0;
        let mut nw = 0.0;
        for i in 0..D {
            nu += u[i * r + k] * u[i * r + k];
            nv += v[i * r + k] * v[i * r + k];
            nw += w[i * r + k] * w[i * r + k];
        }
        nu = nu.sqrt();
        nv = nv.sqrt();
        nw = nw.sqrt();
        let prod = nu * nv * nw;
        if prod > max_term {
            max_term = prod;
        }
        if nu > 1e-15 && nv > 1e-15 && nw > 1e-15 {
            let s = prod.cbrt();
            let su = s / nu;
            let sv = s / nv;
            let sw = s / nw;
            for i in 0..D {
                u[i * r + k] *= su;
                v[i * r + k] *= sv;
                w[i * r + k] *= sw;
            }
        }
    }
    max_term
}

/// Evaluate residual res[a,b,c] = sum_k u[a,k]*v[b,k]*w[c,k] - target[a,b,c], return ||res||_2^2.
fn eval_residual(u: &[f64], v: &[f64], w: &[f64], r: usize, target: &[f64; M], res: &mut [f64; M]) -> f64 {
    for i in 0..M {
        res[i] = -target[i];
    }
    for k in 0..r {
        for a in 0..D {
            let ua = u[a * r + k];
            if ua == 0.0 {
                continue;
            }
            for b in 0..D {
                let uab = ua * v[b * r + k];
                let base = (a * D + b) * D;
                for c in 0..D {
                    res[base + c] += uab * w[c * r + k];
                }
            }
        }
    }
    let mut sq = 0.0;
    for &x in res.iter() {
        sq += x * x;
    }
    sq
}

/// One regularized ALS update of factor `mode` (0=U, 1=V, 2=W).
fn als_step_mode(
    u: &mut [f64],
    v: &mut [f64],
    w: &mut [f64],
    r: usize,
    mode: usize,
    reg: f64,
    entries: &[(usize, usize, usize, f64)],
    gram: &mut [f64],
    rhs: &mut [f64],
) {
    let (f1, f2): (&[f64], &[f64]) = match mode {
        0 => (v, w),
        1 => (u, w),
        _ => (u, v),
    };
    // Gram = (F1^T F1) * (F2^T F2) + reg * I
    for p in 0..r {
        for q in 0..=p {
            let mut g1 = 0.0;
            let mut g2 = 0.0;
            for i in 0..D {
                g1 += f1[i * r + p] * f1[i * r + q];
                g2 += f2[i * r + p] * f2[i * r + q];
            }
            let val = g1 * g2 + if p == q { reg } else { 0.0 };
            gram[p * r + q] = val;
            gram[q * r + p] = val;
        }
    }
    if !cholesky(gram, r) {
        return;
    }
    rhs.fill(0.0);
    for &(a, b, c, val) in entries {
        let (row_idx, i1, i2) = match mode {
            0 => (a, b, c),
            1 => (b, a, c),
            _ => (c, a, b),
        };
        let off = row_idx * r;
        let o1 = i1 * r;
        let o2 = i2 * r;
        for k in 0..r {
            rhs[off + k] += val * f1[o1 + k] * f2[o2 + k];
        }
    }
    for row_idx in 0..D {
        cholesky_solve(gram, r, &mut rhs[row_idx * r..(row_idx + 1) * r]);
    }
    let dst = match mode {
        0 => u,
        1 => v,
        _ => w,
    };
    dst.copy_from_slice(rhs);
}

#[derive(Clone)]
struct RunResult {
    seed: u64,
    res_l2: f64,
    max_term_norm: f64,
    u: Vec<f64>,
    v: Vec<f64>,
    w: Vec<f64>,
}

fn solve_one(
    r: usize,
    seed: u64,
    als_steps: usize,
    lm_steps: usize,
    entries: &[(usize, usize, usize, f64)],
    target: &[f64; M],
) -> RunResult {
    let mut rng = Rng::new(seed);
    let mut u = vec![0.0f64; D * r];
    let mut v = vec![0.0f64; D * r];
    let mut w = vec![0.0f64; D * r];
    for x in u.iter_mut().chain(v.iter_mut()).chain(w.iter_mut()) {
        *x = 0.5 * randn(&mut rng);
    }

    let mut gram = vec![0.0f64; r * r];
    let mut rhs = vec![0.0f64; D * r];
    for it in 0..als_steps {
        let reg = if it < als_steps / 3 {
            1e-2
        } else if it < 2 * als_steps / 3 {
            1e-4
        } else {
            1e-6
        };
        als_step_mode(&mut u, &mut v, &mut w, r, 0, reg, entries, &mut gram, &mut rhs);
        als_step_mode(&mut u, &mut v, &mut w, r, 1, reg, entries, &mut gram, &mut rhs);
        als_step_mode(&mut u, &mut v, &mut w, r, 2, reg, entries, &mut gram, &mut rhs);
        rebalance(&mut u, &mut v, &mut w, r);
    }

    // Phase 2: Dual Levenberg-Marquardt using exact 3x(64x64) block structure of J J^T (512x512).
    let mut res = [0.0f64; M];
    let mut res_try = [0.0f64; M];
    let mut sq = eval_residual(&u, &v, &w, r, target, &mut res);
    let mut lam = 1e-3f64;

    let mut jjt = vec![0.0f64; M * M];
    let mut g_vw = vec![0.0f64; 64 * 64];
    let mut g_uw = vec![0.0f64; 64 * 64];
    let mut g_uv = vec![0.0f64; 64 * 64];
    let mut vw = vec![0.0f64; 64 * r];
    let mut uw = vec![0.0f64; 64 * r];
    let mut uv = vec![0.0f64; 64 * r];
    let mut y = [0.0f64; M];
    let mut u2 = vec![0.0f64; D * r];
    let mut v2 = vec![0.0f64; D * r];
    let mut w2 = vec![0.0f64; D * r];

    for _ in 0..lm_steps {
        if sq < 1e-26 {
            break;
        }
        // Precompute pair products (64 x R)
        for i in 0..D {
            for j in 0..D {
                let p = (i * D + j) * r;
                let oi = i * r;
                let oj = j * r;
                for k in 0..r {
                    vw[p + k] = v[oi + k] * w[oj + k];
                    uw[p + k] = u[oi + k] * w[oj + k];
                    uv[p + k] = u[oi + k] * v[oj + k];
                }
            }
        }
        // Compute 64x64 Gram blocks (lower triangle)
        for p in 0..64 {
            let pp = p * r;
            for q in 0..=p {
                let qq = q * r;
                let mut svw = 0.0;
                let mut suw = 0.0;
                let mut suv = 0.0;
                for k in 0..r {
                    svw += vw[pp + k] * vw[qq + k];
                    suw += uw[pp + k] * uw[qq + k];
                    suv += uv[pp + k] * uv[qq + k];
                }
                g_vw[p * 64 + q] = svw;
                g_vw[q * 64 + p] = svw;
                g_uw[p * 64 + q] = suw;
                g_uw[q * 64 + p] = suw;
                g_uv[p * 64 + q] = suv;
                g_uv[q * 64 + p] = suv;
            }
        }

        // Try LM damping updates without recomputing Gram blocks
        let mut accepted = false;
        for _ in 0..8 {
            jjt.fill(0.0);
            // Block 1: a1 == a2 -> g_vw[(b1,c1), (b2,c2)]
            for a in 0..D {
                let abase = a * 64;
                for p in 0..64 {
                    let row = (abase + p) * M + abase;
                    let gbase = p * 64;
                    for q in 0..=p {
                        jjt[row + q] += g_vw[gbase + q];
                    }
                }
            }
            // Block 2: b1 == b2 -> g_uw[(a1,c1), (a2,c2)]
            for b in 0..D {
                for a1 in 0..D {
                    for c1 in 0..D {
                        let idx1 = (a1 * D + b) * D + c1;
                        let p = a1 * D + c1;
                        let row = idx1 * M;
                        for a2 in 0..=a1 {
                            let c2_max = if a2 == a1 { c1 } else { D - 1 };
                            for c2 in 0..=c2_max {
                                let idx2 = (a2 * D + b) * D + c2;
                                jjt[row + idx2] += g_uw[p * 64 + a2 * D + c2];
                            }
                        }
                    }
                }
            }
            // Block 3: c1 == c2 -> g_uv[(a1,b1), (a2,b2)]
            for c in 0..D {
                for a1 in 0..D {
                    for b1 in 0..D {
                        let idx1 = (a1 * D + b1) * D + c;
                        let p = a1 * D + b1;
                        let row = idx1 * M;
                        for a2 in 0..=a1 {
                            let b2_max = if a2 == a1 { b1 } else { D - 1 };
                            for b2 in 0..=b2_max {
                                let idx2 = (a2 * D + b2) * D + c;
                                jjt[row + idx2] += g_uv[p * 64 + a2 * D + b2];
                            }
                        }
                    }
                }
            }
            for i in 0..M {
                jjt[i * M + i] += lam;
                y[i] = -res[i];
            }
            if !cholesky(&mut jjt, M) {
                lam *= 10.0;
                continue;
            }
            cholesky_solve(&jjt, M, &mut y);
            // dx = J^T y
            u2.copy_from_slice(&u);
            v2.copy_from_slice(&v);
            w2.copy_from_slice(&w);
            for a in 0..D {
                for b in 0..D {
                    let ab = a * D + b;
                    let base = ab * D;
                    for c in 0..D {
                        let yi = y[base + c];
                        let p_vw = (b * D + c) * r;
                        let p_uw = (a * D + c) * r;
                        let p_uv = ab * r;
                        let oa = a * r;
                        let ob = b * r;
                        let oc = c * r;
                        for k in 0..r {
                            u2[oa + k] += yi * vw[p_vw + k];
                            v2[ob + k] += yi * uw[p_uw + k];
                            w2[oc + k] += yi * uv[p_uv + k];
                        }
                    }
                }
            }
            let sq2 = eval_residual(&u2, &v2, &w2, r, target, &mut res_try);
            if sq2 < sq {
                u.copy_from_slice(&u2);
                v.copy_from_slice(&v2);
                w.copy_from_slice(&w2);
                rebalance(&mut u, &mut v, &mut w, r);
                sq = eval_residual(&u, &v, &w, r, target, &mut res);
                lam = (lam * 0.3).max(1e-14);
                accepted = true;
                break;
            } else {
                lam *= 5.0;
                if lam > 1e8 {
                    break;
                }
            }
        }
        if !accepted {
            break;
        }
    }

    let max_term_norm = rebalance(&mut u, &mut v, &mut w, r);
    RunResult { seed, res_l2: sq.sqrt(), max_term_norm, u, v, w }
}

pub fn main(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("usage: fmm oct-lm RANK STARTS [--threads N] [--seed S] [--als-steps K] [--lm-steps K] [--out PATH]");
        return 2;
    }
    let rank: usize = args[0].parse().unwrap_or(0);
    let starts: usize = args[1].parse().unwrap_or(0);
    if rank == 0 || starts == 0 {
        eprintln!("oct-lm: invalid RANK or STARTS");
        return 2;
    }
    let mut threads = 8usize;
    let mut seed0 = 700001u64;
    let mut als_steps = 250usize;
    let mut lm_steps = 80usize;
    let mut out_path: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => { threads = args[i + 1].parse().unwrap_or(8); i += 2; }
            "--seed" => { seed0 = args[i + 1].parse().unwrap_or(700001); i += 2; }
            "--als-steps" => { als_steps = args[i + 1].parse().unwrap_or(250); i += 2; }
            "--lm-steps" => { lm_steps = args[i + 1].parse().unwrap_or(80); i += 2; }
            "--out" => { out_path = Some(args[i + 1].clone()); i += 2; }
            other => { eprintln!("oct-lm: unknown flag {other}"); return 2; }
        }
    }

    let entries = Arc::new(oct_entries());
    let target = Arc::new(oct_dense());
    let next_idx = Arc::new(AtomicUsize::new(0));
    let stats = Arc::new(Mutex::new((
        0usize,            // converged_bounded (res < 1e-9 && max_norm < 50)
        0usize,            // converged_unbounded (res < 1e-9 && max_norm >= 50)
        0usize,            // near (res < 1e-4)
        Option::<RunResult>::None,
    )));
    let t0 = Instant::now();

    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let entries = entries.clone();
            let target = target.clone();
            let next_idx = next_idx.clone();
            let stats = stats.clone();
            std::thread::spawn(move || {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= starts {
                        break;
                    }
                    let seed = seed0.wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    let r = solve_one(rank, seed, als_steps, lm_steps, &entries, &target);
                    let mut st = stats.lock().unwrap();
                    if r.res_l2 < 1e-9 {
                        if r.max_term_norm < 50.0 {
                            st.0 += 1;
                        } else {
                            st.1 += 1;
                        }
                    } else if r.res_l2 < 1e-4 {
                        st.2 += 1;
                    }
                    let better = match &st.3 {
                        None => true,
                        Some(b) => r.res_l2 < b.res_l2,
                    };
                    if better {
                        st.3 = Some(r);
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    let st = stats.lock().unwrap();
    let el = t0.elapsed().as_secs_f64();
    let best = st.3.as_ref().unwrap();
    println!(
        "{{\"rank\":{},\"starts\":{},\"threads\":{},\"als_steps\":{},\"lm_steps\":{},\"seconds\":{:.3},\"converged_bounded\":{},\"converged_blowup\":{},\"near_1e4\":{},\"best_res_l2\":{:.6e},\"best_max_term_norm\":{:.4},\"best_seed\":{}}}",
        rank, starts, threads, als_steps, lm_steps, el, st.0, st.1, st.2, best.res_l2, best.max_term_norm, best.seed
    );
    if let Some(path) = out_path {
        let mut s = format!(
            "# oct-lm rank={} res_l2={:.6e} max_term_norm={:.4} seed={}\nshape=oct\n",
            rank, best.res_l2, best.max_term_norm, best.seed
        );
        for k in 0..rank {
            let fv = |m: &[f64]| (0..D).map(|i| format!("{:.12}", m[i * rank + k])).collect::<Vec<_>>().join(",");
            s.push_str(&format!("{k}: {} | {} | {}\n", fv(&best.u), fv(&best.v), fv(&best.w)));
        }
        if let Err(e) = std::fs::write(&path, s) {
            eprintln!("oct-lm: write {path}: {e}");
            return 2;
        }
    }
    0
}

// ================================================================================================
// Z_3-equivariant Octonion solver (`fmm oct-z3`):
// Uses the order-3 signed-permutation automorphism P3 in PSL(2,7) < G2 = Aut(O):
//   P3(e_i) = S3[i] * e_{PI3[i]},  PI3 = [0,1,4,5,6,7,2,3],  S3 = [1,1,1,1,1,-1,1,-1].
// Fix(P3) = span(e_0, e_1, e_2+e_4+e_6, e_3+e_5-e_7) is a 4D rational quaternion subalgebra H < O.
// Ansatz: n_fixed terms in Fix(P3) (12 vars each) + n_orb Z_3-orbits of 3 terms (24 vars each),
// total rank = n_fixed + 3*n_orb, solving all 512 Brent equations via the 176 Z_3-orbit equations.
// ================================================================================================

const PI3: [usize; D] = [0, 1, 4, 5, 6, 7, 2, 3];
const S3: [i32; D] = [1, 1, 1, 1, 1, -1, 1, -1];

struct Z3TermMap {
    /// For each mode m in 0..3 and coord a in 0..8: `(var_index, sign in {-1.0, +1.0})`.
    var: [[usize; D]; 3],
    sgn: [[f64; D]; 3],
}

fn verify_p3_automorphism() -> Result<(), String> {
    use fmm::scheme::OCTO_SIGN;
    // Check order 3
    for i in 0..D {
        let j = PI3[i];
        let k = PI3[j];
        let l = PI3[k];
        if l != i || S3[i] * S3[j] * S3[k] != 1 {
            return Err(format!("P3^3 != I at e_{i}"));
        }
    }
    // Check algebra automorphism: P3(e_i * e_j) == P3(e_i) * P3(e_j)
    for i in 0..D {
        for j in 0..D {
            let k = i ^ j;
            let lhs_idx = PI3[k];
            let lhs_sgn = OCTO_SIGN[i][j] * S3[k];
            let pi = PI3[i];
            let pj = PI3[j];
            let rhs_idx = pi ^ pj;
            let rhs_sgn = S3[i] * S3[j] * OCTO_SIGN[pi][pj];
            if lhs_idx != rhs_idx || lhs_sgn != rhs_sgn {
                return Err(format!("P3 fails automorphism at ({i},{j})"));
            }
        }
    }
    Ok(())
}

/// Build the 176 Z_3-orbit representatives `(a, b, c, target_val, orbit_size)` of {0..7}^3.
fn build_z3_equations(target: &[f64; M]) -> Vec<(usize, usize, usize, f64, usize)> {
    let mut seen = [false; M];
    let mut eqs = Vec::with_capacity(176);
    for a in 0..D {
        for b in 0..D {
            for c in 0..D {
                let idx = (a * D + b) * D + c;
                if seen[idx] {
                    continue;
                }
                let mut cur = (a, b, c);
                let mut sz = 0usize;
                for _ in 0..3 {
                    let id = (cur.0 * D + cur.1) * D + cur.2;
                    if !seen[id] {
                        seen[id] = true;
                        sz += 1;
                    }
                    cur = (PI3[cur.0], PI3[cur.1], PI3[cur.2]);
                }
                eqs.push((a, b, c, target[idx], sz));
            }
        }
    }
    assert_eq!(eqs.len(), 176);
    eqs
}

/// Build linear expansion maps from `n_vars = 12*n_fixed + 24*n_orb` reduced variables
/// to `rank = n_fixed + 3*n_orb` full 8D rank-1 terms.
fn build_z3_maps(n_fixed: usize, n_orb: usize) -> Vec<Z3TermMap> {
    let mut maps = Vec::with_capacity(n_fixed + 3 * n_orb);
    // Fixed basis: expand([c0, c1, c2, c3]) = [c0, c1, c2, c3, c2, c3, c2, -c3]
    const FIX_OFF: [usize; D] = [0, 1, 2, 3, 2, 3, 2, 3];
    const FIX_SGN: [f64; D] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0];
    for j in 0..n_fixed {
        let base = j * 12;
        let mut var = [[0usize; D]; 3];
        let mut sgn = [[0.0f64; D]; 3];
        for m in 0..3 {
            for a in 0..D {
                var[m][a] = base + m * 4 + FIX_OFF[a];
                sgn[m][a] = FIX_SGN[a];
            }
        }
        maps.push(Z3TermMap { var, sgn });
    }
    // Precompute P3^p inverse maps: for p in 0..3, `(P3^p v)[dst] = s_p[src] * v[src]`
    let mut inv_src = [[0usize; D]; 3];
    let mut inv_sgn = [[1.0f64; D]; 3];
    for i in 0..D {
        let mut idx = i;
        let mut sg = 1i32;
        for p in 0..3 {
            inv_src[p][idx] = i;
            inv_sgn[p][idx] = sg as f64;
            sg *= S3[idx];
            idx = PI3[idx];
        }
    }
    let orb_base = n_fixed * 12;
    for k in 0..n_orb {
        let base = orb_base + k * 24;
        for p in 0..3 {
            let mut var = [[0usize; D]; 3];
            let mut sgn = [[0.0f64; D]; 3];
            for m in 0..3 {
                for a in 0..D {
                    var[m][a] = base + m * 8 + inv_src[p][a];
                    sgn[m][a] = inv_sgn[p][a];
                }
            }
            maps.push(Z3TermMap { var, sgn });
        }
    }
    maps
}

fn rebalance_z3(x: &mut [f64], n_fixed: usize, n_orb: usize) -> f64 {
    let mut max_term = 0.0f64;
    // Fixed terms (norm in R^8 uses weights [1,1,3,3] for [c0,c1,c2,c3])
    const FW: [f64; 4] = [1.0, 1.0, 3.0, 3.0];
    for j in 0..n_fixed {
        let b = j * 12;
        let mut n = [0.0f64; 3];
        for m in 0..3 {
            for i in 0..4 {
                n[m] += FW[i] * x[b + m * 4 + i] * x[b + m * 4 + i];
            }
            n[m] = n[m].sqrt();
        }
        let prod = n[0] * n[1] * n[2];
        if prod > max_term { max_term = prod; }
        if n[0] > 1e-15 && n[1] > 1e-15 && n[2] > 1e-15 {
            let s = prod.cbrt();
            for m in 0..3 {
                let sc = s / n[m];
                for i in 0..4 { x[b + m * 4 + i] *= sc; }
            }
        }
    }
    let ob = n_fixed * 12;
    for k in 0..n_orb {
        let b = ob + k * 24;
        let mut n = [0.0f64; 3];
        for m in 0..3 {
            for i in 0..8 {
                n[m] += x[b + m * 8 + i] * x[b + m * 8 + i];
            }
            n[m] = n[m].sqrt();
        }
        let prod = n[0] * n[1] * n[2];
        if prod > max_term { max_term = prod; }
        if n[0] > 1e-15 && n[1] > 1e-15 && n[2] > 1e-15 {
            let s = prod.cbrt();
            for m in 0..3 {
                let sc = s / n[m];
                for i in 0..8 { x[b + m * 8 + i] *= sc; }
            }
        }
    }
    max_term
}

fn eval_z3_res_and_jac(
    x: &[f64],
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, f64, usize)],
    res: &mut [f64],
    jac: Option<&mut [f64]>,
) -> f64 {
    let _n_eq = eqs.len();
    let n_var = x.len();
    let r = maps.len();
    let mut u = vec![[0.0f64; D]; r];
    let mut v = vec![[0.0f64; D]; r];
    let mut w = vec![[0.0f64; D]; r];
    for t in 0..r {
        for a in 0..D {
            u[t][a] = maps[t].sgn[0][a] * x[maps[t].var[0][a]];
            v[t][a] = maps[t].sgn[1][a] * x[maps[t].var[1][a]];
            w[t][a] = maps[t].sgn[2][a] * x[maps[t].var[2][a]];
        }
    }
    let mut jac_opt = jac;
    if let Some(jmat) = jac_opt.as_deref_mut() {
        jmat.fill(0.0);
    }
    let mut sq = 0.0f64;
    for (ei, &(a, b, c, tgt, sz)) in eqs.iter().enumerate() {
        let wt = if sz == 3 { 3.0f64.sqrt() } else { 1.0 };
        let mut val = -tgt;
        for t in 0..r {
            let ua = u[t][a];
            let vb = v[t][b];
            let wc = w[t][c];
            val += ua * vb * wc;
            if let Some(jmat) = jac_opt.as_deref_mut() {
                let row = ei * n_var;
                jmat[row + maps[t].var[0][a]] += wt * maps[t].sgn[0][a] * vb * wc;
                jmat[row + maps[t].var[1][b]] += wt * ua * maps[t].sgn[1][b] * wc;
                jmat[row + maps[t].var[2][c]] += wt * ua * vb * maps[t].sgn[2][c];
            }
        }
        let rv = wt * val;
        res[ei] = rv;
        sq += rv * rv;
    }
    sq
}

fn eval_z3_full512_linf(x: &[f64], maps: &[Z3TermMap], target: &[f64; M]) -> (f64, f64) {
    let r = maps.len();
    let mut u = vec![0.0f64; D * r];
    let mut v = vec![0.0f64; D * r];
    let mut w = vec![0.0f64; D * r];
    for t in 0..r {
        for a in 0..D {
            u[a * r + t] = maps[t].sgn[0][a] * x[maps[t].var[0][a]];
            v[a * r + t] = maps[t].sgn[1][a] * x[maps[t].var[1][a]];
            w[a * r + t] = maps[t].sgn[2][a] * x[maps[t].var[2][a]];
        }
    }
    let mut res = [0.0f64; M];
    let sq = eval_residual(&u, &v, &w, r, target, &mut res);
    let linf = res.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
    (sq.sqrt(), linf)
}

#[derive(Clone)]
struct Z3Result {
    seed: u64,
    res_l2: f64,
    res_linf: f64,
    max_term_norm: f64,
    min_chol_diag: f64,
    x: Vec<f64>,
}

fn solve_one_z3(
    n_fixed: usize,
    n_orb: usize,
    seed: u64,
    lm_steps: usize,
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, f64, usize)],
    target: &[f64; M],
) -> Z3Result {
    let n_var = 12 * n_fixed + 24 * n_orb;
    let n_eq = eqs.len();
    let mut rng = Rng::new(seed);
    let mut x = vec![0.0f64; n_var];
    for v in &mut x {
        *v = 0.5 * randn(&mut rng);
    }
    let mut x2 = vec![0.0f64; n_var];
    let mut res = vec![0.0f64; n_eq];
    let mut res2 = vec![0.0f64; n_eq];
    let mut jac = vec![0.0f64; n_eq * n_var];
    let mut jjt = vec![0.0f64; n_eq * n_eq];
    let mut jjt_work = vec![0.0f64; n_eq * n_eq];
    let mut y = vec![0.0f64; n_eq];

    let mut sq = eval_z3_res_and_jac(&x, maps, eqs, &mut res, None);
    let mut lam = 1e-2f64;

    for _ in 0..lm_steps {
        if sq < 1e-29 {
            break;
        }
        sq = eval_z3_res_and_jac(&x, maps, eqs, &mut res, Some(&mut jac));
        // Compute symmetric J J^T (176 x 176)
        for i in 0..n_eq {
            let ri = i * n_var;
            for j in 0..=i {
                let rj = j * n_var;
                let mut s = 0.0;
                for k in 0..n_var {
                    s += jac[ri + k] * jac[rj + k];
                }
                jjt[i * n_eq + j] = s;
                jjt[j * n_eq + i] = s;
            }
        }
        let mut accepted = false;
        for _ in 0..10 {
            jjt_work.copy_from_slice(&jjt);
            for i in 0..n_eq {
                jjt_work[i * n_eq + i] += lam;
                y[i] = -res[i];
            }
            if !cholesky(&mut jjt_work, n_eq) {
                lam *= 10.0;
                continue;
            }
            cholesky_solve(&jjt_work, n_eq, &mut y);
            // x2 = x + J^T y
            x2.copy_from_slice(&x);
            for i in 0..n_eq {
                let yi = y[i];
                let ri = i * n_var;
                for k in 0..n_var {
                    x2[k] += yi * jac[ri + k];
                }
            }
            let sq2 = eval_z3_res_and_jac(&x2, maps, eqs, &mut res2, None);
            if sq2 < sq {
                x.copy_from_slice(&x2);
                rebalance_z3(&mut x, n_fixed, n_orb);
                sq = eval_z3_res_and_jac(&x, maps, eqs, &mut res, None);
                lam = (lam * 0.25).max(1e-15);
                accepted = true;
                break;
            } else {
                lam *= 5.0;
                if lam > 1e8 {
                    break;
                }
            }
        }
        if !accepted {
            break;
        }
    }

    let max_term_norm = rebalance_z3(&mut x, n_fixed, n_orb);
    let (res_l2, res_linf) = eval_z3_full512_linf(&x, maps, target);
    // Check full row rank of J (176 x n_var) via unregularized Cholesky of J J^T
    let mut min_chol_diag = 0.0f64;
    if res_l2 < 1e-10 {
        eval_z3_res_and_jac(&x, maps, eqs, &mut res, Some(&mut jac));
        for i in 0..n_eq {
            let ri = i * n_var;
            for j in 0..=i {
                let rj = j * n_var;
                let mut s = 0.0;
                for k in 0..n_var {
                    s += jac[ri + k] * jac[rj + k];
                }
                jjt[i * n_eq + j] = s;
                jjt[j * n_eq + i] = s;
            }
        }
        if cholesky(&mut jjt, n_eq) {
            min_chol_diag = (0..n_eq).map(|i| jjt[i * n_eq + i]).fold(f64::INFINITY, f64::min);
        }
    }
    Z3Result { seed, res_l2, res_linf, max_term_norm, min_chol_diag, x }
}

pub fn z3_main(args: &[String]) -> i32 {
    if args.len() < 3 {
        eprintln!("usage: fmm oct-z3 N_FIXED N_ORB STARTS [--threads N] [--seed S] [--lm-steps K] [--out PATH]");
        return 2;
    }
    if let Err(e) = verify_p3_automorphism() {
        eprintln!("oct-z3: {e}");
        return 2;
    }
    let n_fixed: usize = args[0].parse().unwrap_or(0);
    let n_orb: usize = args[1].parse().unwrap_or(0);
    let starts: usize = args[2].parse().unwrap_or(0);
    if n_fixed + 3 * n_orb == 0 || starts == 0 {
        eprintln!("oct-z3: invalid N_FIXED/N_ORB/STARTS");
        return 2;
    }
    let mut threads = 8usize;
    let mut seed0 = 700001u64;
    let mut lm_steps = 200usize;
    let mut out_path: Option<String> = None;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => { threads = args[i + 1].parse().unwrap_or(8); i += 2; }
            "--seed" => { seed0 = args[i + 1].parse().unwrap_or(700001); i += 2; }
            "--lm-steps" => { lm_steps = args[i + 1].parse().unwrap_or(200); i += 2; }
            "--out" => { out_path = Some(args[i + 1].clone()); i += 2; }
            other => { eprintln!("oct-z3: unknown flag {other}"); return 2; }
        }
    }

    let target = Arc::new(oct_dense());
    let eqs = Arc::new(build_z3_equations(&target));
    let maps = Arc::new(build_z3_maps(n_fixed, n_orb));
    let next_idx = Arc::new(AtomicUsize::new(0));
    let stats = Arc::new(Mutex::new((0usize, 0usize, 0usize, Option::<Z3Result>::None)));
    let t0 = Instant::now();

    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let (target, eqs, maps, next_idx, stats) = (target.clone(), eqs.clone(), maps.clone(), next_idx.clone(), stats.clone());
            std::thread::spawn(move || {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= starts { break; }
                    let seed = seed0.wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    let r = solve_one_z3(n_fixed, n_orb, seed, lm_steps, &maps, &eqs, &target);
                    let mut st = stats.lock().unwrap();
                    if r.res_l2 < 1e-11 {
                        if r.max_term_norm < 50.0 { st.0 += 1; } else { st.1 += 1; }
                    } else if r.res_l2 < 1e-4 {
                        st.2 += 1;
                    }
                    let better = match &st.3 {
                        None => true,
                        Some(b) => (r.res_l2 < 1e-11 && b.res_l2 >= 1e-11)
                            || (r.res_l2 < 1e-11 && b.res_l2 < 1e-11 && r.max_term_norm < b.max_term_norm)
                            || (r.res_l2 >= 1e-11 && r.res_l2 < b.res_l2),
                    };
                    if better { st.3 = Some(r); }
                }
            })
        })
        .collect();
    for h in handles { h.join().unwrap(); }

    let st = stats.lock().unwrap();
    let el = t0.elapsed().as_secs_f64();
    let best = st.3.as_ref().unwrap();
    let rank = n_fixed + 3 * n_orb;
    println!(
        "{{\"cmd\":\"oct-z3\",\"n_fixed\":{},\"n_orb\":{},\"rank\":{},\"n_vars\":{},\"n_eqs\":{},\"starts\":{},\"seconds\":{:.3},\"converged_bounded\":{},\"converged_blowup\":{},\"near_1e4\":{},\"best_res_l2\":{:.6e},\"best_res_linf\":{:.6e},\"best_max_term_norm\":{:.4},\"best_min_chol_diag\":{:.6e},\"best_seed\":{}}}",
        n_fixed, n_orb, rank, 12 * n_fixed + 24 * n_orb, eqs.len(), starts, el,
        st.0, st.1, st.2, best.res_l2, best.res_linf, best.max_term_norm, best.min_chol_diag, best.seed
    );
    if let Some(path) = out_path {
        let mut s = format!(
            "# oct-z3 n_fixed={} n_orb={} rank={} res_l2={:.6e} res_linf={:.6e} max_term_norm={:.4} min_chol_diag={:.6e} seed={}\nshape=oct\n",
            n_fixed, n_orb, rank, best.res_l2, best.res_linf, best.max_term_norm, best.min_chol_diag, best.seed
        );
        for (t, mp) in maps.iter().enumerate() {
            let fv = |m: usize| (0..D).map(|a| format!("{:.16}", mp.sgn[m][a] * best.x[mp.var[m][a]])).collect::<Vec<_>>().join(",");
            s.push_str(&format!("{t}: {} | {} | {}\n", fv(0), fv(1), fv(2)));
        }
        if let Err(e) = std::fs::write(&path, s) {
            eprintln!("oct-z3: write {path}: {e}");
            return 2;
        }
    }
    0
}

/// Build kappa-symmetric Z3 ansatz: `n_fix_pairs` conjugate pairs of fixed terms (2*n_fix_pairs terms)
/// + `n_orb_pairs` conjugate pairs of Z3-orbits (6*n_orb_pairs terms), where conjugation
/// kappa(e_0) = +e_0, kappa(e_i) = -e_i (i >= 1) sends (u, v, w) -> (kappa(v), kappa(u), kappa(w)).
fn build_z3_kappa_maps(n_fix_pairs: usize, n_orb_pairs: usize) -> (Vec<Z3TermMap>, usize) {
    const FIX_OFF: [usize; D] = [0, 1, 2, 3, 2, 3, 2, 3];
    const FIX_SGN: [f64; D] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0];
    const KAP: [f64; D] = [1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0];
    let mut maps = Vec::with_capacity(2 * n_fix_pairs + 6 * n_orb_pairs);
    for j in 0..n_fix_pairs {
        let base = j * 12;
        let (mut v0, mut s0) = ([[0usize; D]; 3], [[0.0f64; D]; 3]);
        let (mut v1, mut s1) = ([[0usize; D]; 3], [[0.0f64; D]; 3]);
        for m in 0..3 {
            let m_swap = match m { 0 => 1, 1 => 0, _ => 2 };
            for a in 0..D {
                v0[m][a] = base + m * 4 + FIX_OFF[a];
                s0[m][a] = FIX_SGN[a];
                v1[m][a] = base + m_swap * 4 + FIX_OFF[a];
                s1[m][a] = KAP[a] * FIX_SGN[a];
            }
        }
        maps.push(Z3TermMap { var: v0, sgn: s0 });
        maps.push(Z3TermMap { var: v1, sgn: s1 });
    }
    let mut inv_src = [[0usize; D]; 3];
    let mut inv_sgn = [[1.0f64; D]; 3];
    for i in 0..D {
        let mut idx = i;
        let mut sg = 1i32;
        for p in 0..3 {
            inv_src[p][idx] = i;
            inv_sgn[p][idx] = sg as f64;
            sg *= S3[idx];
            idx = PI3[idx];
        }
    }
    let orb_base = n_fix_pairs * 12;
    for k in 0..n_orb_pairs {
        let base = orb_base + k * 24;
        for p in 0..3 {
            let (mut v0, mut s0) = ([[0usize; D]; 3], [[0.0f64; D]; 3]);
            let (mut v1, mut s1) = ([[0usize; D]; 3], [[0.0f64; D]; 3]);
            for m in 0..3 {
                let m_swap = match m { 0 => 1, 1 => 0, _ => 2 };
                for a in 0..D {
                    v0[m][a] = base + m * 8 + inv_src[p][a];
                    s0[m][a] = inv_sgn[p][a];
                    v1[m][a] = base + m_swap * 8 + inv_src[p][a];
                    s1[m][a] = KAP[a] * inv_sgn[p][a];
                }
            }
            maps.push(Z3TermMap { var: v0, sgn: s0 });
            maps.push(Z3TermMap { var: v1, sgn: s1 });
        }
    }
    (maps, n_fix_pairs * 12 + n_orb_pairs * 24)
}

/// Find signed-permutation involutions P2 in Aut(O) normalizing <P3> (P2*P3*P2 = P3^-1).
fn find_s3_involution() -> Option<([usize; D], [i32; D])> {
    use fmm::scheme::OCTO_SIGN;
    // P2 fixes e_0 (sign +1) and permutes {1..7}. Search involutions on {1..7} normalizing PI3.
    // Cycles of PI3 on {1..7}: {1}, (2,4,6), (3,5,7).
    // P2*PI3*P2 = PI3^2 requires: P2 fixes 1, and either fixes each 3-cycle (reversing it) or swaps the two 3-cycles.
    // Let's try reversing both 3-cycles (fixing 2, 4<->6 or fixing 4, 2<->6, etc.) and swapping 3-cycles.
    let mut cands: Vec<[usize; D]> = Vec::new();
    let c1 = [2usize, 4, 6];
    let c2 = [3usize, 5, 7];
    // Type A: preserve each 3-cycle and reverse it
    for i in 0..3 {
        for j in 0..3 {
            let mut p = [0, 1, 0, 0, 0, 0, 0, 0];
            p[c1[i]] = c1[i];
            p[c1[(i + 1) % 3]] = c1[(i + 2) % 3];
            p[c1[(i + 2) % 3]] = c1[(i + 1) % 3];
            p[c2[j]] = c2[j];
            p[c2[(j + 1) % 3]] = c2[(j + 2) % 3];
            p[c2[(j + 2) % 3]] = c2[(j + 1) % 3];
            cands.push(p);
        }
    }
    // Type B: swap the two 3-cycles with reversal
    for sh in 0..3 {
        let mut p = [0, 1, 0, 0, 0, 0, 0, 0];
        for i in 0..3 {
            let j = (sh + 3 - i) % 3;
            p[c1[i]] = c2[j];
            p[c2[j]] = c1[i];
        }
        cands.push(p);
    }
    for pi2 in cands {
        for mask in 0u32..128 {
            let mut s2 = [1i32; D];
            for i in 1..D {
                if (mask >> (i - 1)) & 1 == 1 { s2[i] = -1; }
            }
            // Check P2^2 == I
            let mut ok = true;
            for i in 0..D {
                if pi2[pi2[i]] != i || s2[i] * s2[pi2[i]] != 1 { ok = false; break; }
            }
            if !ok { continue; }
            // Check P2 * P3 * P2 == P3^2
            for i in 0..D {
                let a = pi2[i];
                let b = PI3[a];
                let c = pi2[b];
                let lhs_s = s2[i] * S3[a] * s2[b];
                let r1 = PI3[i];
                let r2 = PI3[r1];
                let rhs_s = S3[i] * S3[r1];
                if c != r2 || lhs_s != rhs_s { ok = false; break; }
            }
            if !ok { continue; }
            // Check algebra automorphism
            for i in 0..D {
                for j in 0..D {
                    let k = i ^ j;
                    if pi2[k] != (pi2[i] ^ pi2[j]) || OCTO_SIGN[i][j] * s2[k] != s2[i] * s2[j] * OCTO_SIGN[pi2[i]][pi2[j]] {
                        ok = false;
                        break;
                    }
                }
                if !ok { break; }
            }
            if ok {
                return Some((pi2, s2));
            }
        }
    }
    None
}

/// Build S3-equivariant ansatz (generated by P3 and P2 with P2*P3*P2 = P3^2):
/// `n_fix_pairs` P2-pairs in Fix(P3) (2*n_fix_pairs terms) + `n_s3_orbs` full S3-orbits of size 6 (6*n_s3_orbs terms).
fn build_s3_maps(pi2: [usize; D], s2: [i32; D], n_fix_pairs: usize, n_s3_orbs: usize) -> (Vec<Z3TermMap>, usize) {
    const FIX_OFF: [usize; D] = [0, 1, 2, 3, 2, 3, 2, 3];
    const FIX_SGN: [f64; D] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0];
    // Compute 6 elements of S3: g = P2^q * P3^p (q in 0..2, p in 0..3)
    let mut inv_src = [[0usize; D]; 6];
    let mut inv_sgn = [[1.0f64; D]; 6];
    for i in 0..D {
        let mut idx = i;
        let mut sg = 1i32;
        for p in 0..3 {
            inv_src[p][idx] = i;
            inv_sgn[p][idx] = sg as f64;
            let idx2 = pi2[idx];
            let sg2 = sg * s2[idx];
            inv_src[3 + p][idx2] = i;
            inv_sgn[3 + p][idx2] = sg2 as f64;
            sg *= S3[idx];
            idx = PI3[idx];
        }
    }
    let mut maps = Vec::with_capacity(2 * n_fix_pairs + 6 * n_s3_orbs);
    for j in 0..n_fix_pairs {
        let base = j * 12;
        let (mut v0, mut s0) = ([[0usize; D]; 3], [[0.0f64; D]; 3]);
        let (mut v1, mut s1) = ([[0usize; D]; 3], [[0.0f64; D]; 3]);
        for m in 0..3 {
            for a in 0..D {
                v0[m][a] = base + m * 4 + FIX_OFF[a];
                s0[m][a] = FIX_SGN[a];
                // Apply P2 to fixed vector: (P2 v)[a] = s2[pi2[a]] * v[pi2[a]]
                let src = pi2[a];
                v1[m][a] = base + m * 4 + FIX_OFF[src];
                s1[m][a] = (s2[src] as f64) * FIX_SGN[src];
            }
        }
        maps.push(Z3TermMap { var: v0, sgn: s0 });
        maps.push(Z3TermMap { var: v1, sgn: s1 });
    }
    let orb_base = n_fix_pairs * 12;
    for k in 0..n_s3_orbs {
        let base = orb_base + k * 24;
        for g in 0..6 {
            let (mut v, mut s) = ([[0usize; D]; 3], [[0.0f64; D]; 3]);
            for m in 0..3 {
                for a in 0..D {
                    v[m][a] = base + m * 8 + inv_src[g][a];
                    s[m][a] = inv_sgn[g][a];
                }
            }
            maps.push(Z3TermMap { var: v, sgn: s });
        }
    }
    (maps, n_fix_pairs * 12 + n_s3_orbs * 24)
}

fn solve_generic_maps(
    n_var: usize,
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, f64, usize)],
    target: &[f64; M],
    seed: u64,
    lm_steps: usize,
) -> (f64, f64, f64, Vec<f64>) {
    let n_eq = eqs.len();
    let mut rng = Rng::new(seed);
    let mut x: Vec<f64> = (0..n_var).map(|_| 0.5 * randn(&mut rng)).collect();
    let mut x2 = vec![0.0f64; n_var];
    let mut res = vec![0.0f64; n_eq];
    let mut res2 = vec![0.0f64; n_eq];
    let mut jac = vec![0.0f64; n_eq * n_var];
    let mut jjt = vec![0.0f64; n_eq * n_eq];
    let mut jjt_w = vec![0.0f64; n_eq * n_eq];
    let mut y = vec![0.0f64; n_eq];
    let mut sq = eval_z3_res_and_jac(&x, maps, eqs, &mut res, None);
    let mut lam = 1e-2f64;
    for _ in 0..lm_steps {
        if sq < 1e-29 { break; }
        sq = eval_z3_res_and_jac(&x, maps, eqs, &mut res, Some(&mut jac));
        for i in 0..n_eq {
            let ri = i * n_var;
            for j in 0..=i {
                let rj = j * n_var;
                let mut s = 0.0;
                for k in 0..n_var { s += jac[ri + k] * jac[rj + k]; }
                jjt[i * n_eq + j] = s;
                jjt[j * n_eq + i] = s;
            }
        }
        let mut accepted = false;
        for _ in 0..10 {
            jjt_w.copy_from_slice(&jjt);
            for i in 0..n_eq {
                jjt_w[i * n_eq + i] += lam;
                y[i] = -res[i];
            }
            if !cholesky(&mut jjt_w, n_eq) { lam *= 10.0; continue; }
            cholesky_solve(&jjt_w, n_eq, &mut y);
            x2.copy_from_slice(&x);
            for i in 0..n_eq {
                let yi = y[i];
                let ri = i * n_var;
                for k in 0..n_var { x2[k] += yi * jac[ri + k]; }
            }
            let sq2 = eval_z3_res_and_jac(&x2, maps, eqs, &mut res2, None);
            if sq2 < sq {
                x.copy_from_slice(&x2);
                sq = sq2;
                lam = (lam * 0.25).max(1e-15);
                accepted = true;
                break;
            } else {
                lam *= 5.0;
                if lam > 1e8 { break; }
            }
        }
        if !accepted { break; }
    }
    let (l2, linf) = eval_z3_full512_linf(&x, maps, target);
    let max_abs = x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    (l2, linf, max_abs, x)
}

/// Projected L1 sparsification + greedy zero-pinning along the 40D Z3 rank-24 manifold.
fn sparsify_z3_solution(
    x_init: &[f64],
    n_fixed: usize,
    n_orb: usize,
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, f64, usize)],
    target: &[f64; M],
) -> (Vec<f64>, usize, usize, f64, f64) {
    let n_var = x_init.len();
    let n_eq = eqs.len();
    let mut x = x_init.to_vec();
    let mut pinned = vec![false; n_var];

    // Step 1: Gauge-fix 24 coords (largest entry in u and v of each of the 12 generators -> +1.0)
    let mut gauge_pin = |base: usize, len: usize| {
        for m in 0..2 {
            let mut best_i = 0;
            let mut best_v = 0.0;
            for i in 0..len {
                let a = x[base + m * len + i].abs();
                if a > best_v { best_v = a; best_i = i; }
            }
            let sc = x[base + m * len + best_i];
            if sc.abs() > 1e-12 {
                for i in 0..len { x[base + m * len + i] /= sc; }
                for i in 0..len { x[base + 2 * len + i] *= sc; }
                x[base + m * len + best_i] = 1.0;
                pinned[base + m * len + best_i] = true;
            }
        }
    };
    for j in 0..n_fixed { gauge_pin(j * 12, 4); }
    for k in 0..n_orb { gauge_pin(n_fixed * 12 + k * 24, 8); }

    let mut res = vec![0.0f64; n_eq];
    let mut jac = vec![0.0f64; n_eq * n_var];
    let mut g = vec![0.0f64; n_eq * n_eq];
    let mut y = vec![0.0f64; n_eq];

    let newton_retract = |xv: &mut [f64], pin: &[bool], res: &mut [f64], jac: &mut [f64], g: &mut [f64], y: &mut [f64], steps: usize| -> Option<f64> {
        let free: Vec<usize> = (0..n_var).filter(|&c| !pin[c]).collect();
        let mut last_min_d = 0.0;
        for _ in 0..steps {
            let sq = eval_z3_res_and_jac(xv, maps, eqs, res, Some(jac));
            for i in 0..n_eq {
                let ri = i * n_var;
                for j in 0..=i {
                    let rj = j * n_var;
                    let mut s = 0.0;
                    for &c in &free { s += jac[ri + c] * jac[rj + c]; }
                    g[i * n_eq + j] = s;
                    g[j * n_eq + i] = s;
                }
            }
            if !cholesky(g, n_eq) { return None; }
            last_min_d = (0..n_eq).map(|i| g[i * n_eq + i]).fold(f64::INFINITY, f64::min);
            if last_min_d < 1e-5 { return None; }
            for i in 0..n_eq { y[i] = -res[i]; }
            cholesky_solve(g, n_eq, y);
            let mut step_sq = 0.0;
            for &c in &free {
                let mut d = 0.0;
                for i in 0..n_eq { d += jac[i * n_var + c] * y[i]; }
                xv[c] += d;
                step_sq += d * d;
            }
            if sq < 1e-28 && step_sq < 1e-28 { break; }
        }
        let sq = eval_z3_res_and_jac(xv, maps, eqs, res, None);
        if sq < 1e-24 { Some(last_min_d) } else { None }
    };

    // Step 2: Projected L1 flow + greedy zero-pinning
    for _round in 0..30 {
        let free: Vec<usize> = (0..n_var).filter(|&c| !pinned[c]).collect();
        if free.len() <= n_eq { break; }
        // Run 40 projected L1 flow steps along the manifold
        for it in 0..40 {
            let eps = if it < 20 { 5e-2 } else { 5e-3 };
            eval_z3_res_and_jac(&x, maps, eqs, &mut res, Some(&mut jac));
            for i in 0..n_eq {
                let ri = i * n_var;
                for j in 0..=i {
                    let rj = j * n_var;
                    let mut s = 0.0;
                    for &c in &free { s += jac[ri + c] * jac[rj + c]; }
                    g[i * n_eq + j] = s;
                    g[j * n_eq + i] = s;
                }
            }
            if !cholesky(&mut g, n_eq) { break; }
            // L1 negative gradient on free coords
            let mut grad = vec![0.0f64; free.len()];
            for (idx, &c) in free.iter().enumerate() {
                grad[idx] = -x[c] / (x[c].abs() + eps);
            }
            // Project onto ker(J_free): d = grad - J_free^T G^{-1} (J_free grad)
            for i in 0..n_eq {
                let ri = i * n_var;
                let mut s = 0.0;
                for (idx, &c) in free.iter().enumerate() { s += jac[ri + c] * grad[idx]; }
                y[i] = s;
            }
            cholesky_solve(&g, n_eq, &mut y);
            let mut max_d = 0.0f64;
            for (idx, &c) in free.iter().enumerate() {
                let mut corr = 0.0;
                for i in 0..n_eq { corr += jac[i * n_var + c] * y[i]; }
                grad[idx] -= corr;
                max_d = max_d.max(grad[idx].abs());
            }
            if max_d < 1e-12 { break; }
            let mut step = 0.08 / max_d;
            for _ in 0..5 {
                let mut x_try = x.clone();
                for (idx, &c) in free.iter().enumerate() { x_try[c] += step * grad[idx]; }
                if let Some(_) = newton_retract(&mut x_try, &pinned, &mut res, &mut jac, &mut g, &mut y, 6) {
                    let max_a = x_try.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                    if max_a < 25.0 {
                        x = x_try;
                        break;
                    }
                }
                step *= 0.4;
            }
        }
        // Try greedily pinning the smallest free coordinate to exact 0.0
        let mut order: Vec<usize> = free.clone();
        order.sort_by(|&a, &b| x[a].abs().partial_cmp(&x[b].abs()).unwrap());
        let mut pinned_one = false;
        for &c in order.iter().take(12) {
            let mut p_try = pinned.clone();
            p_try[c] = true;
            let mut x_try = x.clone();
            // Homotopy in 4 steps from x[c] -> 0
            let v0 = x_try[c];
            let mut ok = true;
            for s in 1..=4 {
                x_try[c] = v0 * (1.0 - (s as f64) / 4.0);
                if newton_retract(&mut x_try, &p_try, &mut res, &mut jac, &mut g, &mut y, 8).is_none() {
                    ok = false;
                    break;
                }
            }
            if ok {
                let max_a = x_try.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                if max_a < 25.0 {
                    x = x_try;
                    pinned = p_try;
                    pinned_one = true;
                    break;
                }
            }
        }
        if !pinned_one { break; }
    }

    let n_zeros = x.iter().filter(|&&v| v.abs() < 1e-10).count();
    let n_ones = x.iter().filter(|&&v| (v.abs() - 1.0).abs() < 1e-10).count();
    let (l2, linf) = eval_z3_full512_linf(&x, maps, target);
    (x, n_zeros, n_ones, l2, linf)
}

pub fn z3_opt_main(args: &[String]) -> i32 {
    if let Err(e) = verify_p3_automorphism() {
        eprintln!("oct-z3-opt: {e}");
        return 2;
    }
    let mode = args.first().map(|s| s.as_str()).unwrap_or("all");
    let target = oct_dense();
    let eqs = build_z3_equations(&target);

    if mode == "sym" || mode == "all" {
        // 1. Test kappa-symmetric Z3 (3 fixed pairs + 3 orbit pairs = 24 terms, 108 vars)
        let (kmaps, kvar) = build_z3_kappa_maps(3, 3);
        let mut best_k = (1e9f64, 1e9f64, 0.0f64, 0u64);
        let mut conv_k = 0usize;
        for s in 0..80u64 {
            let seed = 810001u64.wrapping_add(s.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (l2, linf, ma, _) = solve_generic_maps(kvar, &kmaps, &eqs, &target, seed, 200);
            if l2 < 1e-11 && ma < 50.0 { conv_k += 1; }
            if l2 < best_k.0 { best_k = (l2, linf, ma, seed); }
        }
        println!(
            "kappa-Z3 (3+3 pairs, rank=24, vars={kvar}): conv={conv_k}/80 best_l2={:.3e} linf={:.3e} max_abs={:.3}",
            best_k.0, best_k.1, best_k.2
        );

        // 2. Test S3-equivariant (find P2 normalizing P3)
        if let Some((pi2, s2)) = find_s3_involution() {
            println!("Found S3 involution P2: pi2={pi2:?} s2={s2:?}");
            let (smaps, svar) = build_s3_maps(pi2, s2, 3, 3);
            let mut best_s = (1e9f64, 1e9f64, 0.0f64, 0u64);
            let mut conv_s = 0usize;
            for s in 0..80u64 {
                let seed = 820001u64.wrapping_add(s.wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let (l2, linf, ma, _) = solve_generic_maps(svar, &smaps, &eqs, &target, seed, 200);
                if l2 < 1e-11 && ma < 50.0 { conv_s += 1; }
                if l2 < best_s.0 { best_s = (l2, linf, ma, seed); }
            }
            println!(
                "S3 (3 fix-pairs + 3 S3-orbs, rank=24, vars={svar}): conv={conv_s}/80 best_l2={:.3e} linf={:.3e} max_abs={:.3}",
                best_s.0, best_s.1, best_s.2
            );
        } else {
            println!("No signed-permutation S3 involution found normalizing P3.");
        }
    }

    if mode == "sparse" || mode == "all" {
        let maps = build_z3_maps(6, 6);
        let mut tried = 0usize;
        for s in 0..40u64 {
            let seed = 700001u64.wrapping_add(s.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let r = solve_one_z3(6, 6, seed, 200, &maps, &eqs, &target);
            if r.res_l2 < 1e-12 && r.max_term_norm < 25.0 && r.min_chol_diag > 1e-2 {
                tried += 1;
                let (xs, nz, n1, l2, linf) = sparsify_z3_solution(&r.x, 6, 6, &maps, &eqs, &target);
                // Count near-rationals with den <= 12
                let mut near_q = 0usize;
                for &v in &xs {
                    if v.abs() < 1e-10 { near_q += 1; continue; }
                    for d in 1..=12 {
                        let p = (v * (d as f64)).round();
                        if (v - p / (d as f64)).abs() < 1e-7 { near_q += 1; break; }
                    }
                }
                let max_a = xs.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                println!(
                    "sparse#{tried} seed={seed}: zeros={nz}/216 ones={n1} near_Q12={near_q}/216 res_l2={l2:.3e} linf={linf:.3e} max_abs={max_a:.3}"
                );
                if tried >= 8 { break; }
            }
        }
    }
    0
}

/// Build the 88 non-trivial S3-orbit representatives `(a, b, c, target_val, orbit_size)` of {0..7}^3
/// under <P3, P2>, skipping the 32 orbits whose stabilizer contains a sign-reversing element
/// (where every S3-equivariant tensor vanishes identically).
fn build_s3_equations(pi2: [usize; D], s2: [i32; D], target: &[f64; M]) -> Vec<(usize, usize, usize, f64, usize)> {
    // Build all 6 signed permutations g = P2^q * P3^p
    let mut gp = [[0usize; D]; 6];
    let mut gs = [[1i32; D]; 6];
    for i in 0..D {
        let mut idx = i;
        let mut sg = 1i32;
        for p in 0..3 {
            gp[p][i] = idx;
            gs[p][i] = sg;
            gp[3 + p][i] = pi2[idx];
            gs[3 + p][i] = sg * s2[idx];
            sg *= S3[idx];
            idx = PI3[idx];
        }
    }
    let mut seen = [false; M];
    let mut eqs = Vec::with_capacity(88);
    for a in 0..D {
        for b in 0..D {
            for c in 0..D {
                let idx = (a * D + b) * D + c;
                if seen[idx] { continue; }
                let mut sz = 0usize;
                let mut anti_fixed = false;
                for g in 0..6 {
                    let (ta, tb, tc) = (gp[g][a], gp[g][b], gp[g][c]);
                    if ta == a && tb == b && tc == c && gs[g][a] * gs[g][b] * gs[g][c] == -1 {
                        anti_fixed = true;
                    }
                    let id = (ta * D + tb) * D + tc;
                    if !seen[id] { seen[id] = true; sz += 1; }
                }
                if anti_fixed {
                    assert_eq!(target[idx], 0.0, "target nonzero on sign-canceling S3 orbit");
                } else {
                    eqs.push((a, b, c, target[idx], sz));
                }
            }
        }
    }
    assert_eq!(eqs.len(), 88);
    eqs
}

/// Invert a square n x n row-major f64 matrix using Gaussian elimination with partial pivoting.
fn invert_square_f64(a_in: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n { inv[i * n + i] = 1.0; }
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > best { best = v; piv = r; }
        }
        if best < 1e-13 { return None; }
        if piv != col {
            for c in 0..n {
                a.swap(col * n + c, piv * n + c);
                inv.swap(col * n + c, piv * n + c);
            }
        }
        let diag = a[col * n + col];
        for c in 0..n {
            a[col * n + c] /= diag;
            inv[col * n + c] /= diag;
        }
        for r in 0..n {
            if r == col { continue; }
            let f = a[r * n + col];
            if f != 0.0 {
                for c in 0..n {
                    a[r * n + c] -= f * a[col * n + c];
                    inv[r * n + c] -= f * inv[col * n + c];
                }
            }
        }
    }
    Some(inv)
}

/// Pure exact `i128` (zero floating point!) Krawczyk / Banach Fixed-Point verifier for an 88x88
/// S3-equivariant octonion rank-24 square polynomial system.
///
/// Variables `0..108`: each variable k is fixed (`is_free[k] == false`) or free (`is_free[k] == true`,
/// exactly 88 free variables). Center `x0_num[k] / 2^SHIFT_X` (`SHIFT_X = 26`).
/// Approximate inverse `Y[i,k] = y_num[i*88 + k] / 2^SHIFT_Y` (`SHIFT_Y = 16`).
/// Radius `r = 1 / 2^shift_r`.
///
/// Proves in checked exact `i128` arithmetic:
///   1) K = kappa + omega(r) < 1
///   2) eta + K * r <= r
/// which by Banach's Fixed-Point Theorem on B_inf(x0, r) certifies a unique exact real root x*
/// of all 88 S3-orbit equations and therefore all 512 octonion Brent equations over R.
fn verify_krawczyk_exact_i128(
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, i32)],
    x0_num: &[i128],
    is_free: &[bool],
    y_num: &[i128],
    shift_x: u32,
    shift_y: u32,
    shift_r: u32,
) -> Result<(f64, f64, f64, f64), String> {
    const NEQ: usize = 88;
    assert_eq!(eqs.len(), NEQ);
    let free_cols: Vec<usize> = (0..x0_num.len()).filter(|&k| is_free[k]).collect();
    assert_eq!(free_cols.len(), NEQ);
    let mut col_to_free = vec![usize::MAX; x0_num.len()];
    for (idx, &c) in free_cols.iter().enumerate() { col_to_free[c] = idx; }

    let dx: i128 = 1i128 << shift_x;
    let dx2: i128 = dx.checked_mul(dx).ok_or("dx2 overflow")?;
    let dx3: i128 = dx2.checked_mul(dx).ok_or("dx3 overflow")?;
    let dy: i128 = 1i128 << shift_y;
    let dydx2: i128 = dy.checked_mul(dx2).ok_or("dydx2 overflow")?;
    let dr: i128 = 1i128 << shift_r;

    // Precompute exact integer signs {-1, +1} and expanded term entries at x0 (scaled by dx)
    let r = maps.len();
    let mut u0 = vec![[0i128; D]; r];
    let mut v0 = vec![[0i128; D]; r];
    let mut w0 = vec![[0i128; D]; r];
    let mut sgn_i = vec![[[0i128; D]; 3]; r];
    for t in 0..r {
        for m in 0..3 {
            for a in 0..D {
                let sg: i128 = if maps[t].sgn[m][a] > 0.0 { 1 } else { -1 };
                sgn_i[t][m][a] = sg;
            }
        }
        for a in 0..D {
            u0[t][a] = sgn_i[t][0][a] * x0_num[maps[t].var[0][a]];
            v0[t][a] = sgn_i[t][1][a] * x0_num[maps[t].var[1][a]];
            w0[t][a] = sgn_i[t][2][a] * x0_num[maps[t].var[2][a]];
        }
    }

    // 1. Exact F(x0) = f_num / dx^3, exact J(x0) = g_num / dx^2,
    //    and exact Lipschitz row sums sum_j A_{k,j} = a_row[k] / dx, sum_j B_{k,j} = b_row[k]
    let mut f_num = vec![0i128; NEQ];
    let mut g_num = vec![0i128; NEQ * NEQ];
    let mut a_row = vec![0i128; NEQ];
    let mut b_row = vec![0i128; NEQ];
    for (ei, &(a, b, c, tgt)) in eqs.iter().enumerate() {
        let mut f_acc: i128 = -(tgt as i128).checked_mul(dx3).ok_or("tgt*dx3 overflow")?;
        let mut a_acc: i128 = 0;
        let mut b_acc: i128 = 0;
        for t in 0..r {
            let ua = u0[t][a];
            let vb = v0[t][b];
            let wc = w0[t][c];
            let prod = ua.checked_mul(vb).ok_or("uv overflow")?.checked_mul(wc).ok_or("uvw overflow")?;
            f_acc = f_acc.checked_add(prod).ok_or("f_acc overflow")?;

            let vu = maps[t].var[0][a];
            let vv = maps[t].var[1][b];
            let vw = maps[t].var[2][c];
            let fu = col_to_free[vu];
            let fv = col_to_free[vv];
            let fw = col_to_free[vw];

            if fu != usize::MAX {
                let d = sgn_i[t][0][a] * vb.checked_mul(wc).ok_or("vw overflow")?;
                g_num[ei * NEQ + fu] = g_num[ei * NEQ + fu].checked_add(d).ok_or("g overflow")?;
                if fv != usize::MAX { a_acc = a_acc.checked_add(wc.abs()).ok_or("a overflow")?; }
                if fw != usize::MAX { a_acc = a_acc.checked_add(vb.abs()).ok_or("a overflow")?; }
                if fv != usize::MAX && fw != usize::MAX { b_acc = b_acc.checked_add(1).ok_or("b overflow")?; }
            }
            if fv != usize::MAX {
                let d = sgn_i[t][1][b] * ua.checked_mul(wc).ok_or("uw overflow")?;
                g_num[ei * NEQ + fv] = g_num[ei * NEQ + fv].checked_add(d).ok_or("g overflow")?;
                if fu != usize::MAX { a_acc = a_acc.checked_add(wc.abs()).ok_or("a overflow")?; }
                if fw != usize::MAX { a_acc = a_acc.checked_add(ua.abs()).ok_or("a overflow")?; }
                if fu != usize::MAX && fw != usize::MAX { b_acc = b_acc.checked_add(1).ok_or("b overflow")?; }
            }
            if fw != usize::MAX {
                let d = sgn_i[t][2][c] * ua.checked_mul(vb).ok_or("uv overflow")?;
                g_num[ei * NEQ + fw] = g_num[ei * NEQ + fw].checked_add(d).ok_or("g overflow")?;
                if fu != usize::MAX { a_acc = a_acc.checked_add(vb.abs()).ok_or("a overflow")?; }
                if fv != usize::MAX { a_acc = a_acc.checked_add(ua.abs()).ok_or("a overflow")?; }
                if fu != usize::MAX && fv != usize::MAX { b_acc = b_acc.checked_add(1).ok_or("b overflow")?; }
            }
        }
        f_num[ei] = f_acc;
        a_row[ei] = a_acc;
        b_row[ei] = b_acc;
    }

    // 2. Exact eta_num = max_i |sum_k y_num[i,k] * f_num[k]|, so eta = eta_num / (dy * dx^3)
    let mut eta_num: i128 = 0;
    for i in 0..NEQ {
        let mut s: i128 = 0;
        for k in 0..NEQ {
            let term = y_num[i * NEQ + k].checked_mul(f_num[k]).ok_or("y*f overflow")?;
            s = s.checked_add(term).ok_or("yf sum overflow")?;
        }
        eta_num = eta_num.max(s.abs());
    }

    // 3. Exact kappa_num = max_i sum_j |delta_{i,j}*dy*dx^2 - sum_k y_num[i,k]*g_num[k,j]|,
    //    so kappa = kappa_num / (dy * dx^2)
    let mut kappa_num: i128 = 0;
    for i in 0..NEQ {
        let mut row_l1: i128 = 0;
        for j in 0..NEQ {
            let mut s: i128 = 0;
            for k in 0..NEQ {
                let term = y_num[i * NEQ + k].checked_mul(g_num[k * NEQ + j]).ok_or("y*g overflow")?;
                s = s.checked_add(term).ok_or("yg sum overflow")?;
            }
            let diff = if i == j { dydx2.checked_sub(s).ok_or("I-yg overflow")? } else { s.checked_neg().ok_or("neg overflow")? };
            row_l1 = row_l1.checked_add(diff.abs()).ok_or("row_l1 overflow")?;
        }
        kappa_num = kappa_num.max(row_l1);
    }

    // 4. Exact omega(r) <= omega_num / (dy * dx * dr^2):
    //    omega(r) = (1/dy) * max_i sum_k |y_num[i,k]| * (a_row[k]/(dx*dr) + b_row[k]/dr^2)
    //             = (1/(dy*dx*dr^2)) * max_i sum_k |y_num[i,k]| * (a_row[k]*dr + b_row[k]*dx)
    let mut omega_num: i128 = 0;
    for i in 0..NEQ {
        let mut s: i128 = 0;
        for k in 0..NEQ {
            let lip_k = a_row[k].checked_mul(dr).ok_or("a*dr overflow")?
                .checked_add(b_row[k].checked_mul(dx).ok_or("b*dx overflow")?).ok_or("lip_k overflow")?;
            let term = y_num[i * NEQ + k].abs().checked_mul(lip_k).ok_or("|y|*lip overflow")?;
            s = s.checked_add(term).ok_or("omega sum overflow")?;
        }
        omega_num = omega_num.max(s);
    }

    // Exact integer check of the two Banach/Krawczyk inequalities!
    // Common denominator for K = kappa + omega(r):
    //   kappa = kappa_num / (dy * dx^2)
    //   omega = omega_num / (dy * dx * dr^2)
    // Choose shift_r <= shift_x so dx = dr * 2^(shift_x - shift_r), or simply use a common power-of-2 den:
    // Let S = max(2*shift_x, shift_x + 2*shift_r) + shift_y; verify S <= 125!
    let s_kap = shift_y + 2 * shift_x;
    let s_omg = shift_y + shift_x + 2 * shift_r;
    let s_k = s_kap.max(s_omg);
    if s_k > 125 {
        return Err(format!("common K shift {s_k} > 125"));
    }
    let k_den: i128 = 1i128 << s_k;
    let k_num: i128 = kappa_num.checked_shl(s_k - s_kap).ok_or("kap shl overflow")?
        .checked_add(omega_num.checked_shl(s_k - s_omg).ok_or("omg shl overflow")?)
        .ok_or("k_num overflow")?;
    if k_num >= k_den {
        return Err(format!("contraction failed: K = {:.6e} >= 1", (k_num as f64) / (k_den as f64)));
    }
    // Check eta <= (1 - K) * r  <=>  eta_num / 2^(shift_y + 3*shift_x) <= (k_den - k_num) / 2^(s_k + shift_r)
    let s_eta = shift_y + 3 * shift_x;
    let s_rhs = s_k + shift_r;
    let s_tot = s_eta.max(s_rhs);
    if s_tot > 125 {
        return Err(format!("common eta shift {s_tot} > 125"));
    }
    let lhs = eta_num.checked_shl(s_tot - s_eta).ok_or("lhs shl overflow")?;
    let rhs = (k_den - k_num).checked_shl(s_tot - s_rhs).ok_or("rhs shl overflow")?;
    if lhs > rhs {
        return Err(format!(
            "self-map failed: eta={:.6e} > (1-K)*r={:.6e}",
            (eta_num as f64) / ((1u128 << s_eta) as f64),
            ((k_den - k_num) as f64) / ((1u128 << s_rhs) as f64)
        ));
    }

    let eta_f = (eta_num as f64) / (2.0f64.powi(s_eta as i32));
    let kap_f = (kappa_num as f64) / (2.0f64.powi(s_kap as i32));
    let omg_f = (omega_num as f64) / (2.0f64.powi(s_omg as i32));
    let k_f = (k_num as f64) / (2.0f64.powi(s_k as i32));
    Ok((eta_f, kap_f, omg_f, k_f))
}

/// `fmm oct-cert-s3 [--out CERT_PATH]`: finds a sparse S3-equivariant rank-24 octonion solution
/// (88 equations in 108 variables, pinning 20 variables to exact integers {0, 1}), runs a pure
/// exact `checked_i128` Krawczyk/Banach Fixed-Point proof (zero floating-point trust!), and
/// optionally writes the self-contained exact certificate file.
pub fn cert_s3_main(args: &[String]) -> i32 {
    if let Err(e) = verify_p3_automorphism() {
        eprintln!("oct-cert-s3: {e}");
        return 2;
    }
    let mut out_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--out" && i + 1 < args.len() {
            out_path = Some(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    let Some((pi2, s2)) = find_s3_involution() else {
        eprintln!("oct-cert-s3: no S3 involution found");
        return 2;
    };
    let target = oct_dense();
    let eqs_f = build_s3_equations(pi2, s2, &target);
    let eqs_i: Vec<(usize, usize, usize, i32)> = eqs_f.iter().map(|&(a, b, c, t, _)| (a, b, c, t.round() as i32)).collect();
    // Unweighted equations for square Newton/Krawczyk
    let eqs_u: Vec<(usize, usize, usize, f64, usize)> = eqs_f.iter().map(|&(a, b, c, t, _)| (a, b, c, t, 1)).collect();
    let (maps, n_var) = build_s3_maps(pi2, s2, 3, 3);
    assert_eq!(n_var, 108);
    assert_eq!(maps.len(), 24);

    // Search for well-conditioned S3 rank-24 solution
    let mut best_x: Option<Vec<f64>> = None;
    let mut best_norm = f64::INFINITY;
    let mut best_seed = 0u64;
    for s in 0..80u64 {
        let seed = 820001u64.wrapping_add(s.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (l2, _linf, ma, x) = solve_generic_maps(n_var, &maps, &eqs_u, &target, seed, 220);
        if l2 < 1e-12 && ma < best_norm {
            best_norm = ma;
            best_x = Some(x);
            best_seed = seed;
        }
    }
    let Some(mut x) = best_x else {
        eprintln!("oct-cert-s3: no S3 rank-24 solution converged");
        return 1;
    };
    println!("S3 rank-24 converged seed={best_seed} max_abs={best_norm:.4}");

    // Gauge-fix 12 coords (largest entry in u and v of each of the 6 generators -> exact +1.0)
    let mut is_free = vec![true; n_var];
    let mut gauge_pin = |base: usize, len: usize| {
        for m in 0..2 {
            let mut bi = 0;
            let mut bv = 0.0;
            for j in 0..len {
                let a = x[base + m * len + j].abs();
                if a > bv { bv = a; bi = j; }
            }
            let sc = x[base + m * len + bi];
            for j in 0..len { x[base + m * len + j] /= sc; }
            for j in 0..len { x[base + 2 * len + j] *= sc; }
            x[base + m * len + bi] = 1.0;
            is_free[base + m * len + bi] = false;
        }
    };
    for j in 0..3 { gauge_pin(j * 12, 4); }
    for k in 0..3 { gauge_pin(36 + k * 24, 8); }

    // Greedily pin 8 more geometric coordinates to exact 0.0 (reducing 96 -> 88 free variables!)
    const NEQ: usize = 88;
    let mut res = vec![0.0f64; NEQ];
    let mut jac = vec![0.0f64; NEQ * n_var];
    let mut g = vec![0.0f64; NEQ * NEQ];
    let mut y = vec![0.0f64; NEQ];
    let retract = |xv: &mut [f64], free_mask: &[bool], res: &mut [f64], jac: &mut [f64], g: &mut [f64], y: &mut [f64]| -> bool {
        let free: Vec<usize> = (0..n_var).filter(|&c| free_mask[c]).collect();
        for _ in 0..12 {
            let sq = eval_z3_res_and_jac(xv, &maps, &eqs_u, res, Some(jac));
            for i in 0..NEQ {
                let ri = i * n_var;
                for j in 0..=i {
                    let rj = j * n_var;
                    let mut s = 0.0;
                    for &c in &free { s += jac[ri + c] * jac[rj + c]; }
                    g[i * NEQ + j] = s;
                    g[j * NEQ + i] = s;
                }
            }
            if !cholesky(g, NEQ) { return false; }
            let min_d = (0..NEQ).map(|i| g[i * NEQ + i]).fold(f64::INFINITY, f64::min);
            if min_d < 1e-4 { return false; }
            for i in 0..NEQ { y[i] = -res[i]; }
            cholesky_solve(g, NEQ, y);
            for &c in &free {
                let mut d = 0.0;
                for i in 0..NEQ { d += jac[i * n_var + c] * y[i]; }
                xv[c] += d;
            }
            if sq < 1e-29 { break; }
        }
        eval_z3_res_and_jac(xv, &maps, &eqs_u, res, None) < 1e-26
    };

    for _ in 0..8 {
        let mut free: Vec<usize> = (0..n_var).filter(|&c| is_free[c]).collect();
        free.sort_by(|&a, &b| x[a].abs().partial_cmp(&x[b].abs()).unwrap());
        let mut ok_any = false;
        for &c in free.iter().take(16) {
            let mut fm = is_free.clone();
            fm[c] = false;
            let mut xt = x.clone();
            let v0 = xt[c];
            let mut ok = true;
            for step in 1..=4 {
                xt[c] = v0 * (1.0 - (step as f64) / 4.0);
                if !retract(&mut xt, &fm, &mut res, &mut jac, &mut g, &mut y) { ok = false; break; }
            }
            if ok && xt.iter().map(|v| v.abs()).fold(0.0f64, f64::max) < 15.0 {
                x = xt;
                is_free = fm;
                ok_any = true;
                break;
            }
        }
        if !ok_any {
            // Fall back to pinning smallest-magnitude free coordinate to its nearest 1/16 rational!
            let c = free[0];
            let target_q = (x[c] * 16.0).round() / 16.0;
            let mut fm = is_free.clone();
            fm[c] = false;
            let mut xt = x.clone();
            xt[c] = target_q;
            if retract(&mut xt, &fm, &mut res, &mut jac, &mut g, &mut y) {
                x = xt;
                is_free = fm;
            } else {
                eprintln!("oct-cert-s3: failed to pin coordinate {c}");
                return 1;
            }
        }
    }

    let free_cols: Vec<usize> = (0..n_var).filter(|&c| is_free[c]).collect();
    assert_eq!(free_cols.len(), NEQ);
    let n_zeros = x.iter().filter(|&&v| v == 0.0).count();
    let n_ones = x.iter().filter(|&&v| v == 1.0).count();
    let (l2, linf) = eval_z3_full512_linf(&x, &maps, &target);
    println!("Pinned 88x88 square S3 system: zeros={n_zeros} ones={n_ones} res_l2={l2:.3e} linf={linf:.3e}");

    // Build exact 88x88 Jacobian at x and invert in f64
    eval_z3_res_and_jac(&x, &maps, &eqs_u, &mut res, Some(&mut jac));
    let mut jsq = vec![0.0f64; NEQ * NEQ];
    for r in 0..NEQ {
        for (ci, &c) in free_cols.iter().enumerate() {
            jsq[r * NEQ + ci] = jac[r * n_var + c];
        }
    }
    let Some(y_inv) = invert_square_f64(&jsq, NEQ) else {
        eprintln!("oct-cert-s3: Jacobian inversion failed");
        return 1;
    };

    // Quantize x0 to 2^-26 and Y to 2^-16, then run pure exact checked_i128 Krawczyk verifier!
    const SHIFT_X: u32 = 26;
    const SHIFT_Y: u32 = 16;
    let dx_f = (1u64 << SHIFT_X) as f64;
    let dy_f = (1u64 << SHIFT_Y) as f64;
    let x0_num: Vec<i128> = x.iter().map(|&v| (v * dx_f).round() as i128).collect();
    let y_num: Vec<i128> = y_inv.iter().map(|&v| (v * dy_f).round() as i128).collect();

    let mut certified = None;
    for shift_r in [22u32, 20, 18, 16] {
        match verify_krawczyk_exact_i128(&maps, &eqs_i, &x0_num, &is_free, &y_num, SHIFT_X, SHIFT_Y, shift_r) {
            Ok((eta, kap, omg, k)) => {
                println!(
                    "EXACT i128 KRAWCZYK PROOF PASSED (r = 2^-{shift_r} = {:.3e}): eta={eta:.3e} kappa={kap:.3e} omega(r)={omg:.3e} K={k:.6e} < 1, (1-K)*r/eta={:.1}x",
                    2.0f64.powi(-(shift_r as i32)),
                    (1.0 - k) * 2.0f64.powi(-(shift_r as i32)) / eta.max(1e-30)
                );
                certified = Some((shift_r, eta, kap, omg, k));
                break;
            }
            Err(e) => println!("  shift_r={shift_r}: {e}"),
        }
    }
    let Some((shift_r, eta, kap, omg, k)) = certified else {
        eprintln!("oct-cert-s3: Krawczyk certification failed");
        return 1;
    };

    if let Some(path) = out_path {
        let mut s = format!(
            "# Exact i128 Krawczyk / Banach Fixed-Point Certificate for R_R(Octonion) <= 24\n\
             # Group: S3 = <P3, P2> < PSL(2,7) < G2 = Aut(O)\n\
             # PI3={PI3:?} S3={S3:?}\n\
             # PI2={pi2:?} S2={s2:?}\n\
             # Ansatz: 3 P2-pairs in Fix(P3) (6 terms) + 3 S3-orbits of size 6 (18 terms) = 24 rank-1 terms\n\
             # Variables: 108 total (20 pinned exact integers: {n_ones} ones, {n_zeros} zeros; 88 free)\n\
             # Equations: 88 S3-orbit representatives (implies all 512 Brent equations identically)\n\
             # shift_x={SHIFT_X} shift_y={SHIFT_Y} shift_r={shift_r}\n\
             # Verified exact i128 bounds: eta={eta:.6e} kappa={kap:.6e} omega={omg:.6e} K={k:.6e} < 1\n\
             # seed={best_seed}\n"
        );
        s.push_str("FREE_MASK:");
        for &f in &is_free { s.push(if f { '1' } else { '0' }); }
        s.push('\n');
        s.push_str("X0_NUM:");
        s.push_str(&x0_num.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        s.push('\n');
        for row in 0..NEQ {
            let line = y_num[row * NEQ..(row + 1) * NEQ].iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
            s.push_str(&format!("Y{row}: {line}\n"));
        }
        if let Err(e) = std::fs::write(&path, s) {
            eprintln!("oct-cert-s3: write {path}: {e}");
            return 2;
        }
        println!("Wrote exact self-contained certificate to {path}");
    }
    0
}

/// Standalone pure-exact `checked_i128` verifier for an `oct_r24_s3_krawczyk.cert.txt` file:
/// `fmm oct-verify-cert CERT_PATH`
/// Re-checks P3 & P2 group/automorphism axioms on OCTO_SIGN, verifies all 512 tensor entries are
/// partitioned into 32 sign-canceling zero orbits + 88 active orbits, verifies exact S3-equivariance
/// of the 24-term ansatz, and runs the pure `checked_i128` Krawczyk/Banach contraction proof.
pub fn verify_cert_s3_main(args: &[String]) -> i32 {
    let [path] = args else {
        eprintln!("usage: fmm oct-verify-cert CERT_PATH");
        return 2;
    };
    let run = || -> Result<String, String> {
        verify_p3_automorphism()?;
        let (pi2, s2) = find_s3_involution().ok_or("S3 involution P2 not found")?;
        // Independently verify all 64 pairs for P2 and P2*P3*P2 = P3^2
        for i in 0..D {
            if pi2[pi2[i]] != i || s2[i] * s2[pi2[i]] != 1 {
                return Err("P2^2 != I".into());
            }
            for j in 0..D {
                let k = i ^ j;
                if pi2[k] != (pi2[i] ^ pi2[j])
                    || fmm::scheme::OCTO_SIGN[i][j] * s2[k] != s2[i] * s2[j] * fmm::scheme::OCTO_SIGN[pi2[i]][pi2[j]]
                {
                    return Err(format!("P2 fails automorphism at ({i},{j})"));
                }
            }
        }

        let txt = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut shift_x: Option<u32> = None;
        let mut shift_y: Option<u32> = None;
        let mut shift_r: Option<u32> = None;
        let mut is_free: Option<Vec<bool>> = None;
        let mut x0_num: Option<Vec<i128>> = None;
        let mut y_rows: Vec<Vec<i128>> = vec![Vec::new(); 88];

        for line in txt.lines() {
            let l = line.trim();
            if let Some(rest) = l.strip_prefix("# shift_x=") {
                for tok in rest.split_whitespace() {
                    if let Some(v) = tok.strip_prefix("shift_y=") { shift_y = v.parse().ok(); }
                    else if let Some(v) = tok.strip_prefix("shift_r=") { shift_r = v.parse().ok(); }
                    else if shift_x.is_none() { shift_x = tok.parse().ok(); }
                }
            } else if let Some(rest) = l.strip_prefix("FREE_MASK:") {
                is_free = Some(rest.chars().map(|c| c == '1').collect());
            } else if let Some(rest) = l.strip_prefix("X0_NUM:") {
                let vals: Result<Vec<i128>, _> = rest.split(',').map(|s| s.trim().parse::<i128>()).collect();
                x0_num = Some(vals.map_err(|e| format!("bad X0_NUM: {e}"))?);
            } else if let Some(rest) = l.strip_prefix('Y') {
                if let Some((idx_s, body)) = rest.split_once(':') {
                    let row: usize = idx_s.trim().parse().map_err(|e| format!("bad Y row: {e}"))?;
                    if row >= 88 { return Err(format!("Y row {row} >= 88")); }
                    let vals: Result<Vec<i128>, _> = body.split(',').map(|s| s.trim().parse::<i128>()).collect();
                    y_rows[row] = vals.map_err(|e| format!("bad Y{row}: {e}"))?;
                }
            }
        }
        let (sx, sy, sr) = (
            shift_x.ok_or("missing shift_x")?,
            shift_y.ok_or("missing shift_y")?,
            shift_r.ok_or("missing shift_r")?,
        );
        let is_free = is_free.ok_or("missing FREE_MASK")?;
        let x0_num = x0_num.ok_or("missing X0_NUM")?;
        if is_free.len() != 108 || x0_num.len() != 108 {
            return Err(format!("expected 108 vars, got {}/{}", is_free.len(), x0_num.len()));
        }
        let mut y_num = Vec::with_capacity(88 * 88);
        for (r, row) in y_rows.iter().enumerate() {
            if row.len() != 88 { return Err(format!("Y{r} has {} cols != 88", row.len())); }
            y_num.extend_from_slice(row);
        }

        let target = oct_dense();
        let eqs_f = build_s3_equations(pi2, s2, &target);
        let eqs_i: Vec<(usize, usize, usize, i32)> = eqs_f.iter().map(|&(a, b, c, t, _)| (a, b, c, t.round() as i32)).collect();
        let (maps, n_var) = build_s3_maps(pi2, s2, 3, 3);
        assert_eq!(n_var, 108);
        assert_eq!(maps.len(), 24);

        // Deterministic symbolic S3-equivariance check:
        // Verify that both generators g in {P3, P2} act as exact bijections on the 24 term maps
        // up to factor signs (su, sv, sw) in {-1, +1}^3 with su * sv * sw == +1.
        // This proves symbolically that T(x) is S3-invariant for ALL x in R^108 (not merely at x0).
        let apply_gen_map = |pi: [usize; D], sgn_g: [i32; D], mp: &Z3TermMap| -> ([[usize; D]; 3], [[i32; D]; 3]) {
            // (g * v)[pi[i]] = sgn_g[i] * v[i]  =>  (g * v)[dst] = sgn_g[src] * v[src] where pi[src] == dst
            let mut inv_p = [0usize; D];
            for i in 0..D { inv_p[pi[i]] = i; }
            let mut var = [[0usize; D]; 3];
            let mut sgn = [[0i32; D]; 3];
            for m in 0..3 {
                for dst in 0..D {
                    let src = inv_p[dst];
                    var[m][dst] = mp.var[m][src];
                    let ms = if mp.sgn[m][src] > 0.0 { 1 } else if mp.sgn[m][src] < 0.0 { -1 } else { 0 };
                    sgn[m][dst] = sgn_g[src] * ms;
                }
            }
            (var, sgn)
        };
        for (gname, pi_g, sgn_g) in [("P3", PI3, S3), ("P2", pi2, s2)] {
            let mut used = [false; 24];
            for (t, mp) in maps.iter().enumerate() {
                let (gv, gs) = apply_gen_map(pi_g, sgn_g, mp);
                let mut matched = None;
                for (t2, mp2) in maps.iter().enumerate() {
                    if used[t2] { continue; }
                    // Check if for each mode m, (gv[m], gs[m]) == +- (mp2.var[m], mp2.sgn[m])
                    let mut mode_sgn = [0i32; 3];
                    let mut ok = true;
                    for m in 0..3 {
                        let mut ms = 0i32;
                        for a in 0..D {
                            let s2a = if mp2.sgn[m][a] > 0.0 { 1 } else if mp2.sgn[m][a] < 0.0 { -1 } else { 0 };
                            if gs[m][a] == 0 && s2a == 0 { continue; }
                            if gv[m][a] != mp2.var[m][a] || gs[m][a] == 0 || s2a == 0 { ok = false; break; }
                            let rel = gs[m][a] * s2a;
                            if ms == 0 { ms = rel; } else if ms != rel { ok = false; break; }
                        }
                        if !ok || ms == 0 { ok = false; break; }
                        mode_sgn[m] = ms;
                    }
                    if ok && mode_sgn[0] * mode_sgn[1] * mode_sgn[2] == 1 {
                        matched = Some(t2);
                        break;
                    }
                }
                let Some(t2) = matched else {
                    return Err(format!("symbolic S3-equivariance failed for {gname} on term {t}"));
                };
                used[t2] = true;
            }
        }
        // Verify exact partition of all 512 tensor coordinates into 88 active + 32 anti-fixed orbits
        let active_cover: usize = eqs_f.iter().map(|e| e.4).sum();
        if active_cover + 32 != M {
            // Count exact anti-fixed orbit size to be certain active + anti_fixed == 512
            let mut gp = [[0usize; D]; 6];
            let mut gs = [[1i32; D]; 6];
            for i in 0..D {
                let mut idx = i;
                let mut sg = 1i32;
                for p in 0..3 {
                    gp[p][i] = idx; gs[p][i] = sg;
                    gp[3 + p][i] = pi2[idx]; gs[3 + p][i] = sg * s2[idx];
                    sg *= S3[idx]; idx = PI3[idx];
                }
            }
            let mut seen = [false; M];
            let mut anti_entries = 0usize;
            for a in 0..D {
                for b in 0..D {
                    for c in 0..D {
                        let idx = (a * D + b) * D + c;
                        if seen[idx] { continue; }
                        let mut sz = 0usize;
                        let mut anti = false;
                        for g in 0..6 {
                            let (ta, tb, tc) = (gp[g][a], gp[g][b], gp[g][c]);
                            if ta == a && tb == b && tc == c && gs[g][a] * gs[g][b] * gs[g][c] == -1 { anti = true; }
                            let id = (ta * D + tb) * D + tc;
                            if !seen[id] { seen[id] = true; sz += 1; }
                        }
                        if anti { anti_entries += sz; }
                    }
                }
            }
            if active_cover + anti_entries != M {
                return Err(format!("orbit coverage mismatch: {active_cover} + {anti_entries} != {M}"));
            }
        }

        let (eta, kap, omg, k) = verify_krawczyk_exact_i128(&maps, &eqs_i, &x0_num, &is_free, &y_num, sx, sy, sr)?;
        let r_f = 2.0f64.powi(-(sr as i32));
        Ok(format!(
            "VERIFIED EXACT i128 KRAWCZYK CERTIFICATE {path}: R_R(Octonion) <= 24 (S3-equivariant, 88 eqs -> 512 Brent eqs, r=2^-{sr}={r_f:.3e}, eta={eta:.3e}, kappa={kap:.3e}, omega={omg:.3e}, K={k:.6e} < 1, margin={:.1}x)",
            (1.0 - k) * r_f / eta.max(1e-30)
        ))
    };
    match run() {
        Ok(msg) => { println!("{msg}"); 0 }
        Err(e) => { eprintln!("oct-verify-cert FAILED: {e}"); 1 }
    }
}

/// Quick probe of S3-equivariant octonion rank 23, 22, 21 using all 4 P2-eigenvalue types of
/// S3-fixed rank-1 terms (`+++`, `+--`, `-+-`, `--+`) plus P2-pairs and S3-orbits.
pub fn s3_probe_main(_args: &[String]) -> i32 {
    if let Err(e) = verify_p3_automorphism() { eprintln!("{e}"); return 2; }
    let Some((pi2, s2)) = find_s3_involution() else { return 2; };
    let target = oct_dense();
    let eqs_f = build_s3_equations(pi2, s2, &target);
    let eqs_u: Vec<(usize, usize, usize, f64, usize)> = eqs_f.iter().map(|&(a, b, c, t, _)| (a, b, c, t, 1)).collect();

    // S3-fixed 1-term types in Fix(P3):
    //   even (+1 under P2): span(e0, e1) -> [c0, c1, 0, 0, 0, 0, 0, 0]
    //   odd  (-1 under P2): span(e2+e4+e6, e3+e5-e7) -> [0, 0, c0, c1, c0, c1, c0, -c1]
    let build_combo = |fix_types: &[[bool; 3]], n_pairs: usize, n_orbs: usize| -> (Vec<Z3TermMap>, usize) {
        let (mut maps, mut nv) = build_s3_maps(pi2, s2, n_pairs, n_orbs);
        for &ft in fix_types {
            let base = nv;
            nv += 6;
            let (mut v, mut s) = ([[0usize; D]; 3], [[0.0f64; D]; 3]);
            for m in 0..3 {
                if ft[m] {
                    // even (+1): e0, e1
                    v[m][0] = base + m * 2;     s[m][0] = 1.0;
                    v[m][1] = base + m * 2 + 1; s[m][1] = 1.0;
                    for a in 2..D { v[m][a] = base + m * 2; s[m][a] = 0.0; }
                } else {
                    // odd (-1): e2+e4+e6, e3+e5-e7
                    v[m][0] = base + m * 2; s[m][0] = 0.0;
                    v[m][1] = base + m * 2; s[m][1] = 0.0;
                    v[m][2] = base + m * 2;     s[m][2] = 1.0;
                    v[m][4] = base + m * 2;     s[m][4] = 1.0;
                    v[m][6] = base + m * 2;     s[m][6] = 1.0;
                    v[m][3] = base + m * 2 + 1; s[m][3] = 1.0;
                    v[m][5] = base + m * 2 + 1; s[m][5] = 1.0;
                    v[m][7] = base + m * 2 + 1; s[m][7] = -1.0;
                }
            }
            maps.push(Z3TermMap { var: v, sgn: s });
        }
        (maps, nv)
    };

    const PPP: [bool; 3] = [true, true, true];
    const PMM: [bool; 3] = [true, false, false];
    const MPM: [bool; 3] = [false, true, false];
    const MMP: [bool; 3] = [false, false, true];

    let configs: &[(&str, &[[bool; 3]], usize, usize)] = &[
        ("r23: 1(+++)+2p+3o", &[PPP], 2, 3),
        ("r23: 1(+--)+2p+3o", &[PMM], 2, 3),
        ("r23: 1(--+)+2p+3o", &[MMP], 2, 3),
        ("r23: 3(+++,+-,-+)+1p+3o", &[PPP, PMM, MPM], 1, 3),
        ("r22: 0+2p+3o", &[], 2, 3),
        ("r22: 2(+++,--+)+1p+3o", &[PPP, MMP], 1, 3),
        ("r22: 4(all4)+0p+3o", &[PPP, PMM, MPM, MMP], 0, 3),
        ("r24: 2(+++,--+)+2p+3o", &[PPP, MMP], 2, 3),
        ("r24: 4(all4)+1p+3o", &[PPP, PMM, MPM, MMP], 1, 3),
    ];
    for &(label, fts, np, no) in configs {
        let (maps, nv) = build_combo(fts, np, no);
        let mut conv = 0usize;
        let mut best_l2 = f64::INFINITY;
        let mut best_ma = 0.0f64;
        for s in 0..40u64 {
            let seed = 850001u64.wrapping_add(s.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (l2, _linf, ma, _) = solve_generic_maps(nv, &maps, &eqs_u, &target, seed, 180);
            if l2 < 1e-11 && ma < 50.0 { conv += 1; }
            if l2 < best_l2 { best_l2 = l2; best_ma = ma; }
        }
        println!("{label:<24} rank={} vars={nv:<3} conv={conv}/40 best_l2={best_l2:.3e} max_abs={best_ma:.3}", maps.len());
    }
    0
}

// ================================================================================================
// Higher-symmetry octonion rank-24 probe (`fmm oct-sym-probe`) and S3 8D manifold rationality /
// sparsification hunter (`fmm oct-s3-rat`):
//   1. Works on the exact cyclically-symmetric octonion trilinear form
//        T_tilde(a, b, c) = kappa(c) * T_O(a, b, c),  kappa = [1, -1, -1, -1, -1, -1, -1, -1],
//      which is invariant under Aut_pm(O) x S3_mode (including C3_mode cyclic mode permutations
//      and transpose-conjugation!).
//   2. Explores Z3 x C3_mode, S3 x C3_mode, D6 = S3 x <tau>, D6 x C3_mode, A4 = V4 x| C3,
//      S4 = V4 x| S3, S4 x C3_mode, and S4 x <tau>.
//   3. Runs full-96-free-variable projected log-sparsity + rational-grid flow along the certified
//      8D S3 rank-24 variety, with overdetermined LM snapping, exact rational Q recognition +
//      verification (`mismatches=0`), and quadratic field Q(sqrt(d)) detection.
// ================================================================================================

const KAP_I: [i32; D] = [1, -1, -1, -1, -1, -1, -1, -1];
const KAP_F: [f64; D] = [1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0];

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SymElem {
    /// Spatial automorphism: e_i -> s[i] * e_{pi[i]} (must fix e_0 with sign +1).
    pi: [usize; D],
    s: [i32; D],
    /// Mode permutation on T_tilde: new mode `m` reads from old mode `mp[m]`.
    /// Odd mode permutations automatically multiply all 3 modes by `KAP_I` (conjugation).
    mp: [usize; 3],
}

impl SymElem {
    fn id() -> Self {
        Self { pi: [0, 1, 2, 3, 4, 5, 6, 7], s: [1; D], mp: [0, 1, 2] }
    }
    fn is_odd_mp(&self) -> bool {
        matches!(self.mp, [1, 0, 2] | [0, 2, 1] | [2, 1, 0])
    }
    fn mul(&self, rhs: &Self) -> Self {
        let mut pi = [0usize; D];
        let mut s = [0i32; D];
        for i in 0..D {
            let j = rhs.pi[i];
            pi[i] = self.pi[j];
            s[i] = rhs.s[i] * self.s[j];
        }
        // Apply rhs then self to a tensor: new mode m reads from self.mp[m], which in rhs came from rhs.mp[self.mp[m]].
        let mp = [rhs.mp[self.mp[0]], rhs.mp[self.mp[1]], rhs.mp[self.mp[2]]];
        Self { pi, s, mp }
    }
    /// Action on a tensor coordinate `(a, b, c)` of T_tilde: returns `(ta, tb, tc, sign)`.
    fn act_coord(&self, c: [usize; 3]) -> ([usize; 3], i32) {
        let mut out = [0usize; 3];
        let mut sg = 1i32;
        let odd = self.is_odd_mp();
        for m in 0..3 {
            let src_idx = c[self.mp[m]];
            out[m] = self.pi[src_idx];
            sg *= self.s[src_idx];
            if odd { sg *= KAP_I[out[m]]; }
        }
        (out, sg)
    }
    /// Apply `self` to a `Z3TermMap` (in T_tilde coordinates).
    fn act_map(&self, base: &Z3TermMap) -> Z3TermMap {
        let mut inv_p = [0usize; D];
        for i in 0..D { inv_p[self.pi[i]] = i; }
        let odd = self.is_odd_mp();
        let mut var = [[0usize; D]; 3];
        let mut sgn = [[0.0f64; D]; 3];
        for m in 0..3 {
            let src_m = self.mp[m];
            for dst in 0..D {
                let src = inv_p[dst];
                var[m][dst] = base.var[src_m][src];
                let mut f = (self.s[src] as f64) * base.sgn[src_m][src];
                if odd { f *= KAP_F[dst]; }
                sgn[m][dst] = f;
            }
        }
        Z3TermMap { var, sgn }
    }
}

fn generate_group(gens: &[SymElem]) -> Vec<SymElem> {
    let mut grp = vec![SymElem::id()];
    let mut head = 0;
    while head < grp.len() {
        let cur = grp[head];
        head += 1;
        for g in gens {
            let nxt = g.mul(&cur);
            if !grp.contains(&nxt) {
                grp.push(nxt);
                assert!(grp.len() <= 2048, "group too large");
            }
        }
    }
    grp
}

fn oct_tilde_dense() -> [f64; M] {
    let t = oct_dense();
    let mut tt = [0.0f64; M];
    for a in 0..D {
        for b in 0..D {
            for c in 0..D {
                tt[(a * D + b) * D + c] = KAP_F[c] * t[(a * D + b) * D + c];
            }
        }
    }
    tt
}

fn verify_group_on_tilde(grp: &[SymElem], tt: &[f64; M]) -> Result<(), String> {
    for (gi, g) in grp.iter().enumerate() {
        for a in 0..D {
            for b in 0..D {
                for c in 0..D {
                    let v = tt[(a * D + b) * D + c];
                    let (t, sg) = g.act_coord([a, b, c]);
                    let v2 = tt[(t[0] * D + t[1]) * D + t[2]];
                    if ((sg as f64) * v - v2).abs() > 1e-12 {
                        return Err(format!("group elem {gi} fails T_tilde invariance at ({a},{b},{c})"));
                    }
                }
            }
        }
    }
    Ok(())
}

fn build_group_equations(grp: &[SymElem], tt: &[f64; M]) -> Vec<(usize, usize, usize, f64, usize)> {
    let mut seen = [false; M];
    let mut eqs = Vec::new();
    for a in 0..D {
        for b in 0..D {
            for c in 0..D {
                let idx = (a * D + b) * D + c;
                if seen[idx] { continue; }
                let mut _sz = 0usize;
                let mut anti = false;
                for g in grp {
                    let (t, sg) = g.act_coord([a, b, c]);
                    if t == [a, b, c] && sg == -1 { anti = true; }
                    let id = (t[0] * D + t[1]) * D + t[2];
                    if !seen[id] { seen[id] = true; _sz += 1; }
                }
                if anti {
                    assert!(tt[idx].abs() < 1e-12, "T_tilde nonzero on anti-fixed orbit ({a},{b},{c})");
                } else {
                    eqs.push((a, b, c, tt[idx], 1)); // unweighted for uniform LM conditioning
                }
            }
        }
    }
    eqs
}

/// Deduplicate an orbit of `Z3TermMap`s generated by acting with `grp` on `seed_map`,
/// collapsing duplicates that match up to an overall mode sign flip `su*sv*sw == +1`.
fn orbit_of_map(grp: &[SymElem], seed_map: &Z3TermMap) -> Vec<Z3TermMap> {
    let mut out: Vec<Z3TermMap> = Vec::new();
    for g in grp {
        let cand = g.act_map(seed_map);
        let dup = out.iter().any(|ex| {
            let mut prod_s = 1i32;
            for m in 0..3 {
                let mut ms = 0i32;
                for a in 0..D {
                    let s1 = cand.sgn[m][a];
                    let s2 = ex.sgn[m][a];
                    if s1 == 0.0 && s2 == 0.0 { continue; }
                    if s1 == 0.0 || s2 == 0.0 || cand.var[m][a] != ex.var[m][a] { return false; }
                    let rel = if (s1 > 0.0) == (s2 > 0.0) { 1 } else { -1 };
                    if ms == 0 { ms = rel; } else if ms != rel { return false; }
                }
                if ms == 0 { return false; }
                prod_s *= ms;
            }
            prod_s == 1
        });
        if !dup {
            out.push(cand);
        }
    }
    out
}

/// Continued-fraction best rational approximation `p/q` with `1 <= q <= max_den`.
fn approx_rational(x: f64, max_den: i64, tol: f64) -> Option<(i64, i64)> {
    if !x.is_finite() { return None; }
    if x.abs() < tol { return Some((0, 1)); }
    let sign = if x < 0.0 { -1i64 } else { 1i64 };
    let ax = x.abs();
    let (mut p0, mut q0) = (0i64, 1i64);
    let (mut p1, mut q1) = (1i64, 0i64);
    let mut r = ax;
    let mut best: Option<(i64, i64, f64)> = None;
    for _ in 0..32 {
        let a = r.floor();
        if a > 1e12 { break; }
        let ai = a as i64;
        let p2 = match ai.checked_mul(p1).and_then(|v| v.checked_add(p0)) { Some(v) => v, None => break };
        let q2 = match ai.checked_mul(q1).and_then(|v| v.checked_add(q0)) { Some(v) => v, None => break };
        if q2 > max_den { break; }
        let err = (ax - (p2 as f64) / (q2 as f64)).abs();
        if best.is_none_or(|b| err < b.2) { best = Some((sign * p2, q2, err)); }
        if err < tol { return Some((sign * p2, q2)); }
        let frac = r - a;
        if frac < 1e-13 { break; }
        r = 1.0 / frac;
        p0 = p1; q0 = q1; p1 = p2; q1 = q2;
    }
    best.and_then(|(p, q, err)| if err < tol { Some((p, q)) } else { None })
}

/// Check if `x` is close to a root of `a*x^2 + b*x + c = 0` with `1 <= a <= max_c`, `|b|,|c| <= max_c`.
/// Returns `(a, b, c, disc_squarefree)` for the smallest-height quadratic match.
fn approx_quadratic(x: f64, max_c: i64, tol: f64) -> Option<(i64, i64, i64, i64)> {
    let mut best: Option<(i64, i64, i64, i64, i64)> = None;
    let x2 = x * x;
    for a in 1..=max_c {
        for b in -max_c..=max_c {
            let cf = -(a as f64 * x2 + b as f64 * x);
            let c = cf.round() as i64;
            if c.abs() > max_c { continue; }
            let val = (a as f64) * x2 + (b as f64) * x + (c as f64);
            let deriv = (2.0 * (a as f64) * x + (b as f64)).abs().max(1.0);
            if val.abs() / deriv < tol {
                let disc = b * b - 4 * a * c;
                if disc <= 0 { continue; }
                // Squarefree part of disc
                let mut sf = disc;
                let mut k = 2i64;
                while k * k <= sf {
                    while sf % (k * k) == 0 { sf /= k * k; }
                    k += 1;
                }
                let h = a + b.abs() + c.abs();
                if best.is_none_or(|prev| h < prev.4) {
                    best = Some((a, b, c, sf, h));
                }
            }
        }
    }
    best.map(|(a, b, c, sf, _)| (a, b, c, sf))
}

/// Analyze algebraic structure (zeros, rationals, quadratic fields) of a converged parameter vector,
/// and if ALL entries are rational, verify the expanded 24-term octonion scheme in exact `i128`!
fn analyze_and_verify_solution(
    label: &str,
    x: &[f64],
    maps: &[Z3TermMap],
    is_tilde: bool,
    save_dir: Option<&str>,
) {
    let mut n_zero = 0usize;
    let mut n_rat12 = 0usize;
    let mut n_rat1000 = 0usize;
    let mut rats: Vec<(i64, i64)> = Vec::with_capacity(x.len());
    let mut all_rat = true;
    let mut quad_sf: std::collections::BTreeMap<i64, usize> = std::collections::BTreeMap::new();
    for &v in x {
        if v.abs() < 1e-9 {
            n_zero += 1;
            n_rat12 += 1;
            n_rat1000 += 1;
            rats.push((0, 1));
            continue;
        }
        if let Some((p, q)) = approx_rational(v, 12, 1e-7) {
            n_rat12 += 1;
            n_rat1000 += 1;
            rats.push((p, q));
        } else if let Some((p, q)) = approx_rational(v, 1000, 1e-8) {
            n_rat1000 += 1;
            rats.push((p, q));
        } else {
            all_rat = false;
            if let Some((_, _, _, sf)) = approx_quadratic(v, 24, 1e-8) {
                *quad_sf.entry(sf).or_insert(0) += 1;
            }
        }
    }
    let top_q: Vec<String> = quad_sf.iter().filter(|&(&sf, &c)| sf > 1 && c >= 2).map(|(sf, c)| format!("sqrt({sf}):{c}")).collect();
    println!(
        "  [ANALYZE {label}] vars={} zeros={n_zero} rat12={n_rat12} rat1000={n_rat1000} quad=[{}]",
        x.len(),
        top_q.join(", ")
    );
    if all_rat {
        // Exact i128 verification against all 512 entries of OCTO_SIGN!
        fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
            a = a.abs(); b = b.abs();
            while b != 0 { let t = a % b; a = b; b = t; }
            a.max(1)
        }
        fn lcm_i128(a: i128, b: i128) -> i128 { a / gcd_i128(a, b) * b }
        let mut den_l = 1i128;
        for &(_, q) in &rats { den_l = lcm_i128(den_l, q as i128); }
        let target = oct_dense();
        let r = maps.len();
        let mut u = vec![[0i128; D]; r];
        let mut v = vec![[0i128; D]; r];
        let mut w = vec![[0i128; D]; r];
        for t in 0..r {
            for a in 0..D {
                let get_q = |m: usize, idx: usize| -> i128 {
                    let s = maps[t].sgn[m][idx];
                    if s == 0.0 { return 0; }
                    let si: i128 = if s > 0.0 { 1 } else { -1 };
                    let (p, q) = rats[maps[t].var[m][idx]];
                    let k = if is_tilde && m == 2 { KAP_I[idx] as i128 } else { 1 };
                    si * k * (p as i128) * (den_l / (q as i128))
                };
                u[t][a] = get_q(0, a);
                v[t][a] = get_q(1, a);
                w[t][a] = get_q(2, a);
            }
        }
        let den3 = den_l.checked_mul(den_l).and_then(|d2| d2.checked_mul(den_l));
        if let Some(d3) = den3 {
            let mut mismatches = 0usize;
            for a in 0..D {
                for b in 0..D {
                    for c in 0..D {
                        let mut sum = 0i128;
                        for t in 0..r { sum += u[t][a] * v[t][b] * w[t][c]; }
                        let want = (target[(a * D + b) * D + c].round() as i128) * d3;
                        if sum != want { mismatches += 1; }
                    }
                }
            }
            println!("  *** EXACT RATIONAL CHECK {label}: rank={r} lcmden={den_l} mismatches={mismatches}/512 ***");
            if mismatches == 0 {
                if let Some(dir) = save_dir {
                    let _ = std::fs::create_dir_all(dir);
                    let path = format!("{dir}/oct_r{r}_{label}_q.scheme.txt");
                    let mut out = format!("# Exact rational octonion rank-{r} scheme ({label}, lcmden={den_l})\nshape=oct\n");
                    for t in 0..r {
                        let fmt_vec = |arr: &[i128; D]| -> String {
                            arr.iter().map(|&num| {
                                let g = gcd_i128(num, den_l);
                                let p = num / g;
                                let q = den_l / g;
                                if q == 1 { format!("{p}") } else { format!("{p}/{q}") }
                            }).collect::<Vec<_>>().join(",")
                        };
                        out.push_str(&format!("{t}: {} | {} | {}\n", fmt_vec(&u[t]), fmt_vec(&v[t]), fmt_vec(&w[t])));
                    }
                    let _ = std::fs::write(&path, out);
                    println!("  *** SAVED EXACT RATIONAL SCHEME TO {path} ***");
                }
            }
        }
    }
}

/// `fmm oct-sym-probe [--starts N] [--out DIR]`: systematically probes higher-symmetry subgroups
/// of Aut_pm(O) x S3_mode (Z3 x C3_mode, S3 x C3_mode, D6 = S3 x <tau>, D6 x C3_mode,
/// A4 = V4 x| C3, S4 = V4 x| S3, S4 x C3_mode, S4 x <tau>) at ranks 24 (and 22, 23).
pub fn sym_probe_main(args: &[String]) -> i32 {
    if let Err(e) = verify_p3_automorphism() { eprintln!("oct-sym-probe: {e}"); return 2; }
    let Some((pi2, s2)) = find_s3_involution() else { eprintln!("no P2"); return 2; };
    let mut starts = 60usize;
    let mut out_dir: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--starts" => { starts = args[i + 1].parse().unwrap_or(60); i += 2; }
            "--out" => { out_dir = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }

    let tt = oct_tilde_dense();
    // Verify cyclic and transpose-conjugate symmetries of T_tilde!
    let g_p3 = SymElem { pi: PI3, s: S3, mp: [0, 1, 2] };
    let g_p2 = SymElem { pi: pi2, s: s2, mp: [0, 1, 2] };
    let g_tau = SymElem { pi: [0, 1, 2, 3, 4, 5, 6, 7], s: [1, -1, 1, -1, 1, -1, 1, -1], mp: [0, 1, 2] };
    let g_v1 = SymElem { pi: [0, 1, 2, 3, 4, 5, 6, 7], s: [1, 1, -1, -1, 1, 1, -1, -1], mp: [0, 1, 2] };
    let g_c3m = SymElem { pi: [0, 1, 2, 3, 4, 5, 6, 7], s: [1; D], mp: [1, 2, 0] };
    let g_sig = SymElem { pi: [0, 1, 2, 3, 4, 5, 6, 7], s: [1; D], mp: [1, 0, 2] };

    for (name, g) in [("P3", g_p3), ("P2", g_p2), ("tau", g_tau), ("V1", g_v1), ("C3m", g_c3m), ("sig", g_sig)] {
        if let Err(e) = verify_group_on_tilde(&[g], &tt) {
            eprintln!("generator {name} invalid: {e}");
            return 2;
        }
    }

    // Helper: build a generator Z3TermMap for a given subspace template.
    // Templates:
    //   "full"    : 24 vars (arbitrary u, v, w in R^8)
    //   "fix_p3"  : 12 vars (u, v, w in Fix(P3), 4D each)
    //   "fix_p3_sym": 4 vars (u = v = w in Fix(P3))
    //   "full_sym": 8 vars (u = v = w in R^8)
    //   "tau_ppp" : 12 vars (u, v, w in even indices {0,2,4,6})
    //   "tau_pmm" : 12 vars (u even, v odd, w odd)
    //   "tau_fix_ppp": 6 vars (in Fix(P3), even under tau: {e0, e2+e4+e6})
    //   "tau_fix_pmm": 6 vars (in Fix(P3), u even, v odd, w odd)
    //   "v4_fix"  : 6 vars (u, v, w in Fix(V4) = span(e0, e1))
    //   "v1_ppp"  : 12 vars (u, v, w in +1 eigenspace of V1: {0,1,4,5})
    //   "v1_pmm"  : 12 vars (u in {0,1,4,5}, v,w in {2,3,6,7})
    //   "sig_fix" : 12 vars (v = KAP*u, w = KAP*w => w in {e0} or use w even: actually v = KAP*u, w in e0 only? No, sig fixes (u, KAP*u, e0) -> 9 vars)
    let make_seed = |kind: &str, base: usize| -> (Z3TermMap, usize) {
        let mut var = [[0usize; D]; 3];
        let mut sgn = [[0.0f64; D]; 3];
        const FIX_OFF: [usize; D] = [0, 1, 2, 3, 2, 3, 2, 3];
        const FIX_SGN: [f64; D] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0];
        match kind {
            "full" => {
                for m in 0..3 { for a in 0..D { var[m][a] = base + m * 8 + a; sgn[m][a] = 1.0; } }
                (Z3TermMap { var, sgn }, 24)
            }
            "full_sym" => {
                for m in 0..3 { for a in 0..D { var[m][a] = base + a; sgn[m][a] = 1.0; } }
                (Z3TermMap { var, sgn }, 8)
            }
            "fix_p3" => {
                for m in 0..3 { for a in 0..D { var[m][a] = base + m * 4 + FIX_OFF[a]; sgn[m][a] = FIX_SGN[a]; } }
                (Z3TermMap { var, sgn }, 12)
            }
            "fix_p3_sym" => {
                for m in 0..3 { for a in 0..D { var[m][a] = base + FIX_OFF[a]; sgn[m][a] = FIX_SGN[a]; } }
                (Z3TermMap { var, sgn }, 4)
            }
            "tau_ppp" => {
                for m in 0..3 {
                    for (j, &a) in [0usize, 2, 4, 6].iter().enumerate() { var[m][a] = base + m * 4 + j; sgn[m][a] = 1.0; }
                }
                (Z3TermMap { var, sgn }, 12)
            }
            "tau_pmm" => {
                for (j, &a) in [0usize, 2, 4, 6].iter().enumerate() { var[0][a] = base + j; sgn[0][a] = 1.0; }
                for m in 1..3 {
                    for (j, &a) in [1usize, 3, 5, 7].iter().enumerate() { var[m][a] = base + m * 4 + j; sgn[m][a] = 1.0; }
                }
                (Z3TermMap { var, sgn }, 12)
            }
            "tau_mpm" => {
                for (j, &a) in [1usize, 3, 5, 7].iter().enumerate() { var[0][a] = base + j; sgn[0][a] = 1.0; }
                for (j, &a) in [0usize, 2, 4, 6].iter().enumerate() { var[1][a] = base + 4 + j; sgn[1][a] = 1.0; }
                for (j, &a) in [1usize, 3, 5, 7].iter().enumerate() { var[2][a] = base + 8 + j; sgn[2][a] = 1.0; }
                (Z3TermMap { var, sgn }, 12)
            }
            "tau_mmp" => {
                for m in 0..2 {
                    for (j, &a) in [1usize, 3, 5, 7].iter().enumerate() { var[m][a] = base + m * 4 + j; sgn[m][a] = 1.0; }
                }
                for (j, &a) in [0usize, 2, 4, 6].iter().enumerate() { var[2][a] = base + 8 + j; sgn[2][a] = 1.0; }
                (Z3TermMap { var, sgn }, 12)
            }
            "tau_fix_ppp" => {
                for m in 0..3 {
                    var[m][0] = base + m * 2; sgn[m][0] = 1.0;
                    for a in [2usize, 4, 6] { var[m][a] = base + m * 2 + 1; sgn[m][a] = 1.0; }
                }
                (Z3TermMap { var, sgn }, 6)
            }
            "tau_fix_pmm" => {
                var[0][0] = base; sgn[0][0] = 1.0;
                for a in [2usize, 4, 6] { var[0][a] = base + 1; sgn[0][a] = 1.0; }
                for m in 1..3 {
                    var[m][1] = base + m * 2; sgn[m][1] = 1.0;
                    var[m][3] = base + m * 2 + 1; sgn[m][3] = 1.0;
                    var[m][5] = base + m * 2 + 1; sgn[m][5] = 1.0;
                    var[m][7] = base + m * 2 + 1; sgn[m][7] = -1.0;
                }
                (Z3TermMap { var, sgn }, 6)
            }
            "v1_ppp" => {
                for m in 0..3 {
                    for (j, &a) in [0usize, 1, 4, 5].iter().enumerate() { var[m][a] = base + m * 4 + j; sgn[m][a] = 1.0; }
                }
                (Z3TermMap { var, sgn }, 12)
            }
            "v1_pmm" => {
                for (j, &a) in [0usize, 1, 4, 5].iter().enumerate() { var[0][a] = base + j; sgn[0][a] = 1.0; }
                for m in 1..3 {
                    for (j, &a) in [2usize, 3, 6, 7].iter().enumerate() { var[m][a] = base + m * 4 + j; sgn[m][a] = 1.0; }
                }
                (Z3TermMap { var, sgn }, 12)
            }
            "v4_fix" => {
                for m in 0..3 {
                    var[m][0] = base + m * 2; sgn[m][0] = 1.0;
                    var[m][1] = base + m * 2 + 1; sgn[m][1] = 1.0;
                }
                (Z3TermMap { var, sgn }, 6)
            }
            "full_p3diag" => {
                // Diagonal C3_mode == P3: v = P3(u), w = P3^2(u) => 8 vars!
                for a in 0..D { var[0][a] = base + a; sgn[0][a] = 1.0; }
                let mut inv1 = [0usize; D];
                for a in 0..D { inv1[PI3[a]] = a; }
                for dst in 0..D {
                    let s1 = inv1[dst];
                    var[1][dst] = base + s1; sgn[1][dst] = S3[s1] as f64;
                    let s2 = inv1[s1];
                    var[2][dst] = base + s2; sgn[2][dst] = (S3[s2] * S3[s1]) as f64;
                }
                (Z3TermMap { var, sgn }, 8)
            }
            _ => panic!("unknown template {kind}"),
        }
    };

    let g_z3_c3m = generate_group(&[g_p3, g_c3m]);
    let g_z3_s3m = generate_group(&[g_p3, g_c3m, g_sig]);
    let g_s3_c3m = generate_group(&[g_p3, g_p2, g_c3m]);
    let g_s3_s3m = generate_group(&[g_p3, g_p2, g_c3m, g_sig]);
    let g_d6 = generate_group(&[g_p3, g_p2, g_tau]);
    let g_d6_c3m = generate_group(&[g_p3, g_p2, g_tau, g_c3m]);
    let g_a4 = generate_group(&[g_p3, g_v1]);
    let g_a4_c3m = generate_group(&[g_p3, g_v1, g_c3m]);
    let g_s4 = generate_group(&[g_p3, g_p2, g_v1]);
    let g_s4_c3m = generate_group(&[g_p3, g_p2, g_v1, g_c3m]);
    let g_s4_tau = generate_group(&[g_p3, g_p2, g_v1, g_tau]);

    let suite: Vec<(&str, &[SymElem], &[&str])> = vec![
        // 1. Z3 x C3_mode (order 9): 2 fix_p3 (6) + 2 full (18) = 24, 72 vars
        ("Z3xC3m_2f_2o", &g_z3_c3m, &["fix_p3", "fix_p3", "full", "full"]),
        // 2. S3 x C3_mode (order 18): 1 fix_p3 (6) + 1 full (18) = 24, ONLY 36 VARS!!
        ("S3xC3m_1f_1o", &g_s3_c3m, &["fix_p3", "full"]),
        // 3. S3 x C3_mode with symmetric cubes in Fix(P3): 3 fix_p3_sym (6) + 1 full (18) = 24, 36 vars
        ("S3xC3m_3fsym_1o", &g_s3_c3m, &["fix_p3_sym", "fix_p3_sym", "fix_p3_sym", "full"]),
        // 4. S3 x C3_mode with P3-diagonal orbits: 1 fix_p3 (6) + 3 full_p3diag (18) = 24, 36 vars
        ("S3xC3m_1f_3diag", &g_s3_c3m, &["fix_p3", "full_p3diag", "full_p3diag", "full_p3diag"]),
        // 5. Z3 x S3_mode (order 18): 1 fix_p3 (6) + 1 full (18) = 24, 36 vars!
        ("Z3xS3m_1f_1o", &g_z3_s3m, &["fix_p3", "full"]),
        // 6. S3 x S3_mode (order 36): 2 fix_p3 (24? wait fix_p3 has orbit 12 under S3xS3m -> 24!)
        ("S3xS3m_2f", &g_s3_s3m, &["fix_p3", "fix_p3"]),
        // 7. D6 = S3 x <tau> (order 12):
        ("D6_2full", &g_d6, &["full", "full"]),
        ("D6_1f_1tauf_1full_1tauppp", &g_d6, &["fix_p3", "tau_fix_ppp", "full", "tau_ppp"]),
        ("D6_1f_1taufpmm_1full_1taupmm", &g_d6, &["fix_p3", "tau_fix_pmm", "full", "tau_pmm"]),
        ("D6_3tf_1full_1tppp", &g_d6, &["tau_fix_ppp", "tau_fix_pmm", "tau_fix_pmm", "full", "tau_ppp"]),
        ("D6_3tf_3to_mix", &g_d6, &["tau_fix_ppp", "tau_fix_pmm", "tau_fix_pmm", "tau_ppp", "tau_pmm", "tau_mpm"]),
        // 8. D6 x C3_mode (order 36): 1 tau_fix_ppp (6) + 1 tau_pmm (18) = 24, 18 vars!
        ("D6xC3m_1tfppp_1tpmm", &g_d6_c3m, &["tau_fix_ppp", "tau_pmm"]),
        ("D6xC3m_1tfpmm_1tppp", &g_d6_c3m, &["tau_fix_pmm", "tau_ppp"]),
        ("D6xC3m_1tfppp_1tppp_mix", &g_d6_c3m, &["tau_fix_ppp", "tau_ppp", "tau_ppp"]),
        // 9. A4 = V4 x| C3 (order 12):
        ("A4_2full", &g_a4, &["full", "full"]),
        ("A4_1full_2v1pmm", &g_a4, &["full", "v1_pmm", "v1_pmm"]),
        ("A4_1full_1v1ppp_1v1pmm", &g_a4, &["full", "v1_ppp", "v1_pmm"]),
        ("A4_3v4fix_1full_1v1pmm", &g_a4, &["v4_fix", "v4_fix", "v4_fix", "full", "v1_pmm"]),
        // 10. A4 x C3_mode (order 36):
        ("A4xC3m_1v4_1v1pmm", &g_a4_c3m, &["v4_fix", "v1_pmm"]),
        // 11. S4 = V4 x| S3 (order 24):
        ("S4_1full", &g_s4, &["full"]),
        ("S4_2v1pmm", &g_s4, &["v1_pmm", "v1_pmm"]),
        ("S4_1v1ppp_1v1pmm", &g_s4, &["v1_ppp", "v1_pmm"]),
        // 12. S4 x C3_mode (order 72): 1 v1_pmm (36? or v1_ppp)
        ("S4xC3m_1full_sym", &g_s4_c3m, &["full_sym"]),
        // 13. S4 x <tau> (order 48): 1 tau_pmm (24!)
        ("S4xTau_1tpmm", &g_s4_tau, &["tau_pmm"]),
        ("S4xTau_1tppp", &g_s4_tau, &["tau_ppp"]),
    ];

    for (label, grp, tmpls) in &suite {
        let eqs = build_group_equations(grp, &tt);
        let mut maps = Vec::new();
        let mut nv = 0usize;
        for &t in *tmpls {
            let (seed_m, d_nv) = make_seed(t, nv);
            nv += d_nv;
            let orb = orbit_of_map(grp, &seed_m);
            maps.extend(orb);
        }
        let rank = maps.len();
        let mut conv = 0usize;
        let mut best_l2 = f64::INFINITY;
        let mut best_ma = 0.0f64;
        let mut best_x: Option<Vec<f64>> = None;
        for s in 0..starts {
            let seed = 950001u64.wrapping_add((s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (l2, _linf, ma, x) = solve_generic_maps(nv, &maps, &eqs, &tt, seed, 240);
            if l2 < 1e-11 && ma < 50.0 {
                conv += 1;
                if best_x.is_none() || ma < best_ma {
                    best_ma = ma;
                    best_x = Some(x);
                }
            }
            if l2 < best_l2 {
                best_l2 = l2;
                if best_x.is_none() { best_ma = ma; }
            }
        }
        println!(
            "{label:<28} |G|={:<2} eqs={:<3} rank={:<2} vars={:<3} conv={conv:>2}/{starts} best_l2={best_l2:.3e} max_abs={best_ma:.3}",
            grp.len(), eqs.len(), rank, nv
        );
        if let Some(ref bx) = best_x {
            // Gauge-normalize each generator's first two modes to largest entry = +1 before analyzing!
            analyze_and_verify_solution(label, bx, &maps, true, out_dir.as_deref());
        }
    }
    0
}

/// Overdetermined (or square/underdetermined) Levenberg-Marquardt on free subset `free_cols`,
/// solving `(J_f^T J_f + lam I) dx = -J_f^T r` (works even when `free_cols.len() < n_eq`!).
fn lm_subset_polish(
    x: &mut [f64],
    free_cols: &[usize],
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, f64, usize)],
    steps: usize,
) -> f64 {
    let nf = free_cols.len();
    let n_eq = eqs.len();
    let n_var = x.len();
    let mut res = vec![0.0f64; n_eq];
    let mut res2 = vec![0.0f64; n_eq];
    let mut jac = vec![0.0f64; n_eq * n_var];
    let mut sq = eval_z3_res_and_jac(x, maps, eqs, &mut res, None);
    if nf == 0 { return sq.sqrt(); }
    let mut h = vec![0.0f64; nf * nf];
    let mut hw = vec![0.0f64; nf * nf];
    let mut g = vec![0.0f64; nf];
    let mut dx = vec![0.0f64; nf];
    let mut x2 = x.to_vec();
    let mut lam = 1e-4f64;
    for _ in 0..steps {
        if sq < 1e-29 { break; }
        sq = eval_z3_res_and_jac(x, maps, eqs, &mut res, Some(&mut jac));
        for a in 0..nf {
            let ca = free_cols[a];
            let mut ga = 0.0;
            for i in 0..n_eq { ga -= jac[i * n_var + ca] * res[i]; }
            g[a] = ga;
            for b in 0..=a {
                let cb = free_cols[b];
                let mut s = 0.0;
                for i in 0..n_eq { s += jac[i * n_var + ca] * jac[i * n_var + cb]; }
                h[a * nf + b] = s;
                h[b * nf + a] = s;
            }
        }
        let mut ok = false;
        for _ in 0..10 {
            hw.copy_from_slice(&h);
            for a in 0..nf {
                hw[a * nf + a] += lam;
                dx[a] = g[a];
            }
            if !cholesky(&mut hw, nf) { lam *= 10.0; continue; }
            cholesky_solve(&hw, nf, &mut dx);
            x2.copy_from_slice(x);
            for a in 0..nf { x2[free_cols[a]] += dx[a]; }
            let sq2 = eval_z3_res_and_jac(&x2, maps, eqs, &mut res2, None);
            if sq2 < sq {
                x.copy_from_slice(&x2);
                sq = sq2;
                lam = (lam * 0.25).max(1e-15);
                ok = true;
                break;
            } else {
                lam *= 5.0;
                if lam > 1e8 { break; }
            }
        }
        if !ok { break; }
    }
    sq.sqrt()
}

/// `fmm oct-s3-rat [--starts N] [--out DIR]`: hunts sparse rational / dyadic / quadratic points
/// on the certified 8D S3 rank-24 octonion variety (88 eqs in 108 vars) using full-96-free
/// projected log-sparsity + rational-grid flow followed by overdetermined LM snapping!
pub fn s3_rat_main(args: &[String]) -> i32 {
    if let Err(e) = verify_p3_automorphism() { eprintln!("oct-s3-rat: {e}"); return 2; }
    let Some((pi2, s2)) = find_s3_involution() else { eprintln!("no P2"); return 2; };
    let mut starts = 40usize;
    let mut out_dir: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--starts" => { starts = args[i + 1].parse().unwrap_or(40); i += 2; }
            "--out" => { out_dir = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }
    let target = oct_dense();
    let eqs_f = build_s3_equations(pi2, s2, &target);
    let eqs_u: Vec<(usize, usize, usize, f64, usize)> = eqs_f.iter().map(|&(a, b, c, t, _)| (a, b, c, t, 1)).collect();
    let (maps, n_var) = build_s3_maps(pi2, s2, 3, 3);
    const NEQ: usize = 88;
    assert_eq!(n_var, 108);

    let mut res = vec![0.0f64; NEQ];
    let mut jac = vec![0.0f64; NEQ * n_var];
    let mut g = vec![0.0f64; NEQ * NEQ];
    let mut y = vec![0.0f64; NEQ];

    let mut found_sols = 0usize;
    let mut best_zeros = 0usize;
    let mut best_rat12 = 0usize;

    for s in 0..starts {
        let seed = 960001u64.wrapping_add((s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (l2, _linf, ma, mut x) = solve_generic_maps(n_var, &maps, &eqs_u, &target, seed, 240);
        if l2 > 1e-11 || ma > 20.0 { continue; }
        found_sols += 1;

        // Gauge-pin 12 coords (largest entry in u and v of each of the 6 generators -> +1.0)
        let mut gauge_pinned = vec![false; n_var];
        let mut gauge_pin = |base: usize, len: usize| {
            for m in 0..2 {
                let mut bi = 0; let mut bv = 0.0;
                for j in 0..len {
                    let a = x[base + m * len + j].abs();
                    if a > bv { bv = a; bi = j; }
                }
                let sc = x[base + m * len + bi];
                for j in 0..len { x[base + m * len + j] /= sc; }
                for j in 0..len { x[base + 2 * len + j] *= sc; }
                x[base + m * len + bi] = 1.0;
                gauge_pinned[base + m * len + bi] = true;
            }
        };
        for j in 0..3 { gauge_pin(j * 12, 4); }
        for k in 0..3 { gauge_pin(36 + k * 24, 8); }
        let free96: Vec<usize> = (0..n_var).filter(|&c| !gauge_pinned[c]).collect();
        assert_eq!(free96.len(), 96);

        // Try 3 distinct manifold flows from this S3 solution:
        //   0: pure log-sparsity flow (eps 0.2 -> 0.002) keeping ALL 96 vars free
        //   1: dyadic Z[1/2] grid attractor (sin^2(2*pi*x)) + sparsity
        //   2: Z[1/4] + Z[1/3] grid attractor (sin^2(pi*x) + 0.5*sin^2(2*pi*x)) + sparsity
        for mode in 0..3 {
            let mut xm = x.clone();
            for it in 0..240 {
                let eps = match it {
                    0..=59 => 0.15,
                    60..=119 => 0.04,
                    120..=179 => 0.01,
                    _ => 0.002,
                };
                eval_z3_res_and_jac(&xm, &maps, &eqs_u, &mut res, Some(&mut jac));
                for r in 0..NEQ {
                    let ri = r * n_var;
                    for c in 0..=r {
                        let rj = c * n_var;
                        let mut sum = 0.0;
                        for &fc in &free96 { sum += jac[ri + fc] * jac[rj + fc]; }
                        g[r * NEQ + c] = sum;
                        g[c * NEQ + r] = sum;
                    }
                }
                if !cholesky(&mut g, NEQ) { break; }
                let mut grad = vec![0.0f64; 96];
                for (idx, &fc) in free96.iter().enumerate() {
                    let v = xm[fc];
                    let g_sparse = -v / (v * v + eps * eps);
                    grad[idx] = match mode {
                        0 => g_sparse,
                        1 => {
                            let g_grid = -std::f64::consts::PI * (4.0 * std::f64::consts::PI * v).sin();
                            0.4 * g_sparse + 0.6 * g_grid
                        }
                        _ => {
                            let g_grid = -std::f64::consts::PI * (2.0 * std::f64::consts::PI * v).sin()
                                - 0.5 * std::f64::consts::PI * (6.0 * std::f64::consts::PI * v).sin();
                            0.5 * g_sparse + 0.5 * g_grid
                        }
                    };
                }
                // Project onto ker(J_free96)
                for r in 0..NEQ {
                    let ri = r * n_var;
                    let mut sum = 0.0;
                    for (idx, &fc) in free96.iter().enumerate() { sum += jac[ri + fc] * grad[idx]; }
                    y[r] = sum;
                }
                cholesky_solve(&g, NEQ, &mut y);
                let mut max_d = 0.0f64;
                for (idx, &fc) in free96.iter().enumerate() {
                    let mut corr = 0.0;
                    for r in 0..NEQ { corr += jac[r * n_var + fc] * y[r]; }
                    grad[idx] -= corr;
                    max_d = max_d.max(grad[idx].abs());
                }
                if max_d < 1e-12 { break; }
                let mut step = (0.06 / max_d).min(0.15);
                let mut moved = false;
                for _ in 0..6 {
                    let mut xt = xm.clone();
                    for (idx, &fc) in free96.iter().enumerate() { xt[fc] += step * grad[idx]; }
                    // Retract onto F(x)=0 with 5 Gauss-Newton steps
                    let mut ok = true;
                    for _ in 0..5 {
                        let sq = eval_z3_res_and_jac(&xt, &maps, &eqs_u, &mut res, Some(&mut jac));
                        if sq < 1e-28 { break; }
                        for r in 0..NEQ {
                            let ri = r * n_var;
                            for c in 0..=r {
                                let rj = c * n_var;
                                let mut sum = 0.0;
                                for &fc in &free96 { sum += jac[ri + fc] * jac[rj + fc]; }
                                g[r * NEQ + c] = sum;
                                g[c * NEQ + r] = sum;
                            }
                        }
                        if !cholesky(&mut g, NEQ) { ok = false; break; }
                        for r in 0..NEQ { y[r] = -res[r]; }
                        cholesky_solve(&g, NEQ, &mut y);
                        for &fc in &free96 {
                            let mut d = 0.0;
                            for r in 0..NEQ { d += jac[r * n_var + fc] * y[r]; }
                            xt[fc] += d;
                        }
                    }
                    if ok && eval_z3_res_and_jac(&xt, &maps, &eqs_u, &mut res, None) < 1e-24 {
                        let ma_t = xt.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                        if ma_t < 15.0 {
                            xm = xt;
                            moved = true;
                            break;
                        }
                    }
                    step *= 0.4;
                }
                if !moved { break; }
            }

            // Overdetermined snap: greedily pin coordinates near {0, +-1/4, +-1/3, +-1/2, +-2/3, +-3/4, +-1, +-2},
            // skipping coordinates that fail instead of aborting the whole loop!
            let targets: &[f64] = &[0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.25, -0.25, 0.75, -0.75, 1.0/3.0, -1.0/3.0, 2.0/3.0, -2.0/3.0];
            let mut pinned = gauge_pinned.clone();
            let mut blocked = vec![false; n_var];
            loop {
                let mut best_cand: Option<(usize, f64, f64)> = None;
                for c in 0..n_var {
                    if pinned[c] || blocked[c] { continue; }
                    for &tv in targets {
                        let d = (xm[c] - tv).abs();
                        if d < 5e-2 && best_cand.is_none_or(|b| d < b.2) {
                            best_cand = Some((c, tv, d));
                        }
                    }
                }
                let Some((c, tv, _)) = best_cand else { break; };
                let mut xt = xm.clone();
                xt[c] = tv;
                let mut p2 = pinned.clone();
                p2[c] = true;
                let fcols: Vec<usize> = (0..n_var).filter(|&k| !p2[k]).collect();
                let r_l2 = lm_subset_polish(&mut xt, &fcols, &maps, &eqs_u, 50);
                let ma_t = xt.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                if r_l2 < 1e-12 && ma_t < 20.0 {
                    xm = xt;
                    pinned = p2;
                    // Unblock others because moving on the manifold may allow previously blocked coords to snap!
                    blocked.fill(false);
                } else {
                    blocked[c] = true;
                }
            }

            let nz = xm.iter().filter(|&&v| v.abs() < 1e-9).count();
            let nr12 = xm.iter().filter(|&&v| approx_rational(v, 12, 1e-7).is_some()).count();
            let (fl2, flinf) = eval_z3_full512_linf(&xm, &maps, &target);
            let n_pin = pinned.iter().filter(|&&b| b).count();
            if nz > best_zeros || nr12 > best_rat12 || nr12 >= 24 {
                best_zeros = best_zeros.max(nz);
                best_rat12 = best_rat12.max(nr12);
                println!(
                    "s3_rat sol#{found_sols} m={mode} seed={seed}: pinned={n_pin}/108 zeros={nz} rat12={nr12} res_l2={fl2:.3e} linf={flinf:.3e}"
                );
                analyze_and_verify_solution(&format!("s3_sol{found_sols}_m{mode}"), &xm, &maps, false, out_dir.as_deref());
            }
        }
    }
    println!("s3_rat summary: converged_s3={found_sols}/{starts} best_zeros={best_zeros}/108 best_rat12={best_rat12}/108");
    0
}

/// Rebalance generator blocks `(base, len)` in `x` so `||u|| = ||v|| = ||w||` per generator.
fn rebalance_blocks(x: &mut [f64], blocks: &[(usize, usize)]) -> f64 {
    let mut max_term = 0.0f64;
    for &(base, len) in blocks {
        let mut n = [0.0f64; 3];
        for m in 0..3 {
            for j in 0..len {
                let v = x[base + m * len + j];
                n[m] += v * v;
            }
            n[m] = n[m].sqrt();
        }
        let prod = n[0] * n[1] * n[2];
        if prod > max_term { max_term = prod; }
        if n[0] > 1e-15 && n[1] > 1e-15 && n[2] > 1e-15 {
            let s = prod.cbrt();
            for m in 0..3 {
                let sc = s / n[m];
                for j in 0..len { x[base + m * len + j] *= sc; }
            }
        }
    }
    max_term
}

fn solve_generic_rebal(
    n_var: usize,
    blocks: &[(usize, usize)],
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, f64, usize)],
    target: &[f64; M],
    seed: u64,
    lm_steps: usize,
) -> (f64, f64, f64, f64, Vec<f64>) {
    let n_eq = eqs.len();
    let mut rng = Rng::new(seed);
    let mut x: Vec<f64> = (0..n_var).map(|_| 0.5 * randn(&mut rng)).collect();
    let mut x2 = vec![0.0f64; n_var];
    let mut res = vec![0.0f64; n_eq];
    let mut res2 = vec![0.0f64; n_eq];
    let mut jac = vec![0.0f64; n_eq * n_var];
    let mut jjt = vec![0.0f64; n_eq * n_eq];
    let mut jjt_w = vec![0.0f64; n_eq * n_eq];
    let mut y = vec![0.0f64; n_eq];
    let mut sq = eval_z3_res_and_jac(&x, maps, eqs, &mut res, None);
    let mut lam = 1e-2f64;
    for _ in 0..lm_steps {
        if sq < 1e-29 { break; }
        sq = eval_z3_res_and_jac(&x, maps, eqs, &mut res, Some(&mut jac));
        for i in 0..n_eq {
            let ri = i * n_var;
            for j in 0..=i {
                let rj = j * n_var;
                let mut s = 0.0;
                for k in 0..n_var { s += jac[ri + k] * jac[rj + k]; }
                jjt[i * n_eq + j] = s;
                jjt[j * n_eq + i] = s;
            }
        }
        let mut accepted = false;
        for _ in 0..10 {
            jjt_w.copy_from_slice(&jjt);
            for i in 0..n_eq {
                jjt_w[i * n_eq + i] += lam;
                y[i] = -res[i];
            }
            if !cholesky(&mut jjt_w, n_eq) { lam *= 10.0; continue; }
            cholesky_solve(&jjt_w, n_eq, &mut y);
            x2.copy_from_slice(&x);
            for i in 0..n_eq {
                let yi = y[i];
                let ri = i * n_var;
                for k in 0..n_var { x2[k] += yi * jac[ri + k]; }
            }
            let sq2 = eval_z3_res_and_jac(&x2, maps, eqs, &mut res2, None);
            if sq2 < sq {
                x.copy_from_slice(&x2);
                rebalance_blocks(&mut x, blocks);
                sq = eval_z3_res_and_jac(&x, maps, eqs, &mut res, None);
                lam = (lam * 0.25).max(1e-15);
                accepted = true;
                break;
            } else {
                lam *= 5.0;
                if lam > 1e8 { break; }
            }
        }
        if !accepted { break; }
    }
    let max_term = rebalance_blocks(&mut x, blocks);
    let (l2, linf) = eval_z3_full512_linf(&x, maps, target);
    let max_abs = x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    (l2, linf, max_abs, max_term, x)
}

/// `fmm oct-c3m-deep [--starts N] [--steps K] [--out DIR]`: deep rebalanced LM hunt on the
/// sharp square systems `S3 x C3_mode` (32 eqs / 32 non-gauge vars, 36 total!) and
/// `Z3 x C3_mode` (64 eqs / 64 non-gauge vars, 72 total!), plus `S3 x <tau*sigma>`,
/// `Z3 x <P2*sigma>`, and `S3 x C3_mode` rank-25 (+ e0^3).
pub fn c3m_deep_main(args: &[String]) -> i32 {
    if let Err(e) = verify_p3_automorphism() { eprintln!("oct-c3m-deep: {e}"); return 2; }
    let Some((pi2, s2)) = find_s3_involution() else { eprintln!("no P2"); return 2; };
    let mut starts = 500usize;
    let mut steps = 1500usize;
    let mut out_dir: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--starts" => { starts = args[i + 1].parse().unwrap_or(500); i += 2; }
            "--steps" => { steps = args[i + 1].parse().unwrap_or(1500); i += 2; }
            "--out" => { out_dir = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }
    let tt = oct_tilde_dense();
    let g_p3 = SymElem { pi: PI3, s: S3, mp: [0, 1, 2] };
    let g_p2 = SymElem { pi: pi2, s: s2, mp: [0, 1, 2] };
    let g_tau = SymElem { pi: [0, 1, 2, 3, 4, 5, 6, 7], s: [1, -1, 1, -1, 1, -1, 1, -1], mp: [0, 1, 2] };
    let g_c3m = SymElem { pi: [0, 1, 2, 3, 4, 5, 6, 7], s: [1; D], mp: [1, 2, 0] };
    let g_sig = SymElem { pi: [0, 1, 2, 3, 4, 5, 6, 7], s: [1; D], mp: [1, 0, 2] };
    let g_p2_sig = g_p2.mul(&g_sig);
    let g_tau_sig = g_tau.mul(&g_sig);

    const FIX_OFF: [usize; D] = [0, 1, 2, 3, 2, 3, 2, 3];
    const FIX_SGN: [f64; D] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0];
    let mk_fix = |base: usize| -> Z3TermMap {
        let mut var = [[0usize; D]; 3];
        let mut sgn = [[0.0f64; D]; 3];
        for m in 0..3 { for a in 0..D { var[m][a] = base + m * 4 + FIX_OFF[a]; sgn[m][a] = FIX_SGN[a]; } }
        Z3TermMap { var, sgn }
    };
    let mk_full = |base: usize| -> Z3TermMap {
        let mut var = [[0usize; D]; 3];
        let mut sgn = [[0.0f64; D]; 3];
        for m in 0..3 { for a in 0..D { var[m][a] = base + m * 8 + a; sgn[m][a] = 1.0; } }
        Z3TermMap { var, sgn }
    };
    let mk_e0 = |base: usize| -> Z3TermMap {
        let mut var = [[base; D]; 3];
        let mut sgn = [[0.0f64; D]; 3];
        for m in 0..3 { var[m][0] = base + m; sgn[m][0] = 1.0; }
        Z3TermMap { var, sgn }
    };

    let g_s3_c3m = generate_group(&[g_p3, g_p2, g_c3m]);
    let g_z3_c3m = generate_group(&[g_p3, g_c3m]);
    let g_z3_p2sig = generate_group(&[g_p3, g_p2_sig]);
    let g_z3_p2sig_c3m = generate_group(&[g_p3, g_p2_sig, g_c3m]);
    let g_s3_tausig = generate_group(&[g_p3, g_p2, g_tau_sig]);

    // Build configs: (label, grp, spec = [(kind, len)])
    let configs: Vec<(&str, &[SymElem], Vec<(&str, usize)>, usize)> = vec![
        ("S3xC3m_r24", &g_s3_c3m, vec![("fix", 4), ("full", 8)], starts),
        ("S3xC3m_r25_e0", &g_s3_c3m, vec![("e0", 1), ("fix", 4), ("full", 8)], starts / 2),
        ("Z3xP2sig_C3m_r24", &g_z3_p2sig_c3m, vec![("fix", 4), ("full", 8)], starts),
        ("Z3xP2sig_r24", &g_z3_p2sig, vec![("fix", 4), ("fix", 4), ("fix", 4), ("full", 8), ("full", 8), ("full", 8)], 80),
        ("S3xTauSig_r24_2full", &g_s3_tausig, vec![("full", 8), ("full", 8)], 120),
        ("Z3xC3m_r24", &g_z3_c3m, vec![("fix", 4), ("fix", 4), ("full", 8), ("full", 8)], starts / 3),
    ];

    for (label, grp, spec, n_st) in configs {
        let eqs = build_group_equations(grp, &tt);
        let mut maps = Vec::new();
        let mut blocks = Vec::new();
        let mut nv = 0usize;
        for (k, len) in spec {
            let sm = match k {
                "fix" => mk_fix(nv),
                "full" => mk_full(nv),
                "e0" => mk_e0(nv),
                _ => unreachable!(),
            };
            blocks.push((nv, len));
            nv += 3 * len;
            maps.extend(orbit_of_map(grp, &sm));
        }
        let rank = maps.len();
        let mut conv_bnd = 0usize;
        let mut conv_blow = 0usize;
        let mut best_l2 = f64::INFINITY;
        let mut best_ma = 0.0f64;
        let mut best_mt = 0.0f64;
        let mut best_x: Option<Vec<f64>> = None;
        for s in 0..n_st {
            let seed = 970001u64.wrapping_add((s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (l2, _linf, ma, mt, x) = solve_generic_rebal(nv, &blocks, &maps, &eqs, &tt, seed, steps);
            if l2 < 1e-11 {
                if mt < 50.0 {
                    conv_bnd += 1;
                    if best_x.is_none() || mt < best_mt {
                        best_l2 = l2; best_ma = ma; best_mt = mt; best_x = Some(x);
                    }
                } else {
                    conv_blow += 1;
                    if best_x.is_none() && l2 < best_l2 { best_l2 = l2; best_ma = ma; best_mt = mt; }
                }
            } else if best_x.is_none() && l2 < best_l2 {
                best_l2 = l2; best_ma = ma; best_mt = mt;
            }
        }
        println!(
            "{label:<22} |G|={:<2} eqs={:<3} rank={:<2} vars={:<3} conv_bnd={conv_bnd:>3}/{n_st:<3} blow={conv_blow:>3} best_l2={best_l2:.3e} max_abs={best_ma:.3} max_term={best_mt:.3}",
            grp.len(), eqs.len(), rank, nv
        );
        if let Some(mut bx) = best_x {
            // Gauge-normalize each generator's u and v largest entry -> +1.0 for clean rational/quadratic check!
            for &(base, len) in &blocks {
                for m in 0..2 {
                    let mut bi = 0; let mut bv = 0.0;
                    for j in 0..len {
                        let a = bx[base + m * len + j].abs();
                        if a > bv { bv = a; bi = j; }
                    }
                    let sc = bx[base + m * len + bi];
                    if sc.abs() > 1e-12 {
                        for j in 0..len { bx[base + m * len + j] /= sc; }
                        for j in 0..len { bx[base + 2 * len + j] *= sc; }
                    }
                }
            }
            analyze_and_verify_solution(label, &bx, &maps, true, out_dir.as_deref());
            // Print actual values if <= 40 vars!
            if bx.len() <= 40 {
                let vals: Vec<String> = bx.iter().map(|v| format!("{v:.10}")).collect();
                println!("  [VALS {label}] {}", vals.join(", "));
            }
        }
    }
    0
}

// ================================================================================================
// Finite-field S3 rank-24 octonion hunter + p-adic S3 Hensel lifter (`fmm oct-s3-fp`):
//   Searches the exact 88-equation, 108-variable S3-equivariant rank-24 octonion system over F_p
//   (p in {2, 3, 5, 7, 11, 13}) via incremental WalkSAT / simulated annealing, checks Jacobian rank
//   over F_p, saves F2/F3 solutions as standard 24-term `oct` schemes, and attempts exact S3
//   p-adic Hensel lifting + rational reconstruction + 512-entry exact i128 verification!
// ================================================================================================

fn mod_inv_i64(a: i64, p: i64) -> i64 {
    let mut t = 0i64;
    let mut newt = 1i64;
    let mut r = p;
    let mut newr = a.rem_euclid(p);
    while newr != 0 {
        let q = r / newr;
        let tmp_t = t - q * newt; t = newt; newt = tmp_t;
        let tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    assert_eq!(r, 1, "not invertible mod {p}");
    t.rem_euclid(p)
}

/// Exact Gaussian elimination over F_p on an `m x n` matrix (row-major, values in `0..p`).
/// Returns `(rank, pivot_cols, free_cols)`.
fn fp_rref_rank(mat_in: &[i64], m: usize, n: usize, p: i64) -> (usize, Vec<usize>, Vec<usize>) {
    let mut a = mat_in.to_vec();
    let mut piv_cols = Vec::new();
    let mut row = 0usize;
    for col in 0..n {
        if row >= m { break; }
        let mut piv = None;
        for r in row..m {
            if a[r * n + col] % p != 0 { piv = Some(r); break; }
        }
        let Some(pr) = piv else { continue; };
        if pr != row {
            for c in col..n { a.swap(row * n + c, pr * n + c); }
        }
        let inv = mod_inv_i64(a[row * n + col], p);
        for c in col..n { a[row * n + c] = (a[row * n + c] * inv).rem_euclid(p); }
        for r in 0..m {
            if r == row { continue; }
            let f = a[r * n + col];
            if f != 0 {
                for c in col..n {
                    a[r * n + c] = (a[r * n + c] - f * a[row * n + c]).rem_euclid(p);
                }
            }
        }
        piv_cols.push(col);
        row += 1;
    }
    let mut is_piv = vec![false; n];
    for &c in &piv_cols { is_piv[c] = true; }
    let free_cols: Vec<usize> = (0..n).filter(|&c| !is_piv[c]).collect();
    (piv_cols.len(), piv_cols, free_cols)
}

/// Solve square `n x n` linear system `A x = b (mod p)` given pre-inverted `A_inv` mod p.
fn fp_invert_square(a_in: &[i64], n: usize, p: i64) -> Option<Vec<i64>> {
    let mut a = a_in.to_vec();
    let mut inv = vec![0i64; n * n];
    for i in 0..n { inv[i * n + i] = 1; }
    for col in 0..n {
        let mut piv = None;
        for r in col..n {
            if a[r * n + col] % p != 0 { piv = Some(r); break; }
        }
        let pr = piv?;
        if pr != col {
            for c in 0..n {
                a.swap(col * n + c, pr * n + c);
                inv.swap(col * n + c, pr * n + c);
            }
        }
        let d_inv = mod_inv_i64(a[col * n + col], p);
        for c in 0..n {
            a[col * n + c] = (a[col * n + c] * d_inv).rem_euclid(p);
            inv[col * n + c] = (inv[col * n + c] * d_inv).rem_euclid(p);
        }
        for r in 0..n {
            if r == col { continue; }
            let f = a[r * n + col];
            if f != 0 {
                for c in 0..n {
                    a[r * n + c] = (a[r * n + c] - f * a[col * n + c]).rem_euclid(p);
                    inv[r * n + c] = (inv[r * n + c] - f * inv[col * n + c]).rem_euclid(p);
                }
            }
        }
    }
    Some(inv)
}

/// Rational reconstruction of `a mod M` (i128): returns `(num, den)` with `|num|, den <= B` if exact.
fn recon_mod_i128(a: i128, m: i128) -> Option<(i128, i128)> {
    let a = a.rem_euclid(m);
    let bound = ((m as f64).sqrt() * 0.45) as i128;
    let (mut r0, mut r1) = (m, a);
    let (mut t0, mut t1) = (0i128, 1i128);
    while r1 > bound {
        let q = r0 / r1;
        let nr = r0 - q * r1; r0 = r1; r1 = nr;
        let nt = t0 - q * t1; t0 = t1; t1 = nt;
    }
    if t1 < 0 { r1 = -r1; t1 = -t1; }
    if t1 == 0 || t1 > bound || r1.abs() > bound { return None; }
    // Verify r1 == a * t1 (mod m)
    if (a.checked_mul(t1)?.rem_euclid(m) - r1.rem_euclid(m)).rem_euclid(m) == 0 {
        Some((r1, t1))
    } else {
        None
    }
}

/// Exact S3 p-adic Hensel lifter from a smooth F_p solution (rank(J) == 88).
/// Fixes the 20 free coordinates to small centered integers matching `x_fp mod p`,
/// lifts via linear p-adic Newton to `p^k`, and checks exact rational reconstruction + 512/512 verify!
fn s3_padic_hensel_try(
    p: i64,
    x_fp: &[i64],
    maps: &[Z3TermMap],
    eqs_i: &[(usize, usize, usize, i32)],
    piv_cols: &[usize],
    free_cols: &[usize],
    j_inv_fp: &[i64],
    rng: &mut Rng,
    tries: usize,
    out_dir: Option<&str>,
) -> bool {
    const NEQ: usize = 88;
    let n_var = x_fp.len();
    let r_terms = maps.len();
    // Choose k so p^k <= 1e16 (so (p^k)^3 fits cleanly in i128? Wait: we compute F mod p^(step+1),
    // so only intermediate products mod p^(step+1) need i128 — up to p^k <= 1e18 is completely safe!)
    let mut steps = 1usize;
    let mut mod_max: i128 = p as i128;
    while mod_max <= 1_000_000_000_000_000i128 / (p as i128) && steps < 48 {
        mod_max *= p as i128;
        steps += 1;
    }
    let p128 = p as i128;
    let mut sgn_i = vec![[[0i128; D]; 3]; r_terms];
    for t in 0..r_terms {
        for m in 0..3 {
            for a in 0..D {
                sgn_i[t][m][a] = if maps[t].sgn[m][a] > 0.0 { 1 } else if maps[t].sgn[m][a] < 0.0 { -1 } else { 0 };
            }
        }
    }

    for tr in 0..tries {
        let mut x = vec![0i128; n_var];
        for k in 0..n_var {
            let v = x_fp[k];
            x[k] = if v > p / 2 { (v - p) as i128 } else { v as i128 };
        }
        // Perturb free coords by multiples of p (for tr > 0) to explore small integer lifts
        if tr > 0 {
            for &fc in free_cols {
                let d = ((rng.next_u64() % 3) as i128) - 1; // -1, 0, +1
                x[fc] += d * p128;
            }
        }
        // Lift step by step: x satisfies F(x) == 0 (mod p^k) -> update pivot coords by delta * p^k
        let mut pk: i128 = p128;
        let mut u = vec![[0i128; D]; r_terms];
        let mut v = vec![[0i128; D]; r_terms];
        let mut w = vec![[0i128; D]; r_terms];
        for _step in 1..steps {
            let pk_next = pk * p128;
            for t in 0..r_terms {
                for a in 0..D {
                    u[t][a] = (sgn_i[t][0][a] * x[maps[t].var[0][a]]).rem_euclid(pk_next);
                    v[t][a] = (sgn_i[t][1][a] * x[maps[t].var[1][a]]).rem_euclid(pk_next);
                    w[t][a] = (sgn_i[t][2][a] * x[maps[t].var[2][a]]).rem_euclid(pk_next);
                }
            }
            let mut r_vec = [0i64; NEQ];
            for (ei, &(a, b, c, tgt)) in eqs_i.iter().enumerate() {
                let mut acc = (-(tgt as i128)).rem_euclid(pk_next);
                for t in 0..r_terms {
                    let uv = (u[t][a] * v[t][b]).rem_euclid(pk_next);
                    acc = (acc + uv * w[t][c]).rem_euclid(pk_next);
                }
                debug_assert_eq!(acc % pk, 0);
                r_vec[ei] = ((acc / pk) % p128) as i64;
            }
            for i in 0..NEQ {
                let mut sum = 0i64;
                for j in 0..NEQ {
                    sum += j_inv_fp[i * NEQ + j] * r_vec[j];
                }
                let d = (-sum).rem_euclid(p);
                if d != 0 {
                    x[piv_cols[i]] = (x[piv_cols[i]] + (d as i128) * pk).rem_euclid(pk_next);
                }
            }
            // Keep free coords exact mod pk_next
            for &fc in free_cols { x[fc] = x[fc].rem_euclid(pk_next); }
            pk = pk_next;
        }
        // Rational reconstruction check at modulus `pk`!
        let mut rats = Vec::with_capacity(n_var);
        let mut ok_rec = true;
        for &xv in &x {
            if let Some(rq) = recon_mod_i128(xv, pk) {
                rats.push(rq);
            } else {
                ok_rec = false;
                break;
            }
        }
        if ok_rec {
            // Convert to f64 just for label/check AND run exact i128 verification via analyze_and_verify_solution!
            let xf: Vec<f64> = rats.iter().map(|&(a, b)| (a as f64) / (b as f64)).collect();
            let (l2, linf) = eval_z3_full512_linf(&xf, maps, &oct_dense());
            if linf < 1e-11 {
                println!("  *** S3 p-ADIC HENSEL RECONSTRUCTION HIT (p={p}, try={tr}, res_l2={l2:.3e})!! ***");
                analyze_and_verify_solution(&format!("s3_padic_p{p}_t{tr}"), &xf, maps, false, out_dir);
                return true;
            }
        }
    }
    false
}

pub fn s3_fp_main(args: &[String]) -> i32 {
    if let Err(e) = verify_p3_automorphism() { eprintln!("oct-s3-fp: {e}"); return 2; }
    let Some((pi2, s2)) = find_s3_involution() else { eprintln!("no P2"); return 2; };
    let mut primes: Vec<i64> = vec![2, 3, 5, 7];
    let mut secs_per_p = 12.0f64;
    let mut out_dir: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--primes" => {
                primes = args[i + 1].split(',').filter_map(|s| s.trim().parse().ok()).collect();
                i += 2;
            }
            "--secs" => { secs_per_p = args[i + 1].parse().unwrap_or(12.0); i += 2; }
            "--out" => { out_dir = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }

    let target = oct_dense();
    let eqs_f = build_s3_equations(pi2, s2, &target);
    let eqs_i: Vec<(usize, usize, usize, i32)> = eqs_f.iter().map(|&(a, b, c, t, _)| (a, b, c, t.round() as i32)).collect();
    let (maps, n_var) = build_s3_maps(pi2, s2, 3, 3);
    const NEQ: usize = 88;
    let r_terms = maps.len();
    assert_eq!(n_var, 108);
    assert_eq!(r_terms, 24);

    // Precompute exact integer signs and variable -> occurrences list `(t, m, coord, sgn)`
    let mut sgn_i = vec![[[0i64; D]; 3]; r_terms];
    let mut var_occ: Vec<Vec<(usize, usize, usize, i64)>> = vec![Vec::new(); n_var];
    for t in 0..r_terms {
        for m in 0..3 {
            for a in 0..D {
                let sg: i64 = if maps[t].sgn[m][a] > 0.0 { 1 } else if maps[t].sgn[m][a] < 0.0 { -1 } else { 0 };
                sgn_i[t][m][a] = sg;
                if sg != 0 {
                    var_occ[maps[t].var[m][a]].push((t, m, a, sg));
                }
            }
        }
    }
    // Precompute equation index lists for each `(mode, coord)` -> list of `(ei, a, b, c)`
    let mut eq_by_mc: [[Vec<usize>; D]; 3] = Default::default();
    for (ei, &(a, b, c, _)) in eqs_i.iter().enumerate() {
        eq_by_mc[0][a].push(ei);
        eq_by_mc[1][b].push(ei);
        eq_by_mc[2][c].push(ei);
    }

    for p in primes {
        let t0 = Instant::now();
        let mut rng = Rng::new(980001u64 ^ ((p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let mut tgt_p = [0i64; NEQ];
        for (ei, &(_, _, _, tgt)) in eqs_i.iter().enumerate() {
            tgt_p[ei] = (tgt as i64).rem_euclid(p);
        }

        let mut best_err = NEQ;
        let mut solutions = 0usize;
        let mut smooth_sols = 0usize;
        let mut restarts = 0usize;
        let mut total_steps = 0u64;

        let mut x = vec![0i64; n_var];
        let mut u = vec![[0i64; D]; r_terms];
        let mut v = vec![[0i64; D]; r_terms];
        let mut w = vec![[0i64; D]; r_terms];
        let mut res = [0i64; NEQ];
        let mut df = [0i64; NEQ];
        let mut touched_flag = [0u32; NEQ];
        let mut touched_list = Vec::with_capacity(NEQ);
        let mut stamp = 1u32;

        while t0.elapsed().as_secs_f64() < secs_per_p && solutions < 5 {
            restarts += 1;
            for k in 0..n_var { x[k] = (rng.next_u64() % (p as u64)) as i64; }
            for t in 0..r_terms {
                for a in 0..D {
                    u[t][a] = (sgn_i[t][0][a] * x[maps[t].var[0][a]]).rem_euclid(p);
                    v[t][a] = (sgn_i[t][1][a] * x[maps[t].var[1][a]]).rem_euclid(p);
                    w[t][a] = (sgn_i[t][2][a] * x[maps[t].var[2][a]]).rem_euclid(p);
                }
            }
            let mut err = 0usize;
            for (ei, &(a, b, c, _)) in eqs_i.iter().enumerate() {
                let mut s = -tgt_p[ei];
                for t in 0..r_terms { s += u[t][a] * v[t][b] * w[t][c]; }
                res[ei] = s.rem_euclid(p);
                if res[ei] != 0 { err += 1; }
            }

            // Fast simulated annealing / WalkSAT loop (60,000 steps per restart)
            let n_steps = 60_000usize;
            for step in 0..n_steps {
                if err == 0 { break; }
                total_steps += 1;
                // Annealing temperature from 1.2 -> 0.08
                let frac = (step as f64) / (n_steps as f64);
                let temp = 1.2 * (0.06f64).powf(frac);

                // Pick a variable: 60% from a random unsatisfied equation, 40% uniform random
                let k = if (rng.next_u64() % 10) < 6 {
                    // Pick an unsatisfied eq
                    let mut pick = (rng.next_u64() as usize) % NEQ;
                    while res[pick] == 0 { pick = (pick + 1) % NEQ; }
                    let (a, b, c, _) = eqs_i[pick];
                    let t = (rng.next_u64() as usize) % r_terms;
                    let m = (rng.next_u64() as usize) % 3;
                    let coord = match m { 0 => a, 1 => b, _ => c };
                    maps[t].var[m][coord]
                } else {
                    (rng.next_u64() as usize) % n_var
                };

                // Compute linear derivative df[ei] w.r.t. x[k] (note: each term uses x[k] at most once per mode,
                // wait: in fix_p3, e2/e4/e6 share the same var in mode m, so each (t, m, coord) only affects
                // equations with that coord — NEVER quadratic in x[k] since all occurrences of k are in ONE mode m!).
                stamp = stamp.wrapping_add(1);
                if stamp == 0 { touched_flag.fill(0); stamp = 1; }
                touched_list.clear();
                for &(t, m, coord, sg) in &var_occ[k] {
                    for &ei in &eq_by_mc[m][coord] {
                        let (a, b, c, _) = eqs_i[ei];
                        let other = match m {
                            0 => v[t][b] * w[t][c],
                            1 => u[t][a] * w[t][c],
                            _ => u[t][a] * v[t][b],
                        };
                        let d_term = sg * other;
                        if d_term == 0 { continue; }
                        if touched_flag[ei] != stamp {
                            touched_flag[ei] = stamp;
                            touched_list.push(ei);
                            df[ei] = d_term;
                        } else {
                            df[ei] += d_term;
                        }
                    }
                }
                if touched_list.is_empty() { continue; }

                // Test all nonzero deltas d in 1..p
                let mut best_d = 0i64;
                let mut best_delta_err = i32::MAX;
                for d in 1..p {
                    let mut de = 0i32;
                    for &ei in &touched_list {
                        let old_nz = (res[ei] != 0) as i32;
                        let new_v = (res[ei] + d * df[ei]).rem_euclid(p);
                        let new_nz = (new_v != 0) as i32;
                        de += new_nz - old_nz;
                    }
                    if de < best_delta_err || (de == best_delta_err && (rng.next_u64() & 1) == 0) {
                        best_delta_err = de;
                        best_d = d;
                    }
                }

                let accept = if best_delta_err <= 0 {
                    true
                } else {
                    let prob = (-(best_delta_err as f64) / temp).exp();
                    let u01 = ((rng.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64);
                    u01 < prob
                };
                if accept && best_d != 0 {
                    x[k] = (x[k] + best_d) % p;
                    for &ei in &touched_list {
                        let old_nz = (res[ei] != 0) as i32;
                        res[ei] = (res[ei] + best_d * df[ei]).rem_euclid(p);
                        let new_nz = (res[ei] != 0) as i32;
                        err = (err as i32 + new_nz - old_nz) as usize;
                    }
                    for &(t, m, coord, sg) in &var_occ[k] {
                        let nv = (sg * x[k]).rem_euclid(p);
                        match m {
                            0 => u[t][coord] = nv,
                            1 => v[t][coord] = nv,
                            _ => w[t][coord] = nv,
                        }
                    }
                    if err < best_err { best_err = err; }
                }
            }

            if err == 0 {
                solutions += 1;
                // Build exact 88 x 108 Jacobian over F_p and compute its rank!
                let mut j_fp = vec![0i64; NEQ * n_var];
                for (ei, &(a, b, c, _)) in eqs_i.iter().enumerate() {
                    for t in 0..r_terms {
                        let ua = u[t][a]; let vb = v[t][b]; let wc = w[t][c];
                        let k0 = maps[t].var[0][a]; let s0 = sgn_i[t][0][a];
                        let k1 = maps[t].var[1][b]; let s1 = sgn_i[t][1][b];
                        let k2 = maps[t].var[2][c]; let s2 = sgn_i[t][2][c];
                        if s0 != 0 { j_fp[ei * n_var + k0] = (j_fp[ei * n_var + k0] + s0 * vb * wc).rem_euclid(p); }
                        if s1 != 0 { j_fp[ei * n_var + k1] = (j_fp[ei * n_var + k1] + s1 * ua * wc).rem_euclid(p); }
                        if s2 != 0 { j_fp[ei * n_var + k2] = (j_fp[ei * n_var + k2] + s2 * ua * vb).rem_euclid(p); }
                    }
                }
                let (j_rank, piv_cols, free_cols) = fp_rref_rank(&j_fp, NEQ, n_var, p);
                println!(
                    "  [FOUND F_{p} S3 r=24 #{solutions}!] restart={restarts} t={:.2}s jac_rank={j_rank}/88",
                    t0.elapsed().as_secs_f64()
                );

                // Save F2 or F3 scheme for independent verification + lift/lift-quad/f3lift!
                if (p == 2 || p == 3) && out_dir.is_some() {
                    let dir = out_dir.as_deref().unwrap();
                    let _ = std::fs::create_dir_all(dir);
                    let path = format!("{dir}/oct_r24_s3_f{p}_{solutions}.scheme.txt");
                    let mut out = format!("# S3-equivariant octonion rank-24 over F{p} (jac_rank={j_rank}/88)\nshape=oct\nring=F{p}\n");
                    let fmt_f = |val: i64| -> String {
                        if p == 2 { format!("{}", val % 2) }
                        else { match val.rem_euclid(3) { 0 => "0".into(), 1 => "1".into(), _ => "-1".into() } }
                    };
                    for t in 0..r_terms {
                        let fu = (0..D).map(|a| fmt_f(u[t][a])).collect::<Vec<_>>().join(",");
                        let fv = (0..D).map(|a| fmt_f(v[t][a])).collect::<Vec<_>>().join(",");
                        let fw = (0..D).map(|a| fmt_f(w[t][a])).collect::<Vec<_>>().join(",");
                        out.push_str(&format!("{t}: {fu} | {fv} | {fw}\n"));
                    }
                    let _ = std::fs::write(&path, out);
                    println!("    saved {path}");
                }

                if j_rank == NEQ {
                    smooth_sols += 1;
                    let mut jsq = vec![0i64; NEQ * NEQ];
                    for r in 0..NEQ {
                        for (ci, &c) in piv_cols.iter().enumerate() {
                            jsq[r * NEQ + ci] = j_fp[r * n_var + c];
                        }
                    }
                    if let Some(j_inv) = fp_invert_square(&jsq, NEQ, p) {
                        s3_padic_hensel_try(p, &x, &maps, &eqs_i, &piv_cols, &free_cols, &j_inv, &mut rng, 16, out_dir.as_deref());
                    }
                }
            }
        }
        println!(
            "F_{p:<2} S3 r=24 summary: best_err={best_err:>2}/88 sols={solutions} smooth={smooth_sols} restarts={restarts} steps={total_steps} t={:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }
    0
}

/// Exact integer S3-irrep basis matrix `M[raw][irrep]` for R^8:
///   c0: e0                (1_+, P2=+1)
///   c1: e1                (1_+, P2=+1)
///   c2: e2 + e4 + e6      (1_-, P2=-1)
///   c3: e3 + e5 - e7      (1_-, P2=-1)
///   c4: e4 - e6           (2_+, P2=+1)
///   c5: e5 + e7           (2_+, P2=+1)
///   c6: 2*e2 - e4 - e6    (2_-, P2=-1)
///   c7: 2*e3 - e5 + e7    (2_-, P2=-1)
const IRREP_M: [[f64; D]; D] = [
    [1.0, 0.0, 0.0, 0.0,  0.0, 0.0,  0.0,  0.0], // e0
    [0.0, 1.0, 0.0, 0.0,  0.0, 0.0,  0.0,  0.0], // e1
    [0.0, 0.0, 1.0, 0.0,  0.0, 0.0,  2.0,  0.0], // e2
    [0.0, 0.0, 0.0, 1.0,  0.0, 0.0,  0.0,  2.0], // e3
    [0.0, 0.0, 1.0, 0.0,  1.0, 0.0, -1.0,  0.0], // e4
    [0.0, 0.0, 0.0, 1.0,  0.0, 1.0,  0.0, -1.0], // e5
    [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0,  0.0], // e6
    [0.0, 0.0, 0.0,-1.0,  0.0, 1.0,  0.0,  1.0], // e7
];

/// Map a 108-var S3-irrep vector `c` (first 36 = fix-pairs unchanged, last 72 = 3*3*8 in IRREP_M)
/// into raw 108-var S3 coordinates `x`.
fn irrep_to_raw(c: &[f64]) -> Vec<f64> {
    let mut x = c.to_vec();
    for g in 0..3 {
        for m in 0..3 {
            let b = 36 + g * 24 + m * 8;
            for r in 0..D {
                let mut s = 0.0;
                for col in 0..D { s += IRREP_M[r][col] * c[b + col]; }
                x[b + r] = s;
            }
        }
    }
    x
}

/// Evaluate residual and Jacobian w.r.t. 108 irrep variables `c` (using chain rule `J_c = J_x * d(raw)/d(irrep)`).
fn eval_s3_irrep_res_jac(
    c: &[f64],
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, f64, usize)],
    res: &mut [f64],
    jac_c: Option<&mut [f64]>,
) -> f64 {
    let x = irrep_to_raw(c);
    let n_var = c.len();
    let n_eq = eqs.len();
    if let Some(jc) = jac_c {
        let mut jx = vec![0.0f64; n_eq * n_var];
        let sq = eval_z3_res_and_jac(&x, maps, eqs, res, Some(&mut jx));
        for ei in 0..n_eq {
            let row = ei * n_var;
            for k in 0..36 { jc[row + k] = jx[row + k]; }
            for g in 0..3 {
                for m in 0..3 {
                    let b = 36 + g * 24 + m * 8;
                    for col in 0..D {
                        let mut s = 0.0;
                        for r in 0..D { s += jx[row + b + r] * IRREP_M[r][col]; }
                        jc[row + b + col] = s;
                    }
                }
            }
        }
        sq
    } else {
        eval_z3_res_and_jac(&x, maps, eqs, res, None)
    }
}

/// LM solver on a free subset of the 108 S3-irrep coordinates `c` (pinned coordinates stay 0.0).
fn solve_s3_irrep_mask(
    free_mask: &[bool; 108],
    maps: &[Z3TermMap],
    eqs: &[(usize, usize, usize, f64, usize)],
    target: &[f64; M],
    seed: u64,
    lm_steps: usize,
) -> (f64, f64, Vec<f64>) {
    let n_eq = eqs.len();
    let free_cols: Vec<usize> = (0..108).filter(|&k| free_mask[k]).collect();
    let nf = free_cols.len();
    let mut rng = Rng::new(seed);
    let mut c = vec![0.0f64; 108];
    for &k in &free_cols { c[k] = 0.4 * randn(&mut rng); }
    let mut c2 = c.clone();
    let mut res = vec![0.0f64; n_eq];
    let mut res2 = vec![0.0f64; n_eq];
    let mut jac = vec![0.0f64; n_eq * 108];
    let mut sq = eval_s3_irrep_res_jac(&c, maps, eqs, &mut res, None);
    let mut lam = 1e-2f64;
    let use_dual = nf >= n_eq;
    let dim = if use_dual { n_eq } else { nf };
    let mut mat = vec![0.0f64; dim * dim];
    let mut matw = vec![0.0f64; dim * dim];
    let mut rhs = vec![0.0f64; dim];
    for _ in 0..lm_steps {
        if sq < 1e-29 { break; }
        sq = eval_s3_irrep_res_jac(&c, maps, eqs, &mut res, Some(&mut jac));
        if use_dual {
            for i in 0..n_eq {
                for j in 0..=i {
                    let mut s = 0.0;
                    for &fc in &free_cols { s += jac[i * 108 + fc] * jac[j * 108 + fc]; }
                    mat[i * n_eq + j] = s; mat[j * n_eq + i] = s;
                }
            }
        } else {
            for a in 0..nf {
                let ca = free_cols[a];
                for b in 0..=a {
                    let cb = free_cols[b];
                    let mut s = 0.0;
                    for i in 0..n_eq { s += jac[i * 108 + ca] * jac[i * 108 + cb]; }
                    mat[a * nf + b] = s; mat[b * nf + a] = s;
                }
            }
        }
        let mut ok = false;
        for _ in 0..10 {
            matw.copy_from_slice(&mat);
            if use_dual {
                for i in 0..n_eq { matw[i * n_eq + i] += lam; rhs[i] = -res[i]; }
            } else {
                for a in 0..nf {
                    matw[a * nf + a] += lam;
                    let ca = free_cols[a];
                    let mut s = 0.0;
                    for i in 0..n_eq { s -= jac[i * 108 + ca] * res[i]; }
                    rhs[a] = s;
                }
            }
            if !cholesky(&mut matw, dim) { lam *= 10.0; continue; }
            cholesky_solve(&matw, dim, &mut rhs);
            c2.copy_from_slice(&c);
            if use_dual {
                for &fc in &free_cols {
                    let mut d = 0.0;
                    for i in 0..n_eq { d += jac[i * 108 + fc] * rhs[i]; }
                    c2[fc] += d;
                }
            } else {
                for a in 0..nf { c2[free_cols[a]] += rhs[a]; }
            }
            let sq2 = eval_s3_irrep_res_jac(&c2, maps, eqs, &mut res2, None);
            if sq2 < sq {
                c.copy_from_slice(&c2);
                sq = sq2;
                lam = (lam * 0.25).max(1e-15);
                ok = true;
                break;
            } else {
                lam *= 5.0;
                if lam > 1e8 { break; }
            }
        }
        if !ok { break; }
    }
    let x = irrep_to_raw(&c);
    let (l2, _linf) = eval_z3_full512_linf(&x, maps, target);
    let ma = c.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    (l2, ma, c)
}

/// `fmm oct-s3-irrep [--starts N] [--out DIR]`: probes exact S3-irrep subspace restrictions
/// (`1_+, 1_-, 2_+, 2_-` basis where P2 is purely diagonal!) for sparse / algebraic / rational
/// rank-24 octonion solutions!
pub fn s3_irrep_main(args: &[String]) -> i32 {
    if let Err(e) = verify_p3_automorphism() { eprintln!("oct-s3-irrep: {e}"); return 2; }
    let Some((pi2, s2)) = find_s3_involution() else { eprintln!("no P2"); return 2; };
    let mut starts = 60usize;
    let mut out_dir: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--starts" => { starts = args[i + 1].parse().unwrap_or(60); i += 2; }
            "--out" => { out_dir = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }
    let target = oct_dense();
    let eqs_f = build_s3_equations(pi2, s2, &target);
    let eqs_u: Vec<(usize, usize, usize, f64, usize)> = eqs_f.iter().map(|&(a, b, c, t, _)| (a, b, c, t, 1)).collect();
    let (maps, _) = build_s3_maps(pi2, s2, 3, 3);

    // Build clean irrep-subspace masks on the 108 irrep variables
    let mk_mask = |f: &dyn Fn(usize) -> bool| -> [bool; 108] {
        let mut m = [true; 108];
        for k in 0..108 { m[k] = f(k); }
        m
    };
    let specs: Vec<(&str, [bool; 108])> = vec![
        // Kill 2_- (c6,c7) on mode 0 (u) of all 3 S3-orbits: -6 vars -> 2D!
        ("u_no2m", mk_mask(&|k| !(k >= 36 && ((k - 36) % 24) < 8 && ((k - 36) % 8 >= 6)))),
        // Kill 2_+ (c4,c5) on mode 0 (u) of all 3 S3-orbits: -6 vars -> 2D!
        ("u_no2p", mk_mask(&|k| !(k >= 36 && ((k - 36) % 24) < 8 && (((k - 36) % 8) == 4 || ((k - 36) % 8) == 5)))),
        // Kill 2_- on ALL 3 modes of orb 0: -6 vars -> 2D!
        ("orb0_no2m", mk_mask(&|k| !(k >= 36 && k < 60 && ((k - 36) % 8 >= 6)))),
        // Kill 2_- on ALL 3 modes of orbs 0 & 1: -12 vars!
        ("orb01_no2m", mk_mask(&|k| !(k >= 36 && k < 84 && ((k - 36) % 8 >= 6)))),
        // Kill 2_- on u & v of all 3 orbits: -12 vars!
        ("uv_no2m", mk_mask(&|k| !(k >= 36 && ((k - 36) % 24) < 16 && ((k - 36) % 8 >= 6)))),
        // Kill 2_- on ALL 3 modes of ALL 3 orbits: -18 vars!
        ("all_no2m", mk_mask(&|k| !(k >= 36 && ((k - 36) % 8 >= 6)))),
        // Kill H (c0..c3) on u,v and H^perp (c4..c7) on w of orb 0: -12 vars!
        ("orb0_HpHpH", mk_mask(&|k| {
            if k >= 36 && k < 60 {
                let off = k - 36;
                let m = off / 8; let j = off % 8;
                if m < 2 { j >= 4 } else { j < 4 }
            } else { true }
        })),
        // Kill H on u of orb 0, H on v of orb 1, H on w of orb 2: -12 vars!
        ("diag_Hp_1mode", mk_mask(&|k| {
            if k >= 36 {
                let g = (k - 36) / 24;
                let m = ((k - 36) % 24) / 8;
                let j = (k - 36) % 8;
                !(g == m && j < 4)
            } else { true }
        })),
        // Kill 1_+ (e0,e1) on mode 0 of all 3 fix-pairs (-6 vars -> 2D!)
        ("fix_u_no1p", mk_mask(&|k| !(k < 36 && (k % 12) < 2))),
        // Kill 1_- (h2,h3) on mode 0 of all 3 fix-pairs (-6 vars -> 2D!)
        ("fix_u_no1m", mk_mask(&|k| !(k < 36 && (k % 12) >= 2 && (k % 12) < 4))),
        // Kill 1_+ on u and 1_- on v of all 3 fix-pairs (-12 vars!)
        ("fix_u1m_v1p", mk_mask(&|k| !(k < 36 && (((k % 12) < 2) || ((k % 12) >= 6 && (k % 12) < 8))))),
        // Even/odd tau-splitting on u of all 3 orbits (c1=c3=c5=c7=0): -12 vars!
        ("orb_u_even_tau", mk_mask(&|k| !(k >= 36 && ((k - 36) % 24) < 8 && ((k - 36) % 2 == 1)))),
        // Kill c6,c7 on u of all 3 orbits AND c7 on v of orb 0,1 (-8 vars -> 0D SQUARE!!)
        ("u_no2m_v01_c7", mk_mask(&|k| {
            if k >= 36 && ((k - 36) % 24) < 8 && ((k - 36) % 8 >= 6) { return false; }
            if k == 36 + 8 + 7 || k == 60 + 8 + 7 { return false; }
            true
        })),
    ];

    for (label, mask) in &specs {
        let nf = mask.iter().filter(|&&b| b).count();
        let mut conv = 0usize;
        let mut best_l2 = f64::INFINITY;
        let mut best_ma = 0.0f64;
        let mut best_c: Option<Vec<f64>> = None;
        for s in 0..starts {
            let seed = 990001u64.wrapping_add((s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (l2, ma, c) = solve_s3_irrep_mask(mask, &maps, &eqs_u, &target, seed, 260);
            if l2 < 1e-11 && ma < 50.0 {
                conv += 1;
                if best_c.is_none() || ma < best_ma {
                    best_l2 = l2; best_ma = ma; best_c = Some(c);
                }
            } else if best_c.is_none() && l2 < best_l2 {
                best_l2 = l2; best_ma = ma;
            }
        }
        println!(
            "{label:<18} free={nf:>3}/108 (geom={:>2}) conv={conv:>2}/{starts} best_l2={best_l2:.3e} max_abs={best_ma:.3}",
            (nf as isize) - 100
        );
        if let Some(mut bc) = best_c {
            // Gauge-normalize each generator's u and v largest irrep entry -> +1.0!
            for j in 0..3 {
                let base = j * 12;
                for m in 0..2 {
                    let mut bi = 0; let mut bv = 0.0;
                    for t in 0..4 { if bc[base + m * 4 + t].abs() > bv { bv = bc[base + m * 4 + t].abs(); bi = t; } }
                    let sc = bc[base + m * 4 + bi];
                    if sc.abs() > 1e-12 {
                        for t in 0..4 { bc[base + m * 4 + t] /= sc; }
                        for t in 0..4 { bc[base + 2 * 4 + t] *= sc; }
                    }
                }
            }
            for g in 0..3 {
                let base = 36 + g * 24;
                for m in 0..2 {
                    let mut bi = 0; let mut bv = 0.0;
                    for t in 0..8 { if bc[base + m * 8 + t].abs() > bv { bv = bc[base + m * 8 + t].abs(); bi = t; } }
                    let sc = bc[base + m * 8 + bi];
                    if sc.abs() > 1e-12 {
                        for t in 0..8 { bc[base + m * 8 + t] /= sc; }
                        for t in 0..8 { bc[base + 2 * 8 + t] *= sc; }
                    }
                }
            }
            let x_raw = irrep_to_raw(&bc);
            analyze_and_verify_solution(&format!("irrep_{label}"), &x_raw, &maps, false, out_dir.as_deref());
        }
    }
    0
}
