//! `fmm lift-oct FILE [STEPS]`: 3-adic lifting of an F3 octonion scheme with ALL 24r coordinates
//! free (no support constraint), independent of the search and of `f3lift`.
//!
//! The tensor is built here by Cayley--Dickson doubling. Write `x` for the 24r integer
//! coordinates (u, v, w of each term, representatives in {-1,0,1}) and `F(x)` for the 512 entries
//! of `sum u (x) v (x) w - T`. Step s: if F(x) == 0 (mod 3^s), a lift to 3^(s+1) of the form
//! `x + 3^s * delta` exists iff `J(x mod 3) * delta == -F(x) / 3^s (mod 3)` is consistent.
//! For s = 1 this is an exact criterion for the existence of ANY lift modulo 9. Later steps take
//! the particular solution with free variables set to zero, so a failure at s >= 2 refutes only
//! this lifting path. Every step re-checks F(x) == 0 (mod 3^s) on the integer vector itself.
//! Arithmetic is in i128; STEPS is capped at 24 (coordinates below 3^25, products below 2^127).

use std::fs;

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

fn m3(x: i128) -> i128 {
    x.rem_euclid(3)
}

/// Parses `idx: uuuuuuuu vvvvvvvv wwwwwwww` lines over {+,-,0}.
fn parse(txt: &str) -> Result<Vec<i128>, String> {
    let mut x = Vec::new();
    for line in txt.lines() {
        let Some((_, body)) = line.split_once(": ") else { continue };
        let parts: Vec<&str> = body.split_whitespace().collect();
        if parts.len() != 3 {
            continue;
        }
        for p in &parts {
            if p.len() != 8 {
                return Err(format!("factor {p:?} does not have 8 entries"));
            }
            for ch in p.chars() {
                x.push(match ch {
                    '+' => 1,
                    '-' => -1,
                    '0' => 0,
                    _ => return Err(format!("bad entry {ch:?}")),
                });
            }
        }
    }
    if x.is_empty() {
        return Err("no terms".into());
    }
    Ok(x)
}

pub fn main(args: &[String]) -> i32 {
    if args.is_empty() || args.len() > 2 {
        eprintln!("usage: fmm lift-oct F3_SCHEME.txt [STEPS<=24]");
        return 2;
    }
    let steps: u32 = match args.get(1).map(|s| s.parse::<u32>()) {
        None => 24,
        Some(Ok(s)) if (1..=24).contains(&s) => s,
        _ => {
            eprintln!("lift-oct: STEPS must be in 1..=24");
            return 2;
        }
    };
    let mut x = match fs::read_to_string(&args[0]).map_err(|e| e.to_string()).and_then(|t| parse(&t)) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("lift-oct: {e}");
            return 2;
        }
    };
    let n = x.len();
    let r = n / 24;
    let e = |a: usize| -> Vec<i128> { (0..8).map(|k| (k == a) as i128).collect() };
    let mut tt = [[[0i128; 8]; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            for (k, v) in cd_mul(&e(i), &e(j)).into_iter().enumerate() {
                tt[i][j][k] = v;
            }
        }
    }
    let resid = |x: &[i128]| -> Vec<i128> {
        let mut f = vec![0i128; 512];
        for i in 0..8 {
            for j in 0..8 {
                for k in 0..8 {
                    let mut s = -tt[i][j][k];
                    for b in (0..r).map(|rho| 24 * rho) {
                        s += x[b + i] * x[b + 8 + j] * x[b + 16 + k];
                    }
                    f[(i * 8 + j) * 8 + k] = s;
                }
            }
        }
        f
    };
    // Jacobian modulo 3; it depends only on x modulo 3.
    let mut jac = vec![vec![0i128; n]; 512];
    for i in 0..8 {
        for j in 0..8 {
            for k in 0..8 {
                let row = (i * 8 + j) * 8 + k;
                for b in (0..r).map(|rho| 24 * rho) {
                    jac[row][b + i] = m3(jac[row][b + i] + x[b + 8 + j] * x[b + 16 + k]);
                    jac[row][b + 8 + j] = m3(jac[row][b + 8 + j] + x[b + i] * x[b + 16 + k]);
                    jac[row][b + 16 + k] = m3(jac[row][b + 16 + k] + x[b + i] * x[b + 8 + j]);
                }
            }
        }
    }
    let bad = resid(&x).iter().filter(|&&v| m3(v) != 0).count();
    println!("oct F3 scheme: rank={r} unknowns={n} equations=512 entries_wrong_mod3={bad}");
    if bad != 0 {
        println!("not a scheme modulo 3");
        return 1;
    }
    let mut pw: i128 = 3;
    for s in 1..=steps {
        let f = resid(&x);
        if f.iter().any(|v| v % pw != 0) {
            println!("internal error: F(x) is not 0 modulo 3^{s}");
            return 1;
        }
        let mut mat: Vec<Vec<i128>> = (0..512)
            .map(|row| {
                let mut v = jac[row].clone();
                v.push(m3(-(f[row] / pw)));
                v
            })
            .collect();
        let mut rk = 0;
        let mut pivots = Vec::new();
        for col in 0..n {
            let Some(p) = (rk..512).find(|&i| mat[i][col] != 0) else { continue };
            mat.swap(rk, p);
            let inv = if mat[rk][col] == 1 { 1 } else { 2 };
            for c in 0..=n {
                mat[rk][c] = m3(mat[rk][c] * inv);
            }
            for i in 0..512 {
                if i != rk && mat[i][col] != 0 {
                    let fct = mat[i][col];
                    for c in 0..=n {
                        mat[i][c] = m3(mat[i][c] - fct * mat[rk][c]);
                    }
                }
            }
            pivots.push(col);
            rk += 1;
        }
        let incons = (rk..512).filter(|&i| mat[i][n] != 0).count();
        if incons > 0 {
            let what = if s == 1 { "no lift modulo 9 exists" } else { "this path stops" };
            println!("step {s}: 3^{s} -> 3^{}: rank(J mod 3)={rk}, {incons} inconsistent rows: {what}", s + 1);
            return 0;
        }
        for (row, &col) in pivots.iter().enumerate() {
            x[col] += pw * mat[row][n];
        }
        pw *= 3;
        println!("step {s}: 3^{s} -> 3^{}: rank(J mod 3)={rk}, consistent", s + 1);
    }
    let ok = resid(&x).iter().all(|v| v % pw == 0);
    println!("lifted scheme satisfies the equations modulo 3^{}: {ok}", steps + 1);
    if ok { 0 } else { 1 }
}
