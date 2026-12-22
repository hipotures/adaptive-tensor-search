//! CPU-only lifting. A finite-field incumbent remains independent of its lift.
use crate::{catalog, core};
use anyhow::{bail, Context, Result};
use fmm::{
    f3lift, lift,
    scheme::{Ring, Scheme},
};
use serde_json::{json, Value};
use std::{fs, path::Path, time::Instant};

pub type RationalTerms = Vec<[Vec<(i64, i64)>; 3]>;

enum Witness {
    Ternary(Scheme),
    Rational(RationalTerms),
}

/// Check dimensions and coefficient domains before the exact rational verifier.
pub fn verify_rational(input: &Scheme, terms: &RationalTerms) -> Result<()> {
    if terms.len() != input.rank()
        || terms.iter().any(|term| {
            term.iter().zip(input.fmt.dims()).any(|(factor, dim)| {
                factor.len() != dim
                    || factor.iter().any(|&(_, den)| den <= 0)
                    || factor.iter().all(|&(num, _)| num == 0)
            })
        })
    {
        bail!("invalid rational lift dimensions or coefficients");
    }
    if !f3lift::verify_rational(input, terms) {
        bail!("independent rational verification failed");
    }
    Ok(())
}

fn ternary_from_rational(input: &Scheme, terms: &RationalTerms) -> Result<Option<Scheme>> {
    let mut scheme = Scheme {
        fmt: input.fmt,
        ring: Ring::ZT,
        terms: vec![[0; 3]; terms.len()],
        neg: vec![[0; 3]; terms.len()],
        two: Vec::new(),
    };
    for (t, term) in terms.iter().enumerate() {
        for (d, factor) in term.iter().enumerate() {
            for (i, &(num, den)) in factor.iter().enumerate() {
                // Compare exact rational values, including unreduced fractions.
                if num == den {
                    scheme.terms[t][d] |= 1u128 << i;
                } else if num == -den {
                    scheme.neg[t][d] |= 1u128 << i;
                } else if num != 0 {
                    return Ok(None);
                }
            }
        }
    }
    scheme.verify().map_err(anyhow::Error::msg)?;
    Ok(Some(scheme))
}

pub fn rational_text(input: &Scheme, terms: &RationalTerms, name: &str) -> String {
    let mut text = format!(
        "# name={name}\n# rank={}\n# field=Q (exact lift of {})\nshape={}\n",
        input.rank(),
        input.ring.name(),
        input.fmt
    );
    for (i, term) in terms.iter().enumerate() {
        let factors = term
            .iter()
            .map(|factor| {
                factor
                    .iter()
                    .map(|&(n, d)| {
                        if d == 1 {
                            n.to_string()
                        } else {
                            format!("{n}/{d}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect::<Vec<_>>();
        text.push_str(&format!("{i}: {}\n", factors.join(" | ")));
    }
    text
}

fn attempt(input: &Scheme, f3_quad: bool, attempts: u32) -> Result<(Option<Witness>, Value)> {
    input.verify().map_err(anyhow::Error::msg)?;
    let attempts = attempts.max(1);
    let (rational, diagnostics) = match input.ring {
        Ring::F2 => {
            let gen4 = lift::general_mod4(input);
            if !gen4 {
                let diagnostics = json!({
                    "general_mod4": false,
                    "ternary_mod4": false,
                    "ternary_exhaustive": false,
                    "ternary_best_violations": null,
                    "hensel": {"status": "mod4_inconsistent"}
                });
                return Ok((None, diagnostics));
            }
            let ternary = lift::ternary_lift(input, 1 << 22, input.fingerprint());
            let mut diagnostics = json!({
                "general_mod4": true,
                "ternary_mod4": ternary.mod4_consistent,
                "ternary_exhaustive": ternary.exhaustive,
                "ternary_best_violations": ternary.best_violations
            });
            if let Some(s) = ternary.lifted {
                s.verify().map_err(anyhow::Error::msg)?;
                if s.ring != Ring::ZT || s.fmt != input.fmt || s.rank() != input.rank() {
                    bail!("ternary lift identity mismatch");
                }
                return Ok((Some(Witness::Ternary(s)), diagnostics));
            }
            let support = lift::hensel_support_rational(input, attempts, input.fingerprint());
            let hensel = match support {
                lift::HenselOutcome::Lifted { .. } => support,
                _ => lift::hensel_rational(input, attempts, input.fingerprint()),
            };
            let terms = match hensel {
                lift::HenselOutcome::Lifted { den, terms } => {
                    diagnostics["hensel"] = json!({"status":"reconstructed","denominator":den});
                    let converted: Result<RationalTerms> = terms
                        .into_iter()
                        .map(|term| {
                            let mut out: [Vec<(i64, i64)>; 3] = Default::default();
                            for (dst, src) in out.iter_mut().zip(term) {
                                for (n, d) in src {
                                    dst.push((n, i64::try_from(d)?));
                                }
                            }
                            Ok(out)
                        })
                        .collect();
                    Some(converted?)
                }
                lift::HenselOutcome::Stuck { step, obs } => {
                    diagnostics["hensel"] =
                        json!({"status":"stuck","step":step,"obstructions":obs});
                    None
                }
                lift::HenselOutcome::NoReconstruction => {
                    diagnostics["hensel"] = json!({"status":"no_reconstruction"});
                    None
                }
                lift::HenselOutcome::NotExact => {
                    diagnostics["hensel"] = json!({"status":"not_exact"});
                    None
                }
            };
            (terms, diagnostics)
        }
        Ring::F3 | Ring::F5 => {
            let r = f3lift::f3_support_lift_attempts(input, attempts, f3_quad);
            let d = json!({"support_mod_p2":r.supp_mod9,"full_mod_p2":r.full_mod9,"exact_zt":r.exact_zt,
                "lifted_steps":r.lifted_steps,
                "step2_obstructions":if r.step2_obs==usize::MAX{None}else{Some(r.step2_obs)},
                "reconstruction_failures":r.recon_fails,"verification_failed":r.verify_failed,
                "max_den":r.max_den,"quad_search":f3_quad});
            (r.rational, d)
        }
        Ring::ZT => bail!("lifting requires an F2, F3 or F5 witness"),
    };
    let Some(terms) = rational else {
        return Ok((None, diagnostics));
    };
    verify_rational(input, &terms)?;
    let witness = match ternary_from_rational(input, &terms)? {
        Some(s) => Witness::Ternary(s),
        None => Witness::Rational(terms),
    };
    Ok((Some(witness), diagnostics))
}

/// Run after the timed search and persist both successful and unsuccessful attempts.
pub fn run(
    root: &Path,
    input: &Scheme,
    out: &Path,
    publish: bool,
    f3_quad: bool,
    attempts: u32,
    mut provenance: Value,
) -> Result<Value> {
    let t0 = Instant::now();
    let input_hash = core::digest(input.to_text("ats", "canonical serialization").as_bytes());
    provenance["lift_input_sha256"] = json!(input_hash);
    provenance["lift_input_ring"] = json!(input.ring.name());
    let result = attempt(input, f3_quad, attempts);
    let elapsed = t0.elapsed().as_secs_f64();
    let mut report = json!({"input_ring":input.ring.name(),"format":input.fmt.to_string(),
        "rank":input.rank(),"input_sha256":input_hash,"lift_s":elapsed,"publication_requested":publish});
    match result {
        Ok((witness, diagnostics)) => {
            report["diagnostics"] = diagnostics;
            report["status"] = json!(if witness.is_some() {
                "verified"
            } else {
                "no_lift"
            });
            if let Some(witness) = witness {
                let (ring, text) = match &witness {
                    Witness::Ternary(s) => ("ZT", s.to_text("lifted", "ATS verified lift")),
                    Witness::Rational(q) => ("Q", rational_text(input, q, "lifted")),
                };
                core::atomic_write(&out.join("lifted.scheme.txt"), text.as_bytes())?;
                report["witness_ring"] = json!(ring);
                report["witness_sha256"] = json!(core::digest(text.as_bytes()));
                if publish {
                    let queued = match &witness {
                        Witness::Ternary(s) => catalog::enqueue(root, s, provenance),
                        Witness::Rational(q) => {
                            catalog::enqueue_rational(root, input, q, provenance)
                        }
                    };
                    match queued {
                        Ok(queued) => report["queued"] = json!(queued),
                        Err(e) => report["publication_error"] = json!(format!("{e:#}")),
                    }
                }
            }
        }
        Err(e) => {
            report["status"] = json!("failed");
            report["error"] = json!(format!("{e:#}"));
        }
    }
    core::atomic_write(&out.join("lift.json"), &serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn command(root: &Path, input: &Path, publish: bool, f3_quad: bool, attempts: u32) -> Result<()> {
    let root = fs::canonicalize(root)?;
    let scheme = Scheme::parse(&fs::read_to_string(input)?).map_err(anyhow::Error::msg)?;
    scheme
        .verify()
        .map_err(anyhow::Error::msg)
        .context("lift input verification")?;
    if scheme.ring == Ring::ZT {
        bail!("lifting requires an F2, F3 or F5 witness");
    }
    let out = root
        .join("work/lifts")
        .join(format!("lift-{}", crate::telemetry::id()));
    core::atomic_write(
        &out.join("input.scheme.txt"),
        scheme.to_text("input", "ATS lift input").as_bytes(),
    )?;
    let revision = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&root)
        .output()?;
    let report = run(
        &root,
        &scheme,
        &out,
        publish,
        f3_quad,
        attempts,
        json!({"source_revision":String::from_utf8_lossy(&revision.stdout).trim()}),
    )?;
    println!(
        "Lift evidence: {}\n{}",
        out.display(),
        serde_json::to_string_pretty(&report)?
    );
    if publish {
        catalog::flush_verbose(&root)?;
    }
    if report["status"] == "failed" || report.get("publication_error").is_some() {
        bail!("lift or publication failed; evidence retained");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fmm::scheme::Format;
    #[test]
    fn small_lifts_in_each_finite_field() {
        for ring in [Ring::F2, Ring::F3, Ring::F5] {
            let s = Scheme::naive_in(Format::parse("2x2x2").unwrap(), ring);
            let (witness, _) = attempt(&s, false, 1).unwrap();
            let Some(Witness::Ternary(z)) = witness else {
                panic!("expected ternary lift for {ring:?}")
            };
            assert_eq!(z.rank(), 8);
            z.verify().unwrap();
        }
    }
    #[test]
    fn f5_nonexact_input_is_lifted_over_characteristic_zero() {
        let mut s = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F5);
        // Multiply one factor by 2 and a second by 3 (=-2 mod 5).
        s.two[0][0] = s.terms[0][0] | s.neg[0][0];
        let (p, n) = (s.terms[0][2], s.neg[0][2]);
        s.terms[0][2] = n;
        s.neg[0][2] = p;
        s.two[0][2] = p | n;
        s.verify().unwrap();
        assert_ne!(s.residual_z(), 0);
        let (witness, _) = attempt(&s, false, 1).unwrap();
        match witness.expect("expected a 5-adic lift") {
            Witness::Ternary(z) => z.verify().unwrap(),
            Witness::Rational(q) => verify_rational(&s, &q).unwrap(),
        }
    }
    #[test]
    fn rational_verification_rejects_bad_coefficients() {
        let s = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F3);
        let mut terms = f3lift::f3_support_lift_attempts(&s, 1, false).rational.unwrap();
        verify_rational(&s, &terms).unwrap();
        terms[0][0][0].1 = 0;
        assert!(verify_rational(&s, &terms).is_err());
    }

    #[test]
    fn unreduced_f3_lift_serializes_as_zt() {
        let input = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F3);
        let mut terms = f3lift::f3_support_lift_attempts(&input, 1, false).rational.unwrap();
        for (num, den) in terms.iter_mut().flatten().flatten() {
            *num *= 2;
            *den *= 2;
        }
        verify_rational(&input, &terms).unwrap();
        let witness = ternary_from_rational(&input, &terms).unwrap().unwrap();
        let text = witness.to_text("lifted", "test");
        assert!(text.contains("# field=ZT\n"));
        let parsed = Scheme::parse(&text).unwrap();
        assert_eq!(parsed.ring, Ring::ZT);
        parsed.verify().unwrap();
    }

    #[test]
    fn genuine_q_lift_roundtrips_and_queues_as_rational() {
        let input = Scheme::naive_in(Format::parse("ww4").unwrap(), Ring::F3);
        let mut terms = f3lift::f3_support_lift_attempts(&input, 1, false).rational.unwrap();
        for (num, _) in &mut terms[0][0] { *num *= 2; }
        for (_, den) in &mut terms[0][2] { *den *= 2; }
        verify_rational(&input, &terms).unwrap();
        assert!(ternary_from_rational(&input, &terms).unwrap().is_none());
        let text = rational_text(&input, &terms, "lifted");
        assert_eq!(f3lift::verify_rational_text(&text).unwrap(), (input.fmt, input.rank()));
        let root = std::env::temp_dir().join(crate::telemetry::id());
        assert!(catalog::enqueue_rational(&root, &input, &terms, json!({})).unwrap());
        assert!(root.join("work/catalog-publication/pending-rational").is_dir());
        assert!(!root.join("work/catalog-publication/pending").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
