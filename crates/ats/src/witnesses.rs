//! Revalidate retained characteristic-zero results independently of dashboard counters.
use crate::{
    core, harvester,
    lifting::{self, Witness},
};
use anyhow::{ensure, Context, Result};
use fmm::{
    f3lift,
    scheme::{Ring, Scheme},
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader},
    path::Path,
};

pub struct Saved {
    pub witness: Witness,
    pub source: Option<Scheme>,
    pub rank: usize,
    pub nnz: u32,
    pub digest: String,
}

impl Saved {
    pub fn text(&self) -> String {
        match &self.witness {
            Witness::Ternary(z) => z.to_text("lifted", "ATS verified lift"),
            Witness::Rational(q) => {
                lifting::rational_text(self.source.as_ref().unwrap(), q, "lifted")
            }
        }
    }
}

type Winners = BTreeMap<&'static str, Saved>;

fn consider(
    out: &mut Winners,
    path: &Path,
    best: &Scheme,
    harvested: Option<&str>,
    expected: Option<&str>,
) -> Result<()> {
    ensure!(
        fs::symlink_metadata(path)?.is_file(),
        "expected regular witness file"
    );
    let text = fs::read_to_string(path)?;
    let digest = core::digest(text.as_bytes());
    if let Some(hash) = expected {
        ensure!(hash == digest, "witness checksum mismatch");
    }
    let mut source = None;
    let (witness, rank, nnz, class) = if f3lift::has_rational_header(&text) {
        let (fmt, q) = f3lift::parse_verified_rational(&text).map_err(anyhow::Error::msg)?;
        ensure!(fmt == best.fmt, "wrong rational tensor");
        let rank = q.len();
        let nnz = q
            .iter()
            .flatten()
            .flatten()
            .filter(|&&(n, _)| n != 0)
            .count() as u32;
        // A legacy F2 fallback may have stored a ternary result under a Q header.
        if let Some(z) = lifting::ternary_from_rational(best, &q)? {
            (Witness::Ternary(z), rank, nnz, "zt")
        } else {
            let input = if let Some(stem) = harvested {
                let modular = path
                    .parent()
                    .unwrap()
                    .parent()
                    .unwrap()
                    .join("mod4")
                    .join(format!("{stem}.scheme.txt"));
                let raw = if modular.try_exists()? {
                    fs::read_to_string(modular)?
                } else {
                    // Older campaigns capped intermediate mod-p^2 files independently.
                    crate::algebra::reduce_mod_text(&text, best.ring, "recovered")?.0
                };
                let input = Scheme::parse(&raw).map_err(anyhow::Error::msg)?;
                input.verify().map_err(anyhow::Error::msg)?;
                ensure!(
                    input.ring == best.ring
                        && input.fmt == fmt
                        && stem == format!("{fmt}_r{rank}_{:016x}", input.fingerprint()),
                    "lift input mismatch"
                );
                input
            } else {
                best.clone()
            };
            ensure!(input.rank() == rank, "wrong lift input rank");
            source = Some(input);
            let class = if f3lift::classify_rational(&q) == f3lift::RationalClass::Integer {
                "z"
            } else {
                "q"
            };
            (Witness::Rational(q), rank, nnz, class)
        }
    } else {
        let z = Scheme::parse(&text).map_err(anyhow::Error::msg)?;
        ensure!(
            z.ring == Ring::ZT && z.fmt == best.fmt,
            "wrong lifted tensor or ring"
        );
        z.verify().map_err(anyhow::Error::msg)?;
        let (rank, nnz) = (z.rank(), harvester::scheme_nnz(&z));
        (Witness::Ternary(z), rank, nnz, "zt")
    };
    if let Some(stem) = harvested {
        ensure!(
            stem.starts_with(&format!("{}_r{rank}_", best.fmt)),
            "lift filename mismatch"
        );
        if let (Ring::F2, Witness::Ternary(z)) = (best.ring, &witness) {
            let mut s = z.clone();
            for (p, n) in s.terms.iter_mut().zip(&s.neg) {
                for i in 0..3 {
                    p[i] |= n[i];
                }
            }
            s.neg.clear();
            s.ring = Ring::F2;
            ensure!(
                stem == format!("{}_r{rank}_{:016x}", s.fmt, s.fingerprint()),
                "lift support mismatch"
            );
        }
    } else {
        ensure!(rank == best.rank(), "post-trial lift rank mismatch");
    }
    if out
        .get(class)
        .is_none_or(|old| (rank, nnz, &digest) < (old.rank, old.nnz, &old.digest))
    {
        out.insert(
            class,
            Saved {
                witness,
                source,
                rank,
                nnz,
                digest,
            },
        );
    }
    Ok(())
}

/// Keep only the lowest rank per class. Resolve ties by sparsity and then digest.
pub fn winners(dir: &Path, best: &Scheme) -> Result<Winners> {
    let mut out = Winners::new();
    if best.ring == Ring::ZT {
        return Ok(out);
    }
    let report = dir.join("lift.json");
    let file = dir.join("lifted.scheme.txt");
    if report.try_exists()? {
        let v: Value = serde_json::from_slice(&fs::read(report)?)?;
        if v["status"] == "verified" {
            ensure!(
                v["input_sha256"] == crate::paired::hash(best),
                "post-trial source mismatch"
            );
            consider(
                &mut out,
                &file,
                best,
                None,
                Some(
                    v["witness_sha256"]
                        .as_str()
                        .context("missing lift digest")?,
                ),
            )?;
        }
    } else if file.try_exists()? {
        consider(&mut out, &file, best, None, None)?;
    }
    let harvest = dir.join("harvest");
    let journal = harvest.join("lift.jsonl");
    let mut hashes = BTreeMap::new();
    if journal.try_exists()? {
        for line in BufReader::new(fs::File::open(journal)?).lines() {
            let row: Value = serde_json::from_str(&line?)?;
            if row["saved"] == true {
                let fp = row["fingerprint"]
                    .as_str()
                    .context("missing lift fingerprint")?;
                let hash = row["witness_sha256"]
                    .as_str()
                    .context("missing lift digest")?;
                ensure!(
                    hashes.insert(fp.to_string(), hash.to_string()).is_none(),
                    "duplicate lift entry"
                );
            }
        }
    }
    let path = harvest.join("lifted");
    if path.try_exists()? {
        for entry in fs::read_dir(path)? {
            let path = entry?.path();
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .context("invalid lift filename")?;
            let Some(stem) = name
                .strip_suffix("_zt.scheme.txt")
                .or_else(|| name.strip_suffix("_q.scheme.txt"))
            else {
                continue;
            };
            let fp = stem.rsplit('_').next().unwrap();
            ensure!(
                fp.len() == 16 && fp.bytes().all(|c| c.is_ascii_hexdigit()),
                "invalid lift fingerprint"
            );
            consider(
                &mut out,
                &path,
                best,
                Some(stem),
                hashes.remove(fp).as_deref(),
            )
            .with_context(|| format!("verify {}", path.display()))?;
        }
    }
    ensure!(
        hashes.is_empty(),
        "{} saved lift(s) missing from disk",
        hashes.len()
    );
    Ok(out)
}
