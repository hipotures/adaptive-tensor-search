//! CPU side of the static multi-start comparison.
use crate::{ab_bank, core, Budget};
use anyhow::{ensure, Context, Result};
use fmm::scheme::{Ring, Scheme};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde_json::{json, Value};
use std::{collections::HashSet, fs, path::Path};

const SIGN_FILE: &str = "inputs/start-signs.bin";
const MIX: u64 = 0x9e3779b97f4a7c15;
pub(crate) const RETURN_SAMPLE: usize = 128;

// Preserve the unsigned support from the existing pinned files. All that
// remains to store per term is three little-endian negative masks.
pub(crate) fn pin(b: &mut Budget, run: &Path, first: Option<&Path>) -> Result<()> {
    let Some(dir) = &b.signed_starts else {
        return Ok(());
    };
    let first = first.context("--signed-starts requires --start")?;
    let mut packed = vec![];
    for p in std::iter::once(first).chain(b.extra_start.iter().map(|p| p.as_path())) {
        let path = dir.join(p.file_name().context("missing seed basename")?);
        let z =
            Scheme::parse(&fs::read_to_string(&path).with_context(|| path.display().to_string())?)
                .map_err(anyhow::Error::msg)?;
        let s = Scheme::parse(&fs::read_to_string(p)?).map_err(anyhow::Error::msg)?;
        ensure!(
            z.ring == Ring::ZT
                && s.ring == Ring::F2
                && s.fmt == z.fmt
                && s.rank() == z.rank()
                && z.neg.len() == s.rank()
                && s.terms.iter().enumerate().all(|(i, t)| (0..3)
                    .all(|d| t[d] == (z.terms[i][d] | z.neg[i][d])
                        && z.terms[i][d] & z.neg[i][d] == 0)),
            "misaligned signed support for {}",
            p.display()
        );
        for v in z.neg.iter().flatten() {
            packed.extend_from_slice(&v.to_le_bytes());
        }
    }
    core::atomic_write(&run.join(SIGN_FILE), &packed)?;
    b.signed_starts = Some(SIGN_FILE.into());
    b.signed_starts_sha256 = Some(core::digest(&packed));
    Ok(())
}

fn signed_parents(
    run: &Path,
    starts: &[Scheme],
    digest: Option<&str>,
) -> Result<Vec<Option<Scheme>>> {
    let Some(expected) = digest else {
        return Ok(vec![None; starts.len()]);
    };
    let bytes = fs::read(run.join(SIGN_FILE))?;
    ensure!(
        core::digest(&bytes) == expected,
        "signed parent digest mismatch"
    );
    ensure!(
        bytes.len() == starts.iter().map(|s| s.rank() * 48).sum::<usize>(),
        "signed parent length mismatch"
    );
    let mut chunks = bytes.chunks_exact(16);
    starts
        .iter()
        .map(|s| {
            let mut z = s.clone();
            z.ring = Ring::ZT;
            for t in &mut z.terms {
                let signs = std::array::from_fn(|_| {
                    u128::from_le_bytes(chunks.next().unwrap().try_into().unwrap())
                });
                for d in 0..3 {
                    ensure!(
                        signs[d] & !t[d] == 0,
                        "negative sign outside the binary support"
                    );
                    t[d] ^= signs[d];
                }
                z.neg.push(signs);
            }
            z.verify()
                .map_err(anyhow::Error::msg)
                .context("signed parent identity")?;
            Ok(Some(z))
        })
        .collect()
}

pub(crate) struct Bank {
    pub starts: Vec<Scheme>,
    signed: Vec<Option<Scheme>>,
    seed: u64,
    pub records: Vec<Value>,
    pub next_s: f64,
}

impl Bank {
    pub fn new(b: &Budget, run: &Path, starts: Vec<Scheme>, seed: u64) -> Result<Self> {
        ensure!(
            b.signed_starts.is_some() == b.signed_starts_sha256.is_some(),
            "missing signed bank provenance"
        );
        let signed = signed_parents(run, &starts, b.signed_starts_sha256.as_deref())?;
        // Same initial permutation in all arms, independent of proposal RNG.
        let mut pairs: Vec<_> = starts.into_iter().zip(signed).collect();
        pairs.shuffle(&mut StdRng::seed_from_u64(seed ^ MIX));
        let (starts, signed) = pairs.into_iter().unzip();
        Ok(Self {
            starts,
            signed,
            seed,
            records: vec![],
            next_s: if b.bank_refresh_s == 0 {
                f64::INFINITY
            } else {
                b.bank_refresh_s as f64
            },
        })
    }
    pub fn generation_seed(&self) -> u64 {
        self.seed
            .wrapping_add((self.records.len() as u64).wrapping_mul(MIX))
    }
    // Refresh from a bounded sample of current walker bests of exactly the
    // starting length. No associated signs are assumed for them.
    pub fn update(&mut self, mode: &str, returns: Vec<Scheme>, dir: &Path) -> Result<Value> {
        let generation = self.records.len();
        let seed = self.generation_seed();
        let mut accepted = 0;
        if !returns.is_empty() {
            let mut seen: HashSet<_> = self.starts.iter().map(Scheme::fingerprint).collect();
            let mut slots: Vec<_> = (0..self.starts.len()).collect();
            slots.shuffle(&mut StdRng::seed_from_u64(seed ^ 0x7ea7));
            let limit = RETURN_SAMPLE.min(self.starts.len() / 4);
            let mut archive = String::new();
            for s in &returns {
                if accepted >= limit {
                    break;
                }
                ensure!(
                    s.ring == Ring::F2
                        && s.fmt == self.starts[0].fmt
                        && s.rank() == self.starts[0].rank(),
                    "bad return"
                );
                if !seen.insert(s.fingerprint()) {
                    continue;
                }
                s.verify().map_err(anyhow::Error::msg)?;
                if !fmm::lift::ternary_mod4_consistent(s) {
                    continue;
                }
                let i = slots[accepted];
                archive.push_str(&s.to_text(&format!("slot-{i}"), "verified F2 walker best"));
                archive.push('\n');
                self.starts[i] = s.clone();
                self.signed[i] = None;
                accepted += 1;
            }
            if accepted > 0 {
                core::atomic_write(
                    &dir.join(format!("returns-{generation:03}.txt")),
                    archive.as_bytes(),
                )?;
            }
        }
        let mut report = if mode == "baseline" {
            json!({"bank_size":self.starts.len()})
        } else {
            let (after, data, transported) =
                ab_bank::build(&self.starts, Some(&self.signed), seed, mode == "guided")?;
            for (i, (old, new)) in self.starts.iter().zip(&after).enumerate() {
                if old != new {
                    self.signed[i] = None;
                }
            }
            for (i, z) in transported {
                self.signed[i] = Some(z);
            }
            self.starts = after;
            data
        };
        let mut hashes = Vec::new();
        for s in &self.starts {
            hashes.extend_from_slice(&s.fingerprint().to_le_bytes());
        }
        report["bank_fingerprint_sha256"] = json!(core::digest(&hashes));
        report["mode"] = json!(mode);
        report["signed_parents_after"] = json!(self.signed.iter().flatten().count());
        report["generation"] = json!(generation);
        report["sampled_returns"] = json!(returns.len());
        report["admitted_returns"] = json!(accepted);
        Ok(report)
    }
    pub fn record(&mut self, dir: &Path, mut report: Value, wall: f64, cost: f64) -> Result<()> {
        report["wall_s"] = json!(wall);
        report["preparation_s"] = json!(cost);
        let path = dir.join(format!("bank-{:03}.json", self.records.len()));
        core::atomic_write(&path, &serde_json::to_vec_pretty(&report)?)?;
        let row = report.as_object_mut().unwrap();
        row.remove("chosen");
        row.remove("sampled_indices");
        println!("[bank] {report}");
        self.records.push(report);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use fmm::scheme::Format;
    fn budget() -> Budget {
        let crate::Cmd::Search { budget, .. } = crate::Cli::try_parse_from([
            "ats",
            "search",
            "--format",
            "sk3",
            "--ring",
            "f2",
            "--bank-mode",
            "guided",
            "--extra-start",
            "other",
        ])
        .unwrap()
        .cmd
        else {
            panic!()
        };
        budget
    }
    #[test]
    fn exclude_incompatible_modes_and_private_paths() {
        let mut b = budget();
        b.validate().unwrap();
        b.signed_starts = Some("private/data".into());
        let published = crate::catalog::public_budget(json!(&b));
        assert!(published.get("signed_starts").is_none());
        b.bank_refresh_s = 60;
        b.validate().unwrap();
        b.bank_mode = "baseline".into();
        assert!(b.validate().is_err());
        b.bank_refresh_s = 0;
        b.bank_mode = "off".into();
        assert!(b.validate().is_err());
        b.bank_mode = "guided".into();
        b.ring = core::SearchRing::F3;
        assert!(b.validate().is_err());
    }
    #[test]
    fn verified_signs_survive_permutation_and_refresh() {
        let dir = std::env::temp_dir().join(format!("ats-signs-{}", crate::telemetry::id()));
        let signed = dir.join("signed");
        fs::create_dir_all(&signed).unwrap();
        let fmt = Format::new(2, 2, 2).unwrap();
        let x = Scheme::naive_in(fmt, Ring::F2);
        let z = Scheme::naive_in(fmt, Ring::ZT);
        let mut candidates = crate::ab_moves::proposals(&x, Some(&z), 1, 30).unwrap();
        let mut binary = vec![x];
        let mut parents = vec![z];
        for p in candidates.drain(..) {
            if let Some(signs) = p.signed {
                binary.push(p.binary);
                parents.push(signs)
            }
        }
        assert!(parents.len() > 5);
        let mut paths = Vec::new();
        for (i, (s, t)) in binary.iter().zip(&parents).enumerate() {
            let name = format!("seed-{i}");
            fs::write(signed.join(&name), t.to_text("test", "test")).unwrap();
            let p = dir.join(name);
            fs::write(&p, s.to_text("test", "test")).unwrap();
            paths.push(p);
        }
        let mut b = budget();
        b.signed_starts = Some(signed);
        b.extra_start = paths[1..].to_vec();
        pin(&mut b, &dir, Some(&paths[0])).unwrap();
        let mut pool = Bank::new(&b, &dir, binary.clone(), 42).unwrap();
        let baseline = pool.update("baseline", vec![], &dir).unwrap();
        assert_eq!(baseline["signed_parents_after"], parents.len());
        let first = pool.update("guided", vec![], &dir).unwrap();
        pool.record(&dir, first, 1., 1.).unwrap();
        let info = pool
            .update("random", vec![binary[0].clone()], &dir)
            .unwrap();
        assert_eq!(info["generation"], 1);
        for (s, z) in pool.starts.iter().zip(&pool.signed) {
            if let Some(z) = z {
                z.verify().unwrap();
                for (i, t) in s.terms.iter().enumerate() {
                    assert_eq!(*t, std::array::from_fn(|j| z.terms[i][j] | z.neg[i][j]));
                }
            }
        }
        fs::write(dir.join(SIGN_FILE), b"broken").unwrap();
        assert!(Bank::new(&b, &dir, binary, 42).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
