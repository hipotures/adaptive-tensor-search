//! SS4 F2 prediction from two consecutive GPU best checkpoints.
//! The next checkpoint supplies only the label. Entire seeds are held out.
use anyhow::{ensure, Context, Result};
use ats_ml::{roc_auc_score, RidgeRegressor};
use fmm::scheme::{Scheme, Term};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

const ALPHA: f64 = 10.;
const STATE: [&str; 7] = [
    "a_bit_density",
    "b_bit_density",
    "c_bit_density",
    "a_duplicate_fraction",
    "b_duplicate_fraction",
    "c_duplicate_fraction",
    "largest_equal_factor_group_fraction",
];
const WIDTH: usize = 2 * STATE.len() + 2;
const MODEL: &str = "adaptive-model.json";
const TRAINING: &str = "adaptive-training.jsonl";

// At most 64 SS4 terms per checkpoint. Keep the table at most half full.
// Check the entire key on collisions, including when a factor mask is zero.
struct Counts {
    keys: [u64; 128],
    counts: [u8; 128],
}

impl Counts {
    fn new() -> Self {
        Self {
            keys: [0; 128],
            counts: [0; 128],
        }
    }

    fn slot(&self, key: u64) -> usize {
        let mut i = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 57) as usize;
        while self.counts[i] != 0 && self.keys[i] != key {
            i = (i + 1) & 127;
        }
        i
    }

    fn add(&mut self, key: u64) -> u8 {
        let i = self.slot(key);
        self.keys[i] = key;
        self.counts[i] += 1;
        self.counts[i]
    }
}

// Same seven statistics as ss4_trace::state. Count on insertion to avoid
// sorting three columns on every GPU walker at every checkpoint.
fn state(terms: &[Term]) -> [f64; STATE.len()] {
    assert!((1..=64).contains(&terms.len()));
    let n = terms.len() as f64;
    let mut x = [0.; STATE.len()];
    let mut peak = 0;
    for (m, bits) in [10., 10., 16.].into_iter().enumerate() {
        let mut counts = Counts::new();
        let mut ones = 0;
        let mut duplicates = 0;
        for t in terms {
            let mask = t[m] as u64;
            ones += mask.count_ones();
            let count = counts.add(mask);
            duplicates += usize::from(count > 1);
            peak = peak.max(count);
        }
        x[m] = ones as f64 / (n * bits);
        x[m + 3] = duplicates as f64 / n;
    }
    x[6] = peak as f64 / n;
    x
}

fn term_key(t: &Term) -> u64 {
    // All SS4 F2 masks fit into 16 bits.
    t[0] as u64 | (t[1] as u64) << 16 | (t[2] as u64) << 32
}

pub fn features(prev: &Scheme, now: &Scheme) -> Vec<f64> {
    let current = state(&now.terms);
    let mut x = Vec::with_capacity(WIDTH);
    x.extend(current);
    if prev.terms == now.terms {
        x.resize(WIDTH, 0.);
        return x;
    }

    let before = state(&prev.terms);
    x.extend(current.iter().zip(before).map(|(a, b)| a - b));
    let mut seen = Counts::new();
    for term in &prev.terms {
        seen.add(term_key(term));
    }
    let new_terms = now
        .terms
        .iter()
        .filter(|t| seen.counts[seen.slot(term_key(t))] == 0)
        .count();
    x.push(new_terms as f64 / now.rank() as f64);
    x.push(prev.rank() as f64 - now.rank() as f64);
    x
}

fn protocol() -> Value {
    let mut names = STATE.map(String::from).to_vec();
    names.extend(STATE.map(|name| format!("delta_{name}")));
    names.extend(["new_term_fraction", "previous_length_drop"].map(String::from));
    json!({
        "schema": "ats.ss4_adapt.ridge.v1",
        "format": "ss4", "field": "F2",
        "checkpoint_steps": 4096,
        "features": names,
        "history": "Statistics of the current best and changes from the preceding best checkpoint.",
        "label": "Strictly lower best length at the next checkpoint.",
        "lengths": [38, 39, 40], "chunks": [1, 2, 3, 4, 5],
        "validation": "seed % 5 == 0",
        "fit": "ats_ml::RidgeRegressor::fit", "alpha": ALPHA
    })
}

#[derive(Serialize)]
struct Window {
    seed: u64,
    walker: usize,
    chunk: usize,
    length: usize,
    features: Vec<f64>,
    hit: bool,
    validation: bool,
}

#[derive(Serialize, Deserialize)]
struct Saved {
    protocol: Value,
    training_windows: usize,
    training_hits: usize,
    validation_windows: usize,
    validation_hits: usize,
    validation_auc: f64,
    model: RidgeRegressor,
}

impl Saved {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.protocol == protocol(),
            "incompatible SS4 GPU protocol or feature order"
        );
        ensure!(
            (1..self.training_windows).contains(&self.training_hits)
                && (1..self.validation_windows).contains(&self.validation_hits)
                && (0.0..=1.0).contains(&self.validation_auc),
            "invalid SS4 training or validation statistics"
        );
        let m = &self.model;
        ensure!(
            m.alpha == ALPHA
                && m.bias == self.training_hits as f64 / self.training_windows as f64
                && m.weights.len() == WIDTH
                && m.mean.len() == WIDTH
                && m.std.len() == WIDTH
                && m.weights.iter().chain(&m.mean).all(|x| x.is_finite())
                && m.std.iter().all(|x| x.is_finite() && *x > 0.),
            "invalid SS4 GPU ridge parameters"
        );
        Ok(())
    }
}

pub fn load(path: &Path) -> Result<RidgeRegressor> {
    let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let saved: Saved =
        serde_json::from_slice(&data).with_context(|| format!("parsing {}", path.display()))?;
    saved.validate()?;
    Ok(saved.model)
}

#[derive(Default)]
pub struct Learner {
    rows: Vec<Window>,
}

impl Learner {
    pub fn add(
        &mut self,
        seed: u64,
        walker: usize,
        chunk: usize,
        length: usize,
        x: Vec<f64>,
        hit: bool,
    ) {
        if (38..=40).contains(&length) && (1..=5).contains(&chunk) {
            self.rows.push(Window {
                seed,
                walker,
                chunk,
                length,
                features: x,
                hit,
                validation: seed % 5 == 0,
            });
        }
    }

    pub fn fit_save(self) -> Result<(RidgeRegressor, f64)> {
        self.fit_save_in(Path::new("."))
    }

    fn fit_save_in(self, dir: &Path) -> Result<(RidgeRegressor, f64)> {
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut vx = Vec::new();
        let mut vy = Vec::new();
        for row in &self.rows {
            ensure!(
                row.features.len() == WIDTH && row.features.iter().all(|v| v.is_finite()),
                "invalid SS4 features for seed {} walker {} chunk {}",
                row.seed,
                row.walker,
                row.chunk
            );
            let (inputs, labels) = if row.validation {
                (&mut vx, &mut vy)
            } else {
                (&mut x, &mut y)
            };
            inputs.push(row.features.as_slice());
            labels.push(f64::from(row.hit));
        }

        // roc_auc_score returns 0.5 for a single class. Require an actual comparison.
        ensure!(
            y.contains(&0.) && y.contains(&1.),
            "need hits and misses in training seeds"
        );
        ensure!(
            vy.contains(&0.) && vy.contains(&1.),
            "need hits and misses in validation seeds"
        );
        let model = RidgeRegressor::fit(&x, &y, ALPHA);
        let validation_auc = roc_auc_score(&vy, &model.predict_batch(&vx));
        let saved = Saved {
            protocol: protocol(),
            training_windows: y.len(),
            training_hits: y.iter().filter(|&&v| v == 1.).count(),
            validation_windows: vy.len(),
            validation_hits: vy.iter().filter(|&&v| v == 1.).count(),
            validation_auc,
            model,
        };
        saved.validate()?;

        let model_path = dir.join(MODEL);
        ensure!(!model_path.try_exists()?, "refusing to overwrite {MODEL}");
        let mut rows = BufWriter::new(File::create_new(dir.join(TRAINING)).context(TRAINING)?);
        for row in &self.rows {
            serde_json::to_writer(&mut rows, row)?;
            rows.write_all(b"\n")?;
        }
        rows.flush()?;
        let mut file = File::create_new(model_path).context(MODEL)?;
        file.write_all(&serde_json::to_vec_pretty(&saved)?)?;
        Ok((saved.model, validation_auc))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fmm::scheme::Format;

    #[test]
    fn features_use_both_bests_and_ignore_term_order() {
        let mut prev = Scheme::naive(Format::parse("ss4").unwrap());
        prev.terms = vec![[1, 2, 1], [1, 4, 2], [2, 4, 4]];
        let mut now = prev.clone();
        now.terms.reverse();
        assert_eq!(features(&prev, &now), features(&prev, &prev));
        now.terms = vec![[1, 2, 1], [1, 3, 0x8001]];
        let x = features(&prev, &now);
        assert_eq!(x.len(), WIDTH);
        assert_eq!(&x[..7], &[2. / 20., 3. / 20., 3. / 32., 0.5, 0., 0., 1.]);
        assert_eq!(x[10], 0.5 - 1. / 3.);
        assert_eq!(x[11], -1. / 3.);
        assert_eq!(&x[14..], &[0.5, 1.]);
        assert_eq!(protocol()["features"].as_array().unwrap().len(), WIDTH);
    }

    fn sample() -> Learner {
        let mut learner = Learner::default();
        for (seed, walker, value, hit) in [
            (1, 0, 0., false),
            (1, 1, 1., true),
            (5, 0, 10., false),
            (5, 1, 20., true),
        ] {
            learner.add(seed, walker, 1, 38 + walker, vec![value; WIDTH], hit);
        }
        learner.add(1, 0, 5, 37, vec![0.; WIDTH], false);
        learner.add(5, 0, 6, 40, vec![0.; WIDTH], true);
        learner
    }

    #[test]
    fn split_by_seed_and_reuse_without_overwrite() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ss4-adapt-{}", rand::random::<u64>()));
        fs::create_dir(&dir)?;
        let (model, auc) = sample().fit_save_in(&dir)?;
        assert_eq!(model.mean, vec![0.5; WIDTH]);
        assert_eq!(auc, 1.);
        let path = dir.join(MODEL);
        let x = vec![0.8; WIDTH];
        assert_eq!(model.predict_one(&x), load(&path)?.predict_one(&x));
        let rows = fs::read_to_string(dir.join(TRAINING))?;
        assert_eq!(rows.lines().count(), 4);
        for line in rows.lines() {
            let row: Value = serde_json::from_str(line)?;
            assert_eq!(row["validation"], row["seed"] == 5);
        }
        let mut saved: Saved = serde_json::from_slice(&fs::read(&path)?)?;
        saved.model.std[0] = 0.;
        assert!(saved.validate().is_err());
        saved.model.std[0] = model.std[0];
        saved.protocol["features"][0] = json!("wrong");
        assert!(saved.validate().is_err());
        assert!(sample().fit_save_in(&dir).is_err());
        fs::remove_file(&path)?;
        assert!(sample().fit_save_in(&dir).is_err());
        assert_eq!(rows, fs::read_to_string(dir.join(TRAINING))?);
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
