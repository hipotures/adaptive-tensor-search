//! Portable SS4 F2 ridge fits. No training examples or file references are
//! needed to score a vector once models.json has been loaded.
use super::{params, Window, ALPHA, HORIZON, LIMIT, STATIC, TRAIN_END, TRAIN_LENGTHS};
use anyhow::{ensure, Context, Result};
use ats_ml::RidgeRegressor;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{fs, path::Path};

// Keep in the exact order of state() and Past::features().
const STATE: [&str; STATIC] = [
    "a_bit_density",
    "b_bit_density",
    "c_bit_density",
    "a_duplicate_fraction",
    "b_duplicate_fraction",
    "c_duplicate_fraction",
    "largest_equal_factor_group_fraction",
];
const PAST: [&str; 7] = [
    "new_term_fraction",
    "peak_length_above_incumbent",
    "fraction_steps_above_incumbent",
    "plus_per_step",
    "probe_misses_per_step",
    "resets_per_step",
    "reductions_per_step",
];
const HISTORY: usize = 2 * STATIC + PAST.len();

fn protocol() -> Value {
    let mut history = STATE.map(String::from).to_vec();
    history.extend(STATE.map(|name| format!("delta_{name}")));
    history.extend(PAST.map(String::from));
    let p = params();
    json!({
        "schema": "ats.ss4_trace.ridge.v1",
        "format": "ss4", "field": "F2",
        "walk": {
            "start": "ss4_trace::edge_start", "start_length": 40,
            "step_limit": LIMIT, "stop_at_length": 35,
            "probes": p.probes, "plateau": p.plateau, "slack": p.slack,
            "lns": p.lns, "lahc": p.lahc, "tabu": p.tabu,
        },
        "training": {
            "seed_start": 1, "seed_end": TRAIN_END,
            "lengths": TRAIN_LENGTHS.collect::<Vec<_>>(), "horizon_steps": HORIZON,
            "sampling": "Disjoint windows at incumbent length, excluding right-censored starts.",
            "label": "hit = 1 if length improves within horizon before reset, else 0",
            "fit": "ats_ml::RidgeRegressor::fit", "alpha": ALPHA,
        },
        "state_features": STATE, "history_features": history,
        "feature_order": "Each row stores history_features. Its prefix gives state_features. Deltas and rates refer to the preceding window.",
        "score": "bias + sum_i weights[i] * ((features[i] - mean[i]) / std[i])",
    })
}

#[derive(Serialize, Deserialize)]
pub(super) struct Models {
    protocol: Value,
    training_windows: usize,
    training_hits: usize,
    pub(super) state: RidgeRegressor,
    pub(super) history: RidgeRegressor,
}

impl Models {
    pub(super) fn fit(train: &[&Window]) -> Result<Self> {
        let y: Vec<_> = train.iter().map(|w| f64::from(w.hit)).collect();
        ensure!(y.contains(&1.) && y.contains(&0.), "need both labels");
        for w in train {
            check_features(&w.features)?;
        }
        let fit = |width| {
            let rows: Vec<_> = train.iter().map(|w| &w.features[..width]).collect();
            RidgeRegressor::fit(&rows, &y, ALPHA)
        };
        let models = Self {
            protocol: protocol(),
            training_windows: train.len(),
            training_hits: train.iter().filter(|w| w.hit).count(),
            state: fit(STATIC),
            history: fit(HISTORY),
        };
        models.validate()?;
        println!(
            "train seeds 1..={TRAIN_END}, lengths 40..38, hits={} windows={}",
            models.training_hits, models.training_windows
        );
        Ok(models)
    }

    pub(super) fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let models: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        models.validate()?;
        println!("Loaded frozen SS4 models from {}", path.display());
        Ok(models)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.protocol == protocol(),
            "incompatible SS4 training protocol or feature order"
        );
        ensure!(
            (1..self.training_windows).contains(&self.training_hits),
            "invalid training counts"
        );
        for (name, m, n) in [
            ("state", &self.state, STATIC),
            ("history", &self.history, HISTORY),
        ] {
            ensure!(
                m.alpha == ALPHA
                    && m.bias == self.training_hits as f64 / self.training_windows as f64
                    && m.weights.len() == n
                    && m.mean.len() == n
                    && m.std.len() == n
                    && m.weights.iter().chain(&m.mean).all(|x| x.is_finite())
                    && m.std.iter().all(|x| x.is_finite() && *x > 0.),
                "invalid {name} ridge parameters"
            );
        }
        Ok(())
    }

    pub(super) fn score(&self, x: &[f64]) -> Result<[f64; 2]> {
        check_features(x)?;
        let scores = [
            self.state.predict_one(&x[..STATIC]),
            self.history.predict_one(x),
        ];
        ensure!(scores.iter().all(|v| v.is_finite()), "nonfinite SS4 score");
        Ok(scores)
    }
}

fn check_features(x: &[f64]) -> Result<()> {
    ensure!(
        x.len() == HISTORY && x.iter().all(|v| v.is_finite()),
        "invalid SS4 features"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_models_preserve_parameters_and_scores() {
        let rows = [1, 2, 3].map(|seed| Window {
            seed,
            step: 0,
            length: 40,
            features: (0..HISTORY).map(|i| seed as f64 / (i + 1) as f64).collect(),
            hit: seed == 2,
            anchor: None,
        });
        let models = Models::fit(&rows.iter().collect::<Vec<_>>()).unwrap();
        let bytes = serde_json::to_vec_pretty(&models).unwrap();
        let mut loaded: Models = serde_json::from_slice(&bytes).unwrap();
        loaded.validate().unwrap();
        assert_eq!(serde_json::to_vec_pretty(&loaded).unwrap(), bytes);
        for row in rows {
            assert_eq!(
                models.score(&row.features).unwrap(),
                loaded.score(&row.features).unwrap()
            );
        }
        assert!(loaded.score(&[0.; STATIC]).is_err());
        loaded.history.std[0] = 0.;
        assert!(loaded.validate().is_err());
        loaded.history.std[0] = models.history.std[0];
        loaded.protocol["state_features"][0] = json!("different_feature");
        assert!(loaded.validate().is_err());
    }
}
