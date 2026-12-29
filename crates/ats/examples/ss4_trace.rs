//! Deterministic SS4 CPU trace and held-out transfer check. No GPU or policy updates.
//! cargo run -p ats --offline --no-default-features --example ss4_trace
//! Add -- --trace 1 for a rank-change trace, -- --steps 1 for full step states.
//! With --branch, select one of four new anchors then test fresh continuations.
//! --replicate keeps the trained models and changes both anchor and branch seeds.
//! --export36 DIR saves the first 48 length-36 arrivals from seeds 225..=288
//! in seed order. Each consecutive group of four is one selection batch.
//! DIR/models.json is a standalone pair of fitted ridge regressors.
//! DIR/training.json contains the fit rows, and DIR/starts.json the input
//! vectors for the scores in DIR/index.json. Use the same models without
//! generating any training walks or refitting on the new arrivals with
//! --export36 NEW --model-in DIR/models.json --seed-start 289 --seed-end 352.
//! --export-pairs NEW --model-in DIR/models.json writes NEW/panel.json and
//! up to 512 distinct first arrivals per length, in ascending seed order.
//! Length 36 uses 10001..=11024 and length 35 uses 20001..=22048.
//! All seeds start at the 40-product identity, without a lower-length witness.
use anyhow::{ensure, Result};
use ats_ml::{roc_auc_score, RidgeRegressor};
use clap::Parser;
use fmm::{
    scheme::{Format, Scheme, Term},
    walk::{WalkParams, Walker},
};
use serde_json::json;
use std::{
    collections::HashSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

#[path = "ss4_trace/model.rs"]
mod model;
use model::Models;

const HORIZON: u64 = 512;
const LIMIT: u64 = 200_000;
const TRAIN_END: u64 = 16;
const TRAIN_LENGTHS: std::ops::RangeInclusive<usize> = 38..=40;
const ALPHA: f64 = 10.;
const ANCHORS: usize = 48;
const PILOT_END: u64 = 32;
const LAST: u64 = 96;
const STATIC: usize = 7;

// For i<j the shared product X_ij (Y_ik + Y_jk) updates rows i,j.
// The initial product of the X row sum with Y_ik cancels the extra term.
fn edge_start(fmt: Format) -> Scheme {
    use fmm::scheme::ut_idx;
    let mut s = Scheme::naive(fmt);
    s.terms.clear();
    let a = |i: usize, j: usize| 1u128 << ut_idx(4, i.min(j), i.max(j));
    let c = |i: usize, k: usize| 1u128 << (4 * i + k);
    for i in 0..4 {
        let h = (0..4).fold(0, |sum, j| sum ^ a(i, j));
        for k in 0..4 {
            s.terms.push([h, a(i, k), c(i, k)]);
            for j in i + 1..4 {
                s.terms
                    .push([a(i, j), a(i, k) ^ a(j, k), c(i, k) ^ c(j, k)]);
            }
        }
    }
    s.verify().unwrap();
    s
}

#[derive(serde::Serialize)]
struct Window {
    seed: u64,
    step: u64,
    length: usize,
    features: Vec<f64>,
    hit: bool,
    #[serde(skip)]
    anchor: Option<Vec<Term>>,
}

fn state(terms: &[Term]) -> [f64; STATIC] {
    let mut x = [0.; STATIC];
    let len = terms.len() as f64;
    let mut col = [0u128; 64];
    for m in 0..3 {
        for (i, t) in terms.iter().enumerate() {
            x[m] += t[m].count_ones() as f64;
            col[i] = t[m];
        }
        let vals = &mut col[..terms.len()];
        vals.sort_unstable();
        for group in vals.chunk_by(|a, b| a == b) {
            x[3 + m] += (group.len() - 1) as f64;
            x[6] = x[6].max(group.len() as f64);
        }
        x[m] /= len * [10., 10., 16.][m];
        x[3 + m] /= len;
    }
    x[6] /= len;
    x
}

#[derive(Default)]
struct Past {
    start: u64,
    plus: u64,
    misses: u64,
    resets: u64,
    drops: u64,
    above: u64,
    peak: usize,
    terms: Vec<Term>,
}

impl Past {
    fn new(w: &Walker, t: u64) -> Self {
        Self {
            start: t,
            plus: w.stats.plus,
            misses: w.stats.probe_misses,
            resets: w.stats.resets,
            drops: w.stats.reductions,
            terms: w.terms.clone(),
            ..Self::default()
        }
    }
    fn features(&self, w: &Walker, t: u64) -> Vec<f64> {
        let mut x = state(&w.terms).to_vec();
        let before = state(&self.terms);
        for i in 0..STATIC {
            x.push(x[i] - before[i]);
        }
        let steps = (t - self.start).max(1) as f64;
        let changed = w.terms.iter().filter(|v| !self.terms.contains(v)).count();
        x.extend([
            changed as f64 / w.rank() as f64,
            self.peak as f64,
            self.above as f64 / steps,
            (w.stats.plus - self.plus) as f64 / steps,
            (w.stats.probe_misses - self.misses) as f64 / steps,
            (w.stats.resets - self.resets) as f64 / steps,
            (w.stats.reductions - self.drops) as f64 / steps,
        ]);
        x
    }
}

fn params() -> WalkParams {
    WalkParams {
        plateau: 128,
        slack: 4,
        ..Default::default()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum WalkMode {
    Forecast,
    Steps,
    Trace,
    Arrivals { min: usize, max: usize },
}

fn walk(seed: u64, mode: WalkMode, data: &mut Vec<Window>) -> Result<usize> {
    let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
    let start = edge_start(fmt);
    let params = params();
    let mut w = Walker::new(&start, seed);
    let mut best = w.terms.clone();
    ensure!(best.len() == 40);
    let mut t = 0;
    let mut past = Past::new(&w, t);
    if matches!(mode, WalkMode::Steps | WalkMode::Trace) {
        println!("seed={seed} t=0 length=40");
    }
    while t < LIMIT && best.len() > 35 {
        // Begin at the incumbent length. Keep one observation per disjoint
        // forecast window. Exclude right-censored starts before seeing labels.
        let length = best.len();
        let sample =
            (mode == WalkMode::Forecast && t + HORIZON <= LIMIT).then(|| past.features(&w, t));
        past = Past::new(&w, t);
        let mut hit = false;
        while t < LIMIT {
            let prev = w.rank();
            let resets = w.stats.resets;
            let plus = w.stats.plus;
            let flips = w.stats.flips;
            w.run(1, &params, &mut best, 0, |_| {});
            t += 1;
            let elapsed = t - past.start;
            let reset = w.stats.resets != resets;
            if w.rank() > length {
                past.above += 1;
            }
            past.peak = past.peak.max(w.rank().saturating_sub(length));
            if mode == WalkMode::Steps {
                println!(
                    "step={t} flip={} plus={} reset={} terms={:?}",
                    w.stats.flips > flips,
                    w.stats.plus > plus,
                    reset,
                    w.terms
                );
            } else if mode == WalkMode::Trace && (prev != w.rank() || reset || w.stats.plus != plus)
            {
                println!(
                    "t={t} {prev}->{} best={} flips={} plus={} resets={} miss={}",
                    w.rank(),
                    best.len(),
                    w.stats.flips,
                    w.stats.plus,
                    w.stats.resets,
                    w.stats.probe_misses
                );
            }
            if best.len() < length {
                w.scheme(fmt).verify().map_err(anyhow::Error::msg)?;
                ensure!(best == w.terms);
                // A strict improvement is a first arrival. Include terminal
                // hits even at LIMIT, before testing any future continuation.
                if let WalkMode::Arrivals { min, max } = mode {
                    if (min..=max).contains(&best.len()) {
                        data.push(Window {
                            seed,
                            step: t,
                            length: best.len(),
                            features: past.features(&w, t),
                            hit: false,
                            anchor: Some(w.terms.clone()),
                        });
                    }
                    if best.len() <= min {
                        return Ok(best.len());
                    }
                }
                hit = elapsed <= HORIZON;
                break;
            }
            // A reset ends credit for this window. If the time horizon
            // expires above the incumbent, wait until we return to sample.
            if reset || (elapsed >= HORIZON && w.rank() == length) {
                break;
            }
        }
        if let Some(features) = sample {
            data.push(Window {
                seed,
                step: past.start,
                length,
                features,
                hit,
                anchor: None,
            });
        }
    }
    Ok(best.len())
}

// In each batch all four candidates see the same fresh continuation seeds.
// Run all counterfactual choices, so uniform random has an exact average
// conditional on these trials. A restart is a fresh CPU walker at the anchor.
fn branch_test(data: &[Window], models: &[RidgeRegressor; 2], replicate: bool) -> Result<()> {
    const REPEATS: usize = 16;
    const BUDGET: u64 = 4096;
    let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
    let base = if replicate { 2_000_000 } else { 1_000_000 };
    let from = if replicate { LAST + 65 } else { LAST + 1 };
    println!("anchor seeds {from}..={}, continuation seed base {base}, {BUDGET} steps, {REPEATS} repeats",from+63);
    for level in [37, 36] {
        let anchors: Vec<_> = data
            .iter()
            .filter(|x| x.length == level && x.anchor.is_some())
            .collect();
        let mut results = Vec::new();
        for (batch, group) in anchors.chunks_exact(4).enumerate() {
            let select = |model: &RidgeRegressor| {
                (0..4)
                    .max_by(|&i, &j| {
                        let score =
                            |k: usize| model.predict_one(&group[k].features[..model.weights.len()]);
                        score(i).total_cmp(&score(j))
                    })
                    .unwrap()
            };
            let chosen = [select(&models[0]), select(&models[1])];
            let mut wins = [0.; 4];
            for (i, sample) in group.iter().enumerate() {
                let terms = sample.anchor.as_ref().unwrap();
                for rep in 0..REPEATS {
                    let seed = base + level as u64 * 10000 + (batch * REPEATS + rep) as u64;
                    let mut w = Walker::from_terms(terms, seed);
                    ensure!(w.rank() == level);
                    let mut best = terms.clone();
                    w.run(BUDGET, &params(), &mut best, level - 1, |_| {});
                    if best.len() < level {
                        ensure!(best == w.terms);
                        w.scheme(fmt).verify().map_err(anyhow::Error::msg)?;
                        wins[i] += 1.;
                    }
                }
            }
            results.push([
                wins.iter().sum::<f64>() / 4.,
                wins[chosen[0]],
                wins[chosen[1]],
            ]);
        }
        let n = results.len() as f64;
        ensure!(n >= 2.);
        let mean = |i: usize| results.iter().map(|z| z[i]).sum::<f64>() / (n * REPEATS as f64);
        println!("branch {level}-><={} anchors={} complete_groups={n} trials_per_selector={} uniform={:.2}%",level-1,anchors.len(),n*REPEATS as f64,100.*mean(0));
        for (i, name, j, reference) in [
            (1, "state", 0, "uniform"),
            (2, "history", 0, "uniform"),
            (2, "history", 1, "state"),
        ] {
            let diff = mean(i) - mean(j);
            let se = (results
                .iter()
                .map(|z| ((z[i] - z[j]) / REPEATS as f64 - diff).powi(2))
                .sum::<f64>()
                / (n * (n - 1.)))
                .sqrt();
            println!(
                " {name} wins={} rate={:.2}% vs {reference}={:+.2}pp paired_SE={:.2}pp",
                results.iter().map(|z| z[i]).sum::<f64>(),
                100. * mean(i),
                100. * diff,
                100. * se
            );
        }
    }
    Ok(())
}

fn training_windows(data: &[Window]) -> Vec<&Window> {
    data.iter()
        .filter(|w| (1..=TRAIN_END).contains(&w.seed) && TRAIN_LENGTHS.contains(&w.length))
        .collect()
}

fn export36(data: &[Window], args: &Args, frozen: Option<Models>) -> Result<()> {
    let dir = args.export36.as_ref().unwrap();
    let train = training_windows(data);
    let models = match frozen {
        Some(models) => {
            ensure!(
                train.is_empty(),
                "unexpected training walks with --model-in"
            );
            models
        }
        None => Models::fit(&train)?,
    };
    let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
    let mut files = Vec::new();
    let mut rows = Vec::new();
    let mut anchors = Vec::new();
    for w in data
        .iter()
        .filter(|w| w.length == 36 && w.anchor.is_some())
        .take(ANCHORS)
    {
        let index = rows.len();
        ensure!((args.seed_start..=args.seed_end).contains(&w.seed));
        let mut s = Scheme::naive(fmt);
        s.terms = w.anchor.clone().unwrap();
        ensure!(s.rank() == 36);
        s.verify().map_err(anyhow::Error::msg)?;
        let [state, history] = models.score(&w.features)?;
        anchors.push(json!({
            "index": index, "seed": w.seed, "step": w.step, "features": w.features,
        }));
        rows.push(json!({
            "seed": w.seed, "index": index, "state": state, "history": history,
            "fingerprint": format!("{:016x}", s.fingerprint())
        }));
        files.push(s.to_text(
            &format!("ss4_r36_{index:02}"),
            &format!("ss4_trace seed {}", w.seed),
        ));
    }
    ensure!(
        files.len() == ANCHORS,
        "only {} length-36 arrivals, extend --seed-end",
        files.len()
    );
    fs::create_dir_all(dir)?;
    // Reserve the model file before writing any training rows. A replay must
    // never inherit old labels or overwrite a model from a different panel.
    ensure!(
        !dir.join("index.json").try_exists()?
            && !dir.join("training.json").try_exists()?
            && !dir.join("starts.json").try_exists()?,
        "SS4 output exists in {}. Choose a new export directory.",
        dir.display()
    );
    let mut model_file = fs::File::create_new(dir.join("models.json"))?;
    model_file.write_all(&serde_json::to_vec_pretty(&models)?)?;
    model_file.sync_all()?;
    if !train.is_empty() {
        fs::write(dir.join("training.json"), serde_json::to_vec(&train)?)?;
    }
    let starts = json!({
        "seed_start": args.seed_start, "seed_end": args.seed_end, "length": 36,
        "selection": "first arrival per seed in ascending seed order", "batch_size": 4,
        "fit_on_this_run": !train.is_empty(), "anchors": anchors,
    });
    fs::write(dir.join("starts.json"), serde_json::to_vec_pretty(&starts)?)?;
    for (index, text) in files.iter().enumerate() {
        fs::write(dir.join(format!("{index:02}.scheme.txt")), text)?;
    }
    fs::write(dir.join("index.json"), serde_json::to_vec_pretty(&rows)?)?;
    println!(
        "Exported 12 groups of four verified SS4 F2 anchors to {}",
        dir.display()
    );
    Ok(())
}

fn arrival_batch(length: usize, first: u64, last: u64) -> Result<Vec<Window>> {
    const THREADS: usize = 12;
    let mode = WalkMode::Arrivals {
        min: length,
        max: length,
    };
    let mut jobs = Vec::new();
    for offset in 0..THREADS {
        jobs.push(std::thread::spawn(move || -> Result<_> {
            let mut rows = Vec::new();
            for seed in (first + offset as u64..=last).step_by(THREADS) {
                walk(seed, mode, &mut rows)?;
            }
            Ok(rows)
        }));
    }
    let mut rows = Vec::new();
    for job in jobs {
        rows.extend(
            job.join()
                .map_err(|_| anyhow::anyhow!("walk thread panicked"))??,
        );
    }
    rows.sort_unstable_by_key(|w| w.seed);
    Ok(rows)
}

fn export_pairs(dir: &Path, models: &Models) -> Result<()> {
    const CAP: usize = 512;
    const BATCH: usize = 120;
    let index = dir.join("panel.json");
    ensure!(!index.try_exists()?, "{} already exists", index.display());
    let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
    let mut panel = Vec::new();
    let mut files = Vec::new();
    for (length, first, last) in [(36, 10_001, 11_024), (35, 20_001, 22_048)] {
        ensure!(first > TRAIN_END);
        let mut seen = HashSet::new();
        // Consume complete batches in seed order so scheduling and the
        // frozen scores cannot affect which first arrivals enter the panel.
        'batches: for from in (first..=last).step_by(BATCH) {
            let to = last.min(from + BATCH as u64 - 1);
            for w in arrival_batch(length, from, to)? {
                let mut scheme = Scheme::naive(fmt);
                scheme.terms = w.anchor.unwrap();
                ensure!(scheme.rank() == length && w.length == length);
                scheme.verify().map_err(anyhow::Error::msg)?;
                let fingerprint = scheme.fingerprint();
                if !seen.insert(fingerprint) {
                    continue;
                }
                let [_, history] = models.score(&w.features)?;
                let name = format!("ss4_r{length}_{}", w.seed);
                let file = format!("{name}.scheme.txt");
                panel.push(json!({
                    "length": length, "seed": w.seed, "history": history,
                    "file": file, "fingerprint": format!("{fingerprint:016x}"),
                }));
                let source = format!("ss4_trace seed {} step {}", w.seed, w.step);
                files.push((file, scheme.to_text(&name, &source)));
                if seen.len() == CAP {
                    break 'batches;
                }
            }
        }
        ensure!(
            seen.len() >= 128,
            "only {} distinct length-{length} arrivals",
            seen.len()
        );
        println!("Selected {} verified length-{length} arrivals", seen.len());
    }
    fs::create_dir_all(dir)?;
    for (file, text) in files {
        fs::File::create_new(dir.join(file))?.write_all(text.as_bytes())?;
    }
    fs::File::create_new(&index)?.write_all(&serde_json::to_vec_pretty(&panel)?)?;
    println!(
        "Exported {} SS4 F2 anchors to {}",
        panel.len(),
        index.display()
    );
    Ok(())
}

fn evaluate(data: &[Window], branch: bool, replicate: bool) -> Result<()> {
    let Models {
        state: snap,
        history: path,
        ..
    } = Models::fit(&training_windows(data))?;
    if branch {
        return branch_test(data, &[snap, path], replicate);
    }
    for (lo, hi) in [(TRAIN_END + 1, PILOT_END), (PILOT_END + 1, LAST)] {
        for r in [37, 36] {
            let test = data
                .iter()
                .filter(|w| (lo..=hi).contains(&w.seed) && w.length == r)
                .collect::<Vec<_>>();
            let labels = test.iter().map(|w| f64::from(w.hit)).collect::<Vec<_>>();
            // Omit whole walks for a paired jackknife. The resulting standard
            // error is conditional on the fitted models and the chosen start.
            let scores = |model: &RidgeRegressor| {
                test.iter()
                    .map(|w| model.predict_one(&w.features[..model.weights.len()]))
                    .collect::<Vec<_>>()
            };
            let state_scores = scores(&snap);
            let path_scores = scores(&path);
            let auc = |scores: &[f64], omit: u64| {
                let keep = |v: &[f64]| {
                    v.iter()
                        .zip(&test)
                        .filter_map(|(&value, w)| (w.seed != omit).then_some(value))
                        .collect::<Vec<_>>()
                };
                let y = keep(&labels);
                if !y.contains(&1.) || !y.contains(&0.) {
                    return f64::NAN;
                }
                roc_auc_score(&y, &keep(scores))
            };
            let deltas = (lo..=hi)
                .map(|id| auc(&path_scores, id) - auc(&state_scores, id))
                .collect::<Vec<_>>();
            let n = deltas.len() as f64;
            let mean = deltas.iter().sum::<f64>() / n;
            let se = ((n - 1.) / n * deltas.iter().map(|a| (a - mean).powi(2)).sum::<f64>()).sqrt();
            let a = auc(&state_scores, 0);
            let b = auc(&path_scores, 0);
            println!("test {}-><={} seeds {lo}..={hi} hits={} windows={} AUC state={a:.4} history={b:.4} difference={:.4} SE={se:.4}",r,r-1,labels.iter().sum::<f64>(),labels.len(),b-a);
        }
    }
    Ok(())
}

/// Deterministic SS4 F2 CPU walks. With no arguments, evaluate held-out forecasts.
#[derive(Parser)]
#[command(group(clap::ArgGroup::new("mode").args(["steps", "trace", "branch", "replicate", "export36", "export_pairs"])))]
#[command(group(clap::ArgGroup::new("export").args(["export36", "export_pairs"])))]
struct Args {
    /// Print all steps from one walk.
    #[arg(long, value_name = "SEED")]
    steps: Option<u64>,
    /// Trace length changes from one walk.
    #[arg(long, value_name = "SEED")]
    trace: Option<u64>,
    /// Compare fresh continuations from groups of four anchors.
    #[arg(long)]
    branch: bool,
    /// Repeat the branch test with different anchor and continuation seeds.
    #[arg(long)]
    replicate: bool,
    /// Export 48 verified length-36 arrivals, scores, models and any training data.
    #[arg(long, value_name = "DIR")]
    export36: Option<PathBuf>,
    /// Export independent held-out length-36 and length-35 arrivals to panel.json.
    #[arg(long, requires = "model_in", conflicts_with_all = ["seed_start", "seed_end"], value_name = "DIR")]
    export_pairs: Option<PathBuf>,
    /// Reuse a frozen models.json for export, skipping training walks and fit.
    #[arg(long, requires = "export", value_name = "PATH")]
    model_in: Option<PathBuf>,
    /// First anchor seed (inclusive, must be outside training seeds 1..=16).
    #[arg(long, requires = "export36", default_value_t = 225)]
    seed_start: u64,
    /// Last anchor seed (inclusive, allow enough seeds for 48 arrivals).
    #[arg(long, requires = "export36", default_value_t = 288)]
    seed_end: u64,
}

impl Args {
    fn anchor_seeds(&self) -> Result<Option<(u64, u64)>> {
        if self.export36.is_some() {
            ensure!(
                self.seed_start > TRAIN_END,
                "anchor seeds must exceed {TRAIN_END}"
            );
            ensure!(
                self.seed_end.saturating_sub(self.seed_start) >= ANCHORS as u64 - 1,
                "expected at least {ANCHORS} seeds in --seed-start..=--seed-end"
            );
            Ok(Some((self.seed_start, self.seed_end)))
        } else if self.branch || self.replicate {
            let first = LAST + if self.replicate { 65 } else { 1 };
            Ok(Some((first, first + 63)))
        } else {
            Ok(None)
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut data = Vec::new();
    if let Some(seed) = args.steps.or(args.trace) {
        let mode = if args.steps.is_some() {
            WalkMode::Steps
        } else {
            WalkMode::Trace
        };
        walk(seed, mode, &mut data)?;
        return Ok(());
    }
    let mut ends = std::collections::BTreeMap::new();
    let mut jobs = Vec::new();
    let anchors = args.anchor_seeds()?;
    let frozen = args.model_in.as_deref().map(Models::load).transpose()?;
    if let Some(dir) = &args.export_pairs {
        return export_pairs(dir, frozen.as_ref().unwrap());
    }
    let train_until = if frozen.is_some() {
        0
    } else if anchors.is_some() {
        TRAIN_END
    } else {
        LAST
    };
    for offset in 1..=4 {
        jobs.push(std::thread::spawn(move || -> Result<_> {
            let mut rows = Vec::new();
            let mut lengths = Vec::new();
            for seed in (offset..=train_until).step_by(4) {
                lengths.push(walk(seed, WalkMode::Forecast, &mut rows)?);
            }
            if let Some((first, last)) = anchors {
                for seed in (first + offset - 1..=last).step_by(4) {
                    walk(seed, WalkMode::Arrivals { min: 36, max: 37 }, &mut rows)?;
                }
            }
            Ok((lengths, rows))
        }));
    }
    for job in jobs {
        let (lengths, rows) = job
            .join()
            .map_err(|_| anyhow::anyhow!("walk thread panicked"))??;
        for length in lengths {
            *ends.entry(length).or_insert(0) += 1;
        }
        data.extend(rows);
    }
    data.sort_by_key(|w| w.seed);
    if args.export36.is_some() {
        return export36(&data, &args, frozen);
    }
    println!("SS4 F2 CPU reference, {LIMIT} steps max, stop at <=35, plateau=128 slack=4. Training and forecast walks only, final lengths {ends:?}");
    evaluate(&data, args.branch || args.replicate, args.replicate)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn export_options_are_scoped_to_held_out_anchors() {
        assert_eq!(
            Args::try_parse_from(["ss4_trace"])
                .unwrap()
                .anchor_seeds()
                .unwrap(),
            None
        );
        assert!(Args::try_parse_from(["ss4_trace", "--model-in", "models.json"]).is_err());
        assert!(Args::try_parse_from(["ss4_trace", "--export-pairs", "out"]).is_err());
        for export in ["--export36", "--export-pairs"] {
            Args::try_parse_from(["ss4_trace", export, "out", "--model-in", "models.json"])
                .unwrap();
        }
        assert!(Args::try_parse_from([
            "ss4_trace",
            "--export-pairs",
            "out",
            "--model-in",
            "models.json",
            "--seed-start",
            "1"
        ])
        .is_err());
        let mut args = Args::try_parse_from(["ss4_trace", "--export36", "out"]).unwrap();
        assert_eq!(args.anchor_seeds().unwrap(), Some((225, 288)));
        args.seed_start = TRAIN_END;
        assert!(args.anchor_seeds().is_err());
        args.seed_start = args.seed_end;
        assert!(args.anchor_seeds().is_err());
    }

    #[test]
    fn first_improvement_is_reproducible() {
        let fmt = Format::parse("ss4").unwrap();
        let scheme = edge_start(fmt);
        assert_eq!(scheme.rank(), 40);
        let mut w = Walker::new(&scheme, 1);
        let mut best = scheme.terms.clone();
        let mut transitions = Vec::new();
        let mut previous = 40;
        for t in 1..=11212 {
            w.run(1, &params(), &mut best, 0, |_| {});
            if w.rank() != previous {
                transitions.push((t, w.rank()));
            }
            previous = w.rank();
        }
        assert_eq!(
            &transitions[transitions.len() - 3..],
            &[(11153, 41), (11177, 40), (11212, 39)]
        );
        assert_eq!(best.len(), 39);
        w.scheme(fmt).verify().unwrap();
    }
    #[test]
    fn terminal_arrival_retains_the_preceding_window() {
        let rows = arrival_batch(35, 1, 1).unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!((row.seed, row.step, row.length), (1, 119_948, 35));
        let terms = row.anchor.as_ref().unwrap();
        assert_eq!(terms.len(), row.length);
        assert_eq!(&row.features[..STATIC], &state(terms));
        assert_eq!(row.features.len(), 21);
        assert!(row.features[20] > 0.); // A reduction happened during the window.
    }

    #[test]
    fn anchors_are_first_arrivals_with_verified_terms() {
        let mut rows = Vec::new();
        walk(1, WalkMode::Arrivals { min: 36, max: 37 }, &mut rows).unwrap();
        assert_eq!(rows.iter().map(|w| w.length).collect::<Vec<_>>(), [37, 36]);
        assert_eq!(rows[1].step, 93_242);
        for row in rows {
            let mut s = Scheme::naive(Format::parse("ss4").unwrap());
            s.terms = row.anchor.unwrap();
            s.verify().unwrap();
            assert_eq!(s.rank(), row.length);
            assert_eq!(&row.features[..STATIC], &state(&s.terms));
            assert!(row.features.iter().all(|v| v.is_finite()));
        }
    }
}
