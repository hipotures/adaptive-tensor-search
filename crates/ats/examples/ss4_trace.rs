//! Deterministic SS4 CPU trace and held-out transfer check. No GPU or policy updates.
//! cargo run -p ats --offline --no-default-features --example ss4_trace
//! Add -- --trace 1 for a rank-change trace, -- --steps 1 for full step states.
//! With --branch, select one of four new anchors then test fresh continuations.
//! --replicate keeps the trained models and changes both anchor and branch seeds.
//! --export36 DIR saves the first 48 length-36 arrivals from seeds 225..=288
//! in seed order. Each consecutive group of four is one selection batch.
//! All seeds start at the 40-product identity, without a lower-length witness.
use anyhow::{ensure, Result};
use ats_ml::{roc_auc_score, RidgeRegressor};
use fmm::{
    scheme::{Format, Scheme, Term},
    walk::{WalkParams, Walker},
};
const HORIZON: u64 = 512;
const LIMIT: u64 = 200_000;
const TRAIN_END: u64 = 16;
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

struct Window {
    seed: u64,
    length: usize,
    features: Vec<f64>,
    hit: bool,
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
fn walk(seed: u64, mode: &str, data: &mut Vec<Window>) -> Result<usize> {
    let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
    let start = edge_start(fmt);
    let params = params();
    let mut last_anchor = usize::MAX;
    let mut w = Walker::new(&start, seed);
    let mut best = w.terms.clone();
    ensure!(best.len() == 40);
    let mut t = 0;
    let mut past = Past::new(&w, t);
    if mode.starts_with("--") {
        println!("seed={seed} t=0 length=40");
    }
    while t < LIMIT && best.len() > 35 {
        // Begin at the incumbent length. Keep one observation per disjoint
        // forecast window. Exclude right-censored starts before seeing labels.
        let length = best.len();
        let sample = t + HORIZON <= LIMIT;
        let x = past.features(&w, t);
        // First arrival only. Do not select survivors by later performance.
        if mode == "anchors" && length < last_anchor && (36..=37).contains(&length) {
            last_anchor = length;
            data.push(Window {
                seed,
                length,
                features: x.clone(),
                hit: false,
                anchor: Some(w.terms.clone()),
            });
            if length == 36 {
                break;
            }
        }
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
            if mode == "--steps" {
                println!(
                    "step={t} flip={} plus={} reset={} terms={:?}",
                    w.stats.flips > flips,
                    w.stats.plus > plus,
                    reset,
                    w.terms
                );
            } else if mode == "--trace" && (prev != w.rank() || reset || w.stats.plus != plus) {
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
                hit = elapsed <= HORIZON;
                break;
            }
            // A reset ends credit for this window. If the time horizon
            // expires above the incumbent, wait until we return to sample.
            if reset || (elapsed >= HORIZON && w.rank() == length) {
                break;
            }
        }
        if sample && mode != "anchors" {
            data.push(Window {
                seed,
                length,
                features: x,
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

fn train_models(data: &[Window]) -> Result<[RidgeRegressor; 2]> {
    let train = data
        .iter()
        .filter(|w| w.seed <= TRAIN_END && (38..=40).contains(&w.length))
        .collect::<Vec<_>>();
    let y: Vec<_> = train.iter().map(|w| f64::from(w.hit)).collect();
    ensure!(y.contains(&1.) && y.contains(&0.));
    let fit = |width| {
        RidgeRegressor::fit(
            &train
                .iter()
                .map(|w| &w.features[..width])
                .collect::<Vec<_>>(),
            &y,
            10.,
        )
    };
    let snap = fit(STATIC);
    let path = fit(train[0].features.len());
    println!(
        "train seeds 1..={TRAIN_END}, lengths 40..38, hits={} windows={}",
        y.iter().sum::<f64>(),
        train.len()
    );
    Ok([snap, path])
}

fn export36(data: &[Window], dir: &std::path::Path) -> Result<()> {
    let [snap, path] = train_models(data)?;
    let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
    let mut files = Vec::new();
    let mut rows = Vec::new();
    for w in data
        .iter()
        .filter(|w| w.length == 36 && w.anchor.is_some())
        .take(48)
    {
        let index = rows.len();
        ensure!((225..=288).contains(&w.seed));
        let mut s = Scheme::naive(fmt);
        s.terms = w.anchor.clone().unwrap();
        ensure!(s.rank() == 36);
        s.verify().map_err(anyhow::Error::msg)?;
        let state = snap.predict_one(&w.features[..STATIC]);
        let history = path.predict_one(&w.features);
        ensure!(state.is_finite() && history.is_finite());
        rows.push(serde_json::json!({
            "seed": w.seed, "index": index, "state": state, "history": history,
            "fingerprint": format!("{:016x}", s.fingerprint())
        }));
        files.push(s.to_text(
            &format!("ss4_r36_{index:02}"),
            &format!("ss4_trace seed {}", w.seed),
        ));
    }
    ensure!(files.len() == 48, "only {} length-36 arrivals", files.len());
    std::fs::create_dir_all(dir)?;
    for (index, text) in files.iter().enumerate() {
        std::fs::write(dir.join(format!("{index:02}.scheme.txt")), text)?;
    }
    std::fs::write(dir.join("index.json"), serde_json::to_vec_pretty(&rows)?)?;
    println!(
        "Exported 12 groups of four verified SS4 F2 anchors to {}",
        dir.display()
    );
    Ok(())
}

fn evaluate(data: &[Window], branch: bool, replicate: bool) -> Result<()> {
    let [snap, path] = train_models(data)?;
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

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut data = Vec::new();
    let mode = args.next();
    let replicate = mode.as_deref() == Some("--replicate");
    let branch = replicate || mode.as_deref() == Some("--branch");
    let export = if mode.as_deref() == Some("--export36") {
        let dir = args
            .next()
            .ok_or_else(|| anyhow::anyhow!("expected --export36 DIR"))?;
        ensure!(args.next().is_none(), "expected --export36 DIR");
        Some(std::path::PathBuf::from(dir))
    } else {
        None
    };
    if let Some(mode) = mode.filter(|_| !branch && export.is_none()) {
        ensure!(
            matches!(mode.as_str(), "--steps" | "--trace"),
            "expected --steps SEED, --trace SEED, --branch, --replicate or --export36 DIR"
        );
        let seed = args
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing seed"))?
            .parse()?;
        walk(seed, &mode, &mut data)?;
        return Ok(());
    }
    let mut ends = std::collections::BTreeMap::new();
    let mut jobs = Vec::new();
    let anchor_base = if export.is_some() {
        Some(224)
    } else if branch {
        Some(LAST + if replicate { 64 } else { 0 })
    } else {
        None
    };
    let train_until = if anchor_base.is_some() {
        TRAIN_END
    } else {
        LAST
    };
    for offset in 1..=4 {
        jobs.push(std::thread::spawn(move || -> Result<_> {
            let mut rows = Vec::new();
            let mut lengths = Vec::new();
            for seed in (offset..=train_until).step_by(4) {
                lengths.push(walk(seed, "", &mut rows)?);
            }
            if let Some(end) = anchor_base {
                for seed in (end + offset..=end + 64).step_by(4) {
                    walk(seed, "anchors", &mut rows)?;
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
    if let Some(dir) = export {
        return export36(&data, &dir);
    }
    println!("SS4 F2 CPU reference, {LIMIT} steps max, stop at <=35, plateau=128 slack=4. Training and forecast walks only, final lengths {ends:?}");
    evaluate(&data, branch, replicate)
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn anchors_are_first_arrivals_with_verified_terms() {
        let mut rows = Vec::new();
        walk(1, "anchors", &mut rows).unwrap();
        assert_eq!(rows.iter().map(|w| w.length).collect::<Vec<_>>(), [37, 36]);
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
