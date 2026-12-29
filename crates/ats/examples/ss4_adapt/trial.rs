use super::*;
use fmm::gpu::{GpuParams, GpuSearch};

const WARM_SECONDS: f64 = 120.;
const TEST_SECONDS: f64 = 1200.;
const SAMPLE: usize = 32;
const INTERVALS: usize = 6;

fn params(seed: u64) -> GpuParams {
    GpuParams {
        walks: WALKS as u32,
        wide: 0,
        probes: 16,
        slack: 4,
        target: 0,
        plus_denom: 0,
        flags: 199791,
        ring: 0,
        plateau: 128,
        seed,
    }
}

fn init(starts: &[Scheme], seed: u64) -> Result<GpuSearch> {
    let gpu = GpuSearch::new_multi(starts, params(seed)).map_err(anyhow::Error::msg)?;
    let lengths = gpu.best_ranks().map_err(anyhow::Error::msg)?;
    ensure!(
        lengths.len() == WALKS
            && lengths
                .iter()
                .enumerate()
                .all(|(i, &r)| r as usize == starts[i % starts.len()].rank()),
        "initial ranks changed"
    );
    Ok(gpu)
}

fn read(gpu: &GpuSearch, minimum: usize) -> Result<Vec<Scheme>> {
    let v = gpu.all_schemes(true).map_err(anyhow::Error::msg)?;
    ensure!(v.len() == WALKS && v.iter().map(Scheme::rank).min() == Some(minimum) && minimum > 0);
    Ok(v)
}

fn improve(
    x: &Scheme,
    index: u64,
    seed: u64,
    walker: usize,
    chunk: usize,
    arm: &str,
) -> Result<()> {
    x.verify().map_err(anyhow::Error::msg)?;
    let file = format!("best-{arm}-{}.scheme.txt", x.rank());
    if !Path::new(&file).try_exists()? {
        fs::File::create_new(file)?.write_all(
            x.to_text(
                "ss4",
                &format!(
                    "GPU seed {seed} walker {walker} chunk {chunk} initial seed {index} arm {arm}"
                ),
            )
            .as_bytes(),
        )?;
    }
    Ok(())
}

fn train(r: &mut Run, fmt: Format) -> Result<RidgeRegressor> {
    let origin = edge_start(fmt);
    let mut learner = learning::Learner::default();
    let mut raw = fs::File::create_new("warm.jsonl")?;
    let mut max_batch = 0.25f64;
    let mut prior = 40;
    r.stats.warm_best = Some(prior);
    r.send("GPU warm-up", "running", true)?;
    // Reserve room to fit, save, reload and validate inside the warm-up.
    while r.started.elapsed().as_secs_f64() + max_batch < WARM_SECONDS - 1.0 {
        ensure!(!stopped(), "interrupted");
        let then = Instant::now();
        let seed = TRAIN + r.stats.warm_batches as u64;
        let mut gpu = init(std::slice::from_ref(&origin), seed)?;
        // Sampling schedule independent of outcomes. Shift lane classes across seeds.
        let ids: Vec<usize> = (0..SAMPLE)
            .map(|k| 64 * k + (seed as usize + 17 * k) % 64)
            .collect();
        let mut prev = vec![origin.clone(); SAMPLE];
        let mut previous_features: Vec<Vec<f64>> = vec![vec![]; SAMPLE];
        let mut flips = 0;
        let mut ms = 0.;
        let mut windows = 0;
        let mut hits = 0;
        for chunk in 1..=INTERVALS {
            let step = gpu.step(CHUNK).map_err(anyhow::Error::msg)?;
            flips = step.counters.flips;
            ms += step.kernel_ms as f64;
            let states = read(&gpu, step.best_rank)?;
            if step.best_rank < prior {
                let w = step.best_walk as usize;
                ensure!(states[w].rank() == step.best_rank);
                improve(&states[w], 0, seed, w, chunk, "warm")?;
                prior = step.best_rank;
            }
            for (j, &w) in ids.iter().enumerate() {
                let x = &states[w];
                let len = prev[j].rank();
                ensure!(x.rank() <= len);
                if len < 38 {
                    continue;
                }
                x.verify().map_err(anyhow::Error::msg)?;
                if chunk > 1 {
                    let hit = x.rank() < len;
                    learner.add(
                        seed,
                        w,
                        chunk - 1,
                        len,
                        std::mem::take(&mut previous_features[j]),
                        hit,
                    );
                    windows += 1;
                    hits += usize::from(hit);
                }
                if chunk < INTERVALS {
                    previous_features[j] = learning::features(&prev[j], x);
                    prev[j].clone_from(x);
                }
            }
        }
        drop(gpu);
        writeln!(
            raw,
            "{}",
            json!({"seed":seed,"windows":windows,"hits":hits,"flips":flips,"kernel_ms":ms,"best":prior})
        )?;
        r.stats.warm_flips += flips;
        r.stats.warm_ms += ms;
        r.stats.warm_best = Some(prior);
        r.stats.train_windows += windows;
        r.stats.train_hits += hits;
        r.stats.warm_batches += 1;
        r.send("GPU warm-up", "running", false)?;
        max_batch = max_batch.max(1.3 * then.elapsed().as_secs_f64());
    }
    raw.sync_all()?;
    r.send("Fitting Ridge", "running", true)?;
    let fit = Instant::now();
    let (model, auc) = learner.fit_save()?;
    let loaded = learning::load(Path::new("adaptive-model.json"))?;
    ensure!(serde_json::to_vec(&model)? == serde_json::to_vec(&loaded)?);
    r.stats.val_auc = Some(auc);
    r.stats.fit_secs = fit.elapsed().as_secs_f64();
    r.stats.warm_secs = r.started.elapsed().as_secs_f64();
    Ok(loaded)
}

fn evaluate(
    panel: &Panel,
    model: &RidgeRegressor,
    batch: usize,
    k: usize,
    deadline: Instant,
    mut best: usize,
) -> Result<Option<Outcomes>> {
    let wall = Instant::now();
    let seed = TEST + batch as u64;
    let origin = |w| panel.seeds[panel.index(k, batch, w)];
    let mut prev: Vec<_> = (0..WALKS)
        .map(|w| panel.schemes[panel.index(k, batch, w)].clone())
        .collect();
    let mut gpu = init(&prev, seed)?;
    let mut o = Outcomes::default();
    for chunk in 1..=CHUNKS {
        ensure!(!stopped(), "interrupted");
        if Instant::now() >= deadline {
            return Ok(None);
        }
        let step = gpu.step(CHUNK).map_err(anyhow::Error::msg)?;
        o.flips = step.counters.flips;
        o.kernel_ms += step.kernel_ms as f64;
        let mut now = read(&gpu, step.best_rank)?;
        ensure!(
            prev.iter().zip(&now).all(|(a, b)| b.rank() <= a.rank()),
            "inconsistent best rank"
        );
        let check = Instant::now();
        if step.best_rank < best {
            let w = step.best_walk as usize;
            ensure!(now[w].rank() == step.best_rank);
            improve(&now[w], origin(w), seed, w, chunk, POLICIES[k])?;
            best = step.best_rank;
        }
        if chunk == CHUNKS {
            for g in 0..GROUPS {
                let w = (g * GROUP..(g + 1) * GROUP)
                    .min_by_key(|&i| now[i].rank())
                    .unwrap();
                now[w].verify().map_err(anyhow::Error::msg)?;
                o.mins.push(now[w].rank());
                o.seed_of_best.push(origin(w));
            }
        }
        o.verify_s += check.elapsed().as_secs_f64();
        if k >= 2 && chunk < CHUNKS {
            let scoring = Instant::now();
            let ranks: Vec<_> = now.iter().map(Scheme::rank).collect();
            let mut scores = vec![0.; WALKS];
            if k == 3 {
                for (i, s) in scores.iter_mut().enumerate() {
                    *s = model.predict_one(&learning::features(&prev[i], &now[i]));
                    ensure!(s.is_finite());
                }
            }
            let pairs = plan(&ranks, &scores, seed.wrapping_mul(17) + chunk as u64);
            gpu.copy_walks(&pairs).map_err(anyhow::Error::msg)?;
            o.copies += pairs.len();
            for (dst, src) in pairs {
                now[dst as usize] = now[src as usize].clone();
            }
            if batch == 1 {
                let lengths = gpu.best_ranks().map_err(anyhow::Error::msg)?;
                ensure!(
                    lengths
                        .iter()
                        .map(|&x| x as usize)
                        .eq(now.iter().map(Scheme::rank)),
                    "copy check"
                );
            }
            o.score_s += scoring.elapsed().as_secs_f64();
        }
        prev = now;
    }
    drop(gpu);
    o.wall_s = wall.elapsed().as_secs_f64();
    Ok(Some(o))
}

pub fn execute(r: &mut Run, panel: &Panel, fmt: Format) -> Result<()> {
    let model = train(r, fmt)?;
    let mut raw = fs::File::create_new("batches.jsonl")?;
    let start = Instant::now();
    let deadline = start + std::time::Duration::from_secs_f64(TEST_SECONDS);
    let mut reserve = 1.0f64;
    r.send("Evaluation", "running", true)?;
    while start.elapsed().as_secs_f64() + reserve < TEST_SECONDS {
        let then = Instant::now();
        let batch = r.stats.batches + 1;
        let mut results: [Outcomes; 4] = std::array::from_fn(|_| Outcomes::default());
        let order: [usize; 4] = std::array::from_fn(|j| (j + batch - 1) % 4);
        for &k in &order {
            let attempt = evaluate(panel, &model, batch, k, deadline, r.stats.arms[k].best);
            if !matches!(attempt, Ok(Some(_))) {
                fs::write(
                    "censored.json",
                    serde_json::to_vec(
                        &json!({"batch":batch,"seed":TEST+batch as u64,"order":order,"interrupted_arm":k,"arms":results,"error":attempt.as_ref().err().map(|e|e.to_string())}),
                    )?,
                )?;
                attempt?;
                r.stats.test_secs = start.elapsed().as_secs_f64();
                ensure!(r.stats.batches > 0, "no complete batch");
                return Ok(());
            }
            results[k] = attempt?.unwrap();
        }
        writeln!(
            raw,
            "{}",
            json!({"batch":batch,"seed":TEST+batch as u64,"order":order,"arms":results})
        )?;
        for (arm, o) in r.stats.arms.iter_mut().zip(&results) {
            arm.add(o, batch);
        }
        r.stats.batches = batch;
        r.stats.test_secs = start.elapsed().as_secs_f64();
        r.send("Evaluation", "running", false)?;
        reserve = reserve.max(1.3 * then.elapsed().as_secs_f64());
    }
    raw.sync_all()?;
    r.stats.test_secs = start.elapsed().as_secs_f64();
    ensure!(r.stats.batches > 0, "no complete batch");
    Ok(())
}
