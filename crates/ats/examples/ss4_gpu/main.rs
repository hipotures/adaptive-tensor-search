//! Matched CPU-to-GPU transfer test. Run ss4_trace --export36 starts first.
//! For an isolated fixture use --fixture with an empty VISUALIS_SPOOL.
//! Live runs require an Agent Angel test session and a functioning collector.
use anyhow::{ensure, Result};
use fmm::scheme::{Format, Ring, Scheme};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{fs, io::Write, path::Path, time::Instant};
mod live;
const N: usize = 48;
const EACH: usize = 64;
const WALKS: usize = N * EACH;
#[derive(Deserialize)]
struct Anchor {
    index: usize,
    fingerprint: String,
    state: f64,
    history: f64,
}
struct Panel {
    starts: Vec<Scheme>,
    picks: [Vec<usize>; 3],
}
impl Panel {
    fn load() -> Result<Self> {
        let metadata: Vec<Anchor> = serde_json::from_slice(&fs::read("starts/index.json")?)?;
        ensure!(metadata.len() == N);
        let mut starts = Vec::new();
        let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
        for (i, m) in metadata.iter().enumerate() {
            let s = Scheme::parse(&fs::read_to_string(format!("starts/{i:02}.scheme.txt"))?)
                .map_err(anyhow::Error::msg)?;
            ensure!(
                s.fmt == fmt
                    && s.ring == Ring::F2
                    && s.rank() == 36
                    && i == m.index
                    && format!("{:016x}", s.fingerprint()) == m.fingerprint
            );
            s.verify().map_err(anyhow::Error::msg)?;
            starts.push(s);
        }
        let pick = |f: fn(&Anchor) -> f64| {
            metadata
                .chunks_exact(4)
                .map(|g| g.iter().max_by(|a, b| f(a).total_cmp(&f(b))).unwrap().index)
                .collect::<Vec<_>>()
        };
        let picks = [(0..N).collect(), pick(|m| m.state), pick(|m| m.history)];
        Ok(Self { starts, picks })
    }
}
#[derive(Default)]
struct Totals {
    batches: u64,
    hits: [Vec<u64>; 2],
    best: usize,
    flips: u64,
    ms: f64,
    verify_s: f64,
    publish_s: f64,
}
impl Totals {
    fn new() -> Self {
        Self {
            hits: [vec![0; N], vec![0; N]],
            best: 36,
            ..Self::default()
        }
    }
    fn row(&self, p: &Panel, rate: Option<f64>) -> Value {
        let mut row = json!({"best":self.best,"target":35,"walks":self.batches*WALKS as u64,"batches":self.batches,"speed":rate});
        for (h, prefix) in ["", "long_"].iter().enumerate() {
            for (name, ids) in ["uniform", "state", "history"].iter().zip(&p.picks) {
                let successes: u64 = ids.iter().map(|&i| self.hits[h][i]).sum();
                let den = self.batches * (EACH * ids.len()) as u64;
                row[format!("{prefix}{name}")] = if den == 0 {
                    Value::Null
                } else {
                    json!(100. * successes as f64 / den as f64)
                };
            }
        }
        row
    }
    fn checkpoint(&self, p: &Panel, status: &str, id: &str) -> Result<()> {
        let v = json!({"run_id":id,"status":status,"row":self.row(p,None),"picks":p.picks,"hits":self.hits,
              "kernel_ms":self.ms,"verify_s":self.verify_s,"publish_s":self.publish_s,"flips":self.flips,"walks_per_anchor_per_batch":EACH});
        fs::write("summary.tmp", serde_json::to_vec_pretty(&v)?)?;
        fs::rename("summary.tmp", "summary.json")?;
        Ok(())
    }
}

fn owner(w: usize) -> usize {
    (w % N + (w / N) % 8) % N
}

#[cfg(feature = "gpu")]
fn run(p: &Panel, t: &mut Totals, live: &live::Live, id: &str) -> Result<()> {
    use fmm::gpu::{GpuParams, GpuSearch};
    let start = Instant::now();
    let mut stamp = start;
    let (mut last_flips, mut last_ms) = (0, 0.);
    let mut raw = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open("batches.jsonl")?;
    // Round-robin starts with equal representation in all w mod 8 kernel classes.
    let starts = (0..N * 8)
        .map(|j| p.starts[owner(j)].clone())
        .collect::<Vec<_>>();
    let mut max_batch = 1f64;
    let stop = Path::new(".a2/stop");
    while start.elapsed().as_secs_f64() + max_batch.max(1.) < 300. && !stop.exists() {
        let began = Instant::now();
        let seed = 2026122900360000u64 + t.batches;
        let params = GpuParams {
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
        };
        let mut gpu = GpuSearch::new_multi(&starts, params).map_err(anyhow::Error::msg)?;
        let initial = gpu.best_ranks().map_err(anyhow::Error::msg)?;
        ensure!(initial.len() == WALKS && initial.iter().all(|&r| r == 36));
        let mut lengths = Vec::new();
        let mut ms = 0.;
        let mut flips = 0;
        let mut local_best = t.best;
        let mut verify = 0.;
        for steps in [4096, 65536 - 4096] {
            if stop.exists() || start.elapsed().as_secs_f64() >= 299. {
                return Ok(());
            }
            let step = gpu.step(steps).map_err(anyhow::Error::msg)?;
            ms += f64::from(step.kernel_ms);
            flips = step.counters.flips;
            let now = Instant::now();
            let schemes = gpu.all_schemes(true).map_err(anyhow::Error::msg)?;
            ensure!(
                schemes.len() == WALKS
                    && schemes.iter().map(|s| s.rank()).min() == Some(step.best_rank)
            );
            let mut ranks = Vec::with_capacity(WALKS);
            for (w, s) in schemes.into_iter().enumerate() {
                ensure!((1..=36).contains(&s.rank()));
                if s.rank() <= 35 {
                    s.verify().map_err(anyhow::Error::msg)?;
                    if s.rank() < local_best {
                        local_best = s.rank();
                        fs::write(
                            format!("best-{local_best}.scheme.txt"),
                            s.to_text(
                                "ss4",
                                &format!(
                                    "GPU seed {seed} walk {w} horizon {}",
                                    if lengths.is_empty() { 4096 } else { 65536 }
                                ),
                            ),
                        )?;
                    }
                }
                ranks.push(s.rank() as u8);
            }
            lengths.push(ranks);
            verify += now.elapsed().as_secs_f64();
        }
        drop(gpu);
        ensure!(lengths[0].iter().zip(&lengths[1]).all(|(a, b)| b <= a));
        writeln!(
            raw,
            "{}",
            json!({"seed":seed,"r4096":lengths[0],"r65536":lengths[1],"ms":ms,"flips":flips,"verify_s":verify})
        )?;
        for (hits, ranks) in t.hits.iter_mut().zip(&lengths) {
            for (w, &r) in ranks.iter().enumerate() {
                hits[owner(w)] += u64::from(r <= 35);
            }
        }
        t.best = local_best;
        t.batches += 1;
        t.flips += flips;
        t.ms += ms;
        t.verify_s += verify;
        if t.batches == 1 || stamp.elapsed().as_secs_f64() >= 5. {
            let at = Instant::now();
            let rate = (t.flips - last_flips) as f64 / ((t.ms - last_ms) * 1000.);
            let row = t.row(p, Some(rate));
            live.emit(row.clone(), "running")?;
            println!("{row}");
            t.publish_s += at.elapsed().as_secs_f64();
            last_flips = t.flips;
            last_ms = t.ms;
            stamp = at;
            raw.sync_data()?;
            t.checkpoint(p, "running", id)?;
        }
        max_batch = max_batch.max(began.elapsed().as_secs_f64() * 1.5);
    }
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn run(_: &Panel, _: &mut Totals, _: &live::Live, _: &str) -> Result<()> {
    anyhow::bail!("GPU build required")
}

fn main() -> Result<()> {
    let p = Panel::load()?;
    let session = fs::read_to_string("session-id")?.trim().to_owned();
    let mut t = Totals::new();
    if std::env::args().nth(1).as_deref() == Some("--fixture") {
        let live = live::Live::new("ss4-fixture", &session)?;
        live.emit(t.row(&p, None), "running")?;
        t.batches = 1;
        t.best = 35;
        for i in 0..N {
            t.hits[0][i] = i as u64;
            t.hits[1][i] = i as u64 + 10;
        }
        live.emit(t.row(&p, Some(300.)), "completed")?;
        return Ok(());
    }
    let id = std::env::var("A2_RUN_ID")?;
    ensure!(std::env::var("A2_SESSION")? == session);
    let live = live::Live::new(&id, &session)?;
    let result = live
        .start(t.row(&p, None))
        .and_then(|_| run(&p, &mut t, &live, &id));
    let interrupted = Path::new(".a2/stop").exists();
    let status = if interrupted {
        "interrupted"
    } else if result.is_err() || t.batches == 0 {
        "failed"
    } else {
        "completed"
    };
    t.checkpoint(&p, status, &id)?;
    live.emit(t.row(&p, None), status)?;
    if interrupted {
        std::process::exit(75);
    }
    result?;
    ensure!(t.batches > 0);
    Ok(())
}

#[test]
fn equitable_walker_classes() {
    let mut bins = [[0; 8]; N];
    for w in 0..WALKS {
        assert_eq!(owner(w), owner(w % (N * 8)));
        bins[owner(w)][w % 8] += 1;
    }
    assert_eq!(bins, [[EACH / 8; 8]; N]);
}
