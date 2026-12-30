//! SS4 evolution fixture. CPU by default, Rust CUDA via an explicit opt-in.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use fmm::{
    scheme::{Format, Scheme},
    walk::{WalkParams, Walker},
};
use rand::{rngs::StdRng, SeedableRng};
use serde_json::json;
use std::{collections::BTreeSet, fs, io::Write, path::PathBuf, time::Instant};

mod evolution;
#[cfg(feature = "atse-gpu")]
mod gpu;
mod monitor;
mod policy;
#[path = "../common/ss4.rs"]
mod ss4;
use evolution::{Archive, Outcome, CONTROL};
use policy::{plan, Genome};

const CHUNK: u64 = 512;
const GENERATIONS: usize = 4;
const POPULATION: usize = 6;
const TRAIN_TICKS: u32 = 8;
const TEST_TICKS: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Backend {
    Cpu,
    Gpu,
}

#[derive(Parser)]
struct Args {
    /// Fresh directory for the data, archive, witnesses and frozen champion.
    out: PathBuf,
    #[arg(long, default_value_t = 51001)]
    seed: u32,
    /// GPU requires the atse-gpu build, Agent Angel and live Visualis.
    #[arg(long, value_enum, default_value = "cpu")]
    backend: Backend,
    /// Save a private Visualis fixture under OUT (CPU only).
    #[arg(long)]
    fixture: bool,
}

fn params(g: Genome) -> WalkParams {
    WalkParams {
        plateau: g.plateau.into(),
        slack: g.slack.into(),
        probes: g.probes.into(),
        ..Default::default()
    }
}

struct Group {
    starts: Vec<Scheme>,
    seeds: Vec<u64>,
    continuation: u64,
}

// Disjoint source walks for every start. No prior winners or model scores.
fn panel(
    base: u64,
    lengths: [usize; 2],
    count: usize,
    seen: &mut BTreeSet<u64>,
) -> Result<Vec<Group>> {
    let origin = ss4::edge_start(Format::parse("ss4").map_err(anyhow::Error::msg)?);
    let mut serial = 0u64;
    let mut result = Vec::new();
    for i in 0..count {
        let mut starts = Vec::new();
        let mut seeds = Vec::new();
        while starts.len() < 4 {
            ensure!(serial < 1000, "too few distinct starts");
            let seed = base + serial;
            serial += 1;
            let mut w = Walker::new(&origin, seed);
            let mut best = w.terms.clone();
            let target = lengths[i % 2];
            w.run(100_000, &params(CONTROL), &mut best, target, |_| {});
            if best.len() != target {
                continue;
            }
            let mut x = origin.clone();
            x.terms = best;
            x.verify().map_err(anyhow::Error::msg)?;
            if seen.insert(x.fingerprint()) {
                seeds.push(seed);
                starts.push(x);
            }
        }
        result.push(Group {
            starts,
            seeds,
            continuation: base + 10000 + 8 * i as u64,
        });
    }
    Ok(result)
}

struct Trial {
    o: Outcome,
    wall: f64,
    verify: f64,
    device: Option<f64>,
}

impl Trial {
    fn record(&self, g: Genome) -> serde_json::Value {
        let mut v =
            json!({"genome":g,"outcome":self.o,"wall_s":self.wall,"verification_s":self.verify});
        if let Some(t) = self.device {
            v["device_s"] = json!(t);
        }
        v
    }
}

impl Outcome {
    fn record(
        &mut self,
        x: &Scheme,
        initial: usize,
        dir: &std::path::Path,
        backend: &str,
    ) -> Result<()> {
        ensure!(x.rank() > 0 && x.rank() <= initial, "invalid panel minimum");
        x.verify().map_err(anyhow::Error::msg)?;
        if x.rank() <= 32 {
            let path = dir.join(format!(
                "ss4-{}-{:016x}.scheme.txt",
                x.rank(),
                x.fingerprint()
            ));
            if !path.try_exists()? {
                fs::File::create_new(path)?.write_all(
                    x.to_text("ss4", &format!("ATS-E {backend} smoke, F2"))
                        .as_bytes(),
                )?;
            }
        }
        self.groups += 1;
        self.best_by_group.push(x.rank());
        self.drops += (initial - x.rank()) as u32;
        for (i, c) in self.reached.iter_mut().enumerate() {
            *c += u32::from(x.rank() <= 31 + i);
        }
        Ok(())
    }
}

fn cpu_trial(g: Genome, groups: &[Group], ticks: u32, dir: &std::path::Path) -> Result<Trial> {
    let start = Instant::now();
    let mut verify = 0.;
    let mut o = Outcome::default();
    let p = params(g);
    for group in groups {
        let initial = group.starts[0].rank();
        let mut walks: [Walker; 8] = std::array::from_fn(|i| {
            Walker::new(&group.starts[i % 4], group.continuation + i as u64)
        });
        let mut best = walks.each_ref().map(|w| w.terms.clone());
        for tick in 1..=ticks {
            for (w, b) in walks.iter_mut().zip(&mut best) {
                w.run(CHUNK, &p, b, 0, |_| {});
            }
            if tick == ticks {
                break;
            }
            let lengths = best.each_ref().map(|s| s.len() as i32);
            let mut moves = plan(g, &lengths, tick);
            while moves != 0 {
                let (src, dst) = policy::endpoints(moves);
                best[dst] = best[src].clone();
                walks[dst].load(&best[dst]); // keep receiver RNG and accumulated counters
                o.copies += 1;
                moves >>= 8;
            }
        }
        let check = Instant::now();
        for w in &walks {
            o.flips += w.stats.flips;
            o.plus += w.stats.plus;
            o.steps += w.stats.flips + w.stats.probe_misses;
        }
        let mut x = group.starts[0].clone();
        x.terms = best.into_iter().min_by_key(Vec::len).unwrap();
        o.record(&x, initial, dir, "CPU")?;
        verify += check.elapsed().as_secs_f64();
    }
    ensure!(
        o.steps == groups.len() as u64 * 8 * CHUNK * u64::from(ticks),
        "incomplete panel"
    );
    Ok(Trial {
        o,
        wall: start.elapsed().as_secs_f64(),
        verify,
        device: None,
    })
}

fn stopped() -> bool {
    std::path::Path::new(".a2/stop").exists()
}

fn main() -> Result<()> {
    let args = Args::parse();
    let gpu = args.backend == Backend::Gpu;
    ensure!(!(gpu && args.fixture), "--fixture is CPU only");
    ensure!(
        !gpu || cfg!(feature = "atse-gpu"),
        "rebuild with --features atse-gpu"
    );
    ensure!(
        !gpu || std::env::var("A2_RUN_ID").is_ok(),
        "GPU requires a Visualis-enabled Agent Angel run"
    );
    fs::create_dir(&args.out).context("use a new output directory")?;
    let mut monitor = monitor::Monitor::new(&args)?;
    let result = monitor.start(gpu).and_then(|_| run(&args, &mut monitor));
    let interrupted = gpu && stopped();
    let status = if interrupted {
        "interrupted"
    } else if result.is_ok() {
        "completed"
    } else {
        "failed"
    };
    if let Err(e) = &result {
        fs::write(args.out.join("error.txt"), format!("{e:#}\n"))?;
    }
    let completion = monitor.finish(status);
    if interrupted {
        completion?;
        std::process::exit(75);
    }
    result.and(completion)
}

fn run(args: &Args, monitor: &mut monitor::Monitor) -> Result<()> {
    let is_gpu = args.backend == Backend::Gpu;
    let check_stop = || -> Result<()> {
        ensure!(!is_gpu || !stopped(), "interrupted by Agent Angel");
        Ok(())
    };
    check_stop()?;
    let base = u64::from(args.seed) << 32;
    let mut rng = StdRng::seed_from_u64(base);
    let mut seen = BTreeSet::new();
    let mut archive = Archive::default();
    let mut history = fs::File::create_new(args.out.join("train.jsonl"))?;
    let mut tried = Vec::new();
    let train = panel(base, [38, 37], 8, &mut seen)?;
    #[cfg(feature = "atse-gpu")]
    let mut device = if is_gpu {
        check_stop()?;
        let mut dev = gpu::Device::open()?;
        let preflight = dev.parity(&train)?;
        fs::write(
            args.out.join("parity.json"),
            serde_json::to_vec_pretty(&preflight)?,
        )?;
        Some(dev)
    } else {
        None
    };
    #[cfg_attr(not(feature = "atse-gpu"), allow(unused_mut))]
    let mut evaluate = |g: Genome, groups: &[Group], ticks: u32| -> Result<Trial> {
        check_stop()?;
        #[cfg(feature = "atse-gpu")]
        if let Some(d) = device.as_mut() {
            return d.evaluate(g, groups, ticks, &args.out);
        }
        cpu_trial(g, groups, ticks, &args.out)
    };
    let mut batch = vec![
        (CONTROL, None),
        (
            Genome {
                copies: 2,
                ..CONTROL
            },
            None,
        ),
        (
            Genome {
                plateau: 32,
                slack: 6,
                copies: 1,
                ..CONTROL
            },
            None,
        ),
        (
            Genome {
                plateau: 512,
                slack: 2,
                ..CONTROL
            },
            None,
        ),
        (
            Genome {
                plateau: 64,
                probes: 8,
                copies: 2,
                min_gain: 2,
                ..CONTROL
            },
            None,
        ),
        (
            Genome {
                plateau: 256,
                probes: 32,
                copies: 1,
                period_mask: 1,
                ..CONTROL
            },
            None,
        ),
    ];
    for generation in 0..GENERATIONS {
        if generation > 0 {
            for _ in 0..1000 {
                let [a, b] = archive.parents(&mut rng);
                let child = Genome::breed(a, b, &mut rng);
                if tried.contains(&child) || batch.iter().any(|(x, _)| *x == child) {
                    continue;
                }
                batch.push((child, Some([a, b])));
                if batch.len() == POPULATION {
                    break;
                }
            }
        }
        ensure!(batch.len() == POPULATION, "mutation space exhausted");
        for (g, parents) in batch.drain(..) {
            let trial = evaluate(g, &train, TRAIN_TICKS)?;
            tried.push(g);
            let mut row = trial.record(g);
            row["generation"] = json!(generation);
            row["parents"] = json!(parents);
            row["cell"] = json!(trial.o.cell());
            writeln!(history, "{row}")?;
            archive.insert(g, trial.o.clone());
            monitor.panel("training", &trial, archive.0.len())?;
        }
        println!(
            "generation {}  genomes {}  cells {}/9",
            generation + 1,
            tried.len(),
            archive.0.len()
        );
    }
    let champion = archive.best();
    let frozen = args.out.join("champion.json");
    fs::write(&frozen, serde_json::to_vec_pretty(&champion)?)?;
    let reloaded: Genome = serde_json::from_slice(&fs::read(frozen)?)?;
    ensure!(reloaded == champion, "champion round trip");
    let test = panel(base + (1 << 20), [36, 35], 16, &mut seen)?;
    let mut held = Vec::new();
    for (name, g) in [("control", CONTROL), ("evolved", reloaded)] {
        let trial = evaluate(g, &test, TEST_TICKS)?;
        let o = &trial.o;
        let wall = trial.wall;
        println!(
            "{name}  <=33 {}/{}  <=32 {}  min {}  copies {}  wall {:.3}s",
            o.reached[2],
            o.groups,
            o.reached[1],
            o.best_by_group.iter().min().unwrap(),
            o.copies,
            wall
        );
        let mut row = trial.record(g);
        row["name"] = json!(name);
        if is_gpu {
            fs::write(
                args.out.join(format!("{name}.json")),
                serde_json::to_vec_pretty(&row)?,
            )?;
        }
        held.push(row);
        monitor.panel(name, &trial, archive.0.len())?;
    }
    let sources = |v: &[Group]| {
        v.iter()
            .map(|group| {
                json!({
                    "seeds": group.seeds, "length": group.starts[0].rank(),
                    "continuation": if is_gpu {v[0].continuation} else {group.continuation}
                })
            })
            .collect::<Vec<_>>()
    };
    let summary = json!({
        "mode": if is_gpu {"gpu-smoke"} else {"cpu-smoke"}, "seed": args.seed, "chunk": CHUNK,
        "generations": GENERATIONS, "population": POPULATION,
        "train_ticks": TRAIN_TICKS, "test_ticks": TEST_TICKS,
        "train": sources(&train), "test": sources(&test),
        "elites": archive.0.iter().collect::<Vec<_>>(), "held_out": held
    });
    fs::write(
        args.out.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod transfer;
