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
mod repeated;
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

#[derive(Parser, Clone)]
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
    /// Repeat the whole paired experiment on fresh starts for this many seconds.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=86400))]
    seconds: Option<u32>,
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

fn source_batch(origin: &Scheme, base: u64, lengths: [usize; 2]) -> Vec<[Option<Scheme>; 2]> {
    let mut hits = vec![[None, None]; 48];
    std::thread::scope(|scope| {
        for (i, chunk) in hits.chunks_mut(4).enumerate() {
            scope.spawn(move || {
                for (j, out) in chunk.iter_mut().enumerate() {
                    let mut w = Walker::new(origin, base + (4 * i + j) as u64);
                    let mut best = origin.terms.clone();
                    w.run(
                        100_000,
                        &params(CONTROL),
                        &mut best,
                        lengths[0].min(lengths[1]),
                        |terms| {
                            if let Some(k) = lengths.iter().position(|&n| n == terms.len()) {
                                let mut x = origin.clone();
                                x.terms = terms.to_vec();
                                out[k] = Some(x);
                            }
                        },
                    );
                }
            });
        }
    });
    hits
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
    let mut buffer = Vec::new().into_iter();
    for i in 0..count {
        let mut starts = Vec::new();
        let mut seeds = Vec::new();
        while starts.len() < 4 {
            ensure!(serial < 1000, "too few distinct starts");
            if buffer.len() == 0 {
                // Source walks are independent. Record both first hits, then
                // consume in seed order exactly as in the serial sampler.
                buffer = source_batch(&origin, base + serial, lengths).into_iter();
            }
            let seed = base + serial;
            serial += 1;
            let mut hits = buffer.next().unwrap();
            let Some(x) = hits[i % 2].take() else {
                continue;
            };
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
                fs::File::create_new(path)?
                    .write_all(x.to_text("ss4", &format!("ATS-E {backend}, F2")).as_bytes())?;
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
    ensure!(
        gpu || args.fixture || args.seconds.is_none(),
        "timed runs require GPU or an offline fixture"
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
    let mut seen = BTreeSet::new();
    #[cfg(feature = "atse-gpu")]
    let mut device = if args.backend == Backend::Gpu {
        ensure!(!stopped(), "interrupted by Agent Angel");
        let mut dev = gpu::Device::open()?;
        // Use the known parity fixture once, outside the timed comparison.
        let seed = if args.seconds.is_some() {
            51001
        } else {
            args.seed
        };
        let sources = panel(u64::from(seed) << 32, [38, 37], 8, &mut BTreeSet::new())?;
        let preflight = dev.parity(&sources)?;
        fs::write(
            args.out.join("parity.json"),
            serde_json::to_vec_pretty(&preflight)?,
        )?;
        Some(dev)
    } else {
        None
    };
    let start = Instant::now();
    let mut run_round = |config: &Args, monitor: &mut monitor::Monitor| {
        round(
            config,
            monitor,
            start,
            &mut seen,
            #[cfg(feature = "atse-gpu")]
            device.as_mut(),
        )
    };
    let Some(seconds) = args.seconds else {
        return run_round(args, monitor).map(|_| ());
    };
    let mut rounds = 0u32;
    let mut journal = fs::File::create_new(args.out.join("rounds.jsonl"))?;
    while start.elapsed().as_secs() < u64::from(seconds) {
        let config = Args {
            out: args.out.join(format!("round-{rounds:05}")),
            seed: args
                .seed
                .checked_add(rounds)
                .context("exhausted round seeds")?,
            ..args.clone()
        };
        fs::create_dir(&config.out)?;
        let complete = run_round(&config, monitor)?;
        let elapsed = start.elapsed().as_secs_f64();
        writeln!(
            journal,
            "{}",
            json!({"round":rounds,"seed":config.seed,"elapsed_s":elapsed,"complete":complete})
        )?;
        if !complete {
            break;
        }
        rounds += 1;
        monitor.paired(elapsed)?;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let summary = monitor.totals(elapsed, rounds)?;
    fs::write(
        args.out.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    ensure!(rounds > 0, "time budget too short for a complete round");
    Ok(())
}

fn round(
    args: &Args,
    monitor: &mut monitor::Monitor,
    start: Instant,
    seen: &mut BTreeSet<u64>,
    #[cfg(feature = "atse-gpu")] mut device: Option<&mut gpu::Device>,
) -> Result<bool> {
    let is_gpu = args.backend == Backend::Gpu;
    let check_stop = || -> Result<()> {
        ensure!(!is_gpu || !stopped(), "interrupted by Agent Angel");
        Ok(())
    };
    check_stop()?;
    let base = u64::from(args.seed) << 32;
    let mut rng = StdRng::seed_from_u64(base);
    let mut archive = Archive::default();
    let mut history = fs::File::create_new(args.out.join("train.jsonl"))?;
    let mut tried = Vec::new();
    let train = panel(base, [38, 37], 8, seen)?;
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
            // Stop between candidates. Once testing starts, finish the matched pair.
            if args
                .seconds
                .is_some_and(|s| start.elapsed().as_secs() >= u64::from(s))
            {
                return Ok(false);
            }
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
    if args
        .seconds
        .is_some_and(|s| start.elapsed().as_secs() >= u64::from(s))
    {
        return Ok(false);
    }
    let test = panel(base + (1 << 20), [36, 35], 16, seen)?;
    if args
        .seconds
        .is_some_and(|s| start.elapsed().as_secs() >= u64::from(s))
    {
        return Ok(false);
    }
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
        "mode": match (is_gpu,args.seconds.is_some()){ (true,true)=>"gpu-round",(false,true)=>"fixture-round",(true,false)=>"gpu-smoke",_=>"cpu-smoke"}, "seed": args.seed, "chunk": CHUNK,
        "generations": GENERATIONS, "population": POPULATION,
        "train_ticks": TRAIN_TICKS, "test_ticks": TEST_TICKS,
        "train": sources(&train), "test": sources(&test),
        "elites": archive.0.iter().collect::<Vec<_>>(), "held_out": held
    });
    fs::write(
        args.out.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    Ok(true)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod transfer;
