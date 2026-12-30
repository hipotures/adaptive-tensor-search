//! Small deterministic SS4 evolution fixture. CPU execution only, even when
//! linked with the GPU feature. See README.md for standalone PTX compilation.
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

#[derive(Parser)]
struct Args {
    /// Fresh directory for the data, archive, witnesses and frozen champion.
    out: PathBuf,
    #[arg(long, default_value_t = 51001)]
    seed: u32,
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

fn evaluate(
    g: Genome,
    groups: &[Group],
    ticks: u32,
    dir: &std::path::Path,
) -> Result<(Outcome, f64, f64)> {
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
        x.verify().map_err(anyhow::Error::msg)?;
        if x.rank() <= 32 {
            let path = dir.join(format!(
                "ss4-{}-{:016x}.scheme.txt",
                x.rank(),
                x.fingerprint()
            ));
            if !path.exists() {
                fs::File::create_new(path)?
                    .write_all(x.to_text("ss4", "ATS-E CPU smoke, F2").as_bytes())?;
            }
        }
        verify += check.elapsed().as_secs_f64();
        o.groups += 1;
        o.best_by_group.push(x.rank());
        o.drops += (initial - x.rank()) as u32;
        for (i, c) in o.reached.iter_mut().enumerate() {
            *c += u32::from(x.rank() <= 31 + i);
        }
    }
    ensure!(
        o.steps == groups.len() as u64 * 8 * CHUNK * u64::from(ticks),
        "incomplete panel"
    );
    Ok((o, start.elapsed().as_secs_f64(), verify))
}

fn main() -> Result<()> {
    let args = Args::parse();
    #[cfg(feature = "gpu")]
    println!(
        "CPU fixture, linked FMM CUDA build flags {}",
        fmm::gpu::GpuSearch::build_flags()
    );

    fs::create_dir(&args.out).context("use a new output directory")?;
    let base = u64::from(args.seed) << 32;
    let mut rng = StdRng::seed_from_u64(base);
    let mut seen = BTreeSet::new();
    let mut archive = Archive::default();
    let mut history = fs::File::create_new(args.out.join("train.jsonl"))?;
    let mut tried = Vec::new();
    let train = panel(base, [38, 37], 8, &mut seen)?;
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
            let (o, wall, verify) = evaluate(g, &train, TRAIN_TICKS, &args.out)?;
            tried.push(g);
            writeln!(
                history,
                "{}",
                json!({
                    "generation": generation, "genome": g, "parents": parents,
                    "cell": o.cell(), "outcome": o,
                    "wall_s": wall, "verification_s": verify
                })
            )?;
            archive.insert(g, o);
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
        let (o, wall, verify) = evaluate(g, &test, TEST_TICKS, &args.out)?;
        println!(
            "{name}  <=33 {}/{}  <=32 {}  min {}  copies {}  wall {:.3}s",
            o.reached[2],
            o.groups,
            o.reached[1],
            o.best_by_group.iter().min().unwrap(),
            o.copies,
            wall
        );
        held.push(
            json!({"name":name,"genome":g,"outcome":o,"wall_s":wall,"verification_s":verify}),
        );
    }
    let sources = |v: &[Group]| {
        v.iter()
            .map(|group| {
                json!({
                    "seeds": group.seeds, "length": group.starts[0].rank(),
                    "continuation": group.continuation
                })
            })
            .collect::<Vec<_>>()
    };
    let summary = json!({
        "mode": "cpu-smoke", "seed": args.seed, "chunk": CHUNK,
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
