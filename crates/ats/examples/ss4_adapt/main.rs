//! SS4 F2 warm-up and matched adaptive allocation. The two phases form one
//! A2 test. --fixture validates the entire panel and telemetry without CUDA.
#![cfg_attr(not(feature = "gpu"), allow(dead_code, unused_imports))]
use anyhow::{ensure, Result};
use ats_ml::RidgeRegressor;
use fmm::scheme::{Format, Ring, Scheme};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{fs, io::Write, path::Path, time::Instant};
mod learning;
mod live;
#[cfg(feature = "gpu")]
mod trial;
const GROUP: usize = 8;
const GROUPS: usize = 256;
const WALKS: usize = GROUP * GROUPS;
const CHUNK: u64 = 4096;
const CHUNKS: usize = 16;
const POLICIES: [&str; 4] = ["uniform", "frozen", "rank", "learned"];
const TRAIN: u64 = 2026123001000000;
const TEST: u64 = 2026123002000000;
const FIRST: usize = 36;
const SECOND: usize = 35;

#[derive(Deserialize)]
struct Item {
    seed: u64,
    length: usize,
    fingerprint: String,
    history: f64,
    file: String,
}
struct Panel {
    schemes: Vec<Scheme>,
    seeds: Vec<u64>,
    selected: Vec<usize>,
}

fn start_length(g: usize) -> usize {
    if g < GROUPS / 2 {
        FIRST
    } else {
        SECOND
    }
}

impl Panel {
    fn load() -> Result<Self> {
        let meta: Vec<Item> = serde_json::from_slice(&fs::read("panel/panel.json")?)?;
        ensure!(meta.len() == 4 * GROUPS);
        let mut seeds = Vec::new();
        let mut schemes = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (i, a) in meta.iter().enumerate() {
            let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
            ensure!(a.length == start_length(i / 4) && a.history.is_finite());
            ensure!(a.file == format!("ss4_r{}_{}.scheme.txt", a.length, a.seed));
            let x = Scheme::parse(&fs::read_to_string(Path::new("panel").join(&a.file))?)
                .map_err(anyhow::Error::msg)?;
            ensure!(x.rank() == a.length && x.ring == Ring::F2 && x.fmt == fmt);
            ensure!(
                format!("{:016x}", x.fingerprint()) == a.fingerprint
                    && seen.insert(x.fingerprint())
            );
            x.verify().map_err(anyhow::Error::msg)?;
            ensure!(
                fmm::walk::Walker::new(&x, 0).rank() == a.length,
                "unsettled start {}",
                a.seed
            );
            seeds.push(a.seed);
            schemes.push(x);
        }
        let selected = (0..GROUPS)
            .map(|g| {
                (4 * g..4 * g + 4)
                    .max_by(|&i, &j| meta[i].history.total_cmp(&meta[j].history))
                    .unwrap()
            })
            .collect();
        Ok(Self {
            seeds,
            schemes,
            selected,
        })
    }
    fn index(&self, arm: usize, batch: usize, w: usize) -> usize {
        let g = w / GROUP;
        if arm == 0 {
            4 * g + (w + batch) % 4
        } else {
            self.selected[g]
        }
    }
}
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

// Within each group, two distinct children get distinct parents. No cross-arm
// state and no sharing between start groups. The receiver keeps its RNG.
fn plan(ranks: &[usize], scores: &[f64], seed: u64) -> Vec<(i32, i32)> {
    use rand::{RngCore, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    assert_eq!(ranks.len(), scores.len());
    assert_eq!(ranks.len() % GROUP, 0);
    let mut pairs = Vec::with_capacity(ranks.len() / 4);
    for g in (0..ranks.len()).step_by(GROUP) {
        let mut v: [(usize, u64); GROUP] = std::array::from_fn(|i| (g + i, rng.next_u64()));
        v.sort_unstable_by(|&(i, a), &(j, b)| {
            ranks[i]
                .cmp(&ranks[j])
                .then_with(|| scores[j].total_cmp(&scores[i]))
                .then_with(|| a.cmp(&b))
        });
        for i in 0..2 {
            pairs.push((v[7 - i].0 as i32, v[i].0 as i32));
        }
    }
    pairs
}

#[derive(Default, Serialize)]
struct Outcomes {
    mins: Vec<usize>,
    seed_of_best: Vec<u64>,
    copies: usize,
    flips: u64,
    kernel_ms: f64,
    score_s: f64,
    verify_s: f64,
    wall_s: f64,
}
#[derive(Serialize)]
struct Arm {
    best: usize,
    source: String,
    hits: [[usize; 5]; 2],
    copies: usize,
    kernel_ms: f64,
    flips: u64,
    score_s: f64,
    verify_s: f64,
    wall_s: f64,
}
impl Default for Arm {
    fn default() -> Self {
        Self {
            best: 36,
            source: "Pending evaluation".into(),
            hits: [[0; 5]; 2],
            copies: 0,
            kernel_ms: 0.,
            flips: 0,
            score_s: 0.,
            verify_s: 0.,
            wall_s: 0.,
        }
    }
}
impl Arm {
    fn add(&mut self, r: &Outcomes, batch: usize) {
        assert_eq!(r.mins.len(), GROUPS);
        for (g, &best) in r.mins.iter().enumerate() {
            if best < self.best {
                self.best = best;
                self.source = format!(
                    "{} → {best} · seed {} · batch {batch}",
                    start_length(g),
                    r.seed_of_best[g]
                );
            }
            for level in 31..=35 {
                self.hits[g / (GROUPS / 2)][level - 31] += usize::from(best <= level);
            }
        }
        self.copies += r.copies;
        self.kernel_ms += r.kernel_ms;
        self.flips += r.flips;
        self.verify_s += r.verify_s;
        self.score_s += r.score_s;
        self.wall_s += r.wall_s;
    }
}
#[derive(Default, Serialize)]
struct Stats {
    warm_batches: usize,
    train_windows: usize,
    train_hits: usize,
    val_auc: Option<f64>,
    warm_flips: u64,
    warm_ms: f64,
    warm_best: Option<usize>,
    warm_secs: f64,
    fit_secs: f64,
    test_secs: f64,
    batches: usize,
    arms: [Arm; 4],
    publish_s: f64,
}
impl Stats {
    fn row(&self, phase: &str, elapsed: f64) -> Value {
        let (flips, ms) = if self.batches == 0 {
            (self.warm_flips, self.warm_ms)
        } else {
            (
                self.arms.iter().map(|a| a.flips).sum(),
                self.arms.iter().map(|a| a.kernel_ms).sum(),
            )
        };
        let speed = (ms > 0.).then(|| flips as f64 / (1000. * ms));
        let best = self.arms.iter().map(|a| a.best).min().unwrap();
        let mut row = json!({"phase":phase,"elapsed":elapsed,"best":(self.batches>0).then_some(best).or(self.warm_best),"warm_best":self.warm_best,"target":31,"groups":self.batches*GROUPS,
        "train_windows":self.train_windows,"train_hits":self.train_hits,"val_auc":self.val_auc,"speed":speed,"replacements":self.arms[3].copies});
        for (k, a) in self.arms.iter().enumerate() {
            row[format!("best{k}")] = json!((self.batches > 0).then_some(a.best));
            row[format!("source{k}")] = json!(a.source);
            for r in 31..=35 {
                row[format!("p{k}_le{r}")] = json!(a.hits[0][r - 31] + a.hits[1][r - 31]);
                for (n, start) in [36, 35].iter().enumerate() {
                    if r >= *start {
                        continue;
                    }
                    let pct = (self.batches > 0).then(|| {
                        100. * a.hits[n][r - 31] as f64 / (self.batches * GROUPS / 2) as f64
                    });
                    row[format!("p{k}_s{start}_r{r}")] = json!(pct);
                }
            }
        }
        row
    }
}

struct Run {
    id: String,
    dashboard: live::Live,
    stats: Stats,
    started: Instant,
    last: Instant,
}

fn stopped() -> bool {
    Path::new(".a2/stop").exists()
}

impl Run {
    fn send(&mut self, phase: &str, status: &str, force: bool) -> Result<()> {
        if !force && self.last.elapsed().as_secs_f64() < 5. {
            return Ok(());
        }
        self.last = Instant::now();
        let row = self.stats.row(phase, self.started.elapsed().as_secs_f64());
        let doc = json!({"run_id":self.id,"status":status,"row":row,"stats":self.stats,"policies":POLICIES});
        fs::write("summary.tmp", serde_json::to_vec_pretty(&doc)?)?;
        fs::rename("summary.tmp", "summary.json")?;
        println!("{row}");
        self.dashboard.emit(row, status)?;
        self.stats.publish_s += self.last.elapsed().as_secs_f64();
        Ok(())
    }
}

fn fixture(panel: &Panel, session: &str) -> Result<()> {
    let v = live::Live::new("ss4-adaptive-fixture", session)?;
    let mut t = Stats::default();
    v.emit(t.row("Warm-up", 0.), "running")?;
    t.warm_batches = 1;
    t.train_windows = 100;
    t.train_hits = 8;
    t.warm_ms = 5.;
    t.warm_best = Some(37);
    t.warm_flips = 5000000;
    v.emit(t.row("Warm-up", 60.), "running")?;
    t.val_auc = Some(0.61);
    for b in 1..=3 {
        for k in 0..4 {
            let o = Outcomes {
                mins: (0..GROUPS)
                    .map(|g| start_length(g) - (g + k + b) % 4)
                    .collect(),
                seed_of_best: (0..GROUPS)
                    .map(|g| panel.seeds[panel.index(k, b, g * GROUP)])
                    .collect(),
                copies: if k < 2 { 0 } else { GROUPS * 2 * 15 },
                flips: 5000000,
                kernel_ms: 8.,
                ..Default::default()
            };
            t.arms[k].add(&o, b);
        }
        t.batches = b;
        v.emit(
            t.row("Evaluation", 120. + 400. * b as f64),
            if b == 3 { "completed" } else { "running" },
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let session = fs::read_to_string("session-id")?.trim().to_owned();
    let panel = Panel::load()?;
    let fmt = Format::parse("ss4").map_err(anyhow::Error::msg)?;
    ensure!(fmm::walk::Walker::new(&edge_start(fmt), 0).rank() == 40);
    match std::env::args().nth(1).as_deref() {
        Some("--fixture") => return fixture(&panel, &session),
        Some(x) => anyhow::bail!("unknown option {x}"),
        None => (),
    }
    #[cfg(not(feature = "gpu"))]
    anyhow::bail!("CUDA build required");
    #[cfg(feature = "gpu")]
    {
        let id = std::env::var("A2_RUN_ID")?;
        ensure!(std::env::var("A2_SESSION")? == session);
        ensure!(!Path::new("summary.json").try_exists()?);
        let dashboard = live::Live::new(&id, &session)?;
        let mut r = Run {
            id,
            dashboard,
            stats: Stats::default(),
            started: Instant::now(),
            last: Instant::now(),
        };
        let result = r
            .dashboard
            .start(r.stats.row("Awaiting Visualis", 0.))
            .and_then(|_| {
                r.started = Instant::now();
                trial::execute(&mut r, &panel, fmt)
            });
        let (phase, status) = if stopped() {
            ("Stopped", "interrupted")
        } else if result.is_err() {
            ("Failed", "failed")
        } else {
            ("Completed", "completed")
        };
        if let Err(e) = &result {
            eprintln!("Test failed: {e:#}");
        }
        r.send(phase, status, true)?;
        if stopped() {
            std::process::exit(75);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_and_local() {
        let ranks: Vec<_> = (0..WALKS).map(|i| 36 - i % 3).collect();
        let pairs = plan(&ranks, &vec![0.; WALKS], 3);
        assert_eq!(pairs.len(), GROUPS * 2);
        let mut seen = std::collections::BTreeSet::new();
        for (dst, src) in pairs {
            assert_eq!(dst / 8, src / 8);
            assert!(seen.insert(dst) && seen.insert(src));
            assert!(ranks[dst as usize] >= ranks[src as usize]);
        }
        let scored = plan(&[36; 8], &[7., 1., 2., 3., 4., 5., 6., 0.], 5);
        assert_eq!(scored, [(7, 0), (1, 6)]);
    }

    #[test]
    fn copied_success_counted_once() {
        let mut t = Stats::default();
        assert!(t.row("Training", 0.)["p3_s35_r32"].is_null());
        let mut out = Outcomes {
            mins: (0..GROUPS).map(start_length).collect(),
            seed_of_best: vec![7; GROUPS],
            copies: 7680,
            ..Default::default()
        };
        out.mins[0] = 32;
        t.arms[3].add(&out, 1);
        t.batches = 1;
        let row = t.row("Evaluation", 120.);
        assert_eq!(row["p3_le32"], 1);
        assert_eq!(row["p3_le35"], 129);
        assert_eq!(row["p3_s35_r32"], 0.);
        assert_eq!(row["p3_s36_r32"], 100. / 128.);
    }
}
