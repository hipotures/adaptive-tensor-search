use super::*;
use fmm::{
    gpu::{GpuParams, GpuSearch},
    scheme::Scheme,
};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
};

const WALKERS: u32 = 4096;
const STEPS: u64 = 4096;
#[derive(Default, Serialize, Deserialize)]
pub struct Stats {
    pub windows: u64,
    pub wall_ms: u64,
    pub kernel_us: u64,
    pub flips: u64,
    pub plus: u64,
    pub verified: u64,
    pub overlap_ms: u64,
    pub active: String,
    pub batches: u64,
    pub sat: u64,
    pub pivot: u64,
    pub free: u64,
    pub code: String,
    pub rate: u64,
    pub min_total: usize,
}
struct Slice {
    record: Value,
    hit: Option<Vec<Triple>>,
}
pub struct Window {
    quit: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    rx: mpsc::Receiver<Slice>,
    guides: Arc<std::sync::Mutex<Vec<guide::Guide>>>,
}
fn unpack(s: Scheme) -> Vec<Triple> {
    s.terms
        .into_iter()
        .map(|t| t.map(|x| u32::try_from(x).unwrap()))
        .collect()
}
fn verify(p: &Problem, mut terms: Vec<Triple>) {
    terms.extend_from_slice(&p.fixed);
    prior::verify(&terms);
    assert!(nodus::tensor_f2::TensorF2::symmetric(4).verified(&terms));
}
fn run_slice(
    plan: &guide::Guide,
    seen: &mut std::collections::BTreeSet<Vec<Triple>>,
    seed: u64,
    deadline: Instant,
    quit: &AtomicBool,
    slot: u64,
    base: Instant,
    offset: u64,
) -> Slice {
    let code = &plan.code;
    let p = Problem::new(code);
    let (schemes, mut meta) = guide::starts(&p, plan, seed, seen);
    meta["seed"] = json!(seed.to_string());
    let mut file = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open("results/starts.jsonl")
        .unwrap();
    writeln!(file, "{meta}").unwrap();
    let count = |group: &str| {
        meta["groups"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v.as_str() == Some(group))
            .count()
    };
    let start = Instant::now();
    let mut gpu = GpuSearch::new_multi(
        &schemes,
        GpuParams {
            walks: WALKERS,
            wide: 0,
            probes: 8,
            slack: 5,
            target: p.r as u32,
            plus_denom: 256,
            flags: 11,
            ring: 0,
            plateau: 256,
            seed,
        },
    )
    .expect("CUDA F2 residual creation failed");
    let mut kernels = 0;
    let mut us = 0;
    let mut verified = 0;
    let (result, hit) = loop {
        let result = gpu.step(STEPS).expect("CUDA F2 launch failed");
        kernels += 1;
        us += (result.kernel_ms * 1000.).round() as u64;
        if result.best_rank <= p.r {
            // Persist first, even if the CPU is inside a long solver call.
            let terms = unpack(gpu.best_scheme(result.best_walk).unwrap());
            assert_eq!(terms.len(), result.best_rank);
            let full = p.witness(terms);
            let event = json!({"orbit":code,"seed":seed.to_string(),"walk":result.best_walk,
                "launch":kernels,"fixed":p.fixed.len(),"residual":result.best_rank,
                "total":full.len(),"terms":full,"elapsed_ms":offset+base.elapsed().as_millis() as u64});
            atomic(
                "results/gpu-hit.json",
                &serde_json::to_vec_pretty(&event).unwrap(),
            );
            println!(
                "VERIFIED SS4 GPU HIT length={} orbit={} walk={} seed={}",
                full.len(),
                code,
                result.best_walk,
                seed
            );
            verified += 1;
            break (result, Some(full));
        }
        if kernels == 1 {
            // Check current device states, not just the input or best record.
            for s in gpu.all_schemes(false).unwrap().into_iter().take(32) {
                verify(&p, unpack(s));
                verified += 1;
            }
        }
        if Instant::now() >= deadline
            || quit.load(Ordering::Relaxed)
            || Path::new(".a2/stop").exists()
        {
            let best = unpack(gpu.best_scheme(result.best_walk).unwrap());
            assert_eq!(best.len(), result.best_rank);
            verify(&p, best);
            verified += 1;
            break (result, None);
        }
    };
    // Sample current states once per batch. These differ from best-ever ranks.
    let mut ranks: Vec<_> = gpu
        .all_schemes(false)
        .expect("CUDA rank snapshot")
        .into_iter()
        .map(|w| w.terms.len() + p.fixed.len())
        .collect();
    assert_eq!(ranks.len(), WALKERS as usize);
    ranks.sort_unstable();
    let mid = ranks.len() / 2;
    let median = (ranks[mid - 1] + ranks[mid]) as f64 / 2.;
    // FMM counters are cumulative over the lifetime of this handle.
    let c = result.counters;
    let record = json!({"phase":"CUDA residual","orbit":code,"seed":seed.to_string(),"revision":plan.revision,"prefix":plan.prefix.path,"sat_starts":count("sat"),"pivot_starts":count("pivot"),"free_starts":count("free"),"walkers":WALKERS,"steps_per_launch":STEPS,"launches":kernels,
  "current_min":ranks[0],"current_median":median,"current_max":ranks.last(),"fixed":p.fixed.len(),"best_walk":result.best_walk,"slot":slot,"flips":c.flips,"misses":c.misses,"plus":c.plus,"reductions":c.reductions,"verified":verified,"kernel_us":us,
  "start_ms":offset+start.duration_since(base).as_millis() as u64,"end_ms":offset+base.elapsed().as_millis() as u64,
  "wall_ms":start.elapsed().as_millis() as u64,"best_residual":result.best_rank,"best_total":result.best_rank+p.fixed.len()});
    Slice { record, hit }
}
impl Window {
    pub fn start(st: &mut Study, stop: Instant, base: Instant, offset: u64, fixture: bool) -> Self {
        let (tx, rx) = mpsc::channel();
        let quit = Arc::new(AtomicBool::new(false));
        let flag = quit.clone();
        let guides = Arc::new(std::sync::Mutex::new(guide::snapshot(st)));
        let live = guides.clone();
        let mut seen = std::collections::BTreeSet::new();
        let path = Path::new("results/starts.jsonl");
        if path.exists() {
            #[derive(Deserialize)]
            struct Logged {
                starts: Vec<Vec<Triple>>,
            }
            for line in fs::read_to_string(path).unwrap().lines() {
                let logged: Logged = serde_json::from_str(line).expect("start history");
                seen.extend(logged.starts);
            }
        }
        let window = st.gpu.windows;
        st.gpu.windows += 1;
        st.gpu.active = "running".into();

        let handle = thread::spawn(move || {
            let end = stop;
            let mut slot = 0;
            while Instant::now() < end
                && !flag.load(Ordering::Relaxed)
                && !Path::new(".a2/stop").exists()
            {
                let (plan, n) = {
                    let list = live.lock().unwrap();
                    (list[slot as usize % list.len()].clone(), list.len())
                };
                let seed = 0x5f4a_0000_0000_0000 + (window << 24) + slot;
                let deadline = if fixture {
                    Instant::now() + Duration::from_millis(80)
                } else {
                    end.min(Instant::now() + Duration::from_secs(5))
                };
                let slice = run_slice(&plan, &mut seen, seed, deadline, &flag, slot, base, offset);
                let found = slice.hit.is_some();
                if tx.send(slice).is_err() || found {
                    break;
                }
                slot += 1;
                if fixture && slot as usize == n {
                    break;
                }
            }
        });
        Self {
            quit,
            handle: Some(handle),
            rx,
            guides,
        }
    }
    pub fn complete_control(&mut self, st: &mut Study) {
        self.handle.take().unwrap().join().unwrap();
        self.collect(st, true);
        assert_eq!(st.gpu.verified >= 96 || st.witness.is_some(), true);
        assert!(st.gpu.flips > 0 || st.witness.is_some());
    }
    pub fn collect(&mut self, st: &mut Study, finish: bool) -> bool {
        if !finish {
            *self.guides.lock().unwrap() = guide::snapshot(st);
        }
        if finish {
            self.quit.store(true, Ordering::Relaxed)
        }
        let done = finish || self.handle.as_ref().unwrap().is_finished();
        if done {
            if let Some(h) = self.handle.take() {
                h.join().expect("CUDA worker failed");
            }
            st.gpu.active = "idle".into();
        }
        while let Ok(Slice { mut record, hit }) = self.rx.try_recv() {
            let get = |key: &str| record[key].as_u64().unwrap();
            st.gpu.batches += 1;
            st.gpu.sat += get("sat_starts");
            st.gpu.pivot += get("pivot_starts");
            st.gpu.free += get("free_starts");
            st.gpu.code = record["orbit"].as_str().unwrap().into();
            let best = get("best_total") as usize;
            if st.gpu.min_total == 0 || best < st.gpu.min_total {
                st.gpu.min_total = best
            }
            st.gpu.rate = get("flips") / get("kernel_us").max(1);
            st.gpu.flips += get("flips");
            st.gpu.plus += get("plus");
            st.gpu.kernel_us += get("kernel_us");
            st.gpu.wall_ms += get("wall_ms");
            st.gpu.verified += get("verified");
            let (a, b) = (get("start_ms"), get("end_ms"));
            let overlap: u64 = st
                .events
                .iter()
                .filter(|v| matches!(v["phase"].as_str(), Some("SAT" | "Pivot DFS")))
                .map(|v| {
                    let end = v["elapsed_ms"].as_u64().unwrap();
                    let begin = end.saturating_sub(v["duration_ms"].as_u64().unwrap());
                    end.min(b).saturating_sub(begin.max(a))
                })
                .sum();
            let overlap = overlap.min(get("wall_ms"));
            st.gpu.overlap_ms += overlap;
            st.seq += 1;
            record["overlap_ms"] = json!(overlap);
            record["id"] = json!(st.seq);
            println!("CUDA {record}");
            st.events.push(record);
            if let Some(ts) = hit {
                if st.witness.as_ref().is_none_or(|old| ts.len() < old.len()) {
                    st.witness = Some(ts)
                }
            }
        }
        done
    }
}
impl Drop for Window {
    fn drop(&mut self) {
        self.quit.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
