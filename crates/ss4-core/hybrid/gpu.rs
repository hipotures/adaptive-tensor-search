use super::*;
include!("../shared/cuda.rs");
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
};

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
pub struct Window {
    quit: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    rx: mpsc::Receiver<Slice>,
    guides: Arc<std::sync::Mutex<Vec<guide::Guide>>>,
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
