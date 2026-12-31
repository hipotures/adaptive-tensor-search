//! CUDA always walks an unprojected residual. The CPU selects the orbit
//! and supplies open pivot indices as start hints, never as constraints.
use super::*;
use scheduler::stopping;
use std::sync::{Arc, Mutex};
use tree::{Cell, Problem};
mod guide {
    use super::*;
    include!("../shared/starts.rs");
}
include!("../shared/cuda.rs");

fn atomic(path: &str, data: &[u8]) {
    let v: Value = serde_json::from_slice(data).unwrap();
    save(path, &v);
}

fn guides(all: &[Parent]) -> Vec<guide::Guide> {
    let mut groups = BTreeMap::<String, Vec<usize>>::new();
    let revision = all
        .iter()
        .map(|p| p.stats.resumed + p.stats.reopened)
        .sum::<usize>();
    for p in all {
        if p.queue.is_empty() && p.stats.deferred == 0 && !p.map.contains(&0) {
            continue;
        }
        let (orbit, pivot) = p.name.split_once('-').unwrap();
        groups
            .entry(orbit.into())
            .or_default()
            .push(pivot.parse().unwrap());
    }
    groups
        .into_iter()
        .map(|(code, pivots)| guide::Guide {
            code,
            pivots,
            prefix: Cell::default(),
            revision: revision as u64,
        })
        .collect()
}

#[derive(Default)]
struct State {
    guides: Vec<guide::Guide>,
    latest: Option<Value>,
}

pub struct Worker {
    deadline: Instant,
    state: Arc<Mutex<State>>,
    quit: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    pub fn start(all: &[Parent], start: Instant, deadline: Instant) -> Self {
        let state = Arc::new(Mutex::new(State {
            guides: guides(all),
            latest: None,
        }));
        let live = state.clone();
        let quit = Arc::new(AtomicBool::new(false));
        let flag = quit.clone();
        let fixture = all[0].fixture;
        let handle = std::thread::spawn(move || {
            if Instant::now() >= deadline || stopping() {
                return;
            }
            let mut seen = std::collections::BTreeSet::new();
            let history = "results/starts.jsonl";
            let mut slot = 0u64;
            if Path::new(history).exists() {
                for line in fs::read_to_string(history).unwrap().lines() {
                    let x: Value = serde_json::from_str(line).unwrap();
                    let starts: Vec<Vec<Triple>> =
                        serde_json::from_value(x["starts"].clone()).unwrap();
                    seen.extend(starts);
                    slot += 1;
                }
            }
            let mut best = usize::MAX;
            let mut flips = 0;
            let mut us = 0;
            let mut batches = 0;
            let mut log = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("results/cuda.jsonl")
                .unwrap();
            while Instant::now() < deadline && !stopping() {
                if batches > 0 && flag.load(Ordering::Relaxed) {
                    break;
                }
                let plan = {
                    let guard = live.lock().unwrap();
                    if guard.guides.is_empty() {
                        break;
                    }
                    guard.guides[slot as usize % guard.guides.len()].clone()
                };
                let until = deadline
                    .min(Instant::now() + Duration::from_millis(if fixture { 80 } else { 5000 }));
                let seed = if Path::new("level7.json").exists() {
                    0x7a07_0000_0000_0000
                } else {
                    0x7a00_0000_0000_0000
                } + slot;
                let slice = run_slice(&plan, &mut seen, seed, until, &flag, slot, start, 0);
                if let Some(terms) = &slice.hit {
                    save("results/witness.json", terms);
                    STOP.store(true, Ordering::Relaxed);
                }
                let row = slice.record;
                writeln!(log, "{row}").unwrap();
                // The segment clock syncs both GPU logs together.
                batches += 1;
                flips += row["flips"].as_u64().unwrap();
                us += row["kernel_us"].as_u64().unwrap();
                best = best.min(row["best_total"].as_u64().unwrap() as usize);
                live.lock().unwrap().latest = Some(json!({
                    "orbit":plan.code,"pivots":plan.pivots,"revision":plan.revision,
                    "batches":batches,"flips":flips,"kernel_us":us,"best":best,
                    "current":row["current_min"],"median":row["current_median"],
                    "hit":slice.hit.is_some()
                }));
                if fixture || slice.hit.is_some() {
                    break;
                }
                slot += 1;
            }
        });
        Self {
            deadline,
            state,
            quit,
            handle: Some(handle),
        }
    }
    pub fn refresh(&self, all: &[Parent]) -> Option<Value> {
        if self.handle.as_ref().is_none_or(|h| h.is_finished()) {
            assert!(
                self.state.lock().unwrap().latest.is_some()
                    || Instant::now() >= self.deadline
                    || stopping(),
                "CUDA worker stopped before publishing a batch"
            );
        }
        let mut state = self.state.lock().unwrap();
        let next = guides(all);
        if !next.is_empty() {
            state.guides = next;
        }
        state.latest.clone()
    }
    fn join(&mut self) {
        if let Some(h) = self.handle.take() {
            h.join().expect("CUDA worker failed");
        }
    }
    pub fn finish(mut self) -> Value {
        self.quit.store(true, Ordering::Relaxed);
        self.join();
        self.state
            .lock()
            .unwrap()
            .latest
            .clone()
            .unwrap_or(Value::Null)
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.quit.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn no_batch_is_required_after_the_deadline() {
    let now = Instant::now();
    let p = level7::parent("0123467-221", &mut BTreeMap::new(), true);
    let all = [p];
    let mut worker = Worker::start(&all, now, now);
    // Exercise refresh after the worker has exited without touching CUDA.
    worker.join();
    assert!(worker.refresh(&all).is_none());
    assert_eq!(worker.finish(), Value::Null);
}
