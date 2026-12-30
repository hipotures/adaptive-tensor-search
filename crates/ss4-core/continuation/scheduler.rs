//! Workers own complete prefixes. The coordinator alone updates the maps,
//! handing each fresh record to the segment clock before advancing.
use super::*;
use std::sync::{mpsc, Mutex};

#[derive(Default, Serialize)]
pub struct Runtime {
    #[serde(skip)]
    pub clock: checkpoint::Clock,
    pub workers: usize,
    pub tasks: Vec<usize>,
    pub saved: usize,
    /// Newly proved prefixes only. Replayed proofs do not save another SAT attempt.
    pub sat_avoided: usize,
    pub replayed: usize,
    pub gpu: Option<Value>,
}

impl Runtime {
    fn account_prefix(&mut self, fresh: bool, r: &Record) {
        self.saved += fresh as usize;
        self.replayed += (!fresh) as usize;
        self.sat_avoided += usize::from(fresh && r.engine == 2 && r.capacity.is_some());
    }
}

fn schedule(
    all: &[Parent],
    select: impl Fn(usize, &Parent, usize) -> bool,
) -> VecDeque<(usize, usize)> {
    let mut prior = VecDeque::new();
    let mut new = VecDeque::new();
    // Import every pre-existing record first, even if a previous stop left
    // holes due to out-of-order completion.
    for i in 0..all.iter().map(|p| p.queue.len()).max().unwrap_or(0) {
        for (j, p) in all.iter().enumerate() {
            if let Some(&id) = p.queue.get(i) {
                if p.has_prefix(id) {
                    prior.push_back((j, id));
                } else if select(j, p, id) {
                    new.push_back((j, id));
                }
            }
        }
    }
    prior.append(&mut new);
    prior
}

pub fn stopping() -> bool {
    STOP.load(Ordering::Relaxed) || Path::new(".a2/stop").exists() || Path::new("STOP").exists()
}

pub fn run(
    all: &mut [Parent],
    front: &[Row],
    start: Instant,
    deadline: Instant,
    rt: &mut Runtime,
    view: &mut display::View,
) {
    #[cfg(feature = "gpu")]
    let gpu = device::Worker::start(all, start, deadline);
    dispatch(all, front, deadline, rt, |all, rt| {
        #[cfg(feature = "gpu")]
        {
            rt.gpu = gpu.refresh(all);
        }
        emit(
            all,
            start,
            "running",
            false,
            view,
            front,
            "Parallel prefixes",
            rt,
        );
    });
    #[cfg(not(feature = "gpu"))]
    let hit = false;
    #[cfg(feature = "gpu")]
    {
        rt.gpu = Some(gpu.finish());
    }
    #[cfg(feature = "gpu")]
    let hit = Path::new("results/gpu-hit.json").exists();
    rt.clock.finish();
    let paused = stopping() && !hit;
    let phase = if hit {
        "Verified GPU witness"
    } else if paused {
        "Paused"
    } else if all.iter().any(|p| !p.queue.is_empty()) {
        "Budget reached"
    } else {
        "Finished"
    };
    emit(
        all,
        start,
        if paused { "interrupted" } else { "completed" },
        true,
        view,
        front,
        phase,
        rt,
    );
    if paused {
        std::process::exit(75)
    }
}

pub fn dispatch(
    all: &mut [Parent],
    front: &[Row],
    deadline: Instant,
    rt: &mut Runtime,
    report: impl FnMut(&[Parent], &mut Runtime),
) {
    dispatch_selected(all, front, deadline, rt, |_, _, _| true, report)
}

/// Keep unselected work in the parent queue. Durable records are always
/// imported, even outside the pilot or in previously held directions.
pub fn dispatch_selected(
    all: &mut [Parent],
    front: &[Row],
    deadline: Instant,
    rt: &mut Runtime,
    select: impl Fn(usize, &Parent, usize) -> bool,
    mut report: impl FnMut(&[Parent], &mut Runtime),
) {
    let jobs = schedule(all, select);
    if jobs.is_empty() {
        return;
    }
    let jobs = Mutex::new(jobs);
    let inputs = all.to_vec();
    let caches: Vec<_> = inputs.iter().map(|_| cache::Leaves::new()).collect();
    let workers = threads().min(jobs.lock().unwrap().len()).max(1);
    rt.workers = rt.workers.max(workers);
    rt.tasks.resize(rt.workers, 0);
    let mut last = Instant::now();
    std::thread::scope(|scope| {
        let (send, done) = mpsc::sync_channel(2 * workers);
        for worker in 0..workers {
            let tx = send.clone();
            let queue = &jobs;
            let source = &inputs;
            let leaves = &caches;
            scope.spawn(move || {
                loop {
                    let Some((j, id)) = queue.lock().unwrap().pop_front() else {
                        break;
                    };
                    // Imported records precede fresh jobs. If the budget
                    // expires while resuming, still account for every
                    // durable prefix in this wave's map and audit totals.
                    if (stopping() || Instant::now() >= deadline) && !source[j].has_prefix(id) {
                        break;
                    }
                    let tick = Instant::now();
                    let (r, fresh) = source[j].compute(id, front, deadline, &leaves[j]);
                    let ns = tick.elapsed().as_nanos() as u64;
                    let bytes = fresh.then(|| compact::encode(&r, source[j].map[id] == 8));
                    tx.send((worker, j, r, bytes, ns)).unwrap();
                }
            });
        }
        drop(send);
        for (worker, j, r, bytes, ns) in done {
            let fresh = bytes.is_some();
            if let Some(raw) = bytes {
                rt.clock.prefix(&r, raw);
            }
            all[j].accept(&r, ns);
            rt.tasks[worker] += 1;
            rt.account_prefix(fresh, &r);
            if last.elapsed() >= Duration::from_millis(300) {
                report(all, rt);
                last = Instant::now();
            }
        }
    });
}

#[test]
fn only_fresh_successful_retries_avoid_sat() {
    let mut rt = Runtime::default();
    let mut r = Record {
        engine: 1,
        name: "test".into(),
        id: 0,
        axis: 0,
        hash: String::new(),
        attempts: vec![],
        capacity: Some(json!({"axis":0})),
        prefix_model: None,
        ms: 0,
    };
    rt.account_prefix(true, &r);
    r.engine = 2;
    r.capacity = None;
    rt.account_prefix(true, &r);
    r.capacity = Some(json!({"pre_sat":0}));
    rt.account_prefix(false, &r);
    assert_eq!(rt.sat_avoided, 0);
    rt.account_prefix(true, &r);
    assert_eq!((rt.saved, rt.replayed, rt.sat_avoided), (3, 1, 1));
}
