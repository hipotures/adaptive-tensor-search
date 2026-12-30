//! Workers own complete prefixes. The coordinator alone updates the maps,
//! after the checkpoint writer has committed the corresponding record.
use super::*;
use std::sync::{mpsc, Mutex};

#[derive(Default, Serialize)]
pub struct Runtime {
    pub workers: usize,
    pub tasks: Vec<usize>,
    pub saved: usize,
    pub replayed: usize,
    pub gpu: Option<Value>,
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
                if Path::new(&format!("results/{}/prefix-{id:05}.json", p.name)).exists() {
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
        // Bound both memory and the number of uncommitted results at a stop.
        let (send, write) = mpsc::sync_channel::<(usize, usize, Record, bool, u64)>(2 * workers);
        let (ack, done) = mpsc::sync_channel(workers);
        scope.spawn(move || {
            for (worker, j, r, fresh, ns) in write {
                if fresh {
                    let path = format!("results/{}/prefix-{:05}.json", r.name, r.id);
                    sealed(&path, &serde_json::to_value(&r).unwrap());
                }
                ack.send((worker, j, r, fresh, ns)).unwrap();
            }
        });
        for worker in 0..workers {
            let tx = send.clone();
            let queue = &jobs;
            let source = &inputs;
            let leaves = &caches;
            scope.spawn(move || {
                while !stopping() && Instant::now() < deadline {
                    let Some((j, id)) = queue.lock().unwrap().pop_front() else {
                        break;
                    };
                    let tick = Instant::now();
                    let (r, fresh) = source[j].compute(id, front, deadline, &leaves[j]);
                    tx.send((worker, j, r, fresh, tick.elapsed().as_nanos() as u64))
                        .unwrap();
                }
            });
        }
        drop(send);
        for (worker, j, r, fresh, ns) in done {
            all[j].accept(&r, ns);
            rt.tasks[worker] += 1;
            rt.saved += fresh as usize;
            rt.replayed += (!fresh) as usize;
            if last.elapsed() >= Duration::from_millis(300) {
                report(all, rt);
                last = Instant::now();
            }
        }
    });
}
