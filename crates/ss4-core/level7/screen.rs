//! One screening pool for the whole sweep. Each round covers the same
//! offset in all active grids, skipping any blocks already on disk.
use super::*;
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use std::sync::{atomic::AtomicUsize, OnceLock};

pub(super) fn pool() -> ThreadPool {
    ThreadPoolBuilder::new()
        .num_threads(threads())
        .thread_name(|i| format!("ss4-screen-{i}"))
        .build()
        .unwrap()
}

// Checkpoint order used to be the concatenated output of 16 strided
// workers. It determines prefix queue order, independently of pool size.
const LEGACY_STRIDE: usize = 16;

fn distribute<T: Send + Sync>(
    pool: &ThreadPool,
    parents: &[usize],
    offset: usize,
    count: usize,
    evaluate: impl Fn(usize, usize) -> T + Sync,
) -> Vec<Vec<T>> {
    if parents.is_empty() {
        return Vec::new();
    }
    let mut slots: Vec<_> = (0..parents.len() * count)
        .map(|_| OnceLock::new())
        .collect();
    let next = AtomicUsize::new(0);
    // The counter only assigns unique tickets. The broadcast joins all
    // workers before any result is consumed or checkpointed.
    pool.broadcast(|_| loop {
        let ticket = next.fetch_add(1, Ordering::Relaxed);
        let Some(slot) = slots.get(ticket) else { break };
        let parent = parents[ticket % parents.len()];
        let id = offset + ticket / parents.len();
        assert!(slot.set(evaluate(parent, id)).is_ok());
    });
    let mut blocks = (0..parents.len())
        .map(|_| Vec::with_capacity(count))
        .collect::<Vec<_>>();
    for lane in 0..LEGACY_STRIDE {
        for local in (lane..count).step_by(LEGACY_STRIDE) {
            for (j, rows) in blocks.iter_mut().enumerate() {
                rows.push(slots[local * parents.len() + j].take().unwrap());
            }
        }
    }
    blocks
}

fn evaluate(p: &Parent, id: usize) -> Value {
    let (t, axis) = p.image(id);
    let r = Row::evaluate(
        id,
        &t,
        18,
        ReductionTree {
            config: ReductionConfig {
                nodes: 16384,
                fail_fast: true,
            },
        },
    );
    let state = if r.cut() {
        1
    } else if let Some(ref terms) = r.model {
        assert!(terms.len() <= 18 && t.verified(terms));
        5
    } else if (3..=9).contains(&t.dims[axis]) {
        7
    } else {
        10
    };
    json!([
        id,
        state,
        r.reason,
        r.nodes,
        fingerprint(&t),
        r.model.as_ref().map(|m| json!([tensor(&t), m]))
    ])
}

pub(super) fn round(
    pool: &ThreadPool,
    active: &mut [Parent],
    offset: usize,
    count: usize,
    clock: &checkpoint::Clock,
    restore_only: bool,
) -> bool {
    let mut complete = true;
    let mut missing = Vec::new();
    let mut blocks = Vec::new();
    for (j, p) in active.iter().enumerate() {
        if offset >= p.map.len() {
            continue;
        }
        assert!(offset + count <= p.map.len());
        let file = format!("results/{}/screen-{offset:05}.json", p.name);
        let spec = json!({"name":p.name,"stages":p.plan.stages(),"offset":offset,"count":count,"nodes":16384});
        let saved = if Path::new(&file).try_exists().unwrap() {
            let data = unseal(&file);
            assert_eq!(spec, data["spec"]);
            Some(data)
        } else if restore_only {
            complete = false;
            continue;
        } else {
            missing.push(j);
            None
        };
        blocks.push((j, file, spec, saved));
    }

    let mut fresh = distribute(pool, &missing, offset, count, |j, id| {
        evaluate(&active[j], id)
    })
    .into_iter();
    for (j, file, spec, saved) in blocks {
        let data = saved.unwrap_or_else(|| {
            let data = json!({"spec":spec,"rows":fresh.next().unwrap()});
            clock.file(&file, checkpoint::encode(&data));
            data
        });
        let p = &mut active[j];
        let rows = data["rows"].as_array().unwrap();
        assert_eq!(rows.len(), count);
        for row in rows {
            let id = row[0].as_u64().unwrap() as usize;
            assert!((offset..offset + count).contains(&id));
            assert_eq!(p.map[id], 0);
            let state = u8::try_from(row[1].as_u64().unwrap()).unwrap();
            p.map[id] = state;
            match state {
                1 => p.before += 1,
                7 => p.queue.push_back(id),
                5 | 10 => (),
                _ => panic!("invalid screen state"),
            }
        }
    }
    assert!(fresh.next().is_none());
    complete
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn every_cell_once_in_original_order_across_rounds_and_holes() {
        for workers in [1, 4, 16] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let ids = || pool.broadcast(|_| thread::current().id());
            let original = ids();
            for (parents, offset, count) in [
                (&[0, 1, 2][..], 0, BLOCK),
                (&[0, 2], BLOCK, BLOCK),
                (&[], 2 * BLOCK, BLOCK),
                (&[1], 8 * BLOCK, BLOCK),
                (&[2], 0, 64),
                (&[1, 2], 17, 7),
                (&[0, 1], 1024, 41),
            ] {
                let seen = (0..3 * count)
                    .map(|_| AtomicBool::new(false))
                    .collect::<Vec<_>>();
                let actual = distribute(&pool, parents, offset, count, |j, id| {
                    assert!(parents.contains(&j) && (offset..offset + count).contains(&id));
                    assert!(!seen[j * count + id - offset].swap(true, Ordering::Relaxed));
                    if id % 17 == 0 {
                        thread::yield_now();
                    }
                    (j, id)
                });
                let expected = parents
                    .iter()
                    .map(|&j| {
                        (0..16)
                            .flat_map(|w| (offset + w..offset + count).step_by(16))
                            .map(|id| (j, id))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected);
                assert_eq!(ids(), original);
            }
        }
    }

    #[test]
    fn mixed_grids_keep_the_same_decisions_and_queue_order() {
        let mut roots = Roots::new();
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let mut active = Vec::new();
        for (name, order) in [
            ("0123456-448", [(0, 1), (1, 1)]),
            ("0123457-1040", [(1, 1), (0, 1)]),
        ] {
            let mut p = parent(name, &mut roots, true);
            p.plan = Mixed::fixed(&compact(name, &mut roots), &order).unwrap();
            active.push(p);
        }
        let offset = BLOCK;
        let count = 64;
        let results = distribute(&pool, &[0, 1], offset, count, |j, id| {
            evaluate(&active[j], id)
        });
        for (p, rows) in active.iter().zip(results) {
            let expected = (0..16)
                .flat_map(|w| (offset + w..offset + count).step_by(16))
                .map(|id| evaluate(p, id))
                .collect::<Vec<_>>();
            assert_eq!(rows, expected);
        }
    }
}
