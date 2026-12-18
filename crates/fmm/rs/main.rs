//! `fmm` command line.
//!
//!   fmm verify FILE...                      check finite-field, ZT and rational schemes
//!   fmm naive MxNxP [OUT]                   write the standard algorithm
//!   fmm walk  --start FILE|MxNxP [options]  multi-threaded CPU flip-graph search
//!   fmm bench --format MxNxP [options]      flips/s of the CPU walker on the naive scheme
//!   fmm gpu   --start FILE|MxNxP [options]  CUDA warp-per-walk search (feature `gpu`)
//!   fmm lift  [--budget N] [--out DIR] [--hensel] FILE...  ternary sign lift (and with --hensel a
//!             2-adic Hensel lift + rational reconstruction) of F2 schemes, one JSON line each
//!
//! walk/bench options: --threads N (default 4) --seconds S --target R --probes K
//!   --plateau L --slack S --seed X --out DIR (walk/gpu: improvements are written there)
//! gpu options: --walks W (default 4096) --plus-denom N (0 = off) --launch-steps N (steps per
//!   walk per kernel launch, default 200000; --launch-ramp N starts at N steps and grows 1.25x per
//!   launch up to --launch-steps); --plateau 0 disables plateau-triggered plus;
//!   --ring F2|ZT|F3 (naive start in that ring; a start file carries its own field=);
//!   --launches N: stop after N kernel launches (deterministic runs for A/B identity checks);
//!   --save-best: verify and save the final device best into --out, even without a rank drop.
//!   --flags F: bit 0 full settle after every move (default 1), bit 1 group reductions, bit 2
//!   cyclic probe modes (one random mode per step, then d+1, d+2, ...), bit 3 terms in shared
//!   memory instead of registers (all F2 flag combinations and ZT), bit 4 lane shuffle (every
//!   1024 steps one slot is exchanged between lanes l and l^m; rejected with shared memory in
//!   FMM_COMPACT builds). ZT requires bits 0-1 = 1 (full settle, no groups);
//!   --pool-delta D (0 = off): every --pool-every launches, walks whose best rank exceeds the
//!   global best by more than D restart from the best scheme of a random walk at the global best.
//!   A file named STOP in the --out directory ends a gpu run early (summary still printed).
//!   --harvest R (F2 only, needs --out): every --harvest-every launches, the current scheme of every
//!   walk with rank <= R is deduplicated and tested for a ternary lift to Z by --lift-threads CPU
//!   workers (budget --lift-budget); one JSON line per scheme in OUT/lift.jsonl, lifts in OUT/lifted/.
//!   --harvest-drain N: test at most N further queued candidates after the GPU stops (default 32).
//!   --hensel-rank H: schemes of rank <= H that pass the general mod-4 test also get a full Hensel
//!   lift with rational reconstruction (exact rational lifts written as OUT/lifted/*_q.txt).
//!   v18: one gauged factorization serves the mod-4 test and the Hensel lift; --hensel-attempts N
//!   (default 4) Hensel tries per factorization with free targets 0/1, -1, random -1/+1 (2-adic) and
//!   the same count of 3-adic tries for F3 harvests. With --lift-as the harvest cap is the largest
//!   lift-as rank (not --harvest), and the lift scheduler serves the highest non-empty rank on 50%
//!   of picks. `fmm lift-f3 [--attempts N] [--out DIR] FILE...` (v18: --attempts).
//!   --trace FILE: search-history JSONL for visualisation. One "start" line, then after every
//!   launch a "d" line per walk whose best rank dropped (t, launch l, walk w, from, r, nnz of its
//!   best scheme), a "c" line per pool copy (walk w restarted from walk src at rank r) and, for the
//!   first --trace-sample walks (default 32), a "p" line with the rank and nnz of the current
//!   scheme, plus the best scheme itself ("s", rows joined by semicolons) on every drop; "end"
//!   closes the file.

use fmm::scheme::{Format, Ring, Scheme, Term};
use fmm::walk::{WalkParams, WalkStats, Walker};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

mod octlift;
mod octlm;
mod orbit;
mod structcheck;

/// Background ternary-lift testing of harvested F2 schemes. Lower ranks are tested first; each rank
/// holds at most `PER_RANK` queued schemes (the rest are counted as skipped and may be offered again).
#[cfg(feature = "gpu")]
struct Harvester {
    shared: Arc<(Mutex<HarvestQueue>, std::sync::Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
    stats: Arc<Mutex<[u64; 7]>>, // submitted, skipped, tested, general_mod4, ternary_mod4, lifted, dropped
    tested_by_rank: Arc<Mutex<std::collections::BTreeMap<usize, [u64; 4]>>>, // tested, gen4, tern4, lifted
}

#[derive(Default)]
#[cfg(feature = "gpu")]
struct HarvestQueue {
    /// Per-rank FIFO queues enabling anti-starvation scheduling across rank buckets.
    buckets: std::collections::BTreeMap<usize, std::collections::VecDeque<u64>>,
    items: std::collections::HashMap<u64, (Scheme, f64)>,
    seq: u64,
    pop_tick: u64,
    rr_cursor: usize,
    closed: bool,
    /// After close, queued schemes of rank <= keep_rank are still tested (bounded by drain_left).
    keep_rank: usize,
    drain_left: usize,
}

#[cfg(feature = "gpu")]
impl Harvester {
    const PER_RANK: usize = 4000;

    #[allow(clippy::too_many_arguments)]
    fn new(
        dir: std::path::PathBuf,
        threads: usize,
        budget: u64,
        hensel_rank: usize,
        hensel_attempts: u32,
        quad_max: usize,
        max_mod4_files: usize,
        max_lifted_files: usize,
        ternary_only: bool,
        lift_targets: Vec<(Format, usize)>,
    ) -> Self {
        std::fs::create_dir_all(dir.join("lifted")).unwrap_or_else(|e| die(e.to_string()));
        std::fs::create_dir_all(dir.join("mod4")).unwrap_or_else(|e| die(e.to_string()));
        let log = Arc::new(Mutex::new(
            std::fs::OpenOptions::new().create(true).append(true).open(dir.join("lift.jsonl")).unwrap_or_else(|e| die(e.to_string())),
        ));
        let shared = Arc::new((Mutex::new(HarvestQueue::default()), std::sync::Condvar::new()));
        let stats = Arc::new(Mutex::new([0u64; 7]));
        let tested_by_rank = Arc::new(Mutex::new(std::collections::BTreeMap::<usize, [u64; 4]>::new()));
        // Per-(format, rank) quadratic step-2 rescue tracker: (tried, lifted).
        let quad_state = Arc::new(Mutex::new(std::collections::HashMap::<(Format, usize), (usize, usize)>::new()));
        // Per-(format, rank) disk-write budget to prevent inode exhaustion: (mod4_written, lifted_written, best_den, best_nnz).
        let write_state = Arc::new(Mutex::new(std::collections::HashMap::<(Format, usize), (usize, usize, u64, u32)>::new()));
        let targets = Arc::new(lift_targets);
        let workers = (0..threads)
            .map(|_| {
                let (shared, log, dir, stats, by_rank, quad_state, write_state, targets) = (
                    shared.clone(),
                    log.clone(),
                    dir.clone(),
                    stats.clone(),
                    tested_by_rank.clone(),
                    quad_state.clone(),
                    write_state.clone(),
                    targets.clone(),
                );
                let write_state_m = write_state.clone();
                let allow_mod4 = move |fmt: Format, rank: usize| -> bool {
                    if max_mod4_files == 0 {
                        return true;
                    }
                    let mut ws = write_state_m.lock().unwrap();
                    let e = ws.entry((fmt, rank)).or_insert((0, 0, u64::MAX, u32::MAX));
                    if e.0 < max_mod4_files {
                        e.0 += 1;
                        true
                    } else {
                        false
                    }
                };
                let write_state_l = write_state.clone();
                let allow_lifted = move |fmt: Format, rank: usize, den: u64, nnz: u32| -> bool {
                    let mut ws = write_state_l.lock().unwrap();
                    let e = ws.entry((fmt, rank)).or_insert((0, 0, u64::MAX, u32::MAX));
                    let strict = den < e.2 || nnz < e.3;
                    if den < e.2 { e.2 = den; }
                    if nnz < e.3 { e.3 = nnz; }
                    if max_lifted_files == 0 || strict || (e.1 < max_lifted_files && (e.1 < 200 || nnz <= e.3.saturating_add(24))) {
                        e.1 += 1;
                        true
                    } else {
                        false
                    }
                };
                std::thread::spawn(move || {
                    loop {
                        let (s, t) = {
                            let (m, cv) = &*shared;
                            let mut q = m.lock().unwrap();
                            loop {
                                let lowest_rank = q.buckets.keys().next().copied();
                                if q.closed {
                                    let have_best = by_rank.lock().unwrap().range(..=q.keep_rank).map(|(_, e)| e[3]).sum::<u64>();
                                    if lowest_rank.is_none_or(|r| r > q.keep_rank) || q.drain_left == 0 || have_best >= 5 {
                                        return;
                                    }
                                }
                                if let Some(min_r) = lowest_rank {
                                    // Anti-starvation scheduler (v18):
                                    // - When draining on close, test the lowest rank (keep_rank semantics).
                                    // - On even ticks (50%), test the highest non-empty bucket: with --lift-as R-1 this is the
                                    //   R-1 frontier, which unliftable deep R-2..R-13 piles used to starve.
                                    // - On odd ticks (50%), round-robin across non-empty rank buckets, prioritizing
                                    //   buckets with empirical mod-4 passes (or still untested) so an unliftable
                                    //   bottom-rank F2 pile cannot starve liftable frontier ranks.
                                    let chosen_rank = if q.closed || q.buckets.len() == 1 {
                                        min_r
                                    } else if (q.pop_tick & 1) == 0 {
                                        *q.buckets.keys().next_back().unwrap()
                                    } else {
                                        let ranks: Vec<usize> = q.buckets.keys().copied().collect();
                                        let br = by_rank.lock().unwrap();
                                        let hot: Vec<usize> = ranks
                                            .iter()
                                            .copied()
                                            .filter(|r| match br.get(r) {
                                                None => true,
                                                Some(e) => e[0] < 16 || e[1] > 0 || e[2] > 0,
                                            })
                                            .collect();
                                        drop(br);
                                        let pool = if !hot.is_empty() { &hot } else { &ranks };
                                        let idx = q.rr_cursor % pool.len();
                                        q.rr_cursor = q.rr_cursor.wrapping_add(1);
                                        pool[idx]
                                    };
                                    q.pop_tick = q.pop_tick.wrapping_add(1);
                                    let id = {
                                        let dq = q.buckets.get_mut(&chosen_rank).unwrap();
                                        let id = dq.pop_front().unwrap();
                                        if dq.is_empty() {
                                            q.buckets.remove(&chosen_rank);
                                        }
                                        id
                                    };
                                    if q.closed { q.drain_left = q.drain_left.saturating_sub(1); }
                                    break q.items.remove(&id).unwrap();
                                }
                                q = cv.wait(q).unwrap();
                            }
                        };
                        let t1 = Instant::now();
                        let fp = s.fingerprint();
                        let name = format!("{}_r{}_{fp:016x}", s.fmt, s.rank());
                        if matches!(s.ring, Ring::F3 | Ring::F5) {
                            let r = fmm::f3lift::f3_support_lift_attempts(&s, hensel_attempts);
                            let any_mod9 = r.supp_mod9 || r.full_mod9;
                            if any_mod9 && allow_mod4(s.fmt, s.rank()) {
                                std::fs::write(dir.join("mod4").join(format!("{name}.scheme.txt")), s.to_text(&name, "fmm gpu f3 harvest"))
                                    .unwrap_or_else(|e| die(e.to_string()));
                            }
                            if let Some(q) = &r.rational {
                                let q_nnz = q.iter().map(|t| t[0].iter().chain(&t[1]).chain(&t[2]).filter(|&&(p, _)| p != 0).count()).sum::<usize>() as u32;
                                if allow_lifted(s.fmt, s.rank(), r.max_den.unsigned_abs(), q_nnz) {
                                    let kind = if r.exact_zt { "EXACT ZT" } else if r.full_mod9 && !r.supp_mod9 { "EXACT Q (FULL-JAC)" } else { "EXACT Q" };
                                    eprintln!("[{t:9.3}s] {kind} LIFT ({}): {name} max_den={}", s.ring.name(), r.max_den);
                                    std::fs::write(
                                        dir.join("lifted").join(format!("{name}_q.txt")),
                                        fmm::f3lift::format_rational_scheme(&s, q, &format!("{name}_q")),
                                    )
                                    .unwrap_or_else(|e| die(e.to_string()));
                                }
                            }
                            let obs_i64 = if r.step2_obs == usize::MAX { -1 } else { r.step2_obs as i64 };
                            let line = format!(
                                "{{\"t\":{t:.3},\"fingerprint\":\"{fp:016x}\",\"ring\":\"{}\",\"rank\":{},\"supp_mod9\":{},\"full_mod9\":{},\"lifted_steps\":{},\"step2_obs\":{obs_i64},\"exact_zt\":{},\"lifted\":{},\"max_den\":{},\"lift_ms\":{:.1}}}\n",
                                s.ring.name(), s.rank(), r.supp_mod9, r.full_mod9, r.lifted_steps, r.exact_zt, r.rational.is_some(), r.max_den,
                                t1.elapsed().as_secs_f64() * 1e3
                            );
                            {
                                use std::io::Write;
                                log.lock().unwrap().write_all(line.as_bytes()).unwrap_or_else(|e| die(e.to_string()));
                            }
                            let mut st = stats.lock().unwrap();
                            st[2] += 1;
                            st[3] += any_mod9 as u64;
                            st[4] += r.exact_zt as u64;
                            st[5] += r.rational.is_some() as u64;
                            let mut br = by_rank.lock().unwrap();
                            let e = br.entry(s.rank()).or_insert([0u64; 4]);
                            e[0] += 1;
                            e[1] += any_mod9 as u64;
                            e[2] += r.exact_zt as u64;
                            e[3] += r.rational.is_some() as u64;
                            continue;
                        }
                        for &(tgt_fmt, max_r) in targets.iter() {
                            if s.rank() > max_r {
                                continue;
                            }
                            let t_tgt = Instant::now();
                            let mut s2 = s.clone();
                            s2.fmt = tgt_fmt;
                            let name2 = format!("{tgt_fmt}_r{}_{fp:016x}", s2.rank());
                            let (gen4, r, hj, obs_i64) = if ternary_only {
                                let r = fmm::lift::ternary_lift(&s2, budget, fp);
                                let (hj, obs_i64) = if r.mod4_consistent && r.lifted.is_none() && s2.rank() <= hensel_rank {
                                    let out = fmm::lift::hensel_support_rational(&s2, hensel_attempts, fp);
                                    let obs = match &out {
                                        fmm::lift::HenselOutcome::Stuck { obs, .. } => *obs as i64,
                                        _ => 0,
                                    };
                                    let lift_dir = match &out {
                                        fmm::lift::HenselOutcome::Lifted { den, terms } => {
                                            let nnz = terms.iter().map(|t| t[0].iter().chain(&t[1]).chain(&t[2]).filter(|&&(p, _)| p != 0).count()).sum::<usize>() as u32;
                                            allow_lifted(tgt_fmt, s2.rank(), *den, nnz).then(|| dir.join("lifted"))
                                        }
                                        _ => None,
                                    };
                                    let h = hensel_outcome_json(&s2, out, lift_dir.as_deref(), &name2);
                                    if h.starts_with("\"lifted") && lift_dir.is_some() {
                                        eprintln!("[{t:9.3}s] RATIONAL LIFT (support): {name2} {h}");
                                    }
                                    (h, obs)
                                } else {
                                    ("null".into(), -1)
                                };
                                (r.mod4_consistent, r, hj, obs_i64)
                            } else {
                                // v18: the fast early-exit general mod-4 test (2R-gauged) filters first: almost all
                                // harvested schemes fail it, and a full factorization per failure halved the lift
                                // throughput in the smoke test (4.4k vs 10k tests / 60 s). Passing schemes of rank <=
                                // hensel_rank get one gauged factorization with `hensel_attempts` Hensel lifts.
                                let gen4_fast = fmm::lift::general_mod4(&s2);
                                let (gen4, full) = if gen4_fast && s2.rank() <= hensel_rank {
                                    let (g, h) = fmm::lift::general_mod4_and_hensel(&s2, hensel_attempts, fp);
                                    (g, Some(h))
                                } else {
                                    (gen4_fast, None)
                                };
                                // A ternary lift is a special 2-adic lift (d = sign bits on the support, 0
                                // elsewhere), so failing the general mod-4 test rules it out as well.
                                let r = if gen4 { fmm::lift::ternary_lift(&s2, budget, fp) } else { fmm::lift::LiftReport::default() };
                                let (hj, obs_i64) = match full {
                                    Some(h) if gen4 => {
                                        // The support-preserving lift (small denominators) is only tried when the
                                        // support mod-4 test passed; otherwise the full-Jacobian outcome stands.
                                        let h = if !matches!(h, fmm::lift::HenselOutcome::Lifted { .. }) && r.mod4_consistent {
                                            match fmm::lift::hensel_support_rational(&s2, hensel_attempts, fp) {
                                                ok @ fmm::lift::HenselOutcome::Lifted { .. } => ok,
                                                _ => h,
                                            }
                                        } else {
                                            h
                                        };
                                        // v21: automatic 2nd-order quadratic Newton rescue on stuck_step_2
                                        // (bounded per (tgt_fmt, rank) by quad_max and stops once >= 2 lifts exist at that rank).
                                        let mut quad_rescued = false;
                                        let h = if quad_max > 0 && matches!(h, fmm::lift::HenselOutcome::Stuck { step: 2, obs } if obs > 0) {
                                            let do_quad = {
                                                let mut qs = quad_state.lock().unwrap();
                                                let e = qs.entry((tgt_fmt, s2.rank())).or_insert((0, 0));
                                                if e.0 < quad_max && e.1 < 2 {
                                                    e.0 += 1;
                                                    true
                                                } else {
                                                    false
                                                }
                                            };
                                            if do_quad {
                                                let (qh, _) = fmm::lift::hensel_quad_lift(&s2, false, 2048, 32, 2, fp);
                                                if matches!(qh, fmm::lift::HenselOutcome::Lifted { .. }) {
                                                    quad_rescued = true;
                                                    let mut qs = quad_state.lock().unwrap();
                                                    qs.entry((tgt_fmt, s2.rank())).or_insert((0, 0)).1 += 1;
                                                    qh
                                                } else {
                                                    h
                                                }
                                            } else {
                                                h
                                            }
                                        } else {
                                            h
                                        };
                                        let obs = match &h {
                                            fmm::lift::HenselOutcome::Stuck { obs, .. } => *obs as i64,
                                            _ => 0,
                                        };
                                        let lift_dir = match &h {
                                            fmm::lift::HenselOutcome::Lifted { den, terms } => {
                                                let nnz = terms.iter().map(|t| t[0].iter().chain(&t[1]).chain(&t[2]).filter(|&&(p, _)| p != 0).count()).sum::<usize>() as u32;
                                                allow_lifted(tgt_fmt, s2.rank(), *den, nnz).then(|| dir.join("lifted"))
                                            }
                                            _ => None,
                                        };
                                        let h = hensel_outcome_json(&s2, h, lift_dir.as_deref(), &name2);
                                        if h.starts_with("\"lifted") && lift_dir.is_some() {
                                            let tag = if quad_rescued { " (quad)" } else { "" };
                                            eprintln!("[{t:9.3}s] RATIONAL LIFT{tag}: {name2} {h}");
                                        }
                                        (h, obs)
                                    }
                                    _ => ("null".into(), -1),
                                };
                                (gen4, r, hj, obs_i64)
                            };
                            if (r.mod4_consistent || gen4) && allow_mod4(tgt_fmt, s2.rank()) {
                                std::fs::write(dir.join("mod4").join(format!("{name2}.scheme.txt")), s2.to_text(&name2, "fmm gpu harvest"))
                                    .unwrap_or_else(|e| die(e.to_string()));
                            }
                            if let Some(z) = &r.lifted {
                                if allow_lifted(tgt_fmt, s2.rank(), 1, scheme_nnz(z)) {
                                    eprintln!("[{t:9.3}s] LIFT: {name2} has a ternary lift over Z");
                                    std::fs::write(dir.join("lifted").join(format!("{name2}_zt.scheme.txt")), z.to_text(&format!("{name2}_zt"), "fmm gpu harvest + lift"))
                                        .unwrap_or_else(|e| die(e.to_string()));
                                }
                            }
                            let line = format!(
                                "{{\"t\":{t:.3},\"format\":\"{tgt_fmt}\",\"fingerprint\":\"{fp:016x}\",\"rank\":{},\"general_mod4\":{gen4},\"hensel\":{hj},\"obs\":{obs_i64},\"ternary_mod4\":{},\"vars\":{},\"dim\":{},\"hard_positions\":{},\"best_violations\":{},\"exhaustive\":{},\"lifted\":{},\"lift_ms\":{:.1}}}\n",
                                s2.rank(), r.mod4_consistent, r.vars, r.dim, r.hard_positions,
                                if r.mod4_consistent { r.best_violations as i64 } else { -1 }, r.exhaustive, r.lifted.is_some(),
                                t_tgt.elapsed().as_secs_f64() * 1e3
                            );
                            {
                                use std::io::Write;
                                log.lock().unwrap().write_all(line.as_bytes()).unwrap_or_else(|e| die(e.to_string()));
                            }
                            let mut st = stats.lock().unwrap();
                            st[2] += 1;
                            st[3] += gen4 as u64;
                            st[4] += r.mod4_consistent as u64;
                            st[5] += r.lifted.is_some() as u64;
                            let mut br = by_rank.lock().unwrap();
                            let e = br.entry(s2.rank()).or_insert([0u64; 4]);
                            e[0] += 1;
                            e[1] += gen4 as u64;
                            e[2] += r.mod4_consistent as u64;
                            e[3] += r.lifted.is_some() as u64;
                        }
                    }
                })
            })
            .collect();
        Harvester { shared, workers, stats, tested_by_rank }
    }

    /// Queue a scheme; returns false if its rank's queue is full (the caller may offer it again later).
    fn submit(&self, s: Scheme, t: f64) -> bool {
        let rank = s.rank();
        let (m, cv) = &*self.shared;
        let mut q = m.lock().unwrap();
        let cur_len = q.buckets.get(&rank).map_or(0, |dq| dq.len());
        if cur_len >= Self::PER_RANK {
            drop(q);
            self.stats.lock().unwrap()[1] += 1;
            return false;
        }
        q.seq += 1;
        let id = q.seq;
        q.items.insert(id, (s, t));
        q.buckets.entry(rank).or_default().push_back(id);
        drop(q);
        cv.notify_one();
        self.stats.lock().unwrap()[0] += 1;
        true
    }

    /// Stops: queued schemes of rank <= `keep_rank` are still tested, the rest are dropped (counted).
    fn finish(mut self, keep_rank: usize, drain: usize) -> String {
        {
            let (m, cv) = &*self.shared;
            let mut q = m.lock().unwrap();
            q.closed = true;
            q.keep_rank = keep_rank;
            q.drain_left = drain;
            cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        self.stats.lock().unwrap()[6] = self.shared.0.lock().unwrap().items.len() as u64;
        let st = *self.stats.lock().unwrap();
        let by_rank: Vec<String> = self
            .tested_by_rank
            .lock()
            .unwrap()
            .iter()
            .map(|(r, e)| format!("\"{r}\":{{\"tested\":{},\"general_mod4\":{},\"ternary_mod4\":{},\"lifted\":{}}}", e[0], e[1], e[2], e[3]))
            .collect();
        format!(
            ",\"harvest_unique\":{},\"harvest_skipped\":{},\"harvest_dropped_at_stop\":{},\"lift_tested\":{},\"general_mod4_pass\":{},\"ternary_mod4_pass\":{},\"lifted\":{},\"lift_by_rank\":{{{}}}",
            st[0], st[1], st[6], st[2], st[3], st[4], st[5], by_rank.join(",")
        )
    }
}

/// Hensel outcome as a JSON value; a rational lift is also written to `dir/name_q.txt` if given.
fn hensel_json(s: &Scheme, dir: Option<&std::path::Path>, name: &str, support_only: bool, attempts: u32) -> String {
    use fmm::lift::HenselOutcome::*;
    let out = if support_only {
        fmm::lift::hensel_support_rational(s, attempts, s.fingerprint())
    } else {
        match fmm::lift::hensel_support_rational(s, attempts, s.fingerprint()) {
            ok @ Lifted { .. } => ok,
            _ => fmm::lift::hensel_rational(s, attempts, s.fingerprint()),
        }
    };
    hensel_outcome_json(s, out, dir, name)
}

/// JSON label for a Hensel outcome; an exact lift is also written as DIR/NAME_q.txt.
fn hensel_outcome_json(s: &Scheme, out: fmm::lift::HenselOutcome, dir: Option<&std::path::Path>, name: &str) -> String {
    use fmm::lift::HenselOutcome::*;
    match out {
        Stuck { step, .. } => format!("\"stuck_step_{step}\""),
        NoReconstruction => "\"no_reconstruction\"".into(),
        NotExact => "\"not_exact\"".into(),
        Lifted { den, terms } => {
            if let Some(d) = dir {
                let mut txt = format!("# name={name}_q\n# rank={}\n# field=Q (exact rational lift of an F2 scheme, coefficients p/q per entry, row-major A, B, C)\nshape={}\n", s.rank(), s.fmt);
                for (t, term) in terms.iter().enumerate() {
                    let f = |v: &Vec<(i64, u64)>| v.iter().map(|&(p, q)| if q == 1 { p.to_string() } else { format!("{p}/{q}") }).collect::<Vec<_>>().join(",");
                    txt.push_str(&format!("{t}: {} | {} | {}\n", f(&term[0]), f(&term[1]), f(&term[2])));
                }
                std::fs::write(d.join(format!("{name}_q.txt")), txt).unwrap_or_else(|e| die(e.to_string()));
            }
            format!("\"lifted_den_{den}\"")
        }
    }
}

fn die(msg: impl AsRef<str>) -> ! {
    eprintln!("error: {}", msg.as_ref());
    std::process::exit(2)
}

struct Opts {
    threads: usize,
    seconds: f64,
    target: usize,
    params: WalkParams,
    seed: u64,
    out: Option<std::path::PathBuf>,
    start: Option<String>,
    format: Option<Format>,
    chunk: u64,
    walks: u32,
    plus_denom: u32,
    launch_steps: u64,
    launch_ramp: u64,
    max_launches: u64,
    flags: u32,
    pool_delta: usize,
    pool_every: u64,
    islands: usize,
    ring: Ring,
    harvest: usize,
    harvest_min: usize,
    harvest_every: u64,
    #[cfg(feature = "gpu")]
    harvest_drain: usize,
    lift_threads: usize,
    lift_budget: u64,
    hensel_rank: usize,
    hensel_attempts: u32,
    quad_max: usize,
    max_mod4_files: usize,
    max_lifted_files: usize,
    ternary_only: bool,
    lift_as: Vec<(Format, Option<usize>)>,
    trace: Option<std::path::PathBuf>,
    trace_sample: usize,
    #[cfg(feature = "gpu")]
    save_best: bool,
}

fn parse_opts(args: &[String]) -> Opts {
    let mut o = Opts {
        threads: 4,
        seconds: 10.0,
        target: 0,
        params: WalkParams::default(),
        seed: 1,
        out: None,
        start: None,
        format: None,
        chunk: 20_000,
        walks: 4096,
        plus_denom: 0,
        launch_steps: 200_000,
        launch_ramp: 0,
        max_launches: 0,
        flags: 1,
        pool_delta: 0,
        pool_every: 1,
        islands: 1,
        ring: Ring::F2,
        harvest: 0,
        harvest_min: 0,
        harvest_every: 1,
        #[cfg(feature = "gpu")]
        harvest_drain: 32,
        lift_threads: 4,
        lift_budget: 1 << 20,
        hensel_rank: 0,
        hensel_attempts: 4,
        quad_max: 8,
        max_mod4_files: 500,
        max_lifted_files: 2000,
        ternary_only: false,
        lift_as: Vec::new(),
        trace: None,
        trace_sample: 32,
        #[cfg(feature = "gpu")]
        save_best: false,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| die(format!("{a} needs a value"))).clone();
        let num = |s: String| -> u64 {
            let s = s.replace('_', "");
            if let Some(h) = s.strip_prefix("0x") { u64::from_str_radix(h, 16) } else { s.parse() }
                .unwrap_or_else(|e| die(format!("{a}: {e}")))
        };
        match a.as_str() {
            "--threads" => o.threads = num(val()) as usize,
            "--seconds" => o.seconds = val().parse().unwrap_or_else(|e| die(format!("--seconds: {e}"))),
            "--target" => o.target = num(val()) as usize,
            "--probes" => o.params.probes = num(val()) as u32,
            "--plateau" => o.params.plateau = num(val()),
            "--slack" => o.params.slack = num(val()) as usize,
            "--seed" => o.seed = num(val()),
            "--chunk" => o.chunk = num(val()),
            "--walks" => o.walks = num(val()) as u32,
            "--plus-denom" => o.plus_denom = num(val()) as u32,
            "--launch-steps" => o.launch_steps = num(val()),
            "--launch-ramp" => o.launch_ramp = num(val()),
            "--launches" => o.max_launches = num(val()),
            "--flags" => o.flags = num(val()) as u32,
            "--pool-delta" => o.pool_delta = num(val()) as usize,
            "--pool-every" => o.pool_every = num(val()),
            "--islands" => o.islands = num(val()).max(1) as usize,
            "--harvest" => o.harvest = num(val()) as usize,
            "--harvest-min" => o.harvest_min = num(val()) as usize,
            "--harvest-every" => o.harvest_every = num(val()).max(1),
            #[cfg(feature = "gpu")]
            "--harvest-drain" => o.harvest_drain = num(val()) as usize,
            "--lift-threads" => o.lift_threads = num(val()).max(1) as usize,
            "--lift-budget" => o.lift_budget = num(val()),
            "--hensel-rank" => o.hensel_rank = num(val()) as usize,
            "--hensel-attempts" => o.hensel_attempts = num(val()).max(1) as u32,
            "--quad-max" => o.quad_max = num(val()) as usize,
            "--max-mod4-files" => o.max_mod4_files = num(val()) as usize,
            "--max-lifted-files" => o.max_lifted_files = num(val()) as usize,
            "--ternary-only" => o.ternary_only = true,
            "--lift-as" => {
                o.lift_as = val()
                    .split(',')
                    .filter(|p| !p.is_empty())
                    .map(|p| {
                        if let Some((fs, rs)) = p.split_once(':') {
                            let fmt = Format::parse(fs).unwrap_or_else(|e| die(format!("--lift-as {fs}: {e}")));
                            let max_r = rs.parse::<usize>().unwrap_or_else(|e| die(format!("--lift-as {p}: {e}")));
                            (fmt, Some(max_r))
                        } else {
                            (Format::parse(p).unwrap_or_else(|e| die(format!("--lift-as {p}: {e}"))), None)
                        }
                    })
                    .collect();
            }
            "--ring" => o.ring = Ring::parse(&val()).unwrap_or_else(|e| die(e)),
            "--out" => o.out = Some(val().into()),
            "--trace" => o.trace = Some(val().into()),
            "--trace-sample" => o.trace_sample = num(val()) as usize,
            #[cfg(feature = "gpu")]
            "--save-best" => o.save_best = true,
            "--start" => o.start = Some(val()),
            "--format" => o.format = Some(Format::parse(&val()).unwrap_or_else(|e| die(e))),
            _ => die(format!("unknown option {a}")),
        }
    }
    o
}

#[cfg(feature = "gpu")]
fn load_starts(spec: &str, ring: Ring) -> Vec<Scheme> {
    let p = std::path::Path::new(spec);
    if p.is_dir() {
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(p)
            .unwrap_or_else(|e| die(format!("{spec}: {e}")))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "txt"))
            .collect();
        files.sort();
        if files.is_empty() {
            die(format!("{spec}: no .txt scheme files found in directory"));
        }
        return files.iter().map(|f| load_start(&f.to_string_lossy(), ring)).collect();
    }
    if spec.contains(',') && !p.exists() {
        return spec.split(',').filter(|s| !s.is_empty()).map(|s| load_start(s, ring)).collect();
    }
    vec![load_start(spec, ring)]
}

fn load_start(spec: &str, ring: Ring) -> Scheme {
    if let Ok(f) = Format::parse(spec) {
        return Scheme::naive_in(f, ring);
    }
    let text = std::fs::read_to_string(spec).unwrap_or_else(|e| die(format!("{spec}: {e}")));
    let s = Scheme::parse(&text).unwrap_or_else(|e| die(format!("{spec}: {e}")));
    s.verify().unwrap_or_else(|e| die(format!("{spec}: start scheme invalid: {e}")));
    s
}

/// Shared search: `threads` independent walkers from `start`, until `seconds` or `target`.
fn search(start: &Scheme, o: &Opts, record: bool) -> (usize, WalkStats, f64) {
    let fmt = start.fmt;
    let global_best = Arc::new(AtomicUsize::new(start.rank()));
    let best_scheme: Arc<Mutex<Vec<Term>>> = Arc::new(Mutex::new(start.terms.clone()));
    let stop = Arc::new(AtomicBool::new(false));
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for th in 0..o.threads {
        let (start, gb, bs, stop) = (start.clone(), global_best.clone(), best_scheme.clone(), stop.clone());
        let (params, target, chunk, seconds) = (o.params, o.target, o.chunk, o.seconds);
        let seed = o.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (th as u64 + 1);
        let out = o.out.clone();
        handles.push(std::thread::spawn(move || {
            let mut w = Walker::new(&start, seed);
            let mut best = w.terms.clone();
            while !stop.load(Ordering::Relaxed) {
                w.run(chunk, &params, &mut best, target, |terms| {
                    if !record {
                        return;
                    }
                    let r = terms.len();
                    if gb.fetch_min(r, Ordering::AcqRel) > r {
                        let s = Scheme { fmt, ring: start.ring, terms: terms.to_vec(), neg: Vec::new(), two: Vec::new() };
                        if let Err(e) = s.verify() {
                            eprintln!("BUG: walker produced invalid scheme: {e}");
                            std::process::exit(3);
                        }
                        let el = t0.elapsed().as_secs_f64();
                        eprintln!("[{el:9.3}s] thread {th}: rank {r}");
                        *bs.lock().unwrap() = terms.to_vec();
                        if let Some(dir) = &out {
                            let name = format!("{fmt}_r{r}_{:016x}", s.fingerprint());
                            let src = format!("fmm walk seed={seed:#x} thread={th} t={el:.3}s");
                            let _ = std::fs::write(dir.join(format!("{name}.scheme.txt")), s.to_text(&name, &src));
                        }
                    }
                });
                if w.rank() <= target || best.len() <= target {
                    stop.store(true, Ordering::Relaxed);
                }
                if t0.elapsed().as_secs_f64() >= seconds {
                    stop.store(true, Ordering::Relaxed);
                }
            }
            w.stats
        }));
    }
    let mut total = WalkStats::default();
    for h in handles {
        let s = h.join().unwrap();
        total.flips += s.flips;
        total.probe_misses += s.probe_misses;
        total.reductions += s.reductions;
        total.plus += s.plus;
        total.resets += s.resets;
    }
    (global_best.load(Ordering::Acquire), total, t0.elapsed().as_secs_f64())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    match cmd {
        "verify-struct" => std::process::exit(structcheck::main(&args[2..])),
        "to-f3" => std::process::exit(structcheck::to_f3_main(&args[2..])),
        "block6" => std::process::exit(structcheck::block6_main(&args[2..])),
        "block6-s40" => std::process::exit(structcheck::block6_s40_main(&args[2..])),
        "block8" => std::process::exit(structcheck::block8_main(&args[2..])),
        "block8-wide" => std::process::exit(structcheck::block8_wide_main(&args[2..])),
        "st-tower" => std::process::exit(structcheck::st_tower_main(&args[2..])),
        "ss-tower" => std::process::exit(structcheck::ss_tower_main(&args[2..])),
        "assemble" => std::process::exit(structcheck::assemble_main(&args[2..])),
        "block-rev" => std::process::exit(structcheck::block_rev_main(&args[2..])),
        "block-rev-scan" => std::process::exit(structcheck::block_rev_scan_main(&args[2..])),
        "tile-cols" => std::process::exit(structcheck::tile_cols_main(&args[2..])),
        "assemble-kk" => std::process::exit(structcheck::assemble_kk_main(&args[2..])),
        "rect-seed" => std::process::exit(structcheck::rect_seed_main(&args[2..])),
        "kt-residual" => std::process::exit(structcheck::kt_residual_main(&args[2..])),
        "border" => std::process::exit(structcheck::border_main(&args[2..])),
        "mpl-to-f3" => std::process::exit(structcheck::mpl_to_f3_main(&args[2..])),
        "struct-symmetry" => std::process::exit(structcheck::symmetry_main(&args[2..])),
        "koszul-bound" => std::process::exit(structcheck::koszul_main(&args[2..])),
        "lift-oct" => std::process::exit(octlift::main(&args[2..])),
        "oct-lm" => std::process::exit(octlm::main(&args[2..])),
        "oct-z3" => std::process::exit(octlm::z3_main(&args[2..])),
        "oct-z3-opt" => std::process::exit(octlm::z3_opt_main(&args[2..])),
        "oct-cert-s3" => std::process::exit(octlm::cert_s3_main(&args[2..])),
        "oct-verify-cert" => std::process::exit(octlm::verify_cert_s3_main(&args[2..])),
        "oct-s3-probe" => std::process::exit(octlm::s3_probe_main(&args[2..])),
        "oct-sym-probe" => std::process::exit(octlm::sym_probe_main(&args[2..])),
        "oct-s3-rat" => std::process::exit(octlm::s3_rat_main(&args[2..])),
        "oct-c3m-deep" => std::process::exit(octlm::c3m_deep_main(&args[2..])),
        "oct-s3-fp" => std::process::exit(octlm::s3_fp_main(&args[2..])),
        "oct-s3-irrep" => std::process::exit(octlm::s3_irrep_main(&args[2..])),
        "orbit-walk" => std::process::exit(orbit::main(&args[2..])),
        "lift-quad" => {
            let (mut out_dir, mut support, mut max_free, mut steps, mut tries, mut seed, mut files) =
                (None::<String>, false, 2048usize, 64usize, 8usize, 1u64, Vec::new());
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" => { out_dir = Some(args[i + 1].clone()); i += 2; }
                    "--support" => { support = true; i += 1; }
                    "--max-free" => { max_free = args[i + 1].parse().unwrap_or_else(|e| die(format!("--max-free: {e}"))); i += 2; }
                    "--steps" => { steps = args[i + 1].parse().unwrap_or_else(|e| die(format!("--steps: {e}"))); i += 2; }
                    "--tries" => { tries = args[i + 1].parse().unwrap_or_else(|e| die(format!("--tries: {e}"))); i += 2; }
                    "--seed" => { seed = args[i + 1].parse().unwrap_or_else(|e| die(format!("--seed: {e}"))); i += 2; }
                    f => { files.push(f.to_string()); i += 1; }
                }
            }
            for f in &files {
                let text = std::fs::read_to_string(f).unwrap_or_else(|e| die(format!("{f}: {e}")));
                let s = Scheme::parse(&text).and_then(|s| s.verify().map(|_| s)).unwrap_or_else(|e| die(format!("{f}: {e}")));
                if s.ring != Ring::F2 { die(format!("{f}: lift-quad needs an F2 scheme")); }
                let t0 = Instant::now();
                let (out, d) = fmm::lift::hensel_quad_lift(&s, support, max_free, steps, tries, seed ^ s.fingerprint());
                let status = match &out {
                    fmm::lift::HenselOutcome::Stuck { step, .. } => format!("stuck_step_{step}"),
                    fmm::lift::HenselOutcome::NoReconstruction => "no_reconstruction".into(),
                    fmm::lift::HenselOutcome::NotExact => "not_exact".into(),
                    fmm::lift::HenselOutcome::Lifted { den, terms } => {
                        if let Some(dir) = &out_dir {
                            std::fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("{dir}: {e}")));
                            let name = format!("{}_r{}_{:016x}_q", s.fmt, s.rank(), s.fingerprint());
                            let mut txt = format!("# name={name}\n# rank={}\n# field=Q (exact 2nd-order quadratic Hensel lift, den={den})\nshape={}\n", s.rank(), s.fmt);
                            let fmt_v = |v: &[(i64, u64)]| v.iter().map(|&(p, q)| if q == 1 { format!("{p}") } else { format!("{p}/{q}") }).collect::<Vec<_>>().join(",");
                            for (idx, t) in terms.iter().enumerate() {
                                txt.push_str(&format!("{idx}: {} | {} | {}\n", fmt_v(&t[0]), fmt_v(&t[1]), fmt_v(&t[2])));
                            }
                            std::fs::write(format!("{dir}/{name}.txt"), txt).unwrap_or_else(|e| die(e.to_string()));
                        }
                        format!("lifted_den_{den}")
                    }
                };
                println!(
                    "{{\"file\":\"{f}\",\"format\":\"{}\",\"rank\":{},\"support\":{support},\"status\":\"{status}\",\"n_vars\":{},\"nrows\":{},\"n_free\":{},\"zero_pos\":{},\"check_rows\":{},\"obs0_z\":{},\"obs0_c\":{},\"active_free\":{},\"best_obs\":{},\"newton\":{},\"walk\":{},\"passed_step2\":{},\"seconds\":{:.3}}}",
                    s.fmt, s.rank(), d.n_vars, d.nrows, d.n_free, d.n_zero_pos, d.n_check_rows,
                    d.obs0_zero_fails, d.obs0_check_fails, d.active_free, d.best_obs,
                    d.newton_accepts, d.walk_steps, d.passed_step2, t0.elapsed().as_secs_f64()
                );
            }
        }
        "lift-f3" => {
            let (mut out_dir, mut files) = (None::<String>, Vec::new());
            let mut attempts = 1u32;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--out" { out_dir = Some(args[i + 1].clone()); i += 2; }
                else if args[i] == "--attempts" {
                    attempts = args[i + 1].parse().unwrap_or_else(|e| die(format!("--attempts: {e}")));
                    i += 2;
                }
                else { files.push(args[i].clone()); i += 1; }
            }
            for f in &files {
                let text = std::fs::read_to_string(f).unwrap_or_else(|e| die(format!("{f}: {e}")));
                let s = Scheme::parse(&text).and_then(|s| s.verify().map(|_| s)).unwrap_or_else(|e| die(format!("{f}: {e}")));
                if !matches!(s.ring, Ring::F3 | Ring::F5) { die(format!("{f}: lift-f3 needs an F3 or F5 scheme")); }
                let t0 = Instant::now();
                let res = fmm::f3lift::f3_support_lift_attempts(&s, attempts);
                if let (Some(q), Some(dir)) = (&res.rational, &out_dir) {
                    std::fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("{dir}: {e}")));
                    let name = format!("{}_r{}_{:016x}_q", s.fmt, s.rank(), s.fingerprint());
                    let txt = fmm::f3lift::format_rational_scheme(&s, q, &name);
                    std::fs::write(format!("{dir}/{name}.txt"), txt).unwrap_or_else(|e| die(e.to_string()));
                }
                let obs_i64 = if res.step2_obs == usize::MAX { -1 } else { res.step2_obs as i64 };
                println!(
                    "{{\"file\":\"{f}\",\"format\":\"{}\",\"rank\":{},\"supp_mod9\":{},\"full_mod9\":{},\"lifted_steps\":{},\"step2_obs\":{obs_i64},\"exact_zt\":{},\"lifted\":{},\"max_den\":{},\"recon_fails\":{},\"verify_failed\":{},\"seconds\":{:.3}}}",
                    s.fmt, s.rank(), res.supp_mod9, res.full_mod9, res.lifted_steps, res.exact_zt, res.rational.is_some(), res.max_den, res.recon_fails, res.verify_failed, t0.elapsed().as_secs_f64()
                );
            }
        }
        "emit-lean" => std::process::exit(structcheck::lean_main(&args[2..])),
        "showcase-struct" => std::process::exit(structcheck::showcase_main(&args[2..])),
        "showcase-oct" => std::process::exit(structcheck::showcase_oct_main(&args[2..])),
        "verify" => {
            let mut bad = 0;
            for f in &args[2..] {
                let text = std::fs::read_to_string(f).unwrap_or_else(|e| die(format!("{f}: {e}")));
                if fmm::f3lift::has_rational_header(&text) {
                    match fmm::f3lift::verify_rational_text(&text) {
                        Ok((fmt, rank)) => println!("OK   {f}: rank {rank} {fmt} over Q"),
                        Err(e) => { println!("FAIL {f}: {e}"); bad += 1; }
                    }
                    continue;
                }
                match Scheme::parse(&text).and_then(|s| s.verify().map(|_| s)) {
                    Ok(s) => println!(
                        "OK   {f}: rank {} {} over {}",
                        s.rank(),
                        s.fmt,
                        match s.ring {
                            Ring::F2 => "F2",
                            Ring::ZT => "Z (ternary)",
                            Ring::F3 => "F3",
                            Ring::F5 => "F5",
                        }
                    ),
                    Err(e) => {
                        println!("FAIL {f}: {e}");
                        bad += 1;
                    }
                }
            }
            std::process::exit(if bad > 0 { 1 } else { 0 });
        }
        "lift" => {
            let (mut budget, mut out, mut files, mut hensel, mut ternary_only, mut attempts) = (1u64 << 22, None::<String>, Vec::new(), false, false, 1u32);
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--budget" => { budget = args[i + 1].parse().unwrap_or_else(|e| die(format!("--budget: {e}"))); i += 1; }
                    "--out" => { out = Some(args[i + 1].clone()); i += 1; }
                    "--hensel" => hensel = true,
                    "--ternary-only" => ternary_only = true,
                    // --attempts N: Hensel attempts per scheme (attempt > 0 randomizes the first-step free variables)
                    "--attempts" => { attempts = args[i + 1].parse().unwrap_or_else(|e| die(format!("--attempts: {e}"))); i += 1; }
                    f => files.push(f.to_string()),
                }
                i += 1;
            }
            for f in &files {
                let text = std::fs::read_to_string(f).unwrap_or_else(|e| die(format!("{f}: {e}")));
                let s = Scheme::parse(&text).and_then(|s| s.verify().map(|_| s)).unwrap_or_else(|e| die(format!("{f}: {e}")));
                if s.ring != Ring::F2 { die(format!("{f}: lift needs an F2 scheme")); }
                let t0 = Instant::now();
                let (g, r) = if ternary_only {
                    let r = fmm::lift::ternary_lift(&s, budget, s.fingerprint());
                    (r.mod4_consistent, r)
                } else {
                    let g = fmm::lift::general_mod4(&s);
                    let r = fmm::lift::ternary_lift(&s, budget, s.fingerprint());
                    (g, r)
                };
                if let (Some(z), Some(dir)) = (&r.lifted, &out) {
                    std::fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("{dir}: {e}")));
                    let name = format!("{}_r{}_{:016x}_zt", s.fmt, s.rank(), z.fingerprint());
                    std::fs::write(format!("{dir}/{name}.scheme.txt"), z.to_text(&name, &format!("fmm lift of {f}")))
                        .unwrap_or_else(|e| die(format!("{dir}: {e}")));
                }
                let hj = if hensel && g {
                    if let Some(dir) = &out { std::fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("{dir}: {e}"))); }
                    hensel_json(&s, out.as_deref().map(std::path::Path::new), &format!("{}_r{}_{:016x}", s.fmt, s.rank(), s.fingerprint()), ternary_only, attempts)
                } else { "null".into() };
                println!(
                    "{{\"file\":\"{f}\",\"format\":\"{}\",\"rank\":{},\"general_mod4\":{g},\"hensel\":{hj},\"ternary_mod4\":{},\"vars\":{},\"equations\":{},\"dim\":{},\"hard_positions\":{},\"best_violations\":{},\"exhaustive\":{},\"lifted\":{},\"seconds\":{:.3}}}",
                    s.fmt, s.rank(), r.mod4_consistent, r.vars, r.equations, r.dim, r.hard_positions,
                    if r.mod4_consistent { r.best_violations as i64 } else { -1 }, r.exhaustive, r.lifted.is_some(), t0.elapsed().as_secs_f64()
                );
            }
        }
        "liftdecay" => {
            // fmm liftdecay START.scheme.txt WALKS SEED THREADS: independent flip-only CPU walks from
            // an F2 scheme; at flip counts 1,2,4,...,4096 each walk's scheme gets the general mod-4
            // and ternary mod-4 tests. One JSON line per checkpoint (pass counts over walks).
            let f = args.get(2).unwrap_or_else(|| die("liftdecay START WALKS SEED THREADS"));
            let walks: usize = args.get(3).and_then(|x| x.parse().ok()).unwrap_or(64);
            let seed: u64 = args.get(4).and_then(|x| x.parse().ok()).unwrap_or(1);
            let threads: usize = args.get(5).and_then(|x| x.parse().ok()).unwrap_or(4);
            let text = std::fs::read_to_string(f).unwrap_or_else(|e| die(format!("{f}: {e}")));
            let start = Scheme::parse(&text).and_then(|s| s.verify().map(|_| s)).unwrap_or_else(|e| die(e));
            let checkpoints: Vec<u64> = (0..13).map(|i| 1u64 << i).collect();
            let results = Arc::new(Mutex::new(vec![[0u64; 5]; checkpoints.len()])); // walks, gen4, tern4, rank_sum, exact ternary lift
            let next = Arc::new(AtomicUsize::new(0));
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    let (results, next, start, checkpoints) = (results.clone(), next.clone(), start.clone(), checkpoints.clone());
                    sc.spawn(move || {
                        let p = WalkParams { probes: 64, plateau: u64::MAX, slack: 0 };
                        loop {
                            let w = next.fetch_add(1, Ordering::Relaxed);
                            if w >= walks {
                                break;
                            }
                            let mut walker = Walker::new(&start, seed.wrapping_mul(0x9E37_79B9).wrapping_add(w as u64));
                            let mut best = walker.terms.clone();
                            let mut done = 0u64;
                            for (ci, &c) in checkpoints.iter().enumerate() {
                                while walker.stats.flips < c && done < 64 * c {
                                    walker.run(1, &p, &mut best, 0, |_| {});
                                    done += 1;
                                }
                                let s = walker.scheme(start.fmt);
                                let g = fmm::lift::general_mod4(&s);
                                let tl = if g { fmm::lift::ternary_lift(&s, 1 << 16, 1) } else { fmm::lift::LiftReport::default() };
                                let t = tl.mod4_consistent;
                                let mut r = results.lock().unwrap();
                                r[ci][0] += 1;
                                r[ci][1] += g as u64;
                                r[ci][2] += t as u64;
                                r[ci][3] += s.rank() as u64;
                                r[ci][4] += tl.lifted.is_some() as u64;
                            }
                        }
                    });
                }
            });
            for (ci, r) in results.lock().unwrap().iter().enumerate() {
                println!(
                    "{{\"start\":\"{f}\",\"flips\":{},\"walks\":{},\"general_mod4\":{},\"ternary_mod4\":{},\"ternary_lift\":{},\"mean_rank\":{:.2}}}",
                    checkpoints[ci], r[0], r[1], r[2], r[4], r[3] as f64 / r[0].max(1) as f64
                );
            }
        }
        "liftevents" => {
            // fmm liftevents START WALKS SEED THREADS [EVENTS]: CPU walks (probes 16, plateau 1000,
            // slack 2) from an F2 scheme; for every plus transition and every reduction step the
            // scheme before and after the step gets the lift tests. Prints one JSON line per
            // (event kind, rank before, class before, class after) with counts. Classes: 0 no
            // general mod-4 lift, 1 general mod 4 only, 2 ternary mod 4 but no exact lift, 3 exact
            // ternary lift.
            let f = args.get(2).unwrap_or_else(|| die("liftevents START WALKS SEED THREADS [EVENTS]"));
            let walks: usize = args.get(3).and_then(|x| x.parse().ok()).unwrap_or(16);
            let seed: u64 = args.get(4).and_then(|x| x.parse().ok()).unwrap_or(1);
            let threads: usize = args.get(5).and_then(|x| x.parse().ok()).unwrap_or(4);
            let max_events: usize = args.get(6).and_then(|x| x.parse().ok()).unwrap_or(40);
            let text = std::fs::read_to_string(f).unwrap_or_else(|e| die(format!("{f}: {e}")));
            let start = Scheme::parse(&text).and_then(|s| s.verify().map(|_| s)).unwrap_or_else(|e| die(e));
            let class = |s: &Scheme| -> u8 {
                if !fmm::lift::general_mod4(s) {
                    return 0;
                }
                let t = fmm::lift::ternary_lift(s, 1 << 16, 1);
                if t.lifted.is_some() { 3 } else if t.mod4_consistent { 2 } else { 1 }
            };
            let counts = Arc::new(Mutex::new(std::collections::BTreeMap::<(&'static str, usize, u8, u8), u64>::new()));
            let next = Arc::new(AtomicUsize::new(0));
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    let (counts, next, start) = (counts.clone(), next.clone(), start.clone());
                    sc.spawn(move || {
                        let p = WalkParams { probes: 16, plateau: 1000, slack: 2 };
                        loop {
                            let w = next.fetch_add(1, Ordering::Relaxed);
                            if w >= walks {
                                break;
                            }
                            let mut walker = Walker::new(&start, seed.wrapping_mul(0x5851_F42D).wrapping_add(w as u64));
                            let mut best = walker.terms.clone();
                            let (mut nplus, mut nred, mut steps) = (0usize, 0usize, 0u64);
                            while (nplus < max_events || nred < max_events) && steps < 50_000_000 {
                                let before = walker.terms.clone();
                                let (p0, r0) = (walker.stats.plus, walker.stats.reductions);
                                walker.run(1, &p, &mut best, 0, |_| {});
                                steps += 1;
                                let (dp, dr) = (walker.stats.plus - p0, walker.stats.reductions - r0);
                                let kind = match (dp, dr) {
                                    (1, 0) if nplus < max_events => "plus",
                                    (0, d) if d > 0 && nred < max_events => "reduction",
                                    _ => continue,
                                };
                                let a = Scheme { fmt: start.fmt, ring: Ring::F2, terms: before, neg: Vec::new(), two: Vec::new() };
                                let b = walker.scheme(start.fmt);
                                let (ca, cb) = (class(&a), class(&b));
                                if kind == "plus" { nplus += 1 } else { nred += 1 }
                                *counts.lock().unwrap().entry((kind, a.rank(), ca, cb)).or_insert(0) += 1;
                            }
                        }
                    });
                }
            });
            for ((kind, rank, ca, cb), n) in counts.lock().unwrap().iter() {
                println!("{{\"start\":\"{f}\",\"event\":\"{kind}\",\"rank_before\":{rank},\"class_before\":{ca},\"class_after\":{cb},\"count\":{n}}}");
            }
        }
        "naive" => {
            let f = Format::parse(args.get(2).unwrap_or_else(|| die("naive MxNxP [OUT]"))).unwrap_or_else(|e| die(e));
            let s = Scheme::naive(f);
            let text = s.to_text(&format!("naive_{f}"), "standard algorithm");
            match args.get(3) {
                Some(p) => std::fs::write(p, text).unwrap_or_else(|e| die(e.to_string())),
                None => print!("{text}"),
            }
        }
        "walk" | "bench" => {
            let o = parse_opts(&args[2..]);
            let start = match (&o.start, o.format) {
                (Some(s), _) => load_start(s, o.ring),
                (None, Some(f)) => Scheme::naive_in(f, o.ring),
                _ => die("need --start FILE|MxNxP or --format MxNxP"),
            };
            if start.ring != Ring::F2 {
                die("the CPU walker supports F2 only (use `fmm gpu --ring zt`)");
            }
            if let Some(d) = &o.out {
                std::fs::create_dir_all(d).unwrap_or_else(|e| die(e.to_string()));
            }
            let record = cmd == "walk";
            eprintln!(
                "{cmd}: format {} start rank {} threads {} target {} probes {} plateau {} slack {} seed {:#x}",
                start.fmt, start.rank(), o.threads, o.target, o.params.probes, o.params.plateau, o.params.slack, o.seed
            );
            let (best, st, el) = search(&start, &o, record);
            let fps = st.flips as f64 / el;
            println!(
                "{{\"cmd\":\"{cmd}\",\"format\":\"{}\",\"start_rank\":{},\"best_rank\":{},\"threads\":{},\"seconds\":{:.3},\
\"flips\":{},\"flips_per_s\":{:.0},\"flips_per_s_per_thread\":{:.0},\"probe_misses\":{},\"reductions\":{},\"plus\":{},\"resets\":{}}}",
                start.fmt, start.rank(), best, o.threads, el, st.flips, fps, fps / o.threads as f64,
                st.probe_misses, st.reductions, st.plus, st.resets
            );
        }
        #[cfg(feature = "gpu")]
        "gpu" => gpu_main(&args[2..]),
        _ => die("usage: fmm verify|naive|walk|bench|gpu ... (see source header)"),
    }
}

/// Number of nonzero coefficients of a scheme (F2: set bits; ZT/F3: +1 and -1 entries).
#[cfg(feature = "gpu")]
fn scheme_nnz(s: &Scheme) -> u32 {
    let mut n = 0;
    for (i, t) in s.terms.iter().enumerate() {
        for c in 0..3 {
            n += (t[c] | s.neg.get(i).map_or(0, |m| m[c])).count_ones();
        }
    }
    n
}

/// Factor rows of a scheme in the scheme-file notation, joined by ';' (for --trace).
#[cfg(feature = "gpu")]
fn scheme_rows(s: &Scheme) -> String {
    let text = s.to_text("trace", "trace");
    let rows: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("shape="))
        .map(|l| l.split_once(": ").map_or(l, |x| x.1))
        .collect();
    rows.join(";")
}

/// Search-history writer for `fmm gpu --trace` (format in the module documentation).
#[cfg(feature = "gpu")]
struct Trace {
    w: std::io::BufWriter<std::fs::File>,
    prev: Vec<i32>,
    sample: usize,
}

#[cfg(feature = "gpu")]
impl Trace {
    fn line(&mut self, s: String) {
        use std::io::Write;
        writeln!(self.w, "{s}").unwrap_or_else(|e| die(format!("trace: {e}")));
    }
}

#[cfg(feature = "gpu")]
fn gpu_main(args: &[String]) {
    use fmm::gpu::{GpuParams, GpuSearch};
    let o = parse_opts(args);
    if o.save_best && o.out.is_none() {
        die("--save-best requires --out");
    }
    let starts = match (&o.start, o.format) {
        (Some(s), _) => load_starts(s, o.ring),
        (None, Some(f)) => vec![Scheme::naive_in(f, o.ring)],
        _ => die("need --start FILE|DIR|F1,F2|MxNxP or --format MxNxP"),
    };
    let start = &starts[0];
    let min_start_rank = starts.iter().map(|s| s.rank()).min().unwrap();
    let max_start_rank = starts.iter().map(|s| s.rank()).max().unwrap();
    if let Some(d) = &o.out {
        std::fs::create_dir_all(d).unwrap_or_else(|e| die(e.to_string()));
    }
    let p = GpuParams {
        walks: o.walks,
        wide: 0,
        probes: o.params.probes,
        slack: o.params.slack as u32,
        target: o.target as u32,
        plus_denom: o.plus_denom,
        flags: o.flags,
        ring: 0,
        plateau: o.params.plateau,
        seed: o.seed,
    };
    let mut g = GpuSearch::new_multi(&starts, p).unwrap_or_else(|e| die(format!("gpu init: {e}")));
    eprintln!(
        "gpu: ring {} format {} starts {} rank {}..{} walks {} slots {} probes {} plateau {} plus-denom {} slack {} flags {} target {} seed {:#x}",
        start.ring.name(), start.fmt, starts.len(), min_start_rank, max_start_rank, o.walks, g.slots, p.probes, p.plateau, p.plus_denom, p.slack, p.flags, p.target, p.seed
    );
    let lift_targets: Vec<(Format, usize)> = if o.lift_as.is_empty() {
        vec![(start.fmt, o.harvest)]
    } else {
        if start.ring != Ring::F2 {
            die("--lift-as is only supported for F2 searches");
        }
        o.lift_as
            .iter()
            .map(|&(fmt, opt_r)| {
                let mut probe = start.clone();
                probe.fmt = fmt;
                if let Err(e) = probe.verify() {
                    die(format!("--lift-as {fmt}: start scheme is not a valid F2 scheme for {fmt}: {e}"));
                }
                (fmt, opt_r.unwrap_or(o.harvest))
            })
            .collect()
    };
    // v18: with --lift-as the cap is the largest lift-as rank only (at-r-drop runs --harvest R with
    // --lift-as fmt:R-1; the old .max(o.harvest) queued ~500k rank-R schemes the workers then skipped).
    let harvest_cap = if o.lift_as.is_empty() {
        o.harvest
    } else {
        lift_targets.iter().map(|&(_, r)| r).max().unwrap_or(0)
    };
    let harvester = (harvest_cap > 0).then(|| {
        if start.ring == Ring::ZT {
            die("--harvest needs an F2 or F3 search");
        }
        let dir = o.out.clone().unwrap_or_else(|| die("--harvest needs --out DIR"));
        Harvester::new(
            dir,
            o.lift_threads,
            o.lift_budget,
            o.hensel_rank,
            o.hensel_attempts,
            o.quad_max,
            o.max_mod4_files,
            o.max_lifted_files,
            o.ternary_only,
            lift_targets,
        )
    });
    let mut seen = std::collections::HashSet::new();
    let mut stopped = false;
    let t0 = Instant::now();
    let mut best = min_start_rank;
    let mut kernel_ms = 0f64;
    let mut last: fmm::gpu::GpuCounters;
    let mut launches = 0u64;
    let mut time_to_target = None;
    let mut pool_rng = fmm::rng::Rng::new(o.seed ^ 0x9001);
    let mut pool_copies = 0u64;
    let mut trace = o.trace.as_ref().map(|path| {
        let f = std::fs::File::create(path).unwrap_or_else(|e| die(format!("{}: {e}", path.display())));
        let init_prev = g.best_ranks().unwrap_or_else(|e| die(e));
        let mut t = Trace { w: std::io::BufWriter::new(f), prev: init_prev, sample: o.trace_sample };
        t.line(format!(
            r#"{{"k":"start","format":"{}","ring":"{}","rank":{},"nnz":{},"walks":{},"sample":{},"seed":{},"flags":{},"probes":{},"slack":{},"plateau":{},"plus_denom":{},"pool_delta":{},"pool_every":{},"islands":{},"launch_steps":{},"launch_ramp":{},"s":"{}"}}"#,
            start.fmt, start.ring.name(), start.rank(), scheme_nnz(&start), o.walks, o.trace_sample, o.seed, p.flags, p.probes, p.slack,
            p.plateau, p.plus_denom, o.pool_delta, o.pool_every, o.islands, o.launch_steps, o.launch_ramp, scheme_rows(&start)
        ));
        t
    });
    loop {
        let steps = if o.launch_ramp > 0 { ((o.launch_ramp as f64) * 1.25f64.powi(launches.min(200) as i32)).min(o.launch_steps as f64) as u64 } else { o.launch_steps };
        let r = g.step(steps).unwrap_or_else(|e| die(format!("gpu step: {e}")));
        launches += 1;
        if let Some(tr) = trace.as_mut() {
            let el = t0.elapsed().as_secs_f64();
            let br = g.best_ranks().unwrap_or_else(|e| die(e));
            let drops: Vec<usize> = (0..br.len()).filter(|&w| br[w] < tr.prev[w]).collect();
            if !drops.is_empty() {
                let bs = g.all_schemes(true).unwrap_or_else(|e| die(e));
                for &w in &drops {
                    let rows = if w < tr.sample { format!(r#","s":"{}""#, scheme_rows(&bs[w])) } else { String::new() };
                    let from = tr.prev[w];
                    tr.line(format!(r#"{{"k":"d","t":{el:.3},"l":{launches},"w":{w},"from":{from},"r":{},"nnz":{}{rows}}}"#, br[w], scheme_nnz(&bs[w])));
                }
            }
            if tr.sample > 0 {
                let cur = g.all_schemes(false).unwrap_or_else(|e| die(e));
                for (w, s) in cur.iter().enumerate().take(tr.sample) {
                    tr.line(format!(r#"{{"k":"p","t":{el:.3},"l":{launches},"w":{w},"r":{},"nnz":{}}}"#, s.rank(), scheme_nnz(s)));
                }
            }
            tr.prev = br;
        }
        if o.pool_delta > 0 && launches % o.pool_every == 0 {
            let br = g.best_ranks().unwrap_or_else(|e| die(e));
            let n = br.len();
            let k = o.islands.min(n).max(1);
            let mut pairs: Vec<(i32, i32)> = Vec::new();
            for isl in 0..k {
                let lo = isl * n / k;
                let hi = (isl + 1) * n / k;
                let lmin = *br[lo..hi].iter().min().unwrap();
                let elites: Vec<i32> = (lo..hi).filter(|&w| br[w] == lmin).map(|w| w as i32).collect();
                for w in lo..hi {
                    if br[w] as usize > lmin as usize + o.pool_delta {
                        pairs.push((w as i32, elites[pool_rng.below(elites.len())]));
                    }
                }
            }
            pool_copies += pairs.len() as u64;
            g.copy_walks(&pairs).unwrap_or_else(|e| die(e));
            if let Some(tr) = trace.as_mut() {
                let el = t0.elapsed().as_secs_f64();
                for &(d, s) in &pairs {
                    let r = br[s as usize];
                    tr.line(format!(r#"{{"k":"c","t":{el:.3},"l":{launches},"w":{d},"src":{s},"r":{r}}}"#));
                    tr.prev[d as usize] = r;
                }
            }
        }
        if let Some(h) = &harvester
            && launches % o.harvest_every == 0
        {
            for sch in g.all_schemes(false).unwrap_or_else(|e| die(e)) {
                let fp = sch.fingerprint();
                if sch.rank() <= harvest_cap && sch.rank() >= o.harvest_min && !seen.contains(&fp) && h.submit(sch, t0.elapsed().as_secs_f64()) {
                    seen.insert(fp);
                }
            }
        }
        kernel_ms += r.kernel_ms as f64;
        last = r.counters;
        if r.best_rank < best {
            let s = g.best_scheme(r.best_walk).unwrap_or_else(|e| die(e));
            if s.rank() != r.best_rank {
                die(format!("BUG: walk {} reports rank {} but holds {} terms", r.best_walk, r.best_rank, s.rank()));
            }
            if let Err(e) = s.verify() {
                die(format!("BUG: GPU produced an invalid scheme (walk {}): {e}", r.best_walk));
            }
            best = r.best_rank;
            let el = t0.elapsed().as_secs_f64();
            eprintln!("[{el:9.3}s] walk {}: rank {best} (verified)", r.best_walk);
            if let Some(h) = &harvester
                && best <= harvest_cap
                && seen.insert(s.fingerprint())
            {
                // Make sure every new best scheme is lift-tested, even between harvest launches.
                h.submit(s.clone(), el);
            }
            if let Some(dir) = &o.out {
                let name = format!("{}_r{best}_{:016x}", s.fmt, s.fingerprint());
                let src = format!("fmm gpu seed={:#x} walk={} t={el:.3}s", o.seed, r.best_walk);
                std::fs::write(dir.join(format!("{name}.scheme.txt")), s.to_text(&name, &src))
                    .unwrap_or_else(|e| die(e.to_string()));
            }
            if best <= o.target {
                time_to_target = Some(el);
                break;
            }
        }
        if t0.elapsed().as_secs_f64() >= o.seconds || (o.max_launches > 0 && launches >= o.max_launches) {
            break;
        }
        if o.out.as_ref().is_some_and(|d| d.join("STOP").exists()) {
            eprintln!("[{:9.3}s] STOP file found, ending the run", t0.elapsed().as_secs_f64());
            stopped = true;
            break;
        }
    }
    if let Some(mut tr) = trace {
        use std::io::Write;
        tr.line(format!(r#"{{"k":"end","t":{:.3},"l":{launches},"best":{best}}}"#, t0.elapsed().as_secs_f64()));
        tr.w.flush().unwrap_or_else(|e| die(format!("trace: {e}")));
    }
    if o.save_best {
        let ranks = g.best_ranks().unwrap_or_else(|e| die(e));
        let (walk, _) = ranks.iter().enumerate().min_by_key(|(_, rank)| **rank).unwrap();
        let scheme = g.best_scheme(walk as i32).unwrap_or_else(|e| die(e));
        scheme.verify().unwrap_or_else(|e| die(format!("GPU final scheme: {e}")));
        if scheme.rank() != best {
            die(format!("GPU final scheme has rank {}, expected {best}", scheme.rank()));
        }
        let name = format!("{}_r{best}_{:016x}_best", scheme.fmt, scheme.fingerprint());
        let path = o.out.as_ref().unwrap().join(format!("{name}.scheme.txt"));
        std::fs::write(path, scheme.to_text(&name, "fmm gpu verified final best"))
            .unwrap_or_else(|e| die(e.to_string()));
    }
    let harvest_json = harvester.map_or(String::new(), |h| h.finish(best, o.harvest_drain));
    let el = t0.elapsed().as_secs_f64();
    let c = last;
    let ks = kernel_ms / 1e3;
    let ki = g.kernel_info();
    println!(
        "{{\"cmd\":\"gpu\",\"ring\":\"{}\",\"format\":\"{}\",\"start_rank\":{},\"best_rank\":{},\"target\":{},\"time_to_target_s\":{},\"seconds\":{:.3},\
\"kernel_seconds\":{:.3},\"launches\":{},\"walks\":{},\"slots\":{},\"probes\":{},\"plateau\":{},\"plus_denom\":{},\"slack\":{},\"flags\":{},\"pool_delta\":{},\"pool_every\":{},\"islands\":{},\"pool_copies\":{},\"seed\":{},\
\"flips\":{},\"misses\":{},\"plus\":{},\"resets\":{},\"reductions\":{},\"groups\":{},\"flips_per_s\":{:.0},\"steps_per_s\":{:.0},\"stopped_by_file\":{stopped},\
\"regs\":{},\"blocks_per_sm\":{},\"warps_per_block\":{},\"sms\":{},\"smem_per_block\":{},\"waves\":{:.3}{harvest_json}}}",
        start.ring.name(), start.fmt, start.rank(), best, o.target,
        time_to_target.map_or("null".to_string(), |t| format!("{t:.3}")),
        el, ks, launches, o.walks, g.slots, p.probes, p.plateau, p.plus_denom, p.slack, p.flags, o.pool_delta, o.pool_every, o.islands, pool_copies, o.seed,
        c.flips, c.misses, c.plus, c.resets, c.reductions, c.groups,
        c.flips as f64 / ks, (c.flips + c.misses) as f64 / ks,
        ki[0], ki[1], ki[2], ki[3], ki[4],
        o.walks as f64 / (ki[1] * ki[2] * ki[3]).max(1) as f64
    );
}
