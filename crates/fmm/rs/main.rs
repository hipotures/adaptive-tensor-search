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
//!   --lns (Agarwal rank-radius LNS sub-neighborhoods) --lahc (Late Acceptance Hill Climbing on (rank, nnz))
//!   --tabu (recent state-hash tabu ring)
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
//!   of picks. `--f3-quad` enables step-2 free-digit rescue in F3/F5 lifting (`gpu` and `lift-f3`).
//!   `fmm lift-f3 [--attempts N] [--f3-quad] [--out DIR] FILE...` (v18: --attempts).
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

mod mv;
mod octlift;
mod octlm;
mod orbit;
mod structcheck;

/// Number of nonzero coefficients of a scheme (F2: set bits; ZT/F3: +1 and -1 entries).
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn scheme_d_triple(s: &Scheme) -> [usize; 3] {
    let mut d = [0usize; 3];
    for c in 0..3 {
        let mut seen = std::collections::HashSet::new();
        for (i, t) in s.terms.iter().enumerate() {
            let p = t[c];
            let n = s.neg.get(i).map_or(0, |m| m[c]);
            let canon = if (p, n) <= (n, p) { (p, n) } else { (n, p) };
            seen.insert(canon);
        }
        d[c] = seen.len();
    }
    d
}

fn scheme_f3_orbit_sig(s: &Scheme) -> [(usize, usize); 3] {
    #[inline]
    fn norm(p: u128, n: u128) -> (u128, u128) {
        if (p, n) <= (n, p) { (p, n) } else { (n, p) }
    }
    #[inline]
    fn add_f3(p1: u128, n1: u128, p2: u128, n2: u128) -> (u128, u128) {
        let np = (n1 & n2) | ((p1 ^ p2) & !(n1 | n2));
        let nn = (p1 & p2) | ((n1 ^ n2) & !(p1 | p2));
        norm(np, nn)
    }
    let mut out = [(0usize, 0usize); 3];
    for c in 0..3 {
        let r = s.terms.len();
        let mut rows: Vec<(u128, u128)> = Vec::with_capacity(r);
        let mut uniq = std::collections::HashSet::with_capacity(r * 2);
        for (i, t) in s.terms.iter().enumerate() {
            let p = t[c];
            let n = s.neg.get(i).map_or(0, |m| m[c]);
            rows.push((p, n));
            uniq.insert(norm(p, n));
        }
        let mut tri_hits = 0usize;
        for i in 0..r {
            let (p1, n1) = rows[i];
            for j in (i + 1)..r {
                let (p2, n2) = rows[j];
                let s1 = add_f3(p1, n1, p2, n2);
                if s1 != (0, 0) && uniq.contains(&s1) { tri_hits += 1; }
                let s2 = add_f3(p1, n1, n2, p2);
                if s2 != (0, 0) && uniq.contains(&s2) { tri_hits += 1; }
            }
        }
        out[c] = (uniq.len(), tri_hits);
    }
    out.sort();
    out
}

fn scheme_nnz(s: &Scheme) -> u32 {
    let mut n = 0;
    for (i, t) in s.terms.iter().enumerate() {
        for c in 0..3 {
            n += (t[c] | s.neg.get(i).map_or(0, |m| m[c])).count_ones();
        }
    }
    n
}

/// Priority key for equal-rank harvested schemes: higher key is popped first, lower key is evicted first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
struct HarvestPriority {
    /// 2 = general_mod4 passed, 1 = not prechecked yet, 0 = general_mod4 failed.
    mod4_tier: u8,
    /// Smaller nnz -> larger inv_nnz -> higher priority.
    inv_nnz: u32,
    /// Earlier arrival -> larger inv_seq -> higher priority (FIFO tie-break).
    inv_seq: u64,
}

impl HarvestPriority {
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    fn new(prechecked_gen4: Option<bool>, nnz: u32, seq: u64) -> Self {
        let mod4_tier = match prechecked_gen4 {
            Some(true) => 2,
            None => 1,
            Some(false) => 0,
        };
        HarvestPriority {
            mod4_tier,
            inv_nnz: u32::MAX - nnz,
            inv_seq: u64::MAX - seq,
        }
    }

    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    fn quality_key(self) -> (u8, u32) {
        (self.mod4_tier, self.inv_nnz)
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
struct HarvestItem {
    scheme: Scheme,
    t: f64,
    fp: u64,
    prechecked_gen4: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
enum SubmitResult {
    Inserted,
    EvictedAndInserted,
    Duplicate,
    RejectedFull,
}

#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug, Default)]
struct HarvesterStats {
    sampled: u64,
    in_window: u64,
    admitted: u64,
    evicted: u64,
    rejected_full: u64,
    duplicate: u64,
    dropped_at_stop: u64,
    tested: u64,
    general_mod4: u64,
    ternary_mod4: u64,
    lifted_zt: u64,
    lifted_z_only: u64,
    lifted_q_only: u64,
    lifted: u64,
}

#[cfg(feature = "gpu")]
impl HarvesterStats {
    fn as_mv_array(&self) -> [u64; 8] {
        [
            self.admitted,
            self.rejected_full + self.duplicate,
            self.tested,
            self.general_mod4,
            self.ternary_mod4,
            self.lifted_zt,
            self.dropped_at_stop,
            self.lifted,
        ]
    }
}

/// Background ternary-lift testing of harvested F2 schemes. Lower ranks are tested first; each rank
/// holds at most `PER_RANK` queued schemes (with liftability-prioritized ordering and eviction).
#[cfg(feature = "gpu")]
struct Harvester {
    shared: Arc<(Mutex<HarvestQueue>, std::sync::Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
    stats: Arc<Mutex<HarvesterStats>>,
    tested_by_rank: Arc<Mutex<std::collections::BTreeMap<usize, [u64; 5]>>>, // tested, gen4, tern4, lifted_zt, lifted_any
    best_lifted: Arc<Mutex<Option<(usize, u64)>>>, // (min_rank, min_max_den)
    targets: Arc<Vec<(Format, usize)>>,
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
struct HarvestQueue {
    /// Per-rank min-max priority sets (`BTreeSet<(HarvestPriority, id)>`):
    /// `pop_last` serves the most liftable candidate, `first` identifies the worst for eviction.
    buckets: std::collections::BTreeMap<usize, std::collections::BTreeSet<(HarvestPriority, u64)>>,
    items: std::collections::HashMap<u64, HarvestItem>,
    /// Fingerprints currently queued (removed on eviction or pop).
    active_fps: std::collections::HashSet<u64>,
    /// Fingerprints actually popped by workers for testing (never inserted on eviction/rejection).
    completed_fps: std::collections::HashSet<u64>,
    /// Cumulative unique fingerprints ever observed in submissions.
    observed_fps: std::collections::HashSet<u64>,
    per_rank: usize,
    mod4_watermark: usize,
    seq: u64,
    pop_tick: u64,
    rr_cursor: usize,
    closed: bool,
    /// After close, queued schemes of rank <= keep_rank are still tested (bounded by drain_left).
    keep_rank: usize,
    drain_left: usize,
}

impl Default for HarvestQueue {
    fn default() -> Self {
        Self::with_limits(4000, 64)
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
impl HarvestQueue {
    fn with_limits(per_rank: usize, mod4_watermark: usize) -> Self {
        HarvestQueue {
            buckets: std::collections::BTreeMap::new(),
            items: std::collections::HashMap::new(),
            active_fps: std::collections::HashSet::new(),
            completed_fps: std::collections::HashSet::new(),
            observed_fps: std::collections::HashSet::new(),
            per_rank: per_rank.max(1),
            mod4_watermark,
            seq: 0,
            pop_tick: 0,
            rr_cursor: 0,
            closed: false,
            keep_rank: 0,
            drain_left: 0,
        }
    }

    fn should_precheck_mod4(&self, rank: usize, nnz: u32) -> bool {
        let Some(bucket) = self.buckets.get(&rank) else {
            return self.mod4_watermark == 0;
        };
        if bucket.len() < self.mod4_watermark {
            return false;
        }
        if bucket.len() >= self.per_rank
            && let Some(&(worst_prio, _)) = bucket.first()
            && worst_prio.mod4_tier == 2
            && nnz >= u32::MAX - worst_prio.inv_nnz
        {
            // Queue is full of mod4-passing schemes at least as sparse as this candidate.
            return false;
        }
        true
    }

    #[cfg(test)]
    fn insert_scored(
        &mut self,
        scheme: Scheme,
        t: f64,
        fp: u64,
        nnz: u32,
        prechecked_gen4: Option<bool>,
    ) -> SubmitResult {
        self.insert_scored_mode(scheme, t, fp, nnz, prechecked_gen4, false)
    }

    fn insert_scored_mode(
        &mut self,
        scheme: Scheme,
        t: f64,
        fp: u64,
        nnz: u32,
        prechecked_gen4: Option<bool>,
        allow_bypass_full: bool,
    ) -> SubmitResult {
        self.observed_fps.insert(fp);
        if self.completed_fps.contains(&fp) || !self.active_fps.insert(fp) {
            return SubmitResult::Duplicate;
        }
        let rank = scheme.rank();
        let next_seq = self.seq + 1;
        let prio = HarvestPriority::new(prechecked_gen4, nnz, next_seq);
        let cur_len = self.buckets.get(&rank).map_or(0, |b| b.len());
        let evicted = if !allow_bypass_full && cur_len >= self.per_rank {
            let bucket = self.buckets.get_mut(&rank).unwrap();
            let &(worst_prio, worst_id) = bucket.first().unwrap();
            if prio.quality_key() <= worst_prio.quality_key() {
                self.active_fps.remove(&fp);
                return SubmitResult::RejectedFull;
            }
            bucket.remove(&(worst_prio, worst_id));
            if let Some(old) = self.items.remove(&worst_id) {
                self.active_fps.remove(&old.fp);
            }
            true
        } else {
            false
        };
        self.seq = next_seq;
        let id = self.seq;
        self.items.insert(id, HarvestItem { scheme, t, fp, prechecked_gen4 });
        self.buckets.entry(rank).or_default().insert((prio, id));
        if evicted { SubmitResult::EvictedAndInserted } else { SubmitResult::Inserted }
    }

    fn pop_next_from_rank(&mut self, rank: usize) -> Option<HarvestItem> {
        let bucket = self.buckets.get_mut(&rank)?;
        let (_, id) = bucket.pop_last()?;
        if bucket.is_empty() {
            self.buckets.remove(&rank);
        }
        let item = self.items.remove(&id)?;
        self.active_fps.remove(&item.fp);
        self.completed_fps.insert(item.fp);
        Some(item)
    }

    #[cfg(test)]
    fn submit_scored_f2(&mut self, scheme: Scheme, t: f64) -> SubmitResult {
        let fp = scheme.fingerprint();
        let nnz = scheme_nnz(&scheme);
        self.observed_fps.insert(fp);
        if self.completed_fps.contains(&fp) || self.active_fps.contains(&fp) {
            return SubmitResult::Duplicate;
        }
        let prechecked = if scheme.ring == Ring::F2 && self.should_precheck_mod4(scheme.rank(), nnz) {
            Some(fmm::lift::general_mod4(&scheme))
        } else {
            None
        };
        self.insert_scored(scheme, t, fp, nnz, prechecked)
    }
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
        f3_quad: bool,
        lift_targets: Vec<(Format, usize)>,
    ) -> Self {
        std::fs::create_dir_all(dir.join("lifted")).unwrap_or_else(|e| die(e.to_string()));
        std::fs::create_dir_all(dir.join("mod4")).unwrap_or_else(|e| die(e.to_string()));
        let log = Arc::new(Mutex::new(
            std::fs::OpenOptions::new().create(true).append(true).open(dir.join("lift.jsonl")).unwrap_or_else(|e| die(e.to_string())),
        ));
        let shared = Arc::new((Mutex::new(HarvestQueue::with_limits(Self::PER_RANK, 64)), std::sync::Condvar::new()));
        let stats = Arc::new(Mutex::new(HarvesterStats::default()));
        let tested_by_rank = Arc::new(Mutex::new(std::collections::BTreeMap::<usize, [u64; 5]>::new()));
        let best_lifted = Arc::new(Mutex::new(None::<(usize, u64)>));
        // Per-(format, rank) quadratic step-2 rescue tracker: (tried, lifted).
        let quad_state = Arc::new(Mutex::new(std::collections::HashMap::<(Format, usize), (usize, usize)>::new()));
        // Per-(format, rank) disk-write budget to prevent inode exhaustion: (mod4_written, lifted_written, best_den, best_nnz).
        let write_state = Arc::new(Mutex::new(std::collections::HashMap::<(Format, usize), (usize, usize, u64, u32)>::new()));
        let targets = Arc::new(lift_targets);
        let worker_targets = targets.clone();
        let workers = (0..threads)
            .map(|_| {
                let (shared, log, dir, stats, by_rank, best_lifted, quad_state, write_state, targets) = (
                    shared.clone(),
                    log.clone(),
                    dir.clone(),
                    stats.clone(),
                    tested_by_rank.clone(),
                    best_lifted.clone(),
                    quad_state.clone(),
                    write_state.clone(),
                    worker_targets.clone(),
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
                        let HarvestItem { scheme: s, t, fp, prechecked_gen4 } = {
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
                                    let item = q.pop_next_from_rank(chosen_rank).unwrap();
                                    if q.closed { q.drain_left = q.drain_left.saturating_sub(1); }
                                    break item;
                                }
                                q = cv.wait(q).unwrap();
                            }
                        };
                        let t1 = Instant::now();
                        let name = format!("{}_r{}_{fp:016x}", s.fmt, s.rank());
                        if matches!(s.ring, Ring::F3 | Ring::F5) {
                            let r = fmm::f3lift::f3_support_lift_attempts(&s, hensel_attempts, f3_quad);
                            let any_mod_p2 = r.supp_mod9 || r.full_mod9;
                            if any_mod_p2 && allow_mod4(s.fmt, s.rank()) {
                                std::fs::write(dir.join("mod4").join(format!("{name}.scheme.txt")), s.to_text(&name, "fmm gpu f3 harvest"))
                                    .unwrap_or_else(|e| die(e.to_string()));
                            }
                            let cls_opt = r.rational.as_ref().and_then(|q| {
                                fmm::f3lift::verify_rational(&s, q).then(|| fmm::f3lift::classify_rational(q))
                            });
                            let is_zt = cls_opt == Some(fmm::f3lift::RationalClass::Ternary);
                            let is_z_only = cls_opt == Some(fmm::f3lift::RationalClass::Integer);
                            let is_q_only = cls_opt == Some(fmm::f3lift::RationalClass::Rational);
                            let is_z = is_zt || is_z_only;
                            let is_lifted = cls_opt.is_some();
                            let coeff_class_json = match cls_opt {
                                Some(cls) => format!("\"{}\"", cls.as_str()),
                                None => "null".to_string(),
                            };
                            if let (Some(q), Some(cls)) = (&r.rational, cls_opt) {
                                let eff_den = if is_z { 1 } else { r.max_den.unsigned_abs().max(1) };
                                Harvester::record_best_lift(&best_lifted, s.rank(), eff_den);
                                let q_nnz = q.iter().map(|t| t[0].iter().chain(&t[1]).chain(&t[2]).filter(|&&(p, _)| p != 0).count()).sum::<usize>() as u32;
                                if allow_lifted(s.fmt, s.rank(), eff_den, q_nnz) {
                                    let kind = match cls {
                                        fmm::f3lift::RationalClass::Ternary => "EXACT ZT",
                                        fmm::f3lift::RationalClass::Integer => "EXACT Z",
                                        fmm::f3lift::RationalClass::Rational => {
                                            if r.full_mod9 && !r.supp_mod9 { "EXACT Q (FULL-JAC)" } else { "EXACT Q" }
                                        }
                                    };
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
                                "{{\"t\":{t:.3},\"fingerprint\":\"{fp:016x}\",\"ring\":\"{}\",\"rank\":{},\"mod_p2\":{any_mod_p2},\"supp_mod9\":{},\"full_mod9\":{},\"lifted_steps\":{},\"step2_obs\":{obs_i64},\"exact_zt\":{is_zt},\"exact_z\":{is_z},\"coeff_class\":{coeff_class_json},\"lifted\":{is_lifted},\"max_den\":{},\"lift_ms\":{:.1}}}\n",
                                s.ring.name(), s.rank(), r.supp_mod9, r.full_mod9, r.lifted_steps, r.max_den,
                                t1.elapsed().as_secs_f64() * 1e3
                            );
                            {
                                use std::io::Write;
                                log.lock().unwrap().write_all(line.as_bytes()).unwrap_or_else(|e| die(e.to_string()));
                            }
                            let mut st = stats.lock().unwrap();
                            st.tested += 1;
                            st.general_mod4 += any_mod_p2 as u64;
                            st.ternary_mod4 += is_zt as u64;
                            st.lifted_zt += is_zt as u64;
                            st.lifted_z_only += is_z_only as u64;
                            st.lifted_q_only += is_q_only as u64;
                            st.lifted += is_lifted as u64;
                            let mut br = by_rank.lock().unwrap();
                            let e = br.entry(s.rank()).or_insert([0u64; 5]);
                            e[0] += 1;
                            e[1] += any_mod_p2 as u64;
                            e[2] += is_zt as u64;
                            e[3] += is_zt as u64;
                            e[4] += is_lifted as u64;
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
                            let (gen4, r, hj, obs_i64, hensel_den, hensel_cls, hdiag) = if ternary_only {
                                let r = fmm::lift::ternary_lift(&s2, budget, fp);
                                let (hj, obs_i64, hensel_den, hensel_cls, hdiag) = if r.mod4_consistent && r.lifted.is_none() && s2.rank() <= hensel_rank {
                                    let (out, diag) = fmm::lift::hensel_support_rational_diag(&s2, hensel_attempts, fp);
                                    let obs = match &out {
                                        fmm::lift::HenselOutcome::Stuck { obs, .. } => *obs as i64,
                                        _ => 0,
                                    };
                                    let (hensel_den, hensel_cls) = match &out {
                                        fmm::lift::HenselOutcome::Lifted { den, terms } => (Some(*den), Some(classify_f2_terms(terms))),
                                        _ => (None, None),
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
                                    (h, obs, hensel_den, hensel_cls, Some(diag))
                                } else {
                                    ("null".into(), -1, None, None, None)
                                };
                                (r.mod4_consistent, r, hj, obs_i64, hensel_den, hensel_cls, hdiag)
                            } else {
                                // v22: single-pass general_mod4_and_hensel (early-exits on step-1 mod4
                                // failure) avoids factorizing the full Jacobian twice when rank <=
                                // hensel_rank; schemes above hensel_rank use the fast mod-4 test only.
                                let (gen4, full, full_diag) = if prechecked_gen4 == Some(false) {
                                    (false, None, None)
                                } else if s2.rank() <= hensel_rank {
                                    let (g, h, hd) = fmm::lift::general_mod4_and_hensel_diag(&s2, hensel_attempts, fp);
                                    (g, Some(h), Some(hd))
                                } else {
                                    (fmm::lift::general_mod4(&s2), None, None)
                                };
                                // A ternary lift is a special 2-adic lift (d = sign bits on the support, 0
                                // elsewhere), so failing the general mod-4 test rules it out as well.
                                let r = if gen4 { fmm::lift::ternary_lift(&s2, budget, fp) } else { fmm::lift::LiftReport::default() };
                                let (hj, obs_i64, hensel_den, hensel_cls, hdiag) = match full {
                                    Some(h) if gen4 => {
                                        let mut chosen_diag = full_diag;
                                        // The support-preserving lift (small denominators) is only tried when the
                                        // support mod-4 test passed; otherwise the full-Jacobian outcome stands.
                                        let h = if !matches!(h, fmm::lift::HenselOutcome::Lifted { .. }) && r.mod4_consistent {
                                            let (sh, sd) = fmm::lift::hensel_support_rational_diag(&s2, hensel_attempts, fp);
                                            if matches!(sh, fmm::lift::HenselOutcome::Lifted { .. }) {
                                                chosen_diag = Some(sd);
                                                sh
                                            } else {
                                                h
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
                                        let (hensel_den, hensel_cls) = match &h {
                                            fmm::lift::HenselOutcome::Lifted { den, terms } => (Some(*den), Some(classify_f2_terms(terms))),
                                            _ => (None, None),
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
                                        (h, obs, hensel_den, hensel_cls, chosen_diag)
                                    }
                                    _ => ("null".into(), -1, None, None, full_diag),
                                };
                                (gen4, r, hj, obs_i64, hensel_den, hensel_cls, hdiag)
                            };
                            if let Some(den) = hensel_den {
                                Harvester::record_best_lift(&best_lifted, s2.rank(), den);
                            }
                            if (r.mod4_consistent || gen4) && allow_mod4(tgt_fmt, s2.rank()) {
                                std::fs::write(dir.join("mod4").join(format!("{name2}.scheme.txt")), s2.to_text(&name2, "fmm gpu harvest"))
                                    .unwrap_or_else(|e| die(e.to_string()));
                            }
                            if let Some(z) = &r.lifted {
                                Harvester::record_best_lift(&best_lifted, s2.rank(), 1);
                                if allow_lifted(tgt_fmt, s2.rank(), 1, scheme_nnz(z)) {
                                    eprintln!("[{t:9.3}s] LIFT: {name2} has a ternary lift over Z");
                                    std::fs::write(dir.join("lifted").join(format!("{name2}_zt.scheme.txt")), z.to_text(&format!("{name2}_zt"), "fmm gpu harvest + lift"))
                                        .unwrap_or_else(|e| die(e.to_string()));
                                }
                            }
                            let eff_cls = if r.lifted.is_some() {
                                Some(fmm::f3lift::RationalClass::Ternary)
                            } else {
                                hensel_cls
                            };
                            let is_zt = eff_cls == Some(fmm::f3lift::RationalClass::Ternary);
                            let is_z_only = eff_cls == Some(fmm::f3lift::RationalClass::Integer);
                            let is_q_only = eff_cls == Some(fmm::f3lift::RationalClass::Rational);
                            let lifted_any = eff_cls.is_some();
                            let coeff_class_json = match eff_cls {
                                Some(cls) => format!("\"{}\"", cls.as_str()),
                                None => "null".to_string(),
                            };
                            let (h_mode, h_branches, h_fail_step, h_deepest, h_exit) = hensel_diag_fields(hdiag.as_ref());
                            let line = format!(
                                "{{\"t\":{t:.3},\"format\":\"{tgt_fmt}\",\"fingerprint\":\"{fp:016x}\",\"rank\":{},\"general_mod4\":{gen4},\"hensel\":{hj},\"hensel_mode\":\"{h_mode}\",\"hensel_branches\":{h_branches},\"hensel_first_fail_step\":{h_fail_step},\"hensel_deepest_prec\":{h_deepest},\"hensel_early_exit\":\"{h_exit}\",\"obs\":{obs_i64},\"ternary_mod4\":{},\"vars\":{},\"dim\":{},\"hard_positions\":{},\"best_violations\":{},\"exhaustive\":{},\"coeff_class\":{coeff_class_json},\"lifted_zt\":{is_zt},\"lifted\":{lifted_any},\"lift_ms\":{:.1}}}\n",
                                s2.rank(), r.mod4_consistent, r.vars, r.dim, r.hard_positions,
                                if r.mod4_consistent { r.best_violations as i64 } else { -1 }, r.exhaustive,
                                t_tgt.elapsed().as_secs_f64() * 1e3
                            );
                            {
                                use std::io::Write;
                                log.lock().unwrap().write_all(line.as_bytes()).unwrap_or_else(|e| die(e.to_string()));
                            }
                            let mut st = stats.lock().unwrap();
                            st.tested += 1;
                            st.general_mod4 += gen4 as u64;
                            st.ternary_mod4 += r.mod4_consistent as u64;
                            st.lifted_zt += is_zt as u64;
                            st.lifted_z_only += is_z_only as u64;
                            st.lifted_q_only += is_q_only as u64;
                            st.lifted += lifted_any as u64;
                            let mut br = by_rank.lock().unwrap();
                            let e = br.entry(s2.rank()).or_insert([0u64; 5]);
                            e[0] += 1;
                            e[1] += gen4 as u64;
                            e[2] += r.mod4_consistent as u64;
                            e[3] += is_zt as u64;
                            e[4] += lifted_any as u64;
                        }
                    }
                })
            })
            .collect();
        Harvester { shared, workers, stats, tested_by_rank, best_lifted, targets }
    }

    fn record_best_lift(best_lifted: &Mutex<Option<(usize, u64)>>, rank: usize, den: u64) {
        let mut bl = best_lifted.lock().unwrap();
        match *bl {
            None => *bl = Some((rank, den)),
            Some((r, d)) if rank < r || (rank == r && den < d) => *bl = Some((rank, den)),
            _ => {}
        }
    }

    fn snapshot(&self) -> (HarvesterStats, u64, Option<(usize, u64)>, Vec<(usize, [u64; 5])>, u64) {
        let st = *self.stats.lock().unwrap();
        let bl = *self.best_lifted.lock().unwrap();
        let buckets = mv::snapshot_buckets(&self.tested_by_rank.lock().unwrap());
        let (queued, unique_obs) = {
            let q = self.shared.0.lock().unwrap();
            (q.items.len() as u64, q.observed_fps.len() as u64)
        };
        (st, unique_obs, bl, buckets, queued)
    }

    fn submit(&self, s: Scheme, t: f64) -> bool {
        self.submit_inner(s, t, false)
    }

    /// Durable submission for strict new-best schemes (bypasses full-queue rejection).
    fn submit_best(&self, s: Scheme, t: f64) -> bool {
        self.submit_inner(s, t, true)
    }

    /// Queue a scheme with liftability prioritization (`general_mod4` precheck under queue pressure,
    /// smallest `nnz`, and fingerprint deduplication). Evicts the lowest-priority queued item at the
    /// same rank when full and the incoming candidate scores strictly higher; evicted and rejected
    /// candidates remain retry-eligible.
    fn submit_inner(&self, s: Scheme, t: f64, is_best: bool) -> bool {
        let fp = s.fingerprint();
        let nnz = scheme_nnz(&s);
        let rank = s.rank();
        let need_mod4 = {
            let mut q = self.shared.0.lock().unwrap();
            q.observed_fps.insert(fp);
            if q.completed_fps.contains(&fp) || q.active_fps.contains(&fp) {
                drop(q);
                let mut st = self.stats.lock().unwrap();
                st.sampled += 1;
                st.in_window += 1;
                st.duplicate += 1;
                return false;
            }
            s.ring == Ring::F2 && q.should_precheck_mod4(rank, nnz)
        };
        let prechecked_gen4 = if need_mod4 {
            let mut any_applicable = false;
            let mut any_pass = false;
            for &(tgt_fmt, max_r) in self.targets.iter() {
                if rank <= max_r {
                    any_applicable = true;
                    let mut s2 = s.clone();
                    s2.fmt = tgt_fmt;
                    if fmm::lift::general_mod4(&s2) {
                        any_pass = true;
                        break;
                    }
                }
            }
            any_applicable.then_some(any_pass)
        } else {
            None
        };
        let (m, cv) = &*self.shared;
        let mut q = m.lock().unwrap();
        let res = q.insert_scored_mode(s, t, fp, nnz, prechecked_gen4, is_best);
        drop(q);
        let mut st = self.stats.lock().unwrap();
        st.sampled += 1;
        st.in_window += 1;
        match res {
            SubmitResult::Inserted => {
                st.admitted += 1;
                drop(st);
                cv.notify_one();
                true
            }
            SubmitResult::EvictedAndInserted => {
                st.admitted += 1;
                st.evicted += 1;
                drop(st);
                cv.notify_one();
                true
            }
            SubmitResult::Duplicate => {
                st.duplicate += 1;
                false
            }
            SubmitResult::RejectedFull => {
                st.rejected_full += 1;
                false
            }
        }
    }

    /// Stops: queued schemes of rank <= `keep_rank` are still tested, the rest are dropped (counted).
    fn finish(mut self, keep_rank: usize, drain: usize) -> (String, HarvesterStats, Option<(usize, u64)>, Vec<(usize, [u64; 5])>, u64) {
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
        self.stats.lock().unwrap().dropped_at_stop = self.shared.0.lock().unwrap().items.len() as u64;
        let (st, unique_obs, bl, rank_buckets, queued) = self.snapshot();
        let by_rank: Vec<String> = rank_buckets
            .iter()
            .map(|(r, e)| {
                format!(
                    "\"{r}\":{{\"tested\":{},\"general_mod4\":{},\"ternary_mod4\":{},\"lifted_zt\":{},\"lifted\":{}}}",
                    e[0], e[1], e[2], e[3], e[4]
                )
            })
            .collect();
        let skipped = st.rejected_full + st.duplicate;
        let json = format!(
            ",\"harvest_sampled\":{},\"harvest_in_window\":{},\"harvest_unique\":{unique_obs},\"harvest_admitted\":{},\"harvest_evicted\":{},\"harvest_rejected_full\":{},\"harvest_duplicate\":{},\"harvest_skipped\":{skipped},\"harvest_dropped_at_stop\":{},\"lift_tested\":{},\"general_mod4_pass\":{},\"ternary_mod4_pass\":{},\"lifted_zt\":{},\"lifted_z_only\":{},\"lifted_q_only\":{},\"lifted_q\":{},\"lifted\":{},\"lift_by_rank\":{{{}}}",
            st.sampled, st.in_window, st.admitted, st.evicted, st.rejected_full, st.duplicate,
            st.dropped_at_stop, st.tested, st.general_mod4, st.ternary_mod4,
            st.lifted_zt, st.lifted_z_only, st.lifted_q_only, st.lifted_q_only, st.lifted,
            by_rank.join(",")
        );
        (json, st, bl, rank_buckets, queued)
    }
}

#[cfg(feature = "gpu")]
fn classify_f2_terms(terms: &[[Vec<(i64, u64)>; 3]]) -> fmm::f3lift::RationalClass {
    let mut converted = Vec::with_capacity(terms.len());
    for term in terms {
        let mut out: [Vec<(i64, i64)>; 3] = Default::default();
        for (dst, src) in out.iter_mut().zip(term) {
            for &(n, d) in src {
                let Ok(di) = i64::try_from(d) else {
                    return fmm::f3lift::RationalClass::Rational;
                };
                dst.push((n, di));
            }
        }
        converted.push(out);
    }
    fmm::f3lift::classify_rational(&converted)
}

#[cfg(feature = "gpu")]
fn hensel_diag_fields(diag: Option<&fmm::lift::HenselDiag>) -> (&'static str, u32, String, u32, &'static str) {
    match diag {
        Some(d) => (
            if d.support_only { "support" } else { "full" },
            d.branches_tried,
            d.first_failure_step.map_or("null".to_string(), |s| s.to_string()),
            d.deepest_precision,
            d.early_exit_reason,
        ),
        None => ("none", 0, "null".to_string(), 0, "none"),
    }
}

/// Hensel outcome as a JSON value; a rational lift is also written to `dir/name_q.txt` if given.
fn hensel_json_diag(s: &Scheme, dir: Option<&std::path::Path>, name: &str, support_only: bool, attempts: u32) -> (String, fmm::lift::HenselDiag) {
    use fmm::lift::HenselOutcome::*;
    let (out, diag) = if support_only {
        fmm::lift::hensel_support_rational_diag(s, attempts, s.fingerprint())
    } else {
        let (so, sd) = fmm::lift::hensel_support_rational_diag(s, attempts, s.fingerprint());
        match so {
            ok @ Lifted { .. } => (ok, sd),
            _ => fmm::lift::hensel_rational_diag(s, attempts, s.fingerprint()),
        }
    };
    (hensel_outcome_json(s, out, dir, name), diag)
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
    return_sample: bool,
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
    f3_quad: bool,
    lift_as: Vec<(Format, Option<usize>)>,
    trace: Option<std::path::PathBuf>,
    trace_sample: usize,
    #[cfg(feature = "gpu")]
    save_best: bool,
    #[cfg(feature = "gpu")]
    mv_spool: Option<std::path::PathBuf>,
    #[cfg(feature = "gpu")]
    mv_id: Option<String>,
    #[cfg(feature = "gpu")]
    mv_title: Option<String>,
    #[cfg(feature = "gpu")]
    mv_ref_zt: Option<usize>,
    #[cfg(feature = "gpu")]
    no_mv: bool,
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
        return_sample: false,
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
        f3_quad: false,
        lift_as: Vec::new(),
        trace: None,
        trace_sample: 32,
        #[cfg(feature = "gpu")]
        save_best: false,
        #[cfg(feature = "gpu")]
        mv_spool: None,
        #[cfg(feature = "gpu")]
        mv_id: None,
        #[cfg(feature = "gpu")]
        mv_title: None,
        #[cfg(feature = "gpu")]
        mv_ref_zt: None,
        #[cfg(feature = "gpu")]
        no_mv: false,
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
            "--lns" => o.params.lns = true,
            "--lahc" => o.params.lahc = true,
            "--tabu" => o.params.tabu = true,
            "--seed" => o.seed = num(val()),
            "--chunk" => o.chunk = num(val()),
            "--walks" => o.walks = num(val()) as u32,
            "--plus-denom" => o.plus_denom = num(val()) as u32,
            "--launch-steps" => o.launch_steps = num(val()),
            "--launch-ramp" => o.launch_ramp = num(val()),
            "--launches" => o.max_launches = num(val()),
            "--flags" => o.flags = num(val()) as u32,
            "--seeded-place" => o.flags |= 1u32 << 22,
            "--all-slot-group" => o.flags |= 1u32 << 23,
            "--ext-witness-plus" => o.flags |= 1u32 << 24,
            "--priority1" => o.flags |= 16 | (1u32 << 22) | (1u32 << 23) | (1u32 << 24),
            "--return-sample" => {
                o.return_sample = true;
                o.flags |= 1u32 << 25;
            }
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
            "--f3-quad" => o.f3_quad = true,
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
            #[cfg(feature = "gpu")]
            "--mv-spool" => o.mv_spool = Some(val().into()),
            #[cfg(feature = "gpu")]
            "--mv-id" => o.mv_id = Some(val()),
            #[cfg(feature = "gpu")]
            "--mv-title" => o.mv_title = Some(val()),
            #[cfg(feature = "gpu")]
            "--mv-ref-zt" => o.mv_ref_zt = Some(num(val()) as usize),
            #[cfg(feature = "gpu")]
            "--no-mv" => o.no_mv = true,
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
        total.lns_attempts += s.lns_attempts;
        total.lns_accepts += s.lns_accepts;
        total.lahc_rejects += s.lahc_rejects;
        total.tabu_rejects += s.tabu_rejects;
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
            let mut f3_quad = false;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--out" { out_dir = Some(args[i + 1].clone()); i += 2; }
                else if args[i] == "--attempts" {
                    attempts = args[i + 1].parse().unwrap_or_else(|e| die(format!("--attempts: {e}")));
                    i += 2;
                }
                else if args[i] == "--f3-quad" {
                    f3_quad = true;
                    i += 1;
                }
                else { files.push(args[i].clone()); i += 1; }
            }
            for f in &files {
                let text = std::fs::read_to_string(f).unwrap_or_else(|e| die(format!("{f}: {e}")));
                let s = Scheme::parse(&text).and_then(|s| s.verify().map(|_| s)).unwrap_or_else(|e| die(format!("{f}: {e}")));
                if !matches!(s.ring, Ring::F3 | Ring::F5) { die(format!("{f}: lift-f3 needs an F3 or F5 scheme")); }
                let t0 = Instant::now();
                let res = fmm::f3lift::f3_support_lift_attempts(&s, attempts, f3_quad);
                if let (Some(q), Some(dir)) = (&res.rational, &out_dir) {
                    std::fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("{dir}: {e}")));
                    let name = format!("{}_r{}_{:016x}_q", s.fmt, s.rank(), s.fingerprint());
                    let txt = fmm::f3lift::format_rational_scheme(&s, q, &name);
                    std::fs::write(format!("{dir}/{name}.txt"), txt).unwrap_or_else(|e| die(e.to_string()));
                }
                let obs_i64 = if res.step2_obs == usize::MAX { -1 } else { res.step2_obs as i64 };
                let coeff_class_json = match &res.rational {
                    Some(q) => format!("\"{}\"", fmm::f3lift::classify_rational(q).as_str()),
                    None => "null".to_string(),
                };
                println!(
                    "{{\"file\":\"{f}\",\"format\":\"{}\",\"rank\":{},\"supp_mod9\":{},\"full_mod9\":{},\"lifted_steps\":{},\"step2_obs\":{obs_i64},\"exact_zt\":{},\"exact_z\":{},\"coeff_class\":{coeff_class_json},\"lifted\":{},\"max_den\":{},\"recon_fails\":{},\"verify_failed\":{},\"seconds\":{:.3}}}",
                    s.fmt, s.rank(), res.supp_mod9, res.full_mod9, res.lifted_steps, res.exact_zt, res.exact_z, res.rational.is_some(), res.max_den, res.recon_fails, res.verify_failed, t0.elapsed().as_secs_f64()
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
                let (hj, hdiag) = if hensel && g {
                    if let Some(dir) = &out { std::fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("{dir}: {e}"))); }
                    let (h, hd) = hensel_json_diag(&s, out.as_deref().map(std::path::Path::new), &format!("{}_r{}_{:016x}", s.fmt, s.rank(), s.fingerprint()), ternary_only, attempts);
                    (h, Some(hd))
                } else { ("null".into(), None) };
                let (h_mode, h_branches, h_fail_step, h_deepest, h_exit) = match hdiag.as_ref() {
                    Some(d) => (
                        if d.support_only { "support" } else { "full" },
                        d.branches_tried,
                        d.first_failure_step.map_or("null".to_string(), |st| st.to_string()),
                        d.deepest_precision,
                        d.early_exit_reason,
                    ),
                    None => ("none", 0, "null".to_string(), 0, "none"),
                };
                println!(
                    "{{\"file\":\"{f}\",\"format\":\"{}\",\"rank\":{},\"general_mod4\":{g},\"hensel\":{hj},\"hensel_mode\":\"{h_mode}\",\"hensel_branches\":{h_branches},\"hensel_first_fail_step\":{h_fail_step},\"hensel_deepest_prec\":{h_deepest},\"hensel_early_exit\":\"{h_exit}\",\"ternary_mod4\":{},\"vars\":{},\"equations\":{},\"dim\":{},\"hard_positions\":{},\"best_violations\":{},\"exhaustive\":{},\"lifted\":{},\"seconds\":{:.3}}}",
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
                        let p = WalkParams { probes: 64, plateau: u64::MAX, slack: 0, ..WalkParams::default() };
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
                        let p = WalkParams { probes: 16, plateau: 1000, slack: 2, ..WalkParams::default() };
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
            let guided = o.params.lns || o.params.lahc || o.params.tabu;
            let mode_str = if guided {
                format!(" lns={} lahc={} tabu={}", o.params.lns, o.params.lahc, o.params.tabu)
            } else {
                String::new()
            };
            eprintln!(
                "{cmd}: format {} start rank {} threads {} target {} probes {} plateau {} slack {} seed {:#x}{mode_str}",
                start.fmt, start.rank(), o.threads, o.target, o.params.probes, o.params.plateau, o.params.slack, o.seed
            );
            let (best, st, el) = search(&start, &o, record);
            let fps = st.flips as f64 / el;
            let guided_json = if guided {
                format!(
                    ",\"lns\":{},\"lahc\":{},\"tabu\":{},\"lns_attempts\":{},\"lns_accepts\":{},\"lahc_rejects\":{},\"tabu_rejects\":{}",
                    o.params.lns, o.params.lahc, o.params.tabu, st.lns_attempts, st.lns_accepts, st.lahc_rejects, st.tabu_rejects
                )
            } else {
                String::new()
            };
            println!(
                "{{\"cmd\":\"{cmd}\",\"format\":\"{}\",\"start_rank\":{},\"best_rank\":{},\"threads\":{},\"seconds\":{:.3},\
\"flips\":{},\"flips_per_s\":{:.0},\"flips_per_s_per_thread\":{:.0},\"probe_misses\":{},\"reductions\":{},\"plus\":{},\"resets\":{}{guided_json}}}",
                start.fmt, start.rank(), best, o.threads, el, st.flips, fps, fps / o.threads as f64,
                st.probe_misses, st.reductions, st.plus, st.resets
            );
        }
        #[cfg(feature = "gpu")]
        "gpu" => gpu_main(&args[2..]),
        _ => die("usage: fmm verify|naive|walk|bench|gpu ... (see source header)"),
    }
}

/// Deterministic 128-bit FNV-1a hash of canonical sorted F2 terms (for fast cross-block dedup logs).
#[cfg(feature = "gpu")]
fn canon_hash128(canon: &[[u128; 3]]) -> (u64, u64) {
    const P: u64 = 0x0000_0100_0000_01b3;
    let mut h0 = 0xcbf2_9ce4_8422_2325u64;
    let mut h1 = 0x8422_2325_cbf2_9ce4u64;
    for t in canon {
        for &w in t {
            for b in w.to_le_bytes() {
                h0 ^= b as u64;
                h0 = h0.wrapping_mul(P);
                h1 ^= (b as u64).wrapping_add(0x9e);
                h1 = h1.wrapping_mul(P);
                h1 = h1.rotate_left(7);
            }
        }
    }
    (h0, h1)
}

#[cfg(feature = "gpu")]
struct ReturnSamplerState {
    queue: std::collections::VecDeque<(i32, Scheme, f64)>,
    closed: bool,
    start_canon: std::collections::HashSet<Vec<[u128; 3]>>,
    seen_canon: std::collections::HashSet<Vec<[u128; 3]>>,
    invalid: u64,
    invalid_msg: Option<String>,
    same_as_start: u64,
    novel_unique: u64,
    sign_consistent_unique: u64,
    verify_cpu_s: f64,
    unfinished_queued: u64,
    writer: Option<std::io::BufWriter<std::fs::File>>,
}

#[cfg(feature = "gpu")]
struct ReturnSampler {
    shared: Arc<(Mutex<ReturnSamplerState>, std::sync::Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "gpu")]
impl ReturnSampler {
    fn new(
        threads: usize,
        start_canon: std::collections::HashSet<Vec<[u128; 3]>>,
        out_dir: Option<&std::path::Path>,
    ) -> Self {
        let writer = out_dir.map(|d| {
            let p = d.join("returns.jsonl");
            let f = std::fs::File::create(&p).unwrap_or_else(|e| die(format!("{}: {e}", p.display())));
            std::io::BufWriter::new(f)
        });
        let shared = Arc::new((
            Mutex::new(ReturnSamplerState {
                queue: std::collections::VecDeque::new(),
                closed: false,
                start_canon,
                seen_canon: std::collections::HashSet::new(),
                invalid: 0,
                invalid_msg: None,
                same_as_start: 0,
                novel_unique: 0,
                sign_consistent_unique: 0,
                verify_cpu_s: 0.0,
                unfinished_queued: 0,
                writer,
            }),
            std::sync::Condvar::new(),
        ));
        let n_workers = threads.clamp(1, 2);
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let sh = shared.clone();
            workers.push(std::thread::spawn(move || {
                loop {
                    let item = {
                        let (m, cv) = &*sh;
                        let mut st = m.lock().unwrap();
                        loop {
                            if let Some(it) = st.queue.pop_front() {
                                break Some(it);
                            }
                            if st.closed {
                                break None;
                            }
                            st = cv.wait(st).unwrap();
                        }
                    };
                    let Some((walk, sch, el_ret)) = item else {
                        break;
                    };
                    let tv = Instant::now();
                    if let Err(e) = sch.verify() {
                        let mut st = sh.0.lock().unwrap();
                        st.invalid += 1;
                        st.invalid_msg.get_or_insert_with(|| format!("walk {walk}: {e}"));
                        continue;
                    }
                    let canon = canonical_f2_terms(&sch);
                    let (ch0, ch1) = canon_hash128(&canon);
                    let is_novel = {
                        let mut st = sh.0.lock().unwrap();
                        if st.start_canon.contains(&canon) {
                            st.same_as_start += 1;
                            false
                        } else {
                            st.seen_canon.insert(canon)
                        }
                    };
                    if !is_novel {
                        continue;
                    }
                    let sc = if sch.ring == Ring::F2 {
                        fmm::lift::ternary_mod4_consistent(&sch)
                    } else {
                        false
                    };
                    let dt = tv.elapsed().as_secs_f64();
                    let mut st = sh.0.lock().unwrap();
                    st.novel_unique += 1;
                    if sc {
                        st.sign_consistent_unique += 1;
                    }
                    st.verify_cpu_s += dt;
                    if let Some(ref mut rw) = st.writer {
                        use std::io::Write;
                        let _ = writeln!(
                            rw,
                            "{{\"t\":{el_ret:.3},\"walk\":{walk},\"rank\":{},\"fp\":\"{:016x}\",\"canon128\":\"{ch0:016x}{ch1:016x}\",\"nnz\":{},\"sign_consistent\":{sc}}}",
                            sch.rank(),
                            sch.fingerprint(),
                            scheme_nnz(&sch)
                        );
                    }
                }
            }));
        }
        Self { shared, workers }
    }

    fn push_batch(&self, batch: Vec<(i32, Scheme)>, el_ret: f64) {
        if batch.is_empty() {
            return;
        }
        let (m, cv) = &*self.shared;
        let mut st = m.lock().unwrap();
        if let Some(ref msg) = st.invalid_msg {
            die(format!("BUG: return sample invalid ({msg})"));
        }
        for (walk, sch) in batch {
            st.queue.push_back((walk, sch, el_ret));
        }
        cv.notify_all();
    }

    fn finish_at_cutoff(mut self) -> (u64, u64, u64, u64, f64, u64) {
        {
            let (m, cv) = &*self.shared;
            let mut st = m.lock().unwrap();
            st.unfinished_queued = st.queue.len() as u64;
            st.queue.clear();
            st.closed = true;
            cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        let mut st = self.shared.0.lock().unwrap();
        if let Some(ref mut rw) = st.writer {
            use std::io::Write;
            let _ = rw.flush();
        }
        if let Some(ref msg) = st.invalid_msg {
            die(format!("BUG: return sample invalid ({msg})"));
        }
        (
            st.invalid,
            st.same_as_start,
            st.novel_unique,
            st.sign_consistent_unique,
            st.verify_cpu_s,
            st.unfinished_queued,
        )
    }
}

/// Canonical normalized term list for F2 schemes (sorted lexicographically).
#[cfg(feature = "gpu")]
fn canonical_f2_terms(s: &Scheme) -> Vec<[u128; 3]> {
    let mut v = s.terms.clone();
    v.sort_unstable();
    v
}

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
            o.f3_quad,
            lift_targets,
        )
    });
    let mut stopped = false;
    let t0 = Instant::now();
    let mut best = min_start_rank;
    let mut kernel_ms = 0f64;
    let mut last: fmm::gpu::GpuCounters;
    let mut launches = 0u64;
    let mut time_to_target = None;
    let mut pool_rng = fmm::rng::Rng::new(o.seed ^ 0x9001);
    let mut pool_copies = 0u64;
    let mut ret_events = 0u64;
    let mut ret_captured = 0u64;
    let mut ret_overflow = 0u64;
    let ret_sampler = o.return_sample.then(|| {
        let start_canon: std::collections::HashSet<Vec<[u128; 3]>> =
            starts.iter().map(canonical_f2_terms).collect();
        ReturnSampler::new(o.lift_threads, start_canon, o.out.as_deref())
    });
    let mv_pub = mv::resolve_spool(o.no_mv, o.mv_spool.as_deref(), o.seconds).and_then(|spool| {
        let exp_id = o
            .mv_id
            .as_deref()
            .map(mv::sanitize_id)
            .unwrap_or_else(|| mv::default_experiment_id(&start.fmt.to_string(), start.ring.name()));
        let title = o
            .mv_title
            .clone()
            .unwrap_or_else(|| format!("{} {} (r{} -> {})", start.fmt, start.ring.name(), min_start_rank, o.target));
        let session_id = std::env::var("A2_SESSION").ok().filter(|s| !s.trim().is_empty());
        let a2_run_id = std::env::var("A2_RUN_ID").ok().filter(|s| !s.trim().is_empty());
        let ref_zt = o
            .mv_ref_zt
            .or_else(|| std::env::var("MV_REF_ZT").ok().and_then(|v| v.trim().parse().ok()))
            .filter(|&r| r > 0);
        let effective_target = if o.target > 0 {
            o.target
        } else if harvest_cap > 0 {
            harvest_cap
        } else {
            min_start_rank.saturating_sub(1)
        };
        let pub_h = mv::MvPublisher::open(mv::MvRunMeta {
            spool: spool.clone(),
            experiment_id: exp_id,
            title,
            format: start.fmt.to_string(),
            ring: start.ring.name().to_string(),
            start_rank: min_start_rank,
            target_rank: effective_target,
            walks: o.walks as usize,
            slots: g.slots,
            flags: p.flags,
            slack: p.slack,
            seed: o.seed,
            budget_s: o.seconds,
            ref_zt,
            session_id,
            a2_run_id,
        });
        if let Some(ref ph) = pub_h {
            eprintln!("[mv] spool {} experiment {}", spool.display(), ph.experiment_id);
            ph.emit(mv::MvSample {
                status: "running",
                elapsed_s: 0.0,
                kernel_s: 0.0,
                mod_rank: best,
                lifted_rank: None,
                best_maxden: None,
                flips_per_s: None,
                interval_flips_per_s: None,
                flips_exact: 0,
                tested: 0,
                mod4_pass: 0,
                lifted: 0,
                resets: 0,
                harvest_queued: 0,
                rank_buckets: Vec::new(),
            });
        }
        pub_h
    });
    let mut last_mv_emit = Instant::now();
    let mut last_mv_flips = 0u64;
    let mut last_mv_k_ms = 0f64;
    let mut last_mv_mod_rank = best;
    let mut last_mv_lifted: Option<(usize, u64)> = None;
    let dup_mode = (p.flags & 524288u32) != 0;
    let delayed_reduce = (p.flags & 1048576u32) != 0;
    let base_orbit_sig = scheme_f3_orbit_sig(&start);
    let mut seen_orbits: std::collections::HashSet<[(usize, usize); 3]> = std::collections::HashSet::new();
    if delayed_reduce {
        seen_orbits.insert(base_orbit_sig);
        eprintln!("[orbit] base F3 sig={base_orbit_sig:?} (delayed_reduce=true, min_flips_above=40)");
    }
    let mut orbit_cursor = 0usize;
    let mut best_dup_sum = 0usize;
    let mut best_dup_sum_nnz = u32::MAX;
    let mut best_legs = 0usize;
    let mut best_legs_dup = 0usize;
    let mut best_max_d = start.rank();
    let mut best_max_d_dup = 0usize;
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
        if let Some(ref rs) = ret_sampler {
            let (ev, caps) = g.take_returns().unwrap_or_else(|e| die(format!("take_returns: {e}")));
            ret_events += ev as u64;
            ret_captured += caps.len() as u64;
            ret_overflow += ev.saturating_sub(caps.len()) as u64;
            rs.push_batch(caps, t0.elapsed().as_secs_f64());
        }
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
            for sch in g.all_schemes_ranked(false, o.harvest_min, harvest_cap).unwrap_or_else(|e| die(e)) {
                h.submit(sch, t0.elapsed().as_secs_f64());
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
            if dup_mode {
                best_dup_sum = 0;
                best_dup_sum_nnz = u32::MAX;
                best_max_d = best;
                best_max_d_dup = 0;
            }
            let el = t0.elapsed().as_secs_f64();
            eprintln!("[{el:9.3}s] walk {}: rank {best} (verified)", r.best_walk);
            if let Some(h) = &harvester
                && best <= harvest_cap
            {
                // Make sure every new best scheme is durably queued for lift testing, even if the bucket is full.
                h.submit_best(s.clone(), el);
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
        if dup_mode {
            let ranks = g.best_ranks().unwrap_or_else(|e| die(e));
            let scores = g.best_scores().unwrap_or_else(|e| die(e));
            let mut w_dup: Option<(usize, i32)> = None;
            let mut w_legs: Option<(usize, i32)> = None;
            for (wi, (&rk, &sc)) in ranks.iter().zip(scores.iter()).enumerate() {
                if rk as usize == best {
                    if (wi & 3) == 0 {
                        if w_dup.map_or(true, |b| sc > b.1) { w_dup = Some((wi, sc)); }
                    } else if w_legs.map_or(true, |b| sc > b.1) {
                        w_legs = Some((wi, sc));
                    }
                }
            }
            for wi in [w_dup.map(|x| x.0), w_legs.map(|x| x.0)].into_iter().flatten() {
                let s = g.best_scheme(wi as i32).unwrap_or_else(|e| die(e));
                if s.rank() == best && s.verify().is_ok() {
                    let d = scheme_d_triple(&s);
                    let dsum = d[0] + d[1] + d[2];
                    let dup_sum = (3 * s.rank()).saturating_sub(dsum);
                    let legs = usize::from(d[0] < s.rank())
                        + usize::from(d[1] < s.rank())
                        + usize::from(d[2] < s.rank());
                    let max_d = d[0].max(d[1]).max(d[2]);
                    let nnz = scheme_nnz(&s);
                    let el = t0.elapsed().as_secs_f64();
                    let c_tag = match legs {
                        3 => " [C=2]",
                        2 => " [C=3]",
                        1 => " [C=4]",
                        _ => "",
                    };
                    let mut saved = false;
                    if legs > best_legs || (legs == best_legs && dup_sum > best_legs_dup && legs > 0) {
                        best_legs = legs;
                        best_legs_dup = dup_sum;
                        eprintln!("[{el:9.3}s] LEGS={legs} r={best} d=({},{},{}) max_d={max_d} dup_sum={dup_sum} nnz={nnz} walk={wi}{c_tag}", d[0], d[1], d[2]);
                        if let Some(dir) = &o.out {
                            let name = format!("{}_r{best}_legs{legs}_dup{dup_sum}_d{}-{}-{}_nnz{nnz}", s.fmt, d[0], d[1], d[2]);
                            let src = format!("fmm gpu kDupBest legs={legs} dup_sum={dup_sum} d=({},{},{}) seed={:#x} walk={wi} t={el:.3}s", d[0], d[1], d[2], o.seed);
                            std::fs::write(dir.join(format!("{name}.scheme.txt")), s.to_text(&name, &src))
                                .unwrap_or_else(|e| die(e.to_string()));
                        }
                        saved = true;
                    }
                    if dup_sum > best_dup_sum || (dup_sum == best_dup_sum && nnz < best_dup_sum_nnz && dup_sum > 0) {
                        best_dup_sum = dup_sum;
                        best_dup_sum_nnz = nnz;
                        if !saved {
                            eprintln!("[{el:9.3}s] DUP_SUM={dup_sum} r={best} d=({},{},{}) legs={legs} max_d={max_d} nnz={nnz} walk={wi}{c_tag}", d[0], d[1], d[2]);
                        }
                        if let Some(dir) = &o.out {
                            let name = format!("{}_r{best}_dup{dup_sum}_d{}-{}-{}_nnz{nnz}", s.fmt, d[0], d[1], d[2]);
                            let src = format!("fmm gpu kDupBest dup_sum={dup_sum} legs={legs} d=({},{},{}) seed={:#x} walk={wi} t={el:.3}s", d[0], d[1], d[2], o.seed);
                            std::fs::write(dir.join(format!("{name}.scheme.txt")), s.to_text(&name, &src))
                                .unwrap_or_else(|e| die(e.to_string()));
                        }
                        saved = true;
                    }
                    if max_d < best_max_d || (max_d == best_max_d && dup_sum > best_max_d_dup && max_d < s.rank()) {
                        best_max_d = max_d;
                        best_max_d_dup = dup_sum;
                        if !saved {
                            eprintln!("[{el:9.3}s] MAX_D={max_d} r={best} d=({},{},{}) legs={legs} dup_sum={dup_sum} nnz={nnz} walk={wi}{c_tag}", d[0], d[1], d[2]);
                        }
                        if let Some(dir) = &o.out {
                            let name = format!("{}_r{best}_maxd{max_d}_d{}-{}-{}_nnz{nnz}", s.fmt, d[0], d[1], d[2]);
                            let src = format!("fmm gpu kDupBest max_d={max_d} legs={legs} dup_sum={dup_sum} d=({},{},{}) seed={:#x} walk={wi} t={el:.3}s", d[0], d[1], d[2], o.seed);
                            std::fs::write(dir.join(format!("{name}.scheme.txt")), s.to_text(&name, &src))
                                .unwrap_or_else(|e| die(e.to_string()));
                        }
                    }
                }
            }
            if delayed_reduce && seen_orbits.len() < 64 && !ranks.is_empty() {
                let batch = 256.min(ranks.len());
                for step_i in 0..batch {
                    let wi = (orbit_cursor + step_i) % ranks.len();
                    if ranks[wi] as usize != best { continue; }
                    let s = g.best_scheme(wi as i32).unwrap_or_else(|e| die(e));
                    if s.rank() != best { continue; }
                    let sig = scheme_f3_orbit_sig(&s);
                    if sig != base_orbit_sig && !seen_orbits.contains(&sig) && s.verify().is_ok() {
                        seen_orbits.insert(sig);
                        let nnz = scheme_nnz(&s);
                        let el = t0.elapsed().as_secs_f64();
                        eprintln!("[{el:9.3}s] NEW_ORBIT r={best} sig={sig:?} nnz={nnz} walk={wi}");
                        if let Some(dir) = &o.out {
                            let name = format!("{}_r{best}_orbit_{}-{}_{}-{}_{}-{}_nnz{nnz}", s.fmt, sig[0].0, sig[0].1, sig[1].0, sig[1].1, sig[2].0, sig[2].1);
                            let src = format!("fmm gpu kDelayedReduce NEW_ORBIT sig={sig:?} nnz={nnz} seed={:#x} walk={wi} t={el:.3}s", o.seed);
                            std::fs::write(dir.join(format!("{name}.scheme.txt")), s.to_text(&name, &src))
                                .unwrap_or_else(|e| die(e.to_string()));
                        }
                    }
                }
                orbit_cursor = (orbit_cursor + batch) % ranks.len();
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
        if let Some(ref ph) = mv_pub {
            let (hst, cur_bl, buckets, queued) = harvester
                .as_ref()
                .map_or(([0u64; 8], None, Vec::new(), 0), |h| {
                    let (st, _, bl, b, q) = h.snapshot();
                    (st.as_mv_array(), bl, b, q)
                });
            let since_emit = last_mv_emit.elapsed().as_secs_f64();
            let improved = best < last_mv_mod_rank || cur_bl != last_mv_lifted;
            if since_emit >= 30.0 || (improved && since_emit >= 2.0) {
                let el = t0.elapsed().as_secs_f64();
                let ks = kernel_ms / 1e3;
                let cum_fps = (ks > 0.0).then(|| last.flips as f64 / ks);
                let dk_s = (kernel_ms - last_mv_k_ms) / 1e3;
                let interval_fps = (dk_s > 0.0).then(|| last.flips.saturating_sub(last_mv_flips) as f64 / dk_s);
                ph.emit(mv::MvSample {
                    status: "running",
                    elapsed_s: el,
                    kernel_s: ks,
                    mod_rank: best,
                    lifted_rank: cur_bl.map(|x| x.0),
                    best_maxden: cur_bl.map(|x| x.1),
                    flips_per_s: cum_fps,
                    interval_flips_per_s: interval_fps,
                    flips_exact: last.flips,
                    tested: hst[2],
                    mod4_pass: hst[3],
                    lifted: hst[7],
                    resets: last.resets,
                    harvest_queued: queued,
                    rank_buckets: buckets,
                });
                last_mv_emit = Instant::now();
                last_mv_flips = last.flips;
                last_mv_k_ms = kernel_ms;
                last_mv_mod_rank = best;
                last_mv_lifted = cur_bl;
            }
        }
    }
    if let Some(mut tr) = trace {
        use std::io::Write;
        tr.line(format!(r#"{{"k":"end","t":{:.3},"l":{launches},"best":{best}}}"#, t0.elapsed().as_secs_f64()));
        tr.w.flush().unwrap_or_else(|e| die(format!("trace: {e}")));
    }
    let ret_stats = ret_sampler.map(|rs| rs.finish_at_cutoff());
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
    let (harvest_json, mv_hst_struct, mv_bl, mv_buckets, mv_queued) = harvester
        .map_or_else(|| (String::new(), HarvesterStats::default(), None, Vec::new(), 0), |h| h.finish(best, o.harvest_drain));
    let mv_hst = mv_hst_struct.as_mv_array();
    let el = t0.elapsed().as_secs_f64();
    let c = last;
    let ks = kernel_ms / 1e3;
    if let Some(ph) = mv_pub {
        let cum_fps = (ks > 0.0).then(|| c.flips as f64 / ks);
        let dk_s = (kernel_ms - last_mv_k_ms) / 1e3;
        let interval_fps = (dk_s > 0.0).then(|| c.flips.saturating_sub(last_mv_flips) as f64 / dk_s);
        ph.emit(mv::MvSample {
            status: if stopped { "interrupted" } else { "completed" },
            elapsed_s: el,
            kernel_s: ks,
            mod_rank: best,
            lifted_rank: mv_bl.map(|x| x.0),
            best_maxden: mv_bl.map(|x| x.1),
            flips_per_s: cum_fps,
            interval_flips_per_s: interval_fps,
            flips_exact: c.flips,
            tested: mv_hst[2],
            mod4_pass: mv_hst[3],
            lifted: mv_hst[7],
            resets: c.resets,
            harvest_queued: mv_queued,
            rank_buckets: mv_buckets,
        });
        ph.finish();
    }
    let ki = g.kernel_info();
    let return_json = if let Some((ret_invalid, ret_same_as_start, ret_novel_unique, ret_sign_consistent_unique, ret_verify_s, ret_unfinished_queued)) = ret_stats {
        let novel_ps = if el > 0.0 { ret_novel_unique as f64 / el } else { 0.0 };
        let sc_ps = if el > 0.0 { ret_sign_consistent_unique as f64 / el } else { 0.0 };
        format!(
            ",\"ret_events\":{ret_events},\"ret_captured\":{ret_captured},\"ret_overflow\":{ret_overflow},\"ret_unfinished_queued\":{ret_unfinished_queued},\"ret_invalid\":{ret_invalid},\"ret_same_as_start\":{ret_same_as_start},\"ret_novel_unique\":{ret_novel_unique},\"ret_sign_consistent_unique\":{ret_sign_consistent_unique},\"ret_novel_per_s\":{novel_ps:.3},\"ret_sign_consistent_per_s\":{sc_ps:.3},\"ret_verify_s\":{ret_verify_s:.6}"
        )
    } else {
        String::new()
    };
    println!(
        "{{\"cmd\":\"gpu\",\"ring\":\"{}\",\"format\":\"{}\",\"start_rank\":{},\"best_rank\":{},\"target\":{},\"time_to_target_s\":{},\"seconds\":{:.3},\
\"kernel_seconds\":{:.3},\"launches\":{},\"walks\":{},\"slots\":{},\"probes\":{},\"plateau\":{},\"plus_denom\":{},\"slack\":{},\"flags\":{},\"pool_delta\":{},\"pool_every\":{},\"islands\":{},\"pool_copies\":{},\"seed\":{},\
\"flips\":{},\"misses\":{},\"plus\":{},\"resets\":{},\"reductions\":{},\"groups\":{},\"dup_hits\":{},\"dup_max\":{},\"red_best\":{},\"flips_per_s\":{:.0},\"steps_per_s\":{:.0},\"stopped_by_file\":{stopped},\
\"regs\":{},\"blocks_per_sm\":{},\"warps_per_block\":{},\"sms\":{},\"smem_per_block\":{},\"waves\":{:.3}{harvest_json}{return_json}}}",
        start.ring.name(), start.fmt, start.rank(), best, o.target,
        time_to_target.map_or("null".to_string(), |t| format!("{t:.3}")),
        el, ks, launches, o.walks, g.slots, p.probes, p.plateau, p.plus_denom, p.slack, p.flags, o.pool_delta, o.pool_every, o.islands, pool_copies, o.seed,
        c.flips, c.misses, c.plus, c.resets, c.reductions, c.groups, c.dup_hits, c.dup_max, c.red_best,
        c.flips as f64 / ks, (c.flips + c.misses) as f64 / ks,
        ki[0], ki[1], ki[2], ki[3], ki[4],
        o.walks as f64 / (ki[1] * ki[2] * ki[3]).max(1) as f64
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harvest_queue_prioritizes_mod4_and_smallest_nnz_and_dedups() {
        let fmt = Format::new(3, 3, 3).unwrap();
        let naive = Scheme::naive(fmt); // rank 27, nnz 81, general_mod4 = true
        let mut w = Walker::new(&naive, 99);
        let mut best = w.terms.clone();
        let p = WalkParams { probes: 16, plateau: u64::MAX, slack: 0, ..WalkParams::default() };

        // Generate two distinct equal-rank (27) candidates with strictly larger nnz and general_mod4 = true.
        let mut heavier = Vec::new();
        for _ in 0..400 {
            w.run(1, &p, &mut best, 0, |_| {});
            if w.rank() == 27 {
                let s = w.scheme(fmt);
                let nnz = scheme_nnz(&s);
                if nnz > scheme_nnz(&naive)
                    && fmm::lift::general_mod4(&s)
                    && heavier.iter().all(|h: &Scheme| scheme_nnz(h) != nnz)
                {
                    heavier.push(s);
                    if heavier.len() == 2 {
                        break;
                    }
                }
            } else {
                w = Walker::new(&naive, 100 + w.stats.flips);
            }
        }
        assert_eq!(heavier.len(), 2, "expected two distinct heavier 3x3x3 rank-27 schemes");
        heavier.sort_by_key(scheme_nnz);
        let (mid_s, heavy_s) = (&heavier[0], &heavier[1]);
        assert!(scheme_nnz(&naive) < scheme_nnz(mid_s) && scheme_nnz(mid_s) < scheme_nnz(heavy_s));

        // 1) Tiered prioritization & full-queue eviction: mod4-pass (tier 2) > unchecked (tier 1) > mod4-fail (tier 0).
        let mut q = HarvestQueue::with_limits(2, 0);
        assert_eq!(
            q.insert_scored(heavy_s.clone(), 0.1, heavy_s.fingerprint(), scheme_nnz(heavy_s), Some(false)),
            SubmitResult::Inserted
        );
        // Duplicate fingerprint is rejected even if scored differently.
        assert_eq!(
            q.insert_scored(heavy_s.clone(), 0.2, heavy_s.fingerprint(), scheme_nnz(heavy_s), Some(true)),
            SubmitResult::Duplicate
        );
        assert_eq!(
            q.insert_scored(mid_s.clone(), 0.3, mid_s.fingerprint(), scheme_nnz(mid_s), None),
            SubmitResult::Inserted
        );
        // Queue is full (cap 2): another mod4-fail cannot evict unchecked `mid_s` or even `heavy_s` of equal/higher tier.
        assert_eq!(
            q.insert_scored(naive.clone(), 0.35, naive.fingerprint(), scheme_nnz(&naive), Some(false)),
            SubmitResult::EvictedAndInserted // smaller nnz in tier 0 evicts heavy_s in tier 0!
        );
        // Now queue holds (tier 0, naive) and (tier 1, mid_s); incoming tier 2 `heavy_s` evicts tier 0 `naive`.
        assert_eq!(
            q.insert_scored(heavy_s.clone(), 0.4, heavy_s.fingerprint(), scheme_nnz(heavy_s), Some(true)),
            SubmitResult::EvictedAndInserted
        );
        assert_eq!(q.items.len(), 2);
        let first = q.pop_next_from_rank(27).unwrap();
        assert_eq!(first.scheme.fingerprint(), heavy_s.fingerprint());
        assert_eq!(first.prechecked_gen4, Some(true));
        let second = q.pop_next_from_rank(27).unwrap();
        assert_eq!(second.scheme.fingerprint(), mid_s.fingerprint());
        assert!(q.pop_next_from_rank(27).is_none());

        // 2) End-to-end submit_scored_f2 triggers general_mod4 under watermark and pops smallest nnz first.
        let mut q2 = HarvestQueue::with_limits(2, 0);
        assert_eq!(q2.submit_scored_f2(heavy_s.clone(), 0.1), SubmitResult::Inserted);
        assert_eq!(q2.submit_scored_f2(mid_s.clone(), 0.2), SubmitResult::Inserted);
        assert_eq!(q2.submit_scored_f2(naive.clone(), 0.3), SubmitResult::EvictedAndInserted);
        let p1 = q2.pop_next_from_rank(27).unwrap();
        assert_eq!(p1.scheme.fingerprint(), naive.fingerprint());
        assert_eq!(p1.prechecked_gen4, Some(true));
        let p2 = q2.pop_next_from_rank(27).unwrap();
        assert_eq!(p2.scheme.fingerprint(), mid_s.fingerprint());
    }

    #[test]
    fn parse_opts_handles_walk_guided_flags_and_preserves_defaults() {
        let base = parse_opts(&["--start".into(), "3x3x3".into()]);
        assert!(!base.params.lns && !base.params.lahc && !base.params.tabu);
        assert!(!base.f3_quad);

        let guided = parse_opts(&[
            "--start".into(), "3x3x3".into(),
            "--lns".into(), "--lahc".into(), "--tabu".into(),
            "--f3-quad".into(),
        ]);
        assert!(guided.params.lns && guided.params.lahc && guided.params.tabu);
        assert!(guided.f3_quad);
    }

    #[test]
    fn parse_opts_handles_priority1_and_return_sample_flags() {
        let base = parse_opts(&["--start".into(), "3x3x3".into()]);
        assert_eq!(base.flags, 1);
        assert!(!base.return_sample);

        let sp = parse_opts(&["--start".into(), "3x3x3".into(), "--seeded-place".into()]);
        assert_eq!(sp.flags, 1 | 4_194_304);
        assert!(!sp.return_sample);

        let ag = parse_opts(&["--start".into(), "3x3x3".into(), "--all-slot-group".into()]);
        assert_eq!(ag.flags, 1 | 8_388_608);
        assert!(!ag.return_sample);

        let ew = parse_opts(&["--start".into(), "3x3x3".into(), "--ext-witness-plus".into()]);
        assert_eq!(ew.flags, 1 | 16_777_216);
        assert!(!ew.return_sample);

        let p1 = parse_opts(&["--start".into(), "3x3x3".into(), "--priority1".into()]);
        assert_eq!(p1.flags, 1 | 16 | 4_194_304 | 8_388_608 | 16_777_216);
        assert!(!p1.return_sample);

        let rs = parse_opts(&["--start".into(), "3x3x3".into(), "--return-sample".into()]);
        assert_eq!(rs.flags, 1 | 33_554_432);
        assert!(rs.return_sample);

        let both = parse_opts(&["--start".into(), "3x3x3".into(), "--flags".into(), "199791".into(), "--return-sample".into()]);
        assert_eq!(both.flags, 199_791 | 33_554_432);
        assert!(both.return_sample);
    }

    #[test]
    fn harvest_queue_allows_retry_after_eviction_or_rejection() {
        let fmt = Format::new(2, 2, 2).unwrap();
        let s1 = Scheme::naive(fmt);
        let mut s2 = s1.clone();
        s2.terms[0][0] ^= 0b11;
        let mut s3 = s1.clone();
        s3.terms[1][0] ^= 0b11;
        let (fp1, fp2, fp3) = (101u64, 202u64, 303u64);

        let mut q = HarvestQueue::with_limits(1, 0);
        assert_eq!(q.insert_scored(s1.clone(), 0.1, fp1, 30, Some(false)), SubmitResult::Inserted);
        // Full queue rejects fp2, which MUST remain retry-eligible.
        assert_eq!(q.insert_scored(s2.clone(), 0.2, fp2, 40, Some(false)), SubmitResult::RejectedFull);
        // Higher-priority retry of fp2 evicts fp1; fp1 MUST remain retry-eligible.
        assert_eq!(q.insert_scored(s2.clone(), 0.3, fp2, 20, Some(true)), SubmitResult::EvictedAndInserted);
        // Evicted fp1 is NOT in completed_fps or active_fps.
        assert!(!q.completed_fps.contains(&fp1) && !q.active_fps.contains(&fp1));
        assert!(q.observed_fps.contains(&fp1) && q.observed_fps.contains(&fp2));
        // Pop fp2: NOW fp2 enters completed_fps and cannot be re-added.
        assert_eq!(q.pop_next_from_rank(s2.rank()).unwrap().fp, fp2);
        assert_eq!(q.insert_scored(s2, 0.4, fp2, 20, Some(true)), SubmitResult::Duplicate);
        // Evicted fp1 can now be re-admitted!
        assert_eq!(q.insert_scored(s1, 0.5, fp1, 30, Some(false)), SubmitResult::Inserted);
        // New-best bypass can admit fp3 even when full.
        assert_eq!(q.insert_scored_mode(s3, 0.6, fp3, 35, Some(false), true), SubmitResult::Inserted);
        assert_eq!(q.items.len(), 2);
    }
}
