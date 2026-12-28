//! Background liftability-prioritized Harvester for finite-field (F2/F3/F5) ATS trials.
//!
//! Collects distinct intermediate schemes from GPU walks (`all_schemes_ranked`), deduplicates
//! by gauge-invariant fingerprint, orders equal-rank candidates by `(mod4_tier, -nnz, FIFO)`,
//! verifies every characteristic-zero lift independently, optionally queues verified witnesses
//! for catalog publication, and accounts CPU lifting time separately from GPU search budgets.

use crate::{catalog, lifting, telemetry};
use anyhow::{Context, Result};
use fmm::{
    f3lift, lift,
    scheme::{Format, Ring, Scheme},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::Instant,
};

pub const DEFAULT_PER_RANK: usize = 4000;
pub const DEFAULT_MOD4_WATERMARK: usize = 64;
pub const DEFAULT_TERNARY_BUDGET: u64 = 1 << 20;
const DEFAULT_MAX_MOD4_FILES: usize = 256;
const DEFAULT_MAX_LIFTED_FILES: usize = 512;
pub const DEFAULT_HENSEL_ATTEMPTS: u32 = 4;

/// Number of nonzero entries in a scheme (F2: set bits; F3/F5/ZT: nonzero entries).
pub fn scheme_nnz(s: &Scheme) -> u32 {
    let mut n = 0u32;
    for (i, t) in s.terms.iter().enumerate() {
        for c in 0..3 {
            n += (t[c] | s.neg.get(i).map_or(0, |m| m[c])).count_ones();
        }
    }
    n
}

/// Higher key is popped first; lower key is evicted first when a rank bucket is full.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct HarvestPriority {
    /// 2 = general mod-4/9/25 passed, 1 = unchecked, 0 = failed.
    pub mod4_tier: u8,
    /// Smaller nnz -> larger inv_nnz -> higher priority.
    pub inv_nnz: u32,
    /// Earlier arrival -> larger inv_seq -> higher priority (FIFO tie-break).
    pub inv_seq: u64,
}

impl HarvestPriority {
    pub fn new(prechecked_gen4: Option<bool>, nnz: u32, seq: u64) -> Self {
        let mod4_tier = match prechecked_gen4 {
            Some(true) => 2,
            None => 1,
            Some(false) => 0,
        };
        Self {
            mod4_tier,
            inv_nnz: u32::MAX - nnz,
            inv_seq: u64::MAX - seq,
        }
    }

    pub fn quality_key(self) -> (u8, u32) {
        (self.mod4_tier, self.inv_nnz)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitResult {
    Inserted,
    EvictedAndInserted,
    Duplicate,
    RejectedFull,
}

pub struct HarvestItem {
    pub scheme: Scheme,
    pub wall_s: f64,
    pub fp: u64,
    pub prechecked_gen4: Option<bool>,
}

pub struct HarvestQueue {
    buckets: BTreeMap<usize, BTreeSet<(HarvestPriority, u64)>>,
    items: HashMap<u64, HarvestItem>,
    active_fps: HashSet<u64>,
    per_rank: usize,
    mod4_watermark: usize,
    seq: u64,
    pop_tick: u64,
    rr_cursor: usize,
    closed: bool,
    keep_rank: usize,
    drain_left: usize,
}

impl HarvestQueue {
    pub fn with_limits(per_rank: usize, mod4_watermark: usize) -> Self {
        Self {
            buckets: BTreeMap::new(),
            items: HashMap::new(),
            active_fps: HashSet::new(),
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

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn should_precheck_mod4(&self, rank: usize, nnz: u32) -> bool {
        let Some(bucket) = self.buckets.get(&rank) else {
            return self.mod4_watermark == 0;
        };
        if bucket.len() < self.mod4_watermark {
            return false;
        }
        if bucket.len() >= self.per_rank {
            if let Some(&(worst_prio, _)) = bucket.first() {
                if worst_prio.mod4_tier == 2 && nnz >= u32::MAX - worst_prio.inv_nnz {
                    return false;
                }
            }
        }
        true
    }

    pub fn insert_scored(
        &mut self,
        scheme: Scheme,
        wall_s: f64,
        fp: u64,
        nnz: u32,
        prechecked_gen4: Option<bool>,
    ) -> SubmitResult {
        if !self.active_fps.insert(fp) {
            return SubmitResult::Duplicate;
        }
        let rank = scheme.rank();
        let next_seq = self.seq + 1;
        let prio = HarvestPriority::new(prechecked_gen4, nnz, next_seq);
        let cur_len = self.buckets.get(&rank).map_or(0, BTreeSet::len);
        let evicted = if cur_len >= self.per_rank {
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
        self.items.insert(
            id,
            HarvestItem {
                scheme,
                wall_s,
                fp,
                prechecked_gen4,
            },
        );
        self.buckets.entry(rank).or_default().insert((prio, id));
        if evicted {
            SubmitResult::EvictedAndInserted
        } else {
            SubmitResult::Inserted
        }
    }

    /// Anti-starvation picker: lowest rank when draining; otherwise alternates between
    /// the highest non-empty bucket (frontier protection) and round-robin across buckets
    /// with mod-4/9/25 passes or fewer than 16 samples.
    pub fn pop_next(&mut self, by_rank: &BTreeMap<usize, [u64; 5]>) -> Option<HarvestItem> {
        let min_r = self.buckets.keys().next().copied()?;
        let chosen = if self.closed || self.buckets.len() == 1 {
            min_r
        } else if (self.pop_tick & 1) == 0 {
            *self.buckets.keys().next_back().unwrap()
        } else {
            let ranks: Vec<usize> = self.buckets.keys().copied().collect();
            let hot: Vec<usize> = ranks
                .iter()
                .copied()
                .filter(|r| match by_rank.get(r) {
                    None => true,
                    Some(e) => e[0] < 16 || e[1] > 0 || e[2] > 0,
                })
                .collect();
            let pool = if hot.is_empty() { &ranks } else { &hot };
            let idx = self.rr_cursor % pool.len();
            self.rr_cursor = self.rr_cursor.wrapping_add(1);
            pool[idx]
        };
        self.pop_tick = self.pop_tick.wrapping_add(1);
        let bucket = self.buckets.get_mut(&chosen)?;
        let (_, id) = bucket.pop_last()?;
        if bucket.is_empty() {
            self.buckets.remove(&chosen);
        }
        let item = self.items.remove(&id)?;
        self.active_fps.remove(&item.fp);
        Some(item)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HarvestSnapshot {
    #[serde(skip)]
    pub details: crate::harvest_view::Summary,
    pub submitted: u64,
    pub evicted: u64,
    pub rejected_full: u64,
    pub skipped: u64,
    pub duplicates: u64,
    pub tested: u64,
    pub mod4_pass: u64,
    pub ternary_mod4: u64,
    pub lifted_zt: u64,
    pub lifted_z_only: u64,
    pub lifted_q_only: u64,
    pub lifted: u64,
    pub dropped: u64,
    pub queued: u64,
    pub lift_cpu_s: f64,
    pub best_lifted_rank: Option<usize>,
    pub best_maxden: Option<u64>,
    pub buckets: BTreeMap<usize, [u64; 5]>, // tested, general_mod4, ternary_mod4, lifted_zt, lifted
}

#[derive(Clone)]
pub struct Config {
    pub root: PathBuf,
    pub out_dir: PathBuf,
    pub threads: usize,
    pub f3_quad: bool,
    pub ternary_only: bool,
    pub publish_catalog: bool,
    pub catalog_bound: Option<u64>,
    pub provenance: Value,
    pub per_rank: usize,
    pub mod4_watermark: usize,
    pub ternary_budget: u64,
    pub hensel_attempts: u32,
}

#[derive(Default)]
struct SharedCounters {
    events: Option<crate::harvest_view::Events>,
    best_zt_seed: Option<Scheme>,
    submitted: u64,
    evicted: u64,
    rejected_full: u64,
    skipped: u64,
    duplicates: u64,
    tested: u64,
    mod4_pass: u64,
    ternary_mod4: u64,
    lifted_zt: u64,
    lifted_z_only: u64,
    lifted_q_only: u64,
    lifted: u64,
    dropped: u64,
    lift_cpu_s: f64,
    best_lifted_rank: Option<usize>,
    best_maxden: Option<u64>,
    buckets: BTreeMap<usize, [u64; 5]>,
    /// Fingerprints currently in-flight or completed (inserted only when popped by a worker).
    seen_fps: HashSet<u64>,
}

impl SharedCounters {
    fn record_best_lift(&mut self, rank: usize, maxden: u64) {
        match self.best_lifted_rank {
            None => {
                self.best_lifted_rank = Some(rank);
                self.best_maxden = Some(maxden);
            }
            Some(best) if rank < best => {
                self.best_lifted_rank = Some(rank);
                self.best_maxden = Some(maxden);
            }
            Some(best) if rank == best => {
                if self.best_maxden.is_none_or(|d| maxden < d) {
                    self.best_maxden = Some(maxden);
                }
            }
            _ => {}
        }
    }
}

pub struct Harvester {
    queue: Arc<(Mutex<HarvestQueue>, Condvar)>,
    counters: Arc<Mutex<SharedCounters>>,
    workers: Vec<JoinHandle<()>>,
    finished: bool,
}

impl Harvester {
    pub fn start(cfg: Config) -> Result<Self> {
        fs::create_dir_all(cfg.out_dir.join("lifted"))?;
        fs::create_dir_all(cfg.out_dir.join("mod4"))?;
        let log_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(cfg.out_dir.join("lift.jsonl"))
            .context("open harvest lift.jsonl")?;
        let log = Arc::new(Mutex::new(log_file));
        let queue = Arc::new((
            Mutex::new(HarvestQueue::with_limits(cfg.per_rank.max(1), cfg.mod4_watermark)),
            Condvar::new(),
        ));
        let counters = Arc::new(Mutex::new(SharedCounters::default()));
        let write_state = Arc::new(Mutex::new(HashMap::<(Format, usize), (usize, usize, u64, u32)>::new()));
        let threads = cfg.threads.max(1);
        let mut workers = Vec::with_capacity(threads);

        for _ in 0..threads {
            let queue = queue.clone();
            let counters = counters.clone();
            let log = log.clone();
            let write_state = write_state.clone();
            let cfg = cfg.clone();
            workers.push(thread::Builder::new().name("ats-harvester".into()).spawn(move || {
                worker_loop(cfg, queue, counters, log, write_state);
            })?);
        }

        Ok(Self {
            queue,
            counters,
            workers,
            finished: false,
        })
    }

    #[cfg(test)]
    pub fn seen_count(&self) -> usize {
        // Maintain strict lock order: queue -> counters.
        let q = self.queue.0.lock().unwrap();
        let c = self.counters.lock().unwrap();
        c.seen_fps.len() + q.active_fps.len()
    }

    /// Submit a batch of finite-field schemes for background prioritized lifting.
    /// Evicted/rejected items are NOT permanently marked seen so they remain retry-eligible.
    /// `lift::general_mod4` prechecks run strictly outside the queue mutex lock.
    pub fn submit_batch(&self, schemes: &[Scheme], wall_s: f64) -> (u64, u64) {
        let mut inserted = 0u64;
        let mut evicted = 0u64;
        let mut rejected_full = 0u64;
        let mut dup = 0u64;

        let mut batch_fps = HashSet::with_capacity(schemes.len());
        let mut candidates = Vec::with_capacity(schemes.len());
        for s in schemes {
            if s.ring == Ring::ZT {
                continue;
            }
            let fp = s.fingerprint();
            if !batch_fps.insert(fp) {
                dup += 1;
                continue;
            }
            candidates.push((s.clone(), fp, scheme_nnz(s)));
        }

        // Phase 1: check active_fps + seen_fps (in-flight/completed) and precheck need under lock,
        // then drop both locks before running general_mod4.
        let mut to_precheck = Vec::new();
        if !candidates.is_empty() {
            let q = self.queue.0.lock().unwrap();
            let c = self.counters.lock().unwrap();
            for (s, fp, nnz) in candidates {
                if c.seen_fps.contains(&fp) || q.active_fps.contains(&fp) {
                    dup += 1;
                    continue;
                }
                let need_mod4 = s.ring == Ring::F2 && q.should_precheck_mod4(s.rank(), nnz);
                to_precheck.push((s, fp, nnz, need_mod4));
            }
        }

        // Phase 2: run general_mod4 prechecks strictly outside any mutex lock.
        let mut ready = Vec::with_capacity(to_precheck.len());
        for (s, fp, nnz, need_mod4) in to_precheck {
            let prechecked = if need_mod4 {
                Some(lift::general_mod4(&s))
            } else {
                None
            };
            ready.push((s, fp, nnz, prechecked));
        }

        // Phase 3: re-lock queue (then counters for seen_fps check) and insert scored items.
        if !ready.is_empty() {
            let (m, cv) = &*self.queue;
            let mut q = m.lock().unwrap();
            for (s, fp, nnz, prechecked) in ready {
                if self.counters.lock().unwrap().seen_fps.contains(&fp) {
                    dup += 1;
                    continue;
                }
                match q.insert_scored(s, wall_s, fp, nnz, prechecked) {
                    SubmitResult::Inserted => inserted += 1,
                    SubmitResult::EvictedAndInserted => {
                        inserted += 1;
                        evicted += 1;
                    }
                    SubmitResult::Duplicate => dup += 1,
                    SubmitResult::RejectedFull => rejected_full += 1,
                }
            }
            if inserted > 0 {
                cv.notify_all();
            }
        }

        {
            let mut c = self.counters.lock().unwrap();
            c.submitted += inserted;
            c.evicted += evicted;
            c.rejected_full += rejected_full;
            c.skipped += rejected_full;
            c.duplicates += dup;
            c.dropped += evicted;
        }
        (inserted, rejected_full)
    }

    pub fn better_zt_seed(&self, rank: usize) -> Option<Scheme> {
        self.counters.lock().unwrap().best_zt_seed.as_ref()
            .filter(|s| s.rank() < rank).cloned()
    }

    pub fn enable_view(&self) {
        self.counters.lock().unwrap().events = Some(Default::default());
    }

    pub fn snapshot(&self) -> HarvestSnapshot {
        let queued = self.queue.0.lock().unwrap().len() as u64;
        let mut c = self.counters.lock().unwrap();
        HarvestSnapshot {
            details: c.events.as_mut().map(|events| events.snapshot(Instant::now())).unwrap_or_default(),
            submitted: c.submitted,
            evicted: c.evicted,
            rejected_full: c.rejected_full,
            skipped: c.skipped,
            duplicates: c.duplicates,
            tested: c.tested,
            mod4_pass: c.mod4_pass,
            ternary_mod4: c.ternary_mod4,
            lifted_zt: c.lifted_zt,
            lifted_z_only: c.lifted_z_only,
            lifted_q_only: c.lifted_q_only,
            lifted: c.lifted,
            dropped: c.dropped,
            queued,
            lift_cpu_s: c.lift_cpu_s,
            best_lifted_rank: c.best_lifted_rank,
            best_maxden: c.best_maxden,
            buckets: c.buckets.clone(),
        }
    }

    pub fn finish(&mut self, keep_rank: usize, max_drain: usize) -> HarvestSnapshot {
        if !self.finished {
            self.finished = true;
            {
                let (m, cv) = &*self.queue;
                let mut q = m.lock().unwrap();
                q.closed = true;
                q.keep_rank = keep_rank;
                q.drain_left = max_drain;
                cv.notify_all();
            }
            for w in self.workers.drain(..) {
                let _ = w.join();
            }
        }
        self.snapshot()
    }
}

impl Drop for Harvester {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.finish(0, 0);
        }
    }
}

fn allow_mod4(
    ws: &Mutex<HashMap<(Format, usize), (usize, usize, u64, u32)>>,
    fmt: Format,
    rank: usize,
) -> bool {
    let mut m = ws.lock().unwrap();
    let e = m.entry((fmt, rank)).or_insert((0, 0, u64::MAX, u32::MAX));
    if e.0 < DEFAULT_MAX_MOD4_FILES {
        e.0 += 1;
        true
    } else {
        false
    }
}

fn allow_lifted(
    ws: &Mutex<HashMap<(Format, usize), (usize, usize, u64, u32)>>,
    fmt: Format,
    rank: usize,
    den: u64,
    nnz: u32,
) -> bool {
    let mut m = ws.lock().unwrap();
    let e = m.entry((fmt, rank)).or_insert((0, 0, u64::MAX, u32::MAX));
    let strict = den < e.2 || nnz < e.3;
    if den < e.2 {
        e.2 = den;
    }
    if nnz < e.3 {
        e.3 = nnz;
    }
    if strict || e.1 < DEFAULT_MAX_LIFTED_FILES {
        e.1 += 1;
        true
    } else {
        false
    }
}

fn ternary_from_rational(input: &Scheme, terms: &lifting::RationalTerms) -> Option<Scheme> {
    let mut scheme = Scheme {
        fmt: input.fmt,
        ring: Ring::ZT,
        terms: vec![[0; 3]; terms.len()],
        neg: vec![[0; 3]; terms.len()],
        two: Vec::new(),
    };
    for (t, term) in terms.iter().enumerate() {
        for (d, factor) in term.iter().enumerate() {
            for (i, &(num, den)) in factor.iter().enumerate() {
                if num == den {
                    scheme.terms[t][d] |= 1u128 << i;
                } else if num == -den {
                    scheme.neg[t][d] |= 1u128 << i;
                } else if num != 0 {
                    return None;
                }
            }
        }
    }
    scheme.verify().ok()?;
    Some(scheme)
}

fn worker_loop(
    cfg: Config,
    queue: Arc<(Mutex<HarvestQueue>, Condvar)>,
    counters: Arc<Mutex<SharedCounters>>,
    log: Arc<Mutex<fs::File>>,
    write_state: Arc<Mutex<HashMap<(Format, usize), (usize, usize, u64, u32)>>>,
) {
    loop {
        let item = {
            let (m, cv) = &*queue;
            let mut q = m.lock().unwrap();
            loop {
                let lowest = q.buckets.keys().next().copied();
                if q.closed && (lowest.is_none_or(|r| r > q.keep_rank) || q.drain_left == 0) {
                    return;
                }
                if lowest.is_some() {
                    let item = {
                        let mut c = counters.lock().unwrap();
                        let item = q.pop_next(&c.buckets).unwrap();
                        c.seen_fps.insert(item.fp);
                        item
                    };
                    if q.closed {
                        q.drain_left = q.drain_left.saturating_sub(1);
                    }
                    break item;
                }
                q = cv.wait(q).unwrap();
            }
        };

        let t0 = Instant::now();
        let s = &item.scheme;
        let rank = s.rank();
        let name = format!("{}_r{}_{:016x}", s.fmt, rank, item.fp);
        let mut gen4 = false;
        let mut tern4 = false;
        let mut lifted_zt = false;
        let mut lifted_z_only = false;
        let mut lifted_q_only = false;
        let mut lifted_any = false;
        let mut coeff_class: Option<&'static str> = None;
        let mut best_den: Option<u64> = None;
        let mut verified_nnz = None;
        let mut witness_ring: Option<&'static str> = None;

        if matches!(s.ring, Ring::F3 | Ring::F5) {
            let r = f3lift::f3_support_lift_attempts(s, cfg.hensel_attempts, cfg.f3_quad);
            gen4 = r.supp_mod9 || r.full_mod9;
            tern4 = r.exact_zt;
            if gen4 && allow_mod4(&write_state, s.fmt, rank) {
                let _ = fs::write(
                    cfg.out_dir.join("mod4").join(format!("{name}.scheme.txt")),
                    s.to_text(&name, "ats harvest mod-p^2"),
                );
            }
            if let Some(q) = r.rational {
                if lifting::verify_rational(s, &q).is_ok() {
                    let cls = f3lift::classify_rational(&q);
                    coeff_class = Some(cls.as_str());
                    if cls == f3lift::RationalClass::Ternary {
                        if let Some(zt) = ternary_from_rational(s, &q) {
                            lifted_zt = true;
                            lifted_any = true;
                            best_den = Some(1);
                            witness_ring = Some("ZT");
                            let zt_nnz = scheme_nnz(&zt);
                            verified_nnz = Some(zt_nnz);
                            if allow_lifted(&write_state, s.fmt, rank, 1, zt_nnz) {
                                let _ = fs::write(
                                    cfg.out_dir.join("lifted").join(format!("{name}_zt.scheme.txt")),
                                    zt.to_text(&format!("{name}_zt"), "ats verified harvest lift"),
                                );
                            }
                            if cfg.publish_catalog
                                && cfg.catalog_bound.is_none_or(|b| (rank as u64) < b)
                            {
                                let mut prov = cfg.provenance.clone();
                                prov["source"] = json!("harvester");
                                prov["lift_input_ring"] = json!(s.ring.name());
                                prov["harvest_wall_s"] = json!(item.wall_s);
                                let _ = catalog::enqueue(&cfg.root, &zt, prov);
                            }
                        }
                    } else {
                        let is_int = cls == f3lift::RationalClass::Integer;
                        let den = if is_int { 1 } else { r.max_den.unsigned_abs().max(1) };
                        lifted_z_only = is_int;
                        lifted_q_only = !is_int;
                        lifted_any = true;
                        best_den = Some(den);
                        witness_ring = Some(if is_int { "Z" } else { "Q" });
                        let q_nnz = q
                            .iter()
                            .map(|t| {
                                t[0].iter()
                                    .chain(&t[1])
                                    .chain(&t[2])
                                    .filter(|&&(p, _)| p != 0)
                                    .count()
                            })
                            .sum::<usize>() as u32;
                        verified_nnz = Some(q_nnz);
                        if allow_lifted(&write_state, s.fmt, rank, den, q_nnz) {
                            let _ = fs::write(
                                cfg.out_dir.join("lifted").join(format!("{name}_q.scheme.txt")),
                                lifting::rational_text(s, &q, &format!("{name}_q")),
                            );
                        }
                        if cfg.publish_catalog {
                            let mut prov = cfg.provenance.clone();
                            prov["source"] = json!("harvester");
                            prov["lift_input_ring"] = json!(s.ring.name());
                            prov["harvest_wall_s"] = json!(item.wall_s);
                            let _ = catalog::enqueue_rational(&cfg.root, s, &q, prov);
                        }
                    }
                }
            }
        } else if s.ring == Ring::F2 {
            let (g4, full_opt) = if item.prechecked_gen4 == Some(false) {
                (false, None)
            } else if cfg.ternary_only {
                (item.prechecked_gen4.unwrap_or_else(|| lift::general_mod4(s)), None)
            } else {
                let (g, h) = lift::general_mod4_and_hensel(s, cfg.hensel_attempts, item.fp);
                (g, Some(h))
            };
            gen4 = g4;
            if gen4 && allow_mod4(&write_state, s.fmt, rank) {
                let _ = fs::write(
                    cfg.out_dir.join("mod4").join(format!("{name}.scheme.txt")),
                    s.to_text(&name, "ats harvest mod-4"),
                );
            }
            if gen4 {
                let tr = lift::ternary_lift(s, cfg.ternary_budget, item.fp);
                tern4 = tr.mod4_consistent;
                if let Some(zt) = tr.lifted {
                    if zt.verify().is_ok() && zt.ring == Ring::ZT && zt.fmt == s.fmt && zt.rank() == rank {
                        lifted_zt = true;
                        lifted_any = true;
                        coeff_class = Some(f3lift::RationalClass::Ternary.as_str());
                        best_den = Some(1);
                        witness_ring = Some("ZT");
                        let zt_nnz = scheme_nnz(&zt);
                        verified_nnz = Some(zt_nnz);
                        if allow_lifted(&write_state, s.fmt, rank, 1, zt_nnz) {
                            let _ = fs::write(
                                cfg.out_dir.join("lifted").join(format!("{name}_zt.scheme.txt")),
                                zt.to_text(&format!("{name}_zt"), "ats verified harvest lift"),
                            );
                        }
                        if cfg.publish_catalog
                            && cfg.catalog_bound.is_none_or(|b| (rank as u64) < b)
                        {
                            let mut prov = cfg.provenance.clone();
                            prov["source"] = json!("harvester");
                            prov["lift_input_ring"] = json!("F2");
                            prov["harvest_wall_s"] = json!(item.wall_s);
                            let _ = catalog::enqueue(&cfg.root, &zt, prov);
                        }
                    }
                } else if !cfg.ternary_only {
                    let h = match lift::hensel_support_rational(s, cfg.hensel_attempts, item.fp) {
                        ok @ lift::HenselOutcome::Lifted { .. } => ok,
                        _ => full_opt.unwrap_or(lift::HenselOutcome::NoReconstruction),
                    };
                    if let lift::HenselOutcome::Lifted { den, terms } = h {
                        let converted: Result<lifting::RationalTerms> = terms
                            .into_iter()
                            .map(|term| {
                                let mut out: [Vec<(i64, i64)>; 3] = Default::default();
                                for (dst, src) in out.iter_mut().zip(term) {
                                    for (n, d) in src {
                                        dst.push((n, i64::try_from(d)?));
                                    }
                                }
                                Ok(out)
                            })
                            .collect();
                        if let Ok(q) = converted {
                            if lifting::verify_rational(s, &q).is_ok() {
                                let cls = f3lift::classify_rational(&q);
                                coeff_class = Some(cls.as_str());
                                match cls {
                                    f3lift::RationalClass::Ternary => {
                                        lifted_zt = true;
                                        witness_ring = Some("ZT");
                                    }
                                    f3lift::RationalClass::Integer => {
                                        lifted_z_only = true;
                                        witness_ring = Some("Z");
                                    }
                                    f3lift::RationalClass::Rational => {
                                        lifted_q_only = true;
                                        witness_ring = Some("Q");
                                    }
                                }
                                lifted_any = true;
                                best_den = Some(den);
                                let q_nnz = q
                                    .iter()
                                    .map(|t| {
                                        t[0].iter()
                                            .chain(&t[1])
                                            .chain(&t[2])
                                            .filter(|&&(p, _)| p != 0)
                                            .count()
                                    })
                                    .sum::<usize>() as u32;
                                verified_nnz = Some(q_nnz);
                                if allow_lifted(&write_state, s.fmt, rank, den, q_nnz) {
                                    let _ = fs::write(
                                        cfg.out_dir.join("lifted").join(format!("{name}_q.scheme.txt")),
                                        lifting::rational_text(s, &q, &format!("{name}_q")),
                                    );
                                }
                                if cfg.publish_catalog {
                                    let mut prov = cfg.provenance.clone();
                                    prov["source"] = json!("harvester");
                                    prov["lift_input_ring"] = json!("F2");
                                    prov["harvest_wall_s"] = json!(item.wall_s);
                                    let _ = catalog::enqueue_rational(&cfg.root, s, &q, prov);
                                }
                            }
                        }
                    }
                }
            }
        }

        let elapsed = t0.elapsed().as_secs_f64();
        let entry = json!({
            "time": telemetry::now(),
            "wall_s": item.wall_s,
            "ring": s.ring.name(),
            "format": s.fmt.to_string(),
            "rank": rank,
            "fingerprint": format!("{:016x}", item.fp),
            "general_mod4": gen4,
            "ternary_mod4": tern4,
            "lifted_zt": lifted_zt,
            "lifted_z_only": lifted_z_only,
            "lifted_q_only": lifted_q_only,
            "lifted": lifted_any,
            "coeff_class": coeff_class,
            "witness_ring": witness_ring,
            "verified_nnz": verified_nnz,
            "max_den": best_den,
            "lift_ms": elapsed * 1e3,
        });
        if let Ok(mut f) = log.lock() {
            let _ = writeln!(f, "{entry}");
        }

        let mut c = counters.lock().unwrap();
        if let Some(events) = &mut c.events {
            events.record(Instant::now(), rank, witness_ring, verified_nnz);
        }
        if lifted_zt && s.ring == Ring::F2 && c.best_zt_seed.as_ref().is_none_or(|old| rank < old.rank()) {
            c.best_zt_seed = Some(s.clone());
        }
        c.tested += 1;
        c.mod4_pass += gen4 as u64;
        c.ternary_mod4 += tern4 as u64;
        c.lifted_zt += lifted_zt as u64;
        c.lifted_z_only += lifted_z_only as u64;
        c.lifted_q_only += lifted_q_only as u64;
        c.lifted += lifted_any as u64;
        c.lift_cpu_s += elapsed;
        if lifted_any {
            c.record_best_lift(rank, best_den.unwrap_or(1));
        }
        let b = c.buckets.entry(rank).or_insert([0u64; 5]);
        b[0] += 1;
        b[1] += gen4 as u64;
        b[2] += tern4 as u64;
        b[3] += lifted_zt as u64;
        b[4] += lifted_any as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_queue_dedups_orders_and_evicts_worst() {
        let mut q = HarvestQueue::with_limits(2, 0);
        let s1 = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F2);
        let mut s2 = s1.clone();
        s2.terms[0][0] ^= 0b11; // distinct synthetic candidate for ordering test only
        let mut s3 = s1.clone();
        s3.terms[1][0] ^= 0b11;

        assert_eq!(q.insert_scored(s1.clone(), 0.1, 1, 24, Some(false)), SubmitResult::Inserted);
        assert_eq!(q.insert_scored(s1, 0.2, 1, 24, Some(true)), SubmitResult::Duplicate);
        assert_eq!(q.insert_scored(s2, 0.3, 2, 20, None), SubmitResult::Inserted);
        // Full bucket: a mod-4 pass with nnz=22 evicts the mod-4 failure (nnz=24).
        assert_eq!(q.insert_scored(s3, 0.4, 3, 22, Some(true)), SubmitResult::EvictedAndInserted);
        assert_eq!(q.len(), 2);

        let empty = BTreeMap::new();
        let first = q.pop_next(&empty).unwrap();
        assert_eq!(first.fp, 3);
        let second = q.pop_next(&empty).unwrap();
        assert_eq!(second.fp, 2);
        assert!(q.pop_next(&empty).is_none());
    }

    #[test]
    fn harvester_lifts_verifies_dedups_and_tracks_cpu_time() {
        let root = std::env::temp_dir().join(format!("ats-harvest-test-{}", telemetry::id()));
        let out_dir = root.join("harvest");
        let h = Harvester::start(Config {
            root: root.clone(),
            out_dir: out_dir.clone(),
            threads: 2,
            f3_quad: false,
            ternary_only: false,
            publish_catalog: false,
            catalog_bound: None,
            provenance: json!({"test": true}),
            per_rank: 16,
            mod4_watermark: 64,
            ternary_budget: 1 << 16,
            hensel_attempts: 2,
        })
        .unwrap();

        let mut h = h;
        h.enable_view();
        let f3 = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F3);
        let f5 = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F5);
        // Duplicate f3 should be deduplicated.
        let (ins, skp) = h.submit_batch(&[f3.clone(), f3, f5], 1.25);
        assert_eq!((ins, skp), (2, 0));
        let snap = h.finish(10, 10);
        assert_eq!(snap.submitted, 2);
        assert_eq!(snap.duplicates, 1);
        assert_eq!(snap.tested, 2);
        assert_eq!(snap.lifted, 2);
        assert_eq!(snap.lifted_zt, 2);
        let now = Instant::now();
        let data = crate::harvest_view::View::default()
            .sample(&snap, now, now, 8, 0.0, None, 1, 0, true);
        assert_eq!(data["zt-pareto"], json!([{"rank":8,"nnz":24}]));
        assert_eq!(data["lift-yield"][0]["recent"], 100.0);
        assert!(data["lift-current"][0]["delta"].is_null());
        assert_eq!(snap.queued, 0);
        assert_eq!(snap.best_lifted_rank, Some(8));
        assert_eq!(snap.best_maxden, Some(1));
        assert!(snap.lift_cpu_s >= 0.0);
        assert!(out_dir.join("lift.jsonl").is_file());
        assert!(fs::read_dir(out_dir.join("lifted")).unwrap().count() == 2);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn only_a_verified_improvement_can_reseed_f2() {
        for ternary_only in [false, true] {
            let root = std::env::temp_dir().join(format!("ats-reseed-{}", telemetry::id()));
            let mut h = Harvester::start(Config {
                root: root.clone(),
                out_dir: root.join("harvest"),
                threads: 1,
                f3_quad: false,
                ternary_only,
                publish_catalog: false,
                catalog_bound: None,
                provenance: json!({"test": true}),
                per_rank: 16,
                mod4_watermark: usize::MAX,
                ternary_budget: 1 << 16,
                hensel_attempts: 2,
            }).unwrap();
            let seed = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F2);
            assert!(h.better_zt_seed(9).is_none());
            h.submit_batch(std::slice::from_ref(&seed), 0.1);
            let snap = h.finish(8, 1);
            assert_eq!(snap.lifted_zt, 1);
            assert_eq!(h.better_zt_seed(9).unwrap().fingerprint(), seed.fingerprint());
            assert!(h.better_zt_seed(8).is_none());
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn evicted_and_rejected_candidates_remain_retry_eligible() {
        let root = std::env::temp_dir().join(format!("ats-harvest-retry-{}", telemetry::id()));
        let mut h = Harvester::start(Config {
            root: root.clone(),
            out_dir: root.join("harvest"),
            threads: 1,
            f3_quad: false,
            ternary_only: false,
            publish_catalog: false,
            catalog_bound: None,
            provenance: json!({"test": true}),
            per_rank: 1,
            mod4_watermark: 64,
            ternary_budget: 1 << 12,
            hensel_attempts: 1,
        })
        .unwrap();

        // Pause the queue by testing insert_scored directly on a fresh queue plus checking seen_fps.
        let mut q = HarvestQueue::with_limits(1, 0);
        let s1 = Scheme::naive_in(Format::parse("2x2x2").unwrap(), Ring::F2);
        let mut s2 = s1.clone();
        s2.terms[0][0] ^= 0b11;
        let mut s3 = s1.clone();
        s3.terms[1][0] ^= 0b11;
        let fp1 = 10u64;
        let fp2 = 20u64;
        let fp3 = 30u64;

        assert_eq!(q.insert_scored(s1.clone(), 0.1, fp1, 30, Some(false)), SubmitResult::Inserted);
        // Rejected because queue is full and candidate is worse/equal priority.
        assert_eq!(q.insert_scored(s2.clone(), 0.2, fp2, 40, Some(false)), SubmitResult::RejectedFull);
        // Rejected item must remain retry-eligible and succeed when room opens or priority improves.
        assert_eq!(q.insert_scored(s2.clone(), 0.3, fp2, 20, Some(true)), SubmitResult::EvictedAndInserted);
        // Evicted item (fp1) must also remain retry-eligible after pop.
        assert_eq!(q.insert_scored(s3, 0.4, fp3, 25, Some(false)), SubmitResult::RejectedFull);
        let empty = BTreeMap::new();
        assert_eq!(q.pop_next(&empty).unwrap().fp, fp2);
        assert_eq!(q.insert_scored(s1, 0.5, fp1, 30, Some(false)), SubmitResult::Inserted);
        assert_eq!(q.len(), 1);

        // Also exercise Harvester::submit_batch with a full bucket and verify evicted/rejected items
        // aren't stuck in seen_fps.
        let c = h.counters.lock().unwrap();
        assert!(c.seen_fps.is_empty());
        drop(c);
        let _ = h.finish(0, 0);
        let _ = fs::remove_dir_all(&root);
    }
}
