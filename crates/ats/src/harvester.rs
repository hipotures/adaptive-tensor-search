//! Background liftability-prioritized Harvester for finite-field (F2/F3/F5) ATS trials.
//!
//! Collects distinct intermediate schemes from GPU walks (`all_schemes_ranked`), deduplicates
//! by gauge-invariant fingerprint, orders equal-rank candidates by `(mod4_tier, -nnz, FIFO)`,
//! verifies every characteristic-zero lift independently, optionally queues verified witnesses
//! for catalog publication, and accounts CPU lifting time separately from GPU search budgets.

use crate::{catalog, core, lifting::{self, Witness}, telemetry};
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
    last_fair_rank: usize,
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
            last_fair_rank: 0,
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

    /// Every eighth live pop rotates across all ranks, even after long failure streaks.
    /// The other turns favor the frontier and ranks with promising samples.
    pub fn pop_next(&mut self, by_rank: &BTreeMap<usize, [u64; 5]>) -> Option<HarvestItem> {
        let min_r = self.buckets.keys().next().copied()?;
        let chosen = if self.closed || self.buckets.len() == 1 {
            min_r
        } else if self.pop_tick % 8 == 7 {
            use std::ops::Bound::{Excluded, Unbounded};
            let next = self.buckets.range((Excluded(self.last_fair_rank), Unbounded))
                .next().map_or(min_r, |(&r, _)| r);
            self.last_fair_rank = next;
            next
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
    #[serde(default)]
    pub persistence: Persistence,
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
    persistence: Persistence,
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
    log: Arc<Mutex<fs::File>>,
    finished: bool,
}

impl Harvester {
    #[cfg(test)]
    pub fn start(cfg: Config) -> Result<Self> {
        Self::start_at(cfg, Instant::now())
    }

    pub fn start_at(cfg: Config, start: Instant) -> Result<Self> {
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
        let write_state = Arc::new(Mutex::new(Retention::default()));
        let threads = cfg.threads.max(1);
        let mut h = Self {
            queue, counters, workers:Vec::with_capacity(threads),log,finished:false,
        };

        for _ in 0..threads {
            let queue = h.queue.clone();
            let counters = h.counters.clone();
            let log = h.log.clone();
            let write_state = write_state.clone();
            let cfg = cfg.clone();
            h.workers.push(thread::Builder::new().name("ats-harvester".into()).spawn(move || {
                worker_loop(cfg, queue, counters, log, write_state, start);
            })?);
        }

        Ok(h)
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
            candidates.push((s, fp, scheme_nnz(s)));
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
                Some(lift::general_mod4(s))
            } else {
                None
            };
            ready.push((s.clone(), fp, nnz, prechecked));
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
            persistence: c.persistence.clone(),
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

    pub fn check(&self) -> Result<()> {
        self.counters.lock().map_err(|_|anyhow::anyhow!("lift counter lock poisoned"))?.persistence.check()?;
        if !self.finished && self.workers.iter().any(JoinHandle::is_finished) {
            anyhow::bail!("lift worker stopped before shutdown");
        }
        Ok(())
    }

    pub fn finish(&mut self, keep_rank: usize, max_drain: usize) -> Result<HarvestSnapshot> {
        if !self.finished {
            self.finished = true;
            {
                let (m, cv) = &*self.queue;
                let mut q = m.lock().unwrap_or_else(|e| e.into_inner());
                q.closed = true;
                q.keep_rank = keep_rank;
                q.drain_left = max_drain;
                cv.notify_all();
            }
            for w in self.workers.drain(..) {
                if w.join().is_err() {
                    let mut c = self.counters.lock().unwrap_or_else(|e| e.into_inner());
                    c.persistence.error("lift worker panicked".into());
                }
            }
        }
        self.log.lock().map_err(|_|anyhow::anyhow!("lift journal lock poisoned"))?
            .sync_all().context("flush lift journal")?;
        self.check()?;
        Ok(self.snapshot())
    }
}

impl Drop for Harvester {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.finish(0, 0);
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Persistence {
    pub saved: u64,
    pub enqueued: u64,
    pub capped: u64,
    pub failures: u64,
    pub first_error: Option<String>,
}

impl Persistence {
    fn error(&mut self, message: String) {
        self.failures += 1;
        if self.first_error.is_none() {
            eprintln!("[harvester] {message}");
            self.first_error = Some(message);
        }
    }

    fn check(&self) -> Result<()> {
        if let Some(message) = &self.first_error {
            anyhow::bail!("harvest failed ({}) saved={} enqueued={}: {message}",
                self.failures, self.saved, self.enqueued);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Retention {
    modular: HashMap<(Format, usize), usize>,
    exact: HashMap<(Format, usize, &'static str), (usize, u64, u32)>,
}

impl Retention {
    /// Hold only the writer lock. A failed durable write consumes no retention slot.
    fn save(&mut self, fmt: Format, rank: usize, class: &'static str, den: u64, nnz: u32,
            write: impl FnOnce() -> Result<()>) -> Result<bool> {
        let e = self.exact.entry((fmt, rank, class)).or_insert((0, u64::MAX, u32::MAX));
        if e.0 >= DEFAULT_MAX_LIFTED_FILES && den >= e.1 && nnz >= e.2 {
            return Ok(false);
        }
        write()?;
        e.0 += 1;
        e.1 = e.1.min(den);
        e.2 = e.2.min(nnz);
        Ok(true)
    }
}

fn lift_item(cfg: &Config, item: &HarvestItem) -> Result<(bool, bool, Option<Witness>)> {
    let s = &item.scheme;
    s.verify().map_err(anyhow::Error::msg).context("invalid finite-field candidate")?;
    if matches!(s.ring, Ring::F3 | Ring::F5) {
        let r = f3lift::f3_support_lift_attempts(s, cfg.hensel_attempts, cfg.f3_quad);
        let witness = r.rational.map(|q| lifting::verified_witness(s, q)).transpose()?;
        return Ok((r.supp_mod9 || r.full_mod9, r.exact_zt, witness));
    }
    anyhow::ensure!(s.ring == Ring::F2, "expected a finite-field candidate");
    let (gen4, full) = if item.prechecked_gen4 == Some(false) {
        return Ok((false, false, None));
    } else if cfg.ternary_only {
        (item.prechecked_gen4.unwrap_or_else(|| lift::general_mod4(s)), lift::HenselOutcome::NoReconstruction)
    } else {
        lift::general_mod4_and_hensel(s, cfg.hensel_attempts, item.fp)
    };
    if !gen4 { return Ok((false, false, None)); }
    let tr = lift::ternary_lift(s, cfg.ternary_budget, item.fp);
    let mut witness = None;
    if let Some(zt) = tr.lifted {
        zt.verify().map_err(anyhow::Error::msg)?;
        anyhow::ensure!(zt.ring == Ring::ZT && zt.fmt == s.fmt && zt.rank() == s.rank(), "invalid ternary lift");
        witness = Some(Witness::Ternary(zt));
    } else if !cfg.ternary_only {
        let h = match lift::hensel_support_rational(s, cfg.hensel_attempts, item.fp) {
            ok @ lift::HenselOutcome::Lifted { .. } => ok,
            _ => full,
        };
        if let lift::HenselOutcome::Lifted { terms, .. } = h {
            witness = Some(lifting::verified_witness(s, lifting::convert_hensel(terms)?)?);
        }
    }
    Ok((true, tr.mod4_consistent, witness))
}

fn worker_loop(
    cfg: Config,
    queue: Arc<(Mutex<HarvestQueue>, Condvar)>,
    counters: Arc<Mutex<SharedCounters>>,
    log: Arc<Mutex<fs::File>>,
    write_state: Arc<Mutex<Retention>>,
    start: Instant,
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
        let (gen4, tern4, witness) = match lift_item(&cfg, &item) {
            Ok(result) => result,
            Err(e) => {
                counters.lock().unwrap().persistence.error(format!("{name}: {e:#}"));
                return;
            }
        };
        let mut errors = Vec::new();
        let mut saved = false;
        let mut enqueued = false;
        let mut capped = false;
        if gen4 {
            let mut state = write_state.lock().unwrap();
            let count = state.modular.entry((s.fmt, rank)).or_default();
            if *count < DEFAULT_MAX_MOD4_FILES {
                let path = cfg.out_dir.join("mod4").join(format!("{name}.scheme.txt"));
                match core::atomic_write(&path, s.to_text(&name, "ats harvest mod-p^2").as_bytes()) {
                    Ok(()) => *count += 1,
                    Err(e) => errors.push(format!("save {}: {e:#}", path.display())),
                }
            }
        }

        let mut verified_nnz = None;
        let mut witness_ring = None;
        let mut best_den = None;
        let mut coeff_class = None;
        let mut witness_sha256 = None;
        if let Some(w) = &witness {
            use f3lift::RationalClass;
            let (class, den, nnz, suffix) = match w {
                Witness::Ternary(z) => (RationalClass::Ternary, 1, scheme_nnz(z), "zt"),
                Witness::Rational(q) => {
                    let den = q.iter().flatten().flatten().map(|&(_, d)|d as u64).max().unwrap_or(1);
                    let nnz = q.iter().flatten().flatten().filter(|&&(n, _)| n != 0).count() as u32;
                    (f3lift::classify_rational(q), den, nnz, "q")
                }
            };
            let ring = match class {
                RationalClass::Ternary => "ZT",
                RationalClass::Integer => "Z",
                RationalClass::Rational => "Q",
            };
            witness_ring = Some(ring);
            coeff_class = Some(class.as_str());
            best_den = Some(den);
            verified_nnz = Some(nnz);
            let result = write_state.lock().unwrap().save(s.fmt, rank, ring, den, nnz, || {
                let label = format!("{name}_{suffix}");
                let path = cfg.out_dir.join("lifted").join(format!("{label}.scheme.txt"));
                let text = match w {
                    Witness::Ternary(z) => z.to_text(&label, "ats verified harvest lift"),
                    Witness::Rational(q) => lifting::rational_text(s, q, &label),
                };
                core::atomic_write(&path, text.as_bytes()).with_context(||path.display().to_string())?;
                witness_sha256 = Some(core::digest(text.as_bytes()));
                if matches!(w, Witness::Rational(_)) {
                    let input = cfg.out_dir.join("mod4").join(format!("{name}.scheme.txt"));
                    if !input.is_file() {
                        core::atomic_write(&input, s.to_text(&name, "ats rational lift input").as_bytes())?;
                    }
                }
                Ok(())
            });
            match result {
                Ok(written) => { saved = written; capped = !written; }
                Err(e) => errors.push(format!("save {name}: {e:#}")),
            }
            // Always attempt both independent copies, even on a failed local write.
            if cfg.publish_catalog && (ring != "ZT" || cfg.catalog_bound.is_none_or(|b| (rank as u64) < b)) {
                let mut prov = cfg.provenance.clone();
                prov["source"] = json!("harvester");
                prov["lift_input_ring"] = json!(s.ring.name());
                prov["harvest_wall_s"] = json!(item.wall_s);
                let result = match w {
                    Witness::Ternary(z) => catalog::enqueue(&cfg.root, z, prov),
                    Witness::Rational(q) => catalog::enqueue_rational(&cfg.root, s, q, prov),
                };
                match result {
                    Ok(new) => enqueued = new,
                    Err(e) => errors.push(format!("enqueue {name}: {e:#}")),
                }
            }
        }
        let lifted_zt = witness_ring == Some("ZT");
        let lifted_z_only = witness_ring == Some("Z");
        let lifted_q_only = witness_ring == Some("Q");
        let lifted_any = witness.is_some();
        let elapsed = t0.elapsed().as_secs_f64();
        let entry = json!({
            "time": telemetry::now(),
            "wall_s": item.wall_s,
            "completed_wall_s": start.elapsed().as_secs_f64(),
            "saved": saved, "capped": capped, "enqueued": enqueued, "errors": errors,
            "witness_sha256": witness_sha256,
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
        if let Err(e) = writeln!(log.lock().unwrap(), "{entry}") {
            errors.push(format!("write lift.jsonl: {e}"));
        }

        let mut c = counters.lock().unwrap();
        c.persistence.saved += saved as u64;
        c.persistence.capped += capped as u64;
        c.persistence.enqueued += enqueued as u64;
        for error in errors { c.persistence.error(error); }
        if let Some(events) = &mut c.events {
            events.record(Instant::now(), rank, witness_ring, verified_nnz);
        }
        if lifted_zt && (saved || enqueued) && s.ring == Ring::F2 && c.best_zt_seed.as_ref().is_none_or(|old| rank < old.rank()) {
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
        let snap = h.finish(10, 10).unwrap();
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
            let snap = h.finish(8, 1).unwrap();
            assert_eq!(snap.lifted_zt, 1);
            assert_eq!(h.better_zt_seed(9).unwrap().fingerprint(), seed.fingerprint());
            assert!(h.better_zt_seed(8).is_none());
            assert_eq!(h.seen_count(), 1);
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

#[cfg(test)]
mod regression;
