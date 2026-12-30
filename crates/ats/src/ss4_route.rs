//! Optional SS4/F2 comparison. A verified inverse pivot is a local dead end
//! under ordinary settled flips. Other E33 states are leads, not new bounds.
use crate::ss4_discovery::classify;
use crate::ss4_policy::{extract_ss4_features, Ss4C32Classifier};
use anyhow::{ensure, Result};
use fmm::scheme::Scheme;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

pub const KNOWN: usize = 1845;
pub const ARM_NAMES: [&str; 3] = ["control", "redirect", "exploit"];
#[derive(Clone, Debug, Default, Serialize)]
pub struct Arm {
    pub arrivals: u64,
    pub returns: u64,
    pub classes: usize,
    pub unresolved: u64,
    pub unresolved_classes: usize,
    pub slots: usize,
    pub budgeted_steps: u64,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct GuardCounts {
    pub started: u64,
    pub affected: u64,
    pub vetoes: u64,
    pub expired: u64,
    pub returned: u64,
    pub low: u64,
    pub interrupted: u64,
    #[serde(skip)]
    pub history: Vec<Value>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Stats {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guard: Option<GuardCounts>,
    pub control: Arm,
    pub redirect: Arm,
    pub exploit: Arm,
    pub classes: usize,
    pub unresolved_classes: usize,
    pub redirected34: u64,
    pub redirected35: u64,
    pub core_restored: u64,
    pub core_changed: u64,
    pub trace_one_changed: u64,
    pub trace_one_kept: u64,
    pub shifted: u64,
    pub half_shifts: u64,
    pub coupled_shifts: u64,
    pub shift_completed: u64,
    pub shift_kept: u64,
    pub shift_other: u64,
    pub reseeded: u64,
    pub promoted: u64,
    pub protected_best: u64,
    pub detached_best: u64,
    pub redirected_soft: u64,
    pub redirected_preserve: u64,
    pub by_stream: [u64; 3],
    pub direct34: [u64; 3],
    pub origins34: [u64; 3],
    pub origin_ops: [u64; 6],
    pub origin_lags: [u64; 4],
    pub mixed: u64,
    pub mix_no_candidate: u64,
    pub mix_capped: u64,
    pub mix_same: u64,
    pub mix_different: u64,
    pub mix_unresolved: u64,
    pub mix_interrupted: u64,
    #[serde(skip)]
    pub history: Vec<Value>,
}
impl Stats {
    #[cfg(any(test, feature = "gpu"))]
    fn record_trace_terms(
        &mut self,
        original: &[fmm::scheme::Term],
        injected: Option<&[fmm::scheme::Term]>,
        current: &[fmm::scheme::Term],
    ) {
        use crate::ss4_mix::trace_one;
        if original.iter().any(|t| trace_one(t) && !current.contains(t)) {
            self.trace_one_changed += 1;
        }
        if injected.is_some_and(|terms| terms.iter().any(|t| {
            trace_one(t) && !original.contains(t) && current.contains(t)
        })) {
            self.trace_one_kept += 1;
        }
    }

    pub fn snapshot(&mut self, elapsed: f64) {
        if let Some(g) = &mut self.guard {
            let mut sample = json!(&*g);
            sample["elapsed_s"] = json!(elapsed);
            g.history.push(sample);
        }
        let mut row = json!({"elapsed_s":elapsed,"time":crate::telemetry::now(),
            "classes":self.classes,"total":KNOWN,"control":self.control.classes,"redirect":self.redirect.classes,
            "unresolved":self.unresolved_classes,"u_control":self.control.unresolved_classes,"u_redirect":self.redirect.unresolved_classes,
            "arr_control":self.control.arrivals,"arr_redirect":self.redirect.arrivals,
            "linked34":self.origins34.iter().sum::<u64>()});
        let mix = json!({
            "trace_one_changed":self.trace_one_changed,"trace_one_kept":self.trace_one_kept,
            "trace_one_restored":self.core_restored+self.core_changed-self.trace_one_changed,
            "half_shifts":self.half_shifts,"full_shifts":self.shifted-self.half_shifts-self.coupled_shifts,
            "shift_completed":self.shift_completed,"shifted":self.shifted,"shift_kept":self.shift_kept,"shift_other":self.shift_other,
            "linked35":self.redirected35-self.shifted,
            "to35":self.redirected35,"single":self.mixed-self.redirected35,
            "core_restored":self.core_restored,"core_changed":self.core_changed,
            "mix_pending":self.mixed-self.core_restored-self.core_changed-self.mix_interrupted,
            "mixed":self.mixed,"mix_none":self.mix_no_candidate,"mix_cap":self.mix_capped,
            "mix_same":self.mix_same,"mix_different":self.mix_different,
            "mix_unresolved":self.mix_unresolved,"mix_interrupted":self.mix_interrupted});
        let routing = json!({
            "origin_flip":self.origin_ops[0],"origin_group":self.origin_ops[1],
            "origin_plus":self.origin_ops[2],"origin_bridge":self.origin_ops[3],
            "origin_reload":self.origin_ops[4],"origin_host":self.origin_ops[5],
            "lag2":self.origin_lags[0],"lag16":self.origin_lags[1],
            "lag256":self.origin_lags[2],"lag_long":self.origin_lags[3],
            "detached":self.detached_best, "blocked":self.protected_best,
            "soft_redirects":self.redirected_soft, "preserve_redirects":self.redirected_preserve,
            "to34":self.redirected34,"fresh":self.reseeded,"promoted":self.promoted});
        for fields in [mix, routing] {
            if let Value::Object(fields) = fields {
                row.as_object_mut().unwrap().extend(fields);
            }
        }
        self.history.push(row);
    }
}

#[derive(Clone, Copy)]
pub struct Split {
    pub exploit: usize,
    pub hard: usize,
    pub end: usize,
}
impl Split {
    pub fn new(exploit: usize, preserve: usize, end: usize, starts: usize) -> Result<Self> {
        ensure!(
            exploit <= end && preserve <= end - exploit && starts > 0 && end > exploit,
            "missing escape walkers"
        );
        let hard = end - preserve;
        // First and second halves of each stream must have the same seed and tau schedule.
        ensure!(
            (hard - exploit) % (4 * starts) == 0 && preserve % (4 * starts) == 0,
            "route comparison needs soft and preserve counts divisible by four times the start count"
        );
        Ok(Self { exploit, hard, end })
    }
    pub fn arm(self, w: usize) -> usize {
        if w < self.exploit {
            return 2;
        }
        let (lo, hi) = if w < self.hard {
            (self.exploit, self.hard)
        } else {
            (self.hard, self.end)
        };
        usize::from(w >= lo + (hi - lo) / 2)
    }
}

#[derive(Default)]
struct Classes {
    ids: HashMap<Vec<u64>, usize>,
    seen: [HashSet<usize>; 3],
}
impl Classes {
    fn insert(&mut self, key: Vec<u64>, arm: usize) -> (usize, bool) {
        let next = self.ids.len() + 1;
        let id = *self.ids.entry(key).or_insert(next);
        (id, self.seen[arm].insert(id))
    }
}
#[derive(Default)]
struct Counter {
    known: Classes,
    other: Classes,
    slots: [HashSet<usize>; 3],
}
struct Observation {
    cert: Option<[usize; 4]>,
    id: usize,
    first: bool,
}
impl Counter {
    fn record(
        &mut self,
        stats: &mut Stats,
        s: &Scheme,
        arm: usize,
        w: usize,
    ) -> Result<Observation> {
        ensure!(
            s.rank() == 33 && extract_ss4_features(s).elliptic_o36 > 0,
            "not an elliptic 33"
        );
        let (_, cert) = classify(s)?;
        let c = Ss4C32Classifier::global();
        let a = match arm {
            0 => &mut stats.control,
            1 => &mut stats.redirect,
            _ => &mut stats.exploit,
        };
        self.slots[arm].insert(w);
        a.slots = self.slots[arm].len();
        a.arrivals += 1;
        let (id, first) = if let Some(p) = cert {
            let item = self.known.insert(c.inverse_key(s, p)?, arm);
            a.returns += 1;
            a.classes = self.known.seen[arm].len();
            stats.classes = self.known.ids.len();
            ensure!(stats.classes <= KNOWN, "inverse-pivot family size exceeded");
            item
        } else {
            let item = self.other.insert(c.canonical_key(s), arm);
            a.unresolved += 1;
            a.unresolved_classes = self.other.seen[arm].len();
            stats.unresolved_classes = self.other.ids.len();
            item
        };
        Ok(Observation { cert, id, first })
    }
}

#[cfg(feature = "gpu")]
mod online {
    use super::*;
    use crate::ss4_discovery::{verify, Discovery};
    use crate::ss4_mix::ShiftMode;
    use crate::ss4_policy::{apply_bridge_2to4, ELLIPTIC_VECS};
    use fmm::ss4_gpu::{Event, GpuSs4Search};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::{
        collections::VecDeque,
        fs::File,
        io::{BufWriter, Write},
        path::Path,
    };

    // The device's best terms are an active restart anchor. This file only
    // supplies evidence to the verifier, never to the next walk or its donors.
    pub const RETAINED: &str = "retained-best.jsonl";
    struct Retained {
        file: File,
        pending: Vec<Scheme>,
    }

    impl Retained {
        fn save(&mut self, gpu: &GpuSs4Search, e: &Event, id: u64) -> Result<()> {
            let witness = gpu.best_scheme(e.walk as i32).map_err(anyhow::Error::msg)?;
            ensure!(
                witness.rank() == e.parked_best() as usize && witness.rank() <= 32,
                "inconsistent pre-redirect best for walker {}",
                e.walk
            );
            let (class, _) = classify(&witness)?;
            let row = json!({"id":id,"walk":e.walk,"step":e.step,"generation":e.generation,
                "stream":e.stream,"rank":witness.rank(),"class":class,
                "scheme":witness.to_text("retained-best","verified before redirect")});
            serde_json::to_writer(&mut self.file, &row)?;
            writeln!(self.file)?;
            self.pending.push(witness);
            Ok(())
        }
    }

    // Each redirect replaces the slot and increments its GPU generation once.
    // A later reload, clone or restart breaks attribution to this proposal.
    struct PendingMix {
        generation: u32,
        class: usize,
        isolated: Vec<fmm::scheme::Term>,
        injected: Option<Vec<fmm::scheme::Term>>,
        full_neighbor: Option<Vec<fmm::scheme::Term>>,
        depth: u8,
    }
    const MIX_LIMIT: u8 = 8;
    struct Protection {
        steps: u32,
        log: File,
        active: Vec<(i32, u64)>,
    }

    impl PendingMix {
        fn trace_terms(&self) -> Vec<fmm::scheme::Term> {
            self.injected.iter().flatten().copied()
                .filter(|t| crate::ss4_mix::trace_one(t) && !self.isolated.contains(t))
                .collect()
        }
    }

    impl Protection {
        fn collect(
            &mut self,
            gpu: &GpuSs4Search,
            counts: &mut GuardCounts,
            mixes: &HashMap<u32, PendingMix>,
            events: &[Event],
            end: u64,
        ) -> Result<()> {
            use fmm::ss4_gpu::GuardExit;
            if self.active.is_empty() {
                return Ok(());
            }
            let mut pending = Vec::new();
            for (w, start) in self.active.drain(..) {
                let mix = &mixes[&(w as u32)];
                let status = gpu.trace_guard_status(w).map_err(anyhow::Error::msg)?;
                ensure!(status.generation == mix.generation, "wrong trace guard generation");
                match status.reason {
                    GuardExit::Active => {
                        pending.push((w, start));
                        continue;
                    }
                    GuardExit::Expired => {
                        ensure!(end - start >= u64::from(self.steps), "early guard expiry");
                        counts.expired += 1;
                    }
                    GuardExit::E33 => {
                        let event = events.iter().find(|e| e.walk == w as u32)
                            .ok_or_else(|| anyhow::anyhow!("missing guarded E33 event"))?;
                        let scheme = event.scheme().map_err(anyhow::Error::msg)?;
                        ensure!(event.generation == mix.generation && event.step > start
                            && event.step - start <= u64::from(self.steps)
                            && mix.trace_terms().iter().any(|t| scheme.terms.contains(t)),
                            "invalid guarded E33 return");
                        counts.returned += 1;
                    }
                    GuardExit::LowRank => {
                        ensure!(status.length <= 32, "invalid low-rank guard exit");
                        counts.low += 1;
                    }
                    GuardExit::Reload | GuardExit::Replaced => counts.interrupted += 1,
                }
                counts.vetoes += u64::from(status.vetoes);
                counts.affected += u64::from(status.vetoes > 0);
                // Only an aligned launch boundary is a snapshot of expiry.
                // A shorter guard can end before the device returns to the host.
                let expiry = if status.reason == GuardExit::Expired
                    && end - start == u64::from(self.steps)
                {
                    let scheme = gpu.current_scheme(w).map_err(anyhow::Error::msg)?;
                    verify(&scheme)?;
                    ensure!(scheme.rank() == status.length as usize
                        && mix.trace_terms().iter().any(|t| scheme.terms.contains(t)),
                        "trace guard lost all terms before expiry");
                    Some(scheme.to_text("ss4-trace-expiry", "verified at the end of protection"))
                } else {
                    None
                };
                let row = json!({"walk":w,"generation":mix.generation,"launch_end":start,
                    "read_at":end,"reason":format!("{:?}",status.reason),"length":status.length,
                    "vetoes":status.vetoes,"terms":mix.trace_terms(),"expiry_scheme":expiry});
                serde_json::to_writer(&mut self.log, &row)?;
                writeln!(self.log)?;
            }
            self.active = pending;
            ensure!(counts.started == counts.returned + counts.expired + counts.low
                + counts.interrupted + self.active.len() as u64, "unbalanced trace guards");
            Ok(())
        }
    }

    pub struct Router {
        protection: Option<Protection>,
        link: bool,
        shift: ShiftMode,
        mix_rng: Option<StdRng>,
        pending_mix: HashMap<u32, PendingMix>,
        split: Split,
        counter: Counter,
        // Verified, previous-epoch treatment arrivals only. Never transfer control states.
        bank: VecDeque<(u32, u64, Scheme)>,
        priority: VecDeque<(u32, u64, Scheme)>,
        rng: StdRng,
        rare: File,
        retained: Option<Retained>,
    }
    impl Router {
        pub fn new(
            split: Split,
            seed: u64,
            dir: &Path,
            detach: bool,
            mix: bool,
            link: bool,
            shift: ShiftMode,
        ) -> Result<Self> {
            ensure!(
                shift == ShiftMode::Off || (mix && !link),
                "incompatible core shift options"
            );
            ensure!(!link || mix, "linked expansion requires pivot mixing");
            ensure!(!mix || detach, "mixing requires retained witnesses");
            Ok(Self {
                protection: None,
                link,
                shift,
                mix_rng: mix.then(|| StdRng::seed_from_u64(seed ^ 0xf21a_7734)),
                pending_mix: HashMap::new(),
                split,
                counter: Counter::default(),
                bank: VecDeque::new(),
                priority: VecDeque::new(),
                rng: StdRng::seed_from_u64(seed ^ 0x4c32_1833),
                rare: File::create_new(dir.join("unresolved33.jsonl"))?,
                retained: if detach {
                    Some(Retained {
                        file: File::create_new(dir.join(RETAINED))?,
                        pending: Vec::new(),
                    })
                } else {
                    None
                },
            })
        }
        pub fn with_trace_guard(mut self, steps: u32, dir: &Path) -> Result<Self> {
            if steps > 0 {
                ensure!(steps <= 2048 && matches!(self.shift, ShiftMode::Half(3) | ShiftMode::Coupled),
                    "expected three shifted trace-one terms");
                self.protection = Some(Protection {
                    steps,
                    log: File::create_new(dir.join("trace-guards.jsonl"))?,
                    active: Vec::new(),
                });
            }
            Ok(self)
        }

        pub fn drain_retained(&mut self, out: &mut Vec<Scheme>) {
            if let Some(retained) = &mut self.retained {
                out.append(&mut retained.pending);
            }
        }

        pub fn verify_archive(&self, dir: &Path, stats: &Stats) -> Result<()> {
            use std::io::{BufRead, BufReader};
            let Some(retained) = &self.retained else {
                return Ok(());
            };
            ensure!(
                retained.pending.is_empty(),
                "unharvested redirect witnesses"
            );
            let mut count = 0u64;
            for line in BufReader::new(File::open(dir.join(RETAINED))?).lines() {
                let row: Value = serde_json::from_str(&line?)?;
                let s = Scheme::parse(row["scheme"].as_str().unwrap_or_default())
                    .map_err(anyhow::Error::msg)?;
                count += 1;
                ensure!(
                    row["id"] == count
                        && s.rank() <= 32
                        && row["rank"] == s.rank()
                        && row["class"] == classify(&s)?.0,
                    "invalid retained witness {count}"
                );
            }
            ensure!(count == stats.detached_best, "missing retained witnesses");
            Ok(())
        }

        pub fn replenish(&mut self, events: &[Event]) -> Result<()> {
            for e in events.iter().filter(|e| {
                e.after == 34 && e.ell_after > 0 && self.split.arm(e.walk as usize) == 1
            }) {
                let s = e.scheme().map_err(anyhow::Error::msg)?;
                verify(&s)?;
                ensure!(
                    s.rank() == 34 && extract_ss4_features(&s).elliptic_o36 > 0,
                    "invalid E34 reservoir entry"
                );
                if self.bank.len() == 1024 {
                    self.bank.pop_front();
                }
                self.bank.push_back((e.walk, e.step, s));
            }
            Ok(())
        }
        fn replacement(
            &mut self,
            walk: u32,
            starts: &[Scheme],
            stats: &mut Stats,
        ) -> Result<(u32, u64, Scheme)> {
            if let Some(i) = self.priority.iter().position(|(w, _, _)| *w != walk) {
                stats.promoted += 1;
                return Ok(self.priority.remove(i).unwrap());
            }
            if !self.bank.is_empty() {
                let n = self.bank.len();
                let offset = self.rng.gen_range(0..n);
                if let Some(i) = (0..n)
                    .map(|k| (k + offset) % n)
                    .find(|&i| self.bank[i].0 != walk)
                {
                    stats.redirected34 += 1;
                    return Ok(self.bank.swap_remove_back(i).unwrap());
                }
            }
            // Warm-up or empty bank. An elliptic restart keeps the hard guard active.
            for _ in 0..64 {
                let base = &starts[self.rng.gen_range(0..starts.len())];
                let i = self.rng.gen_range(0..base.rank());
                let j = (i + self.rng.gen_range(1..base.rank())) % base.rank();
                let s = apply_bridge_2to4(
                    base,
                    i,
                    j,
                    self.rng.gen_range(0..2),
                    ELLIPTIC_VECS[self.rng.gen_range(0..ELLIPTIC_VECS.len())],
                )?;
                if s.rank() >= 34 && extract_ss4_features(&s).elliptic_o36 > 0 {
                    verify(&s)?;
                    stats.reseeded += 1;
                    return Ok((u32::MAX, 0, s));
                }
            }
            anyhow::bail!("no verified elliptic restart found")
        }
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch(
            &mut self,
            gpu: &mut GpuSs4Search,
            d: &mut Discovery,
            log: &mut File,
            starts: &[Scheme],
            events: &[Event],
            origins: Option<&[Event]>,
            base: u64,
            steps: u64,
        ) -> Result<()> {
            if let Some(os) = origins {
                ensure!(os.len() == events.len(), "unaligned E34 origin buffer");
            }
            let mut stats = d.routing.take().unwrap();
            if let Some(p) = &mut self.protection {
                p.collect(gpu, stats.guard.get_or_insert_with(Default::default),
                    &self.pending_mix, events, base + steps)?;
            }
            let half = ((self.split.end - self.split.exploit) / 2) as u64;
            stats.control.budgeted_steps += half * steps;
            stats.redirect.budgeted_steps += half * steps;
            stats.exploit.budgeted_steps += self.split.exploit as u64 * steps;
            if events.is_empty() {
                d.routing = Some(stats);
                return Ok(());
            }
            let mut writer = BufWriter::new(log);
            let mut replacements = Vec::new();
            let before = stats.detached_best;
            for (index, e) in events.iter().enumerate() {
                let w = e.walk as usize;
                let arm = self.split.arm(w);
                let stream = if w < self.split.exploit {
                    0
                } else if w < self.split.hard {
                    1
                } else {
                    2
                };
                let s = e.scheme().map_err(anyhow::Error::msg)?;
                ensure!(
                    e.stream as usize == stream
                        && e.step > base
                        && e.step <= base + steps
                        && extract_ss4_features(&s).elliptic_o36 as u32 == e.ell_after,
                    "inconsistent parked event"
                );
                let direct = e.before == 34 && e.ell_before > 0;
                stats.direct34[stream] += direct as u64;
                let mut origin = Value::Null;
                if let Some(os) = origins.filter(|_| direct) {
                    let o = &os[index];
                    let input = o.scheme().map_err(anyhow::Error::msg)?;
                    verify(&input)?;
                    ensure!(
                        o.walk == e.walk
                            && o.generation == e.generation
                            && o.episode == e.episode
                            && o.after == 34
                            && o.step <= e.step
                            && o.op < 6
                            && o.ell_after > 0
                            && extract_ss4_features(&input).elliptic_o36 as u32 == o.ell_after,
                        "inconsistent E34 origin for walker {}",
                        w
                    );
                    let lag = e.step - o.step;
                    let bin = match lag {
                        0..=2 => 0,
                        3..=16 => 1,
                        17..=256 => 2,
                        _ => 3,
                    };
                    stats.origins34[stream] += 1;
                    stats.origin_ops[o.op as usize] += 1;
                    stats.origin_lags[bin] += 1;
                    origin = json!({"walk":o.walk,"generation":o.generation,"episode":o.episode,
                        "step":o.step,"lag":lag,"before":o.before,"ell_before":o.ell_before,
                        "ell_after":o.ell_after,"op":(["flip","group","plus","bridge","reload","host"][o.op as usize]),
                        "scheme":input.to_text("ss4-origin","verified E34 episode start")});
                }
                let obs = self.counter.record(&mut stats, &s, arm, w)?;
                let mut depth = 0;
                if let Some(old) = self.pending_mix.remove(&e.walk) {
                    ensure!(arm == 1, "mixed slot changed arm");
                    if old.generation != e.generation {
                        stats.mix_interrupted += 1;
                    } else {
                        depth = old.depth;
                        let current = crate::ss4_mix::isolated(&s);
                        stats.record_trace_terms(&old.isolated, old.injected.as_deref(), &current);
                        if old.isolated.iter().all(|t| current.contains(t)) {
                            stats.core_restored += 1;
                        } else {
                            stats.core_changed += 1;
                            if let Some(injected) = old.injected {
                                if current.len() == injected.len()
                                    && injected.iter().all(|t| current.contains(t))
                                {
                                    stats.shift_kept += 1;
                                } else if old.full_neighbor.is_some_and(|full| {
                                    current.len() == full.len()
                                        && full.iter().all(|t| current.contains(t))
                                }) {
                                    stats.shift_completed += 1;
                                } else {
                                    stats.shift_other += 1;
                                }
                            }
                        }
                        if obs.cert.is_none() {
                            stats.mix_unresolved += 1;
                        } else if old.class == obs.id {
                            stats.mix_same += 1;
                        } else {
                            stats.mix_different += 1;
                        }
                    }
                }
                let a = match arm {
                    0 => &mut stats.control,
                    1 => &mut stats.redirect,
                    _ => &mut stats.exploit,
                };
                a.budgeted_steps -= base + steps - e.step;
                stats.by_stream[stream] += 1;
                d.captured += 1;
                d.elliptic33 += 1;
                let mut next = None;
                let mut retained_id = None;
                let mut skip = None;
                let mut probe = Value::Null;
                if let Some(cert) = obs.cert {
                    d.pivot33 += 1;
                    if arm == 1 {
                        if e.parked_best() <= 32 && self.retained.is_none() {
                            stats.protected_best += 1;
                            skip = Some("legacy_best_guard");
                        } else {
                            if e.parked_best() <= 32 {
                                let id = stats.detached_best + 1;
                                self.retained.as_mut().unwrap().save(gpu, e, id)?;
                                stats.detached_best = id;
                                retained_id = Some(id);
                            }
                            let mut proposal = None;
                            if let Some(rng) = &mut self.mix_rng {
                                if !self.priority.iter().any(|(w, _, _)| *w != e.walk) {
                                    if depth >= MIX_LIMIT {
                                        stats.mix_capped += 1;
                                    } else {
                                        proposal = if self.shift != ShiftMode::Off {
                                            crate::ss4_mix::shift_core(&s, cert, self.shift, rng)?
                                                .map(|(cand, m)| (cand, json!({"shift":m})))
                                        } else {
                                            crate::ss4_mix::propose(&s, cert, rng)?
                                                .map(|(cand, m)| (cand, json!(m)))
                                        };
                                        stats.mix_no_candidate += proposal.is_none() as u64;
                                    }
                                }
                            }
                            let (s2, action) = if let Some((cand, path)) = proposal {
                                stats.mixed += 1;
                                let linked = if self.link {
                                    crate::ss4_mix::link(&s, &cand, self.mix_rng.as_mut().unwrap())?
                                } else {
                                    None
                                };
                                let (cand, link) = match linked {
                                    Some((second, m)) => {
                                        stats.redirected35 += 1;
                                        (second, Some(m))
                                    }
                                    None if self.shift != ShiftMode::Off => {
                                        stats.half_shifts += matches!(self.shift, ShiftMode::Half(_)) as u64;
                                        stats.coupled_shifts += (self.shift == ShiftMode::Coupled) as u64;
                                        stats.shifted += 1;
                                        stats.redirected35 += 1;
                                        (cand, None)
                                    }
                                    None => {
                                        stats.redirected34 += 1;
                                        (cand, None)
                                    }
                                };
                                self.pending_mix.insert(
                                    e.walk,
                                    PendingMix {
                                        generation: e.generation.wrapping_add(1),
                                        class: obs.id,
                                        isolated: crate::ss4_mix::isolated(&s),
                                        injected: (self.shift != ShiftMode::Off)
                                            .then(|| crate::ss4_mix::isolated(&cand)),
                                        full_neighbor: matches!(self.shift, ShiftMode::Half(_) | ShiftMode::Coupled).then(|| {
                                            crate::ss4_mix::full_neighbor(
                                                &s,
                                                cert[0],
                                                s.terms[cert[1]][cert[0]],
                                            )
                                        }),
                                        depth: depth + 1,
                                    },
                                );
                                let action = json!({"source_walk":e.walk,"source_step":e.step,"length":cand.rank(),"link":link,
                                    "mix":path,"depth":depth+1,"launch_end":base+steps,
                                    "scheme":cand.to_text("ss4-mix","verified pivot expansion")});
                                (cand, action)
                            } else {
                                let (src, t, cand) =
                                    self.replacement(e.walk, starts, &mut stats)?;
                                let action = json!({"source_walk":(src!=u32::MAX).then_some(src),"source_step":t,"length":cand.rank()});
                                (cand, action)
                            };
                            if stream == 1 {
                                stats.redirected_soft += 1;
                            } else {
                                stats.redirected_preserve += 1;
                            }
                            let h = &mut d.host[stream];
                            h.interrupted_bridge += e.parked_bridge() as u64;
                            h.restarted34 += (s2.rank() == 34) as u64;
                            d.host_restarts += 1;
                            next = Some(action);
                            replacements.push((e.walk as i32, s2));
                        }
                    }
                } else {
                    d.unresolved33 += 1;
                    if obs.first {
                        probe = d.probe33(&s)?;
                    }
                    // Only a first verified class within the treatment arm earns four
                    // continuations. The dedicated evidence file is never capped.
                    if arm == 1 && obs.first {
                        for _ in 0..4 {
                            self.priority.push_back((e.walk, e.step, s.clone()));
                        }
                    }
                }
                let row = json!({"step":e.step,"walk":e.walk,"stream":(["exploit","soft","preserve"][stream]),
                   "arm":ARM_NAMES[arm],"op":(["flip","group","plus","bridge"][e.op as usize]),
                   "episode":e.episode,"generation":e.generation,
                   "parent":(e.generation>0 && e.parent!=u32::MAX).then_some(e.parent),
                   "parent_generation":(e.generation>0 && e.parent!=u32::MAX).then_some(e.parent_generation),
                   "before":e.before,"after":33,"ell_before":e.ell_before,"ell_after":e.ell_after,
                   "class":if obs.cert.is_some(){"pivot_to_c32"}else{"unresolved"},
                   "class_id":obs.id,"first_in_arm":obs.first,"pivot_mode_i_j_k":obs.cert,
                   "origin34":origin,
                   "local_best_before":e.parked_best(),"retained_id":retained_id,"skip":skip,
                   "probe":probe,"redirect":next,"scheme":s.to_text("ss4-event","verified SS4/F2 transition")});
                if obs.cert.is_none() {
                    serde_json::to_writer(&mut self.rare, &row)?;
                    writeln!(self.rare)?;
                }
                serde_json::to_writer(&mut writer, &row)?;
                writeln!(writer)?;
            }
            ensure!(
                stats.redirect.returns
                    == stats.redirected_soft + stats.redirected_preserve + stats.protected_best
                    && stats.redirected_soft + stats.redirected_preserve
                        == stats.redirected34
                            + stats.redirected35
                            + stats.reseeded
                            + stats.promoted,
                "unbalanced redirect actions"
            );
            ensure!(
                stats.core_changed + stats.core_restored
                    == stats.mix_same + stats.mix_different + stats.mix_unresolved
                    && stats.shifted <= stats.redirected35
                    && stats.half_shifts + stats.coupled_shifts <= stats.shifted
                    && stats.trace_one_changed <= stats.core_changed
                    && stats.trace_one_kept <= stats.shifted
                    && stats.shift_completed <= stats.half_shifts + stats.coupled_shifts
                    && (self.shift == ShiftMode::Off
                        || (stats.shifted == stats.mixed
                            && stats.core_changed
                                == stats.shift_kept + stats.shift_other + stats.shift_completed))
                    && stats.redirected35 <= stats.mixed
                    && stats.mixed
                        == self.pending_mix.len() as u64
                            + stats.mix_same
                            + stats.mix_different
                            + stats.mix_unresolved
                            + stats.mix_interrupted,
                "unbalanced pivot outcomes"
            );
            // Fail closed on I/O errors, before any device anchor is changed.
            if stats.detached_best != before {
                self.retained.as_ref().unwrap().file.sync_data()?;
            }
            writer.flush()?;
            let refs: Vec<_> = replacements.iter().map(|(w, s)| (*w, s)).collect();
            gpu.replace_walks(&refs, true).map_err(anyhow::Error::msg)?;
            if let Some(p) = &mut self.protection {
                let g = stats.guard.as_mut().unwrap();
                for (w, _) in refs {
                    if let Some(m) = self.pending_mix.get(&(w as u32)) {
                        gpu.arm_trace_guard(w, &m.trace_terms(), p.steps)
                            .map_err(anyhow::Error::msg)?;
                        p.active.push((w, base + steps));
                        g.started += 1;
                    }
                }
                ensure!(g.started == stats.mixed, "missing trace guard");
            }
            d.routing = Some(stats);
            Ok(())
        }
    }
}
#[cfg(feature = "gpu")]
pub use online::{Router, RETAINED};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ss4_policy::{apply_tau, canon_c32_scheme, ELLIPTIC_VECS};

    #[test]
    fn trace_one_return_is_distinct_from_a_traceless_change() {
        let original = [[1, 2, 1], [3, 4, 2]];
        let shifted = [[1, 6, 1], [3, 4, 2]];
        let mut stats = Stats::default();
        stats.record_trace_terms(&original, Some(&shifted), &[[1, 2, 1], [3, 6, 2]]);
        assert_eq!((stats.trace_one_changed, stats.trace_one_kept), (0, 0));
        stats.record_trace_terms(&original, Some(&shifted), &shifted);
        assert_eq!((stats.trace_one_changed, stats.trace_one_kept), (1, 1));
        stats.record_trace_terms(&original, Some(&shifted), &[[1, 7, 1], [3, 4, 2]]);
        assert_eq!((stats.trace_one_changed, stats.trace_one_kept), (2, 1));
    }

    #[test]
    fn disjoint_matched_arms() {
        let s = Split::new(1024, 1536, 4096, 64).unwrap();
        assert_eq!(s.arm(1023), 2);
        for start in [1024, 2560] {
            for w in start..start + 768 {
                assert_eq!((s.arm(w), s.arm(w + 768)), (0, 1));
                assert_eq!(w % 128, (w + 768) % 128);
            }
        }
        assert!(Split::new(1024, 1535, 4096, 64).is_err());
    }

    #[test]
    fn triplet_is_counted_once_even_after_tau_and_permutation() -> Result<()> {
        let mut s = canon_c32_scheme();
        let [_, b, x] = s.terms[6];
        let j = (7..32).find(|&j| s.terms[j][1] == b).unwrap();
        let y = s.terms[j][2];
        assert_eq!(b, s.terms[j][1]);
        let v = u128::from(ELLIPTIC_VECS[0]);
        s.terms[6][0] ^= v;
        s.terms[j][0] ^= v;
        s.terms.push([v, b, x ^ y]);
        let mut stats = Stats::default();
        let mut count = Counter::default();
        let a = count.record(&mut stats, &s, 0, 1)?;
        assert!(a.cert.is_some() && a.first);
        let mut dual = apply_tau(&s);
        dual.terms.reverse();
        let b = count.record(&mut stats, &dual, 0, 1)?;
        assert_eq!(a.id, b.id);
        assert!(!b.first);
        let other = count.record(&mut stats, &dual, 1, 2)?;
        assert!(other.first);
        assert_eq!(
            (stats.classes, stats.control.classes, stats.redirect.classes),
            (1, 1, 1)
        );
        assert_eq!(stats.control.slots, 1);
        dual.terms[0][2] ^= 1;
        assert!(count.record(&mut stats, &dual, 0, 1).is_err());
        Ok(())
    }

    #[test]
    fn historical_class_partition() -> Result<()> {
        use std::fs::File;
        use std::io::{BufRead, BufReader};
        let Some(dir) = std::env::var_os("SS4_REPLAY_V3").map(std::path::PathBuf::from) else {
            return Ok(());
        };
        let mut count = Counter::default();
        let mut stats = Stats::default();
        let mut reference = HashMap::new();
        let mut reverse = HashMap::new();
        let mut rows = BufReader::new(File::open(dir.join("index33.tsv"))?)
            .lines()
            .skip(1);
        for (i, line) in BufReader::new(File::open(dir.join("discovery.jsonl"))?)
            .lines()
            .enumerate()
        {
            let line = line?;
            if !line.starts_with("{\"after\":33,") {
                continue;
            }
            let r: Value = serde_json::from_str(&line)?;
            let s = Scheme::parse(r["scheme"].as_str().unwrap()).map_err(anyhow::Error::msg)?;
            let item = count.record(&mut stats, &s, 0, r["walk"].as_u64().unwrap() as usize)?;
            let idx = rows.next().unwrap()?;
            let fields: Vec<_> = idx.split_whitespace().collect();
            assert_eq!(fields[0].parse::<usize>()?, i + 1);
            let cid = fields[6].parse::<usize>()?;
            assert_eq!(*reference.entry(cid).or_insert(item.id), item.id);
            assert_eq!(*reverse.entry(item.id).or_insert(cid), cid);
        }
        assert!(rows.next().is_none());
        assert_eq!(
            (
                stats.control.returns,
                stats.classes,
                stats.unresolved_classes
            ),
            (45287, KNOWN, 0)
        );
        println!("v3 replay: all 45287 arrivals match all 1845 independent classes");
        Ok(())
    }
}
