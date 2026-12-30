//! Safe Rust wrapper over the dedicated SS4-over-F2 algebraic escape CUDA engine
//! (`cuda/walk_ss4_escape.cu`). Kept cleanly separate from `gpu.rs` so default FMM
//! kernels and tests remain 100% untouched.

use crate::scheme::{Format, Kind, Ring, Scheme, StructOp};
use crate::walk::Walker;
use std::ffi::{CStr, c_char, c_void};

pub const SS4_FLAG_PLUS_FILTER: u32 = 1 << 0;
pub const SS4_FLAG_ELLIPTIC_BRIDGE: u32 = 1 << 1;
pub const SS4_FLAG_TRAP_BREAKER: u32 = 1 << 2;
pub const SS4_FLAG_TAU_RESTART: u32 = 1 << 3;
pub const SS4_FLAG_SKIP_C32_PLUS: u32 = 1 << 4;
pub const SS4_FLAG_ELLIPTIC_PRESERVE: u32 = 1 << 5;
pub const SS4_FLAG_ROUTE_C32: u32 = 1 << 6;
pub const SS4_FLAG_TRACE_ORIGINS: u32 = 1 << 7;

pub const SS4_STALL_BUCKETS: usize = 12;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuSs4Params {
    pub walks: u32,
    pub probes: u32,
    pub slack: u32,
    pub target: u32,
    pub plus_denom: u32,
    pub flags: u32,
    pub exploit_walks: u32,
    pub preserve_walks: u32,
    pub trap_stall_steps: u32,
    pub elliptic_protect_steps: u32,
    pub ss4_flags: u32,
    pub plateau: u64,
    pub seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuSs4Counters {
    pub flips: u64,
    pub misses: u64,
    pub plus: u64,
    pub resets: u64,
    pub reductions: u64,
    pub groups: u64,
    pub plus_accepted: u64,
    pub plus_rejected: u64,
    pub c32_plus_skipped: u64,
    pub bridge_2to4_injected: u64,
    pub bridge_2to4_survived_100steps: u64,
    pub trap_breaks_bridge: u64,
    pub trap_breaks_restart: u64,
    pub tau_restarts: u64,
    pub stall_events: u64,
    pub stall_steps_sum: u64,
    pub stall_steps_max: u64,
    pub stall_hist: [u64; SS4_STALL_BUCKETS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuSs4WalkMetrics {
    pub rank: i32,
    pub best_rank: i32,
    pub stream: u8,
    pub is_pure_orb2_trap: u8,
    pub is_sym_pure_orb2: u8,
    pub is_c32_funnel: u8,
    pub is_c32_exact_sig: u8,
    pub bridge_active: u8,
    pub a_orb2: u16,
    pub b_orb2: u16,
    pub a_hyp_o5: u16,
    pub b_hyp_o5: u16,
    pub elliptic_o36: u16,
    pub dup_a: u16,
    pub dup_b: u16,
    pub dup_c: u16,
    pub flip_deg: u16,
    pub protect_rem: u16,
    pub alg_score_or: i32,
    pub escape_score: i32,
    pub trap_stall: u32,
}

pub const EVENT_CAPACITY: usize = 128;
pub const EVENT_KINDS: usize = 5;
pub const EVENT_QUEUES: usize = EVENT_KINDS * 3;
pub const STALL_BINS: usize = 8194;
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Flow {
    pub enter34: u64,
    pub down33: u64,
    pub down32: u64,
    pub down_target: u64,
    pub lost34: u64,
    pub up34: u64,
    pub reset34: u64,
    pub rejected: u64,
    pub injected: u64,
    pub continuous100: u64,
    pub lost_bridge: u64,
    pub reloaded: u64,
    pub hard_violations: u64,
    pub bridge34: u64,
    pub reload34: u64,
    pub rejected_plus: u64,
    pub trap_reloads: u64,
    pub measured100: u64,
    pub present100: u64,
    pub vector100: u64,
    pub replaced_bridge: u64,
    pub cancelled_bridge: u64,
    pub parked33: u64,
}
#[repr(C)]
pub struct Trace {
    pub flow: [Flow; 3],
    pub filled: [u64; EVENT_QUEUES],
    pub stalls: [u64; STALL_BINS],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Event {
    pub step: u64,
    pub walk: u32,
    pub generation: u32,
    pub parent: u32,
    pub parent_generation: u32,
    pub stream: u32,
    pub op: u32,
    pub before: u32,
    pub after: u32,
    pub ell_before: u32,
    pub ell_after: u32,
    pub episode: u32,
    reserved: u32,
    data: [u32; 288],
}

impl Event {
    pub fn parked_bridge(&self) -> bool {
        self.reserved & 1 != 0
    }
    pub fn parked_best(&self) -> u32 {
        self.reserved >> 1
    }

    pub fn scheme(&self) -> Result<Scheme, String> {
        let mut terms = Vec::new();
        for row in self.data.chunks_exact(96) {
            for i in 0..32 {
                let t = [row[i] as u128, row[i + 32] as u128, row[i + 64] as u128];
                if t != [0; 3] {
                    terms.push(t);
                }
            }
        }
        let s = Scheme {
            fmt: GpuSs4Search::ss4_format(),
            ring: Ring::F2,
            terms,
            neg: vec![],
            two: vec![],
        };
        if self.after as usize != s.terms.len() || !valid_terms(&s) {
            return Err("invalid SS4 transition snapshot".into());
        }
        Ok(s)
    }
}
fn valid_terms(s: &Scheme) -> bool {
    s.fmt == GpuSs4Search::ss4_format()
        && s.ring == Ring::F2
        && !s.terms.is_empty()
        && s.terms
            .iter()
            .all(|t| !t.contains(&0) && t[0] < 1024 && t[1] < 1024 && t[2] < 65536)
}
pub struct GpuSs4StepResult {
    pub best_rank: usize,
    pub best_walk: i32,
    pub counters: GpuSs4Counters,
    pub kernel_ms: f32,
    pub parked: Vec<Event>,
    /// Aligned with parked events. A missing E34 predecessor is marked by after == 0.
    pub origins: Option<Vec<Event>>,
}

unsafe extern "C" {
    fn fg_ss4_last_error() -> *const c_char;
    fn fg_ss4_copy_orbit_lut(out_1024: *mut u8) -> i32;
    fn fg_ss4_create(
        p: *const GpuSs4Params,
        starts: *const u64,
        ranks: *const u32,
        offsets: *const u32,
        n_starts: u32,
        out: *mut *mut c_void,
    ) -> i32;
    fn fg_ss4_slots(h: *mut c_void) -> i32;
    fn fg_ss4_kernel_info(h: *mut c_void, out: *mut i32);
    fn fg_ss4_step(
        h: *mut c_void,
        steps: u64,
        best_rank: *mut i32,
        best_walk: *mut i32,
        total: *mut GpuSs4Counters,
        ms: *mut f32,
    ) -> i32;
    fn fg_ss4_eval_metrics(h: *mut c_void, which_best: i32, out: *mut GpuSs4WalkMetrics) -> i32;
    fn fg_ss4_get_scheme(
        h: *mut c_void,
        which_best: i32,
        walk: i32,
        out: *mut u64,
        cap: u32,
        n: *mut u32,
    ) -> i32;
    fn fg_ss4_copy_walks(
        h: *mut c_void,
        pairs: *const i32,
        n: i32,
        copy_from_best: i32,
        force_update_best: i32,
        init_protect_steps: u32,
    ) -> i32;
    fn fg_ss4_replace_walks(
        h: *mut c_void,
        walk_ids: *const i32,
        terms: *const u64,
        ranks: *const u32,
        offsets: *const u32,
        n: i32,
        update_best: i32,
    ) -> i32;
    fn fg_ss4_trace_guard(h: *mut c_void, w: i32, data: *mut u32, steps: u32) -> i32;
    fn fg_ss4_force_bridge_2to4(
        h: *mut c_void,
        walk_ids: *const i32,
        i_idx: *const i32,
        j_idx: *const i32,
        modes: *const i32,
        vecs: *const u16,
        n: i32,
    ) -> i32;
    fn fg_ss4_take_parked_v2(
        h: *mut c_void,
        out: *mut Event,
        origins: *mut Event,
        capacity: usize,
        event_bytes: usize,
        count: *mut u32,
    ) -> i32;
    fn fg_ss4_drain(
        h: *mut c_void,
        trace: *mut Trace,
        trace_size: usize,
        out: *mut Event,
        bytes: usize,
    ) -> i32;
    fn fg_ss4_destroy(h: *mut c_void);
}

fn err() -> String {
    unsafe { CStr::from_ptr(fg_ss4_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// Copy the 1024-byte `kSs4OrbitLut` directly from GPU `__constant__` memory for parity tests.
pub fn gpu_orbit_lut() -> Result<[u8; 1024], String> {
    let mut out = [0u8; 1024];
    if unsafe { fg_ss4_copy_orbit_lut(out.as_mut_ptr()) } != 0 {
        return Err(err());
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardExit {
    Active,
    Expired,
    E33,
    LowRank,
    Reload,
    Replaced,
}

pub struct GuardStatus {
    pub generation: u32,
    pub remaining: u32,
    pub vetoes: u32,
    pub reason: GuardExit,
    pub length: u32,
}

pub struct GpuSs4Search {
    h: *mut c_void,
    slots: usize,
    walks: usize,
    route_c32: bool,
    trace_origins: bool,
}

impl GpuSs4Search {
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn walks(&self) -> usize {
        self.walks
    }
    fn check_walk(&self, w: i32) -> Result<(), String> {
        if w < 0 || w as usize >= self.walks {
            return Err(format!("invalid walk index {w}"));
        }
        Ok(())
    }

    pub fn ss4_format() -> Format {
        Format::Struct(StructOp::Mul(Kind::S, Kind::S), 4)
    }

    pub fn new_multi(starts: &[Scheme], p: GpuSs4Params) -> Result<Self, String> {
        let ss4_fmt = Self::ss4_format();
        if p.ss4_flags & SS4_FLAG_TRACE_ORIGINS != 0 && p.ss4_flags & SS4_FLAG_ROUTE_C32 == 0 {
            return Err("SS4 origin tracing requires parked arrivals".into());
        }
        if p.walks == 0
            || p.walks > i32::MAX as u32 / 32
            || p.exploit_walks > p.walks
            || p.preserve_walks > p.walks - p.exploit_walks
            || p.slack > 94
            || p.target > 96
            || starts.len() > u32::MAX as usize / 288
        {
            return Err("invalid SS4 sizes or stream split".into());
        }
        if starts.is_empty() {
            return Err("GpuSs4Search requires at least one start scheme".into());
        }
        let mut flat = Vec::new();
        let mut ranks = Vec::with_capacity(starts.len());
        let mut offsets = Vec::with_capacity(starts.len());
        for s in starts {
            if s.fmt != ss4_fmt || s.ring != Ring::F2 || s.terms.len() > 96 || !valid_terms(s) {
                return Err(format!(
                    "GpuSs4Search requires ss4 over F2, got ({}, {})",
                    s.fmt,
                    s.ring.name()
                ));
            }
            offsets.push(
                u32::try_from(flat.len()).map_err(|_| "start buffer exceeds ABI offset range")?,
            );
            let reduced = Walker::new(s, 0).terms;
            if reduced.is_empty() {
                return Err("empty reduced start".into());
            }
            for term in &reduced {
                flat.push(term[0] as u64);
                flat.push(term[1] as u64);
                flat.push(term[2] as u64);
            }
            ranks.push(u32::try_from(reduced.len()).map_err(|_| "start rank exceeds ABI range")?);
        }
        let mut h = std::ptr::null_mut();
        if unsafe {
            fg_ss4_create(
                &p,
                flat.as_ptr(),
                ranks.as_ptr(),
                offsets.as_ptr(),
                starts.len() as u32,
                &mut h,
            )
        } != 0
        {
            return Err(err());
        }
        let slots = unsafe { fg_ss4_slots(h) } as usize;
        Ok(Self {
            h,
            slots,
            walks: p.walks as usize,
            route_c32: p.ss4_flags & SS4_FLAG_ROUTE_C32 != 0,
            trace_origins: p.ss4_flags & SS4_FLAG_TRACE_ORIGINS != 0,
        })
    }

    pub fn step(&mut self, steps: u64) -> Result<GpuSs4StepResult, String> {
        let (mut best_rank, mut best_walk) = (0i32, 0i32);
        let mut counters = GpuSs4Counters::default();
        let mut ms = 0f32;
        if unsafe {
            fg_ss4_step(
                self.h,
                steps,
                &mut best_rank,
                &mut best_walk,
                &mut counters,
                &mut ms,
            )
        } != 0
        {
            return Err(err());
        }
        let mut parked = Vec::<Event>::new();
        let mut origins = self
            .trace_origins
            .then(|| Vec::<Event>::with_capacity(self.walks));
        if self.route_c32 {
            parked.reserve_exact(self.walks);
            let mut n = 0u32;
            // The ABI checks both sizes and initializes the first n records. The
            // device zeroes all unused slots before the first launch.
            unsafe {
                if fg_ss4_take_parked_v2(
                    self.h,
                    parked.as_mut_ptr(),
                    origins
                        .as_mut()
                        .map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
                    self.walks,
                    std::mem::size_of::<Event>(),
                    &mut n,
                ) != 0
                {
                    return Err(err());
                }
                assert!(n as usize <= self.walks);
                parked.set_len(n as usize);
                if let Some(os) = &mut origins {
                    os.set_len(n as usize);
                }
            }
            parked.sort_unstable_by_key(|e| e.walk);
            if let Some(os) = &mut origins {
                os.sort_unstable_by_key(|o| o.walk);
                for (e, o) in parked.iter().zip(os.iter()) {
                    let direct = e.before == 34 && e.ell_before > 0;
                    if o.walk != e.walk
                        || (!direct && o.after != 0)
                        || (direct
                            && (o.after != 34
                                || o.ell_after == 0
                                || o.step > e.step
                                || o.op > 5
                                || o.stream != e.stream
                                || o.generation != e.generation
                                || o.parent != e.parent
                                || o.parent_generation != e.parent_generation
                                || o.episode != e.episode))
                    {
                        return Err("missing or stale SS4 E34 origin".into());
                    }
                }
            }
            if parked.windows(2).any(|p| p[0].walk == p[1].walk)
                || parked
                    .iter()
                    .any(|e| e.walk as usize >= self.walks || e.after != 33 || e.ell_after == 0)
            {
                return Err("invalid or duplicate SS4 arrival".into());
            }
        }
        Ok(GpuSs4StepResult {
            parked,
            origins,
            best_rank: best_rank as usize,
            best_walk,
            counters,
            kernel_ms: ms,
        })
    }

    pub fn kernel_info(&self) -> [i32; 5] {
        let mut out = [0i32; 5];
        unsafe { fg_ss4_kernel_info(self.h, out.as_mut_ptr()) };
        out
    }

    /// Evaluate exact GPU orbit/trap/AlgScore_OR_only metrics for all walks
    /// (`which_best = false` for current state, `true` for best state).
    pub fn eval_metrics(&self, which_best: bool) -> Result<Vec<GpuSs4WalkMetrics>, String> {
        let mut out = vec![GpuSs4WalkMetrics::default(); self.walks];
        if unsafe { fg_ss4_eval_metrics(self.h, i32::from(which_best), out.as_mut_ptr()) } != 0 {
            return Err(err());
        }
        Ok(out)
    }

    pub fn get_scheme(&self, which_best: bool, walk: i32) -> Result<Scheme, String> {
        if walk < 0 || walk as usize >= self.walks {
            return Err(format!("invalid walk index {walk}"));
        }
        let cap = (32 * self.slots) as u32;
        let mut buf = vec![0u64; 3 * cap as usize];
        let mut n = 0u32;
        if unsafe {
            fg_ss4_get_scheme(
                self.h,
                i32::from(which_best),
                walk,
                buf.as_mut_ptr(),
                cap,
                &mut n,
            )
        } != 0
        {
            return Err(err());
        }
        if n > cap {
            return Err("GPU returned an invalid SS4 length".into());
        }
        let mut terms = Vec::with_capacity(n as usize);
        for chunk in buf[..3 * n as usize].chunks_exact(3) {
            terms.push([
                u128::from(chunk[0]),
                u128::from(chunk[1]),
                u128::from(chunk[2]),
            ]);
        }
        Ok(Scheme {
            fmt: Self::ss4_format(),
            ring: Ring::F2,
            terms,
            neg: Vec::new(),
            two: Vec::new(),
        })
    }

    pub fn best_scheme(&self, walk: i32) -> Result<Scheme, String> {
        self.get_scheme(true, walk)
    }

    pub fn current_scheme(&self, walk: i32) -> Result<Scheme, String> {
        self.get_scheme(false, walk)
    }

    pub fn copy_walks(
        &mut self,
        pairs: &[(i32, i32)],
        copy_from_best: bool,
        force_update_best: bool,
        init_protect_steps: u32,
    ) -> Result<(), String> {
        if pairs.is_empty() {
            return Ok(());
        }
        let mut targets = std::collections::HashSet::new();
        for &(dst, src) in pairs {
            self.check_walk(src)?;
            self.check_walk(dst)?;
            if !targets.insert(dst) {
                return Err("duplicate clone target".into());
            }
        }
        if pairs.iter().any(|(_, src)| targets.contains(src)) {
            return Err("a clone source cannot be overwritten in the same launch".into());
        }
        let flat: Vec<i32> = pairs.iter().flat_map(|&(d, s)| [d, s]).collect();
        if unsafe {
            fg_ss4_copy_walks(
                self.h,
                flat.as_ptr(),
                pairs.len() as i32,
                i32::from(copy_from_best),
                i32::from(force_update_best),
                init_protect_steps,
            )
        } != 0
        {
            return Err(err());
        }
        Ok(())
    }

    /// Protect at least one of three exact trace-one terms across settled
    /// moves until E33, length <=32, a generation change or the deadline.
    pub fn arm_trace_guard(
        &mut self,
        w: i32,
        terms: &[crate::scheme::Term],
        steps: u32,
    ) -> Result<(), String> {
        self.check_walk(w)?;
        if !self.route_c32 || terms.len() != 3 || !(1..=2048).contains(&steps) {
            return Err("invalid SS4 trace guard configuration".into());
        }
        let current = self.current_scheme(w)?;
        let mut data = [0u32; 9];
        for (i, t) in terms.iter().enumerate() {
            if current.rank() != 35 || !current.terms.contains(t) || terms[..i].contains(t)
                || (t[2] & 0x8421).count_ones() % 2 != 1
            {
                return Err("expected distinct trace-one terms at length 35".into());
            }
            data[i * 3..i * 3 + 3].copy_from_slice(&t.map(|x| x as u32));
        }
        if unsafe { fg_ss4_trace_guard(self.h, w, data.as_mut_ptr(), steps) } != 0 {
            return Err(err());
        }
        Ok(())
    }

    pub fn trace_guard_status(&self, w: i32) -> Result<GuardStatus, String> {
        self.check_walk(w)?;
        let mut data = [0u32; 5];
        if unsafe { fg_ss4_trace_guard(self.h, w, data.as_mut_ptr(), 0) } != 0 {
            return Err(err());
        }
        let [generation, remaining, vetoes, reason, length] = data;
        let reason = match reason {
            0 if remaining > 0 => GuardExit::Active,
            1 => GuardExit::Expired,
            2 => GuardExit::E33,
            3 => GuardExit::LowRank,
            4 => GuardExit::Reload,
            5 => GuardExit::Replaced,
            _ => return Err("invalid or unarmed SS4 trace guard".into()),
        };
        Ok(GuardStatus { generation, remaining, vetoes, reason, length })
    }

    pub fn replace_walks(
        &mut self,
        replacements: &[(i32, &Scheme)],
        update_best: bool,
    ) -> Result<(), String> {
        if replacements.is_empty() {
            return Ok(());
        }
        let mut walk_ids = Vec::with_capacity(replacements.len());
        let mut ranks = Vec::with_capacity(replacements.len());
        let mut offsets = Vec::with_capacity(replacements.len());
        let mut flat = Vec::new();
        let mut targets = std::collections::HashSet::new();
        for &(w, s) in replacements {
            self.check_walk(w)?;
            if !targets.insert(w)
                || !valid_terms(s)
                || s.terms.len() > self.slots * 32
                || flat.len() > u32::MAX as usize - 288
            {
                return Err("invalid SS4 replacement".into());
            }
            walk_ids.push(w);
            offsets.push(flat.len() as u32);
            for term in &s.terms {
                flat.push(term[0] as u64);
                flat.push(term[1] as u64);
                flat.push(term[2] as u64);
            }
            ranks.push(s.terms.len() as u32);
        }
        if unsafe {
            fg_ss4_replace_walks(
                self.h,
                walk_ids.as_ptr(),
                flat.as_ptr(),
                ranks.as_ptr(),
                offsets.as_ptr(),
                replacements.len() as i32,
                i32::from(update_best),
            )
        } != 0
        {
            return Err(err());
        }
        Ok(())
    }

    /// Force deterministic 2->4 elliptic bridge moves on selected walks (used for exact GPU tests
    /// and host-triggered escapes).
    pub fn force_bridge_2to4(&mut self, moves: &[(i32, i32, i32, i32, u16)]) -> Result<(), String> {
        if moves.is_empty() {
            return Ok(());
        }
        let metrics = self.eval_metrics(false)?;
        let mut ws = Vec::with_capacity(moves.len());
        let mut is = Vec::with_capacity(moves.len());
        let mut js = Vec::with_capacity(moves.len());
        let mut ms = Vec::with_capacity(moves.len());
        let mut vs = Vec::with_capacity(moves.len());
        let mut targets = std::collections::HashSet::new();
        for &(w, i, j, m, v) in moves {
            self.check_walk(w)?;
            if !targets.insert(w)
                || i == j
                || i < 0
                || j < 0
                || i.max(j) >= metrics[w as usize].rank
                || metrics[w as usize].rank as usize + 2 > 32 * self.slots
                || !(0..=1).contains(&m)
                || !(1..1024).contains(&v)
            {
                return Err("invalid forced bridge".into());
            }
            ws.push(w);
            is.push(i);
            js.push(j);
            ms.push(m);
            vs.push(v);
        }
        if unsafe {
            fg_ss4_force_bridge_2to4(
                self.h,
                ws.as_ptr(),
                is.as_ptr(),
                js.as_ptr(),
                ms.as_ptr(),
                vs.as_ptr(),
                moves.len() as i32,
            )
        } != 0
        {
            return Err(err());
        }
        Ok(())
    }

    /// Cumulative flow and stall counts. Five bounded event queues per stream are drained once per epoch.
    pub fn drain_trace(&mut self) -> Result<(Trace, Vec<Event>), String> {
        let mut trace = Trace {
            flow: [Flow::default(); 3],
            filled: [0; EVENT_QUEUES],
            stalls: [0; STALL_BINS],
        };
        // Event is repr(C) with integer fields. Every bit pattern is valid.
        let mut events =
            vec![unsafe { std::mem::zeroed::<Event>() }; EVENT_QUEUES * EVENT_CAPACITY];
        if unsafe {
            fg_ss4_drain(
                self.h,
                &mut trace,
                std::mem::size_of::<Trace>(),
                events.as_mut_ptr(),
                std::mem::size_of_val(events.as_slice()),
            )
        } != 0
        {
            return Err(err());
        }
        let mut i = 0;
        events.retain(|_| {
            let keep = (i % EVENT_CAPACITY) < trace.filled[i / EVENT_CAPACITY] as usize;
            i += 1;
            keep
        });
        events.sort_by_key(|e| (e.step, e.walk));
        Ok((trace, events))
    }
}

impl Drop for GpuSs4Search {
    fn drop(&mut self) {
        unsafe { fg_ss4_destroy(self.h) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_ss4_orbit_lut_and_bridge_are_valid() {
        let lut = gpu_orbit_lut().unwrap();
        let mut counts = [0usize; 7];
        for &o in &lut {
            counts[o as usize] += 1;
        }
        assert_eq!(counts, [1, 15, 105, 35, 420, 280, 168]);

        let start = Scheme::naive_in(GpuSs4Search::ss4_format(), Ring::F2);
        let p = GpuSs4Params {
            walks: 32,
            probes: 16,
            slack: 6,
            target: 0,
            plus_denom: 0,
            flags: 1 | 2 | 8 | 16 | 32 | 64,
            exploit_walks: 8,
            preserve_walks: 12,
            trap_stall_steps: 64,
            elliptic_protect_steps: 64,
            ss4_flags: SS4_FLAG_PLUS_FILTER
                | SS4_FLAG_ELLIPTIC_BRIDGE
                | SS4_FLAG_TRAP_BREAKER
                | SS4_FLAG_TAU_RESTART
                | SS4_FLAG_ELLIPTIC_PRESERVE,
            plateau: 256,
            seed: 42,
        };
        let mut g = GpuSs4Search::new_multi(&[start], p).unwrap();
        // Force a 2->4 elliptic bridge on walk 0 (exploit) and walk 20 (escape hard-preserve).
        g.force_bridge_2to4(&[(0, 0, 5, 0, 0x013), (20, 0, 5, 0, 0x013)])
            .unwrap();
        let after = g.current_scheme(0).unwrap();
        after.verify().unwrap();
        let after20 = g.current_scheme(20).unwrap();
        after20.verify().unwrap();
        // Replace walk 21 with `after20` (`update_best = true`) and verify best_rank + protect_rem are updated.
        g.replace_walks(&[(21, &after20)], true).unwrap();
        let m_pre = g.eval_metrics(false).unwrap();
        assert_eq!(m_pre[21].best_rank, after20.rank() as i32);
        assert_eq!(m_pre[21].protect_rem, 64);
        assert!(m_pre[21].elliptic_o36 > 0);
        // Copy elliptic walk 20 into walk 22 with `force_update_best = true, init_protect_steps = 48`.
        g.copy_walks(&[(22, 20)], false, true, 48).unwrap();
        let m_cp = g.eval_metrics(false).unwrap();
        assert_eq!(m_cp[22].best_rank, m_pre[20].rank);
        assert_eq!(m_cp[22].protect_rem, 48);
        assert!(m_cp[22].elliptic_o36 > 0);

        let r = g.step(2000).unwrap();
        assert!(r.counters.flips > 0);
        let best = g.best_scheme(r.best_walk).unwrap();
        best.verify().unwrap();
        assert_eq!(best.rank(), r.best_rank);
        let metrics = g.eval_metrics(false).unwrap();
        assert_eq!(metrics.len(), 32);
        assert_eq!(metrics[0].stream, 0);
        assert_eq!(metrics[8].stream, 1);
        // Hard-preserve walk 20 started with elliptic factors and must retain elliptic_o36 > 0 across 2000 steps.
        assert!(
            metrics[20].elliptic_o36 > 0,
            "hard-preserve walk 20 lost its elliptic factor: {:?}",
            metrics[20]
        );
        assert!(
            r.counters.bridge_2to4_survived_100steps > 0,
            "expected > 0 bridges surviving 100 steps with fixed protection"
        );
    }
}
