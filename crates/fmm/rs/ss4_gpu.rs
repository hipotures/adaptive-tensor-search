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

pub struct GpuSs4StepResult {
    pub best_rank: usize,
    pub best_walk: i32,
    pub counters: GpuSs4Counters,
    pub kernel_ms: f32,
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
    fn fg_ss4_force_bridge_2to4(
        h: *mut c_void,
        walk_ids: *const i32,
        i_idx: *const i32,
        j_idx: *const i32,
        modes: *const i32,
        vecs: *const u16,
        n: i32,
    ) -> i32;
    fn fg_ss4_stall_samples(
        h: *mut c_void,
        out_samples: *mut u32,
        cap: u32,
        out_count: *mut u32,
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

pub struct GpuSs4Search {
    h: *mut c_void,
    pub slots: usize,
    pub walks: usize,
    pub params: GpuSs4Params,
}

impl GpuSs4Search {
    pub fn ss4_format() -> Format {
        Format::Struct(StructOp::Mul(Kind::S, Kind::S), 4)
    }

    pub fn new_multi(starts: &[Scheme], p: GpuSs4Params) -> Result<Self, String> {
        let ss4_fmt = Self::ss4_format();
        if starts.is_empty() {
            return Err("GpuSs4Search requires at least one start scheme".into());
        }
        let mut flat = Vec::new();
        let mut ranks = Vec::with_capacity(starts.len());
        let mut offsets = Vec::with_capacity(starts.len());
        for s in starts {
            if s.fmt != ss4_fmt || s.ring != Ring::F2 {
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
            for term in &reduced {
                flat.push(term[0] as u64);
                flat.push(term[1] as u64);
                flat.push(term[2] as u64);
            }
            ranks.push(
                u32::try_from(reduced.len()).map_err(|_| "start rank exceeds ABI range")?,
            );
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
            params: p,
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
        Ok(GpuSs4StepResult {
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
        let mut terms = Vec::with_capacity(n as usize);
        for chunk in buf[..3 * n as usize].chunks_exact(3) {
            terms.push([u128::from(chunk[0]), u128::from(chunk[1]), u128::from(chunk[2])]);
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
        for &(w, s) in replacements {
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
    pub fn force_bridge_2to4(
        &mut self,
        moves: &[(i32, i32, i32, i32, u16)],
    ) -> Result<(), String> {
        if moves.is_empty() {
            return Ok(());
        }
        let mut ws = Vec::with_capacity(moves.len());
        let mut is = Vec::with_capacity(moves.len());
        let mut js = Vec::with_capacity(moves.len());
        let mut ms = Vec::with_capacity(moves.len());
        let mut vs = Vec::with_capacity(moves.len());
        for &(w, i, j, m, v) in moves {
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

    pub fn stall_samples(&self, max_samples: usize) -> Result<Vec<u32>, String> {
        let cap = max_samples.min(65536) as u32;
        let mut buf = vec![0u32; cap as usize];
        let mut count = 0u32;
        if unsafe { fg_ss4_stall_samples(self.h, buf.as_mut_ptr(), cap, &mut count) } != 0 {
            return Err(err());
        }
        buf.truncate(count as usize);
        Ok(buf)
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
