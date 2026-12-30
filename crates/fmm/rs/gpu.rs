//! Safe wrapper over the CUDA warp-per-walk flip-graph search (cuda/).

use crate::scheme::{Ring, Scheme};
use crate::walk::Walker;
use std::ffi::{CStr, c_char, c_void};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuParams {
    pub walks: u32,
    /// 0, 1 or 2 for 32-, 64- or 128-coordinate CUDA kernels.
    pub wide: u32,
    /// Probe rounds per step.
    pub probes: u32,
    pub slack: u32,
    pub target: u32,
    /// Plus transition with probability 1/plus_denom after a step without a flip (0 = off).
    pub plus_denom: u32,
    /// Bit 0: full settle (pairwise reduction scan after every move); bit 1: group reductions.
    pub flags: u32,
    /// 0 = F2, 1 = ZT, 2 = F3 (set from the start scheme by `GpuSearch::new`).
    pub ring: u32,
    /// Plus transition after this many steps without a reduction (0 = off).
    pub plateau: u64,
    pub seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuCounters {
    pub flips: u64,
    pub misses: u64,
    pub plus: u64,
    pub resets: u64,
    pub reductions: u64,
    pub groups: u64,
    pub dup_hits: u64,
    pub dup_max: u64,
    pub red_best: u64,
}

unsafe extern "C" {
    fn fg_last_error() -> *const c_char;
    fn fg_create(
        p: *const GpuParams,
        starts: *const u64,
        ranks: *const u32,
        offsets: *const u32,
        n_starts: u32,
        out: *mut *mut c_void,
    ) -> i32;
    fn fg_slots(h: *mut c_void) -> i32;
    fn fg_kernel_info(h: *mut c_void, out: *mut i32);
    fn fg_build_flags() -> i32;
    fn fg_step(h: *mut c_void, steps: u64, best: *mut i32, walk: *mut i32, c: *mut GpuCounters, ms: *mut f32) -> i32;
    fn fg_get_best(h: *mut c_void, walk: i32, out: *mut u64, cap: u32, n: *mut u32) -> i32;
    fn fg_best_ranks(h: *mut c_void, out: *mut i32) -> i32;
    fn fg_best_scores(h: *mut c_void, out: *mut i32) -> i32;
    fn fg_word_bytes(h: *mut c_void) -> i32;
    fn fg_get_all(h: *mut c_void, which: i32, out: *mut c_void, ranks: *mut i32) -> i32;
    fn fg_take_returns(
        h: *mut c_void,
        out_terms: *mut c_void,
        out_walks: *mut i32,
        out_ranks: *mut i32,
        cap: i32,
        total_events: *mut i32,
        captured: *mut i32,
    ) -> i32;
    fn fg_copy_walks(h: *mut c_void, pairs: *const i32, n: i32) -> i32;
    fn fg_destroy(h: *mut c_void);
}

#[derive(Clone, Copy)]
enum FactorLayout {
    Binary32,
    Binary64,
    Binary128,
    Signed32,
    Signed64,
    Signed128,
    Five32,
    Five64,
}

impl FactorLayout {
    fn new(width: usize, ring: Ring) -> Result<Self, String> {
        match (ring, width) {
            (Ring::F5, 0..=32) => Ok(Self::Five32),
            (Ring::F5, 33..=64) => Ok(Self::Five64),
            (Ring::F5, _) => Err("CUDA F5 supports at most 64 coordinates per mode".into()),
            (Ring::F2, 0..=32) => Ok(Self::Binary32),
            (Ring::F2, 33..=64) => Ok(Self::Binary64),
            (Ring::F2, _) => Ok(Self::Binary128),
            (_, 0..=32) => Ok(Self::Signed32),
            (_, 33..=64) => Ok(Self::Signed64),
            (_, _) => Ok(Self::Signed128),
        }
    }

    fn words(self) -> usize {
        match self {
            Self::Binary32 | Self::Binary64 | Self::Signed32 => 1,
            Self::Binary128 | Self::Signed64 | Self::Five32 => 2,
            Self::Signed128 | Self::Five64 => 4,
        }
    }

    fn encode(self, p: u128, n: u128, two: u128, out: &mut Vec<u64>) -> Result<(), String> {
        let word = |mask| u64::try_from(mask).map_err(|_| "factor exceeds CUDA word width");
        let pack32 = |lo: u128, hi: u128| -> Result<u64, String> {
            let l = u32::try_from(lo).map_err(|_| "factor exceeds CUDA 32-bit word width")?;
            let h = u32::try_from(hi).map_err(|_| "factor exceeds CUDA 32-bit word width")?;
            Ok(u64::from(l) | (u64::from(h) << 32))
        };
        match self {
            Self::Binary32 => out.push(u64::from(u32::try_from(p).map_err(|_| "factor exceeds CUDA word width")?)),
            Self::Binary64 => out.push(word(p)?),
            Self::Binary128 => out.extend([p as u64, (p >> 64) as u64]),
            Self::Signed32 => out.push(pack32(p, n)?),
            Self::Signed64 => out.extend([word(p)?, word(n)?]),
            Self::Signed128 => out.extend([p as u64, (p >> 64) as u64, n as u64, (n >> 64) as u64]),
            Self::Five32 => out.extend([pack32(p & !two, n & !two)?, pack32(p & two, n & two)?]),
            Self::Five64 => out.extend([word(p & !two)?, word(n & !two)?, word(p & two)?, word(n & two)?]),
        }
        Ok(())
    }

    fn decode(self, f: &[u64]) -> (u128, u128, u128) {
        let join = |lo, hi| u128::from(lo) | (u128::from(hi) << 64);
        match self {
            Self::Binary32 | Self::Binary64 => (f[0].into(), 0, 0),
            Self::Binary128 => (join(f[0], f[1]), 0, 0),
            Self::Signed32 => ((f[0] as u32).into(), (f[0] >> 32).into(), 0),
            Self::Signed64 => (f[0].into(), f[1].into(), 0),
            Self::Signed128 => (join(f[0], f[1]), join(f[2], f[3]), 0),
            Self::Five32 => {
                let (p, n) = (f[0] as u32, (f[0] >> 32) as u32);
                let (p2, n2) = (f[1] as u32, (f[1] >> 32) as u32);
                (u128::from(p | p2), u128::from(n | n2), u128::from(p2 | n2))
            }
            Self::Five64 => ((f[0] | f[2]).into(), (f[1] | f[3]).into(), (f[2] | f[3]).into()),
        }
    }
}

fn err() -> String {
    unsafe { CStr::from_ptr(fg_last_error()) }.to_string_lossy().into_owned()
}

pub struct GpuSearch {
    h: *mut c_void,
    fmt: crate::scheme::Format,
    ring: Ring,
    layout: FactorLayout,
    pub slots: usize,
    pub walks: usize,
}

pub struct StepResult {
    pub best_rank: usize,
    pub best_walk: i32,
    pub counters: GpuCounters,
    pub kernel_ms: f32,
}

impl GpuSearch {
    /// Borrow the native fg_create handle for synchronous extensions built against
    /// the same walk_common.cuh. Never free it or retain it beyond the borrow.
    #[cfg(feature = "gpu-interop")]
    pub fn as_raw_handle(&mut self) -> *mut c_void { self.h }

    /// `start` is reduced on the host first (same invariant as the kernel maintains).
    pub fn new(start: &Scheme, p: GpuParams) -> Result<Self, String> {
        Self::new_multi(std::slice::from_ref(start), p)
    }

    /// Initialize walks round-robin from one or more schemes sharing the same `(fmt, ring)`.
    pub fn new_multi(starts: &[Scheme], mut p: GpuParams) -> Result<Self, String> {
        let first = starts.first().ok_or_else(|| "new_multi requires at least one scheme".to_string())?;
        for s in starts.iter().skip(1) {
            if s.fmt != first.fmt || s.ring != first.ring {
                return Err(format!(
                    "multi-start mismatch: expected ({}, {}), got ({}, {})",
                    first.fmt, first.ring.name(), s.fmt, s.ring.name()
                ));
            }
        }
        let width = first.fmt.dims().into_iter().max().unwrap();
        let layout = FactorLayout::new(width, first.ring)?;
        p.ring = match first.ring {
            Ring::F2 => 0,
            Ring::ZT => 1,
            Ring::F3 => 2,
            Ring::F5 => 3,
        };
        p.wide = u32::from(width > 32) + u32::from(width > 64);
        let mut flat = Vec::new();
        let mut ranks = Vec::with_capacity(starts.len());
        let mut offsets = Vec::with_capacity(starts.len());
        for start in starts {
            offsets.push(u32::try_from(flat.len()).map_err(|_| "CUDA start buffer exceeds ABI offset range")?);
            let reduced;
            let terms = if start.ring == Ring::F2 {
                reduced = Walker::new(start, 0).terms;
                &reduced
            } else {
                &start.terms
            };
            for (i, term) in terms.iter().enumerate() {
                let neg = start.neg.get(i).copied().unwrap_or([0; 3]);
                let two = start.two_at(i);
                for c in 0..3 {
                    layout.encode(term[c], neg[c], two[c], &mut flat)?;
                }
            }
            ranks.push(u32::try_from(terms.len()).map_err(|_| "CUDA start rank exceeds ABI range")?);
        }
        let mut h = std::ptr::null_mut();
        if unsafe { fg_create(&p, flat.as_ptr(), ranks.as_ptr(), offsets.as_ptr(), starts.len() as u32, &mut h) } != 0 {
            return Err(err());
        }
        let word_bytes = unsafe { fg_word_bytes(h) } as usize;
        if width > 64 && word_bytes != layout.words() * size_of::<u64>() {
            unsafe { fg_destroy(h) };
            return Err("CUDA library does not support 128-coordinate factors; rebuild it from source".into());
        }
        let slots = unsafe { fg_slots(h) } as usize;
        Ok(GpuSearch { h, fmt: first.fmt, ring: first.ring, layout, slots, walks: p.walks as usize })
    }

    pub fn step(&mut self, steps: u64) -> Result<StepResult, String> {
        let (mut best, mut walk, mut c, mut ms) = (0i32, 0i32, GpuCounters::default(), 0f32);
        if unsafe { fg_step(self.h, steps, &mut best, &mut walk, &mut c, &mut ms) } != 0 {
            return Err(err());
        }
        Ok(StepResult { best_rank: best as usize, best_walk: walk, counters: c, kernel_ms: ms })
    }

    /// [registers per thread, resident blocks per SM, warps per block, SMs, shared memory per block]
    /// of the launched kernel; zeros before the first step.
    /// Walk-changing build macros (bit 0 FMM_COMPACT, 1 lean warp draw, 2 lean lane RNG,
    /// 3 FMM_SPEC_RNG, 4 FMM_SPLITMIX).
    pub fn build_flags() -> i32 {
        unsafe { fg_build_flags() }
    }

    pub fn kernel_info(&self) -> [i32; 5] {
        let mut v = [0i32; 5];
        unsafe { fg_kernel_info(self.h, v.as_mut_ptr()) };
        v
    }

    pub fn best_ranks(&self) -> Result<Vec<i32>, String> {
        let mut v = vec![0i32; self.walks];
        if unsafe { fg_best_ranks(self.h, v.as_mut_ptr()) } != 0 {
            return Err(err());
        }
        Ok(v)
    }

    pub fn best_scores(&self) -> Result<Vec<i32>, String> {
        let mut v = vec![0i32; self.walks];
        if unsafe { fg_best_scores(self.h, v.as_mut_ptr()) } != 0 {
            return Err(err());
        }
        Ok(v)
    }

    /// Replace each `dst` walk by a copy of the best scheme of its `src` walk (disjoint sets).
    pub fn copy_walks(&mut self, pairs: &[(i32, i32)]) -> Result<(), String> {
        let flat: Vec<i32> = pairs.iter().flat_map(|&(d, s)| [d, s]).collect();
        if unsafe { fg_copy_walks(self.h, flat.as_ptr(), pairs.len() as i32) } != 0 {
            return Err(err());
        }
        Ok(())
    }

    fn empty_scheme(&self, rank: usize) -> Scheme {
        Scheme {
            fmt: self.fmt,
            ring: self.ring,
            terms: Vec::with_capacity(rank),
            neg: if self.ring.is_signed() { Vec::with_capacity(rank) } else { Vec::new() },
            two: if self.ring == Ring::F5 { Vec::with_capacity(rank) } else { Vec::new() },
        }
    }

    fn append_term(&self, scheme: &mut Scheme, factors: [&[u64]; 3]) {
        let [a, b, c] = factors.map(|f| self.layout.decode(f));
        let p = [a.0, b.0, c.0];
        let n = [a.1, b.1, c.1];
        if p == [0; 3] && n == [0; 3] {
            return;
        }
        scheme.terms.push(p);
        if self.ring.is_signed() {
            scheme.neg.push(n);
        }
        if self.ring == Ring::F5 {
            scheme.two.push([a.2, b.2, c.2]);
        }
    }

    /// Every walk's scheme: `best = false` its current state, `true` its best scheme so far.
    pub fn all_schemes(&self, best: bool) -> Result<Vec<Scheme>, String> {
        self.all_schemes_ranked(best, 0, usize::MAX)
    }

    /// Schemes of walks whose rank lies in `min_rank..=max_rank`, filtering `ranks[w]`
    /// before allocating or decoding `Scheme`s.
    pub fn all_schemes_ranked(&self, best: bool, min_rank: usize, max_rank: usize) -> Result<Vec<Scheme>, String> {
        if min_rank > max_rank { return Ok(Vec::new()); }
        // One rank per walk is much smaller than every lane of every slot.
        // For sparse hits use the existing single-walk ABI. Keep the bulk path
        // for dense populations to avoid thousands of synchronous copies.
        if best && (min_rank != 0 || max_rank != usize::MAX) {
            let ranks = self.best_ranks()?;
            let hits: Vec<_> = ranks.iter().enumerate()
                .filter(|&(_, &r)| r >= 0 && (min_rank..=max_rank).contains(&(r as usize)))
                .collect();
            if hits.len() <= (self.walks / 16).clamp(1, 128) {
                return hits.into_iter().map(|(i, &rank)| {
                    let s = self.best_scheme(i as i32)?;
                    if s.rank() != rank as usize {
                        return Err(format!("CUDA walk {i} rank {rank} disagrees with {} terms", s.rank()));
                    }
                    Ok(s)
                }).collect();
            }
        }
        let per = self.slots * 3 * 32;
        let cells = self.walks * per;
        let mut ranks = vec![0i32; self.walks];
        let lanes = self.layout.words();
        let wb = unsafe { fg_word_bytes(self.h) };
        enum RawWords {
            U32(Vec<u32>),
            U64(Vec<u64>),
        }
        let raw = if wb == 4 {
            debug_assert_eq!(lanes, 1);
            let mut v = vec![0u32; cells];
            if unsafe { fg_get_all(self.h, best as i32, v.as_mut_ptr().cast(), ranks.as_mut_ptr()) } != 0 {
                return Err(err());
            }
            RawWords::U32(v)
        } else {
            let mut v = vec![0u64; cells * lanes];
            if unsafe { fg_get_all(self.h, best as i32, v.as_mut_ptr().cast(), ranks.as_mut_ptr()) } != 0 {
                return Err(err());
            }
            RawWords::U64(v)
        };
        let matching = ranks.iter().filter(|&&rk| rk >= 0 && (min_rank..=max_rank).contains(&(rk as usize))).count();
        let mut out = Vec::with_capacity(matching);
        if matching == 0 {
            return Ok(out);
        }
        for (w, &rank) in ranks.iter().enumerate() {
            if rank < 0 {
                continue;
            }
            let r = rank as usize;
            if r < min_rank || r > max_rank {
                continue;
            }
            let mut scheme = self.empty_scheme(r);
            for slot in 0..self.slots {
                for lane in 0..32 {
                    match &raw {
                        RawWords::U32(v) => {
                            let base = &v[w * per..(w + 1) * per];
                            let a = [u64::from(base[(slot * 3) * 32 + lane])];
                            let b = [u64::from(base[(slot * 3 + 1) * 32 + lane])];
                            let c = [u64::from(base[(slot * 3 + 2) * 32 + lane])];
                            self.append_term(&mut scheme, [&a, &b, &c]);
                        }
                        RawWords::U64(v) => {
                            let base = &v[w * per * lanes..(w + 1) * per * lanes];
                            self.append_term(&mut scheme, [0, 1, 2].map(|c| {
                                let idx = ((slot * 3 + c) * 32 + lane) * lanes;
                                &base[idx..idx + lanes]
                            }));
                        }
                    }
                }
            }
            if scheme.rank() != r {
                return Err(format!("CUDA walk {w} rank {r} disagrees with {} terms", scheme.rank()));
            }
            out.push(scheme);
        }
        Ok(out)
    }

    pub fn best_scheme(&self, walk: i32) -> Result<Scheme, String> {
        if walk < 0 || walk as usize >= self.walks {
            return Err(format!("invalid CUDA walk index {walk}"));
        }
        let cap = 32 * self.slots as u32;
        let words = self.layout.words();
        let mut buf = vec![0u64; 3 * words * cap as usize];
        let mut n = 0u32;
        if unsafe { fg_get_best(self.h, walk, buf.as_mut_ptr(), cap, &mut n) } != 0 {
            return Err(err());
        }
        if n > cap {
            return Err(format!("CUDA walk returned {n} terms for capacity {cap}"));
        }
        let mut scheme = self.empty_scheme(n as usize);
        for c in buf[..3 * words * n as usize].chunks_exact(3 * words) {
            self.append_term(&mut scheme, [&c[..words], &c[words..2 * words], &c[2 * words..]]);
        }
        Ok(scheme)
    }

    /// Retrieve passive return-to-best samples captured during the previous `step()`.
    /// Returns `(total_events, Vec<(walk_id, scheme)>)`.
    pub fn take_returns(&self) -> Result<(usize, Vec<(i32, Scheme)>), String> {
        const RET_CAP: usize = 1024;
        let per = self.slots * 3 * 32;
        let lanes = self.layout.words();
        let wb = unsafe { fg_word_bytes(self.h) };
        let mut out_walks = vec![0i32; RET_CAP];
        let mut out_ranks = vec![0i32; RET_CAP];
        let mut total_events = 0i32;
        let mut captured = 0i32;
        enum RawRet {
            U32(Vec<u32>),
            U64(Vec<u64>),
        }
        let raw = if wb == 4 {
            debug_assert_eq!(lanes, 1);
            let mut v = vec![0u32; RET_CAP * per];
            if unsafe {
                fg_take_returns(
                    self.h,
                    v.as_mut_ptr().cast(),
                    out_walks.as_mut_ptr(),
                    out_ranks.as_mut_ptr(),
                    RET_CAP as i32,
                    &mut total_events,
                    &mut captured,
                )
            } != 0
            {
                return Err(err());
            }
            RawRet::U32(v)
        } else {
            let mut v = vec![0u64; RET_CAP * per * lanes];
            if unsafe {
                fg_take_returns(
                    self.h,
                    v.as_mut_ptr().cast(),
                    out_walks.as_mut_ptr(),
                    out_ranks.as_mut_ptr(),
                    RET_CAP as i32,
                    &mut total_events,
                    &mut captured,
                )
            } != 0
            {
                return Err(err());
            }
            RawRet::U64(v)
        };
        let n = captured.max(0) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let r = out_ranks[i];
            if r < 0 {
                return Err(format!("return sample entry {i} has negative rank {r}"));
            }
            let r_usize = r as usize;
            let mut scheme = self.empty_scheme(r_usize);
            for slot in 0..self.slots {
                for lane in 0..32 {
                    match &raw {
                        RawRet::U32(v) => {
                            let base = &v[i * per..(i + 1) * per];
                            let a = [u64::from(base[(slot * 3) * 32 + lane])];
                            let b = [u64::from(base[(slot * 3 + 1) * 32 + lane])];
                            let c = [u64::from(base[(slot * 3 + 2) * 32 + lane])];
                            self.append_term(&mut scheme, [&a, &b, &c]);
                        }
                        RawRet::U64(v) => {
                            let base = &v[i * per * lanes..(i + 1) * per * lanes];
                            self.append_term(
                                &mut scheme,
                                [0, 1, 2].map(|c| {
                                    let idx = ((slot * 3 + c) * 32 + lane) * lanes;
                                    &base[idx..idx + lanes]
                                }),
                            );
                        }
                    }
                }
            }
            if scheme.rank() != r_usize {
                return Err(format!(
                    "return sample entry {i} (walk {}) decoded {} terms, expected rank {r_usize}",
                    out_walks[i],
                    scheme.rank()
                ));
            }
            out.push((out_walks[i], scheme));
        }
        Ok((total_events.max(0) as usize, out))
    }
}

impl Drop for GpuSearch {
    fn drop(&mut self) {
        unsafe { fg_destroy(self.h) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheme::Format;

    fn params(target: u32, plateau: u64, plus_denom: u32) -> GpuParams {
        GpuParams { walks: 64, wide: 0, probes: 8, slack: 3, target, plus_denom, flags: 3, ring: 0, plateau, seed: 5 }
    }

    #[test]
    fn gpu_128_coordinate_factors_and_large_slots() {
        for (fmt, ring) in [
            ("1x1x128", Ring::F2), ("1x1x128", Ring::F3), ("1x1x128", Ring::ZT),
            ("ug9", Ring::F2), ("ug9", Ring::F3), ("ug10", Ring::F3),
            ("ug10", Ring::ZT), ("sg10", Ring::ZT),
        ] {
            let start = Scheme::naive_in(Format::parse(fmt).unwrap(), ring);
            let mut gpu = GpuSearch::new(&start, GpuParams {
                walks: 32, flags: 11, ..params(0, 300, 4)
            }).unwrap();
            assert!(gpu.slots * 32 > start.rank());
            let before = gpu.best_scheme(0).unwrap();
            before.verify().unwrap();
            let step = gpu.step(400).unwrap();
            assert!(step.counters.flips > 0, "{fmt} {ring:?}");
            let best = gpu.best_scheme(step.best_walk).unwrap();
            assert_eq!(best.rank(), step.best_rank);
            best.verify().unwrap();
            let receiver = (step.best_walk + 1) % 32;
            gpu.copy_walks(&[(receiver, step.best_walk)]).unwrap();
            assert_eq!(gpu.best_scheme(receiver).unwrap(), best);
            let current = gpu.all_schemes(false).unwrap();
            current.first().unwrap().verify().unwrap();
            current.last().unwrap().verify().unwrap();
        }
    }

    /// Every walk's best scheme must verify and have the reported rank, under both plus policies,
    /// for a narrow (u32) and a wide (u64) format.
    #[test]
    fn gpu_best_schemes_are_valid() {
        for (fmt, plateau, denom, flags) in [((3, 3, 3), 200, 0, 1), ((4, 4, 4), 0, 4, 2), ((6, 6, 3), 300, 4, 3), ((5, 5, 5), 500, 4, 2)] {
            let f = Format::new(fmt.0, fmt.1, fmt.2).unwrap();
            let mut g = GpuSearch::new(&Scheme::naive(f), GpuParams { flags, ..params(0, plateau, denom) }).unwrap();
            for _ in 0..3 {
                let r = g.step(20_000).unwrap();
                assert!(r.counters.flips > 0);
                for w in [0, 17, 63, r.best_walk] {
                    let s = g.best_scheme(w).unwrap();
                    s.verify().unwrap_or_else(|e| panic!("{f} walk {w}: {e}"));
                }
                let s = g.best_scheme(r.best_walk).unwrap();
                assert_eq!(s.rank(), r.best_rank);
            }
        }
    }

    #[test]
    fn gpu_sparse_rank_filter_matches_bulk() {
        let seed=Scheme::naive_in(Format::parse("3x3x3").unwrap(),Ring::F3);
        let mut g=GpuSearch::new(&seed,GpuParams{flags:11,..params(0,500,4)}).unwrap();
        let best=g.step(20_000).unwrap().best_walk;
        let s=g.best_scheme(best).unwrap();
        assert!(s.rank()<seed.rank());
        let mut inputs=vec![seed;64];
        inputs[23]=s.clone();
        let g=GpuSearch::new_multi(&inputs,GpuParams{flags:11,..params(0,500,4)}).unwrap();
        assert!(g.all_schemes_ranked(true,0,s.rank()-1).unwrap().is_empty());
        let sparse=g.all_schemes_ranked(true,s.rank(),s.rank()).unwrap();
        assert_eq!(sparse.len(),1);
        sparse[0].verify().unwrap();
        assert_eq!(sparse[0].fingerprint(),g.all_schemes(true).unwrap()[23].fingerprint());
    }

    #[test]
    fn gpu_all_schemes_are_valid() {
        let start = Scheme::naive(Format::new(3, 3, 4).unwrap());
        let mut g = GpuSearch::new(&start, params(0, 1000, 4)).unwrap();
        g.step(20_000).unwrap();
        for best in [false, true] {
            let all = g.all_schemes(best).unwrap();
            assert_eq!(all.len(), 64);
            for s in &all {
                s.verify().unwrap();
            }
            let min_r = all.iter().map(|s| s.rank()).min().unwrap();
            let filtered = g.all_schemes_ranked(best, min_r, min_r).unwrap();
            let expected: Vec<Scheme> = all.into_iter().filter(|s| s.rank() == min_r).collect();
            assert_eq!(filtered, expected);
            assert!(g.all_schemes_ranked(best, 1, 0).unwrap().is_empty());
        }
    }

    #[test]
    fn gpu_copy_walks_keeps_validity() {
        let f = Format::new(4, 4, 4).unwrap();
        let mut g = GpuSearch::new(&Scheme::naive(f), params(0, 1000, 4)).unwrap();
        g.step(20_000).unwrap();
        let br = g.best_ranks().unwrap();
        let src = (0..br.len()).min_by_key(|&i| br[i]).unwrap() as i32;
        let pairs: Vec<(i32, i32)> = (0..64).filter(|&w| w != src).map(|w| (w, src)).collect();
        g.copy_walks(&pairs).unwrap();
        let br2 = g.best_ranks().unwrap();
        assert!(br2.iter().all(|&r| r == br[src as usize]));
        g.step(20_000).unwrap();
        for w in 0..64 {
            g.best_scheme(w).unwrap().verify().unwrap();
        }
    }

    /// ZT: every walk's best scheme is valid over Z, for several formats; finds Strassen's 7.
    #[test]
    fn gpu_zt_schemes_are_valid() {
        for (fmt, plateau, denom) in [((2, 2, 2), 200, 4), ((3, 3, 3), 300, 4), ((4, 4, 4), 1000, 4), ((3, 4, 5), 500, 0)] {
            let f = Format::new(fmt.0, fmt.1, fmt.2).unwrap();
            let start = Scheme::naive_in(f, Ring::ZT);
            let mut g = GpuSearch::new(&start, GpuParams { flags: 1, ..params(0, plateau, denom) }).unwrap();
            for _ in 0..3 {
                let r = g.step(20_000).unwrap();
                assert!(r.counters.flips > 0, "{f}: no flips");
                for w in [0, 31, 63, r.best_walk] {
                    let s = g.best_scheme(w).unwrap();
                    assert_eq!(s.ring, Ring::ZT);
                    s.verify().unwrap_or_else(|e| panic!("{f} walk {w}: {e}"));
                }
                assert_eq!(g.best_scheme(r.best_walk).unwrap().rank(), r.best_rank);
            }
        }
        let f = Format::new(2, 2, 2).unwrap();
        let mut g = GpuSearch::new(&Scheme::naive_in(f, Ring::ZT), GpuParams { flags: 1, ..params(7, 200, 4) }).unwrap();
        let mut best = 8;
        for _ in 0..20 {
            best = g.step(20_000).unwrap().best_rank;
            if best <= 7 {
                break;
            }
        }
        assert_eq!(best, 7, "Strassen rank over Z not found");
    }

    /// Shared-memory term storage (flags bit 3) runs exactly the same walk as register storage:
    /// identical counters, ranks and schemes after several launches, for u32, u64 and ZT, with
    /// random and cyclic probing and with lane shuffles (flags bit 4); all schemes stay valid.
    #[test]
    fn gpu_smem_matches_registers() {
        if GpuSearch::build_flags() & 1 != 0 {
            eprintln!("skipped: FMM_COMPACT remaps slots in the shared-memory kernels only");
            return;
        }
        let cases = [((4, 4, 4), Ring::F2), ((5, 5, 5), Ring::F2), ((6, 6, 6), Ring::F2), ((4, 4, 5), Ring::ZT)];
        for (fmt, ring) in cases {
            for cyclic in [0u32, 4, 16, 20] {
                let f = Format::new(fmt.0, fmt.1, fmt.2).unwrap();
                let start = Scheme::naive_in(f, ring);
                let run = |flags: u32| {
                    let mut g = GpuSearch::new(&start, GpuParams { flags, ..params(0, 2000, 4) }).unwrap();
                    let mut out = Vec::new();
                    for _ in 0..3 {
                        let c = g.step(20_000).unwrap().counters;
                        out.push((c.flips, c.misses, c.plus, c.resets, c.reductions));
                    }
                    (out, g.best_ranks().unwrap(), g.all_schemes(false).unwrap())
                };
                let (cr, rr, sr) = run(1 | cyclic);
                let (cs, rs, ss) = run(1 | cyclic | 8);
                assert_eq!(cr, cs, "{f} {ring:?} cyclic={cyclic}: counters differ");
                assert_eq!(rr, rs, "{f} {ring:?} cyclic={cyclic}: best ranks differ");
                assert!(sr.iter().zip(&ss).all(|(a, b)| a.terms == b.terms), "{f}: schemes differ");
                for s in &ss {
                    s.verify().unwrap_or_else(|e| panic!("{f} {ring:?} cyclic={cyclic}: {e}"));
                }
                assert!(cr[2].0 > 0);
            }
        }
    }

    /// Full-settle invariant over F2 after many launches, for every storage/probe variant built in
    /// (and for FMM_COMPACT builds, whose removals move terms between slots): no zero factor and
    /// no two terms of a walk's current scheme agree in two modes; every scheme verifies.
    #[test]
    fn gpu_settle_invariant_holds() {
        for (fmt, flags) in [((4, 4, 4), 9u32), ((5, 5, 5), 9), ((6, 6, 6), 9), ((4, 4, 4), 13), ((5, 5, 4), 25), ((4, 4, 4), 1), ((5, 5, 5), 11), ((4, 4, 4), 11)] {
            let f = Format::new(fmt.0, fmt.1, fmt.2).unwrap();
            let mut g = match GpuSearch::new(&Scheme::naive(f), GpuParams { flags, ..params(0, 500, 4) }) {
                // FMM_COMPACT builds reject lane shuffle with shared memory
                Err(e) if flags & 16 != 0 && format!("{e}").contains("lane shuffle") => continue,
                r => r.unwrap(),
            };
            for _ in 0..4 {
                g.step(20_000).unwrap();
            }
            for s in g.all_schemes(false).unwrap() {
                s.verify().unwrap_or_else(|e| panic!("{f} flags {flags}: {e}"));
                for (i, a) in s.terms.iter().enumerate() {
                    assert!(a.iter().all(|&x| x != 0), "{f} flags {flags}: zero factor");
                    for b in &s.terms[i + 1..] {
                        let same = (0..3).filter(|&d| a[d] == b[d]).count();
                        assert!(same < 2, "{f} flags {flags}: two terms agree in {same} modes");
                    }
                }
            }
        }
    }

    /// ZT version of the settle invariant (covers ZT + shared memory, and ZT + compaction in
    /// FMM_COMPACT builds): no zero factor, and no pair agreeing up to sign in two modes whose
    /// merge (the kernel's rule: u_k += s_i s_j q_k on the remaining mode k) stays ternary.
    #[test]
    fn gpu_zt_settle_invariant_holds() {
        let zneg = |(p, n): (u128, u128)| (n, p);
        let zeq = |u: (u128, u128), v: (u128, u128)| if u == v { 1 } else if u == zneg(v) { -1 } else { 0 };
        let ternary_sum = |u: (u128, u128), v: (u128, u128)| ((u.0 & v.0) | (u.1 & v.1)) == 0;
        for (fmt, flags) in [((4, 4, 4), 9u32), ((4, 4, 5), 9), ((3, 4, 5), 13), ((4, 4, 4), 1), ((4, 4, 4), 29)] {
            let f = Format::new(fmt.0, fmt.1, fmt.2).unwrap();
            let mut g = GpuSearch::new(&Scheme::naive_in(f, Ring::ZT), GpuParams { flags, ..params(0, 2000, 0) }).unwrap();
            for _ in 0..4 {
                g.step(20_000).unwrap();
            }
            for sch in g.all_schemes(false).unwrap() {
                sch.verify().unwrap_or_else(|e| panic!("{f} flags {flags}: {e}"));
                let items: Vec<[(u128, u128); 3]> = sch.terms.iter().zip(&sch.neg).map(|(p, n)| [(p[0], n[0]), (p[1], n[1]), (p[2], n[2])]).collect();
                for (i, q) in items.iter().enumerate() {
                    assert!(q.iter().all(|&(p, n)| (p | n) != 0), "{f} flags {flags}: zero factor");
                    for u in &items[i + 1..] {
                        let sg = [zeq(u[0], q[0]), zeq(u[1], q[1]), zeq(u[2], q[2])];
                        if sg.iter().filter(|&&x| x != 0).count() < 2 {
                            continue;
                        }
                        let k = if sg[0] == 0 { 0 } else if sg[1] == 0 { 1 } else { 2 };
                        let sig = (0..3).filter(|&j| j != k).map(|j| sg[j]).product::<i32>();
                        let add = if sig > 0 { q[k] } else { zneg(q[k]) };
                        let add2 = if sig > 0 { u[k] } else { zneg(u[k]) };
                        assert!(!ternary_sum(u[k], add) && !ternary_sum(q[k], add2), "{f} flags {flags}: mergeable pair left");
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_finds_rank_23() {
        let f = Format::new(3, 3, 3).unwrap();
        let mut g = GpuSearch::new(&Scheme::naive(f), params(23, 1000, 0)).unwrap();
        let mut best = 27;
        for _ in 0..50 {
            best = g.step(50_000).unwrap().best_rank;
            if best <= 23 {
                break;
            }
        }
        assert_eq!(best, 23);
    }

    #[test]
    fn gpu_f3_schemes_are_valid() {
        for (fmt, flags) in [
            (Format::new(3, 3, 3).unwrap(), 9u32),
            (Format::Octonion, 9),
            (Format::Octonion, 29),
            (Format::new(3, 3, 3).unwrap(), 31),
            (Format::Octonion, 31),
        ] {
            let start = Scheme::naive_in(fmt, Ring::F3);
            let mut g = GpuSearch::new(&start, GpuParams { flags, ..params(0, 200, 4) }).unwrap();
            let r = g.step(5000).unwrap();
            assert!(r.counters.flips > 0);
            if flags & 2 != 0 {
                assert!(r.counters.groups > 0, "{fmt} flags {flags}: expected F3 group reductions");
            }
            for w in 0..8 {
                let s = g.best_scheme(w).unwrap();
                assert_eq!(s.ring, Ring::F3);
                s.verify().unwrap();
            }
        }
    }

    #[test]
    fn gpu_f5_schemes_are_valid() {
        // D003: F5 walks (F3 kernel path with mod-5 factor sums) on narrow, wide and rectangular formats.
        for (name, flags) in [("3x3x3", 9u32), ("3x3x3", 29), ("oct", 9), ("uw6", 29), ("kk6", 9), ("ug4x8", 29)] {
            let f = Format::parse(name).unwrap();
            let start = Scheme::naive_in(f, Ring::F5);
            start.verify().unwrap();
            let mut g = GpuSearch::new(&start, GpuParams { walks: 32, flags, ..params(0, 200, 4) }).unwrap();
            let r = g.step(20_000).unwrap();
            assert!(r.counters.flips > 0, "{name}: expected flips");
            // Sign-only matching (u ~ -u, not u ~ 2u) makes F5 walks descend slower than F3; only validity is asserted.
            for w in [0, 7, r.best_walk] {
                let s = g.best_scheme(w).unwrap();
                assert_eq!(s.ring, Ring::F5);
                s.verify().unwrap_or_else(|e| panic!("{name} F5 walk {w}: {e}"));
            }
            let all = g.all_schemes(true).unwrap();
            assert_eq!(all.len(), 32);
            for s in &all {
                s.verify().unwrap_or_else(|e| panic!("{name} F5 all_schemes: {e}"));
            }
            let txt = all[0].to_text("t", "test");
            assert_eq!(Scheme::parse(&txt).unwrap(), all[0]);
            g.copy_walks(&[(1, 0)]).unwrap();
            assert_eq!(g.best_scheme(1).unwrap().rank(), g.best_scheme(0).unwrap().rank());
        }
        // v23/v24: F5 supports full projective matching (u ~ +-2u) and group reductions (flags bit 1; 3947 = tempered, no density heating).
        let start = Scheme::naive_in(Format::new(3, 3, 3).unwrap(), Ring::F5);
        let mut g = GpuSearch::new(&start, GpuParams { walks: 64, flags: 3947, slack: 4, ..params(0, 500, 0) }).unwrap();
        let mut r = g.step(600_000).unwrap();
        for _ in 0..4 {
            if r.best_rank < start.rank() {
                break;
            }
            r = g.step(600_000).unwrap();
        }
        assert!(r.counters.flips > 0, "F5+groups: expected flips");
        assert!(r.counters.groups > 0, "F5+groups: expected group reductions");
        assert!(r.best_rank < start.rank(), "F5+groups 3x3x3 should reduce below 27, got {}", r.best_rank);
        for s in g.all_schemes(true).unwrap() {
            assert_eq!(s.ring, Ring::F5);
            s.verify().unwrap_or_else(|e| panic!("F5+groups scheme invalid: {e}"));
        }
        // Verify full projective merge (u ~ 2u) in F5 settle: scale one term by (2a)(x)(2b)(x)(4c) = a(x)b(x)c.
        let mut s2 = Scheme::naive_in(Format::new(2, 2, 2).unwrap(), Ring::F5);
        // Add a dummy pair t0 + (-t0) where the copy is scaled (2 a0)(x)(2 b0)(x)(c0) = 4 t0 = -t0 mod 5,
        // plus one valid copy t0, so only projective zeq(2u, u) merges them!
        let a0 = s2.terms[0][0];
        let b0 = s2.terms[0][1];
        let c0 = s2.terms[0][2];
        // t0 = (+1 a0)(x)(+1 b0)(x)(+1 c0); push (+2 a0)(x)(+2 b0)(x)(+1 c0) = 4 t0 = -t0, and (+1 a0)(x)(+1 b0)(x)(+1 c0)
        // Net contribution = (-1 + 1) t0 = 0 mod 5, rank = 10 -> must verify and descend cleanly!
        s2.terms.push([a0, b0, c0]); s2.neg.push([0, 0, 0]); s2.two.push([a0, b0, 0]);
        s2.terms.push([a0, b0, c0]); s2.neg.push([0, 0, 0]); s2.two.push([0, 0, 0]);
        s2.verify().unwrap();
        let mut g2 = GpuSearch::new(&s2, GpuParams { walks: 32, flags: 4075, slack: 4, ..params(7, 500, 0) }).unwrap();
        let r2 = g2.step(50_000).unwrap();
        assert!(r2.best_rank <= 7, "F5 projective 2x2x2 should reach Strassen 7, got {}", r2.best_rank);
        g2.best_scheme(r2.best_walk).unwrap().verify().unwrap();
    }

    #[test]
    fn gpu_wide_signed_schemes_are_valid() {
        for (name, ring, flags) in [("uw6", Ring::ZT, 29u32), ("uk6", Ring::ZT, 9), ("uw6", Ring::F3, 9), ("kk6", Ring::F3, 29)] {
            let f = Format::parse(name).unwrap();
            let start = Scheme::naive_in(f, ring);
            let mut g = GpuSearch::new(&start, GpuParams { walks: 32, flags, ..params(0, 200, 4) }).unwrap();
            let r = g.step(5_000).unwrap();
            assert!(r.counters.flips > 0, "{name} {ring:?}: expected flips");
            for w in [0, 7, r.best_walk] {
                let s = g.best_scheme(w).unwrap();
                assert_eq!(s.ring, ring);
                s.verify().unwrap_or_else(|e| panic!("{name} {ring:?} walk {w}: {e}"));
            }
            let all = g.all_schemes(true).unwrap();
            assert_eq!(all.len(), 32);
            all[0].verify().unwrap();
            g.copy_walks(&[(1, 0)]).unwrap();
            assert_eq!(g.best_scheme(1).unwrap().rank(), g.best_scheme(0).unwrap().rank());
        }
    }

    #[test]
    fn gpu_anchor_drift_and_multi_start() {
        use std::collections::HashSet;
        // 1) Multi-start initializes distinct walks from distinct schemes (different ranks & fingerprints).
        let f = Format::new(3, 3, 3).unwrap();
        let naive_f3 = Scheme::naive_in(f, Ring::F3);
        let mut g0 = GpuSearch::new(&naive_f3, GpuParams { walks: 32, flags: 4075, slack: 4, ..params(23, 500, 0) }).unwrap();
        let bw = g0.step(80_000).unwrap().best_walk;
        let r23 = g0.best_scheme(bw).unwrap();
        assert!(r23.rank() < naive_f3.rank());
        let mut gm = GpuSearch::new_multi(&[naive_f3.clone(), r23.clone()], GpuParams { walks: 16, flags: 4075 | 131072, slack: 4, ..params(0, 500, 0) }).unwrap();
        let br0 = gm.best_ranks().unwrap();
        assert_eq!(br0[0] as usize, naive_f3.rank());
        assert_eq!(br0[1] as usize, r23.rank());
        gm.step(20_000).unwrap();
        for s in gm.all_schemes(true).unwrap() {
            s.verify().unwrap();
        }
        // 2) kAnchorDrift (bit 17 = 131072) drifts best_terms across the equal-rank level set instead of staying frozen at S_0,
        // while keeping walk_id % 8 == 0 pinned to S_0.
        let s0_fp = r23.fingerprint();
        let mut gd = GpuSearch::new(&r23, GpuParams { walks: 32, flags: 4075 | 131072, slack: 4, ..params(0, 500, 0) }).unwrap();
        gd.step(40_000).unwrap();
        let drifted: HashSet<u64> = gd.all_schemes(true).unwrap().into_iter().map(|s| {
            s.verify().unwrap();
            assert!(s.rank() <= r23.rank());
            s.fingerprint()
        }).collect();
        assert!(drifted.len() > 1 || !drifted.contains(&s0_fp), "expected kAnchorDrift to diversify best_terms beyond single seed");
    }

    #[test]
    fn gpu_batch2_features_are_valid() {
        // 1) F5V32 (wide == 0) uses 16B word layout and supports splits, +-2 group reductions, and kTabu (262144).
        let f5_5 = Scheme::naive_in(Format::new(5, 5, 5).unwrap(), Ring::F5);
        let mut g_f5 = GpuSearch::new(&f5_5, GpuParams {
            walks: 32,
            flags: 3947 | 4096 | 32768 | 65536 | 131072 | 262144,
            slack: 6,
            ..params(0, 200, 4)
        }).unwrap();
        assert_eq!(unsafe { fg_word_bytes(g_f5.h) }, 16);
        let r_f5 = g_f5.step(20_000).unwrap();
        assert!(r_f5.counters.flips > 0);
        for s in g_f5.all_schemes(true).unwrap() {
            assert_eq!(s.ring, Ring::F5);
            s.verify().unwrap();
        }

        // 2) kTabu (262144) + kOverlapPlus + kAdaptiveOverlap + kShuffle + stagnation escape on F2, ZT, F3.
        for (fmt, ring, flags) in [
            ("4x4x4", Ring::F2, 1 | 2 | 8 | 16 | 1024 | 2048 | 65536 | 131072 | 262144),
            ("4x4x4", Ring::ZT, 1 | 2 | 8 | 16 | 1024 | 2048 | 4096 | 32768 | 65536 | 131072 | 262144),
            ("3x3x3", Ring::F3, 3947 | 16 | 65536 | 131072 | 262144),
        ] {
            let start = Scheme::naive_in(Format::parse(fmt).unwrap(), ring);
            let mut g = GpuSearch::new(&start, GpuParams { walks: 32, flags, slack: 4, ..params(0, 200, 4) }).unwrap();
            let r1 = g.step(10_000).unwrap();
            let r2 = g.step(10_000).unwrap();
            assert!(r1.counters.flips > 0 && r2.counters.flips > 0);
            for best in [false, true] {
                for s in g.all_schemes(best).unwrap() {
                    s.verify().unwrap_or_else(|e| panic!("{fmt} {ring:?} best={best}: {e}"));
                }
            }
        }
    }

    #[test]
    fn gpu_kernel_occupancy_and_plateau_scaling() {
        // Verify F2 S=2 (same kernel as kw5 r53, kSmem) and S=3 (kw5 naive) stay <= 80 regs (>= 6 blocks/SM).
        let f443 = Scheme::naive_in(Format::new(4, 4, 3).unwrap(), Ring::F2);
        let mut g_s2 = GpuSearch::new(&f443, GpuParams {
            walks: 64,
            flags: 1 | 2 | 8 | 16 | 32 | 1024 | 2048 | 65536 | 131072,
            slack: 4,
            ..params(0, 5000, 0)
        }).unwrap();
        assert_eq!(g_s2.slots, 2);
        let r_s2 = g_s2.step(120_000).unwrap();
        let info_s2 = g_s2.kernel_info();
        eprintln!("F2 S=2 kernel_info: regs={} blocks/SM={} wpb={} sms={} smem={}",
                  info_s2[0], info_s2[1], info_s2[2], info_s2[3], info_s2[4]);
        assert!(info_s2[0] > 0 && info_s2[0] <= 80, "expected F2 S=2 regs <= 80, got {:?}", info_s2);
        assert!(info_s2[1] >= 6, "expected F2 S=2 >= 6 blocks/SM, got {:?}", info_s2);
        // Dynamic plateau scaling: at plateau=5000, 120k steps (< 320k) should not trigger stag>=16 reset storms.
        assert!(r_s2.counters.resets < 64, "unexpected reset storm at plateau=5000: {}", r_s2.counters.resets);

        let kw5 = Scheme::naive_in(Format::parse("kw5").unwrap(), Ring::F2);
        let mut g_s3 = GpuSearch::new(&kw5, GpuParams {
            walks: 64,
            flags: 1 | 2 | 8 | 16 | 32 | 1024 | 2048 | 65536 | 131072,
            slack: 4,
            ..params(0, 5000, 0)
        }).unwrap();
        assert_eq!(g_s3.slots, 3);
        let r_kw5 = g_s3.step(120_000).unwrap();
        let info_s3 = g_s3.kernel_info();
        eprintln!("F2 kw5 S=3 kernel_info: regs={} blocks/SM={} wpb={} sms={} smem={}",
                  info_s3[0], info_s3[1], info_s3[2], info_s3[3], info_s3[4]);
        assert!(info_s3[0] > 0 && info_s3[0] <= 80, "expected F2 kw5 S=3 regs <= 80, got {:?}", info_s3);
        assert!(info_s3[1] >= 6, "expected F2 kw5 S=3 >= 6 blocks/SM, got {:?}", info_s3);
        assert!(r_kw5.counters.resets < 64, "unexpected reset storm on kw5 plateau=5000: {}", r_kw5.counters.resets);

        let ww5 = Scheme::naive_in(Format::parse("ww5").unwrap(), Ring::F2);
        let mut g_ww5 = GpuSearch::new(&ww5, GpuParams {
            walks: 32,
            flags: 1 | 2 | 8 | 16 | 32 | 65536 | 131072,
            slack: 1,
            ..params(0, 25_000, 0)
        }).unwrap();
        let r_ww5 = g_ww5.step(100_000).unwrap();
        assert!(r_ww5.counters.flips > 0);
        g_ww5.best_scheme(r_ww5.best_walk).unwrap().verify().unwrap();

        let f5_3 = Scheme::naive_in(Format::new(3, 3, 3).unwrap(), Ring::F5);
        let mut g_f5 = GpuSearch::new(&f5_3, GpuParams {
            walks: 32,
            flags: 3947,
            slack: 4,
            ..params(0, 500, 0)
        }).unwrap();
        g_f5.step(1000).unwrap();
        let info_f5 = g_f5.kernel_info();
        eprintln!("F5V32 S=2 kernel_info: regs={} blocks/SM={} wpb={} sms={} smem={}",
                  info_f5[0], info_f5[1], info_f5[2], info_f5[3], info_f5[4]);
        assert!(info_f5[0] > 0 && info_f5[0] <= 128, "expected F5V32 regs <= 128, got {:?}", info_f5);
        assert!(info_f5[1] >= 4, "expected F5V32 >= 4 blocks/SM, got {:?}", info_f5);
        assert_eq!(info_f5[4], 12288);
    }

    #[test]
    fn gpu_priority1_and_return_sample_are_valid() {
        let p1_flags = 199791u32 | 16u32 | (1u32 << 22) | (1u32 << 23) | (1u32 << 24) | (1u32 << 25);
        for (fmt_str, slack) in [("4x4x4", 4u32), ("kw5", 6u32)] {
            let start = Scheme::naive_in(Format::parse(fmt_str).unwrap(), Ring::F2);
            let mut g = GpuSearch::new(
                &start,
                GpuParams {
                    walks: 128,
                    flags: p1_flags,
                    slack,
                    ..params(0, 200, 0)
                },
            )
            .unwrap();
            let r = g.step(20_000).unwrap();
            assert!(r.counters.flips > 0, "{fmt_str}");
            let best = g.best_scheme(r.best_walk).unwrap();
            assert_eq!(best.rank(), r.best_rank);
            best.verify().unwrap_or_else(|e| panic!("{fmt_str} best invalid: {e}"));
            let (ev, returns) = g.take_returns().unwrap();
            assert!(ev >= returns.len());
            for (wi, sch) in &returns {
                sch.verify().unwrap_or_else(|e| panic!("{fmt_str} return walk {wi} invalid: {e}"));
            }
            for s in g.all_schemes(false).unwrap() {
                s.verify().unwrap_or_else(|e| panic!("{fmt_str} live invalid: {e}"));
            }
        }
    }
}
