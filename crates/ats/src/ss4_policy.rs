//! SS4 over F2 algebraic escape plugin implementing `SearchPolicy`.
//!
//! Provides:
//! - Compile-time 1024-byte GL(4, F2) quadratic-form orbit table (`ORBIT_LUT`) and
//!   all 203 elliptic vectors (Orbits 3 and 6).
//! - Independent 1,600-coefficient SS4 verifier (`verify_ss4`).
//! - Exact CPU `AlgScore_OR_only` and `AlgScore_C32_raw` (`+ 2*k3_dep_B`), plus `escape_score`.
//! - Exact `2 -> 4` Arbitrary-Vector Elliptic Bridge, tau-symmetrization, hard `plus` filter,
//!   and exact 40,320-element GL(4, F2) x| <tau> classifier for `C_32` vs novel rank-32 families.
//! - Dual-stream telemetry accumulator feeding both Visualis and standalone SVG `trap-report.html`.
#![allow(dead_code)]

use crate::search_policy::SearchPolicy;
use anyhow::{bail, Result};
use fmm::scheme::{Format, Kind, Ring, Scheme, StructOp};
use fmm::walk::Walker;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::OnceLock;

pub const SS4_FORMAT: Format = Format::Struct(StructOp::Mul(Kind::S, Kind::S), 4);
pub const STALL_BUCKET_LABELS: [&str; 12] = [
    "1-7",
    "8-15",
    "16-31",
    "32-63",
    "64-127",
    "128-255",
    "256-511",
    "512-1023",
    "1024-2047",
    "2048-4095",
    "4096-8191",
    "8192+",
];
pub const TRACKED_RANKS: [usize; 6] = [36, 35, 34, 33, 32, 31];

/// Upper-triangular coordinate index on Sym_4(F2): matches `fmm::scheme::ut_idx(4, i, j)`.
#[inline]
pub const fn ut4(i: usize, j: usize) -> usize {
    let (r, c) = if i <= j { (i, j) } else { (j, i) };
    4 * r - r * r.saturating_sub(1) / 2 + (c - r)
}

const fn qform_weight(mask: u16) -> u32 {
    const PAIRS: [(usize, usize); 10] = [
        (0, 0), (0, 1), (0, 2), (0, 3),
        (1, 1), (1, 2), (1, 3),
        (2, 2), (2, 3),
        (3, 3),
    ];
    let mut w = 0u32;
    let mut x = 0u8;
    while x < 16 {
        let mut val = 0u8;
        let mut bit = 0usize;
        while bit < 10 {
            if ((mask >> bit) & 1) != 0 {
                let (r, c) = PAIRS[bit];
                val ^= ((x >> r) & 1) & ((x >> c) & 1);
            }
            bit += 1;
        }
        w += val as u32;
        x += 1;
    }
    w
}

const fn build_orbit_lut() -> [u8; 1024] {
    let mut lut = [0u8; 1024];
    let mut m = 0usize;
    while m < 1024 {
        let mask = m as u16;
        let w = qform_weight(mask);
        lut[m] = match w {
            0 => 0,
            4 => 2,
            6 => 5,
            8 => {
                if (mask & !0x291u16) == 0 {
                    1
                } else {
                    4
                }
            }
            10 => 6,
            12 => 3,
            _ => 255,
        };
        m += 1;
    }
    lut
}

const fn build_elliptic_vecs() -> [u16; 203] {
    let mut out = [0u16; 203];
    let mut m = 0usize;
    let mut idx = 0usize;
    while m < 1024 {
        let o = ORBIT_LUT[m];
        if o == 3 || o == 6 {
            out[idx] = m as u16;
            idx += 1;
        }
        m += 1;
    }
    out
}

/// Exact 1024-byte GL(4, F2) quadratic-form orbit LUT on F2^10 (CPU path).
pub const ORBIT_LUT: [u8; 1024] = build_orbit_lut();

/// All 203 elliptic quadratic forms (35 Orbit-3 + 168 Orbit-6).
pub const ELLIPTIC_VECS: [u16; 203] = build_elliptic_vecs();

#[inline]
pub const fn is_elliptic_orbit(o: u8) -> bool {
    o == 3 || o == 6
}

/// Exact 10 x 10 x 16 = 1,600-bit target tensor of SS4 over F2.
const fn build_ss4_target() -> [u16; 100] {
    let mut exp = [0u16; 100];
    let mut i = 0usize;
    while i < 4 {
        let mut j = 0usize;
        while j < 4 {
            let mut k = 0usize;
            while k < 4 {
                let idx = 10 * ut4(i, j) + ut4(j, k);
                exp[idx] ^= 1u16 << (4 * i + k);
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    exp
}

pub const SS4_TARGET: [u16; 100] = build_ss4_target();

/// Canonical S_3^perm-fixed rank-32 representative of family `C_32` (`nnz = 288`).
pub const CANON_C32_TERMS: [(u16, u16, u16); 32] = [
    (0x007, 0x009, 0x0007), (0x00b, 0x005, 0x000b), (0x00d, 0x003, 0x000d), (0x00e, 0x161, 0x000e),
    (0x00f, 0x00e, 0x000f), (0x002, 0x11f, 0x0012), (0x022, 0x146, 0x0056), (0x032, 0x050, 0x0070),
    (0x042, 0x12a, 0x009a), (0x052, 0x030, 0x00b0), (0x062, 0x170, 0x00d0), (0x070, 0x012, 0x00e0),
    (0x072, 0x062, 0x00f0), (0x004, 0x0cf, 0x0104), (0x020, 0x096, 0x0240), (0x024, 0x146, 0x0306),
    (0x0a4, 0x180, 0x0700), (0x104, 0x06c, 0x090c), (0x124, 0x1e0, 0x0b00), (0x184, 0x0a0, 0x0d00),
    (0x1a0, 0x084, 0x0e00), (0x1a4, 0x124, 0x0f00), (0x008, 0x22f, 0x1008), (0x040, 0x21a, 0x2080),
    (0x048, 0x12a, 0x300a), (0x100, 0x28c, 0x4800), (0x108, 0x06c, 0x500c), (0x148, 0x360, 0x7000),
    (0x248, 0x300, 0xb000), (0x308, 0x240, 0xd000), (0x340, 0x208, 0xe000), (0x348, 0x148, 0xf000),
];

pub fn canon_c32_scheme() -> Scheme {
    Scheme {
        fmt: SS4_FORMAT,
        ring: Ring::F2,
        terms: CANON_C32_TERMS
            .iter()
            .map(|&(a, b, c)| [u128::from(a), u128::from(b), u128::from(c)])
            .collect(),
        neg: Vec::new(),
        two: Vec::new(),
    }
}

/// Independent bit-exact verification on all 1,600 binary coefficients of SS4 over F2.
pub fn verify_ss4(scheme: &Scheme) -> bool {
    if scheme.fmt != SS4_FORMAT || scheme.ring != Ring::F2 {
        return false;
    }
    let mut out = [0u16; 100];
    for term in &scheme.terms {
        if term[0] >= 1024 || term[1] >= 1024 || term[2] >= 65536 {
            return false;
        }
        let mut a = term[0] as u16;
        let b = term[1] as u16;
        let c = term[2] as u16;
        if a == 0 || b == 0 || c == 0 {
            continue;
        }
        while a != 0 {
            let i = a.trailing_zeros() as usize;
            a &= a - 1;
            let row = 10 * i;
            let mut bb = b;
            while bb != 0 {
                let j = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                out[row + j] ^= c;
            }
        }
    }
    out == SS4_TARGET
}

#[inline]
pub const fn mat4_tr(x: u16) -> u16 {
    (x & 0x8421u16)
        | ((x & 0x0842u16) << 3)
        | ((x & 0x4210u16) >> 3)
        | ((x & 0x0084u16) << 6)
        | ((x & 0x2100u16) >> 6)
        | ((x & 0x0008u16) << 9)
        | ((x & 0x1000u16) >> 9)
}

#[inline]
const fn mat4_mul(a: u16, b: u16) -> u16 {
    let mut y = 0u16;
    let mut i = 0;
    while i < 4 {
        let row_a = (a >> (4 * i)) & 0xf;
        let mut acc = 0u16;
        let mut j = 0;
        while j < 4 {
            if ((row_a >> j) & 1) != 0 {
                acc ^= (b >> (4 * j)) & 0xf;
            }
            j += 1;
        }
        y |= acc << (4 * i);
        i += 1;
    }
    y
}

const MAT4_ID: u16 = 0x8421;

fn mat4_inv(mut x: u16) -> u16 {
    let mut y = MAT4_ID;
    for j in 0..4 {
        let mut i = j;
        while i < 4 && ((x >> (4 * i + j)) & 1) == 0 {
            i += 1;
        }
        if i == 4 {
            return 0;
        }
        if i != j {
            let tx = ((x >> (4 * i)) ^ (x >> (4 * j))) & 0xf;
            x ^= (tx << (4 * i)) ^ (tx << (4 * j));
            let ty = ((y >> (4 * i)) ^ (y >> (4 * j))) & 0xf;
            y ^= (ty << (4 * i)) ^ (ty << (4 * j));
        }
        let rx = (x >> (4 * j)) & 0xf;
        let ry = (y >> (4 * j)) & 0xf;
        for r in 0..4 {
            if r != j && ((x >> (4 * r + j)) & 1) != 0 {
                x ^= rx << (4 * r);
                y ^= ry << (4 * r);
            }
        }
    }
    y
}

fn sym_basis_matrix(k: usize) -> u16 {
    let mut m = 0u16;
    for i in 0..4 {
        for j in 0..4 {
            if ut4(i, j) == k {
                m |= 1u16 << (4 * i + j);
            }
        }
    }
    m
}

/// Apply exact transpose involution tau: (a, b, c) -> (b, a, c^T).
pub fn apply_tau(scheme: &Scheme) -> Scheme {
    Scheme {
        fmt: scheme.fmt,
        ring: scheme.ring,
        terms: scheme
            .terms
            .iter()
            .map(|t| [t[1], t[0], u128::from(mat4_tr(t[2] as u16))])
            .collect(),
        neg: Vec::new(),
        two: Vec::new(),
    }
}

/// Exact Arbitrary-Vector 2->4 Elliptic Bridge over F2 with full settlement.
/// - `mode = 0`: inject `v` into A: `(a1^v,b1,c1) + (v,b1^b2,c1) + (v,b2,c1^c2) + (a2^v,b2,c2)`
/// - `mode = 1`: inject `v` into B: `(a1,b1^v,c1) + (a1^a2,v,c1) + (a2,v,c1^c2) + (a2,b2^v,c2)`
pub fn apply_bridge_2to4(
    scheme: &Scheme,
    i: usize,
    j: usize,
    mode: usize,
    v: u16,
) -> Result<Scheme> {
    if scheme.fmt != SS4_FORMAT || scheme.ring != Ring::F2 {
        bail!("apply_bridge_2to4 requires ss4 over F2");
    }
    let n = scheme.terms.len();
    if i >= n || j >= n || i == j {
        bail!("invalid bridge term indices ({i}, {j}) for rank {n}");
    }
    if mode > 1 {
        bail!("bridge mode must be 0 (A) or 1 (B), got {mode}");
    }
    let v128 = u128::from(v & 0x3ff);
    let t1 = scheme.terms[i];
    let t2 = scheme.terms[j];
    let mut terms = Vec::with_capacity(n + 2);
    for (idx, &t) in scheme.terms.iter().enumerate() {
        if idx != i && idx != j {
            terms.push(t);
        }
    }
    let added = if mode == 0 {
        [
            [t1[0] ^ v128, t1[1], t1[2]],
            [v128, t1[1] ^ t2[1], t1[2]],
            [v128, t2[1], t1[2] ^ t2[2]],
            [t2[0] ^ v128, t2[1], t2[2]],
        ]
    } else {
        [
            [t1[0], t1[1] ^ v128, t1[2]],
            [t1[0] ^ t2[0], v128, t1[2]],
            [t2[0], v128, t1[2] ^ t2[2]],
            [t2[0], t2[1] ^ v128, t2[2]],
        ]
    };
    terms.extend_from_slice(&added);
    let raw = Scheme {
        fmt: SS4_FORMAT,
        ring: Ring::F2,
        terms,
        neg: Vec::new(),
        two: Vec::new(),
    };
    let reduced = Walker::new(&raw, 0).terms;
    Ok(Scheme {
        fmt: SS4_FORMAT,
        ring: Ring::F2,
        terms: reduced,
        neg: Vec::new(),
        two: Vec::new(),
    })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ss4Features {
    pub rank: usize,
    pub a_orbs: [usize; 7],
    pub b_orbs: [usize; 7],
    pub a_orb2: usize,
    pub b_orb2: usize,
    pub a_hyp_o5: usize,
    pub b_hyp_o5: usize,
    pub elliptic_o36: usize,
    pub dup_a: usize,
    pub dup_b: usize,
    pub dup_c: usize,
    pub flip_deg: usize,
    pub k3_dep_b: usize,
}

impl Ss4Features {
    /// Zero-fitted O(R) LUT-only GPU score:
    /// `10*B_hyp(o5) + 4*(A_orb2 - B_orb2) - 2*flip_deg - 4*dupA`.
    pub fn alg_score_or_only(&self) -> i32 {
        10 * (self.b_hyp_o5 as i32)
            + 4 * (self.a_orb2 as i32 - self.b_orb2 as i32)
            - 2 * (self.flip_deg as i32)
            - 4 * (self.dup_a as i32)
    }

    /// Host-refined score adding `2 * k3_dep_B`:
    /// `2*k3_dep_B + 10*B_hyp(o5) + 4*(A_orb2 - B_orb2) - 2*flip_deg - 4*dupA`.
    pub fn alg_score_c32_raw(&self) -> i32 {
        2 * (self.k3_dep_b as i32) + self.alg_score_or_only()
    }

    /// Legacy exploit reset heuristic (`B_hyp == 0 && elliptic == 0`).
    pub fn is_pure_orb2_trap(&self) -> bool {
        self.b_hyp_o5 == 0 && self.elliptic_o36 == 0
    }

    /// Legacy escape reset heuristic (`A_hyp == 0 && B_hyp == 0 && elliptic == 0`).
    pub fn is_sym_pure_orb2(&self) -> bool {
        self.a_hyp_o5 == 0 && self.b_hyp_o5 == 0 && self.elliptic_o36 == 0
    }

    /// Exact rank-32 `C_32` signature (both B-dup half and tau-dual A-dup half).
    pub fn is_c32_exact_sig(&self) -> bool {
        if self.rank != 32 || self.elliptic_o36 != 0 || self.dup_c != 0 || self.flip_deg != 3 {
            return false;
        }
        let b_half = self.dup_a == 0
            && self.dup_b == 3
            && self.a_orb2 == 32
            && self.b_orb2 == 28
            && self.b_hyp_o5 == 3;
        let a_half = self.dup_a == 3
            && self.dup_b == 0
            && self.b_orb2 == 32
            && self.a_orb2 == 28
            && self.a_hyp_o5 == 3;
        b_half || a_half
    }

    /// `C_32` funnel predicate (mutually exclusive with elliptic-active and pure Orbit-2 trap).
    pub fn is_c32_funnel(&self) -> bool {
        self.elliptic_o36 == 0
            && (self.is_c32_exact_sig() || (self.b_hyp_o5 >= 1 && self.a_orb2 >= self.b_orb2))
    }

    /// Escape-stream selection score (matches GPU `compute_escape_score` bit-for-bit).
    pub fn escape_score(&self) -> i32 {
        let ell_capped = self.elliptic_o36.min(12) as i32;
        let mut sc = -40 * (self.rank as i32)
            + 35 * ell_capped
            + if self.elliptic_o36 > 0 { 120 } else { 0 }
            + 12 * (self.a_hyp_o5 as i32);
        if self.is_sym_pure_orb2() {
            sc -= 250;
        }
        if self.is_c32_exact_sig() {
            sc -= 400;
        }
        sc
    }
}

fn count_k3_deps(vals: &[u16]) -> usize {
    let n = vals.len();
    let mut cnt = [0usize; 1024];
    for &v in vals {
        cnt[(v & 0x3ff) as usize] += 1;
    }
    let mut total = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let x = (vals[i] ^ vals[j]) & 0x3ff;
            let c = cnt[x as usize];
            if c > 0 {
                let mut adj = c;
                if (vals[i] & 0x3ff) == x {
                    adj -= 1;
                }
                if (vals[j] & 0x3ff) == x {
                    adj -= 1;
                }
                total += adj;
            }
        }
    }
    total / 3
}

pub fn extract_ss4_features(scheme: &Scheme) -> Ss4Features {
    let mut a_orbs = [0usize; 7];
    let mut b_orbs = [0usize; 7];
    let mut ma: HashMap<u16, usize> = HashMap::with_capacity(scheme.terms.len());
    let mut mb: HashMap<u16, usize> = HashMap::with_capacity(scheme.terms.len());
    let mut mc: HashMap<u16, usize> = HashMap::with_capacity(scheme.terms.len());
    let mut bvs = Vec::with_capacity(scheme.terms.len());

    for t in &scheme.terms {
        let a = (t[0] & 0x3ff) as u16;
        let b = (t[1] & 0x3ff) as u16;
        let c = (t[2] & 0xffff) as u16;
        a_orbs[ORBIT_LUT[a as usize] as usize] += 1;
        b_orbs[ORBIT_LUT[b as usize] as usize] += 1;
        bvs.push(b);
        *ma.entry(a).or_insert(0) += 1;
        *mb.entry(b).or_insert(0) += 1;
        *mc.entry(c).or_insert(0) += 1;
    }
    let rank = scheme.terms.len();
    let dup_a = rank.saturating_sub(ma.len());
    let dup_b = rank.saturating_sub(mb.len());
    let dup_c = rank.saturating_sub(mc.len());
    let pairs = |m: &HashMap<u16, usize>| m.values().map(|&v| v * (v - 1) / 2).sum::<usize>();
    let flip_deg = pairs(&ma) + pairs(&mb) + pairs(&mc);

    Ss4Features {
        rank,
        a_orb2: a_orbs[2],
        b_orb2: b_orbs[2],
        a_hyp_o5: a_orbs[5],
        b_hyp_o5: b_orbs[5],
        elliptic_o36: a_orbs[3] + a_orbs[6] + b_orbs[3] + b_orbs[6],
        a_orbs,
        b_orbs,
        dup_a,
        dup_b,
        dup_c,
        flip_deg,
        k3_dep_b: count_k3_deps(&bvs),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlusFilterDecision {
    pub paired_endpoints: u8,
    pub new_collision: bool,
    pub c32_skipped: bool,
    pub accepted: bool,
}

/// CPU reference implementation of the hard `plus` filter:
/// - Skips unproductive 1-plus moves when the state matches the `C_32` signature.
/// - Otherwise accepts iff `paired_endpoints >= 1 || new_collision`.
pub fn check_plus_filter(
    scheme: &Scheme,
    i: usize,
    j: usize,
    perm: usize,
) -> PlusFilterDecision {
    let feat = extract_ss4_features(scheme);
    if feat.is_c32_exact_sig() {
        return PlusFilterDecision {
            paired_endpoints: 0,
            new_collision: false,
            c32_skipped: true,
            accepted: false,
        };
    }
    let t1 = scheme.terms[i];
    let t2 = scheme.terms[j];
    if t1[0] == t2[0] || t1[1] == t2[1] || t1[2] == t2[2] {
        return PlusFilterDecision {
            paired_endpoints: 0,
            new_collision: false,
            c32_skipped: false,
            accepted: false,
        };
    }
    const PERMS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 2, 0],
        [1, 0, 2],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let [p, q, r] = PERMS[perm % 6];
    let np = t1[p] ^ t2[p];
    let nq = t1[q] ^ t2[q];
    let nr = t1[r] ^ t2[r];

    let mut p1 = false;
    let mut p2 = false;
    let mut coll = false;
    for (idx, &t) in scheme.terms.iter().enumerate() {
        if idx != i && (t[0] == t1[0] || t[1] == t1[1] || t[2] == t1[2]) {
            p1 = true;
        }
        if idx != j && (t[0] == t2[0] || t[1] == t2[1] || t[2] == t2[2]) {
            p2 = true;
        }
        if idx != i && idx != j && (t[p] == np || t[q] == nq || t[r] == nr) {
            coll = true;
        }
    }
    let paired_endpoints = u8::from(p1) + u8::from(p2);
    PlusFilterDecision {
        paired_endpoints,
        new_collision: coll,
        c32_skipped: false,
        accepted: paired_endpoints >= 1 || coll,
    }
}

/// CPU trap-breaker action rule matching GPU kernel logic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapBreakerAction {
    Continue,
    ForceBridge2To4,
    ForceRestart,
}

pub fn evaluate_trap_breaker(
    feat: &Ss4Features,
    is_escape: bool,
    elliptic_bridge_enabled: bool,
    trap_stall_cur: u32,
    trap_stall_threshold: u32,
    can_fit_bridge: bool,
) -> (u32, TrapBreakerAction) {
    let in_trap = if is_escape {
        feat.is_sym_pure_orb2()
    } else {
        feat.is_pure_orb2_trap()
    };
    if !in_trap {
        return (0, TrapBreakerAction::Continue);
    }
    let next = trap_stall_cur.saturating_add(1);
    if trap_stall_threshold > 0 && next >= trap_stall_threshold {
        if is_escape && elliptic_bridge_enabled && can_fit_bridge {
            (0, TrapBreakerAction::ForceBridge2To4)
        } else {
            (0, TrapBreakerAction::ForceRestart)
        }
    } else {
        (next, TrapBreakerAction::Continue)
    }
}

// ---- Exact GL(4, F2) x| <tau> classifier against C_32's 27-state component ----

type PackedTerm = u64;

#[inline]
const fn pack_term(a: u16, b: u16, c: u16) -> PackedTerm {
    (a as u64) | ((b as u64) << 10) | ((c as u64) << 20)
}

#[inline]
const fn unpack_term(t: PackedTerm) -> (u16, u16, u16) {
    (
        (t & 0x3ff) as u16,
        ((t >> 10) & 0x3ff) as u16,
        ((t >> 20) & 0xffff) as u16,
    )
}

fn pack_canonical(scheme: &Scheme) -> Vec<PackedTerm> {
    let mut v: Vec<PackedTerm> = scheme
        .terms
        .iter()
        .map(|t| {
            pack_term(
                (t[0] & 0x3ff) as u16,
                (t[1] & 0x3ff) as u16,
                (t[2] & 0xffff) as u16,
            )
        })
        .collect();
    v.sort_unstable();
    v
}

fn explore_c32_component(start: &[PackedTerm]) -> HashSet<Vec<PackedTerm>> {
    let mut root = start.to_vec();
    root.sort_unstable();
    let mut visited = HashSet::new();
    let mut q = VecDeque::new();
    visited.insert(root.clone());
    q.push_back(root);
    while let Some(cur) = q.pop_front() {
        let n = cur.len();
        for i in 0..n {
            let (a1, b1, c1) = unpack_term(cur[i]);
            for j in (i + 1)..n {
                let (a2, b2, c2) = unpack_term(cur[j]);
                for mode in 0..3 {
                    let eq = match mode {
                        0 => a1 == a2,
                        1 => b1 == b2,
                        _ => c1 == c2,
                    };
                    if !eq {
                        continue;
                    }
                    for orient in 0..2 {
                        let (e, f) = match (mode, orient) {
                            (0, 0) => (1, 2),
                            (0, 1) => (2, 1),
                            (1, 0) => (2, 0),
                            (1, 1) => (0, 2),
                            (2, 0) => (0, 1),
                            _ => (1, 0),
                        };
                        let mut nxt = cur.clone();
                        let get_m = |t: PackedTerm, m: usize| -> u16 {
                            match m {
                                0 => (t & 0x3ff) as u16,
                                1 => ((t >> 10) & 0x3ff) as u16,
                                _ => ((t >> 20) & 0xffff) as u16,
                            }
                        };
                        let set_m = |t: PackedTerm, m: usize, val: u16| -> PackedTerm {
                            match m {
                                0 => (t & !0x3ffu64) | (val as u64),
                                1 => (t & !(0x3ffu64 << 10)) | ((val as u64) << 10),
                                _ => (t & !(0xffffu64 << 20)) | ((val as u64) << 20),
                            }
                        };
                        let e_i = get_m(cur[i], e);
                        let e_j = get_m(cur[j], e);
                        let f_i = get_m(cur[i], f);
                        let f_j = get_m(cur[j], f);
                        nxt[i] = set_m(cur[i], e, e_i ^ e_j);
                        nxt[j] = set_m(cur[j], f, f_j ^ f_i);
                        nxt.sort_unstable();
                        if visited.insert(nxt.clone()) {
                            q.push_back(nxt);
                        }
                    }
                }
            }
        }
    }
    visited
}

struct Gl4Elem {
    a_lo: [u16; 32],
    a_hi: [u16; 32],
    b_lo: [u16; 32],
    b_hi: [u16; 32],
    c_n0: [u16; 16],
    c_n1: [u16; 16],
    c_n2: [u16; 16],
    c_n3: [u16; 16],
}

impl Gl4Elem {
    fn build_sym_tables(p: u16, sym: &[u16; 10]) -> ([u16; 32], [u16; 32]) {
        let pt = mat4_tr(p);
        let mut v = [0u16; 10];
        for h in 0..10 {
            v[h] = mat4_mul(mat4_mul(p, sym[h]), pt);
        }
        let mut t = [0u16; 10];
        for i in 0..4 {
            for j in i..4 {
                let u = ut4(i, j);
                let mut col = 0u16;
                for h in 0..10 {
                    if ((v[h] >> (4 * i + j)) & 1) != 0 {
                        col |= 1u16 << h;
                    }
                }
                t[u] = col;
            }
        }
        let mut lo = [0u16; 32];
        let mut hi = [0u16; 32];
        for m in 0..32usize {
            let mut xl = 0u16;
            let mut xh = 0u16;
            for bit in 0..5 {
                if (m >> bit) & 1 != 0 {
                    xl ^= t[bit];
                    xh ^= t[bit + 5];
                }
            }
            lo[m] = xl;
            hi[m] = xh;
        }
        (lo, hi)
    }

    fn build_c_tables(q: u16, p: u16) -> ([u16; 16], [u16; 16], [u16; 16], [u16; 16]) {
        let mut t = [[0u16; 16]; 4];
        for nib in 0..4 {
            for val in 1..16u16 {
                let m = val << (4 * nib);
                t[nib][val as usize] = mat4_mul(mat4_mul(q, m), p);
            }
        }
        (t[0], t[1], t[2], t[3])
    }

    fn from_pq(p: u16, q: u16, sym: &[u16; 10]) -> Self {
        let (a_lo, a_hi) = Self::build_sym_tables(p, sym);
        let (b_lo, b_hi) = Self::build_sym_tables(mat4_tr(q), sym);
        let (c_n0, c_n1, c_n2, c_n3) = Self::build_c_tables(q, p);
        Self { a_lo, a_hi, b_lo, b_hi, c_n0, c_n1, c_n2, c_n3 }
    }

    #[inline]
    fn apply_a(&self, a: u16) -> u16 {
        self.a_lo[(a & 31) as usize] ^ self.a_hi[(a >> 5) as usize]
    }
    #[inline]
    fn apply_b(&self, b: u16) -> u16 {
        self.b_lo[(b & 31) as usize] ^ self.b_hi[(b >> 5) as usize]
    }
    #[inline]
    fn apply_c(&self, c: u16) -> u16 {
        self.c_n0[(c & 15) as usize]
            ^ self.c_n1[((c >> 4) & 15) as usize]
            ^ self.c_n2[((c >> 8) & 15) as usize]
            ^ self.c_n3[((c >> 12) & 15) as usize]
    }
    fn apply_scheme(&self, src: &[PackedTerm]) -> Vec<PackedTerm> {
        let mut out: Vec<PackedTerm> = src
            .iter()
            .map(|&t| {
                let (a, b, c) = unpack_term(t);
                pack_term(self.apply_a(a), self.apply_b(b), self.apply_c(c))
            })
            .collect();
        out.sort_unstable();
        out
    }
}

pub struct Ss4C32Classifier {
    elems: Vec<Gl4Elem>,
    c32_states: HashSet<Vec<PackedTerm>>,
    a_ok: [bool; 1024],
    b_ok: [bool; 1024],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum R32Class {
    C32BDup,
    C32ADupTau,
    Novel,
    NotRank32,
}

impl Ss4C32Classifier {
    pub fn global() -> &'static Self {
        static INSTANCE: OnceLock<Ss4C32Classifier> = OnceLock::new();
        INSTANCE.get_or_init(Self::build)
    }

    fn build() -> Self {
        let mut sym = [0u16; 10];
        for k in 0..10 {
            sym[k] = sym_basis_matrix(k);
        }
        let mut elems = Vec::with_capacity(20160);
        for p in 1u32..65536 {
            let p16 = p as u16;
            let q16 = mat4_inv(p16);
            if q16 != 0 {
                elems.push(Gl4Elem::from_pq(p16, q16, &sym));
            }
        }
        debug_assert_eq!(elems.len(), 20160);

        let canon_packed: Vec<PackedTerm> = CANON_C32_TERMS
            .iter()
            .map(|&(a, b, c)| pack_term(a, b, c))
            .collect();
        let c32_states = explore_c32_component(&canon_packed);
        debug_assert_eq!(c32_states.len(), 27);

        let mut a_ok = [false; 1024];
        let mut b_ok = [false; 1024];
        for st in &c32_states {
            for &t in st {
                let (a, b, _) = unpack_term(t);
                a_ok[a as usize] = true;
                b_ok[b as usize] = true;
            }
        }
        Self {
            elems,
            c32_states,
            a_ok,
            b_ok,
        }
    }

    /// Canonicalize a verified inverse pivot. The repeated input side fixes
    /// tau. Removing one copy of its tripled factor gives the exit B multiset.
    /// Exactly six GL elements return this multiset to reference coordinates.
    /// Compare all full terms, including C. No orbit signature is a certificate.
    pub fn inverse_key(&self, scheme: &Scheme, [d, _, _, k]: [usize; 4]) -> Result<Vec<u64>> {
        use std::collections::HashMap;
        static BACK: OnceLock<HashMap<Vec<u16>, Vec<usize>>> = OnceLock::new();
        let back = BACK.get_or_init(|| {
            let sym = std::array::from_fn(sym_basis_matrix);
            let mut index = HashMap::<Vec<u16>, Vec<usize>>::new();
            for (i, p) in (1..=u16::MAX).filter(|&p| mat4_inv(p) != 0).enumerate() {
                let inv = Gl4Elem::build_sym_tables(mat4_tr(p), &sym);
                let mut key: Vec<_> = CANON_C32_TERMS
                    .iter()
                    .map(|&(_, b, _)| inv.0[(b & 31) as usize] ^ inv.1[(b >> 5) as usize])
                    .collect();
                key.sort_unstable();
                index.entry(key).or_default().push(i);
            }
            index
        });
        let mut b: Vec<_> = scheme
            .terms
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != k)
            .map(|(_, t)| t[d] as u16)
            .collect();
        b.sort_unstable();
        let Some(ids) = back.get(&b) else {
            bail!("C32 pivot has no reference transform")
        };
        if ids.len() != 6 {
            bail!("unexpected C32 stabilizer");
        }
        let src = if d == 0 {
            pack_canonical(&apply_tau(scheme))
        } else {
            pack_canonical(scheme)
        };
        Ok(ids
            .iter()
            .map(|&i| self.elems[i].apply_scheme(&src))
            .min()
            .unwrap())
    }

    /// Full sorted representative, not a fingerprint. Used offline after verification.
    pub fn canonical_key(&self, scheme: &Scheme) -> Vec<u64> {
        let a = pack_canonical(scheme);
        let b = pack_canonical(&apply_tau(scheme));
        self.elems
            .iter()
            .flat_map(|g| [g.apply_scheme(&a), g.apply_scheme(&b)])
            .min()
            .unwrap()
    }

    fn in_gl4_orbit(&self, src: &[PackedTerm]) -> bool {
        let mut src_a: Vec<u16> = src.iter().map(|&t| unpack_term(t).0).collect();
        src_a.sort_unstable();
        src_a.dedup();
        let mut src_b: Vec<u16> = src.iter().map(|&t| unpack_term(t).1).collect();
        src_b.sort_unstable();
        src_b.dedup();
        for g in &self.elems {
            if !src_b.iter().all(|&b| self.b_ok[g.apply_b(b) as usize]) {
                continue;
            }
            if !src_a.iter().all(|&a| self.a_ok[g.apply_a(a) as usize]) {
                continue;
            }
            let img = g.apply_scheme(src);
            if self.c32_states.contains(&img) {
                return true;
            }
        }
        false
    }

    /// Exact equivalence classification against `C_32` modulo GL(4, F2) x| <tau> (40,320 elements)
    /// and ordinary flips.
    pub fn classify_r32(&self, scheme: &Scheme) -> R32Class {
        if scheme.terms.len() != 32 {
            return R32Class::NotRank32;
        }
        let feat = extract_ss4_features(scheme);
        if !feat.is_c32_exact_sig() {
            return R32Class::Novel;
        }
        let packed = pack_canonical(scheme);
        if feat.dup_b == 3 && self.in_gl4_orbit(&packed) {
            return R32Class::C32BDup;
        }
        let tau_packed = pack_canonical(&apply_tau(scheme));
        if feat.dup_a == 3 && self.in_gl4_orbit(&tau_packed) {
            return R32Class::C32ADupTau;
        }
        R32Class::Novel
    }

    /// Compute GL(4, F2) orbit IDs on all 1024 masks directly from the 20,160 group elements
    /// (used to verify `ORBIT_LUT` exhaustively in tests).
    #[cfg(test)]
    pub fn compute_gl4_orbit_lut(&self) -> [u8; 1024] {
        let mut ids = [u8::MAX; 1024];
        let mut next_id = 0u8;
        for x in 0..1024u16 {
            if ids[x as usize] != u8::MAX {
                continue;
            }
            for g in &self.elems {
                let y = g.apply_a(x) as usize;
                if ids[y] == u8::MAX {
                    ids[y] = next_id;
                }
            }
            next_id += 1;
        }
        ids
    }
}

// ---- CLI Configuration & Dual-Stream Telemetry State ----

fn default_escape_frac() -> f64 {
    0.75
}
fn default_trap_stall_steps() -> u32 {
    512
}
fn default_elliptic_protect_steps() -> u32 {
    64
}
fn default_elliptic_preserve_frac() -> f64 {
    0.5
}
fn default_ss4_plateau() -> u64 {
    1024
}
fn default_ss4_slack() -> u32 {
    6
}

#[derive(clap::Args, Clone, Debug, Serialize, Deserialize)]
pub struct Ss4EscapeConfig {
    /// Enable the dual-stream SS4 algebraic escape policy and CUDA escape engine (default: off).
    #[arg(long)]
    #[serde(default)]
    pub ss4_escape: bool,
    /// Compare confirmed inverse-pivot redirects with a disjoint control on SS4/F2.
    #[arg(long)]
    #[serde(default)]
    pub ss4_route_c32: bool,
    /// Save a verified low-length witness before resetting its walker's local anchor.
    #[arg(long)]
    #[serde(default)]
    pub ss4_detach_best: bool,
    /// Attach the exact E34 episode origin to each direct E33 arrival outside the capped sample.
    #[arg(long)]
    #[serde(default)]
    pub ss4_trace_origins: bool,
    /// Mix a certified E33 pivot with two isolated terms before redirecting to E34.
    #[arg(long)]
    #[serde(default)]
    pub ss4_pivot_mix: bool,
    /// Attempt a second linked expansion displacing at least four isolated E33 terms.
    #[arg(long)]
    #[serde(default)]
    pub ss4_link_mix: bool,
    /// Translate the ten traceless isolated terms and refactor the common slice at E35.
    #[arg(long)]
    #[serde(default)]
    pub ss4_shift_core: bool,
    /// Shift five isolated terms before refactoring. All five are traceless by default.
    #[arg(long)]
    #[serde(default)]
    pub ss4_half_shift: bool,
    /// Refactor two slices sharing one of three translated trace-one terms at E35.
    #[arg(long)]
    #[serde(default)]
    pub ss4_coupled_shift: bool,
    /// Number of the five shifted terms with tr(C)=1. Requires --ss4-half-shift.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=5))]
    #[serde(default)]
    pub ss4_shift_trace_ones: u8,
    /// After a 3+2 or coupled shift, preserve the last exact new trace-one term for up to N iterations.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=2048))]
    #[serde(default)]
    pub ss4_trace_guard_steps: u32,
    /// Fraction of walkers assigned to the escape stream (remainder assigned to exploit).
    #[arg(long, default_value_t = 0.75)]
    #[serde(default = "default_escape_frac")]
    pub escape_frac: f64,
    /// Fraction of escape walkers enforcing hard elliptic preservation (cur_ell >= 1) during descent.
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "default_elliptic_preserve_frac")]
    pub elliptic_preserve_frac: f64,
    /// Plateau step threshold before plus/bridge in the SS4 escape kernel.
    #[arg(long, default_value_t = 1024)]
    #[serde(default = "default_ss4_plateau")]
    pub ss4_plateau: u64,
    /// Rank slack above best in the SS4 escape kernel (must be >= 2 for 2->4 bridges).
    #[arg(long, default_value_t = 6)]
    #[serde(default = "default_ss4_slack")]
    pub ss4_slack: u32,
    /// Consecutive stalled steps on a pure Orbit-2 trap before trap-breaker forces 2->4 bridge or restart.
    #[arg(long, default_value_t = 256)]
    #[serde(default = "default_trap_stall_steps")]
    pub trap_stall_steps: u32,
    /// Flip steps of unconditional protection for freshly injected elliptic Orbit 3/6 factors.
    #[arg(long, default_value_t = 64)]
    #[serde(default = "default_elliptic_protect_steps")]
    pub elliptic_protect_steps: u32,
    /// Disable the hard `plus` filter (`paired_endpoints >= 1 || new_collision`) and C_32 1-plus skip.
    #[arg(long)]
    #[serde(default)]
    pub no_plus_filter: bool,
    /// Disable the 2->4 elliptic bridge operator in the escape stream.
    #[arg(long)]
    #[serde(default)]
    pub no_elliptic_bridge: bool,
    /// Disable the pure Orbit-2 rank-33 trap breaker.
    #[arg(long)]
    #[serde(default)]
    pub no_trap_breaker: bool,
    /// Disable random tau-symmetrization on escape-stream restarts.
    #[arg(long)]
    #[serde(default)]
    pub no_tau_restart: bool,
    /// Optional explicit output path for standalone SVG `trap-report.html`.
    #[arg(long)]
    #[serde(default)]
    pub trap_report: Option<PathBuf>,
}

impl Default for Ss4EscapeConfig {
    fn default() -> Self {
        Self {
            ss4_escape: false,
            ss4_route_c32: false,
            ss4_detach_best: false,
            ss4_trace_origins: false,
            ss4_pivot_mix: false,
            ss4_link_mix: false,
            ss4_shift_core: false,
            ss4_half_shift: false,
            ss4_coupled_shift: false,
            ss4_shift_trace_ones: 0,
            ss4_trace_guard_steps: 0,
            escape_frac: default_escape_frac(),
            elliptic_preserve_frac: default_elliptic_preserve_frac(),
            ss4_plateau: default_ss4_plateau(),
            ss4_slack: default_ss4_slack(),
            trap_stall_steps: default_trap_stall_steps(),
            elliptic_protect_steps: default_elliptic_protect_steps(),
            no_plus_filter: false,
            no_elliptic_bridge: false,
            no_trap_breaker: false,
            no_tau_restart: false,
            trap_report: None,
        }
    }
}

impl Ss4EscapeConfig {
    pub fn validate(&self) -> Result<()> {
        if self.ss4_coupled_shift && (!self.ss4_shift_core || self.ss4_half_shift) {
            bail!("--ss4-coupled-shift requires --ss4-shift-core and excludes --ss4-half-shift");
        }
        if self.ss4_trace_guard_steps > 2048
            || (self.ss4_trace_guard_steps > 0 && !self.ss4_coupled_shift && self.ss4_shift_trace_ones != 3)
        {
            bail!("--ss4-trace-guard-steps requires a 3+2 or coupled shift and at most 2048 iterations");
        }
        if self.ss4_shift_trace_ones > 5 || (self.ss4_shift_trace_ones > 0 && !self.ss4_half_shift) {
            bail!("--ss4-shift-trace-ones must be 0..=5 and requires --ss4-half-shift when positive");
        }
        if self.ss4_half_shift && !self.ss4_shift_core {
            bail!("--ss4-half-shift requires --ss4-shift-core");
        }
        if self.ss4_shift_core && (!self.ss4_pivot_mix || self.ss4_link_mix) {
            bail!("--ss4-shift-core requires --ss4-pivot-mix and excludes --ss4-link-mix");
        }
        if self.ss4_link_mix && !self.ss4_pivot_mix {
            bail!("--ss4-link-mix requires --ss4-pivot-mix");
        }
        if self.ss4_pivot_mix && !(self.ss4_detach_best && self.ss4_trace_origins) {
            bail!("--ss4-pivot-mix requires --ss4-detach-best and --ss4-trace-origins");
        }
        if self.ss4_trace_origins && !self.ss4_route_c32 {
            bail!("--ss4-trace-origins requires --ss4-route-c32");
        }
        if self.ss4_detach_best && !self.ss4_route_c32 {
            bail!("--ss4-detach-best requires --ss4-route-c32");
        }
        if self.ss4_route_c32 && (!self.ss4_escape || self.no_elliptic_bridge) {
            bail!("--ss4-route-c32 requires --ss4-escape with elliptic bridges");
        }
        if !self.escape_frac.is_finite() || !(0.0..=1.0).contains(&self.escape_frac) {
            bail!("--escape-frac must be in [0.0, 1.0]");
        }
        if !self.elliptic_preserve_frac.is_finite()
            || !(0.0..=1.0).contains(&self.elliptic_preserve_frac)
        {
            bail!("--elliptic-preserve-frac must be in [0.0, 1.0]");
        }
        if self.ss4_plateau == 0 || self.ss4_plateau >= (1u64 << 32) {
            bail!("--ss4-plateau must be in [1, 2^32 - 1]");
        }
        if !(2..=24).contains(&self.ss4_slack) {
            bail!("--ss4-slack must be in [2, 24]");
        }
        if self.elliptic_protect_steps > 4096 {
            bail!("--elliptic-protect-steps must be <= 4096");
        }
        Ok(())
    }

    pub fn exploit_walks(&self, total_walks: u32) -> u32 {
        let exploit_frac = (1.0 - self.escape_frac).clamp(0.0, 1.0);
        let raw = (f64::from(total_walks) * exploit_frac).round() as u32;
        raw.min(total_walks)
    }

    pub fn preserve_walks(&self, total_walks: u32) -> u32 {
        if self.no_elliptic_bridge {
            return 0;
        }
        let escape = total_walks.saturating_sub(self.exploit_walks(total_walks));
        let raw = (f64::from(escape) * self.elliptic_preserve_frac.clamp(0.0, 1.0)).round() as u32;
        raw.min(escape)
    }

    #[cfg(feature = "gpu")]
    pub fn ss4_flags(&self) -> u32 {
        let mut f = 0u32;
        if self.ss4_route_c32 {
            f |= fmm::ss4_gpu::SS4_FLAG_ROUTE_C32;
        }
        if self.ss4_trace_origins {
            f |= fmm::ss4_gpu::SS4_FLAG_TRACE_ORIGINS;
        }
        if !self.no_plus_filter {
            f |= fmm::ss4_gpu::SS4_FLAG_PLUS_FILTER | fmm::ss4_gpu::SS4_FLAG_SKIP_C32_PLUS;
        }
        if !self.no_elliptic_bridge {
            f |= fmm::ss4_gpu::SS4_FLAG_ELLIPTIC_BRIDGE;
        }
        if !self.no_trap_breaker {
            f |= fmm::ss4_gpu::SS4_FLAG_TRAP_BREAKER;
        }
        if !self.no_tau_restart {
            f |= fmm::ss4_gpu::SS4_FLAG_TAU_RESTART;
        }
        if self.elliptic_preserve_frac > 0.0 && !self.no_elliptic_bridge {
            f |= fmm::ss4_gpu::SS4_FLAG_ELLIPTIC_PRESERVE;
        }
        f
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StreamOccupancy {
    pub walkers: usize,
    pub trap_r33_frac: f64,
    pub c32_funnel_frac: f64,
    pub elliptic_active_frac: f64,
    pub other_frac: f64,
    pub elliptic_factors_mean: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RankOrbitSummary {
    pub rank: usize,
    pub walkers: usize,
    pub a_orb2_mean: f64,
    pub b_orb2_mean: f64,
    pub b_hyp_o5_mean: f64,
    pub elliptic_o36_mean: f64,
    pub elliptic_active_frac: f64,
    pub trap_pure_orb2_frac: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TrapCounters {
    pub flips: u64,
    pub plus_accepted: u64,
    pub plus_rejected: u64,
    pub c32_plus_skipped: u64,
    pub bridge_2to4_injected: u64,
    pub bridge_2to4_survived_100steps: u64,
    pub trap_breaks_bridge: u64,
    pub trap_breaks_restart: u64,
    pub tau_restarts: u64,
    pub r32_c32_hits: u64,
    pub r32_c32_b_hits: u64,
    pub r32_c32_tau_hits: u64,
    pub r32_novel_hits: u64,
    pub r31_hits: u64,
    pub stall_events: u64,
    pub stall_steps_sum: u64,
    pub stall_steps_max: u64,
    pub stall_hist: [u64; 12],
    pub stall_p50: Option<u64>,
    pub stall_p90: Option<u64>,
    pub stall_p99: Option<u64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TrapTraceSample {
    pub time: String,
    pub elapsed_s: f64,
    pub kernel_s: f64,
    pub best_rank: usize,
    pub flips_per_s: f64,
    pub overall: StreamOccupancy,
    pub exploit: StreamOccupancy,
    pub escape: StreamOccupancy,
    pub counters: TrapCounters,
}

/// Complete SS4 escape policy + telemetry tracker implementing `SearchPolicy`.
pub struct Ss4EscapePolicy {
    pub config: Ss4EscapeConfig,
    pub discovery: crate::ss4_discovery::Discovery,
    pub trace: Vec<TrapTraceSample>,
    pub latest_by_rank: Vec<RankOrbitSummary>,
    pub cumulative_rank_acc: BTreeMap<usize, [f64; 7]>, // [samples, ao2, bo2, bhyp, ell, ell_act, trap]
    pub counters: TrapCounters,
    pub seen_r32_states: HashMap<Vec<PackedTerm>, R32Class>,
    pub seen_r31_states: HashSet<Vec<PackedTerm>>,
    pub witness_files: Vec<String>,
}

impl Ss4EscapePolicy {
    pub fn new(config: Ss4EscapeConfig) -> Self {
        Self {
            config,
            discovery: Default::default(),
            trace: Vec::new(),
            latest_by_rank: Vec::new(),
            cumulative_rank_acc: BTreeMap::new(),
            counters: TrapCounters::default(),
            seen_r32_states: HashMap::new(),
            seen_r31_states: HashSet::new(),
            witness_files: Vec::new(),
        }
    }

    pub fn classify_and_record_witness(&mut self, scheme: &Scheme) -> Option<R32Class> {
        let rank = scheme.rank();
        let fp = pack_canonical(scheme);
        if rank <= 31 {
            if self.seen_r31_states.insert(fp) {
                self.counters.r31_hits += 1;
            }
            return Some(R32Class::Novel);
        }
        if rank == 32 {
            let class = if let Some(&cached) = self.seen_r32_states.get(&fp) {
                cached
            } else {
                let c = Ss4C32Classifier::global().classify_r32(scheme);
                self.seen_r32_states.insert(fp, c);
                c
            };
            match class {
                R32Class::C32BDup => {
                    self.counters.r32_c32_hits += 1;
                    self.counters.r32_c32_b_hits += 1;
                }
                R32Class::C32ADupTau => {
                    self.counters.r32_c32_hits += 1;
                    self.counters.r32_c32_tau_hits += 1;
                }
                R32Class::Novel => {
                    self.counters.r32_novel_hits += 1;
                }
                R32Class::NotRank32 => {}
            }
            return Some(class);
        }
        None
    }

    // Cumulative, exact nearest-rank percentiles. Last bin is overflow.
    pub fn update_stall_percentiles(&mut self, bins: &[u64]) {
        let count: u64 = bins.iter().sum();
        let pct = |q: u64| {
            if count == 0 {
                return None;
            }
            let mut seen = 0_u64;
            let target = (u128::from(count) * u128::from(q)).div_ceil(100);
            for (i, n) in bins.iter().enumerate().take(bins.len() - 1) {
                seen += *n;
                if u128::from(seen) >= target {
                    return Some(i as u64);
                }
            }
            None
        };
        self.counters.stall_p50 = pct(50);
        self.counters.stall_p90 = pct(90);
        self.counters.stall_p99 = pct(99);
    }

    #[cfg(feature = "gpu")]
    pub fn record_gpu_snapshot(
        &mut self,
        elapsed_s: f64,
        kernel_s: f64,
        best_rank: usize,
        gpu_counters: &fmm::ss4_gpu::GpuSs4Counters,
        metrics: &[fmm::ss4_gpu::GpuSs4WalkMetrics],
        stall_bins: &[u64],
    ) {
        self.counters.flips = gpu_counters.flips;
        self.counters.plus_accepted = gpu_counters.plus_accepted;
        self.counters.plus_rejected = gpu_counters.plus_rejected;
        self.counters.c32_plus_skipped = gpu_counters.c32_plus_skipped;
        self.counters.bridge_2to4_injected = gpu_counters.bridge_2to4_injected;
        self.counters.bridge_2to4_survived_100steps = gpu_counters.bridge_2to4_survived_100steps;
        self.counters.trap_breaks_bridge = gpu_counters.trap_breaks_bridge;
        self.counters.trap_breaks_restart = gpu_counters.trap_breaks_restart;
        self.counters.tau_restarts = gpu_counters.tau_restarts;
        self.counters.stall_events = gpu_counters.stall_events;
        self.counters.stall_steps_sum = gpu_counters.stall_steps_sum;
        self.counters.stall_steps_max = gpu_counters.stall_steps_max;
        self.counters.stall_hist = gpu_counters.stall_hist;
        self.update_stall_percentiles(stall_bins);

        let summarize = |filter: Option<u8>| -> StreamOccupancy {
            let mut n = 0usize;
            let mut trap = 0usize;
            let mut funnel = 0usize;
            let mut ell = 0usize;
            let mut ell_sum = 0usize;
            for m in metrics {
                if let Some(s) = filter {
                    if m.stream != s {
                        continue;
                    }
                }
                n += 1;
                ell_sum += usize::from(m.elliptic_o36);
                if m.elliptic_o36 > 0 {
                    ell += 1;
                } else if m.is_c32_exact_sig != 0 {
                    funnel += 1;
                } else if m.a_orb2 as i32 == m.rank && m.b_orb2 as i32 == m.rank {
                    trap += 1;
                } else if m.is_c32_funnel != 0 {
                    funnel += 1;
                }
            }
            if n == 0 {
                return StreamOccupancy::default();
            }
            let nf = n as f64;
            let trap_f = trap as f64 / nf;
            let funnel_f = funnel as f64 / nf;
            let ell_f = ell as f64 / nf;
            let other_f = (1.0 - trap_f - funnel_f - ell_f).max(0.0);
            StreamOccupancy {
                walkers: n,
                trap_r33_frac: trap_f,
                c32_funnel_frac: funnel_f,
                elliptic_active_frac: ell_f,
                other_frac: other_f,
                elliptic_factors_mean: ell_sum as f64 / nf,
            }
        };

        let overall = summarize(None);
        let exploit = summarize(Some(0));
        let escape = summarize(Some(1));

        // Accumulate per-rank orbit statistics across ranks 36..=31.
        let mut cur_rank_acc: BTreeMap<usize, [f64; 7]> = BTreeMap::new();
        for m in metrics {
            let r = m.rank.max(0) as usize;
            if TRACKED_RANKS.contains(&r) {
                for map in std::iter::once(&mut cur_rank_acc)
                    .chain((elapsed_s > 0.0).then_some(&mut self.cumulative_rank_acc))
                {
                    let e = map.entry(r).or_insert([0.0; 7]);
                    e[0] += 1.0;
                    e[1] += f64::from(m.a_orb2);
                    e[2] += f64::from(m.b_orb2);
                    e[3] += f64::from(m.b_hyp_o5);
                    e[4] += f64::from(m.elliptic_o36);
                    if m.elliptic_o36 > 0 {
                        e[5] += 1.0;
                    }
                    if m.a_orb2 as i32 == m.rank && m.b_orb2 as i32 == m.rank {
                        e[6] += 1.0;
                    }
                }
            }
        }
        self.latest_by_rank = TRACKED_RANKS
            .iter()
            .filter_map(|&r| {
                let e = self
                    .cumulative_rank_acc
                    .get(&r)
                    .or_else(|| cur_rank_acc.get(&r))?;
                if e[0] <= 0.0 {
                    return None;
                }
                Some(RankOrbitSummary {
                    rank: r,
                    walkers: e[0] as usize,
                    a_orb2_mean: e[1] / e[0],
                    b_orb2_mean: e[2] / e[0],
                    b_hyp_o5_mean: e[3] / e[0],
                    elliptic_o36_mean: e[4] / e[0],
                    elliptic_active_frac: e[5] / e[0],
                    trap_pure_orb2_frac: e[6] / e[0],
                })
            })
            .collect();

        let flips_per_s = if kernel_s > 0.0 {
            gpu_counters.flips as f64 / kernel_s
        } else {
            0.0
        };
        self.trace.push(TrapTraceSample {
            time: crate::telemetry::now(),
            elapsed_s,
            kernel_s,
            best_rank,
            flips_per_s,
            overall,
            exploit,
            escape,
            counters: self.counters.clone(),
        });
        if self.trace.len() > 600 {
            let n = self.trace.len();
            self.trace = self
                .trace
                .drain(..)
                .enumerate()
                .filter_map(|(i, row)| (i % 2 == 0 || i == n - 1).then_some(row))
                .collect();
        }
    }

    pub fn cumulative_rank_summaries(&self) -> Vec<RankOrbitSummary> {
        self.latest_by_rank.clone()
    }
}

impl SearchPolicy for Ss4EscapePolicy {
    fn name(&self) -> &'static str {
        "ss4-escape"
    }

    fn is_enabled(&self) -> bool {
        self.config.ss4_escape
    }

    fn score_candidate(&self, scheme: &Scheme) -> i64 {
        i64::from(extract_ss4_features(scheme).alg_score_c32_raw())
    }

    fn score_escape(&self, scheme: &Scheme) -> i64 {
        i64::from(extract_ss4_features(scheme).escape_score())
    }

    fn classify_witness(&mut self, scheme: &Scheme) -> Option<String> {
        self.classify_and_record_witness(scheme).map(|c| match c {
            R32Class::C32BDup => "C_32 (B-dup)".into(),
            R32Class::C32ADupTau => "C_32 (tau A-dup)".into(),
            R32Class::Novel => format!("NOVEL rank-{}", scheme.rank()),
            R32Class::NotRank32 => "other".into(),
        })
    }

    fn diagnostics(&self) -> Value {
        let last = self.trace.last();
        json!({
            "policy": self.name(),
            "config": self.config,
            "latest_occupancy": last.map(|s| json!({
                "trap_r33_frac": s.overall.trap_r33_frac,
                "c32_funnel_frac": s.overall.c32_funnel_frac,
                "elliptic_active_frac": s.overall.elliptic_active_frac,
                "elliptic_factors_mean": s.overall.elliptic_factors_mean,
                "exploit": s.exploit,
                "escape": s.escape,
            })),
            "discovery": self.discovery,
            "orbit_by_rank": self.latest_by_rank,
            "counters": self.counters,
            "unique_r32_fingerprints": self.seen_r32_states.len(),
            "unique_r31_fingerprints": self.seen_r31_states.len(),
            "witness_files": self.witness_files,
        })
    }

    fn telemetry_datasets(&self) -> Map<String, Value> {
        crate::trap_view::datasets(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn orbit_lut_matches_exact_gl4_orbits_and_sizes() {
        let mut counts = [0usize; 7];
        for &o in &ORBIT_LUT {
            counts[o as usize] += 1;
        }
        assert_eq!(counts, [1, 15, 105, 35, 420, 280, 168]);
        assert_eq!(ELLIPTIC_VECS.len(), 203);
        for &v in &ELLIPTIC_VECS {
            assert!(is_elliptic_orbit(ORBIT_LUT[v as usize]));
        }
        // Exhaustively cross-check all 1024 entries against the full 20,160-element GL(4, F2) action.
        let clf = Ss4C32Classifier::global();
        let gl4_lut = clf.compute_gl4_orbit_lut();
        assert_eq!(ORBIT_LUT, gl4_lut, "ORBIT_LUT must match GL(4, F2) orbits bit-for-bit");
    }

    #[test]
    fn exact_stall_quantiles_and_overflow() {
        let mut p = Ss4EscapePolicy::new(Default::default());
        p.update_stall_percentiles(&[0, 50, 40, 9, 1]);
        assert_eq!(
            (
                p.counters.stall_p50,
                p.counters.stall_p90,
                p.counters.stall_p99
            ),
            (Some(1), Some(2), Some(3))
        );
        p.update_stall_percentiles(&[0, 0, 1]);
        assert!(p.counters.stall_p50.is_none());
    }

    #[test]
    fn verify_ss4_and_canon_c32_and_tau() {
        let naive = Scheme::naive_in(SS4_FORMAT, Ring::F2);
        assert!(verify_ss4(&naive));
        assert!(verify_ss4(&apply_tau(&naive)));

        let c32 = canon_c32_scheme();
        assert_eq!(c32.rank(), 32);
        assert!(verify_ss4(&c32));
        c32.verify().unwrap();
        let f = extract_ss4_features(&c32);
        assert_eq!(f.a_orb2, 32);
        assert_eq!(f.b_orb2, 28);
        assert_eq!(f.b_hyp_o5, 3);
        assert_eq!(f.elliptic_o36, 0);
        assert_eq!((f.dup_a, f.dup_b, f.dup_c, f.flip_deg), (0, 3, 0, 3));
        assert!(f.is_c32_exact_sig());
        assert!(!f.is_pure_orb2_trap());
        assert_eq!(f.alg_score_or_only(), 10 * 3 + 4 * (32 - 28) - 2 * 3 - 4 * 0);
        assert_eq!(f.alg_score_or_only(), 40);

        let tau_c32 = apply_tau(&c32);
        assert!(verify_ss4(&tau_c32));
        let ft = extract_ss4_features(&tau_c32);
        assert!(ft.is_c32_exact_sig());
        assert_eq!(Ss4C32Classifier::global().classify_r32(&c32), R32Class::C32BDup);
        assert_eq!(Ss4C32Classifier::global().classify_r32(&tau_c32), R32Class::C32ADupTau);
    }

    #[test]
    fn bridge_2to4_bit_exact_on_c32_r33_and_random_schemes() {
        let mut rng = StdRng::seed_from_u64(0x554_b41d_6e01);
        let c32 = canon_c32_scheme();
        // 1) Test on C_32 across both modes and Orbit-3 + Orbit-6 vectors.
        for &(i, j, mode, v) in &[
            (0, 5, 0, ELLIPTIC_VECS[0]),
            (3, 17, 1, ELLIPTIC_VECS[40]),
            (10, 29, 0, ELLIPTIC_VECS[202]),
            (1, 22, 1, ELLIPTIC_VECS[12]),
        ] {
            let bridged = apply_bridge_2to4(&c32, i, j, mode, v).unwrap();
            assert!(verify_ss4(&bridged), "bridge failed verify_ss4 on C_32 ({i},{j},{mode},{v:#x})");
            bridged.verify().unwrap();
            let fb = extract_ss4_features(&bridged);
            assert!(fb.elliptic_o36 > 0, "expected elliptic factors after 2->4 elliptic bridge");
        }

        // 2) Test on random flip-walk descendants (including rank-33 / intermediate states).
        let mut w = Walker::new(&Scheme::naive_in(SS4_FORMAT, Ring::F2), 77);
        let mut best_terms = w.terms.clone();
        w.run(2000, &fmm::walk::WalkParams::default(), &mut best_terms, 0, |_| {});
        let rand_scheme = Scheme {
            fmt: SS4_FORMAT,
            ring: Ring::F2,
            terms: w.terms.clone(),
            neg: Vec::new(),
            two: Vec::new(),
        };
        assert!(verify_ss4(&rand_scheme));
        for _ in 0..20 {
            let n = rand_scheme.rank();
            let i = rng.gen_range(0..n);
            let mut j = rng.gen_range(0..(n - 1));
            if j >= i {
                j += 1;
            }
            let mode = rng.gen_range(0..2);
            let v = ELLIPTIC_VECS[rng.gen_range(0..ELLIPTIC_VECS.len())];
            let bridged = apply_bridge_2to4(&rand_scheme, i, j, mode, v).unwrap();
            assert!(verify_ss4(&bridged));
            bridged.verify().unwrap();
        }

        // 3) If saved rank-33 witness exists in workspace, test bridge directly on it too!
        let r33_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/ss4-4096-2p20-20261229/best-warm-33.scheme.txt");
        if let Ok(text) = std::fs::read_to_string(&r33_path) {
            let r33 = Scheme::parse(&text).unwrap();
            assert_eq!(r33.rank(), 33);
            assert!(verify_ss4(&r33));
            let fr33 = extract_ss4_features(&r33);
            assert!(fr33.is_pure_orb2_trap(), "warm-33 must be detected as a pure Orbit-2 trap");
            assert!(!fr33.is_c32_exact_sig());
            let bridged = apply_bridge_2to4(&r33, 0, 10, 0, ELLIPTIC_VECS[0]).unwrap();
            assert!(verify_ss4(&bridged));
            let fb = extract_ss4_features(&bridged);
            assert!(fb.elliptic_o36 > 0);
            assert!(!fb.is_pure_orb2_trap());
        }
    }

    #[test]
    fn plus_filter_and_trap_breaker_and_non_c32_classification() {
        // 1) On C_32 signature state, every 1-plus must be skipped (`c32_skipped = true, accepted = false`).
        let c32 = canon_c32_scheme();
        let d_c32 = check_plus_filter(&c32, 0, 5, 0);
        assert!(d_c32.c32_skipped && !d_c32.accepted);

        // 2) Construct a non-C32 scheme and verify paired_endpoints / new_collision filtering.
        let mut s = canon_c32_scheme();
        // Add an isolated dummy pair via bridge so rank > 32 (no longer C_32 signature).
        let bridged = apply_bridge_2to4(&s, 0, 5, 0, ELLIPTIC_VECS[0]).unwrap();
        // Find at least one accepted move (paired endpoint) and verify filter logic consistency.
        let mut saw_accept = false;
        let mut saw_reject = false;
        for i in 0..bridged.rank() {
            for j in (i + 1)..bridged.rank() {
                if bridged.terms[i][0] == bridged.terms[j][0]
                    || bridged.terms[i][1] == bridged.terms[j][1]
                    || bridged.terms[i][2] == bridged.terms[j][2]
                {
                    continue;
                }
                let dec = check_plus_filter(&bridged, i, j, 0);
                assert!(!dec.c32_skipped);
                assert_eq!(dec.accepted, dec.paired_endpoints >= 1 || dec.new_collision);
                if dec.accepted { saw_accept = true; } else { saw_reject = true; }
                if saw_accept && saw_reject { break; }
            }
            if saw_accept && saw_reject { break; }
        }
        assert!(saw_accept, "expected at least one accepted plus move");
        assert!(saw_reject, "expected at least one rejected plus move");

        // 3) Trap breaker triggers ForceBridge2To4 in escape stream and ForceRestart in exploit stream.
        let pure_orb2_feat = Ss4Features {
            rank: 33,
            a_orb2: 33,
            b_orb2: 33,
            a_hyp_o5: 0,
            b_hyp_o5: 0,
            elliptic_o36: 0,
            ..Default::default()
        };
        assert!(pure_orb2_feat.is_pure_orb2_trap());
        let (st1, act1) = evaluate_trap_breaker(&pure_orb2_feat, true, true, 62, 64, true);
        assert_eq!((st1, act1), (63, TrapBreakerAction::Continue));
        let (st2, act2) = evaluate_trap_breaker(&pure_orb2_feat, true, true, 63, 64, true);
        assert_eq!((st2, act2), (0, TrapBreakerAction::ForceBridge2To4));
        let (st3, act3) = evaluate_trap_breaker(&pure_orb2_feat, false, true, 63, 64, true);
        assert_eq!((st3, act3), (0, TrapBreakerAction::ForceRestart));

        // 4) Non-C32 rank-32 synthetic scheme (violating C_32 orbit signature) classifies as Novel.
        s.terms[0][0] = u128::from(ELLIPTIC_VECS[0]); // breaks verify_ss4 intentionally just to test signature classifier
        assert_eq!(Ss4C32Classifier::global().classify_r32(&s), R32Class::Novel);
    }

    #[test]
    fn reference_scores_match_work_ss4_algebraic_escape_agy() {
        // Verify exact reference score parity on saved witnesses if present in the workspace.
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/ss4-4096-2p20-20261229");
        let w32_path = base.join("best-frozen-32.scheme.txt");
        if let Ok(txt) = std::fs::read_to_string(&w32_path) {
            let s32 = Scheme::parse(&txt).unwrap();
            assert!(verify_ss4(&s32));
            let f = extract_ss4_features(&s32);
            assert_eq!(f.a_orb2, 32);
            assert_eq!(f.b_orb2, 28);
            assert_eq!(f.b_hyp_o5, 3);
            assert_eq!(f.elliptic_o36, 0);
            assert_eq!(f.alg_score_or_only(), 40);
            assert_eq!(Ss4C32Classifier::global().classify_r32(&s32), R32Class::C32BDup);
        }
    }
}
