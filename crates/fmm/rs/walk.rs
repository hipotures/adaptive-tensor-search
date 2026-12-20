//! Reference CPU flip-graph walker over F2 (Kauers & Moosbauer, arXiv:2212.01175).
//!
//! Moves on a scheme `sum_t a_t (x) b_t (x) c_t`:
//! * **flip** on two terms sharing the factor in mode `d` (say `x = (a,b,c)`, `y = (a,b',c')`):
//!   `x <- (a, b+b', c)`, `y <- (a, b', c'+c)`; the orientation (which of the two other modes is
//!   added into which term) is chosen at random. Rank is unchanged.
//! * **reduction**: two terms that agree in two modes merge, `(a,b,c)+(a,b,c') = (a,b,c+c')`;
//!   a term with a zero factor is dropped. Rank decreases.
//! * **plus transition**: `(a,b,c)+(a',b',c') = (a+a',b,c) + (a',b+b',c) + (a',b',c+c')`
//!   (modes randomly permuted). Rank increases by one; used to leave plateaus.
//!
//! Flip candidates are found by random probing, like the "probe rounds" of the ALENEX GPU
//! kernels: pick a random term `x` and mode `d`; if another term shares `x`'s mode-`d` factor,
//! flip with a uniformly random such partner. The invariant maintained after every move is that
//! no two terms agree in two modes and no factor is zero (fully reduced scheme).

use crate::rng::Rng;
use crate::scheme::{Scheme, Term};
const NIL: u32 = u32::MAX;
const LAHC_LEN: usize = 256;
const TABU_LEN: usize = 64;
const LNS_INTERVAL: u64 = 4096;
const LNS_SUB_STEPS: u64 = 384;

#[inline]
fn lahc_cost(rank: usize, nnz: u32) -> (usize, u32) {
    let band = (rank as u32 / 3).max(4);
    (rank, nnz / band)
}

#[inline]
fn lahc_init_cost(rank: usize, nnz: u32) -> (usize, u32) {
    let (r, b) = lahc_cost(rank, nnz);
    (r, b.saturating_add(3))
}

#[inline]
fn mix(key: u128) -> u64 {
    let x = key as u64 ^ ((key >> 64) as u64).rotate_left(19);
    let z = (x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^ (z >> 32)
}

#[inline]
pub fn term_nnz(t: &Term) -> u32 {
    t[0].count_ones() + t[1].count_ones() + t[2].count_ones()
}

#[inline]
pub fn terms_nnz(terms: &[Term]) -> u32 {
    terms.iter().map(term_nnz).sum()
}

#[inline]
fn hash_term(t: &Term) -> u64 {
    mix(t[0]) ^ mix(t[1]).rotate_left(21) ^ mix(t[2]).rotate_left(42)
}

/// Agarwal rank-radius barrier neighborhood size: selects `k >= max(9, ceil(rank / 4))` terms
/// when `rank >= 9`, falling back cleanly to `rank` on smaller ranks (e.g. `2x2x2`).
#[inline]
pub fn lns_neighborhood_size(rank: usize) -> usize {
    if rank < 9 {
        rank
    } else {
        9.max(rank.div_ceil(4)).min(rank)
    }
}

#[derive(Clone, Copy)]
struct Slot {
    key: u128,
    head: u32, // NIL = empty slot
    len: u32,
}

/// Allocation-free index of one mode: factor value -> intrusive doubly linked list of the terms
/// holding it. Open addressing with linear probing and backward-shift deletion (no tombstones);
/// `next`/`prev` are per-term links. Memory grows only when the term capacity is exceeded.
struct ModeIndex {
    slots: Vec<Slot>,
    mask: usize,
    next: Vec<u32>,
    prev: Vec<u32>,
}

impl ModeIndex {
    fn new(cap: usize) -> Self {
        let n = (4 * cap).next_power_of_two().max(64);
        ModeIndex {
            slots: vec![Slot { key: 0, head: NIL, len: 0 }; n],
            mask: n - 1,
            next: vec![NIL; cap],
            prev: vec![NIL; cap],
        }
    }

    fn clear(&mut self) {
        self.slots.iter_mut().for_each(|s| s.head = NIL);
    }

    /// Slot holding `key`, or the empty slot where it would go.
    #[inline]
    fn find(&self, key: u128) -> usize {
        let mut i = mix(key) as usize & self.mask;
        loop {
            let s = &self.slots[i];
            if s.head == NIL || s.key == key {
                return i;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, key: u128) -> Option<&Slot> {
        let s = &self.slots[self.find(key)];
        (s.head != NIL).then_some(s)
    }

    #[inline]
    fn insert(&mut self, key: u128, t: u32) {
        let i = self.find(key);
        let s = &mut self.slots[i];
        if s.head == NIL {
            *s = Slot { key, head: NIL, len: 0 };
        }
        let old = s.head;
        s.head = t;
        s.len += 1;
        self.next[t as usize] = old;
        self.prev[t as usize] = NIL;
        if old != NIL {
            self.prev[old as usize] = t;
        }
    }

    #[inline]
    fn remove(&mut self, key: u128, t: u32) {
        let i = self.find(key);
        debug_assert!(self.slots[i].head != NIL, "index out of sync");
        let (p, n) = (self.prev[t as usize], self.next[t as usize]);
        if p == NIL {
            self.slots[i].head = n;
        } else {
            self.next[p as usize] = n;
        }
        if n != NIL {
            self.prev[n as usize] = p;
        }
        self.slots[i].len -= 1;
        if self.slots[i].len == 0 {
            self.delete_slot(i);
        }
    }

    /// Backward-shift deletion for linear probing.
    fn delete_slot(&mut self, mut i: usize) {
        self.slots[i].head = NIL;
        let mut j = i;
        loop {
            j = (j + 1) & self.mask;
            if self.slots[j].head == NIL {
                return;
            }
            let k = mix(self.slots[j].key) as usize & self.mask;
            // the entry at j may move to i only if its home k is not cyclically in (i, j]
            let in_range = if i <= j { i < k && k <= j } else { i < k || k <= j };
            if !in_range {
                self.slots[i] = self.slots[j];
                self.slots[j].head = NIL;
                i = j;
            }
        }
    }

    /// Term `from` (holding `key`) now lives at index `to`; `to` must be unlinked.
    #[inline]
    fn rename(&mut self, key: u128, from: u32, to: u32) {
        let (p, n) = (self.prev[from as usize], self.next[from as usize]);
        self.prev[to as usize] = p;
        self.next[to as usize] = n;
        if p == NIL {
            let i = self.find(key);
            self.slots[i].head = to;
        } else {
            self.next[p as usize] = to;
        }
        if n != NIL {
            self.prev[n as usize] = to;
        }
    }

    #[inline]
    fn iter(&self, head: u32) -> impl Iterator<Item = u32> + '_ {
        std::iter::successors((head != NIL).then_some(head), move |&t| {
            let n = self.next[t as usize];
            (n != NIL).then_some(n)
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WalkParams {
    /// Probe attempts per step before the step counts as "no flip found".
    pub probes: u32,
    /// Flips without a reduction before a plus transition is applied.
    pub plateau: u64,
    /// Never let the rank exceed `best + slack` (otherwise reset to the walker's best scheme).
    pub slack: usize,
    /// Enable Agarwal rank-radius LNS sub-neighborhood optimization (`k >= max(9, rank/4)` when `rank >= 9`).
    pub lns: bool,
    /// Enable Late Acceptance Hill Climbing on `(rank, nnz)`.
    pub lahc: bool,
    /// Enable recent state-hash tabu ring.
    pub tabu: bool,
}

impl Default for WalkParams {
    fn default() -> Self {
        WalkParams { probes: 16, plateau: 100_000, slack: 2, lns: false, lahc: false, tabu: false }
    }
}

#[derive(Clone, Debug, Default)]
pub struct WalkStats {
    pub flips: u64,
    pub probe_misses: u64,
    pub reductions: u64,
    pub plus: u64,
    pub resets: u64,
    pub lns_attempts: u64,
    pub lns_accepts: u64,
    pub lahc_rejects: u64,
    pub tabu_rejects: u64,
}

enum ProbeResult {
    NoPartner,
    RejectedTabu,
    RejectedLahc,
    Accepted { had_reduction: bool },
}

pub struct Walker {
    pub terms: Vec<Term>,
    idx: [ModeIndex; 3],
    pub rng: Rng,
    pub stats: WalkStats,
    since_reduction: u64,
    /// worklist of term indices whose reducibility must be checked (kept consistent on removal)
    work: Vec<u32>,
    cur_nnz: u32,
    state_hash: u64,
    lahc_hist: Vec<(usize, u32)>,
    lahc_idx: usize,
    tabu_ring: Vec<u64>,
    tabu_idx: usize,
    guided_steps: u64,
}

impl Walker {
    pub fn new(scheme: &Scheme, seed: u64) -> Self {
        Self::from_terms(&scheme.terms, seed)
    }

    pub fn from_terms(terms: &[Term], seed: u64) -> Self {
        let mut w = Walker {
            terms: Vec::with_capacity(2 * terms.len() + 64),
            idx: std::array::from_fn(|_| ModeIndex::new(2 * terms.len() + 64)),
            rng: Rng::new(seed),
            stats: WalkStats::default(),
            since_reduction: 0,
            work: Vec::new(),
            cur_nnz: 0,
            state_hash: 0,
            lahc_hist: Vec::new(),
            lahc_idx: 0,
            tabu_ring: Vec::new(),
            tabu_idx: 0,
            guided_steps: 0,
        };
        w.load(terms);
        w
    }

    pub fn load(&mut self, terms: &[Term]) {
        self.terms.clear();
        self.idx.iter_mut().for_each(|m| m.clear());
        for &t in terms {
            self.add_term(t);
        }
        // bring an arbitrary input into the reduced invariant
        self.work.extend(0..self.terms.len() as u32);
        self.drain_reductions();
        self.since_reduction = 0;
        self.sync_cost_and_hash();
    }

    #[inline]
    fn sync_cost_and_hash(&mut self) {
        self.cur_nnz = terms_nnz(&self.terms);
        self.state_hash = self.terms.iter().fold(0u64, |h, t| h ^ hash_term(t));
    }

    pub fn nnz(&self) -> u32 {
        self.cur_nnz
    }

    pub fn rank(&self) -> usize {
        self.terms.len()
    }

    #[inline]
    fn set_factor(&mut self, i: u32, d: usize, new: u128) {
        let old = self.terms[i as usize][d];
        self.idx[d].remove(old, i);
        self.terms[i as usize][d] = new;
        self.idx[d].insert(new, i);
    }

    fn remove_term(&mut self, i: u32) {
        let t = self.terms[i as usize];
        for d in 0..3 {
            self.idx[d].remove(t[d], i);
        }
        let last = (self.terms.len() - 1) as u32;
        if i != last {
            let lt = self.terms[last as usize];
            for d in 0..3 {
                self.idx[d].rename(lt[d], last, i);
            }
            self.terms[i as usize] = lt;
        }
        self.terms.pop();
        // keep the worklist consistent: drop i, rename last -> i
        self.work.retain(|&x| x != i);
        for x in self.work.iter_mut() {
            if *x == last {
                *x = i;
            }
        }
    }

    fn add_term(&mut self, t: Term) -> u32 {
        let i = self.terms.len() as u32;
        if self.terms.len() == self.idx[0].next.len() {
            // rare: more terms than the preallocated capacity; also widen the hash tables
            let cap = 2 * self.terms.len();
            let terms = std::mem::take(&mut self.terms);
            self.idx = std::array::from_fn(|_| ModeIndex::new(cap));
            self.terms.reserve(cap);
            for t in terms {
                self.add_term(t);
            }
        }
        self.terms.push(t);
        for d in 0..3 {
            self.idx[d].insert(t[d], i);
        }
        i
    }

    /// Find a term `u != x` agreeing with `x` in two modes; returns (u, differing mode).
    fn find_partner(&self, x: u32) -> Option<(u32, usize)> {
        let t = self.terms[x as usize];
        for d in 0..3 {
            if let Some(sl) = self.idx[d].get(t[d]) {
                if sl.len < 2 {
                    continue;
                }
                let (e, f) = ((d + 1) % 3, (d + 2) % 3);
                for u in self.idx[d].iter(sl.head) {
                    if u == x {
                        continue;
                    }
                    let tu = self.terms[u as usize];
                    if tu[e] == t[e] {
                        return Some((u, f));
                    }
                    if tu[f] == t[f] {
                        return Some((u, e));
                    }
                }
            }
        }
        None
    }

    /// Process the worklist until the scheme is fully reduced. Returns the number of rank drops.
    fn drain_reductions(&mut self) -> u64 {
        let mut drops = 0;
        while let Some(x) = self.work.pop() {
            if x as usize >= self.terms.len() {
                continue;
            }
            let t = self.terms[x as usize];
            if t.iter().any(|&f| f == 0) {
                self.remove_term(x);
                drops += 1;
                continue;
            }
            if let Some((u, g)) = self.find_partner(x) {
                // x + u merge into u (mode g summed); x disappears
                let new = self.terms[u as usize][g] ^ t[g];
                let last = (self.terms.len() - 1) as u32;
                self.remove_term(x);
                let u = if u == last { x } else { u };
                self.set_factor(u, g, new);
                self.work.push(u);
                drops += 1;
            }
        }
        drops
    }

    /// One probe: attempts a random flip. Returns true if a flip was applied.
    #[inline]
    fn probe_flip(&mut self) -> bool {
        let r = self.terms.len();
        let x = self.rng.below(r) as u32;
        let d = self.rng.below(3);
        let key = self.terms[x as usize][d];
        let sl = *self.idx[d].get(key).expect("index out of sync");
        let len = sl.len as usize;
        if len < 2 {
            return false;
        }
        // uniform partner among the other holders of the factor
        let j = self.rng.below(len - 1);
        let y = self.idx[d].iter(sl.head).filter(|&u| u != x).nth(j).expect("index out of sync");
        let (e, f) = if self.rng.coin() { ((d + 1) % 3, (d + 2) % 3) } else { ((d + 2) % 3, (d + 1) % 3) };
        let tx = self.terms[x as usize];
        let ty = self.terms[y as usize];
        self.set_factor(x, e, tx[e] ^ ty[e]);
        self.set_factor(y, f, ty[f] ^ tx[f]);
        self.work.push(x);
        self.work.push(y);
        true
    }

    /// Plus transition on two random terms differing in all modes. Returns false if none found quickly.
    fn plus(&mut self) -> bool {
        let r = self.terms.len();
        if r < 2 {
            return false;
        }
        for _ in 0..64 {
            let x = self.rng.below(r);
            let y = self.rng.below(r);
            let (tx, ty) = (self.terms[x], self.terms[y]);
            if x == y || (0..3).any(|d| tx[d] == ty[d]) {
                continue;
            }
            // random cyclic rotation of modes: (p,q,s)
            let rot = self.rng.below(3);
            let (p, q, s) = (rot, (rot + 1) % 3, (rot + 2) % 3);
            // x:(a,b,c), y:(a',b',c') -> (a+a',b,c) + (a',b+b',c) + (a',b',c+c')
            let (x32, y32) = (x as u32, y as u32);
            self.set_factor(x32, p, tx[p] ^ ty[p]);
            let mut mid = ty;
            mid[q] = tx[q] ^ ty[q];
            mid[s] = tx[s];
            self.set_factor(y32, s, tx[s] ^ ty[s]);
            let z = self.add_term(mid);
            self.work.extend([x32, y32, z]);
            self.drain_reductions();
            return true;
        }
        false
    }

    fn init_guided_buffers(&mut self, p: &WalkParams) {
        self.sync_cost_and_hash();
        if p.lahc && self.lahc_hist.is_empty() {
            self.lahc_hist = vec![lahc_init_cost(self.rank(), self.cur_nnz); LAHC_LEN];
            self.lahc_idx = 0;
        }
        if p.tabu && self.tabu_ring.is_empty() {
            self.tabu_ring = vec![0u64; TABU_LEN];
            self.tabu_idx = 0;
            self.tabu_push(self.state_hash);
        }
    }

    #[inline]
    fn tabu_contains(&self, h: u64) -> bool {
        h != 0 && self.tabu_ring.contains(&h)
    }

    #[inline]
    fn tabu_push(&mut self, h: u64) {
        if !self.tabu_ring.is_empty() {
            self.tabu_ring[self.tabu_idx] = h;
            self.tabu_idx = (self.tabu_idx + 1) % self.tabu_ring.len();
        }
    }

    fn reset_lahc_for_rank(&mut self) {
        if !self.lahc_hist.is_empty() {
            let entry = lahc_init_cost(self.rank(), self.cur_nnz);
            self.lahc_hist.fill(entry);
        }
    }

    fn bump_lahc_for_rank(&mut self) {
        if !self.lahc_hist.is_empty() {
            let r = self.rank();
            let entry = lahc_init_cost(r, self.cur_nnz);
            for slot in &mut self.lahc_hist {
                if slot.0 < r {
                    *slot = entry;
                }
            }
        }
    }

    /// Select a coupled factor-sharing sub-neighborhood of size `k.min(self.rank())`,
    /// respecting Agarwal's rank-radius barrier (`k >= max(9, rank / 4)` when `rank >= 9`).
    pub fn select_lns_subset(&mut self, k: usize) -> Vec<usize> {
        let r = self.terms.len();
        let k = k.min(r);
        if k == 0 {
            return Vec::new();
        }
        if k == r {
            return (0..r).collect();
        }
        let mut visited = vec![false; r];
        let mut selected = Vec::with_capacity(k);
        let mut seed = self.rng.below(r);
        for _ in 0..4 {
            let cand = self.rng.below(r);
            if (0..3).any(|d| self.idx[d].get(self.terms[cand][d]).is_some_and(|sl| sl.len >= 2)) {
                seed = cand;
                break;
            }
        }
        visited[seed] = true;
        selected.push(seed);
        let mut cursor = 0usize;
        while selected.len() < k {
            if cursor < selected.len() {
                let u = selected[cursor];
                cursor += 1;
                let rot = self.rng.below(3);
                for off in 0..3 {
                    let d = (rot + off) % 3;
                    if let Some(sl) = self.idx[d].get(self.terms[u][d]) {
                        let mut added = 0usize;
                        for v_u32 in self.idx[d].iter(sl.head) {
                            let v = v_u32 as usize;
                            if !visited[v] {
                                visited[v] = true;
                                selected.push(v);
                                added += 1;
                                if selected.len() == k || added >= 8 {
                                    break;
                                }
                            }
                        }
                    }
                    if selected.len() == k {
                        break;
                    }
                }
            } else {
                let mut s = self.rng.below(r);
                while visited[s] {
                    s = (s + 1) % r;
                }
                visited[s] = true;
                selected.push(s);
            }
        }
        selected
    }

    /// Run one Large Neighborhood Search destroy-and-repair step on a coupled sub-tensor of
    /// `lns_neighborhood_size(rank)` terms. Soundness (`mismatches == 0`) is preserved by construction.
    pub fn lns_step(
        &mut self,
        sub_steps: u64,
        p: &WalkParams,
        best: &mut Vec<Term>,
        target: usize,
        mut on_improve: impl FnMut(&[Term]),
    ) -> bool {
        self.lns_step_inner(sub_steps, p, best, target, &mut on_improve)
    }

    fn lns_step_inner(
        &mut self,
        sub_steps: u64,
        p: &WalkParams,
        best: &mut Vec<Term>,
        target: usize,
        on_improve: &mut dyn FnMut(&[Term]),
    ) -> bool {
        let k = lns_neighborhood_size(self.rank());
        if k < 2 {
            return false;
        }
        self.stats.lns_attempts += 1;
        let mut subset = self.select_lns_subset(k);
        let sub_terms: Vec<Term> = subset.iter().map(|&i| self.terms[i]).collect();
        let orig_nnz = terms_nnz(&sub_terms);
        let sub_seed = self.rng.next_u64() ^ 0xA5A5_5A5A_1234_5678;
        let mut sub = Walker::from_terms(&sub_terms, sub_seed);
        let mut sub_best = sub.terms.clone();
        let sub_p = WalkParams {
            probes: p.probes.max(8),
            plateau: (sub_steps / 4).clamp(16, 128),
            slack: 2,
            lns: false,
            lahc: p.lahc,
            tabu: p.tabu,
        };
        let mut noop = |_: &[Term]| {};
        sub.run_inner(sub_steps, &sub_p, &mut sub_best, 0, &mut noop);
        let mut cand = sub_best;
        if sub.terms.len() < cand.len() || (sub.terms.len() == cand.len() && terms_nnz(&sub.terms) < terms_nnz(&cand)) {
            cand = sub.terms;
        }
        let cand_nnz = terms_nnz(&cand);
        let accept = cand.len() < k || (cand.len() == k && (cand_nnz < orig_nnz || (p.lahc && cand_nnz <= orig_nnz && cand != sub_terms)));
        if !accept {
            return false;
        }
        subset.sort_unstable_by(|a, b| b.cmp(a));
        for i in subset {
            self.remove_term(i as u32);
        }
        for &t in &cand {
            let idx = self.add_term(t);
            self.work.push(idx);
        }
        let cross_drops = self.drain_reductions();
        self.sync_cost_and_hash();
        self.stats.lns_accepts += 1;
        let total_drops = (k - cand.len()) as u64 + cross_drops;
        if total_drops > 0 {
            self.stats.reductions += total_drops;
            self.since_reduction = 0;
        }
        if self.rank() < best.len() {
            best.clear();
            best.extend_from_slice(&self.terms);
            on_improve(&self.terms);
            if self.rank() <= target {
                return true;
            }
        }
        if p.tabu {
            self.tabu_push(self.state_hash);
        }
        if p.lahc {
            self.reset_lahc_for_rank();
        }
        true
    }

    #[inline]
    fn probe_flip_guided(
        &mut self,
        p: &WalkParams,
        cur_cost: (usize, u32),
        lahc_thresh: (usize, u32),
        best_cost: (usize, u32),
        allow_relax: bool,
    ) -> ProbeResult {
        let r = self.terms.len();
        let x = self.rng.below(r) as u32;
        let d = self.rng.below(3);
        let key = self.terms[x as usize][d];
        let sl = *self.idx[d].get(key).expect("index out of sync");
        let len = sl.len as usize;
        if len < 2 {
            return ProbeResult::NoPartner;
        }
        let j = self.rng.below(len - 1);
        let y = self.idx[d].iter(sl.head).filter(|&u| u != x).nth(j).expect("index out of sync");
        let (e, f) = if self.rng.coin() { ((d + 1) % 3, (d + 2) % 3) } else { ((d + 2) % 3, (d + 1) % 3) };
        let tx = self.terms[x as usize];
        let ty = self.terms[y as usize];
        let new_e = tx[e] ^ ty[e];
        let new_f = ty[f] ^ tx[f];
        if new_e == 0 || new_f == 0 {
            self.set_factor(x, e, new_e);
            self.set_factor(y, f, new_f);
            self.work.push(x);
            self.work.push(y);
            return ProbeResult::Accepted { had_reduction: true };
        }
        self.set_factor(x, e, new_e);
        self.set_factor(y, f, new_f);
        if self.find_partner(x).is_some() || self.find_partner(y).is_some() {
            self.work.push(x);
            self.work.push(y);
            return ProbeResult::Accepted { had_reduction: true };
        }
        let old_xy = tx[e].count_ones() + ty[f].count_ones();
        let new_xy = new_e.count_ones() + new_f.count_ones();
        let new_nnz = cur_cost.1 - old_xy + new_xy;
        let new_cost = (cur_cost.0, new_nnz);
        let mut ntx = tx;
        ntx[e] = new_e;
        let mut nty = ty;
        nty[f] = new_f;
        let new_hash = self.state_hash ^ hash_term(&tx) ^ hash_term(&ty) ^ hash_term(&ntx) ^ hash_term(&nty);
        let is_aspiration = new_cost < best_cost;
        if p.tabu && !is_aspiration && self.tabu_contains(new_hash) {
            self.set_factor(x, e, tx[e]);
            self.set_factor(y, f, ty[f]);
            return ProbeResult::RejectedTabu;
        }
        let cur_band = lahc_cost(cur_cost.0, cur_cost.1);
        let new_band = lahc_cost(new_cost.0, new_cost.1);
        if p.lahc && !allow_relax && new_band > cur_band && new_band > lahc_thresh {
            self.set_factor(x, e, tx[e]);
            self.set_factor(y, f, ty[f]);
            return ProbeResult::RejectedLahc;
        }
        self.cur_nnz = new_nnz;
        self.state_hash = new_hash;
        ProbeResult::Accepted { had_reduction: false }
    }

    fn run_guided(
        &mut self,
        steps: u64,
        p: &WalkParams,
        best: &mut Vec<Term>,
        target: usize,
        on_improve: &mut dyn FnMut(&[Term]),
    ) {
        self.init_guided_buffers(p);
        let mut best_nnz = terms_nnz(best);
        let mut consecutive_rejects = 0u32;
        for _ in 0..steps {
            self.guided_steps += 1;
            let cur_cost = (self.rank(), self.cur_nnz);
            let best_cost = (best.len(), best_nnz);
            let lahc_thresh = if p.lahc { self.lahc_hist[self.lahc_idx] } else { (usize::MAX, u32::MAX) };
            let allow_relax = consecutive_rejects >= 4;
            let mut accepted = None;
            let mut saw_reject = false;
            for _ in 0..p.probes {
                match self.probe_flip_guided(p, cur_cost, lahc_thresh, best_cost, allow_relax) {
                    ProbeResult::Accepted { had_reduction } => {
                        accepted = Some(had_reduction);
                        break;
                    }
                    ProbeResult::RejectedTabu => {
                        self.stats.tabu_rejects += 1;
                        saw_reject = true;
                    }
                    ProbeResult::RejectedLahc => {
                        self.stats.lahc_rejects += 1;
                        saw_reject = true;
                    }
                    ProbeResult::NoPartner => {}
                }
            }
            if let Some(had_reduction) = accepted {
                self.stats.flips += 1;
                consecutive_rejects = 0;
                if had_reduction {
                    let drops = self.drain_reductions();
                    self.sync_cost_and_hash();
                    self.stats.reductions += drops;
                    self.since_reduction = 0;
                    if p.tabu {
                        self.tabu_push(self.state_hash);
                    }
                    if p.lahc {
                        self.lahc_hist[self.lahc_idx] = lahc_cost(self.rank(), self.cur_nnz);
                        self.lahc_idx = (self.lahc_idx + 1) % LAHC_LEN;
                    }
                    if self.rank() < best.len() {
                        best.clear();
                        best.extend_from_slice(&self.terms);
                        best_nnz = self.cur_nnz;
                        on_improve(&self.terms);
                        if self.rank() <= target {
                            return;
                        }
                    } else if self.rank() == best.len() && self.cur_nnz < best_nnz {
                        best_nnz = self.cur_nnz;
                    }
                } else {
                    self.since_reduction += 1;
                    if p.tabu {
                        self.tabu_push(self.state_hash);
                    }
                    if p.lahc {
                        self.lahc_hist[self.lahc_idx] = lahc_cost(self.rank(), self.cur_nnz);
                        self.lahc_idx = (self.lahc_idx + 1) % LAHC_LEN;
                    }
                    if self.rank() == best.len() && self.cur_nnz < best_nnz {
                        best_nnz = self.cur_nnz;
                    }
                }
            } else {
                self.stats.probe_misses += 1;
                self.since_reduction += 1;
                if saw_reject {
                    consecutive_rejects = consecutive_rejects.saturating_add(1);
                }
                if p.lahc {
                    self.lahc_hist[self.lahc_idx] = lahc_cost(self.rank(), self.cur_nnz);
                    self.lahc_idx = (self.lahc_idx + 1) % LAHC_LEN;
                }
            }
            if p.lns
                && (self.guided_steps % LNS_INTERVAL == 0
                    || (self.since_reduction > 0 && self.since_reduction % 1024 == 0)
                    || (p.lahc && consecutive_rejects >= 8))
            {
                consecutive_rejects = 0;
                if self.lns_step_inner(LNS_SUB_STEPS, p, best, target, on_improve) {
                    best_nnz = terms_nnz(best);
                    if self.rank() <= target {
                        return;
                    }
                }
            }
            if self.since_reduction >= p.plateau {
                self.since_reduction = 0;
                consecutive_rejects = 0;
                if self.rank() + 1 > best.len() + p.slack {
                    let b = best.clone();
                    self.load(&b);
                    self.stats.resets += 1;
                    if p.lahc {
                        self.reset_lahc_for_rank();
                    }
                    if p.tabu {
                        self.tabu_push(self.state_hash);
                    }
                } else if self.plus() {
                    self.stats.plus += 1;
                    self.sync_cost_and_hash();
                    if p.lahc {
                        self.bump_lahc_for_rank();
                    }
                    if p.tabu {
                        self.tabu_push(self.state_hash);
                    }
                }
            }
        }
    }

    /// Run `steps` steps (a step = up to `probes` probe attempts ending in a flip, or a miss).
    /// Calls `on_improve(terms)` whenever the walker's rank drops below `best`.
    /// Returns early when `target` is reached.
    pub fn run(
        &mut self,
        steps: u64,
        p: &WalkParams,
        best: &mut Vec<Term>,
        target: usize,
        mut on_improve: impl FnMut(&[Term]),
    ) {
        self.run_inner(steps, p, best, target, &mut on_improve);
    }

    fn run_inner(
        &mut self,
        steps: u64,
        p: &WalkParams,
        best: &mut Vec<Term>,
        target: usize,
        on_improve: &mut dyn FnMut(&[Term]),
    ) {
        if p.lns || p.lahc || p.tabu {
            self.run_guided(steps, p, best, target, on_improve);
            return;
        }
        for _ in 0..steps {
            let mut flipped = false;
            for _ in 0..p.probes {
                if self.probe_flip() {
                    flipped = true;
                    break;
                }
            }
            if flipped {
                self.stats.flips += 1;
                let drops = self.drain_reductions();
                if drops > 0 {
                    self.stats.reductions += drops;
                    self.since_reduction = 0;
                    if self.rank() < best.len() {
                        best.clear();
                        best.extend_from_slice(&self.terms);
                        on_improve(&self.terms);
                        if self.rank() <= target {
                            return;
                        }
                    }
                } else {
                    self.since_reduction += 1;
                }
            } else {
                self.stats.probe_misses += 1;
                self.since_reduction += 1;
            }
            if self.since_reduction >= p.plateau {
                self.since_reduction = 0;
                if self.rank() + 1 > best.len() + p.slack {
                    let b = best.clone();
                    self.load(&b);
                    self.stats.resets += 1;
                } else if self.plus() {
                    self.stats.plus += 1;
                }
            }
        }
    }

    pub fn scheme(&self, fmt: crate::scheme::Format) -> Scheme {
        Scheme { fmt, ring: crate::scheme::Ring::F2, terms: self.terms.clone(), neg: Vec::new(), two: Vec::new() }
    }

    /// Debug check: index consistency + reduced invariant.
    pub fn check_invariants(&self) -> Result<(), String> {
        for d in 0..3 {
            let mut n = 0;
            for sl in self.idx[d].slots.iter().filter(|s| s.head != NIL) {
                let members: Vec<u32> = self.idx[d].iter(sl.head).collect();
                if members.len() != sl.len as usize {
                    return Err(format!("mode {d}: list length {} != {}", members.len(), sl.len));
                }
                if self.idx[d].get(sl.key).map(|s| s.head) != Some(sl.head) {
                    return Err(format!("mode {d}: key unreachable by probing"));
                }
                for &i in &members {
                    if self.terms[i as usize][d] != sl.key {
                        return Err(format!("mode {d}: index entry {i} stale"));
                    }
                }
                n += members.len();
            }
            if n != self.terms.len() {
                return Err(format!("mode {d}: index holds {n} entries, {} terms", self.terms.len()));
            }
        }
        for x in 0..self.terms.len() as u32 {
            if self.terms[x as usize].iter().any(|&f| f == 0) {
                return Err(format!("term {x} has a zero factor"));
            }
            if let Some((u, _)) = self.find_partner(x) {
                return Err(format!("terms {x} and {u} agree in two modes"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheme::Format;

    #[test]
    fn walk_preserves_high_coordinate_bits() {
        let start = Scheme::naive(crate::scheme::Format::parse("ug10").unwrap());
        let mut walker = Walker::new(&start, 261216);
        let mut best = walker.terms.clone();
        walker.run(2000, &WalkParams::default(), &mut best, 0, |_| {});
        assert!(walker.stats.flips > 0);
        Scheme { terms: best, ..start }.verify().unwrap();
    }

    #[test]
    fn walk_preserves_validity() {
        for (m, n, p) in [(2, 2, 2), (3, 3, 3), (2, 3, 4), (4, 4, 4)] {
            let fmt = Format::new(m, n, p).unwrap();
            let start = Scheme::naive(fmt);
            let mut w = Walker::new(&start, 42 + m as u64);
            let params = WalkParams { probes: 8, plateau: 500, slack: 3, ..WalkParams::default() };
            let mut best = start.terms.clone();
            for _ in 0..20 {
                w.run(2_000, &params, &mut best, 0, |_| {});
                w.check_invariants().unwrap();
                w.scheme(fmt).verify().unwrap();
                Scheme { fmt, ring: crate::scheme::Ring::F2, terms: best.clone(), neg: Vec::new(), two: Vec::new() }.verify().unwrap();
            }
        }
    }

    /// Index stays consistent through many plus transitions (large slack, capacity growth) and resets.
    #[test]
    fn index_survives_growth_and_resets() {
        let fmt = Format::new(3, 3, 3).unwrap();
        let start = Scheme::naive(fmt);
        let mut w = Walker::new(&start, 3);
        let mut best = start.terms.clone();
        let params = WalkParams { probes: 2, plateau: 3, slack: 200, ..WalkParams::default() };
        for _ in 0..200 {
            w.run(500, &params, &mut best, 0, |_| {});
            w.check_invariants().unwrap();
            w.scheme(fmt).verify().unwrap();
        }
        assert!(w.stats.plus > 1000);
        let p2 = WalkParams { probes: 8, plateau: 50, slack: 0, ..WalkParams::default() };
        for _ in 0..50 {
            w.run(1000, &p2, &mut best, 0, |_| {});
            w.check_invariants().unwrap();
            w.scheme(fmt).verify().unwrap();
        }
    }

    #[test]
    fn finds_strassen_rank() {
        let fmt = Format::new(2, 2, 2).unwrap();
        let start = Scheme::naive(fmt);
        let mut w = Walker::new(&start, 7);
        let mut best = start.terms.clone();
        w.run(2_000_000, &WalkParams { probes: 8, plateau: 2_000, slack: 2, ..WalkParams::default() }, &mut best, 7, |_| {});
        assert_eq!(best.len(), 7);
        Scheme { fmt, ring: crate::scheme::Ring::F2, terms: best, neg: Vec::new(), two: Vec::new() }.verify().unwrap();
    }

    #[test]
    fn lns_neighborhood_size_respects_agarwal_barrier() {
        for r in 0..9 {
            assert_eq!(lns_neighborhood_size(r), r);
        }
        for r in [9, 10, 23, 27, 36, 37, 48, 53, 102, 125] {
            let k = lns_neighborhood_size(r);
            assert!(k >= 9, "rank {r}: expected k >= 9, got {k}");
            assert!(k * 4 >= r, "rank {r}: expected k >= rank/4, got {k}");
            assert!(k <= r, "rank {r}: expected k <= rank, got {k}");
        }
    }

    #[test]
    fn lns_subset_selection_valid_and_bounded() {
        let fmt = Format::parse("kw5").unwrap();
        let start = Scheme::naive(fmt);
        let mut w = Walker::new(&start, 0xCAFE);
        let r = w.rank();
        let expected_k = lns_neighborhood_size(r);
        assert!(expected_k >= 9 && expected_k * 4 >= r);
        let mut subset = w.select_lns_subset(expected_k);
        assert_eq!(subset.len(), expected_k);
        subset.sort_unstable();
        subset.dedup();
        assert_eq!(subset.len(), expected_k);
        assert!(subset.iter().all(|&i| i < r));

        // Clean fallback on small 2x2x2 rank
        let s2 = Scheme::naive(Format::new(2, 2, 2).unwrap());
        let mut w2 = Walker::new(&s2, 11);
        let k2 = lns_neighborhood_size(w2.rank());
        assert_eq!(k2, w2.rank());
        let sub2 = w2.select_lns_subset(k2);
        assert_eq!(sub2.len(), w2.rank());
    }

    #[test]
    fn lns_lahc_tabu_soundness_and_descent() {
        // 1) Small 2x2x2 fallback reaches Strassen rank 7 with LNS + LAHC + Tabu enabled.
        let fmt2 = Format::new(2, 2, 2).unwrap();
        let start2 = Scheme::naive(fmt2);
        let mut w2 = Walker::new(&start2, 7);
        let mut best2 = start2.terms.clone();
        let p2 = WalkParams { probes: 8, plateau: 2_000, slack: 2, lns: true, lahc: true, tabu: true };
        w2.run(200_000, &p2, &mut best2, 7, |_| {});
        assert_eq!(best2.len(), 7);
        w2.check_invariants().unwrap();
        let s2 = Scheme { fmt: fmt2, ring: crate::scheme::Ring::F2, terms: best2, neg: Vec::new(), two: Vec::new() };
        assert_eq!(s2.residual(), 0);
        s2.verify().unwrap();

        // 2) 3x3x3 naive descends cleanly with mismatches == 0 and exercises LNS, LAHC, Tabu.
        let fmt3 = Format::new(3, 3, 3).unwrap();
        let start3 = Scheme::naive(fmt3);
        let mut w3 = Walker::new(&start3, 42);
        let mut best3 = start3.terms.clone();
        let p3 = WalkParams { probes: 16, plateau: 2_000, slack: 2, lns: true, lahc: true, tabu: true };
        w3.run(200_000, &p3, &mut best3, 23, |_| {});
        assert!(best3.len() <= 23, "expected 3x3x3 descent to <= 23, got {}", best3.len());
        assert!(w3.stats.lns_attempts > 0);
        assert!(w3.stats.lahc_rejects + w3.stats.tabu_rejects > 0);
        w3.check_invariants().unwrap();
        w3.scheme(fmt3).verify().unwrap();
        let s3 = Scheme { fmt: fmt3, ring: crate::scheme::Ring::F2, terms: best3, neg: Vec::new(), two: Vec::new() };
        assert_eq!(s3.residual(), 0);
        s3.verify().unwrap();

        // 3) kw5 naive preserves soundness (mismatches == 0) and descends under LNS + LAHC + Tabu.
        let fmt_kw = Format::parse("kw5").unwrap();
        let start_kw = Scheme::naive(fmt_kw);
        let start_rank = start_kw.rank();
        let mut w_kw = Walker::new(&start_kw, 123);
        let mut best_kw = start_kw.terms.clone();
        let p_kw = WalkParams { probes: 16, plateau: 1_000, slack: 2, lns: true, lahc: true, tabu: true };
        w_kw.run(12_000, &p_kw, &mut best_kw, 0, |_| {});
        assert!(best_kw.len() < start_rank, "expected kw5 descent below {start_rank}, got {}", best_kw.len());
        assert!(w_kw.stats.lns_attempts > 0);
        w_kw.check_invariants().unwrap();
        w_kw.scheme(fmt_kw).verify().unwrap();
        let s_kw = Scheme { fmt: fmt_kw, ring: crate::scheme::Ring::F2, terms: best_kw, neg: Vec::new(), two: Vec::new() };
        assert_eq!(s_kw.residual(), 0);
        s_kw.verify().unwrap();
    }
}
