#![allow(dead_code)]
// The pinned v9 reference, permutation action and capacity tests are shared.
include!("ss4_residual_v9.rs");

use serde::{Deserialize, Serialize};
use std::time::Instant;

pub fn verify(ts: &[[u32; 3]]) {
    let mut t = [0; 16];
    for &[a, b, c] in ts {
        assert!(a < 1024 && b < 1024 && c < 65536);
        xor_term(&mut t, a as u16, b as u16, c as u16);
    }
    assert_eq!(t, product());
}
pub fn reference() -> (Vec<[u32; 3]>, Vec<[u32; 3]>) {
    CANON_C32_TERMS
        .into_iter()
        .map(|(a, b, c)| [a as u32, b as u32, c as u32])
        .partition(|x| x[2] & 0x8421 != 0)
}
pub fn reps(shape: &[usize]) -> Vec<(String, usize)> {
    patterns(&inputs().0, shape)
        .into_iter()
        .map(|(ids, n)| (code8(&ids), n))
        .collect()
}
pub fn positive_controls() {
    controls9()
}
pub struct Graphs {
    root: Option<crate::reduction::Root>,
    shifts: Vec<Shift>,
    gs: Live9,
    extra: Vec<u8>,
    r: [usize; 8],
    filters: Filters8,
    frames: Vec<Vec<usize>>,
}
impl Graphs {
    pub fn build(code: &str) -> Self {
        let ids = crate::indices(code);
        let sl = as_shift(&ids, 2);
        let (_, _, mut gs) = projected9(&sl, 2, 12000);
        let extra = extra9(2, &sl, &gs);
        exchange9(2, &sl, &mut gs, &extra, 50000);
        assert_eq!(gs.len(), 4096);
        Self {
            root: crate::reduction::discover_root(&crate::tree::Problem::new(code), gs.len()),
            shifts: sl.clone(),
            r: diag9(&sl, 2),
            filters: filters9(&sl, 2),
            frames: frames9(2),
            gs,
            extra,
        }
    }
}
#[derive(Serialize, Deserialize, Clone, Default, Debug, PartialEq, Eq)]
pub struct Cursor {
    #[serde(default)]
    pub screen: Option<crate::reduction::Screen>,
    pub p: usize,
    frame: usize,
    next: Vec<usize>,
    check: bool,
    fuel: usize,
    pub edges: u64,
    pub models: u64,
    pub dead: u64,
    pub candidate: bool,
}
impl Cursor {
    pub fn new(p: usize) -> Self {
        Self {
            p,
            next: vec![0],
            fuel: 50000,
            ..Default::default()
        }
    }
    pub fn closed(&self) -> bool {
        self.frame == 3
    }
    // Each parent stores the next index, so the chosen edge is next-1.
    // Repeated factors are allowed. Distinct frames may rediscover a model.
    pub fn advance(&mut self, g: &Graphs, until: Instant, mut steps: usize) {
        if self.screen.as_ref().is_none_or(|s| s.parent_bound == 0) && !self.closed() {
            if let Some((t, cap)) = match_projection(&g.shifts, g.root.as_ref(), self.p) {
                let result = crate::reduction::screen(&t, cap);
                if result.excluded() {
                    self.frame = 3;
                }
                self.screen = Some(result);
            }
        }
        let test = Pivot9 {
            n: 2,
            r: g.r,
            gs: &g.gs,
            extra: &g.extra,
        };
        let p = self.p;
        let mut ps = Vec::new();
        while !self.closed() && !self.candidate && steps > 0 && Instant::now() < until {
            let frame = &g.frames[self.frame];
            let mut opts = vec![];
            let mut terms = vec![];
            for s in 1..4 {
                let hs: Vec<_> = frame.iter().copied().filter(|&h| dot9(h, s)).collect();
                let x = image9(p, s, 2);
                if hs.len() == 1 {
                    terms.push((s, x))
                }
                for d in 0..64 {
                    let ok = if d == 0 {
                        g.extra[p] > 0
                    } else {
                        g.gs[&p].cap[d] > 0
                            && hs.iter().all(|&h| {
                                let q = p ^ add9(h, d, 2);
                                q >= p && g.gs.get(&q).is_some_and(|v| v.cap[d] > 0)
                            })
                    };
                    if ok {
                        opts.push((s, x ^ d))
                    }
                }
            }
            for &idx in &self.next[..self.next.len() - 1] {
                terms.push(opts[idx - 1])
            }
            while steps > 0 && Instant::now() < until {
                steps -= 1;
                if self.check {
                    if terms.len() >= g.r[0]
                        && (1..4)
                            .all(|h| terms.iter().filter(|&&(s, _)| dot9(h, s)).count() >= g.r[h])
                    {
                        let verdict = rest9(&g.gs, 2, &terms).map_or(0, |graph| {
                            support9(2, &terms, &graph, &g.filters, self.fuel).0
                        });
                        if verdict == 1 {
                            // Retain a large common-support subtree and let SAT cover it.
                            if self.fuel >= 3_200_000 {
                                self.candidate = true;
                            } else {
                                self.fuel *= 2
                            }
                            return;
                        }
                        self.models += 1;
                        if verdict == 2 {
                            self.candidate = true;
                            return;
                        }
                        self.fuel = 50000;
                    }
                    self.check = false;
                }
                let i = *self.next.last().unwrap();
                if terms.len() == 22 || i == opts.len() {
                    self.next.pop();
                    if self.next.is_empty() {
                        self.frame += 1;
                        self.next.push(0);
                        break;
                    }
                    terms.pop();
                    continue;
                }
                *self.next.last_mut().unwrap() += 1;
                self.edges += 1;
                terms.push(opts[i]);
                forced9(2, &terms, &mut ps);
                if ps[0] == p && ps.iter().all(|&q| test.fits(&terms, q)) {
                    self.next.push(i);
                    self.check = true;
                } else {
                    terms.pop();
                    self.dead += 1
                }
            }
        }
    }
}

// Never interpret generic indices as archived pivot IDs without coefficient equality.
fn match_projection(
    sl: &[Shift],
    root: Option<&crate::reduction::Root>,
    idx: usize,
) -> Option<(nodus::tensor_f2::TensorF2, usize)> {
    let r = root?;
    if r.plan.axes() != [0, 1, 2] || r.plan.branches() != 4096 || r.plan.directions().len() != 2 {
        return None;
    }
    let t = r.plan.child(idx);
    if t.dims != [6, 10, 16] {
        return None;
    }
    let exact = point(sl, 2, idx);
    for (i, &v) in t.bits.iter().enumerate() {
        let want = exact
            .iter()
            .enumerate()
            .fold(0u32, |w, (j, x)| w | (((x >> i & 1) as u32) << j));
        if v != want {
            return None;
        }
    }
    Some((t, r.target))
}

#[cfg(test)]
#[test]
fn discovery_matches_anchor_tensor() {
    use nodus::tensor_f2::reduce;
    for code in ["0123456", "0123457", "0123467"] {
        let p = crate::tree::Problem::new(code);
        let r = crate::reduction::discover_root(&p, 4096).unwrap();
        println!(
            "{code} {:?} {:?} {}",
            r.plan.axes(),
            r.plan.directions(),
            r.plan.branches()
        );
        let sl = as_shift(&crate::indices(code), 2);
        assert_eq!(r.plan.directions(), [1, 16]);
        let d = reduce::selected(&p.t);
        println!("SAT cuts {d:?}");
        assert!(d.contains(&(1, 1023, if code == "0123456" { 1 } else { 2 })));
        for i in 0..4096 {
            let (t, cap) = match_projection(&sl, Some(&r), i).unwrap();
            assert_eq!(cap, 20);
            if i % 1021 == 0 {
                let s = crate::reduction::screen(&t, cap);
                println!("{i} {s:?}");
                assert!(s.masks.len() >= 2 && s.span == 14 && s.goal <= 18)
            }
        }
    }
}

#[cfg(test)]
#[test]
fn full_plane_koszul_controls() {
    use nodus::tensor_f2::{centroid, koszul, reduce};
    for code in ["0123456", "0123457", "0123467"] {
        let p = crate::tree::Problem::new(code);
        let r = crate::reduction::discover_root(&p, 4096).unwrap();
        let input = r.plan.child(1021);
        let parent = centroid::prepare(&input, r.target, 256);
        let compact = parent.remaining.unwrap();
        let plan = reduce::discover(
            &compact.tensor,
            r.target,
            &[],
            reduce::Budget {
                max_cuts: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(plan.branches(), 256);
        let mut counts = std::collections::BTreeMap::new();
        let mut excluded = 0;
        for i in 0..plan.branches() {
            let t = plan.child(i);
            let goal = plan.target(r.target).unwrap();
            assert_eq!(goal, 18);
            let report = koszul::filter(&t, goal, 256);
            if report.bound > goal {
                excluded += 1
            }
            let small = report
                .tested
                .iter()
                .find(|q| q.rows == 60 && q.cols == 56 && q.divisor == 3);
            *counts.entry(small.map(|q| q.rank)).or_insert(0usize) += 1;
        }
        println!("Koszul {code} at pivot 1021, excluded={excluded}, ranks={counts:?}");
    }
}

pub fn replay(
    o: &str,
    root: &crate::reduction::Root,
    i: usize,
) -> (nodus::tensor_f2::TensorF2, usize) {
    match_projection(&as_shift(&crate::indices(o), 2), Some(root), i).unwrap()
}
