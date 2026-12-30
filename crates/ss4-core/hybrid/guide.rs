use super::*;
use fmm::scheme::{Format, Ring, Scheme};
use std::collections::BTreeSet;

#[derive(Clone)]
pub struct Guide {
    pub code: String,
    pub prefix: Cell,
    pub pivots: Vec<usize>,
    pub revision: u64,
}
pub fn snapshot(st: &Study) -> Vec<Guide> {
    st.cases
        .iter()
        .filter(|x| x.open())
        .map(|x| {
            let pivots = x
                .pivot
                .iter()
                .cycle()
                .skip(x.head)
                .take(x.pivot.len())
                .filter(|p| !p.closed())
                .take(64)
                .map(|p| p.p)
                .collect();
            Guide {
                code: x.code.clone(),
                prefix: x.cells.last().unwrap().clone(),
                pivots,
                revision: st.seq,
            }
        })
        .collect()
}
fn draw(s: &mut u64, n: usize) -> usize {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    ((*s as u128 * n as u128) >> 64) as usize
}
// Replace two terms by four with the same sum and two copies of v in mode A.
fn bridge(x: &mut Vec<Triple>, v: u32, seed: &mut u64) -> bool {
    let i = draw(seed, x.len());
    let j = (i + 1 + draw(seed, x.len() - 1)) % x.len();
    let [a, b, c] = x[i];
    let [d, e, f] = x[j];
    if v == 0 || a == v || d == v || b == e || c == f {
        return false;
    }
    x[i][0] ^= v;
    x[j][0] ^= v;
    x.push([v, b ^ e, c]);
    x.push([v, e, c ^ f]);
    true
}
// Minimum A-prefix mismatch with a subsequence of sorted factors.
// Only guidance: surplus terms may be skipped. No rejection of SAT cells.
fn distance(x: &[Triple], order: &[usize], prefix: &[Vec<bool>]) -> usize {
    let mut keys: Vec<_> = x
        .iter()
        .map(|t| {
            order
                .iter()
                .enumerate()
                .fold(0u32, |w, (i, &j)| w | (((t[0] >> j) & 1) << (31 - i)))
        })
        .collect();
    keys.sort_unstable();
    let mut dp = vec![9999; prefix.len() + 1];
    dp[0] = 0;
    for k in keys {
        for i in (0..prefix.len()).rev() {
            let cost = prefix[i]
                .iter()
                .take(order.len())
                .enumerate()
                .filter(|&(j, &b)| ((k >> (31 - j)) & 1) != b as u32)
                .count();
            dp[i + 1] = dp[i + 1].min(dp[i] + cost)
        }
    }
    dp[prefix.len()]
}
pub fn starts(
    p: &Problem,
    guide: &Guide,
    mut seed: u64,
    seen: &mut BTreeSet<Vec<Triple>>,
) -> (Vec<Scheme>, Value) {
    let prefix = p.prefixes(&guide.prefix);
    let axes: Vec<usize> = [0, 4, 7, 9, 1, 2, 3, 5, 6, 8]
        .into_iter()
        .filter(|j| p.start.iter().any(|x| x[0] & (1 << j) != 0))
        .collect();
    let mut starts = vec![];
    let mut labels = vec![];
    let mut scores = vec![];
    let mut used = vec![];
    for group in 0..3 {
        let mut pool = vec![];
        let mut unique = BTreeSet::new();
        let want = [16, 8, 8][group];
        for _ in 0..3000 {
            let mut x = p.start.clone();
            let mut pivot = None;
            if group == 1 && !guide.pivots.is_empty() {
                let v = guide.pivots[draw(&mut seed, guide.pivots.len())];
                assert_eq!(axes.len(), 8);
                let offset = |d: usize| {
                    axes[2..]
                        .iter()
                        .enumerate()
                        .fold(0u32, |w, (i, &j)| w | ((((d >> i) & 1) as u32) << j))
                };
                let a = (1 << axes[0]) | offset(v >> 6);
                let b = (1 << axes[1]) | offset(v & 63);
                if !bridge(&mut x, a, &mut seed)
                    || !bridge(&mut x, b, &mut seed)
                    || !x.iter().any(|t| t[0] == a)
                {
                    continue;
                }
                pivot = Some(v)
            } else {
                let bits = &prefix[draw(&mut seed, prefix.len())];
                let mut a = 0;
                for (i, &j) in axes.iter().enumerate() {
                    let bit = if group == 0 && i < bits.len() {
                        bits[i] as u32
                    } else {
                        draw(&mut seed, 2) as u32
                    };
                    a |= bit << j;
                }
                if !bridge(&mut x, a, &mut seed) {
                    continue;
                }
            }
            x.sort_unstable();
            if seen.contains(&x) || !unique.insert(x.clone()) {
                continue;
            }
            // GpuSearch reduces inputs before upload. Require that the constructed factors survive.
            let terms: Vec<_> = x.iter().map(|z| z.map(u128::from)).collect();
            if fmm::walk::Walker::from_terms(&terms, 0).rank() != x.len() {
                continue;
            }
            pool.push((distance(&x, &axes, &prefix), x, pivot));
            if pool.len() >= if group == 0 { 128 } else { want } {
                break;
            }
        }
        pool.sort_by_key(|v| v.0);
        for (score, x, q) in pool.into_iter().take(want) {
            assert!(seen.insert(x.clone()));
            let mut full = p.fixed.clone();
            full.extend_from_slice(&x);
            prior::verify(&full);
            if let Some(q) = q {
                used.push(q)
            }
            labels.push(if q.is_some() {
                "pivot"
            } else if group == 0 {
                "sat"
            } else {
                "free"
            });
            scores.push(score);
            starts.push(Scheme {
                fmt: Format::parse("ss4").unwrap(),
                ring: Ring::F2,
                terms: x.iter().map(|z| z.map(u128::from)).collect(),
                neg: vec![],
                two: vec![],
            });
        }
    }
    assert!(!starts.is_empty());
    let metadata = json!({"orbit":guide.code,"revision":guide.revision,"prefix":guide.prefix.path,"pivots":used,"distance":scores,"groups":labels,
   "starts":starts.iter().map(|s|&s.terms).collect::<Vec<_>>()});
    (starts, metadata)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changing_guidance_changes_valid_starts() {
        let mut s = Study::default();
        s.level(7);
        let a = snapshot(&s).remove(0);
        let t = Problem::new(&a.code);
        let mut b = a.clone();
        b.prefix = s.cases[0].cells[0].clone();
        let mut c = a.clone();
        c.pivots = (0..64).collect();
        let mut seen = BTreeSet::new();
        let (_, a1) = starts(&t, &a, 141, &mut seen);
        let (_, b1) = starts(&t, &b, 141, &mut BTreeSet::new());
        let (_, c1) = starts(&t, &c, 141, &mut BTreeSet::new());
        assert_ne!(a1["starts"][0], b1["starts"][0]);
        assert_ne!(a1["starts"][16], c1["starts"][16]);
        let (next, _) = starts(&t, &a, 141, &mut seen);
        assert_eq!(next.len(), 32);
        assert_eq!(seen.len(), 64);
    }
}
