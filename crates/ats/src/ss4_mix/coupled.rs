//! Two independent input factors, one shared trace-one term. For each
//! translated term (a,b,c), the correction is delta tensor b tensor c
//! (or its transpose). The two corrections add on the shared index.
use super::*;

#[derive(Debug, Serialize)]
pub(super) struct SecondSlice {
    delta: u128,
    indices: [usize; 2],
    basis: Vec<u128>,
}

struct Slice {
    delta: u128,
    pair: [usize; 2],
    columns: [u128; 16],
    span: Vec<u128>,
}

impl Slice {
    fn new(ts: &[Term], d: usize, delta: u128, pair: [usize; 2]) -> Self {
        let mut columns = [0; 16];
        for (i, t) in ts.iter().enumerate() {
            if t[d] == delta || pair.contains(&i) {
                for (p, col) in columns.iter_mut().enumerate() {
                    if (t[2] >> p) & 1 != 0 {
                        *col ^= t[1 - d];
                    }
                }
            }
        }
        let mut span = vec![0];
        for &v in &columns {
            extend(&mut span, v);
        }
        Self {
            delta,
            pair,
            columns,
            span,
        }
    }

    fn put(&self, out: &mut Vec<Term>, d: usize, rng: &mut impl Rng) -> Vec<u128> {
        let mut vectors = self.span.clone();
        vectors.shuffle(rng);
        let mut basis = Vec::new();
        let mut table = vec![0];
        for v in vectors {
            if !table.contains(&v) {
                extend(&mut table, v);
                basis.push(v);
            }
        }
        let mut outputs = vec![0; basis.len()];
        for (p, v) in self.columns.iter().enumerate() {
            let mask = table.iter().position(|u| u == v).unwrap();
            for (i, c) in outputs.iter_mut().enumerate() {
                *c |= (((mask >> i) & 1) as u128) << p;
            }
        }
        for (&v, c) in basis.iter().zip(outputs) {
            let mut t = [self.delta, self.delta, c];
            t[1 - d] = v;
            out.push(t);
        }
        basis
    }
}

pub(super) fn propose(
    s: &Scheme,
    d: usize,
    pivot: u128,
    ones: &[usize],
    rng: &mut impl Rng,
) -> Result<Option<(Scheme, Shift)>> {
    let ts = &s.terms;
    let isolated = isolated_indices(ts);
    let mut repeated: Vec<_> = ts
        .iter()
        .enumerate()
        .filter(|(i, _)| !isolated.contains(i))
        .map(|(_, t)| t[d])
        .collect();
    repeated.sort_unstable();
    repeated.dedup();
    let count = |v| ts.iter().filter(|t| t[d] == v).count();
    if repeated.len() != 3
        || repeated.iter().fold(0, |acc, &x| acc ^ x) != 0
        || count(pivot) != 3
        || repeated.iter().any(|&v| v != pivot && count(v) != 2)
    {
        return Ok(None);
    }
    let mut slices = Vec::new();
    for delta in repeated {
        for (n, &i) in ones.iter().enumerate() {
            for &j in &ones[..n] {
                let slice = Slice::new(ts, d, delta, [j, i]);
                if matches!(slice.span.len(), 8 | 16) {
                    slices.push(slice);
                }
            }
        }
    }
    let mut choices = Vec::new();
    for a in slices.iter().filter(|x| x.delta == pivot) {
        for b in slices.iter().filter(|x| x.delta != pivot) {
            // Replace the pivot triple and one pair by 3+4 terms. Exactly
            // three distinct trace-one terms change, one by both offsets.
            if a.span.len() * b.span.len() == 128
                && a.pair.iter().filter(|i| b.pair.contains(i)).count() == 1
                && a.span
                    .iter()
                    .chain(&b.span)
                    .any(|&v| matches!(ORBIT_LUT[v as usize], 3 | 6))
            {
                choices.push((a, b));
            }
        }
    }
    choices.shuffle(rng);
    for (a, b) in choices {
        let mut out = s.clone();
        out.terms.clear();
        let mut expected = Vec::new();
        for (i, &t) in ts.iter().enumerate() {
            if t[d] == a.delta || t[d] == b.delta {
                continue;
            }
            let mut next = t;
            for slice in [a, b] {
                if slice.pair.contains(&i) {
                    next[d] ^= slice.delta;
                }
            }
            if isolated.contains(&i) {
                expected.push(next);
            }
            out.terms.push(next);
        }
        if expected
            .iter()
            .enumerate()
            .any(|(i, t)| t[d] == 0 || expected[..i].iter().any(|u| u[d] == t[d]))
        {
            continue;
        }
        for _ in 0..32 {
            out.terms.truncate(28);
            let basis = a.put(&mut out.terms, d, rng);
            let other = b.put(&mut out.terms, d, rng);
            if !elliptic(&out.terms)
                || !settled(&out.terms)
                || super::isolated(&out) != expected
                || short_exit(&out.terms)
            {
                continue;
            }
            ensure!(
                out.rank() == 35 && expected.len() == 26,
                "invalid coupled shift"
            );
            verify(&out)?;
            return Ok(Some((
                out,
                Shift {
                    axis: d,
                    delta: a.delta,
                    indices: a.pair.to_vec(),
                    basis,
                    second: Some(SecondSlice {
                        delta: b.delta,
                        indices: b.pair,
                        basis: other,
                    }),
                },
            )));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ss4_discovery::classify;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    #[ignore = "requires an archived SS4_REPLAY_INPUTS file"]
    fn replay_coupled_inputs() -> Result<()> {
        let file = std::env::var("SS4_REPLAY_INPUTS")?;
        let mut rng = StdRng::seed_from_u64(20261230);
        let mut count = 0;
        let mut emitted = 0;
        for line in std::fs::read_to_string(file)?.lines() {
            let row: serde_json::Value = serde_json::from_str(line)?;
            let s = Scheme::parse(row["scheme"].as_str().unwrap()).map_err(anyhow::Error::msg)?;
            let cert = classify(&s)?.1.unwrap();
            count += 1;
            if let Some((cand, recipe)) = shift_core(&s, cert, ShiftMode::Coupled, &mut rng)? {
                emitted += 1;
                println!(
                    "{}",
                    serde_json::json!({"source":count, "length":cand.rank(),
                    "scheme":cand.to_text("coupled","CPU proposal"),"mix":{"shift":recipe}})
                );
            }
        }
        eprintln!("Coupled proposals {emitted}/{count}");
        ensure!(emitted > 0, "no coupled proposals");
        Ok(())
    }
}
