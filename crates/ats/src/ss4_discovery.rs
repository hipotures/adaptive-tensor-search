//! Verified SS4/F2 structure detection. Only the cheap pass runs during a GPU trial.
//! Unresolved means no certificate was found by this pass, never a new family.
use crate::ss4_policy::{R32Class, Ss4C32Classifier, extract_ss4_features, verify_ss4};
use anyhow::{Context, Result, ensure};
use fmm::scheme::{Scheme, Term};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashSet, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

pub fn verify(s: &Scheme) -> Result<()> {
    ensure!(
        verify_ss4(s) && s.terms.iter().all(|t| !t.contains(&0)),
        "invalid SS4/F2 tensor or zero term"
    );
    s.verify().map_err(anyhow::Error::msg)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct HostFlow {
    pub initial34: u64,
    pub cloned34: u64,
    pub restarted34: u64,
    pub interrupted34: u64,
    pub interrupted_bridge: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Discovery {
    pub host: [HostFlow; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing: Option<crate::ss4_route::Stats>,
    pub examined33: u64,
    pub classes33: u64,
    pub closed33: u64,
    #[serde(skip)]
    keys33: HashSet<Vec<u64>>,
    pub captured: u64,
    pub dropped: [u64; 5],
    pub dropped_by_stream: [[u64; 5]; 3],
    pub elliptic33: u64,
    pub pivot33: u64,
    pub unresolved33: u64,
    pub sampled_c32: u64,
    pub target: u64,
    pub outside_c32: u64,
    pub stream_rows: Vec<Value>,
    pub host_restarts: u64,
    pub clones: u64,
}

impl Discovery {
    // Limit deep analysis on the timed path. The full log remains replayable.
    pub fn probe33(&mut self, s: &Scheme) -> Result<Value> {
        if self.examined33 >= 8 {
            return Ok(Value::Null);
        }
        self.examined33 += 1;
        let key = Ss4C32Classifier::global().canonical_key(s);
        if !self.keys33.insert(key.clone()) {
            return Ok(json!({"gl_tau_key":key,"repeat":true}));
        }
        self.classes33 += 1;
        let graph = component(s, 64)?;
        if graph["complete"] == true {
            self.closed33 += 1;
        }
        Ok(json!({"gl_tau_key":key,"component":graph}))
    }
}

fn c32(s: &Scheme) -> bool {
    s.terms.len() == 32
        && matches!(
            Ss4C32Classifier::global().classify_r32(s),
            R32Class::C32BDup | R32Class::C32ADupTau
        )
}

/// If three terms share a factor, and their outputs sum to zero, absorb
/// the third into the first two. Try every choice of absorbed term.
fn pivot(s: &Scheme) -> Result<Option<(Scheme, [usize; 4])>> {
    if s.terms.len() != 33 {
        return Ok(None);
    }
    for d in 0..2 {
        for (i, a) in s.terms.iter().enumerate() {
            for (j, b) in s.terms[..i].iter().enumerate() {
                if a[d] != b[d] {
                    continue;
                }
                for (k, c) in s.terms.iter().enumerate() {
                    if k == i || k == j || a[d] != c[d] || a[2] ^ b[2] != c[2] {
                        continue;
                    }
                    let mut r = s.clone();
                    for l in [i, j] {
                        r.terms[l][1 - d] ^= c[1 - d];
                    }
                    r.terms.remove(k);
                    if r.terms.iter().all(|t| !t.contains(&0)) && c32(&r) {
                        verify(&r)?;
                        return Ok(Some((r, [d, i, j, k])));
                    }
                }
            }
        }
    }
    Ok(None)
}

pub fn classify(s: &Scheme) -> Result<(&'static str, Option<[usize; 4]>)> {
    verify(s)?;
    Ok(match s.terms.len() {
        0..=31 => ("target", None),
        32 if c32(s) => ("c32", None),
        32 => ("outside_c32", None),
        33 => match pivot(s)? {
            Some((_, certificate)) => ("pivot_to_c32", Some(certificate)),
            None => ("unresolved", None),
        },
        _ => ("unresolved", None),
    })
}

fn basis(terms: &[Term], d: usize) -> Vec<u128> {
    let mut basis = [0u128; 16];
    for t in terms {
        let mut v = t[d];
        while v != 0 {
            let i = v.trailing_zeros() as usize;
            if basis[i] == 0 {
                basis[i] = v;
                break;
            }
            v ^= basis[i];
        }
    }
    basis.into_iter().filter(|v| *v != 0).collect()
}

/// Exact local reduction for a slice with one common factor. Each dependent
/// column Y_j is expressed in previous pivot columns. Distribute Z_j over
/// those columns by XOR, then remove the dependent summand.
pub(crate) fn reduce_slice(terms: &[Term]) -> Option<Vec<Term>> {
    for d in 0..3 {
        for i in 0..terms.len() {
            if terms[..i].iter().any(|t| t[d] == terms[i][d]) {
                continue;
            }
            let indices: Vec<_> = (i..terms.len())
                .filter(|&j| terms[j][d] == terms[i][d])
                .collect();
            if indices.len() < 3 {
                continue;
            }
            for p in [(d + 1) % 3, (d + 2) % 3] {
                let mut pivots = [(0u128, 0u32); 16];
                for (n, &j) in indices.iter().enumerate() {
                    // Input/output modes have at most 16 bits, so a dependence
                    // must appear among the first 17 columns.
                    let mut coeff = 1u32 << n;
                    let mut y = terms[j][p];
                    while y != 0 {
                        let k = y.trailing_zeros() as usize;
                        let (b, c) = pivots[k];
                        if b == 0 {
                            pivots[k] = (y, coeff);
                            break;
                        }
                        y ^= b;
                        coeff ^= c;
                    }
                    if y == 0 {
                        let mut reduced = terms.to_vec();
                        let q = 3 - d - p;
                        for (l, &idx) in indices[..n].iter().enumerate() {
                            if coeff & (1 << l) != 0 {
                                reduced[idx][q] ^= terms[j][q]
                            }
                        }
                        reduced.swap_remove(j);
                        settle(&mut reduced);
                        return Some(reduced);
                    }
                }
            }
        }
    }
    None
}

// Track all reversible rank-preserving neighbors. A lower-length result is a
// witness, not a claim about all orders of simultaneous merges.
fn settle(terms: &mut Vec<Term>) {
    loop {
        terms.retain(|t| !t.contains(&0));
        let pair = (0..terms.len()).find_map(|i| {
            (0..i)
                .find(|&j| (0..3).filter(|&d| terms[i][d] == terms[j][d]).count() >= 2)
                .map(|j| (i, j))
        });
        let Some((i, j)) = pair else { break };
        let d = (0..3).find(|&d| terms[i][d] != terms[j][d]).unwrap_or(0);
        terms[j][d] ^= terms[i][d];
        terms.swap_remove(i);
    }
    terms.sort_unstable();
}
fn component(s: &Scheme, limit: usize) -> Result<Value> {
    let mut root = s.terms.clone();
    settle(&mut root);
    if root.len() < s.terms.len() {
        let mut reduced = s.clone();
        reduced.terms = root;
        verify(&reduced)?;
        return Ok(json!({"direct_reduction":reduced.to_text("merged","SS4/F2 merge")}));
    }
    let mut seen = HashSet::from([root.clone()]);
    let mut queue = VecDeque::from([root.clone()]);
    let mut arcs = 0usize;
    let mut exits = BTreeSet::new();
    let mut reducing_moves = 0u64;
    let mut slice_exits = BTreeSet::new();
    let mut complete = true;
    'walk: while let Some(t) = queue.pop_front() {
        if let Some(exit) = reduce_slice(&t) {
            slice_exits.insert(exit);
        }
        let mut neighbors = BTreeSet::new();
        for i in 0..t.len() {
            for j in 0..i {
                for d in 0..3 {
                    if t[i][d] != t[j][d] {
                        continue;
                    }
                    for p in [(d + 1) % 3, (d + 2) % 3] {
                        let q = 3 - p - d;
                        let mut z = t.clone();
                        z[i][p] ^= t[j][p];
                        z[j][q] ^= t[i][q];
                        settle(&mut z);
                        if z.len() < t.len() {
                            reducing_moves += 1;
                            exits.insert(z);
                        } else {
                            neighbors.insert(z);
                        }
                    }
                }
            }
        }
        arcs += neighbors.len();
        for z in neighbors {
            if seen.contains(&z) {
                continue;
            }
            if seen.len() >= limit {
                complete = false;
                break 'walk;
            }
            seen.insert(z.clone());
            queue.push_back(z);
        }
    }
    let moving: Vec<_> = root
        .iter()
        .filter(|term| seen.iter().any(|v| v.binary_search(term).is_err()))
        .copied()
        .collect();
    let mut returns = 0;
    let mut witness = None;
    for z in &exits {
        let mut r = s.clone();
        r.terms = z.clone();
        verify(&r)?;
        if c32(&r) {
            returns += 1;
        } else if witness.is_none() {
            witness = Some(r.to_text("exit", "SS4/F2 verified reduction"))
        }
    }
    let mut slice_returns = 0;
    let mut slice_example = None;
    for z in &slice_exits {
        let mut r = s.clone();
        r.terms = z.clone();
        verify(&r)?;
        if c32(&r) {
            slice_returns += 1
        } else if slice_example.is_none() {
            slice_example = Some(r.to_text("slice", "SS4/F2 verified slice reduction"));
        }
    }
    let axes = [basis(&moving, 0), basis(&moving, 1), basis(&moving, 2)];
    let frozen: Vec<_> = root
        .iter()
        .filter(|term| !moving.contains(term))
        .copied()
        .collect();
    Ok(
        json!({"states":seen.len(),"complete":complete,"edges":complete.then_some(arcs/2),
        "frozen_terms":complete.then_some(root.len()-moving.len()),"observed_moving_terms":moving,
        "frozen":complete.then_some(frozen),"moving_basis":axes,
        "moving_dimensions":axes.each_ref().map(Vec::len),
        "reducing_moves":reducing_moves,"slice_exits":slice_exits.len(),"slice_c32":slice_returns,
        "other_slice_example":slice_example,
        "distinct_exits":exits.len(),"c32_exits":returns,"other_exit_example":witness}),
    )
}

fn describe(s: &Scheme, limit: usize) -> Result<Value> {
    let (class, certificate) = classify(s)?;
    let f = extract_ss4_features(s);
    // Canonical key includes all GL(4,2) transforms and tau, but not flips.
    let key = Ss4C32Classifier::global().canonical_key(s);
    let mut row = json!({"length":s.rank(),"elliptic":f.elliptic_o36,"class":class,
        "pivot_mode_i_j_k":certificate,"gl_tau_key":key,"a_orbits":f.a_orbs,"b_orbits":f.b_orbs});
    if limit > 0 {
        row["component"] = component(s, limit)?;
    }
    Ok(row)
}

pub fn analyze(
    files: Vec<PathBuf>,
    limit: usize,
    max_inputs: usize,
    only_length: Option<usize>,
    cases: Option<PathBuf>,
) -> Result<()> {
    use std::collections::HashMap;
    ensure!(limit <= 200_000, "component limit exceeds 200000");
    ensure!(max_inputs > 0, "max-inputs must be positive");
    if let Some(path) = &cases {
        std::fs::create_dir(path).context("cases must be a new directory")?;
    }
    let mut seen: HashMap<Vec<Term>, (usize, Value)> = HashMap::new();
    let mut classes: HashMap<Vec<u64>, usize> = HashMap::new();
    let mut processed = 0;
    let mut report = |s: Scheme, file: &PathBuf, event: &Value| -> Result<bool> {
        if only_length.is_some_and(|k| s.rank() != k) {
            return Ok(false);
        }
        verify(&s)?;
        let mut sorted = s.terms.clone();
        sorted.sort_unstable();
        let (first, analysis) = if let Some((id, cached)) = seen.get(&sorted) {
            // Slot order is part of the certificate, even for an equivalent state.
            let mut v = cached.clone();
            v["pivot_mode_i_j_k"] = json!(classify(&s)?.1);
            (*id, v)
        } else {
            let v = describe(&s, limit)?;
            let id = processed + 1;
            seen.insert(sorted, (id, v.clone()));
            (id, v)
        };
        let key: Vec<u64> = serde_json::from_value(analysis["gl_tau_key"].clone())?;
        let n = classes.len() + 1;
        let class_id = *classes.entry(key).or_insert(n);
        processed += 1;
        let row = json!({"file":file,"walk":event["walk"],"step":event["step"],"stream":event["stream"],
            "generation":event["generation"],"episode":event["episode"],"index":processed,
            "first_identical":first,"gl_tau_class":class_id,"analysis":analysis});
        if let Some(dir) = &cases {
            if processed == first {
                let base = format!("case-{first:06}");
                std::fs::write(
                    dir.join(format!("{base}.scheme.txt")),
                    s.to_text("case", "SS4/F2 replay case"),
                )?;
                std::fs::write(
                    dir.join(format!("{base}.json")),
                    serde_json::to_vec_pretty(&row)?,
                )?;
                for field in [
                    "direct_reduction",
                    "other_exit_example",
                    "other_slice_example",
                ] {
                    if let Some(txt) = analysis["component"][field].as_str() {
                        std::fs::write(dir.join(format!("{base}-{field}.scheme.txt")), txt)?;
                    }
                }
            }
        }
        println!("{row}");
        Ok(processed >= max_inputs)
    };
    'input: for file in files {
        if file.extension().is_some_and(|x| x == "jsonl") {
            for line in BufReader::new(std::fs::File::open(&file)?).lines() {
                let event: Value = serde_json::from_str(&line?)?;
                let s = Scheme::parse(event["scheme"].as_str().context("missing scheme")?)
                    .map_err(anyhow::Error::msg)?;
                if report(s, &file, &event)? {
                    break 'input;
                }
            }
        } else {
            let s = Scheme::parse(&std::fs::read_to_string(&file)?).map_err(anyhow::Error::msg)?;
            if report(s, &file, &Value::Null)? {
                break;
            }
        }
    }
    eprintln!(
        "Verified {processed} inputs, {} distinct term multisets, {} GL/tau classes",
        seen.len(),
        classes.len()
    );
    Ok(())
}

/// Exact preimages of the two audited moves, with the original slot order.
#[cfg(test)]
pub fn guard_inputs() -> [Scheme; 2] {
    let c = Scheme::parse(include_str!("../tests/data/ss4-guard-32.scheme.txt")).unwrap();
    let mut a = c.clone();
    let v = 0x13;
    let [_, b, x] = c.terms[0];
    let [_, e, y] = c.terms[1];
    a.terms[0][0] ^= v;
    a.terms[1][0] ^= v;
    a.terms.extend([[v, b ^ e, x], [v, e, x ^ y]]);
    let mut b = c.clone();
    let [r, _, x] = c.terms[0];
    let [q, _, y] = c.terms[6];
    b.terms[0][1] ^= v;
    b.terms[6][1] ^= v;
    b.terms.extend([[r ^ q, v, x], [q, v, x ^ y]]);
    assert_eq!(b.terms[6][0], b.terms[9][0]);
    b.terms[6][2] ^= b.terms[9][2];
    b.terms[9][1] ^= b.terms[6][1];
    [a, b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ss4_policy::{apply_tau, canon_c32_scheme};
    #[test]
    fn both_regression_inputs_are_exact() {
        let mut expected =
            Scheme::parse(include_str!("../tests/data/ss4-pivot-33.scheme.txt")).unwrap();
        expected.terms.sort_unstable();
        for (i, mut s) in guard_inputs().into_iter().enumerate() {
            verify(&s).unwrap();
            assert_eq!(extract_ss4_features(&s).elliptic_o36, 4);
            let d = 1 - i;
            s.terms[32][d] ^= s.terms[33][d];
            s.terms[33][2] ^= s.terms[32][2];
            verify(&s).unwrap();
            settle(&mut s.terms);
            verify(&s).unwrap();
            if i == 0 {
                assert!(c32(&s));
                assert_eq!(extract_ss4_features(&s).elliptic_o36, 0);
            } else {
                assert_eq!(s.terms, expected.terms);
                assert_eq!(extract_ss4_features(&s).elliptic_o36, 2);
            }
        }
    }

    #[test]
    fn recognize_control_and_all_orientations() {
        let s = Scheme::parse(include_str!("../tests/data/ss4-pivot-33.scheme.txt")).unwrap();
        let other = apply_tau(&s);
        assert_eq!(classify(&s).unwrap().0, "pivot_to_c32");
        assert_eq!(classify(&other).unwrap().0, "pivot_to_c32");
        let g = component(&s, 32).unwrap();
        assert_eq!(g["reducing_moves"], 54);
        assert!(g["slice_exits"].as_u64().unwrap() > 0);
        assert_eq!(g["slice_exits"], g["slice_c32"]);
        assert_eq!(g["states"], 9);
        assert_eq!(g["edges"], 18);
        assert_eq!(g["distinct_exits"], g["c32_exits"]);
        assert!(g["c32_exits"].as_u64().unwrap() > 0);
        let c = Ss4C32Classifier::global();
        assert_eq!(c.canonical_key(&s), c.canonical_key(&other));
        let mut bad = s;
        bad.terms[0][0] ^= 1;
        assert!(classify(&bad).is_err());
    }
    #[test]
    fn capped_search_never_claims_closure() {
        let s = canon_c32_scheme();
        let cap = component(&s, 2).unwrap();
        assert_eq!(cap["complete"], false);
        assert!(cap["edges"].is_null());
        let g = component(&s, 27).unwrap();
        assert_eq!(g["complete"], true);
        assert_eq!(g["edges"], 81);
        assert_eq!(g["frozen_terms"], 26);
        assert_eq!(g["distinct_exits"], 0);
    }
}
