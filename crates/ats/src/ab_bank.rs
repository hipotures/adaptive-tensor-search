//! Matched startup banks for a static F2 search. Selection only changes
//! which passing child is retained, never the proposal budget.

use crate::ab_moves::{proposals, Proposal};
use anyhow::{ensure, Context, Result};
use fmm::{
    lift::ternary_mod4_consistent,
    rng::Rng,
    scheme::{Ring, Scheme},
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

const PARENTS: usize = 1152;
const PER_PARENT: usize = 6;
const EXPLORE_ONE_IN: usize = 8;
const WORKERS: usize = 8;

// Each AB product contributes at most once per scheme, even if it is
// repeated with two different output vectors. All banks have fixed length.
type Frequencies = HashMap<[u128; 2], usize>;
fn products(s: &Scheme) -> HashSet<[u128; 2]> {
    s.terms.iter().map(|t| [t[0], t[1]]).collect()
}

fn add(freq: &mut Frequencies, s: &Scheme) {
    for pair in products(s) {
        *freq.entry(pair).or_default() += 1;
    }
}

fn overlap(freq: &Frequencies, n: usize, rank: usize) -> Option<f64> {
    if n < 2 {
        return None;
    }
    let shared: u128 = freq
        .values()
        .map(|&x| x as u128 * x.saturating_sub(1) as u128)
        .sum();
    Some(shared as f64 / (n as f64 * (n - 1) as f64 * rank as f64))
}

const MAX_HISTORY: usize = 4;

/// Previous parents in this slot, most recent first. Skipped generations
/// leave it intact. Walker admission starts an independent lineage.
#[derive(Clone, Default)]
pub(crate) struct History(Vec<u64>);

impl History {
    fn remember(&mut self, parent: u64) {
        self.0.truncate(MAX_HISTORY - 1);
        self.0.insert(0, parent);
    }

    fn depth(&self, child: u64) -> usize {
        self.0
            .iter()
            .position(|&id| id == child)
            .map_or(0, |i| i + 1)
    }
}

struct Pick {
    proposal: Proposal,
    explore: bool,
    child: u64,
    depth: usize,
    ordinary: u64,
    one: u64,
    four: u64,
}

// Shuffle once, then rank the same eligible proposals under each memory
// length. The alternative decisions are local diagnostics only. None of
// them consumes RNG draws or affects the rest of the bank.
fn pick(
    mut choices: Vec<(u64, Proposal)>,
    freq: &Frequencies,
    rng: &mut Rng,
    guided: bool,
    history: &History,
    window: usize,
) -> Option<Pick> {
    let explore = rng.below(EXPLORE_ONE_IN) == 0 || !guided;
    for i in 1..choices.len() {
        choices.swap(i, rng.below(i + 1));
    }
    // Stable sort preserves the original min_by_key tie break. Exact
    // transport takes precedence even during random exploration.
    choices.sort_by_cached_key(|(_, p)| {
        let overlap: usize = products(&p.binary)
            .iter()
            .filter_map(|pair| freq.get(pair))
            .sum();
        (
            p.signed.is_none(),
            !explore && !p.outside,
            if explore { 0 } else { overlap },
        )
    });
    let (ordinary, first) = choices.first()?;
    let tier = choices
        .iter()
        .take_while(|(_, p)| p.signed.is_some() == first.signed.is_some());
    let one = tier
        .clone()
        .position(|(id, _)| history.depth(*id) != 1)
        .unwrap_or(0);
    // If all candidates are recent, still avoid the immediate reversal
    // when possible. Fall back to the original winner if even that fails.
    let four = tier
        .clone()
        .position(|(id, _)| history.depth(*id) == 0)
        .unwrap_or(one);
    let at = match window {
        0 => 0,
        1 => one,
        MAX_HISTORY => four,
        _ => unreachable!("unsupported bank history"),
    };
    let (ordinary, one, four) = (*ordinary, choices[one].0, choices[four].0);
    let (child, proposal) = choices.swap_remove(at);
    Some(Pick {
        proposal,
        explore,
        child,
        depth: history.depth(child),
        ordinary,
        one,
        four,
    })
}

struct Screen {
    total: usize,
    outside: usize,
    transported: usize,
    feasible: Vec<Proposal>,
}

fn screen(parent: &Scheme, signed: Option<&Scheme>, seed: u64) -> Result<Screen> {
    let mut moves = proposals(parent, signed, seed, PER_PARENT)?;
    let total = moves.len();
    let outside = moves.iter().filter(|p| p.outside).count();
    let transported = moves.iter().filter(|p| p.signed.is_some()).count();
    moves.retain(|p| p.signed.is_some() || ternary_mod4_consistent(&p.binary));
    Ok(Screen {
        total,
        outside,
        transported,
        feasible: moves,
    })
}

// Each worker has independent seeds. Always merge in the original sample
// order, irrespective of how many workers were available to screen a batch.
fn batch(
    starts: &[Scheme],
    signed: Option<&[Option<Scheme>]>,
    jobs: &[(usize, u64)],
    workers: usize,
) -> Result<Vec<Screen>> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .chunks(jobs.len().div_ceil(workers))
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(i, seed)| {
                            screen(&starts[i], signed.and_then(|s| s[i].as_ref()), seed)
                        })
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect();
        let mut results = Vec::with_capacity(jobs.len());
        for handle in handles {
            results.extend(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("AB screening worker panicked"))??,
            );
        }
        Ok(results)
    })
}

/// The caller verifies the initial binary and signed identities. A signed
/// parent must reduce to its binary counterpart in the same term order.
/// The last vector contains only transported children, keyed by their new
/// bank slot. Discard old witnesses for all replaced slots before reuse.
pub(crate) fn build(
    starts: &[Scheme],
    signed: Option<&[Option<Scheme>]>,
    seed: u64,
    mode: &str,
    history: &mut [History],
) -> Result<(Vec<Scheme>, Value, Vec<(usize, Scheme)>)> {
    let window = match mode {
        "random" | "guided" => 0,
        "guided-1" => 1,
        "guided-4" => MAX_HISTORY,
        _ => anyhow::bail!("unknown AB selection mode {mode}"),
    };
    let guided = mode != "random";
    let first = starts
        .first()
        .context("missing F2 inputs for AB selection")?;
    let n = starts.len();
    ensure!(history.len() == n, "wrong slot history length");
    ensure!(first.rank() > 0, "empty AB input");
    ensure!(
        signed.is_none_or(|s| s.len() == n),
        "wrong signed bank length"
    );
    let mut seen = HashSet::new();
    let mut freq = Frequencies::new();
    for (i, s) in starts.iter().enumerate() {
        ensure!(
            s.ring == Ring::F2 && s.fmt == first.fmt && s.rank() == first.rank(),
            "invalid F2 bank entry {i}"
        );
        ensure!(seen.insert(s.fingerprint()), "duplicate F2 bank entry {i}");
        if let Some(z) = signed.and_then(|bank| bank[i].as_ref()) {
            ensure!(
                z.ring == Ring::ZT
                    && z.fmt == s.fmt
                    && z.rank() == s.rank()
                    && z.neg.len() == s.rank()
                    && s.terms
                        .iter()
                        .enumerate()
                        .all(|(j, t)| (0..3).all(|d| t[d] == (z.terms[j][d] | z.neg[j][d]))),
                "mismatched signed parent {i}"
            );
        }
        add(&mut freq, s);
    }
    let before = overlap(&freq, n, first.rank());
    let mut out = starts.to_vec();
    let mut rng = Rng::new(seed);
    let mut indices: Vec<_> = (0..n).collect();
    let count = PARENTS.min(n / 2);
    for i in 0..count {
        indices.swap(i, i + rng.below(n - i));
    }
    indices.truncate(count);
    let (mut total, mut pass, mut outside, mut transported, mut duplicate) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut selected_outside = 0usize;
    let mut changed = 0usize;
    let mut relaxed = 0usize;
    let mut longer_differs = 0usize;
    let mut chosen = Vec::new();
    let mut witnesses = Vec::new();
    let jobs: Vec<_> = indices.iter().map(|&i| (i, rng.next_u64())).collect();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(WORKERS));
    // Bound the memory used by pending proposals and signed witnesses.
    for group in jobs.chunks(16 * workers) {
        for (&(i, _), screened) in group.iter().zip(batch(starts, signed, group, workers)?) {
            let parent = &starts[i];
            total += screened.total;
            outside += screened.outside;
            transported += screened.transported;
            pass += screened.feasible.len();
            let mut choices = Vec::new();
            for p in screened.feasible {
                // Reserve every passing child for its first proposing parent.
                // Earlier policy decisions cannot affect future eligibility.
                let id = p.binary.fingerprint();
                if !seen.insert(id) {
                    duplicate += 1;
                    continue;
                }
                choices.push((id, p));
            }
            for pair in products(parent) {
                *freq.get_mut(&pair).expect("parent missing from AB bank") -= 1;
            }
            // Consume a fixed number of draws from the proposal RNG per parent.
            let mut choice_rng = Rng::new(rng.next_u64());
            if let Some(selection) =
                pick(choices, &freq, &mut choice_rng, guided, &history[i], window)
            {
                let Pick {
                    proposal: p,
                    explore,
                    child,
                    depth,
                    ordinary,
                    one,
                    four,
                } = selection;
                let parent_id = parent.fingerprint();
                changed += usize::from(child != ordinary);
                relaxed += usize::from(depth > 0 && depth <= window);
                longer_differs += usize::from(one != four);
                selected_outside += usize::from(p.outside);
                chosen.push(json!({
                    "index":i, "parent":format!("{parent_id:016x}"),
                    "child":format!("{child:016x}"),
                    "history_len":history[i].0.len(), "return_depth":depth,
                    "choice_0":format!("{ordinary:016x}"),"choice_1":format!("{one:016x}"),
                    "choice_4":format!("{four:016x}"),
                    "outside":p.outside,"transported":p.signed.is_some(),"exploration":explore
                }));
                history[i].remember(parent_id);
                if let Some(w) = p.signed {
                    witnesses.push((i, w));
                }
                out[i] = p.binary;
            }
            add(&mut freq, &out[i]);
        }
    }
    let metrics = json!({
        "bank_size":n,"guided":guided,"seed":seed,"sampled_parents":count,"sampled_indices":indices,
        "proposals":total,"pass":pass,"transported":transported,"outside":outside,"duplicates":duplicate,
        "replacements":chosen.len(),"selected_pass":chosen.len(),"selected_outside":selected_outside,
        "memory_window":window,"memory_changed":changed,"memory_relaxed":relaxed,
        "one_vs_four_different":longer_differs,
        "selected_transported":witnesses.len(),"overlap_before":before,
        "overlap_after":overlap(&freq,n,first.rank()),"chosen":chosen
    });
    Ok((out, metrics, witnesses))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fmm::scheme::Format;

    fn dense(ring: Ring) -> Scheme {
        Scheme::naive_in(Format::new(2, 2, 2).unwrap(), ring)
    }

    #[test]
    fn overlap_uses_distinct_input_products() {
        let mut s = dense(Ring::F2);
        s.terms = vec![[1, 2, 3], [1, 2, 4], [2, 4, 8]];
        let mut freq = Frequencies::new();
        add(&mut freq, &s);
        assert_eq!(overlap(&freq, 1, 3), None);
        s.terms = vec![[1, 2, 8], [4, 2, 4], [4, 8, 1]];
        add(&mut freq, &s);
        assert_eq!(overlap(&freq, 2, 3), Some(1.0 / 3.0));
    }

    #[test]
    fn guided_selection_prioritizes_new_directions_and_lower_overlap() {
        let parent = dense(Ring::F2);
        let all = proposals(&parent, None, 8, 24).unwrap();
        let mut freq = Frequencies::new();
        add(&mut freq, &all.iter().find(|p| p.outside).unwrap().binary);
        let mut rng = Rng::new(0);
        while rng.clone().below(EXPLORE_ONE_IN) == 0 {
            rng.next_u64();
        }
        let all = all
            .into_iter()
            .map(|p| (p.binary.fingerprint(), p))
            .collect();
        let Pick {
            proposal: p,
            explore,
            ..
        } = pick(all, &freq, &mut rng, true, &History::default(), 0).unwrap();
        assert!(p.outside && !explore);
        assert!(products(&p.binary)
            .iter()
            .any(|pair| !freq.contains_key(pair)));
    }

    #[test]
    fn history_expires_and_uses_the_most_recent_match() {
        let mut h = History::default();
        for id in [5, 6, 7, 8, 7] {
            h.remember(id);
        }
        assert_eq!(h.depth(5), 0);
        assert_eq!(h.depth(6), 4);
        assert_eq!(h.depth(7), 1);
        assert_eq!(h.depth(8), 2);
    }

    #[test]
    fn history_respects_transport_and_exploration_with_the_same_draws() {
        let parent = dense(Ring::F2);
        let z = dense(Ring::ZT);
        let mut opts: Vec<_> = proposals(&parent, Some(&z), 8, 8)
            .unwrap()
            .into_iter()
            .map(|p| (p.binary.fingerprint(), p))
            .collect();
        assert!(opts.iter().all(|(_, p)| p.signed.is_some()));
        opts[3].1.signed = None;
        let freq = Frequencies::new();
        let mut saw_explore = [false; 2];
        for seed in 1..=64 {
            let choose = |slice: &[(u64, Proposal)], history: &History, window| {
                let mut rng = Rng::new(seed);
                let selection =
                    pick(slice.to_vec(), &freq, &mut rng, true, history, window).unwrap();
                (selection, rng.next_u64())
            };
            let (base, next) = choose(&opts, &History::default(), 0);
            saw_explore[base.explore as usize] = true;
            let previous = History(vec![base.child]);
            let (short, draw) = choose(&opts, &previous, 1);
            assert_ne!(short.child, base.child);
            assert_eq!(short.ordinary, base.child);
            assert_eq!(draw, next);
            let h = History(vec![base.child, 0, 0, short.child]);
            let (long, draw) = choose(&opts, &h, 4);
            assert_eq!(long.one, short.child);
            assert_ne!(long.child, long.one);
            assert_eq!(long.depth, 0);
            assert!(long.proposal.signed.is_some());
            assert_eq!(draw, next);
            assert_eq!(long.explore, base.explore);
            // A recent signed candidate wins over a fresh unsigned one.
            let h = History(vec![opts[2].0, opts[1].0]);
            let (forced, _) = choose(&opts[2..4], &h, 4);
            assert_eq!(forced.depth, 1);
            let (relaxed, _) = choose(&opts[1..4], &h, 4);
            assert_eq!(relaxed.depth, 2);
        }
        assert_eq!(saw_explore, [true, true]);
    }

    #[test]
    fn partial_signs_are_reproducible_across_worker_counts() {
        let inputs = vec![dense(Ring::F2); 3];
        let signed = [None, Some(dense(Ring::ZT)), None];
        let jobs = [(2, 12), (1, 23), (0, 34)];
        let a = batch(&inputs, Some(&signed), &jobs, 1).unwrap();
        let b = batch(&inputs, Some(&signed), &jobs, 3).unwrap();
        assert_eq!(a[1].transported, PER_PARENT);
        assert_eq!(a[2].transported, 0);
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.total, y.total);
            assert_eq!(x.feasible.len(), y.feasible.len());
            for (p, q) in x.feasible.iter().zip(y.feasible) {
                assert_eq!(p.binary, q.binary);
                assert_eq!(p.signed, q.signed);
                assert_eq!(p.outside, q.outside);
            }
        }
    }

    #[test]
    fn paired_screen_is_reproducible_and_keeps_distinct_starts() {
        let parent = dense(Ring::F2);
        let z = dense(Ring::ZT);
        let mut bank = vec![parent.clone()];
        let mut signed = vec![Some(z.clone())];
        for p in proposals(&parent, Some(&z), 3, 8).unwrap() {
            if let Some(w) = p.signed {
                bank.push(p.binary);
                signed.push(Some(w));
            }
        }
        assert!(bank.len() > 1);
        let run = |mode| {
            build(
                &bank,
                Some(&signed),
                17,
                mode,
                &mut vec![History::default(); bank.len()],
            )
            .unwrap()
        };
        let random = run("random");
        let guided = run("guided");
        assert_eq!(guided, run("guided"));
        for mode in ["guided-1", "guided-4"] {
            let other = run(mode);
            assert_eq!(guided.0, other.0);
            assert_eq!(guided.1["chosen"], other.1["chosen"]);
            assert_eq!(guided.2, other.2);
        }
        for key in [
            "sampled_indices",
            "proposals",
            "outside",
            "transported",
            "pass",
            "duplicates",
            "replacements",
            "selected_transported",
        ] {
            assert_eq!(random.1[key], guided.1[key], "{key}");
        }
        for (out, m, witnesses) in [random, guided] {
            assert_eq!(out.len(), bank.len());
            assert!(m["selected_transported"].as_u64().unwrap() > 0);
            assert_eq!(m["selected_transported"], witnesses.len());
            for (i, w) in witnesses {
                w.verify().unwrap();
                for (j, t) in out[i].terms.iter().enumerate() {
                    for d in 0..3 {
                        assert_eq!(t[d], w.terms[j][d] | w.neg[j][d]);
                    }
                }
            }
            assert_eq!(
                out.iter()
                    .map(Scheme::fingerprint)
                    .collect::<HashSet<_>>()
                    .len(),
                out.len()
            );
            let changed = out.iter().zip(&bank).filter(|(a, b)| a != b).count();
            assert_eq!(m["replacements"], changed);
            assert!(changed <= bank.len() / 2);
            for s in out {
                s.verify().unwrap();
                assert_eq!(s.rank(), parent.rank());
            }
        }
    }

    #[test]
    fn reject_bad_inputs_and_preserve_singletons() {
        let parent = dense(Ring::F2);
        let one = std::slice::from_ref(&parent);
        let mut h = [History::default()];
        assert!(build(&[], None, 5, "guided", &mut []).is_err());
        assert!(build(one, Some(&[Some(parent.clone())]), 5, "guided", &mut h).is_err());
        assert!(build(
            &[parent.clone(), parent.clone()],
            None,
            5,
            "random",
            &mut vec![History::default(); 2]
        )
        .is_err());
        assert!(build(one, None, 5, "guided-4", &mut []).is_err());
        let (bank, m, _) = build(one, None, 5, "guided", &mut h).unwrap();
        assert_eq!(bank, one);
        assert_eq!(m["replacements"], 0);
        assert_eq!(m["overlap_after"], Value::Null);
    }
}
