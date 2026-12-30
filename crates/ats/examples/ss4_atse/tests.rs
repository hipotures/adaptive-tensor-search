use super::*;

const TWO: Genome = Genome {
    copies: 2,
    ..CONTROL
};

#[test]
fn selection_respects_rate_ceiling_and_margin() {
    let r = [32, 34, 35, 36, 35, 36, 36, 35];
    assert_eq!(plan(CONTROL, &r, 1), 0);
    assert_eq!(plan(TWO, &r, 1), 0x6150);
    assert_eq!(plan(Genome { copies: 1, ..TWO }, &r, 1), 0x50);
    assert_eq!(
        plan(
            Genome {
                period_mask: 3,
                ..TWO
            },
            &r,
            2
        ),
        0
    );
    assert_eq!(
        plan(
            Genome {
                period_mask: 3,
                ..TWO
            },
            &r,
            4
        ),
        0x6150
    );
    assert_eq!(plan(Genome { ceiling: 33, ..TWO }, &r, 4), 0x50);
    assert_eq!(plan(Genome { min_gain: 3, ..TWO }, &r, 1), 0x50);
    assert_eq!(plan(TWO, &[34; 8], 1), 0);
}

#[test]
fn packed_plan_matches_independent_sort_on_every_ternary_group() {
    for mut n in 0..3_usize.pow(8) {
        let r: [i32; 8] = std::array::from_fn(|_| {
            let v = 32 + (n % 3) as i32;
            n /= 3;
            v
        });
        let mut expected = 0u32;
        let mut idx: Vec<usize> = (0..8).collect();
        for j in 0..2 {
            let src = *idx.iter().min_by_key(|&&i| r[i]).unwrap();
            let dst = *idx
                .iter()
                .filter(|&&i| i >= 4)
                .min_by_key(|&&i| -r[i])
                .unwrap();
            if r[dst] <= r[src] {
                break;
            }
            idx.retain(|&i| i != src && i != dst);
            expected |= ((dst << 4 | src) as u32) << (j * 8);
        }
        assert_eq!(plan(TWO, &r, 1), expected);
        let mut used = 0;
        while expected > 0 {
            let (src, dst) = policy::endpoints(expected);
            assert!(dst >= 4 && dst < 8 && src < 8 && r[src] < r[dst]);
            let mask = (1u32 << src) | (1 << dst);
            assert_eq!(used & mask, 0);
            used |= mask;
            expected >>= 8;
        }
    }
}

#[test]
fn distinct_cells_survive_and_only_better_genomes_replace() {
    let mut a = Archive::default();
    let mut o = Outcome {
        steps: 1024,
        groups: 1,
        drops: 1,
        ..Default::default()
    };
    a.insert(CONTROL, o.clone());
    o.copies = 2;
    a.insert(TWO, o.clone());
    let other = Genome { slack: 6, ..TWO };
    o.drops = 0;
    a.insert(other, o.clone());
    assert_eq!(a.0.len(), 2);
    assert_eq!(a.0[&o.cell()].0, TWO);
    o.reached[1] = 1;
    a.insert(other, o);
    assert_eq!(a.best(), other);
}

#[test]
fn archive_can_produce_a_repeatable_mutated_offspring() {
    let generate = || {
        let mut rng = StdRng::seed_from_u64(7);
        (0..256)
            .map(|_| Genome::breed(CONTROL, TWO, &mut rng))
            .collect::<Vec<_>>()
    };
    let v = generate();
    assert_eq!(v, generate());
    assert!(v
        .iter()
        .any(|g| g.plateau != CONTROL.plateau && g.copies == 2));
    assert!(v
        .iter()
        .all(|g| g.slack <= 8 && g.copies <= 2 && g.min_gain >= 1 && g.probes > 0));
}

#[test]
fn replacing_a_walk_keeps_its_rng_and_statistics() {
    let x = ss4::edge_start(Format::parse("ss4").unwrap());
    let mut a = Walker::new(&x, 123);
    let mut best = x.terms.clone();
    a.run(512, &params(CONTROL), &mut best, 0, |_| {});
    let mut rng = a.rng.clone();
    let flips = a.stats.flips;
    a.load(&x.terms);
    assert_eq!(a.stats.flips, flips);
    assert_eq!(a.rng.next_u64(), rng.next_u64());
    a.check_invariants().unwrap();
    a.scheme(x.fmt).verify().unwrap();
}

#[test]
fn binary32_copy_matches_the_fmm_layout_and_preserves_protected_starts() {
    const WORDS: usize = 2 * 3 * 32;
    let lengths = [32, 34, 35, 36, 35, 36, 36, 35];
    let plans = [
        0,
        plan(TWO, &lengths, 1),
        plan(Genome { copies: 1, ..TWO }, &lengths, 1),
    ];
    for width in [32, 128, 256] {
        let mut rank = [40; 24];
        let mut best_rank = lengths.repeat(3);
        let mut best_nnz: Vec<i32> = (0..24).map(|i| i + 77).collect();
        let mut since = [123u64; 24];
        let mut current = vec![0u32; 24 * WORDS];
        let mut best: Vec<_> = (1..=24 * WORDS as u32).collect();
        let banks = crate::transfer::Banks {
            terms: current.as_mut_ptr(),
            best_terms: best.as_mut_ptr(),
            rank: rank.as_mut_ptr(),
            best_rank: best_rank.as_mut_ptr(),
            best_nnz: best_nnz.as_mut_ptr(),
            since: since.as_mut_ptr(),
            words: WORDS as u32,
        };
        for block in (0..plans.len() * 2).rev() {
            for lane in (0..width).rev() {
                // SAFETY: all arrays cover 24 walks, the plan was generated for
                // these lengths, and we simulate each 1-D lane exactly once.
                unsafe {
                    banks.copy_lane(plans.as_ptr(), block, lane, width);
                }
            }
        }
        for i in 0..24 {
            let from = match i {
                13 => 8,
                14 => 9,
                21 => 16,
                _ => i,
            };
            let changed = from != i;
            assert_eq!(best_rank[i], lengths[from % 8]);
            assert_eq!(rank[i], if changed { lengths[from % 8] } else { 40 });
            assert_eq!(since[i], if changed { 0 } else { 123 });
            assert_eq!(best_nnz[i], from as i32 + 77);
            for j in 0..WORDS {
                let v = (1 + from * WORDS + j) as u32;
                assert_eq!(best[i * WORDS + j], v);
                assert_eq!(current[i * WORDS + j], if changed { v } else { 0 });
            }
        }
    }
}

#[test]
fn gpu_is_opt_in_even_for_a_cuda_build() {
    let args = Args::try_parse_from(["ss4_atse", "out"]).unwrap();
    assert!(args.backend == Backend::Cpu && !args.fixture);
    let gpu = Args::try_parse_from(["ss4_atse", "out", "--backend", "gpu"]).unwrap();
    assert!(gpu.backend == Backend::Gpu && !gpu.fixture);
    assert!(Args::try_parse_from(["ss4_atse", "out", "--backend", "auto"]).is_err());
}

#[test]
fn only_validated_improvements_can_enter_the_archive() {
    let mut scheme = ss4::edge_start(Format::parse("ss4").unwrap());
    let mut o = Outcome::default();
    let dir = std::path::Path::new(".");
    assert!(o.record(&scheme, 39, dir, "fixture").is_err());
    o.record(&scheme, 40, dir, "fixture").unwrap();
    assert_eq!(o.best_by_group, [40]);
    scheme.terms.pop();
    assert!(o.record(&scheme, 40, dir, "fixture").is_err());
    assert_eq!(o.groups, 1);
}
