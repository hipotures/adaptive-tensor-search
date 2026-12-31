//! Reconstruct a level-seven parent from its immutable screening evidence.
use super::*;
pub(super) type Roots = BTreeMap<String, reduction::Root>;

pub(super) fn compact(name: &str, roots: &mut Roots) -> TensorF2 {
    let (orbit, index) = name.split_once('-').unwrap();
    let root = roots
        .entry(orbit.into())
        .or_insert_with(|| reduction::discover_root(&tree::Problem::new(orbit), 4096).unwrap());
    let (t, cap) = prior::replay(orbit, root, index.parse().unwrap());
    assert_eq!(cap, 20);
    let t = centroid::concise(&t).unwrap().tensor;
    t
}
pub(super) fn parent(name: &str, roots: &mut Roots, fixture: bool) -> Parent {
    let t = compact(name, roots);
    assert!(matches!(t.dims, [6, 9 | 10, 14]));
    let cap = 20;
    // Never redecode a partial grid using a newly selected plan.
    let path = format!("results/{name}/screen-00000.json");
    let plan = if Path::new(&path).exists() {
        let block = unseal(&path);
        let spec = &block["spec"];
        assert_eq!(spec["name"], name);
        let steps: Vec<(usize, u32, usize)> =
            serde_json::from_value(spec["stages"].clone()).unwrap();
        let stages: Vec<_> = steps.iter().map(|&(a, h, _)| (a, h)).collect();
        let p = Mixed::fixed(&t, &stages).unwrap();
        assert_eq!(p.stages(), steps);
        Some(p)
    } else {
        reduce::mixed::pilot_pair(
            &t,
            [0, 1],
            cap,
            &ReductionTree {
                config: ReductionConfig {
                    nodes: 16384,
                    fail_fast: true,
                },
            },
            16,
        )
    }
    .filter(|p| {
        matches!(
            p.stages(),
            [(0, _, 5), (1, _, 8 | 9)] | [(1, _, 8 | 9), (0, _, 5)]
        )
    })
    .expect("invalid level seven projection");
    let size = 32usize << (t.dims[1] - 1);
    assert_eq!(plan.branches(), size);
    assert_eq!(plan.target(cap), Some(18));
    Parent {
        index: Default::default(),
        name: name.into(),
        plan,
        map: vec![0; size],
        queue: VecDeque::new(),
        sat_policy: deferred::Policy::level7(),
        sat_queue: Default::default(),
        stats: Counts::default(),
        old: None,
        before: 0,
        fixture,
        capacity_ids: vec![],
    }
}
