use fmm::{
    gpu::{GpuParams, GpuSearch},
    scheme::Scheme,
};
const WALKERS: u32 = 4096;
const STEPS: u64 = 4096;
struct Slice {
    record: Value,
    hit: Option<Vec<Triple>>,
}
fn unpack(s: Scheme) -> Vec<Triple> {
    s.terms
        .into_iter()
        .map(|t| t.map(|x| u32::try_from(x).unwrap()))
        .collect()
}
fn verify(p: &Problem, mut terms: Vec<Triple>) {
    terms.extend_from_slice(&p.fixed);
    prior::verify(&terms);
    assert!(nodus::tensor_f2::TensorF2::symmetric(4).verified(&terms));
}
fn run_slice(
    plan: &guide::Guide,
    seen: &mut std::collections::BTreeSet<Vec<Triple>>,
    seed: u64,
    deadline: Instant,
    quit: &AtomicBool,
    slot: u64,
    base: Instant,
    offset: u64,
) -> Slice {
    let code = &plan.code;
    let p = Problem::new(code);
    let (schemes, mut meta) = guide::starts(&p, plan, seed, seen);
    meta["seed"] = json!(seed.to_string());
    let mut file = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open("results/starts.jsonl")
        .unwrap();
    writeln!(file, "{meta}").unwrap();
    let count = |group: &str| {
        meta["groups"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v.as_str() == Some(group))
            .count()
    };
    let start = Instant::now();
    let mut gpu = GpuSearch::new_multi(
        &schemes,
        GpuParams {
            walks: WALKERS,
            wide: 0,
            probes: 8,
            slack: 5,
            target: p.r as u32,
            plus_denom: 256,
            flags: 11,
            ring: 0,
            plateau: 256,
            seed,
        },
    )
    .expect("CUDA F2 residual creation failed");
    let mut kernels = 0;
    let mut us = 0;
    let mut verified = 0;
    let (result, hit) = loop {
        let result = gpu.step(STEPS).expect("CUDA F2 launch failed");
        kernels += 1;
        us += (result.kernel_ms * 1000.).round() as u64;
        if result.best_rank <= p.r {
            // Persist first, even if the CPU is inside a long solver call.
            let terms = unpack(gpu.best_scheme(result.best_walk).unwrap());
            assert_eq!(terms.len(), result.best_rank);
            let full = p.witness(terms);
            let event = json!({"orbit":code,"seed":seed.to_string(),"walk":result.best_walk,
                "launch":kernels,"fixed":p.fixed.len(),"residual":result.best_rank,
                "total":full.len(),"terms":full,"elapsed_ms":offset+base.elapsed().as_millis() as u64});
            atomic(
                "results/gpu-hit.json",
                &serde_json::to_vec_pretty(&event).unwrap(),
            );
            println!(
                "VERIFIED SS4 GPU HIT length={} orbit={} walk={} seed={}",
                full.len(),
                code,
                result.best_walk,
                seed
            );
            verified += 1;
            break (result, Some(full));
        }
        if kernels == 1 {
            // Check current device states, not just the input or best record.
            for s in gpu.all_schemes(false).unwrap().into_iter().take(32) {
                verify(&p, unpack(s));
                verified += 1;
            }
        }
        if Instant::now() >= deadline
            || quit.load(Ordering::Relaxed)
            || Path::new(".a2/stop").exists()
        {
            let best = unpack(gpu.best_scheme(result.best_walk).unwrap());
            assert_eq!(best.len(), result.best_rank);
            verify(&p, best);
            verified += 1;
            break (result, None);
        }
    };
    // Sample current states once per batch. These differ from best-ever ranks.
    let mut ranks: Vec<_> = gpu
        .all_schemes(false)
        .expect("CUDA rank snapshot")
        .into_iter()
        .map(|w| w.terms.len() + p.fixed.len())
        .collect();
    assert_eq!(ranks.len(), WALKERS as usize);
    ranks.sort_unstable();
    let mid = ranks.len() / 2;
    let median = (ranks[mid - 1] + ranks[mid]) as f64 / 2.;
    // FMM counters are cumulative over the lifetime of this handle.
    let c = result.counters;
    let record = json!({"phase":"CUDA residual","orbit":code,"seed":seed.to_string(),"revision":plan.revision,"prefix":plan.prefix.path,"sat_starts":count("sat"),"pivot_starts":count("pivot"),"free_starts":count("free"),"walkers":WALKERS,"steps_per_launch":STEPS,"launches":kernels,
  "current_min":ranks[0],"current_median":median,"current_max":ranks.last(),"fixed":p.fixed.len(),"best_walk":result.best_walk,"slot":slot,"flips":c.flips,"misses":c.misses,"plus":c.plus,"reductions":c.reductions,"verified":verified,"kernel_us":us,
  "start_ms":offset+start.duration_since(base).as_millis() as u64,"end_ms":offset+base.elapsed().as_millis() as u64,
  "wall_ms":start.elapsed().as_millis() as u64,"best_residual":result.best_rank,"best_total":result.best_rank+p.fixed.len()});
    Slice { record, hit }
}
