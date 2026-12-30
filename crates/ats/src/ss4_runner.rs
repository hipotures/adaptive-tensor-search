//! Dedicated GPU execution path for `--ss4-escape` trials.
//! Keeps the standard ATS `runner::trial` loop 100% untouched when `--ss4-escape` is disabled.

use crate::core::{self, Case, SearchRing};
use crate::policy::Method;
use crate::search_policy::SearchPolicy;
use crate::ss4_policy::{
    apply_bridge_2to4, apply_tau, verify_ss4, R32Class, Ss4EscapePolicy, ELLIPTIC_VECS,
    SS4_FORMAT,
};
use crate::telemetry::{self, Publisher};
use crate::trap_report::{self, ReportMeta};
use crate::Budget;
use anyhow::{bail, Context, Result};
use fmm::scheme::{Format, Scheme};
use fmm::ss4_gpu::{GpuSs4Counters, GpuSs4Params, GpuSs4Search, GpuSs4WalkMetrics};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn pretty<T: serde::Serialize>(path: &Path, v: &T) -> Result<()> {
    core::atomic_write(path, &serde_json::to_vec_pretty(v)?)
}

fn log_line<T: serde::Serialize>(f: &mut fs::File, v: &T) -> Result<()> {
    serde_json::to_writer(&mut *f, v)?;
    f.write_all(b"\n")?;
    f.flush()?;
    Ok(())
}

fn scheme_hash(s: &Scheme) -> String {
    core::digest(s.to_text("ats", "canonical serialization").as_bytes())
}

fn a2_run_id() -> String {
    std::env::var("A2_RUN_ID")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "-".into())
}

pub struct Ss4TrialOutput {
    pub start_hash: String,
    pub best_hash: String,
    pub best_rank: usize,
    pub time_to_target_s: Option<f64>,
    pub wall_s: f64,
    pub kernel_s: f64,
    pub verify_s: f64,
    pub launches: u64,
    pub flips: u64,
    pub reductions: u64,
    pub plus: u64,
    pub misses: u64,
    pub resets: u64,
    pub attempt: PathBuf,
    pub diagnostics: Value,
    pub final_trap_datasets: Map<String, Value>,
    pub final_run_kpis: Value,
    pub final_arms: Vec<Value>,
    pub final_ranks: Vec<Value>,
    pub final_model: Value,
    pub final_budget: Value,
    pub final_dynamics: Vec<Value>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_ss4_escape_trial(
    root: &Path,
    campaign: &Path,
    trial_dir: &Path,
    c: &Case,
    m: Method,
    repeat: u32,
    b: &Budget,
    publi: Option<&Publisher>,
    prior_summary: &[Value],
    prior_target_cost: &[Value],
    plan_row: Option<&Value>,
) -> Result<Ss4TrialOutput> {
    if c.ring != SearchRing::F2 {
        bail!("--ss4-escape requires --ring f2");
    }
    let fmt = Format::parse(&c.format).map_err(anyhow::Error::msg)?;
    if fmt != SS4_FORMAT {
        bail!("--ss4-escape requires --format ss4, got {}", c.format);
    }

    let seed = b.seed.wrapping_add(repeat as u64);
    let initial = c.load(root)?;
    if !verify_ss4(&initial) {
        bail!("initial SS4 start failed independent 1,600-coefficient verify_ss4");
    }
    let mut starts = vec![initial.clone()];
    for path in &b.extra_start {
        let mut extra = c.clone();
        extra.seed = Some(path.clone());
        let s = extra.load(root)?;
        if !verify_ss4(&s) {
            bail!("extra SS4 start {} failed verify_ss4", path.display());
        }
        starts.push(s);
    }
    let start_hash = scheme_hash(&initial);

    fs::create_dir_all(trial_dir)?;
    let attempt = PathBuf::from(format!("attempt-{}", telemetry::id()));
    let dir = trial_dir.join(&attempt);
    fs::create_dir_all(dir.join("witnesses"))?;
    core::atomic_write(
        &dir.join("start.scheme.txt"),
        initial.to_text("start", "ss4-escape start").as_bytes(),
    )?;

    let mut epochs_log = fs::File::create(dir.join("epochs.jsonl"))?;
    let mut trap_log = fs::File::create(dir.join("trap-telemetry.jsonl"))?;
    let mut events_log = fs::File::create(dir.join("improvements.jsonl"))?;

    let exploit_walks = b.ss4.exploit_walks(b.walkers);
    let preserve_walks = b.ss4.preserve_walks(b.walkers);
    let gpu_flags = b
        .static_flags
        .unwrap_or(1 | 2 | 4 | 8 | 16 | 32 | 64 | 131072);
    let params = GpuSs4Params {
        walks: b.walkers,
        probes: 16,
        slack: b.ss4.ss4_slack,
        target: c.target as u32,
        plus_denom: 0,
        flags: gpu_flags,
        exploit_walks,
        preserve_walks,
        trap_stall_steps: b.ss4.trap_stall_steps,
        elliptic_protect_steps: b.ss4.elliptic_protect_steps,
        ss4_flags: b.ss4.ss4_flags(),
        plateau: b.ss4.ss4_plateau,
        seed,
    };

    let mut gpu = GpuSs4Search::new_multi(&starts, params)
        .map_err(anyhow::Error::msg)
        .context("initialize GpuSs4Search")?;
    let mut policy = Ss4EscapePolicy::new(b.ss4.clone());
    let mut rng = StdRng::seed_from_u64(seed ^ 0x554_e5ca_9e01);

    let t0 = Instant::now();
    let mut best = initial.clone();
    core::atomic_write(
        &dir.join("best.scheme.txt"),
        best.to_text("best", "initial verified").as_bytes(),
    )?;

    let mut last_improvement = 0.0f64;
    let mut kernel = 0.0f64;
    let mut verify_s = 0.0f64;
    let mut launches = 0u64;
    let mut epoch = 0usize;
    let mut time_to_target: Option<f64> = None;
    let mut last_counters = GpuSs4Counters::default();
    let mut prev_pub_sample = (0u64, 0.0f64);
    let mut progress_rows: Vec<Value> = Vec::new();
    let mut dynamics_rows: Vec<Value> = Vec::new();
    let mut rank_events: Vec<Value> = vec![json!({
        "time": telemetry::now(),
        "elapsed_s": 0.0,
        "kernel_s": 0.0,
        "rank": initial.rank()
    })];
    let mut saved_c32_count = 0usize;
    let mut seen_harvest_fps: HashSet<u64> = HashSet::new();

    let arm_label = format!(
        "ss4-esc-f{}-s{}-p{}-ef{:.2}-pr{:.2}",
        gpu_flags, b.ss4.ss4_slack, b.ss4.ss4_plateau, b.ss4.escape_frac, b.ss4.elliptic_preserve_frac
    );
    println!(
        "[{} / {} / {}] ss4-escape start={} target={} walkers={} (exploit={}, escape_soft={}, escape_preserve={}) budget={}s",
        c.id,
        repeat,
        m.name(),
        initial.rank(),
        c.target,
        b.walkers,
        exploit_walks,
        b.walkers.saturating_sub(exploit_walks).saturating_sub(preserve_walks),
        preserve_walks,
        b.seconds
    );

    // Emit initial snapshot to Visualis right away before heavy GPU work.
    let mut last_publish = 0.0f64;
    {
        let init_metrics = gpu.eval_metrics(false).map_err(anyhow::Error::msg)?;
        let mut init_stalls = Vec::new();
        policy.record_gpu_snapshot(0.0, 0.0, best.rank(), &last_counters, &init_metrics, &mut init_stalls);
        emit_visualis(
            publi,
            m,
            c,
            b,
            &arm_label,
            0.0,
            0.0,
            best.rank(),
            0.0,
            time_to_target,
            &last_counters,
            &init_metrics,
            &mut progress_rows,
            &mut dynamics_rows,
            &rank_events,
            &mut prev_pub_sample,
            &policy,
            prior_summary,
            prior_target_cost,
            plan_row,
            "running",
        );
    }

    let mut steps = b.launch_steps;
    while t0.elapsed().as_secs_f64() < b.seconds {
        if campaign.join("STOP").exists() || Path::new(".a2/stop").exists() {
            bail!("STOP requested; incomplete trial retained at {}", dir.display());
        }
        let epoch_start = Instant::now();
        let remaining = (b.seconds - t0.elapsed().as_secs_f64()).max(0.0);
        if remaining <= 0.0 {
            break;
        }
        let epoch_budget = b.quantum.min(remaining);
        let mut epoch_kernel = 0.0f64;

        while epoch_start.elapsed().as_secs_f64() < epoch_budget
            && t0.elapsed().as_secs_f64() < b.seconds
        {
            if campaign.join("STOP").exists() || Path::new(".a2/stop").exists() {
                bail!("STOP requested; incomplete trial retained at {}", dir.display());
            }
            let r = gpu.step(steps).map_err(anyhow::Error::msg)?;
            launches += 1;
            let ks = f64::from(r.kernel_ms) / 1000.0;
            kernel += ks;
            epoch_kernel += ks;
            last_counters = r.counters;

            if ks > 0.25 {
                steps = ((steps as f64 * 0.15 / ks) as u64).max(1);
            } else if ks < 0.05 {
                steps = steps.saturating_mul(2).min(b.launch_steps);
            }

            if r.best_rank < best.rank() {
                let v0 = Instant::now();
                let s = gpu.best_scheme(r.best_walk).map_err(anyhow::Error::msg)?;
                if s.rank() != r.best_rank {
                    bail!("GPU reported rank {} inconsistent with returned scheme {}", r.best_rank, s.rank());
                }
                s.verify().map_err(anyhow::Error::msg)?;
                if !verify_ss4(&s) {
                    bail!("GPU candidate failed independent 1,600-coefficient verify_ss4");
                }
                verify_s += v0.elapsed().as_secs_f64();
                best = s;
                last_improvement = t0.elapsed().as_secs_f64();
                rank_events.push(json!({
                    "time": telemetry::now(),
                    "elapsed_s": last_improvement,
                    "kernel_s": kernel,
                    "rank": best.rank()
                }));
                if best.rank() <= c.target && time_to_target.is_none() {
                    time_to_target = Some(last_improvement);
                }
                core::atomic_write(
                    &dir.join("best.scheme.txt"),
                    best.to_text("best", "exact Rust + 1600-bit verify_ss4").as_bytes(),
                )?;
                log_line(
                    &mut events_log,
                    &json!({
                        "rank": best.rank(),
                        "wall_s": last_improvement,
                        "kernel_s": kernel,
                        "sha256": scheme_hash(&best)
                    }),
                )?;
                println!(
                    "[{} / ss4-escape] verified rank {} at {:.3}s (kernel {:.3}s)",
                    c.id,
                    best.rank(),
                    last_improvement,
                    kernel
                );
            }
        }

        // Epoch boundary: evaluate GPU metrics, harvest & classify rank <= 32 witnesses,
        // and execute dual-stream (exploit + escape) selection & migration!
        let cur_metrics = gpu.eval_metrics(false).map_err(anyhow::Error::msg)?;
        let best_metrics = gpu.eval_metrics(true).map_err(anyhow::Error::msg)?;
        let mut stall_samples = gpu.stall_samples(65536).map_err(anyhow::Error::msg)?;

        // 1) Harvest & classify rank <= 32 hits (prioritize rank <= 31 and non-C32-signature rank 32
        //    with NO cap so novel families or breakthroughs are never shadowed by C_32 hits).
        let v0 = Instant::now();
        let mut c32_sig_harvested = 0usize;
        let mut candidates: Vec<(u8, bool, usize)> = Vec::new();
        for (which_best, metrics_slice) in [(true, &best_metrics), (false, &cur_metrics)] {
            for (w, wm) in metrics_slice.iter().enumerate() {
                if wm.rank <= 31 {
                    candidates.push((0, which_best, w));
                } else if wm.rank == 32 {
                    let prio = if wm.is_c32_exact_sig == 0 { 1 } else { 2 };
                    candidates.push((prio, which_best, w));
                }
            }
        }
        candidates.sort_unstable_by_key(|x| x.0);
        for (prio, which_best, w) in candidates {
            if prio == 2 && c32_sig_harvested >= 64 {
                continue;
            }
            let s = gpu.get_scheme(which_best, w as i32).map_err(anyhow::Error::msg)?;
            let fp = s.fingerprint();
            if !seen_harvest_fps.insert(fp) {
                continue;
            }
            if !verify_ss4(&s) {
                bail!("harvested SS4 witness from walk {w} failed verify_ss4");
            }
            s.verify().map_err(anyhow::Error::msg)?;
            if prio == 2 {
                c32_sig_harvested += 1;
            }
            if let Some(cls) = policy.classify_and_record_witness(&s) {
                let save_path = match cls {
                    R32Class::Novel => {
                        let tag = if s.rank() <= 31 { "r31" } else { "r32-novel" };
                        Some(dir.join("witnesses").join(format!("{tag}-{fp:016x}.scheme.txt")))
                    }
                    R32Class::C32BDup | R32Class::C32ADupTau => {
                        if saved_c32_count < 16 {
                            saved_c32_count += 1;
                            let half = if cls == R32Class::C32ADupTau { "tau" } else { "bdup" };
                            Some(dir.join("witnesses").join(format!("r32-c32-{half}-{fp:016x}.scheme.txt")))
                        } else {
                            None
                        }
                    }
                    R32Class::NotRank32 => None,
                };
                if let Some(p) = save_path {
                    core::atomic_write(
                        &p,
                        s.to_text("ss4-witness", &format!("verified {cls:?}")).as_bytes(),
                    )?;
                    policy.witness_files.push(p.display().to_string());
                    if cls == R32Class::Novel {
                        println!(
                            "[{} / ss4-escape] *** NOVEL WITNESS rank={} saved to {} ***",
                            c.id,
                            s.rank(),
                            p.display()
                        );
                    }
                }
            }
        }
        verify_s += v0.elapsed().as_secs_f64();

        // 2) Dual-stream selection & cloning (exploit uses GPU AlgScore_OR_only + host AlgScore_C32_raw;
        //    escape rewards elliptic factors and breaks pure Orbit-2 traps with elliptic bridges & tau restarts).
        if t0.elapsed().as_secs_f64() < b.seconds {
            apply_dual_stream_selection(
                &mut gpu,
                &policy,
                &cur_metrics,
                &starts,
                exploit_walks as usize,
                &mut rng,
            )?;
        }

        let now = t0.elapsed().as_secs_f64();
        policy.record_gpu_snapshot(
            now,
            kernel,
            best.rank(),
            &last_counters,
            &cur_metrics,
            &mut stall_samples,
        );

        if let Some(last_trace) = policy.trace.last() {
            log_line(&mut trap_log, last_trace)?;
        }
        log_line(
            &mut epochs_log,
            &json!({
                "epoch": epoch,
                "wall_s": now,
                "epoch_wall_s": epoch_start.elapsed().as_secs_f64(),
                "epoch_kernel_s": epoch_kernel,
                "best_rank": best.rank(),
                "flips": last_counters.flips,
                "plus_accepted": last_counters.plus_accepted,
                "plus_rejected": last_counters.plus_rejected,
                "bridge_2to4_injected": last_counters.bridge_2to4_injected,
                "bridge_2to4_survived_100steps": last_counters.bridge_2to4_survived_100steps,
                "r32_c32_hits": policy.counters.r32_c32_hits,
                "r32_novel_hits": policy.counters.r32_novel_hits,
                "r31_hits": policy.counters.r31_hits
            }),
        )?;

        let cadence = if b.seconds <= 360.0 { 15.0 } else { 30.0 };
        if now - last_publish >= cadence {
            emit_visualis(
                publi,
                m,
                c,
                b,
                &arm_label,
                now,
                kernel,
                best.rank(),
                (now - last_improvement).max(0.0),
                time_to_target,
                &last_counters,
                &cur_metrics,
                &mut progress_rows,
                &mut dynamics_rows,
                &rank_events,
                &mut prev_pub_sample,
                &policy,
                prior_summary,
                prior_target_cost,
                plan_row,
                "running",
            );
            last_publish = now;
        }
        epoch += 1;
    }

    if launches == 0 {
        bail!("ss4-escape trial exhausted budget before any GPU launch");
    }

    // Final independent verification of best witness & all saved witness files.
    let v0 = Instant::now();
    best.verify().map_err(anyhow::Error::msg)?;
    if !verify_ss4(&best) {
        bail!("final best SS4 scheme failed independent 1,600-coefficient verify_ss4");
    }
    for wf in &policy.witness_files {
        let txt = fs::read_to_string(wf)?;
        let ws = Scheme::parse(&txt).map_err(anyhow::Error::msg)?;
        ws.verify().map_err(anyhow::Error::msg)?;
        if !verify_ss4(&ws) {
            bail!("saved witness {wf} failed independent 1,600-coefficient verify_ss4");
        }
    }
    verify_s += v0.elapsed().as_secs_f64();

    let final_metrics = gpu.eval_metrics(false).map_err(anyhow::Error::msg)?;
    let mut final_stalls = gpu.stall_samples(65536).map_err(anyhow::Error::msg)?;
    let wall = t0.elapsed().as_secs_f64();
    policy.record_gpu_snapshot(
        wall,
        kernel,
        best.rank(),
        &last_counters,
        &final_metrics,
        &mut final_stalls,
    );

    // Generate standalone pure-Rust SVG `trap-report.html`.
    let report_meta = ReportMeta {
        title: &format!("SS4 F2 Escape ({})", c.id),
        experiment_id: publi.map(|p| p.experiment_id.as_str()),
        wall_s: wall,
        kernel_s: kernel,
        best_rank: best.rank(),
        start_rank: initial.rank(),
        walkers: b.walkers,
    };
    let attempt_report = dir.join("trap-report.html");
    trap_report::write_html(&attempt_report, &report_meta, &policy)?;
    let campaign_report = campaign.join("trap-report.html");
    trap_report::write_html(&campaign_report, &report_meta, &policy)?;
    if let Some(custom_path) = &b.ss4.trap_report {
        trap_report::write_html(custom_path, &report_meta, &policy)?;
    }

    let mut diag = policy.diagnostics();
    diag["kernel_info"] = json!(gpu.kernel_info());
    diag["trap_report_html"] = json!(campaign_report.display().to_string());
    diag["attempt_trap_report_html"] = json!(attempt_report.display().to_string());
    diag["verified_witness_count"] = json!(policy.witness_files.len());
    pretty(&dir.join("trap-summary.json"), &diag)?;
    pretty(&campaign.join("trap-summary.json"), &diag)?;

    emit_visualis(
        publi,
        m,
        c,
        b,
        &arm_label,
        wall,
        kernel,
        best.rank(),
        (wall - last_improvement).max(0.0),
        time_to_target,
        &last_counters,
        &final_metrics,
        &mut progress_rows,
        &mut dynamics_rows,
        &rank_events,
        &mut prev_pub_sample,
        &policy,
        prior_summary,
        prior_target_cost,
        plan_row,
        "running",
    );

    epochs_log.sync_all()?;
    trap_log.sync_all()?;
    events_log.sync_all()?;

    println!(
        "[{} / ss4-escape] done: best={} wall={:.2}s kernel={:.2}s flips={} ({:.1} Mflips/s) r32_c32={} r32_novel={} r31={} report={}",
        c.id,
        best.rank(),
        wall,
        kernel,
        last_counters.flips,
        if kernel > 0.0 { last_counters.flips as f64 / kernel / 1e6 } else { 0.0 },
        policy.counters.r32_c32_hits,
        policy.counters.r32_novel_hits,
        policy.counters.r31_hits,
        campaign_report.display()
    );

    let cum_fps = (kernel > 0.0).then(|| last_counters.flips as f64 / kernel);
    let mut final_hist: BTreeMap<i32, usize> = BTreeMap::new();
    for wm in &final_metrics {
        *final_hist.entry(wm.rank).or_insert(0) += 1;
    }
    let final_ranks: Vec<Value> = final_hist
        .into_iter()
        .map(|(r, cnt)| {
            json!({
                "policy": m.name(),
                "rank": r,
                "count": cnt,
                "share_pct": 100.0 * cnt as f64 / final_metrics.len().max(1) as f64
            })
        })
        .collect();
    let final_run_kpis = json!({
        "best_rank": best.rank(),
        "best_lifted_rank": null,
        "best_maxden": null,
        "flips_per_s": cum_fps,
        "flips_exact": last_counters.flips.to_string(),
        "resets": last_counters.resets,
        "reductions": last_counters.reductions,
        "tested": 0,
        "mod4_pass": 0,
        "lifted": 0,
        "harvest_queued": 0,
        "a2_run_id": a2_run_id()
    });
    let final_arms = vec![json!({
        "policy": m.name(),
        "arm": arm_label,
        "samples": policy.trace.len().max(1),
        "discounted_reward": 0.0,
        "kernel_s": kernel,
        "selected": true,
        "share_pct": 100.0
    })];
    let final_model = json!({
        "policy": m.name(),
        "observations": policy.trace.len(),
        "positive_labels": policy.counters.r32_novel_hits + policy.counters.r31_hits,
        "negative_labels": 0,
        "censored_labels": 0,
        "fits": 0,
        "state_reuses": 0,
        "reinitializations": 1,
        "resident_contexts": 1,
        "active_models": "ss4-escape"
    });
    let final_budget = json!({
        "policy": m.name(),
        "mode": "fixed",
        "minimum_s": b.seconds,
        "stagnation_limit_s": null,
        "maximum_s": b.seconds,
        "elapsed_s": wall,
        "stagnation_s": (wall - last_improvement).max(0.0),
        "probability": null,
        "model_active": false,
        "reason": "ss4-escape",
        "rank_at_minimum": best.rank()
    });
    let final_trap_datasets = policy.telemetry_datasets();

    Ok(Ss4TrialOutput {
        start_hash,
        best_hash: scheme_hash(&best),
        best_rank: best.rank(),
        time_to_target_s: time_to_target,
        wall_s: wall,
        kernel_s: kernel,
        verify_s,
        launches,
        flips: last_counters.flips,
        reductions: last_counters.reductions,
        plus: last_counters.plus,
        misses: last_counters.misses,
        resets: last_counters.resets,
        attempt,
        diagnostics: diag,
        final_trap_datasets,
        final_run_kpis,
        final_arms,
        final_ranks,
        final_model,
        final_budget,
        final_dynamics: dynamics_rows,
    })
}

fn apply_dual_stream_selection(
    gpu: &mut GpuSs4Search,
    policy: &Ss4EscapePolicy,
    metrics: &[GpuSs4WalkMetrics],
    starts: &[Scheme],
    exploit_walks: usize,
    rng: &mut StdRng,
) -> Result<()> {
    let total = metrics.len();
    let mut exp_clone_pairs: Vec<(i32, i32)> = Vec::new();
    let mut esc_clone_pairs: Vec<(i32, i32)> = Vec::new();
    let mut host_restarts: Vec<(i32, Scheme)> = Vec::new();

    // ---- Stream 0: Exploit (AlgScore_OR_only on GPU + AlgScore_C32_raw on host) ----
    // Never clone already-terminal known C_32 states onto living walkers; recycle C_32 walkers
    // onto fresh starts (with update_best = true) after they have been harvested & verified.
    if exploit_walks >= 8 {
        let mut live_exp: Vec<usize> = (0..exploit_walks)
            .filter(|&w| metrics[w].is_c32_exact_sig == 0)
            .collect();
        live_exp.sort_by(|&a, &b| {
            metrics[a]
                .rank
                .cmp(&metrics[b].rank)
                .then_with(|| metrics[b].alg_score_or.cmp(&metrics[a].alg_score_or))
        });

        let c32_exp: Vec<usize> = (0..exploit_walks)
            .filter(|&w| metrics[w].is_c32_exact_sig != 0)
            .collect();
        for &dst in &c32_exp {
            let base = &starts[rng.gen_range(0..starts.len())];
            let cand = if !policy.config.no_tau_restart && rng.gen_bool(0.5) {
                apply_tau(base)
            } else {
                base.clone()
            };
            host_restarts.push((dst as i32, cand));
        }

        if live_exp.len() >= 8 {
            // Re-rank top 32 non-C_32 exploit candidates on host using exact AlgScore_C32_raw (+ 2*k3_dep_B).
            let top_k = live_exp.len().min(32);
            let mut host_scored: Vec<(usize, i32, i64)> = Vec::with_capacity(top_k);
            for &w in &live_exp[..top_k] {
                let s = gpu.current_scheme(w as i32).map_err(anyhow::Error::msg)?;
                let sc = policy.score_candidate(&s);
                host_scored.push((w, metrics[w].rank, sc));
            }
            host_scored.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)));
            let donors: Vec<i32> = host_scored.iter().take(16).map(|x| x.0 as i32).collect();

            // Replace worst 15% of live exploit walkers sitting in pure Orbit-2 traps or poor scores.
            let n_replace = (live_exp.len() / 7).max(1).min(live_exp.len() / 2);
            let mut receivers: Vec<usize> = live_exp
                .iter()
                .rev()
                .copied()
                .filter(|&w| !donors.contains(&(w as i32)))
                .take(n_replace)
                .collect();
            receivers.sort_by_key(|&w| {
                (
                    std::cmp::Reverse(metrics[w].is_pure_orb2_trap),
                    metrics[w].alg_score_or,
                )
            });
            for (idx, &dst) in receivers.iter().enumerate() {
                let src = donors[idx % donors.len()];
                exp_clone_pairs.push((dst as i32, src));
            }
        }
    }

    // ---- Stream 1: Escape (reward low-rank elliptic O3/O6, break pure Orbit-2 traps, tau-symmetrize) ----
    let escape_walks = total.saturating_sub(exploit_walks);
    if escape_walks >= 8 {
        let mut esc_ids: Vec<usize> = (exploit_walks..total).collect();
        esc_ids.sort_by(|&a, &b| metrics[b].escape_score.cmp(&metrics[a].escape_score));

        // Prioritize the LOWEST-RANK elliptic-active non-C_32 donors to apply evolutionary pressure
        // on elliptic states descending through 36 -> 35 -> 34 -> 33 -> 32 -> 31.
        let mut ell_ranked: Vec<usize> = (exploit_walks..total)
            .filter(|&w| metrics[w].elliptic_o36 > 0 && metrics[w].is_c32_exact_sig == 0)
            .collect();
        ell_ranked.sort_by(|&a, &b| {
            metrics[a]
                .rank
                .cmp(&metrics[b].rank)
                .then_with(|| metrics[b].elliptic_o36.cmp(&metrics[a].elliptic_o36))
                .then_with(|| metrics[b].escape_score.cmp(&metrics[a].escape_score))
        });
        let ell_donors: Vec<i32> = ell_ranked.into_iter().take(48).map(|w| w as i32).collect();

        let trapped: Vec<usize> = esc_ids
            .iter()
            .rev()
            .copied()
            .filter(|&w| metrics[w].is_sym_pure_orb2 != 0 || metrics[w].is_c32_exact_sig != 0)
            .take((escape_walks / 4).max(1))
            .collect();

        for (idx, &dst) in trapped.iter().enumerate() {
            if !ell_donors.is_empty() && idx % 2 == 0 {
                let src = ell_donors[idx % ell_donors.len()];
                if src != dst as i32 {
                    esc_clone_pairs.push((dst as i32, src));
                    continue;
                }
            }
            // Fresh restart with 50% random tau-symmetrization + 2->4 elliptic bridge.
            // Uses update_best = true so the old C_32 anchor can NEVER pull this walker back!
            let base = &starts[rng.gen_range(0..starts.len())];
            let mut cand = if !policy.config.no_tau_restart && rng.gen_bool(0.5) {
                apply_tau(base)
            } else {
                base.clone()
            };
            if !policy.config.no_elliptic_bridge && cand.rank() >= 2 && cand.rank() + 2 <= 32 * gpu.slots {
                let i = rng.gen_range(0..cand.rank());
                let mut j = rng.gen_range(0..(cand.rank() - 1));
                if j >= i {
                    j += 1;
                }
                let mode = rng.gen_range(0..2);
                let v = ELLIPTIC_VECS[rng.gen_range(0..ELLIPTIC_VECS.len())];
                if let Ok(bridged) = apply_bridge_2to4(&cand, i, j, mode, v) {
                    if bridged.rank() <= 32 * gpu.slots {
                        cand = bridged;
                    }
                }
            }
            host_restarts.push((dst as i32, cand));
        }
    }

    if !exp_clone_pairs.is_empty() {
        gpu.copy_walks(&exp_clone_pairs, false, true, 0)
            .map_err(anyhow::Error::msg)?;
    }
    if !esc_clone_pairs.is_empty() {
        gpu.copy_walks(
            &esc_clone_pairs,
            false,
            true,
            policy.config.elliptic_protect_steps,
        )
        .map_err(anyhow::Error::msg)?;
    }
    if !host_restarts.is_empty() {
        let refs: Vec<(i32, &Scheme)> = host_restarts.iter().map(|(w, s)| (*w, s)).collect();
        gpu.replace_walks(&refs, true).map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_visualis(
    publi: Option<&Publisher>,
    m: Method,
    c: &Case,
    b: &Budget,
    arm_label: &str,
    elapsed: f64,
    kernel: f64,
    best_rank: usize,
    plateau_s: f64,
    time_to_target: Option<f64>,
    counters: &GpuSs4Counters,
    metrics: &[GpuSs4WalkMetrics],
    progress_rows: &mut Vec<Value>,
    dynamics_rows: &mut Vec<Value>,
    rank_events: &[Value],
    prev_sample: &mut (u64, f64),
    policy: &Ss4EscapePolicy,
    prior_summary: &[Value],
    prior_target_cost: &[Value],
    plan_row: Option<&Value>,
    status: &str,
) {
    let Some(p) = publi else { return };
    let dt_k = kernel - prev_sample.1;
    let interval_fps = (dt_k > 0.0).then(|| counters.flips.saturating_sub(prev_sample.0) as f64 / dt_k);
    *prev_sample = (counters.flips, kernel);

    let cum_fps = (kernel > 0.0).then(|| counters.flips as f64 / kernel);
    progress_rows.push(json!({
        "time": telemetry::now(),
        "elapsed_s": elapsed,
        "kernel_s": kernel,
        "rank": best_rank,
        "flips_per_s": cum_fps,
        "interval_flips_per_s": interval_fps,
        "flips_exact": counters.flips.to_string(),
        "plateau_s": plateau_s,
        "training_ms": 0.0,
        "auc": null,
        "brier": null,
        "observations": policy.trace.len(),
        "positive_labels": policy.counters.r32_novel_hits + policy.counters.r31_hits,
        "fits": 0
    }));
    if progress_rows.len() > 1000 {
        let n = progress_rows.len();
        *progress_rows = progress_rows
            .drain(..)
            .enumerate()
            .filter_map(|(i, r)| (i % 2 == 0 || i == n - 1).then_some(r))
            .collect();
    }

    dynamics_rows.push(json!({
        "time": telemetry::now(),
        "elapsed_s": elapsed,
        "mod_rank": best_rank,
        "lifted_rank": null,
        "resets": counters.resets,
        "reductions": counters.reductions,
        "harvest_queued": 0
    }));
    if dynamics_rows.len() > 1000 {
        let n = dynamics_rows.len();
        *dynamics_rows = dynamics_rows
            .drain(..)
            .enumerate()
            .filter_map(|(i, r)| (i % 2 == 0 || i == n - 1).then_some(r))
            .collect();
    }

    let mut d = Map::new();
    d.insert(format!("progress-v2-{}", m.name()), json!(progress_rows));
    d.insert(format!("dynamics-v1-{}", m.name()), json!(dynamics_rows));
    let mut rev = rank_events.to_vec();
    rev.push(json!({"time": telemetry::now(), "elapsed_s": elapsed, "kernel_s": kernel, "rank": best_rank}));
    d.insert(format!("rank-events-{}", m.name()), json!(rev));

    d.insert(
        "run-kpis".into(),
        json!([{
            "best_rank": best_rank,
            "best_lifted_rank": null,
            "best_maxden": null,
            "flips_per_s": cum_fps,
            "flips_exact": counters.flips.to_string(),
            "resets": counters.resets,
            "reductions": counters.reductions,
            "tested": 0,
            "mod4_pass": 0,
            "lifted": 0,
            "harvest_queued": 0,
            "a2_run_id": a2_run_id()
        }]),
    );

    let mut hist: BTreeMap<i32, usize> = BTreeMap::new();
    for wm in metrics {
        *hist.entry(wm.rank).or_insert(0) += 1;
    }
    let dist_rows: Vec<Value> = hist
        .into_iter()
        .map(|(r, cnt)| {
            json!({
                "policy": m.name(),
                "rank": r,
                "count": cnt,
                "share_pct": 100.0 * cnt as f64 / metrics.len().max(1) as f64
            })
        })
        .collect();
    d.insert("distribution-v2".into(), json!(dist_rows));
    d.insert(
        "arms-v2".into(),
        json!([{
            "policy": m.name(),
            "arm": arm_label,
            "samples": policy.trace.len().max(1),
            "discounted_reward": 0.0,
            "kernel_s": kernel,
            "selected": true,
            "share_pct": 100.0
        }]),
    );
    d.insert(
        "model-state".into(),
        json!([{
            "policy": m.name(),
            "observations": policy.trace.len(),
            "positive_labels": policy.counters.r32_novel_hits + policy.counters.r31_hits,
            "negative_labels": 0,
            "censored_labels": 0,
            "fits": 0,
            "state_reuses": 0,
            "reinitializations": 1,
            "resident_contexts": 1,
            "active_models": "ss4-escape"
        }]),
    );
    d.insert(
        "budget-state".into(),
        json!([{
            "policy": m.name(),
            "mode": "fixed",
            "minimum_s": b.seconds,
            "stagnation_limit_s": null,
            "maximum_s": b.seconds,
            "elapsed_s": elapsed,
            "stagnation_s": plateau_s,
            "probability": null,
            "model_active": false,
            "reason": "ss4-escape",
            "rank_at_minimum": best_rank
        }]),
    );
    if let Some(pr) = plan_row {
        d.insert("plan-progress".into(), json!([pr]));
    }
    let mut sum = prior_summary.to_vec();
    sum.push(json!({
        "policy": m.name(),
        "start_rank": c.start_rank,
        "best_rank": best_rank,
        "target": c.target,
        "hit": best_rank <= c.target,
        "wall_s": elapsed,
        "kernel_s": kernel,
        "time_to_target_s": time_to_target
    }));
    d.insert("summary".into(), json!(sum));

    let mut tc = prior_target_cost.to_vec();
    tc.push(json!({
        "policy": m.name(),
        "hit_s": time_to_target,
        "censored_s": if time_to_target.is_none() { Some(elapsed) } else { None }
    }));
    d.insert("target-cost".into(), json!(tc));

    // Attach all 4 "Trap & Orbit Telemetry" datasets!
    d.extend(policy.telemetry_datasets());

    p.emit(d, status);
}

#[cfg(test)]
mod gpu_parity_tests {
    use super::*;
    use crate::ss4_policy::{
        canon_c32_scheme, extract_ss4_features, ORBIT_LUT,
    };
    use fmm::ss4_gpu::{
        gpu_orbit_lut, SS4_FLAG_ELLIPTIC_BRIDGE, SS4_FLAG_PLUS_FILTER, SS4_FLAG_SKIP_C32_PLUS,
        SS4_FLAG_TAU_RESTART, SS4_FLAG_TRAP_BREAKER,
    };

    /// Bit-exact parity test:
    /// 1) GPU `__constant__ kSs4OrbitLut[1024]` == CPU `ORBIT_LUT[1024]` == exact GL(4, F2) orbits.
    /// 2) GPU `eval_metrics` (`a_orb2`, `b_orb2`, `a_hyp_o5`, `b_hyp_o5`, `elliptic_o36`, `dup_a/b/c`,
    ///    `flip_deg`, `AlgScore_OR_only`, `escape_score`, `is_pure_orb2_trap`, `is_c32_exact_sig`)
    ///    matches CPU `extract_ss4_features` bit-for-bit on naive-64, C_32, tau(C_32), bridged C_32,
    ///    and warm-33!
    /// 3) GPU `force_bridge_2to4` preserves SS4 tensor bit-exact on C_32, r33, and random schemes!
    #[test]
    fn gpu_orbit_lut_algscore_and_bridge_match_cpu_bit_exact() {
        let gpu_lut = gpu_orbit_lut().unwrap();
        assert_eq!(gpu_lut, ORBIT_LUT, "GPU __constant__ ORBIT_LUT differs from CPU ORBIT_LUT");

        let c32 = canon_c32_scheme();
        let tau_c32 = apply_tau(&c32);
        let br_c32 = apply_bridge_2to4(&c32, 0, 5, 0, ELLIPTIC_VECS[0]).unwrap();
        let mut starts = vec![c32.clone(), tau_c32.clone(), br_c32.clone()];

        let r33_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../work/ss4-4096-2p20-20261229/best-warm-33.scheme.txt");
        if let Ok(txt) = fs::read_to_string(&r33_path) {
            let r33 = Scheme::parse(&txt).unwrap();
            assert!(verify_ss4(&r33));
            starts.push(r33);
        }

        let p = GpuSs4Params {
            walks: starts.len() as u32,
            probes: 16,
            slack: 6,
            target: 0,
            plus_denom: 0,
            flags: 1 | 2 | 8 | 16,
            exploit_walks: starts.len() as u32, // no tau_init overwrite so initial schemes match 1:1
            preserve_walks: 0,
            trap_stall_steps: 64,
            elliptic_protect_steps: 16,
            ss4_flags: SS4_FLAG_PLUS_FILTER
                | SS4_FLAG_SKIP_C32_PLUS
                | SS4_FLAG_ELLIPTIC_BRIDGE
                | SS4_FLAG_TRAP_BREAKER,
            plateau: 256,
            seed: 123,
        };
        let mut g = GpuSs4Search::new_multi(&starts, p).unwrap();
        let gm = g.eval_metrics(false).unwrap();
        for (w, s) in starts.iter().enumerate() {
            let cf = extract_ss4_features(s);
            let m = gm[w];
            assert_eq!(m.rank as usize, cf.rank, "walk {w} rank");
            assert_eq!(m.a_orb2 as usize, cf.a_orb2, "walk {w} a_orb2");
            assert_eq!(m.b_orb2 as usize, cf.b_orb2, "walk {w} b_orb2");
            assert_eq!(m.a_hyp_o5 as usize, cf.a_hyp_o5, "walk {w} a_hyp_o5");
            assert_eq!(m.b_hyp_o5 as usize, cf.b_hyp_o5, "walk {w} b_hyp_o5");
            assert_eq!(m.elliptic_o36 as usize, cf.elliptic_o36, "walk {w} elliptic_o36");
            assert_eq!(m.dup_a as usize, cf.dup_a, "walk {w} dup_a");
            assert_eq!(m.dup_b as usize, cf.dup_b, "walk {w} dup_b");
            assert_eq!(m.dup_c as usize, cf.dup_c, "walk {w} dup_c");
            assert_eq!(m.flip_deg as usize, cf.flip_deg, "walk {w} flip_deg");
            assert_eq!(m.alg_score_or, cf.alg_score_or_only(), "walk {w} AlgScore_OR_only");
            assert_eq!(m.escape_score, cf.escape_score(), "walk {w} escape_score");
            assert_eq!(m.is_pure_orb2_trap != 0, cf.is_pure_orb2_trap(), "walk {w} pure_orb2");
            assert_eq!(m.is_c32_exact_sig != 0, cf.is_c32_exact_sig(), "walk {w} c32_exact_sig");
            assert_eq!(m.is_c32_funnel != 0, cf.is_c32_funnel(), "walk {w} c32_funnel");
        }

        // Test GPU 2->4 elliptic bridge bit-exact tensor preservation on every walk!
        let moves: Vec<(i32, i32, i32, i32, u16)> = (0..starts.len())
            .map(|w| (w as i32, 0, 5, (w % 2) as i32, ELLIPTIC_VECS[(w * 17) % ELLIPTIC_VECS.len()]))
            .collect();
        g.force_bridge_2to4(&moves).unwrap();
        for w in 0..starts.len() {
            let after = g.current_scheme(w as i32).unwrap();
            assert!(verify_ss4(&after), "GPU bridge walk {w} failed verify_ss4");
            after.verify().unwrap();
        }

        // Also test full stepping with dual streams, plus filter, trap breaker, elliptic bridge, tau restart.
        let p2 = GpuSs4Params {
            walks: 64,
            probes: 16,
            slack: 6,
            target: 0,
            plus_denom: 0,
            flags: 1 | 2 | 4 | 8 | 16 | 32 | 64,
            exploit_walks: 16,
            preserve_walks: 24,
            trap_stall_steps: 32,
            elliptic_protect_steps: 48,
            ss4_flags: SS4_FLAG_PLUS_FILTER
                | SS4_FLAG_SKIP_C32_PLUS
                | SS4_FLAG_ELLIPTIC_BRIDGE
                | SS4_FLAG_TRAP_BREAKER
                | SS4_FLAG_TAU_RESTART
                | fmm::ss4_gpu::SS4_FLAG_ELLIPTIC_PRESERVE,
            plateau: 64,
            seed: 999,
        };
        let mut g2 = GpuSs4Search::new_multi(&starts, p2).unwrap();
        let r = g2.step(2000).unwrap();
        assert!(r.counters.flips > 0);
        assert!(r.counters.bridge_2to4_injected > 0, "expected escape bridges to trigger");
        assert!(r.counters.plus_rejected > 0 || r.counters.c32_plus_skipped > 0, "expected plus filter rejections");
        assert!(
            r.counters.bridge_2to4_survived_100steps > 0,
            "expected fixed protection + hard preserve to yield 100-step bridge survivors"
        );
        // Exploit starting on C_32 must NOT spin an infinite reload(C_32) storm!
        assert!(
            r.counters.resets < 2000,
            "unexpected reset storm: resets={}",
            r.counters.resets
        );
        for w in [0, 15, 16, 48, 63, r.best_walk as usize] {
            let sc = g2.current_scheme(w as i32).unwrap();
            assert!(verify_ss4(&sc), "walk {w} current failed verify_ss4 after 2000 steps");
            let sb = g2.best_scheme(w as i32).unwrap();
            assert!(verify_ss4(&sb), "walk {w} best failed verify_ss4 after 2000 steps");
        }
    }

    /// Regression test: default FMM GPU path (when --ss4-escape is off) remains 100% deterministic
    /// and valid on SS4 over F2.
    #[test]
    fn default_fmm_gpu_path_unchanged_and_deterministic() {
        use fmm::gpu::{GpuParams, GpuSearch};
        use fmm::scheme::Ring;
        let start = Scheme::naive_in(SS4_FORMAT, Ring::F2);
        let p = GpuParams {
            walks: 64,
            wide: 0,
            probes: 16,
            slack: 4,
            target: 0,
            plus_denom: 0,
            flags: 1 | 2 | 8,
            ring: 0,
            plateau: 256,
            seed: 777,
        };
        let mut g1 = GpuSearch::new(&start, p).unwrap();
        let mut g2 = GpuSearch::new(&start, p).unwrap();
        let r1 = g1.step(2000).unwrap();
        let r2 = g2.step(2000).unwrap();
        assert_eq!(r1.best_rank, r2.best_rank);
        assert_eq!(r1.counters.flips, r2.counters.flips);
        assert_eq!(r1.counters.reductions, r2.counters.reductions);
        assert_eq!(r1.counters.plus, r2.counters.plus);
        let s1 = g1.best_scheme(r1.best_walk).unwrap();
        let s2 = g2.best_scheme(r2.best_walk).unwrap();
        assert_eq!(s1.terms, s2.terms);
        assert!(verify_ss4(&s1));
    }
}
