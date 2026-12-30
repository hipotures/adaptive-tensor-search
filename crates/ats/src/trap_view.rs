//! Backward-compatible Visualis v1 "Trap & Orbit Telemetry" view for SS4 escape runs.
//! Only attached to a trial definition when `--ss4-escape` is enabled, leaving all default
//! ATS definitions untouched.

use crate::ss4_policy::{Ss4EscapePolicy, STALL_BUCKET_LABELS};
use serde_json::{json, Map, Value};

pub fn extend(d: &mut Value) {
    let count = |id: &str, label: &str| {
        json!({"id":id,"label":label,"type":"integer","domain":"discrete","quantization":1,"min":0})
    };
    let opt_int = |id: &str, label: &str| {
        json!({"id":id,"label":label,"type":"integer","domain":"discrete","quantization":1,"min":0,"nullable":true})
    };
    let pct = |id: &str, label: &str| {
        json!({"id":id,"label":label,"type":"number","unit":"%","precision":2,"min":0,"max":100})
    };
    let opt_pct = |id: &str, label: &str| {
        json!({"id":id,"label":label,"type":"number","unit":"%","precision":2,"min":0,"max":100,"nullable":true})
    };
    let frac = |id: &str, label: &str| {
        json!({"id":id,"label":label,"type":"number","precision":4,"min":0,"max":1})
    };
    let num = |id: &str, label: &str, unit: &str| {
        json!({"id":id,"label":label,"type":"number","unit":unit,"precision":3,"min":0})
    };

    let datasets = d["datasets"].as_array_mut().unwrap();
    datasets.push(json!({
        "id": "trap-kpis-v1",
        "mode": "snapshot",
        "dimensions": [
            frac("trap_r33_frac", "Pure Orbit-2 trap fraction"),
            frac("c32_funnel_frac", "C32 funnel fraction"),
            frac("elliptic_active_frac", "Elliptic-active fraction"),
            num("elliptic_factors_mean", "Mean elliptic factors", ""),
            count("plus_accepted", "Plus accepted"),
            count("plus_rejected", "Plus rejected"),
            count("c32_plus_skipped", "C32 1-plus skipped"),
            count("bridge_2to4_injected", "2->4 bridges injected"),
            count("bridge_2to4_survived_100steps", "Bridges survived 100 steps"),
            opt_pct("bridge_survival_pct", "Bridge 100-step survival (%)"),
            count("trap_breaks_bridge", "Trap breaks (bridge)"),
            count("trap_breaks_restart", "Trap breaks (restart)"),
            count("tau_restarts", "Tau restarts"),
            count("r32_c32_hits", "r32 hits in C32"),
            count("r32_novel_hits", "r32 novel hits"),
            count("r31_hits", "r31 hits"),
            opt_int("stall_p50", "Stall p50 (steps)"),
            opt_int("stall_p90", "Stall p90 (steps)"),
            opt_int("stall_p99", "Stall p99 (steps)")
        ]
    }));

    datasets.push(json!({
        "id": "trap-trace-v1",
        "mode": "snapshot",
        "dimensions": [
            {"id":"time","type":"time","domain":"temporal"},
            num("elapsed_s", "Elapsed time", "s"),
            pct("trap_r33_pct", "Pure Orbit-2 trap (%)"),
            pct("c32_funnel_pct", "C32 funnel (%)"),
            pct("elliptic_active_pct", "Elliptic active (%)"),
            pct("other_pct", "Other (%)"),
            num("elliptic_factors_mean", "Mean elliptic factors", ""),
            pct("exploit_trap_pct", "Exploit pure Orbit-2 (%)"),
            pct("exploit_c32_pct", "Exploit C32 funnel (%)"),
            pct("exploit_ell_pct", "Exploit elliptic (%)"),
            pct("escape_trap_pct", "Escape pure Orbit-2 (%)"),
            pct("escape_c32_pct", "Escape C32 funnel (%)"),
            pct("escape_ell_pct", "Escape elliptic (%)"),
            count("plus_accepted", "Plus accepted"),
            count("plus_rejected", "Plus rejected"),
            count("bridge_2to4_injected", "2->4 bridges injected"),
            count("bridge_2to4_survived_100steps", "Bridges survived 100 steps"),
            opt_pct("bridge_survival_pct", "Bridge 100-step survival (%)"),
            count("r32_c32_hits", "r32 in C32"),
            count("r32_novel_hits", "r32 novel"),
            count("r31_hits", "r31 hits")
        ]
    }));

    datasets.push(json!({
        "id": "orbit-by-rank-v1",
        "mode": "snapshot",
        "dimensions": [
            {"id":"rank","label":"Rank","type":"integer","domain":"discrete","quantization":1,"min":1},
            count("walkers", "Sampled states"),
            num("A_orb2", "Mean A_orb2", ""),
            num("B_orb2", "Mean B_orb2", ""),
            num("B_hyp_o5", "Mean B_hyp_o5", ""),
            num("elliptic_o36", "Mean elliptic_o36", ""),
            pct("elliptic_active_pct", "Elliptic active (%)"),
            pct("trap_pure_orb2_pct", "Pure Orbit-2 trap (%)")
        ]
    }));

    datasets.push(json!({
        "id": "trap-stall-hist-v1",
        "mode": "snapshot",
        "dimensions": [
            {"id":"bucket","label":"Stall steps","type":"string"},
            count("count", "Trap escapes"),
            pct("share_pct", "Share (%)")
        ]
    }));

    let widgets = d["widgets"].as_array_mut().unwrap();
    for (id, field, title) in [
        ("trap-kpi-r33", "trap_r33_frac", "Pure Orbit-2 trap frac"),
        ("trap-kpi-c32", "c32_funnel_frac", "C32 funnel frac"),
        ("trap-kpi-ell", "elliptic_active_frac", "Elliptic active frac"),
        ("trap-kpi-ell-mean", "elliptic_factors_mean", "Mean elliptic factors"),
        ("trap-kpi-br-inj", "bridge_2to4_injected", "2->4 bridges injected"),
        ("trap-kpi-br-surv", "bridge_2to4_survived_100steps", "Bridges survived 100 steps"),
        ("trap-kpi-r32-c32", "r32_c32_hits", "r32 C32 hits"),
        ("trap-kpi-r32-novel", "r32_novel_hits", "r32 novel hits"),
    ] {
        widgets.push(json!({
            "id": id,
            "kind": "kpi",
            "title": title,
            "datasets": ["trap-kpis-v1"],
            "field": field,
            "reduce": "last"
        }));
    }

    widgets.push(json!({
        "id": "trap-occupancy-overall",
        "kind": "chart",
        "title": "Trap & orbit occupancy over time (%)",
        "description": "100%-normalized population share: elliptic Orbit 3/6 at bottom (0%), pure Orbit-2 trap, C32 funnel, and other.",
        "datasets": ["trap-trace-v1"],
        "option": {
            "xAxis": {"type": "value", "name": "Wall time (s)", "min": 0},
            "yAxis": {"type": "value", "name": "Population (%)", "min": 0, "max": 100},
            "series": [
                {"type": "line", "name": "Elliptic active (O3/O6)", "stack": "occ", "areaStyle": {}, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "elliptic_active_pct"}},
                {"type": "line", "name": "Pure Orbit-2 trap", "stack": "occ", "areaStyle": {}, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "trap_r33_pct"}},
                {"type": "line", "name": "C32 funnel", "stack": "occ", "areaStyle": {}, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "c32_funnel_pct"}},
                {"type": "line", "name": "Other", "stack": "occ", "areaStyle": {}, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "other_pct"}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-streams-compare",
        "kind": "chart",
        "title": "Exploit vs escape stream occupancy (%)",
        "description": "Unstacked per-stream shares across exploit and escape (trap, C32 funnel, and elliptic Orbit 3/6).",
        "datasets": ["trap-trace-v1"],
        "option": {
            "xAxis": {"type": "value", "name": "Wall time (s)", "min": 0},
            "yAxis": {"type": "value", "name": "Stream share (%)", "min": 0, "max": 100},
            "series": [
                {"type": "line", "name": "Exploit trap", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "exploit_trap_pct"}},
                {"type": "line", "name": "Exploit C32 funnel", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "exploit_c32_pct"}},
                {"type": "line", "name": "Escape trap", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "escape_trap_pct"}},
                {"type": "line", "name": "Escape C32 funnel", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "escape_c32_pct"}},
                {"type": "line", "name": "Escape elliptic", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "escape_ell_pct"}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-orbit-by-rank",
        "kind": "chart",
        "title": "Orbit & elliptic survival by rank (36 -> 31)",
        "description": "Cumulative mean elliptic_o36 and B_hyp_o5 per visited rank alongside auto-scaled elliptic-active percentage.",
        "datasets": ["orbit-by-rank-v1"],
        "option": {
            "xAxis": {"type": "category", "name": "Rank"},
            "yAxis": [
                {"type": "value", "name": "Mean factors", "min": 0, "position": "left"},
                {"type": "value", "name": "Elliptic active (%)", "min": 0, "position": "right"}
            ],
            "series": [
                {"type": "bar", "name": "B_hyp_o5", "yAxisIndex": 0, "encode": {"x": "rank", "y": "B_hyp_o5", "tooltip": ["walkers", "A_orb2", "B_orb2", "B_hyp_o5", "elliptic_o36"]}},
                {"type": "bar", "name": "elliptic_o36", "yAxisIndex": 0, "encode": {"x": "rank", "y": "elliptic_o36"}},
                {"type": "line", "name": "Elliptic active (%)", "yAxisIndex": 1, "showSymbol": true, "encode": {"x": "rank", "y": "elliptic_active_pct"}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-plus-and-bridges",
        "kind": "chart",
        "title": "Plus filter & 2->4 bridge survival",
        "description": "Cumulative hard-filtered plus moves and injected 2->4 bridges (left) vs 100-step bridge survival rate % (right).",
        "datasets": ["trap-trace-v1"],
        "option": {
            "xAxis": {"type": "value", "name": "Wall time (s)", "min": 0},
            "yAxis": [
                {"type": "value", "name": "Cumulative transitions", "min": 0, "position": "left"},
                {"type": "value", "name": "100-step survival (%)", "min": 0, "position": "right"}
            ],
            "series": [
                {"type": "line", "name": "Plus accepted", "yAxisIndex": 0, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "plus_accepted"}},
                {"type": "line", "name": "Plus rejected", "yAxisIndex": 0, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "plus_rejected"}},
                {"type": "line", "name": "Bridges injected", "yAxisIndex": 0, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "bridge_2to4_injected"}},
                {"type": "line", "name": "Bridge 100-step survival (%)", "yAxisIndex": 1, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "bridge_survival_pct", "tooltip": ["bridge_2to4_injected", "bridge_2to4_survived_100steps", "bridge_survival_pct"]}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-stall-histogram",
        "kind": "chart",
        "title": "Trap stall steps before escape",
        "description": "Distribution of steps spent in pure Orbit-2 trap before reduction, exit, or trap-breaker intervention.",
        "datasets": ["trap-stall-hist-v1"],
        "option": {
            "xAxis": {"type": "category", "name": "Stall steps", "axisLabel": {"rotate": 35}},
            "yAxis": {"type": "value", "name": "Count", "min": 0, "minInterval": 1},
            "series": [
                {"type": "bar", "name": "Escapes", "encode": {"x": "bucket", "y": "count", "tooltip": ["bucket", "count", "share_pct"]}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-r32-hits",
        "kind": "chart",
        "title": "Rank-32 / 31 hit classification over time",
        "description": "Verified hits classified modulo GL(4, F2) x| <tau> + flips into known C32 vs novel r32 and r31.",
        "datasets": ["trap-trace-v1"],
        "option": {
            "xAxis": {"type": "value", "name": "Wall time (s)", "min": 0},
            "yAxis": {"type": "value", "name": "Verified hits", "min": 0, "minInterval": 1},
            "series": [
                {"type": "line", "step": "end", "name": "r32 in C32", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "r32_c32_hits"}},
                {"type": "line", "step": "end", "name": "r32 novel", "showSymbol": true, "encode": {"x": "elapsed_s", "y": "r32_novel_hits"}},
                {"type": "line", "step": "end", "name": "r31 hits", "showSymbol": true, "encode": {"x": "elapsed_s", "y": "r31_hits"}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-kpis-table",
        "kind": "table",
        "title": "Trap & Orbit Telemetry counters",
        "datasets": ["trap-kpis-v1"]
    }));

    widgets.push(json!({
        "id": "trap-orbit-table",
        "kind": "table",
        "title": "Orbit breakdown by rank",
        "datasets": ["orbit-by-rank-v1"]
    }));

    d["layout"].as_array_mut().unwrap().insert(
        1,
        json!({
            "title": "Trap & Orbit Telemetry",
            "panels": [
                {"title": "Trap & elliptic state", "columns": 4, "widgets": ["trap-kpi-r33", "trap-kpi-c32", "trap-kpi-ell", "trap-kpi-ell-mean"]},
                {"title": "Escape operators & hits", "columns": 4, "widgets": ["trap-kpi-br-inj", "trap-kpi-br-surv", "trap-kpi-r32-c32", "trap-kpi-r32-novel"]},
                {"title": "Dynamics & survival", "columns": 3, "widgets": ["trap-occupancy-overall", "trap-streams-compare", "trap-orbit-by-rank", "trap-plus-and-bridges", "trap-stall-histogram", "trap-r32-hits"]},
                {"title": "Detailed telemetry tables", "columns": 1, "widgets": ["trap-kpis-table", "trap-orbit-table"]}
            ]
        }),
    );
}

pub fn datasets(policy: &Ss4EscapePolicy) -> Map<String, Value> {
    let mut out = Map::new();
    let last_occ = policy.trace.last().map(|s| &s.overall);
    let c = &policy.counters;
    let br_surv_pct = (c.bridge_2to4_injected > 0)
        .then(|| 100.0 * c.bridge_2to4_survived_100steps as f64 / c.bridge_2to4_injected as f64);
    out.insert(
        "trap-kpis-v1".into(),
        json!([{
            "trap_r33_frac": last_occ.map_or(0.0, |o| o.trap_r33_frac),
            "c32_funnel_frac": last_occ.map_or(0.0, |o| o.c32_funnel_frac),
            "elliptic_active_frac": last_occ.map_or(0.0, |o| o.elliptic_active_frac),
            "elliptic_factors_mean": last_occ.map_or(0.0, |o| o.elliptic_factors_mean),
            "plus_accepted": c.plus_accepted,
            "plus_rejected": c.plus_rejected,
            "c32_plus_skipped": c.c32_plus_skipped,
            "bridge_2to4_injected": c.bridge_2to4_injected,
            "bridge_2to4_survived_100steps": c.bridge_2to4_survived_100steps,
            "bridge_survival_pct": br_surv_pct,
            "trap_breaks_bridge": c.trap_breaks_bridge,
            "trap_breaks_restart": c.trap_breaks_restart,
            "tau_restarts": c.tau_restarts,
            "r32_c32_hits": c.r32_c32_hits,
            "r32_novel_hits": c.r32_novel_hits,
            "r31_hits": c.r31_hits,
            "stall_p50": c.stall_p50,
            "stall_p90": c.stall_p90,
            "stall_p99": c.stall_p99
        }]),
    );

    let trace_rows: Vec<Value> = policy
        .trace
        .iter()
        .map(|s| {
            let surv = (s.counters.bridge_2to4_injected > 0).then(|| {
                100.0 * s.counters.bridge_2to4_survived_100steps as f64
                    / s.counters.bridge_2to4_injected as f64
            });
            json!({
                "time": s.time,
                "elapsed_s": s.elapsed_s,
                "trap_r33_pct": 100.0 * s.overall.trap_r33_frac,
                "c32_funnel_pct": 100.0 * s.overall.c32_funnel_frac,
                "elliptic_active_pct": 100.0 * s.overall.elliptic_active_frac,
                "other_pct": 100.0 * s.overall.other_frac,
                "elliptic_factors_mean": s.overall.elliptic_factors_mean,
                "exploit_trap_pct": 100.0 * s.exploit.trap_r33_frac,
                "exploit_c32_pct": 100.0 * s.exploit.c32_funnel_frac,
                "exploit_ell_pct": 100.0 * s.exploit.elliptic_active_frac,
                "escape_trap_pct": 100.0 * s.escape.trap_r33_frac,
                "escape_c32_pct": 100.0 * s.escape.c32_funnel_frac,
                "escape_ell_pct": 100.0 * s.escape.elliptic_active_frac,
                "plus_accepted": s.counters.plus_accepted,
                "plus_rejected": s.counters.plus_rejected,
                "bridge_2to4_injected": s.counters.bridge_2to4_injected,
                "bridge_2to4_survived_100steps": s.counters.bridge_2to4_survived_100steps,
                "bridge_survival_pct": surv,
                "r32_c32_hits": s.counters.r32_c32_hits,
                "r32_novel_hits": s.counters.r32_novel_hits,
                "r31_hits": s.counters.r31_hits
            })
        })
        .collect();
    out.insert("trap-trace-v1".into(), json!(trace_rows));

    let rank_rows: Vec<Value> = policy
        .latest_by_rank
        .iter()
        .map(|r| {
            json!({
                "rank": r.rank,
                "walkers": r.walkers,
                "A_orb2": r.a_orb2_mean,
                "B_orb2": r.b_orb2_mean,
                "B_hyp_o5": r.b_hyp_o5_mean,
                "elliptic_o36": r.elliptic_o36_mean,
                "elliptic_active_pct": 100.0 * r.elliptic_active_frac,
                "trap_pure_orb2_pct": 100.0 * r.trap_pure_orb2_frac
            })
        })
        .collect();
    out.insert("orbit-by-rank-v1".into(), json!(rank_rows));

    let hist_tot: u64 = c.stall_hist.iter().sum();
    let hist_rows: Vec<Value> = STALL_BUCKET_LABELS
        .iter()
        .enumerate()
        .map(|(i, label)| {
            let cnt = c.stall_hist[i];
            let share = if hist_tot > 0 {
                100.0 * cnt as f64 / hist_tot as f64
            } else {
                0.0
            };
            json!({"bucket": label, "count": cnt, "share_pct": share})
        })
        .collect();
    out.insert("trap-stall-hist-v1".into(), json!(hist_rows));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::Method;
    use crate::ss4_policy::{
        RankOrbitSummary, Ss4EscapeConfig, Ss4EscapePolicy, StreamOccupancy, TrapCounters,
        TrapTraceSample,
    };
    use crate::telemetry;

    #[test]
    fn trap_view_validates_against_mv_protocol() {
        let mut def = telemetry::definition("ss4-trap-test", "SS4 Escape Telemetry Test", &[Method::Static]);
        extend(&mut def);
        mv_protocol::validate_definition(&def).unwrap();

        let mut cfg = Ss4EscapeConfig::default();
        cfg.ss4_escape = true;
        let mut pol = Ss4EscapePolicy::new(cfg);
        let mut counters = TrapCounters::default();
        counters.plus_accepted = 120;
        counters.plus_rejected = 340;
        counters.bridge_2to4_injected = 50;
        counters.bridge_2to4_survived_100steps = 12;
        counters.r32_c32_hits = 3;
        counters.stall_hist[3] = 10;
        counters.stall_hist[6] = 20;
        counters.stall_p50 = Some(128);
        counters.stall_p90 = Some(480);
        counters.stall_p99 = Some(512);
        pol.counters = counters.clone();
        pol.trace.push(TrapTraceSample {
            time: telemetry::now(),
            elapsed_s: 30.0,
            kernel_s: 28.5,
            best_rank: 32,
            flips_per_s: 500_000_000.0,
            overall: StreamOccupancy {
                walkers: 4096,
                trap_r33_frac: 0.45,
                c32_funnel_frac: 0.25,
                elliptic_active_frac: 0.25,
                other_frac: 0.05,
                elliptic_factors_mean: 1.4,
            },
            exploit: StreamOccupancy {
                walkers: 1024,
                trap_r33_frac: 0.30,
                c32_funnel_frac: 0.70,
                elliptic_active_frac: 0.0,
                other_frac: 0.0,
                elliptic_factors_mean: 0.0,
            },
            escape: StreamOccupancy {
                walkers: 3072,
                trap_r33_frac: 0.50,
                c32_funnel_frac: 0.10,
                elliptic_active_frac: 0.33,
                other_frac: 0.07,
                elliptic_factors_mean: 1.86,
            },
            counters,
        });
        pol.latest_by_rank.push(RankOrbitSummary {
            rank: 33,
            walkers: 1200,
            a_orb2_mean: 31.2,
            b_orb2_mean: 30.1,
            b_hyp_o5_mean: 1.1,
            elliptic_o36_mean: 0.65,
            elliptic_active_frac: 0.22,
            trap_pure_orb2_frac: 0.54,
        });

        let ds = datasets(&pol);
        let m = json!({
            "protocol_version": 1,
            "experiment_id": "ss4-trap-test",
            "measurement_id": "m001",
            "definition_version": 1,
            "observed_at": telemetry::now(),
            "status": "running",
            "datasets": ds
        });
        mv_protocol::validate_measurement(&m, &def).unwrap();
    }
}
