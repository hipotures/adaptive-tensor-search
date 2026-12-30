//! Backward-compatible Visualis v1 "Trap & Orbit Telemetry" view for SS4 escape runs.
//! Only attached to a trial definition when `--ss4-escape` is enabled, leaving all default
//! ATS definitions untouched.

use crate::ss4_policy::{Ss4EscapePolicy, STALL_BUCKET_LABELS};
use serde_json::{json, Map, Value};

pub fn extend(d: &mut Value) {
    let count = |id: &str, label: &str| json!({"id":id,"label":label,"type":"integer","domain":"discrete","quantization":1,"min":0});
    let opt_int = |id: &str, label: &str| json!({"id":id,"label":label,"type":"integer","domain":"discrete","quantization":1,"min":0,"nullable":true});
    let pct = |id: &str, label: &str| json!({"id":id,"label":label,"type":"number","unit":"%","precision":2,"min":0,"max":100});
    let opt_pct = |id: &str, label: &str| json!({"id":id,"label":label,"type":"number","unit":"%","precision":2,"min":0,"max":100,"nullable":true});
    let frac = |id: &str, label: &str| json!({"id":id,"label":label,"type":"number","precision":4,"min":0,"max":1});
    let num = |id: &str, label: &str, unit: &str| json!({"id":id,"label":label,"type":"number","unit":unit,"precision":3,"min":0});

    let datasets = d["datasets"].as_array_mut().unwrap();
    datasets.push(json!({
        "id": "trap-kpis-v2",
        "mode": "snapshot",
        "dimensions": [
            frac("trap_r33_frac", "Pure Orbit-2 trap fraction"),
            frac("c32_funnel_frac", "C32 heuristic fraction"),
            frac("elliptic_active_frac", "Elliptic-active fraction"),
            num("elliptic_factors_mean", "Mean elliptic factors", ""),
            count("plus_accepted", "Plus accepted"),
            count("plus_rejected", "Plus rejected"),
            count("c32_plus_skipped", "C32 1-plus skipped"),
            count("bridge_2to4_injected", "2->4 bridges injected"),
            count("bridge_2to4_survived_100steps", "Bridges with E for 100 iterations"),
            opt_pct("bridge_survival_pct", "Continuous E / injected (%)"),
            count("trap_breaks_bridge", "Trap breaks (bridge)"),
            count("trap_breaks_restart", "Trap breaks (restart)"),
            count("tau_restarts", "Tau restarts"),
            count("r32_c32_hits", "r32 hits in C32"),
            count("r32_novel_hits", "r32 outside C32"),
            count("r31_hits", "r31 hits"),
            opt_int("stall_p50", "Stall p50 (steps)"),
            opt_int("stall_p90", "Stall p90 (steps)"),
            opt_int("stall_p99", "Stall p99 (steps)")
        ]
    }));

    datasets.push(json!({
        "id": "trap-trace-v2",
        "mode": "snapshot",
        "dimensions": [
            {"id":"time","type":"time","domain":"temporal"},
            num("elapsed_s", "Elapsed time", "s"),
            pct("trap_r33_pct", "Pure Orbit-2 trap (%)"),
            pct("c32_funnel_pct", "C32 heuristic (%)"),
            pct("elliptic_active_pct", "Elliptic active (%)"),
            pct("other_pct", "Other (%)"),
            num("elliptic_factors_mean", "Mean elliptic factors", ""),
            pct("exploit_trap_pct", "Exploit pure Orbit-2 (%)"),
            pct("exploit_c32_pct", "Exploit C32 heuristic (%)"),
            pct("exploit_ell_pct", "Exploit elliptic (%)"),
            pct("escape_trap_pct", "Escape pure Orbit-2 (%)"),
            pct("escape_c32_pct", "Escape C32 heuristic (%)"),
            pct("escape_ell_pct", "Escape elliptic (%)"),
            count("plus_accepted", "Plus accepted"),
            count("plus_rejected", "Plus rejected"),
            count("bridge_2to4_injected", "2->4 bridges injected"),
            count("bridge_2to4_survived_100steps", "Bridges with E for 100 iterations"),
            opt_pct("bridge_survival_pct", "Continuous E / injected (%)"),
            count("r32_c32_hits", "r32 in C32"),
            count("r32_novel_hits", "r32 outside C32"),
            count("r31_hits", "r31 hits")
        ]
    }));

    datasets.push(json!({
        "id": "orbit-by-rank-v2",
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
        "id": "trap-stall-hist-v2",
        "mode": "snapshot",
        "dimensions": [
            {"id":"bucket","label":"Stall steps","type":"string"},
            count("count", "Completed stalls"),
            pct("share_pct", "Share (%)")
        ]
    }));

    datasets.push(json!({
        "id":"ss4-flow-v1", "mode":"snapshot", "dimensions":[
            {"id":"stream","label":"Stream","type":"string"},
            count("omitted","Records omitted"),count("episodes","All E34 entries"),count("open34","Still in E34"),count("interrupted34","Host E34 exits"),
            count("seed34","Started at E34"),count("cloned34","Cloned into E34"),count("restart34","Replaced into E34"),
            count("bridge34","Bridged into E34"),count("reload34","Reloaded into E34"),count("natural34","Other moves into E34"),
            count("rejected_plus","Guarded plus rejected"),count("trap_reloads","Trap reloads"),
            count("measured100","Observed at 100"),count("present100","E at 100"),count("vector100","Same vector at 100"),
            count("pending","Bridges pending"),count("censored","Interrupted before 100"),
            count("walkers","Walkers"),count("active","Currently elliptic"),
            count("enter34","E34 entries incl. reload"),count("down33","E34 to E33"),
            count("down32","E34 to E32"),count("down_target","E34 to length ≤31"),
            count("lost34","E34 lost E"),count("up34","E34 up with E"),count("reset34","E34 reloads"),
            count("rejected","Rejected by guard"),count("injected","Kernel bridges"),
            count("continuous100","Continuous E for 100 iterations"),count("lost_bridge","Lost E before 100"),
            count("reloaded","Kernel reloads"),count("hard_violations","Hard guard violations")
        ]
    }));
    datasets.push(json!({
        "id":"ss4-discovery-v1","mode":"snapshot","dimensions":[
            count("examined","E33 probes"),count("classes","Distinct probed GL / tau classes"),count("closed","Closed components"),
            count("records","Verified records"), count("dropped","Records omitted"),
            opt_pct("pivot_pct","E33 pivot rate"),
            count("elliptic33","Captured E33"), count("pivot33","E33 pivot to C32"),
            count("unresolved33","E33 unresolved"), count("outside","Outside C32 at 32"),
            count("target","Length ≤31"),count("clones","Host clones"),count("restarts","Host replacements")
        ]
    }));
    let widgets = d["widgets"].as_array_mut().unwrap();
    for (id, field, title) in [
        ("trap-kpi-r33", "trap_r33_frac", "Pure Orbit-2 trap frac"),
        ("trap-kpi-c32", "c32_funnel_frac", "C32 heuristic frac"),
        (
            "trap-kpi-ell",
            "elliptic_active_frac",
            "Elliptic active frac",
        ),
        (
            "trap-kpi-ell-mean",
            "elliptic_factors_mean",
            "Mean elliptic factors",
        ),
        (
            "trap-kpi-br-inj",
            "bridge_2to4_injected",
            "2->4 bridges injected",
        ),
        (
            "trap-kpi-br-surv",
            "bridge_2to4_survived_100steps",
            "Bridges with E for 100 iterations",
        ),
        ("trap-kpi-r32-c32", "r32_c32_hits", "r32 C32 hits"),
        ("trap-kpi-r32-novel", "r32_novel_hits", "r32 outside C32"),
    ] {
        widgets.push(json!({
            "id": id,
            "kind": "kpi",
            "title": title,
            "datasets": ["trap-kpis-v2"],
            "field": field,
            "reduce": "last"
        }));
    }

    widgets.push(json!({
        "id": "trap-occupancy-overall",
        "kind": "chart",
        "title": "Trap & orbit occupancy over time (%)",
        "description": "Each line shows its own population share at the epoch boundary.",
        "datasets": ["trap-trace-v2"],
        "option": {
            "xAxis": {"type": "value", "name": "Wall time (s)", "min": 0},
            "yAxis": {"type": "value", "name": "Population (%)", "min": 0, "max": 100},
            "series": [
                {"type": "line", "name": "Elliptic active (O3/O6)", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "elliptic_active_pct"}},
                {"type": "line", "name": "Pure Orbit-2 trap", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "trap_r33_pct"}},
                {"type": "line", "name": "C32 heuristic", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "c32_funnel_pct"}},
                {"type": "line", "name": "Other", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "other_pct"}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-streams-compare",
        "kind": "chart",
        "title": "Exploit vs escape stream occupancy (%)",
        "description": "Unstacked per-stream shares across exploit and escape (trap, C32 heuristic, and elliptic Orbit 3/6).",
        "datasets": ["trap-trace-v2"],
        "option": {
            "xAxis": {"type": "value", "name": "Wall time (s)", "min": 0},
            "yAxis": {"type": "value", "name": "Stream share (%)", "min": 0, "max": 100},
            "series": [
                {"type": "line", "name": "Exploit trap", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "exploit_trap_pct"}},
                {"type": "line", "name": "Exploit C32 heuristic", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "exploit_c32_pct"}},
                {"type": "line", "name": "Escape trap", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "escape_trap_pct"}},
                {"type": "line", "name": "Escape C32 heuristic", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "escape_c32_pct"}},
                {"type": "line", "name": "Escape elliptic", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "escape_ell_pct"}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-orbit-by-rank",
        "kind": "chart",
        "title": "Orbit & elliptic occupancy by length (36 -> 31)",
        "description": "Cumulative mean elliptic_o36 and B_hyp_o5 per visited rank alongside auto-scaled elliptic-active percentage.",
        "datasets": ["orbit-by-rank-v2"],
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
        "description": "Cumulative hard-filtered plus moves and injected 2->4 bridges (left) vs percentage with all injections that retained E through 100 iterations (right, includes pending and interrupted injections in the denominator).",
        "datasets": ["trap-trace-v2"],
        "option": {
            "xAxis": {"type": "value", "name": "Wall time (s)", "min": 0},
            "yAxis": [
                {"type": "value", "name": "Cumulative transitions", "min": 0, "position": "left"},
                {"type": "value", "name": "Continuous E / injected (%)", "min": 0, "position": "right"}
            ],
            "series": [
                {"type": "line", "name": "Plus accepted", "yAxisIndex": 0, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "plus_accepted"}},
                {"type": "line", "name": "Plus rejected", "yAxisIndex": 0, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "plus_rejected"}},
                {"type": "line", "name": "Bridges injected", "yAxisIndex": 0, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "bridge_2to4_injected"}},
                {"type": "line", "name": "Continuous E / injected (%)", "yAxisIndex": 1, "showSymbol": false, "encode": {"x": "elapsed_s", "y": "bridge_survival_pct", "tooltip": ["bridge_2to4_injected", "bridge_2to4_survived_100steps", "bridge_survival_pct"]}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-stall-histogram",
        "kind": "chart",
        "title": "Trap stall steps before escape",
        "description": "Distribution of steps under the stream-specific stall heuristic before reduction, exit, or trap-breaker intervention.",
        "datasets": ["trap-stall-hist-v2"],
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
        "datasets": ["trap-trace-v2"],
        "option": {
            "xAxis": {"type": "value", "name": "Wall time (s)", "min": 0},
            "yAxis": {"type": "value", "name": "Verified hits", "min": 0, "minInterval": 1},
            "series": [
                {"type": "line", "step": "end", "name": "r32 in C32", "showSymbol": false, "encode": {"x": "elapsed_s", "y": "r32_c32_hits"}},
                {"type": "line", "step": "end", "name": "r32 outside C32", "showSymbol": true, "encode": {"x": "elapsed_s", "y": "r32_novel_hits"}},
                {"type": "line", "step": "end", "name": "r31 hits", "showSymbol": true, "encode": {"x": "elapsed_s", "y": "r31_hits"}}
            ]
        }
    }));

    widgets.push(json!({
        "id": "trap-kpis-table",
        "kind": "table",
        "title": "Trap & Orbit Telemetry counters",
        "datasets": ["trap-kpis-v2"]
    }));

    widgets.push(json!({
        "id": "trap-orbit-table",
        "kind": "table",
        "title": "Orbit breakdown by rank",
        "datasets": ["orbit-by-rank-v2"]
    }));

    for (id, ds, title) in [
        (
            "ss4-flow-table",
            "ss4-flow-v1",
            "Cumulative transitions and current occupancy",
        ),
        (
            "ss4-discovery-table",
            "ss4-discovery-v1",
            "Verified event samples and capture limits",
        ),
    ] {
        widgets.push(json!({"id":id,"kind":"table","title":title,"datasets":[ds]}));
    }
    for (id, title, fields) in [
        (
            "ss4-steps",
            "Elliptic 34 reductions by stream",
            [
                ("down33", "To E33"),
                ("down32", "To E32"),
                ("down_target", "To ≤31"),
            ],
        ),
        (
            "ss4-horizon",
            "Bridge checks at 100 iterations",
            [
                ("continuous100", "Continuous E"),
                ("present100", "E at 100"),
                ("vector100", "Injected vector at 100"),
            ],
        ),
        (
            "ss4-observed",
            "Kernel bridge follow-up",
            [
                ("measured100", "Observed"),
                ("pending", "Pending"),
                ("censored", "Interrupted"),
            ],
        ),
        (
            "ss4-balance",
            "Elliptic 34 episodes",
            [
                ("episodes", "All entries"),
                ("open34", "Still active"),
                ("interrupted34", "Host interruptions"),
            ],
        ),
        (
            "ss4-entry",
            "Moves that enter elliptic 34",
            [
                ("natural34", "Flip, group or plus"),
                ("bridge34", "Bridge"),
                ("reload34", "Kernel reload"),
            ],
        ),
        (
            "ss4-exits",
            "Other exits from elliptic 34",
            [
                ("lost34", "Lost E"),
                ("up34", "Increased length with E"),
                ("reset34", "Kernel reload"),
            ],
        ),
    ] {
        let series: Vec<_> = fields
            .iter()
            .map(|(field, name)| {
                json!({
                    "type":"bar","datasetIndex":0,"name":name,"encode":{"x":"stream","y":field}
                })
            })
            .collect();
        widgets.push(json!({"id":id,"kind":"chart","title":title,
            "description":"Settled kernel transitions. E means at least one elliptic factor. Host replacements are separate.",
            "datasets":["ss4-flow-v1"],"option":{
                "xAxis":{"type":"category","name":"Stream"},"yAxis":{"type":"value","name":"Transitions","min":0},
                "series":series
            }
        }));
    }
    d["layout"].as_array_mut().unwrap().insert(
        1,
        json!({
            "title": "Trap & Orbit Telemetry",
            "panels": [
                {"title": "Trap & elliptic state", "columns": 4, "widgets": ["trap-kpi-r33", "trap-kpi-c32", "trap-kpi-ell", "trap-kpi-ell-mean"]},
                {"title": "Escape operators & hits", "columns": 4, "widgets": ["trap-kpi-br-inj", "trap-kpi-br-surv", "trap-kpi-r32-c32", "trap-kpi-r32-novel"]},
                {"title":"Elliptic 34 transitions","columns":2,"widgets":["ss4-steps","ss4-exits","ss4-horizon","ss4-observed","ss4-balance","ss4-entry"]},
                {"title":"Structural analysis","columns":1,"widgets":["ss4-discovery-table","ss4-flow-table"]},
                {"title": "Dynamics & survival", "columns": 3, "widgets": ["trap-occupancy-overall", "trap-streams-compare", "trap-orbit-by-rank", "trap-plus-and-bridges", "trap-stall-histogram", "trap-r32-hits"]},
                {"title": "Detailed telemetry tables", "columns": 1, "widgets": ["trap-kpis-table", "trap-orbit-table"]}
            ]
        }),
    );
}

/// Only enabled for the comparison. A snapshot holds every epoch, even
/// when Visualis receives a coarser series of immutable measurements.
pub fn extend_routing(d: &mut Value, trace_origins: bool, mix: bool, coupled: bool) {
    let mut dims = vec![
        json!({"id":"time","label":"Time","type":"time"}),
        json!({"id":"elapsed_s","label":"Elapsed","type":"number","unit":"s","min":0}),
    ];
    for (field, title) in [
        ("classes", "All confirmed classes"),
        ("total", "Enumerated family"),
        ("control", "Control classes"),
        ("redirect", "Redirect classes"),
        ("unresolved", "All unresolved classes"),
        ("u_control", "Control unresolved"),
        ("u_redirect", "Redirect unresolved"),
        ("arr_control", "Control arrivals"),
        ("arr_redirect", "Redirect arrivals"),
        ("to34", "Restarts at E34"),
        ("to35", "All E35 restarts"),
        ("linked35", "Linked E35 restarts"),
        ("shifted", "All shifts"),
        ("full_shifts", "Ten-term shifts"),
        ("half_shifts", "Five-term shifts"),
        ("shift_completed", "Reached full neighbor after partial shift"),
        ("shift_kept", "Returned with imposed set"),
        ("shift_other", "Returned outside predicted sets"),
        ("single", "Single E34 expansions"),
        ("core_restored", "All original isolated terms restored"),
        ("core_changed", "At least one original isolated term changed"),
        ("trace_one_restored", "All 16 original trace-one terms present"),
        ("trace_one_changed", "At least one original trace-one term missing"),
        ("trace_one_kept", "At least one new trace-one term retained"),
        ("mix_pending", "Awaiting next E33"),
        ("fresh", "Fresh starts"),
        ("promoted", "Extra continuations"),
        ("detached", "Best witnesses retained"),
        ("blocked", "Redirects blocked by best"),
        ("soft_redirects", "Soft redirects"),
        ("preserve_redirects", "Preserve redirects"),
        ("linked34", "Verified E34 origins"),
        ("mixed", "Pivot expansions"),
        ("mix_none", "No eligible expansion"),
        ("mix_cap", "Chain limit"),
        ("mix_same", "Same class"),
        ("mix_different", "Different known class"),
        ("mix_unresolved", "Unresolved"),
        ("mix_interrupted", "Changed generation"),
        ("origin_flip", "Flip"),
        ("origin_group", "Group"),
        ("origin_plus", "Plus"),
        ("origin_bridge", "Bridge"),
        ("origin_reload", "Reload"),
        ("origin_host", "Host"),
        ("lag2", "0–2 steps"),
        ("lag16", "3–16 steps"),
        ("lag256", "17–256 steps"),
        ("lag_long", "257+ steps"),
    ] {
        dims.push(json!({"id":field,"label":title,"type":"integer","domain":"discrete","min":0,"quantization":1}));
    }
    let ds = "ss4-classes-v2";
    d["datasets"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id":ds,"mode":"snapshot","dimensions":dims}));
    let w = d["widgets"].as_array_mut().unwrap();
    for (field, title) in [
        ("classes", "Known classes / 1,845"),
        ("unresolved", "Unresolved classes"),
        ("control", "Control classes"),
        ("redirect", "Redirect classes"),
    ] {
        w.push(json!({"id":format!("e33-{field}"),"kind":"kpi","title":title,"datasets":[ds],"field":field,"reduce":"last"}));
    }
    for (id, title, unit, desc, fields) in [
        (
            "e33-coverage",
            "Distinct E33 classes with a verified pivot to C32",
            "Classes",
            "Full terms modulo GL(4,2) and transpose. All includes exploit. The reference line counts this inverse-pivot family only.",
            vec![
                ("total", "Family size"),
                ("classes", "All"),
                ("control", "Control"),
                ("redirect", "Redirect"),
            ],
        ),
        (
            "e33-other",
            "E33 classes without a certified pivot",
            "Classes",
            "No certificate found by the triplet test. These are leads for replay, not verified new bounds.",
            vec![
                ("unresolved", "All"),
                ("u_control", "Control"),
                ("u_redirect", "Redirect"),
            ],
        ),
        (
            "e33-entries",
            "Verified E33 arrivals",
            "Arrivals",
            "Cumulative arrivals including revisits. Control and redirect each use half of soft and preserve walkers.",
            vec![("arr_control", "Control"), ("arr_redirect", "Redirect")],
        ),
        (
            "e33-records",
            "Local best at confirmed returns",
            "Events",
            "Each saved witness was verified before replacing the local restart anchor. Repeated witnesses are counted per redirect.",
            vec![
                ("blocked", "Blocked by best"),
                ("detached", "Saved before redirect"),
            ],
        ),
        (
            "e33-streams",
            "Redirects by protection policy",
            "Redirects",
            "Actual replacements in the redirect arm. Both streams have 768 slots in the 4096-walker comparison with a 75% escape fraction and a 50% preserve fraction.",
            vec![
                ("soft_redirects", "Soft"),
                ("preserve_redirects", "Preserve"),
            ],
        ),
        (
            "mix-actions",
            "Pivot expansion and fallback",
            "Actions",
            "Mix the pivot locally or shift selected isolated terms and refactor the slice. Use a donor after eight consecutive moves or if the local screen rejects all candidates.",
            vec![
                ("mixed", "All mixed starts"),
                ("mix_none", "No candidate"),
                ("mix_cap", "Chain limit"),
            ],
        ),
        (
            "mix-trace",
            "Did the 16 trace-one terms change at the next E33?",
            "Matched returns",
            "Same slot and generation in fixed coordinates. Count a change when an original isolated trace-one term is missing. Retention counts a newly shifted trace-one term still isolated on return. The two counts can overlap.",
            vec![
                ("trace_one_restored", "All 16 present"),
                ("trace_one_changed", "Original missing"),
                ("trace_one_kept", "Shifted term retained"),
            ],
        ),
        (
            "mix-core",
            "Original isolated terms at next E33",
            "Starts",
            "Compare all 26 isolated terms at the next E33 on this slot without a generation change. The full neighbor shifts all ten traceless terms. Other excludes both endpoints and the imposed set. Pending means no later E33 yet.",
            vec![
                ("core_restored", "Original set"),
                ("core_changed", "Changed (total)"),
                ("shift_completed", "Ten-term neighbor"),
                ("shift_kept", "Imposed set"),
                ("shift_other", "Other set after shift"),
                ("mix_pending", "Pending"),
            ],
        ),
        (
            "mix-depth",
            "Restart method and length",
            "Starts",
            if coupled {
                "Two slices share one translated trace-one term. The replacement uses bases of sizes 3 and 4 and must pass the short reduction screen."
            } else {
                "Partial and full shifts both refactor the common slice in a rank-five basis. All methods use the short reduction screen."
            },
            if coupled {
                vec![("shifted", "Coupled shifts to E35")]
            } else {
                vec![("single", "Single to E34"), ("linked35", "Linked to E35"), ("full_shifts", "Ten terms to E35"), ("half_shifts", "Five terms to E35")]
            },
        ),
        (
            "mix-outcomes",
            "Next E33 arrival after expansion",
            "Arrivals",
            "Only the next E33 on the same slot is counted. A generation change prevents attribution. Slots without a subsequent arrival are pending.",
            vec![
                ("mix_same", "Same class"),
                ("mix_different", "Different known class"),
                ("mix_unresolved", "Unresolved"),
                ("mix_interrupted", "Generation changed"),
            ],
        ),
        (
            "e33-origins",
            "How each E34 episode started",
            "Exits to E33",
            "Verified origins on direct E34 to E33 exits across all walkers, independent of the capped E34 sample. Host includes starts, clones and replacements.",
            vec![
                ("origin_flip", "Flip"),
                ("origin_group", "Group"),
                ("origin_plus", "Plus"),
                ("origin_bridge", "Bridge"),
                ("origin_reload", "Reload"),
                ("origin_host", "Host"),
            ],
        ),
        (
            "e33-lags",
            "Steps from entering E34 to reaching E33",
            "Exits to E33",
            "Cumulative counts by iteration difference within one continuous E34 episode. A step may contain multiple operations.",
            vec![
                ("lag2", "0–2"),
                ("lag16", "3–16"),
                ("lag256", "17–256"),
                ("lag_long", "257+"),
            ],
        ),
        (
            "e33-actions",
            "Actions after a confirmed return",
            "Actions",
            "Treatment only. Known returns fund new continuations of unresolved classes when available.",
            vec![
                ("to34", "E34 restart"),
                ("to35", "E35 restart"),
                ("fresh", "Fresh bridge"),
                ("promoted", "Unresolved continuation"),
            ],
        ),
    ] {
        if !mix && id.starts_with("mix-") {
            continue;
        }
        if !trace_origins && matches!(id, "e33-origins" | "e33-lags") {
            continue;
        }
        let series: Vec<_> = fields
            .iter()
            .enumerate()
            .map(|(i, (key, name))| {
                json!({
                   "type":"line","datasetIndex":0,"name":name,"showSymbol":false,"step":"end",
                   "lineStyle":{"type":if i==0{"dashed"}else if i==1{"dotted"}else{"solid"}},
                   "encode":{"x":"elapsed_s","y":key}
                })
            })
            .collect();
        w.push(
            json!({"id":id,"kind":"chart","title":title,"description":desc,"datasets":[ds],
         "option":{"xAxis":{"type":"value","name":"Elapsed (s)","min":0},
                   "yAxis":{"type":"value","name":unit,"min":0,"minInterval":1},"series":series}}),
        );
    }
    d["layout"].as_array_mut().unwrap().insert(0,json!({
        "title":"SS4 · E33 class discovery",
        "panels":[
           {"title":"Unique classes · GL(4,2) and transpose","columns":4,"widgets":["e33-classes","e33-unresolved","e33-control","e33-redirect"]},
           {"title":"Cumulative class coverage","columns":2,"widgets":["e33-coverage","e33-other"]},
           {"title":"Witness retention and redirects","columns":2,"widgets":["e33-records","e33-streams"]},
           {"title":"Walker routing","columns":2,"widgets":["e33-entries","e33-actions"]}
        ]
    }));
    if mix {
        d["layout"][0]["panels"].as_array_mut().unwrap().insert(
            2,json!({"title":"Redirect · pivot expansion","columns":2,"widgets":["mix-core","mix-depth","mix-actions","mix-outcomes"]})
        );
        d["layout"][0]["panels"].as_array_mut().unwrap().insert(
            1,json!({"title":"Redirect · trace-one terms","columns":1,"widgets":["mix-trace"]})
        );
    }
    if trace_origins {
        d["layout"][0]["panels"].as_array_mut().unwrap().insert(
            2,
            json!({
                "title":"Direct E34 → E33 exits · verified episode origins",
                "columns":2,"widgets":["e33-origins","e33-lags"]
            }),
        );
    }
}

pub fn extend_trace_guard(d: &mut Value) {
    let ds = "ss4-trace-guard-v1";
    let mut dims = vec![json!({"id":"elapsed_s","label":"Elapsed","type":"number","unit":"s","min":0})];
    for (id, title, unit, fields) in [
        ("guard-exits", "Protection of shifted trace-one terms", "Windows", vec![
            ("started", "Started"), ("affected", "With a veto"), ("expired", "Expired"),
            ("returned", "E33 under protection"), ("low", "Length ≤32"), ("interrupted", "Reset or replaced"),
        ]),
        ("guard-vetoes", "Moves rejected by trace protection", "Moves", vec![("vetoes", "Additional vetoes")]),
    ] {
        let mut lines = Vec::new();
        for (field, label) in fields {
            dims.push(json!({"id":field,"label":label,"type":"integer","domain":"discrete","min":0,"quantization":1}));
            lines.push(json!({"name":label,"type":"line","datasetIndex":0,"step":"end","showSymbol":false,
                "encode":{"x":"elapsed_s","y":field}}));
        }
        d["widgets"].as_array_mut().unwrap().push(json!({
            "id":id,"kind":"chart","datasets":[ds],"title":title,
            "description":"Redirect only. Vetoes count moves allowed by the elliptic rule. Counts update when each window closes.",
            "option":{"xAxis":{"type":"value","name":"Elapsed (s)","min":0},
            "yAxis":{"type":"value","name":unit,"min":0,"minInterval":1},"series":lines}
        }));
    }
    d["datasets"].as_array_mut().unwrap().push(json!({"id":ds,"mode":"snapshot","dimensions":dims}));
    d["layout"][0]["panels"].as_array_mut().unwrap().insert(2, json!({
        "title":"Redirect · temporary protection","columns":2,"widgets":["guard-exits","guard-vetoes"]
    }));
}

pub fn datasets(policy: &Ss4EscapePolicy) -> Map<String, Value> {
    let mut out = Map::new();
    let last_occ = policy.trace.last().map(|s| &s.overall);
    let c = &policy.counters;
    let br_surv_pct = (c.bridge_2to4_injected > 0)
        .then(|| 100.0 * c.bridge_2to4_survived_100steps as f64 / c.bridge_2to4_injected as f64);
    out.insert(
        "trap-kpis-v2".into(),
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
    out.insert("trap-trace-v2".into(), json!(trace_rows));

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
    out.insert("orbit-by-rank-v2".into(), json!(rank_rows));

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
    let d = &policy.discovery;
    if let Some(stats) = &d.routing {
        out.insert("ss4-classes-v2".into(), json!(&stats.history));
        if let Some(g) = &stats.guard {
            out.insert("ss4-trace-guard-v1".into(), json!(&g.history));
        }
    }
    out.insert("ss4-flow-v1".into(), json!(&d.stream_rows));
    out.insert(
        "ss4-discovery-v1".into(),
        json!([{
            "examined":d.examined33,"classes":d.classes33,"closed":d.closed33,
            "records":d.captured,"dropped":d.dropped.iter().sum::<u64>(),
            "pivot_pct":(d.elliptic33>0).then(||100.0*d.pivot33 as f64/d.elliptic33 as f64),
            "elliptic33":d.elliptic33,"pivot33":d.pivot33,"unresolved33":d.unresolved33,
            "outside":d.outside_c32,"target":d.target,"clones":d.clones,"restarts":d.host_restarts
        }]),
    );
    out.insert("trap-stall-hist-v2".into(), json!(hist_rows));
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
        let mut def = telemetry::definition(
            "ss4-trap-test",
            "SS4 Escape Telemetry Test",
            &[Method::Static],
        );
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

        pol.discovery.stream_rows.push(json!({"omitted":0,"episodes":4,"open34":1,"interrupted34":0,
            "seed34":0,"cloned34":0,"restart34":0,"bridge34":1,"reload34":0,"natural34":3,
            "rejected_plus":0,"trap_reloads":1,"measured100":3,"present100":2,"vector100":1,
            "pending":3,"censored":4,"stream":"preserve","walkers":1536,"active":30,
            "enter34":4,"down33":1,"down32":0,"down_target":0,"lost34":0,"up34":1,"reset34":1,
            "rejected":9,"injected":10,"continuous100":2,"lost_bridge":1,"reloaded":1,"hard_violations":0}));
        extend_routing(&mut def, true, true, true);
        extend_trace_guard(&mut def);
        mv_protocol::validate_definition(&def).unwrap();
        let stats = pol.discovery.routing.get_or_insert_with(Default::default);
        stats.guard = Some(Default::default());
        stats.snapshot(0.0);
        stats.guard.as_mut().unwrap().started = 1;
        stats.control.classes = 4;
        stats.redirect.classes = 3;
        stats.classes = 5;
        stats.detached_best = 3;
        stats.mixed=2;
        stats.mix_different=1;
        stats.core_changed = 1;
        stats.coupled_shifts = 1;
        stats.shift_completed = 1;
        stats.shifted = 1;
        stats.redirected35 = 1;
        stats.origins34[2] = 2;
        stats.origin_ops[3] = 2;
        stats.origin_lags[2] = 2;
        stats.redirected_soft = 4;
        stats.redirected_preserve = 2;
        stats.snapshot(30.0);
        let ds = datasets(&pol);
        assert_eq!(ds["ss4-classes-v2"][1]["classes"], 5);
        assert_eq!(ds["ss4-trace-guard-v1"][0]["started"], 0);
        assert_eq!(ds["ss4-trace-guard-v1"][1]["started"], 1);
        assert_eq!(ds["ss4-classes-v2"][1]["detached"], 3);
        assert_eq!(ds["ss4-classes-v2"][1]["blocked"], 0);
        assert_eq!(ds["ss4-classes-v2"][1]["soft_redirects"], 4);
        assert_eq!(ds["ss4-classes-v2"][1]["linked34"], 2);
        assert_eq!(ds["ss4-classes-v2"][1]["origin_bridge"], 2);
        assert_eq!(ds["ss4-classes-v2"][1]["lag256"], 2);
        assert_eq!(ds["ss4-classes-v2"][1]["mixed"],2);
        assert_eq!(ds["ss4-classes-v2"][1]["mix_different"],1);
        assert_eq!(ds["ss4-classes-v2"][1]["mix_pending"], 1);
        assert_eq!(ds["ss4-classes-v2"][1]["trace_one_restored"], 1);
        assert_eq!(ds["ss4-classes-v2"][1]["trace_one_changed"], 0);
        assert_eq!(ds["ss4-classes-v2"][1]["shift_completed"], 1);
        assert_eq!(ds["ss4-classes-v2"][1]["half_shifts"], 0);
        assert_eq!(ds["ss4-classes-v2"][1]["full_shifts"], 0);
        assert_eq!(ds["ss4-classes-v2"][1]["linked35"], 0);
        assert_eq!(ds["ss4-classes-v2"][1]["single"], 1);
        assert_eq!(ds["ss4-classes-v2"][1]["to35"], 1);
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
        if let Some(dir) = std::env::var_os("SS4_FIXTURE_DIR").map(std::path::PathBuf::from) {
            for (name, v) in [("definition.json", def), ("measurement.json", m)] {
                std::fs::write(dir.join(name), serde_json::to_vec_pretty(&v).unwrap()).unwrap();
            }
        }
    }
}
