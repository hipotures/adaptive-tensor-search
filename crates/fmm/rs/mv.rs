//! Native Machina Visualis (`mv-protocol` v1) live telemetry publisher.
//!
//! Writes a single immutable experiment definition (`definitions/00000001.json`) and atomic
//! measurement files (`pending/<measurement_id>.json`) to a configured Machina Visualis spool.
//! All file I/O runs asynchronously on a dedicated background thread so the GPU search loop never blocks.

#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn renameat2(
        olddirfd: i32,
        oldpath: *const std::ffi::c_char,
        newdirfd: i32,
        newpath: *const std::ffi::c_char,
        flags: u32,
    ) -> i32;
}

#[cfg(target_os = "linux")]
const AT_FDCWD: i32 = -100;
#[cfg(target_os = "linux")]
const RENAME_NOREPLACE: u32 = 1;

/// Configuration needed to initialize an experiment in Machina Visualis.
pub struct MvRunMeta {
    pub spool: PathBuf,
    pub experiment_id: String,
    pub title: String,
    pub format: String,
    pub ring: String,
    pub start_rank: usize,
    pub target_rank: usize,
    pub walks: usize,
    pub slots: usize,
    pub flags: u32,
    pub slack: u32,
    pub seed: u64,
    pub budget_s: f64,
    pub ref_zt: Option<usize>,
    pub session_id: Option<String>,
    pub a2_run_id: Option<String>,
}

/// One measurement snapshot emitted at start, periodically (~30s), on verified drops, and at exit.
pub struct MvSample {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub kernel_s: f64,
    pub mod_rank: usize,
    pub lifted_rank: Option<usize>,
    pub best_maxden: Option<u64>,
    pub flips_per_s: Option<f64>,
    pub interval_flips_per_s: Option<f64>,
    pub flips_exact: u64,
    pub tested: u64,
    pub mod4_pass: u64,
    pub lifted: u64,
    pub resets: u64,
    pub harvest_queued: u64,
    pub rank_buckets: Vec<(usize, [u64; 5])>,
}

/// Handle to the background `mv-protocol` v1 writer.
pub struct MvPublisher {
    tx: Option<Sender<MvSample>>,
    worker: Option<JoinHandle<()>>,
    pub experiment_id: String,
}

/// Resolves the target MV spool directory, respecting `--no-mv`, `--mv-spool`, `MV_SPOOL`,
/// and Machina Visualis `source.env` (the global fallback only activates for runs >= 10s).
pub fn resolve_spool(no_mv: bool, cli_spool: Option<&Path>, budget_s: f64) -> Option<PathBuf> {
    if no_mv {
        return None;
    }
    if let Some(p) = cli_spool {
        return Some(p.to_path_buf());
    }
    if let Ok(v) = std::env::var("MV_SPOOL") {
        let t = v.trim();
        if !t.is_empty() {
            return Some(PathBuf::from(t));
        }
    }
    if budget_s < 10.0 {
        return None;
    }
    let home = std::env::var_os("HOME")?;
    let env_path = PathBuf::from(home).join(".config/machina-visualis/source.env");
    let text = std::fs::read_to_string(env_path).ok()?;
    parse_mv_spool_from_env(&text)
}

fn parse_mv_spool_from_env(text: &str) -> Option<PathBuf> {
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
        if let Some(val) = line.strip_prefix("MV_SPOOL=") {
            let val = val.trim();
            let unquoted = if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
                || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
            {
                &val[1..val.len() - 1]
            } else {
                val
            };
            if !unquoted.is_empty() {
                return Some(PathBuf::from(unquoted));
            }
        }
    }
    None
}

/// Sanitizes an arbitrary identifier to match `^[A-Za-z0-9_-]{1,80}$`.
pub fn sanitize_id(raw: &str) -> String {
    let mut out: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '-' })
        .take(80)
        .collect();
    if out.is_empty() {
        out.push_str("fmm-run");
    }
    out
}

/// Generates a default unique experiment ID matching `^[A-Za-z0-9_-]{1,80}$`.
pub fn default_experiment_id(format: &str, ring: &str) -> String {
    let unix_s = now_unix_ms().0;
    let (y, m, d, hh, mm, ss) = civil_utc(unix_s);
    let rand4 = random_u32() & 0xffff;
    sanitize_id(&format!("fmm-{format}-{ring}-{y:04}{m:02}{d:02}T{hh:02}{mm:02}{ss:02}Z-{rand4:04x}"))
}

impl MvPublisher {
    /// Initializes experiment directories, writes `definitions/00000001.json`, and spawns the writer thread.
    /// Returns `None` (with a warning on stderr) if spool directories cannot be created or written.
    pub fn open(meta: MvRunMeta) -> Option<Self> {
        let exp_dir = meta.spool.join(&meta.experiment_id);
        let defs_dir = exp_dir.join("definitions");
        let pending_dir = exp_dir.join("pending");
        let tmp_dir = exp_dir.join("tmp");
        for dir in [&defs_dir, &pending_dir, &tmp_dir] {
            if let Err(e) = std::fs::create_dir_all(dir) {
                eprintln!("mv: disabled ({}: {e})", dir.display());
                return None;
            }
        }
        let def_json = build_definition_json(&meta);
        let def_path = defs_dir.join("00000001.json");
        if !def_path.exists()
            && let Err(e) = write_atomic_new(&tmp_dir, &defs_dir, &def_path, def_json.as_bytes())
        {
            eprintln!("mv: failed writing {}: {e}", def_path.display());
            return None;
        }
        let exp_id = meta.experiment_id.clone();
        let (tx, rx): (Sender<MvSample>, Receiver<MvSample>) = mpsc::channel();
        let worker = std::thread::spawn(move || writer_loop(meta, pending_dir, tmp_dir, rx));
        Some(Self { tx: Some(tx), worker: Some(worker), experiment_id: exp_id })
    }

    /// Enqueues a telemetry measurement without blocking the caller.
    pub fn emit(&self, sample: MvSample) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(sample);
        }
    }

    /// Flushes remaining queued measurements and waits for the background writer thread to exit.
    pub fn finish(mut self) {
        self.tx.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl Drop for MvPublisher {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

fn writer_loop(meta: MvRunMeta, pending_dir: PathBuf, tmp_dir: PathBuf, rx: Receiver<MvSample>) {
    let mut seq = 0u64;
    for sample in rx {
        seq += 1;
        let now_iso = utc_rfc3339_now();
        let mid = format!("m_{seq:06}");
        let json = build_measurement_json(&meta, &mid, &now_iso, &sample);
        let dst = pending_dir.join(format!("{mid}.json"));
        if let Err(e) = write_atomic_new(&tmp_dir, &pending_dir, &dst, json.as_bytes()) {
            eprintln!("mv: failed writing {}: {e}", dst.display());
        }
    }
}

fn build_definition_json(meta: &MvRunMeta) -> String {
    let exp_id = json_str(&meta.experiment_id);
    let title = json_str(&meta.title);
    let desc = json_str(&format!(
        "fmm gpu search on {} over {} (start rank {}, target {}, {} walks, {} slots, seed {:#x})",
        meta.format, meta.ring, meta.start_rank, meta.target_rank, meta.walks, meta.slots, meta.seed
    ));
    let session_block = match &meta.session_id {
        Some(sid) => {
            let clean_sid = sanitize_id(sid);
            let group_id = sanitize_id(&format!("{}_{}", meta.format, meta.ring));
            let group_title = format!("{} ({})", meta.format, meta.ring);
            format!(
                r#","session":{{"id":{},"title":{},"group_id":{},"group_title":{}}}"#,
                json_str(&clean_sid),
                json_str(&clean_sid),
                json_str(&group_id),
                json_str(&group_title)
            )
        }
        None => String::new(),
    };
    let ref_dataset = if meta.ref_zt.is_some() {
        r#",
    {
      "id": "rank-reference",
      "mode": "snapshot",
      "dimensions": [
        {"id": "catalog_zt", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Catalog ZT rank"}
      ]
    }"#
    } else {
        ""
    };

    format!(
        r#"{{
  "protocol_version": 1,
  "experiment_id": {exp_id},
  "version": 1,
  "title": {title},
  "description": {desc}{session_block},
  "datasets": [
    {{
      "id": "progress",
      "mode": "append",
      "dimensions": [
        {{"id": "time", "type": "time", "domain": "temporal"}},
        {{"id": "elapsed_s", "type": "number", "domain": "continuous", "min": 0, "unit": "s", "precision": 1, "label": "Wall time"}},
        {{"id": "kernel_s", "type": "number", "domain": "continuous", "min": 0, "unit": "s", "precision": 1, "label": "Kernel time"}},
        {{"id": "mod_rank", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Best mod rank"}},
        {{"id": "lifted_rank", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "nullable": true, "label": "Best lifted rank"}},
        {{"id": "best_maxden", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "nullable": true, "label": "Best lift denominator"}},
        {{"id": "flips_per_s", "type": "number", "domain": "continuous", "min": 0, "nullable": true, "unit": "flips/s", "notation": "scientific", "precision": 2, "label": "Cumulative flips/s"}},
        {{"id": "interval_flips_per_s", "type": "number", "domain": "continuous", "min": 0, "nullable": true, "unit": "flips/s", "notation": "scientific", "precision": 2, "label": "Interval flips/s"}},
        {{"id": "flips_exact", "type": "string", "label": "Flips (exact)"}},
        {{"id": "tested", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Harvest tested"}},
        {{"id": "mod4_pass", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Mod-4/9 pass"}},
        {{"id": "lifted", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Verified lifts (ZT/Q)"}},
        {{"id": "resets", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Walk resets"}},
        {{"id": "harvest_queued", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Harvester queue"}}
      ]
    }},
    {{
      "id": "rank_buckets",
      "mode": "snapshot",
      "dimensions": [
        {{"id": "rank", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Rank"}},
        {{"id": "tested", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Tested"}},
        {{"id": "general_mod4", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "General mod-4/9"}},
        {{"id": "ternary_mod4", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Ternary mod-4/exact"}},
        {{"id": "lifted_zt", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Ternary ZT lifts"}},
        {{"id": "lifted", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Verified lifts (ZT/Q)"}}
      ]
    }},
    {{
      "id": "trial-identity",
      "mode": "snapshot",
      "dimensions": [
        {{"id": "ring", "type": "string", "label": "Ring"}},
        {{"id": "tensor", "type": "string", "label": "Tensor"}},
        {{"id": "start_rank", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Start rank"}},
        {{"id": "target_rank", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Target rank"}},
        {{"id": "best_mod_rank", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Best mod rank"}},
        {{"id": "best_lifted_rank", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "nullable": true, "label": "Best lifted rank"}},
        {{"id": "best_maxden", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "nullable": true, "label": "Best max_den"}},
        {{"id": "policies", "type": "string", "label": "Policy"}},
        {{"id": "seed", "type": "string", "label": "Seed"}},
        {{"id": "budget_s", "type": "number", "domain": "continuous", "min": 0, "unit": "s", "precision": 1, "label": "Budget"}},
        {{"id": "walkers", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Walks"}},
        {{"id": "slots", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Slots"}},
        {{"id": "flags", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Flags"}},
        {{"id": "slack", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Slack"}},
        {{"id": "a2_run_id", "type": "string", "label": "A2 run"}}
      ]
    }},
    {{
      "id": "summary",
      "mode": "snapshot",
      "dimensions": [
        {{"id": "policy", "type": "string", "label": "Policy"}},
        {{"id": "start_rank", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Start rank"}},
        {{"id": "best_rank", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Best rank"}},
        {{"id": "target", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Target rank"}},
        {{"id": "wall_s", "type": "number", "domain": "continuous", "min": 0, "unit": "s", "precision": 1, "label": "Wall time"}}
      ]
    }}{ref_dataset}
  ],
  "widgets": [
    {{
      "id": "best_mod_rank",
      "title": "Best mod rank",
      "kind": "kpi",
      "datasets": ["progress"],
      "field": "mod_rank",
      "reduce": "min"
    }},
    {{
      "id": "best_lifted_rank",
      "title": "Best lifted rank",
      "kind": "kpi",
      "datasets": ["progress"],
      "field": "lifted_rank",
      "reduce": "min"
    }},
    {{
      "id": "throughput",
      "title": "Throughput (flips/s)",
      "kind": "kpi",
      "datasets": ["progress"],
      "field": "flips_per_s",
      "reduce": "last"
    }},
    {{
      "id": "verified_lifts",
      "title": "Lifted schemes",
      "kind": "kpi",
      "datasets": ["progress"],
      "field": "lifted",
      "reduce": "last"
    }},
    {{
      "id": "rank_chart",
      "title": "Rank trajectory",
      "kind": "chart",
      "datasets": ["progress"],
      "option": {{
        "xAxis": {{"type": "time"}},
        "yAxis": [
          {{"name": "Rank", "type": "value", "scale": true, "minInterval": 1}}
        ],
        "series": [
          {{"name": "Best mod rank", "type": "line", "step": "end", "showSymbol": false, "encode": {{"x": "time", "y": "mod_rank"}}}},
          {{"name": "Best lifted rank", "type": "line", "step": "end", "showSymbol": true, "encode": {{"x": "time", "y": "lifted_rank"}}}}
        ]
      }}
    }},
    {{
      "id": "throughput_chart",
      "title": "GPU flip throughput",
      "kind": "chart",
      "datasets": ["progress"],
      "option": {{
        "xAxis": {{"type": "time"}},
        "yAxis": [
          {{"name": "flips/s", "type": "value", "min": 0}}
        ],
        "series": [
          {{"name": "Cumulative flips/s", "type": "line", "showSymbol": false, "encode": {{"x": "time", "y": "flips_per_s"}}}},
          {{"name": "Interval flips/s", "type": "line", "showSymbol": false, "encode": {{"x": "time", "y": "interval_flips_per_s"}}}}
        ]
      }}
    }},
    {{
      "id": "harvester_chart",
      "title": "Harvester lifting funnel",
      "kind": "chart",
      "datasets": ["progress"],
      "option": {{
        "xAxis": {{"type": "time"}},
        "yAxis": [
          {{"name": "Tested", "type": "value", "min": 0, "minInterval": 1, "position": "left"}},
          {{"name": "Pass / Lifted", "type": "value", "min": 0, "minInterval": 1, "position": "right"}}
        ],
        "series": [
          {{"name": "Tested", "type": "line", "showSymbol": false, "yAxisIndex": 0, "encode": {{"x": "time", "y": "tested"}}}},
          {{"name": "Mod-4/9 pass", "type": "line", "showSymbol": false, "yAxisIndex": 1, "encode": {{"x": "time", "y": "mod4_pass"}}}},
          {{"name": "Verified lifts (ZT/Q)", "type": "line", "showSymbol": false, "yAxisIndex": 1, "encode": {{"x": "time", "y": "lifted"}}}}
        ]
      }}
    }},
    {{
      "id": "rank_buckets_chart",
      "title": "Harvester yield by rank",
      "kind": "chart",
      "datasets": ["rank_buckets"],
      "option": {{
        "xAxis": {{"type": "category", "name": "Rank"}},
        "yAxis": [
          {{"name": "Tested", "type": "value", "min": 0, "minInterval": 1, "position": "left"}},
          {{"name": "Pass / Lifted", "type": "value", "min": 0, "minInterval": 1, "position": "right"}}
        ],
        "series": [
          {{"name": "Tested", "type": "bar", "yAxisIndex": 0, "encode": {{"x": "rank", "y": "tested"}}}},
          {{"name": "General mod-4/9", "type": "bar", "yAxisIndex": 1, "encode": {{"x": "rank", "y": "general_mod4"}}}},
          {{"name": "Ternary mod-4/exact", "type": "bar", "yAxisIndex": 1, "encode": {{"x": "rank", "y": "ternary_mod4"}}}},
          {{"name": "Ternary ZT lifts", "type": "bar", "yAxisIndex": 1, "encode": {{"x": "rank", "y": "lifted_zt"}}}},
          {{"name": "Verified lifts (ZT/Q)", "type": "bar", "yAxisIndex": 1, "encode": {{"x": "rank", "y": "lifted"}}}}
        ]
      }}
    }},
    {{
      "id": "dynamics_chart",
      "title": "Walk resets & CPU queue",
      "kind": "chart",
      "datasets": ["progress"],
      "option": {{
        "xAxis": {{"type": "time"}},
        "yAxis": [
          {{"name": "Walk resets", "type": "value", "min": 0, "minInterval": 1, "position": "left"}},
          {{"name": "Queued", "type": "value", "min": 0, "minInterval": 1, "position": "right"}}
        ],
        "series": [
          {{"name": "Walk resets", "type": "line", "showSymbol": false, "yAxisIndex": 0, "encode": {{"x": "time", "y": "resets"}}}},
          {{"name": "Harvester queue", "type": "line", "showSymbol": false, "yAxisIndex": 1, "encode": {{"x": "time", "y": "harvest_queued"}}}}
        ]
      }}
    }},
    {{
      "id": "trial_identity_table",
      "title": "Configuration & parameters",
      "kind": "table",
      "datasets": ["trial-identity"]
    }}
  ],
  "layout": [
    {{
      "title": "Overview",
      "panels": [
        {{
          "title": "Latest state",
          "columns": 4,
          "widgets": ["best_mod_rank", "best_lifted_rank", "throughput", "verified_lifts"]
        }},
        {{
          "title": "Search trajectory",
          "columns": 2,
          "widgets": ["rank_chart", "throughput_chart"]
        }}
      ]
    }},
    {{
      "title": "Harvester & Configuration",
      "panels": [
        {{
          "title": "Lifting & dynamics",
          "columns": 3,
          "widgets": ["harvester_chart", "rank_buckets_chart", "dynamics_chart"]
        }},
        {{
          "title": "Parameters",
          "columns": 1,
          "widgets": ["trial_identity_table"]
        }}
      ]
    }}
  ]
}}"#
    )
}

fn build_measurement_json(meta: &MvRunMeta, mid: &str, observed_at: &str, s: &MvSample) -> String {
    let lifted_rank = s.lifted_rank.map_or_else(|| "null".to_string(), |r| r.to_string());
    let maxden = s.best_maxden.map_or_else(|| "null".to_string(), |d| d.to_string());
    let fps = opt_f64_json(s.flips_per_s);
    let ifps = opt_f64_json(s.interval_flips_per_s);
    let buckets_rows: Vec<String> = s
        .rank_buckets
        .iter()
        .map(|(r, e)| {
            format!(
                r#"{{"rank":{r},"tested":{},"general_mod4":{},"ternary_mod4":{},"lifted_zt":{},"lifted":{}}}"#,
                e[0], e[1], e[2], e[3], e[4]
            )
        })
        .collect();
    let a2_run = meta.a2_run_id.as_deref().unwrap_or("-");
    let seed_hex = format!("{:#x}", meta.seed);
    let policy = format!("fmm-{}", meta.ring.to_ascii_lowercase());
    let best_rank = s.mod_rank.min(meta.start_rank).max(1);
    let ref_entry = match meta.ref_zt {
        Some(zt) => format!(r#","rank-reference":[{{"catalog_zt":{zt}}}]"#),
        None => String::new(),
    };

    format!(
        r#"{{
  "protocol_version": 1,
  "experiment_id": {},
  "measurement_id": {},
  "definition_version": 1,
  "observed_at": {},
  "status": {},
  "datasets": {{
    "progress": [
      {{
        "time": {},
        "elapsed_s": {:.3},
        "kernel_s": {:.3},
        "mod_rank": {},
        "lifted_rank": {lifted_rank},
        "best_maxden": {maxden},
        "flips_per_s": {fps},
        "interval_flips_per_s": {ifps},
        "flips_exact": "{}",
        "tested": {},
        "mod4_pass": {},
        "lifted": {},
        "resets": {},
        "harvest_queued": {}
      }}
    ],
    "rank_buckets": [{}],
    "trial-identity": [
      {{
        "ring": {},
        "tensor": {},
        "start_rank": {},
        "target_rank": {},
        "best_mod_rank": {},
        "best_lifted_rank": {lifted_rank},
        "best_maxden": {maxden},
        "policies": {},
        "seed": {},
        "budget_s": {:.1},
        "walkers": {},
        "slots": {},
        "flags": {},
        "slack": {},
        "a2_run_id": {}
      }}
    ],
    "summary": [
      {{
        "policy": {},
        "start_rank": {},
        "best_rank": {best_rank},
        "target": {},
        "wall_s": {:.3}
      }}
    ]{ref_entry}
  }}
}}"#,
        json_str(&meta.experiment_id),
        json_str(mid),
        json_str(observed_at),
        json_str(s.status),
        json_str(observed_at),
        s.elapsed_s,
        s.kernel_s,
        s.mod_rank,
        s.flips_exact,
        s.tested,
        s.mod4_pass,
        s.lifted,
        s.resets,
        s.harvest_queued,
        buckets_rows.join(","),
        json_str(&meta.ring),
        json_str(&meta.format),
        meta.start_rank,
        meta.target_rank,
        s.mod_rank,
        json_str(&policy),
        json_str(&seed_hex),
        meta.budget_s,
        meta.walks,
        meta.slots,
        meta.flags,
        meta.slack,
        json_str(a2_run),
        json_str(&policy),
        meta.start_rank,
        meta.target_rank,
        s.elapsed_s,
    )
}

fn opt_f64_json(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() && x >= 0.0 => format!("{x:.0}"),
        _ => "null".to_string(),
    }
}

fn json_str(s: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Converts a `BTreeMap<usize, [u64; 5]>` snapshot into sorted rows.
pub fn snapshot_buckets(map: &BTreeMap<usize, [u64; 5]>) -> Vec<(usize, [u64; 5])> {
    map.iter().map(|(&r, &v)| (r, v)).collect()
}

fn write_atomic_new(tmp_dir: &Path, dst_dir: &Path, dst: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let seq = random_u32();
    let tmp = tmp_dir.join(format!(".tmp-{}-{seq:08x}.json", std::process::id()));
    {
        let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    if let Err(e) = rename_noreplace(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Ok(dir_file) = File::open(dst_dir) {
        let _ = dir_file.sync_all();
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn rename_noreplace(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let c_src = std::ffi::CString::new(src.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "nul in src path"))?;
    let c_dst = std::ffi::CString::new(dst.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "nul in dst path"))?;
    let rc = unsafe { renameat2(AT_FDCWD, c_src.as_ptr(), AT_FDCWD, c_dst.as_ptr(), RENAME_NOREPLACE) };
    if rc == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
}

#[cfg(not(target_os = "linux"))]
fn rename_noreplace(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::hard_link(src, dst)?;
    std::fs::remove_file(src)
}

fn now_unix_ms() -> (i64, u32) {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    (d.as_secs() as i64, d.subsec_millis())
}

fn utc_rfc3339_now() -> String {
    let (secs, ms) = now_unix_ms();
    let (y, m, d, hh, mm, ss) = civil_utc(secs);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{ms:03}Z")
}

/// Howard Hinnant's civil-from-days UTC decomposition.
fn civil_utc(unix_secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = unix_secs.div_euclid(86_400);
    let rem = unix_secs.rem_euclid(86_400) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y = y + if m <= 2 { 1 } else { 0 };
    (y, m, d, rem / 3600, (rem % 3600) / 60, rem % 60)
}

fn random_u32() -> u32 {
    use std::io::Read;
    if let Ok(mut f) = File::open("/dev/urandom") {
        let mut buf = [0u8; 4];
        if f.read_exact(&mut buf).is_ok() {
            return u32::from_le_bytes(buf);
        }
    }
    let (s, ms) = now_unix_ms();
    ((s as u64).wrapping_mul(6364136223846793005) ^ (ms as u64) ^ (std::process::id() as u64)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_utc_known_dates() {
        assert_eq!(civil_utc(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil_utc(1_767_225_600), (2026, 1, 1, 0, 0, 0));
    }

    #[test]
    fn parse_source_env_handles_quotes_and_comments() {
        let txt = "# comment\nexport MV_SPOOL=\"/tmp/my spool\"\nMV_TOKEN=abc\n";
        assert_eq!(parse_mv_spool_from_env(txt), Some(PathBuf::from("/tmp/my spool")));
    }

    #[test]
    fn publisher_writes_valid_definition_and_measurements() {
        let tmp_root = std::env::temp_dir().join(format!("fmm_mv_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_root);
        let meta = MvRunMeta {
            spool: tmp_root.clone(),
            experiment_id: "test_exp_1".to_string(),
            title: "Test ug5 f2".to_string(),
            format: "ug5".to_string(),
            ring: "F2".to_string(),
            start_rank: 68,
            target_rank: 63,
            walks: 4096,
            slots: 80,
            flags: 17,
            slack: 2,
            seed: 0xdeadbeef,
            budget_s: 30.0,
            ref_zt: Some(68),
            session_id: Some("sess-123".to_string()),
            a2_run_id: Some("run-abc".to_string()),
        };
        let pub_h = MvPublisher::open(meta).expect("open mv");
        pub_h.emit(MvSample {
            status: "running",
            elapsed_s: 0.0,
            kernel_s: 0.0,
            mod_rank: 68,
            lifted_rank: None,
            best_maxden: None,
            flips_per_s: None,
            interval_flips_per_s: None,
            flips_exact: 0,
            tested: 0,
            mod4_pass: 0,
            lifted: 0,
            resets: 0,
            harvest_queued: 0,
            rank_buckets: Vec::new(),
        });
        pub_h.emit(MvSample {
            status: "running",
            elapsed_s: 1.0,
            kernel_s: 1.0,
            mod_rank: 65,
            lifted_rank: None,
            best_maxden: None,
            flips_per_s: None,
            interval_flips_per_s: None,
            flips_exact: 100,
            tested: 0,
            mod4_pass: 0,
            lifted: 0,
            resets: 0,
            harvest_queued: 0,
            rank_buckets: Vec::new(),
        });
        pub_h.emit(MvSample {
            status: "completed",
            elapsed_s: 12.5,
            kernel_s: 12.4,
            mod_rank: 63,
            lifted_rank: Some(63),
            best_maxden: Some(1),
            flips_per_s: Some(8.0e8),
            interval_flips_per_s: Some(7.9e8),
            flips_exact: 9_920_000_000,
            tested: 120,
            mod4_pass: 14,
            lifted: 3,
            resets: 42,
            harvest_queued: 5,
            rank_buckets: vec![(63, [80, 10, 8, 2, 3]), (64, [40, 4, 2, 0, 0])],
        });
        pub_h.finish();

        let exp_dir = tmp_root.join("test_exp_1");
        assert!(exp_dir.join("definitions/00000001.json").is_file());
        assert!(exp_dir.join("pending/m_000001.json").is_file());
        assert!(exp_dir.join("pending/m_000002.json").is_file());
        let m2 = std::fs::read_to_string(exp_dir.join("pending/m_000002.json")).unwrap();
        assert!(m2.contains("\"best_rank\": 65"), "summary should track live mod_rank even before lift: {m2}");
        assert!(exp_dir.join("pending/m_000003.json").is_file());
        let _ = std::fs::remove_dir_all(&tmp_root);
    }
}
