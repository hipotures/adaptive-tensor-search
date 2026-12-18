//! Version 1 shape, semantic and compatibility validation shared by the runtime.
mod parse;
use anyhow::{Context, Result, ensure};
pub use parse::parse_json;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const VERSION: u64 = 1;
pub const MAX_FILE_BYTES: usize = 1024 * 1024;
pub const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_BATCH_FILES: usize = 1000;

pub fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 80
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
pub fn id(v: &Value) -> Result<&str> {
    let s = v.as_str().context("identifier must be a string")?;
    ensure!(valid_id(s), "invalid identifier");
    Ok(s)
}
pub fn version(v: &Value) -> Result<u64> {
    let n = v.as_u64().context("version must be an integer")?;
    ensure!((1..=99_999_999).contains(&n), "invalid version");
    Ok(n)
}
pub fn time_ms(v: &Value) -> Result<i64> {
    let s = v.as_str().context("timestamp must be a string")?;
    ensure!(s.ends_with('Z'), "timestamp must be UTC (Z)");
    Ok(chrono::DateTime::parse_from_rfc3339(s)?.timestamp_millis())
}
fn object<'a>(
    v: &'a Value,
    required: &[&str],
    optional: &[&str],
) -> Result<&'a Map<String, Value>> {
    let m = v.as_object().context("expected object")?;
    for k in required {
        ensure!(m.contains_key(*k), "missing field {k}");
    }
    for k in m.keys() {
        ensure!(
            required.contains(&k.as_str()) || optional.contains(&k.as_str()),
            "unknown field {k}"
        );
    }
    Ok(m)
}
fn array(v: &Value) -> Result<&Vec<Value>> {
    v.as_array().context("expected array")
}
fn text(v: &Value) -> Result<&str> {
    v.as_str().context("expected string")
}
fn opt_text(v: &Value, k: &str) -> Result<()> {
    if let Some(x) = v.get(k) {
        text(x)?;
    }
    Ok(())
}
fn finite(v: &Value) -> Result<f64> {
    let n = v.as_f64().context("expected number")?;
    ensure!(n.is_finite(), "non-finite number");
    Ok(n)
}
fn bound(v: &Value) -> Result<Option<f64>> {
    if v.is_null() {
        Ok(None)
    } else {
        Ok(Some(finite(v)?))
    }
}
fn named<'a>(v: &'a Value) -> Result<BTreeMap<&'a str, &'a Value>> {
    let mut m = BTreeMap::new();
    for x in array(v)? {
        ensure!(m.insert(id(&x["id"])?, x).is_none(), "duplicate ID");
    }
    ensure!(!m.is_empty(), "empty declarations");
    Ok(m)
}
fn one_of(v: &Value, choices: &[&str]) -> Result<()> {
    ensure!(choices.contains(&text(v)?), "unsupported value");
    Ok(())
}

fn validate_dimension(d: &Value) -> Result<()> {
    object(
        d,
        &["id", "type"],
        &[
            "label",
            "unit",
            "domain",
            "min",
            "max",
            "quantization",
            "origin",
            "nullable",
            "precision",
            "notation",
        ],
    )?;
    id(&d["id"])?;
    let ty = text(&d["type"])?;
    ensure!(
        ["time", "integer", "number", "string", "boolean"].contains(&ty),
        "unknown dimension type"
    );
    opt_text(d, "label")?;
    opt_text(d, "unit")?;
    if let Some(domain) = d.get("domain") {
        one_of(
            domain,
            &["continuous", "discrete", "categorical", "temporal"],
        )?;
    }
    if let Some(n) = d.get("nullable") {
        ensure!(n.is_boolean(), "nullable must be boolean");
    }
    if let Some(p) = d.get("precision") {
        ensure!(p.as_u64().is_some_and(|n| n <= 15), "invalid precision");
    }
    if let Some(n) = d.get("notation") {
        one_of(n, &["standard", "scientific"])?;
    }
    let lo = bound(&d["min"])?;
    let hi = bound(&d["max"])?;
    if let (Some(a), Some(b)) = (lo, hi) {
        ensure!(a <= b, "inverted bounds");
    }
    let q = bound(&d["quantization"])?;
    if let Some(q) = q {
        ensure!(q > 0.0, "quantization must be positive");
    }
    if let Some(o) = d.get("origin") {
        finite(o)?;
    }
    if !["integer", "number"].contains(&ty) {
        ensure!(
            lo.is_none()
                && hi.is_none()
                && q.is_none()
                && d.get("origin").is_none()
                && d.get("precision").is_none()
                && d.get("notation").is_none(),
            "numeric constraints on non-numeric dimension"
        );
    }
    Ok(())
}
fn validate_cell(v: &Value, d: &Value) -> Result<()> {
    if v.is_null() {
        ensure!(d["nullable"] == true, "null in non-nullable dimension");
        return Ok(());
    }
    match text(&d["type"])? {
        "time" => {
            time_ms(v)?;
        }
        "string" => {
            text(v)?;
        }
        "boolean" => ensure!(v.is_boolean(), "expected boolean"),
        "integer" | "number" => {
            let n = finite(v)?;
            if d["type"] == "integer" {
                ensure!(
                    v.as_i64()
                        .is_some_and(|x| x.unsigned_abs() <= 9_007_199_254_740_991),
                    "expected safe integer"
                );
            }
            if let Some(lo) = bound(&d["min"])? {
                ensure!(n >= lo, "below minimum");
            }
            if let Some(hi) = bound(&d["max"])? {
                ensure!(n <= hi, "above maximum");
            }
            if let Some(q) = bound(&d["quantization"])? {
                let t = (n - d["origin"].as_f64().unwrap_or(0.0)) / q;
                ensure!(
                    t.is_finite()
                        && (t - t.round()).abs() <= 1e-8_f64.max(t.abs() * f64::EPSILON * 4.0),
                    "invalid quantization"
                );
            }
        }
        _ => anyhow::bail!("unknown dimension type"),
    }
    Ok(())
}
fn safe_option(v: &Value, depth: usize, parent: &str) -> Result<()> {
    ensure!(depth <= 32, "option nesting too deep");
    if let Some(s) = v.as_str() {
        let lower = s.to_ascii_lowercase();
        ensure!(
            !s.contains('<')
                && !["javascript:", "data:", "image:", "http://", "https://"]
                    .iter()
                    .any(|x| lower.contains(x)),
            "external or HTML option"
        );
    }
    if let Some(m) = v.as_object() {
        for (k, x) in m {
            ensure!(
                ![
                    "__proto__",
                    "prototype",
                    "constructor",
                    "renderItem",
                    "formatter",
                    "dataset",
                    "source",
                    "graphic",
                    "rich",
                    "link",
                    "url",
                    "image",
                    "backgroundColor",
                    "color",
                    "textStyle",
                    "toolbox",
                    "aria",
                    "dataZoom",
                    "baseOption",
                    "options",
                    "media",
                    "animation",
                    "universalTransition",
                    "optionToContent"
                ]
                .contains(&k.as_str()),
                "unsupported option {k}"
            );
            ensure!(
                k != "tooltip" || parent == "encode",
                "tooltip is owned by the renderer"
            );
            ensure!(
                k != "data" || ["markLine", "markPoint", "markArea"].contains(&parent),
                "data must come from a dataset"
            );
            safe_option(x, depth + 1, k)?;
        }
    }
    if let Some(a) = v.as_array() {
        for x in a {
            safe_option(x, depth + 1, parent)?;
        }
    }
    Ok(())
}
pub fn validate_definition(v: &Value) -> Result<()> {
    object(
        v,
        &[
            "protocol_version",
            "experiment_id",
            "version",
            "title",
            "datasets",
            "widgets",
            "layout",
        ],
        &["description", "session"],
    )?;
    ensure!(
        v["protocol_version"].as_u64() == Some(VERSION),
        "unsupported protocol"
    );
    id(&v["experiment_id"])?;
    version(&v["version"])?;
    ensure!(!text(&v["title"])?.is_empty(), "empty title");
    opt_text(v, "description")?;
    if let Some(session) = v.get("session") {
        object(session, &["id","title","group_id","group_title"], &["planned_trials"])?;
        id(&session["id"])?;
        id(&session["group_id"])?;
        for field in ["title","group_title"] {
            let name=text(&session[field])?;
            ensure!(!name.trim().is_empty() && name.len()<=256, "invalid session title");
        }
        if let Some(total)=session.get("planned_trials") {
            ensure!(total.as_u64().is_some_and(|n|(1..=1_000_000).contains(&n)), "invalid session planned trials");
        }
    }
    let datasets = named(&v["datasets"])?;
    for d in datasets.values() {
        object(d, &["id", "mode", "dimensions"], &[])?;
        one_of(&d["mode"], &["append", "snapshot"])?;
        for key in std::iter::once(id(&d["id"])?).chain(named(&d["dimensions"])?.into_keys()) {
            ensure!(
                !matches!(key, "__proto__" | "constructor" | "prototype"),
                "reserved dataset or dimension ID"
            );
        }
        for dim in array(&d["dimensions"])? {
            validate_dimension(dim)?;
        }
    }
    let widgets = named(&v["widgets"])?;
    for w in widgets.values() {
        object(
            w,
            &["id", "title", "kind", "datasets"],
            &["description", "option", "field", "reduce"],
        )?;
        text(&w["title"])?;
        opt_text(w, "description")?;
        for (field, kind) in [("option", "chart"), ("field", "kpi"), ("reduce", "kpi")] {
            ensure!(
                w.get(field).is_none() || w["kind"] == kind,
                "field {field} invalid for widget kind"
            );
        }
        let ids = array(&w["datasets"])?;
        ensure!(!ids.is_empty(), "no widget datasets");
        let mut unique = BTreeSet::new();
        let mut sets = Vec::new();
        for x in ids {
            let key = id(x)?;
            ensure!(unique.insert(key), "duplicate widget dataset");
            sets.push(*datasets.get(key).context("unknown widget dataset")?);
        }
        match text(&w["kind"])? {
            "chart" => {
                let option = &w["option"];
                ensure!(option.is_object(), "missing chart option");
                safe_option(option, 0, "")?;
                let series = array(&option["series"])?;
                ensure!(!series.is_empty(), "no chart series");
                for s in series {
                    one_of(
                        &s["type"],
                        &[
                            "line",
                            "bar",
                            "scatter",
                            "heatmap",
                            "pie",
                            "boxplot",
                            "candlestick",
                            "effectScatter",
                        ],
                    )?;
                    let index = match s.get("datasetIndex") {
                        Some(x) => x.as_u64().context("invalid datasetIndex")? as usize,
                        None => 0,
                    };
                    let set = sets.get(index).context("invalid datasetIndex")?;
                    let dims = named(&set["dimensions"])?;
                    let encode = s["encode"].as_object().context("series requires encode")?;
                    ensure!(!encode.is_empty(), "empty encode");
                    for x in encode.values() {
                        let check = |x: &Value| -> Result<()> {
                            if let Some(k) = x.as_str() {
                                ensure!(dims.contains_key(k), "unknown encoded dimension {k}");
                            } else {
                                ensure!(
                                    x.as_u64().is_some_and(|i| i < dims.len() as u64),
                                    "invalid encoded dimension index"
                                );
                            }
                            Ok(())
                        };
                        if let Some(a) = x.as_array() {
                            ensure!(!a.is_empty(), "empty encoding");
                            for x in a {
                                check(x)?;
                            }
                        } else {
                            check(x)?;
                        }
                    }
                }
            }
            "kpi" => {
                ensure!(sets.len() == 1, "KPI requires one dataset");
                let dims = named(&sets[0]["dimensions"])?;
                let field = dims.get(id(&w["field"])?).context("unknown KPI field")?;
                one_of(&w["reduce"], &["last", "min", "max", "sum"])?;
                if w["reduce"] != "last" {
                    one_of(&field["type"], &["integer", "number"])?;
                }
            }
            "table" => ensure!(sets.len() == 1, "table requires one dataset"),
            _ => anyhow::bail!("unknown widget kind"),
        }
    }
    let mut placed = BTreeSet::new();
    let sections = array(&v["layout"])?;
    ensure!(!sections.is_empty(), "empty layout");
    for sec in sections {
        object(sec, &["title", "panels"], &[])?;
        text(&sec["title"])?;
        let panels = array(&sec["panels"])?;
        ensure!(!panels.is_empty(), "empty section");
        for p in panels {
            object(p, &["title", "columns", "widgets"], &[])?;
            text(&p["title"])?;
            ensure!(
                p["columns"].as_u64().is_some_and(|n| (1..=4).contains(&n)),
                "invalid panel columns"
            );
            let list = array(&p["widgets"])?;
            ensure!(!list.is_empty(), "empty panel");
            for w in list {
                let k = id(w)?;
                ensure!(
                    widgets.contains_key(k) && placed.insert(k),
                    "invalid widget placement"
                );
            }
        }
    }
    ensure!(placed.len() == widgets.len(), "unplaced widgets");
    Ok(())
}
pub fn compatible(a: &Value, b: &Value) -> Result<()> {
    ensure!(
        a["experiment_id"] == b["experiment_id"],
        "experiment identity mismatch"
    );
    ensure!(a.get("session")==b.get("session"), "session membership changed");
    let left = named(&a["datasets"])?;
    let right = named(&b["datasets"])?;
    for (id, x) in left {
        if let Some(y) = right.get(id) {
            ensure!(x == *y, "dataset {id} changed semantics");
        }
    }
    Ok(())
}
fn validate_resources(v: &Value, observed_ms: i64) -> Result<()> {
    let fields = ["cpu_pct", "load_1m", "ram_used_gib", "ram_pct"];
    object(v, &["sampled_at", "gpus"], &fields)?;
    ensure!(
        time_ms(&v["sampled_at"])? <= observed_ms,
        "resource reading is newer than observation"
    );
    let metric = |value: &Value, max: f64| -> Result<()> {
        ensure!(
            value.is_null() || value.as_f64().is_some_and(|n| (0.0..=max).contains(&n)),
            "resource metric out of range"
        );
        Ok(())
    };
    for field in fields {
        metric(
            &v[field],
            if field.ends_with("_pct") {
                100.0
            } else {
                f64::MAX
            },
        )?;
    }
    let gpus = v["gpus"].as_object().context("expected GPU map")?;
    ensure!(gpus.len() <= 64, "too many GPUs");
    for (gpu, values) in gpus {
        ensure!(
            valid_id(gpu) && gpu.starts_with("GPU-"),
            "invalid GPU identity"
        );
        object(values, &["util_pct", "vram_used_mib"], &[])?;
        metric(&values["util_pct"], 100.0)?;
        metric(&values["vram_used_mib"], f64::MAX)?;
    }
    Ok(())
}
pub fn validate_measurement(v: &Value, definition: &Value) -> Result<()> {
    object(
        v,
        &[
            "protocol_version",
            "experiment_id",
            "measurement_id",
            "definition_version",
            "observed_at",
            "datasets",
        ],
        &["status", "resources"],
    )?;
    ensure!(
        v["protocol_version"].as_u64() == Some(VERSION),
        "unsupported protocol"
    );
    id(&v["experiment_id"])?;
    id(&v["measurement_id"])?;
    ensure!(
        v["experiment_id"] == definition["experiment_id"]
            && version(&v["definition_version"])? == version(&definition["version"])?,
        "definition mismatch"
    );
    let observed_ms = time_ms(&v["observed_at"])?;
    if let Some(resources) = v.get("resources") {
        validate_resources(resources, observed_ms)?;
    }
    if let Some(s) = v.get("status") {
        one_of(s, &["running", "completed", "failed", "interrupted"])?;
    }
    let datasets = named(&definition["datasets"])?;
    for (k, rows) in v["datasets"]
        .as_object()
        .context("datasets must be an object")?
    {
        let d = datasets.get(k.as_str()).context("unknown dataset")?;
        let dims = named(&d["dimensions"])?;
        for row in array(rows)? {
            let m = row.as_object().context("invalid row")?;
            ensure!(m.len() == dims.len(), "row dimensions mismatch");
            for (id, dim) in &dims {
                validate_cell(m.get(*id).context("missing dimension")?, dim)
                    .with_context(|| format!("dataset {k}, dimension {id}"))?;
            }
        }
    }
    Ok(())
}
pub fn validate_archive(a: &Value) -> Result<()> {
    object(
        a,
        &[
            "protocol_version",
            "experiment_id",
            "definitions",
            "measurements",
        ],
        &[],
    )?;
    ensure!(
        a["protocol_version"].as_u64() == Some(VERSION),
        "unsupported archive protocol"
    );
    let exp = id(&a["experiment_id"])?;
    let mut defs = BTreeMap::new();
    for d in array(&a["definitions"])? {
        validate_definition(d)?;
        ensure!(
            d["experiment_id"] == exp,
            "archive definition identity mismatch"
        );
        for old in defs.values() {
            compatible(old, d)?;
        }
        ensure!(
            defs.insert(version(&d["version"])?, d.clone()).is_none(),
            "duplicate definition version"
        );
    }
    ensure!(!defs.is_empty(), "empty archive definitions");
    let mut seen = BTreeSet::new();
    for m in array(&a["measurements"])? {
        let d = defs
            .get(&version(&m["definition_version"])?)
            .context("unknown definition version")?;
        validate_measurement(m, d)?;
        ensure!(
            seen.insert(id(&m["measurement_id"])?),
            "duplicate measurement ID"
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_archives_validate() {
        for fixture in [
            include_str!("../../../dashboards/demo-tensor/archive.json"),
            include_str!("../../../dashboards/demo-cwc/archive.json"),
            include_str!("../../../dashboards/demo-benchmark/archive.json"),
        ] {
            validate_archive(&parse_json(fixture.as_bytes()).unwrap()).unwrap();
        }
    }
    #[test]
    fn optional_session_is_validated_and_immutable() {
        let mut d:Value=serde_json::from_str(include_str!("../../../protocol/examples/demo-tensor/definition.json")).unwrap();
        validate_definition(&d).unwrap();
        let old=d.clone();
        d["session"]=serde_json::json!({"id":"session-1","title":"ML evaluation","group_id":"group-1","group_title":"Naive screening"});
        validate_definition(&d).unwrap();
        assert!(compatible(&old,&d).is_err());
        let mut next=d.clone();next["version"]=serde_json::json!(2);assert!(compatible(&d,&next).is_ok());
        next["session"]["group_id"]=serde_json::json!("bad/path");assert!(validate_definition(&next).is_err());
    }
    #[test]
    fn planned_session_trials_are_optional_bounded_and_immutable() {
        let mut d:Value=serde_json::from_str(include_str!("../../../protocol/examples/demo-tensor/definition.json")).unwrap();
        d["session"]=serde_json::json!({"id":"session-1","title":"ML evaluation","group_id":"group-1","group_title":"Evaluation"});
        validate_definition(&d).unwrap();
        d["session"]["planned_trials"]=serde_json::json!(24);
        validate_definition(&d).unwrap();
        let mut next=d.clone();next["version"]=serde_json::json!(2);
        assert!(compatible(&d,&next).is_ok());
        next["session"]["planned_trials"]=serde_json::json!(25);
        assert!(compatible(&d,&next).is_err());
        for invalid in [serde_json::json!(0),serde_json::json!(-1),serde_json::json!(1.5),serde_json::json!(1000001),serde_json::json!("24"),Value::Null] {
            next["session"]["planned_trials"]=invalid;
            assert!(validate_definition(&next).is_err());
        }
    }
    #[test]
    fn rejects_ambiguous_documents() {
        assert!(parse_json(br#"{"datasets":{"x":[],"x":[{}]}}"#).is_err());
        assert!(
            validate_dimension(&serde_json::json!({"id":"n","type":"number","precision":16}))
                .is_err()
        );
        assert!(
            validate_dimension(
                &serde_json::json!({"id":"n","type":"number","precision":6,"notation":"scientific"})
            )
            .is_ok()
        );
    }
    #[test]
    fn rejects_bad_values_and_duplicate_placements() {
        let mut d: Value = serde_json::from_str(include_str!(
            "../../../protocol/examples/demo-tensor/definition.json"
        ))
        .unwrap();
        let mut m: Value = serde_json::from_str(include_str!(
            "../../../protocol/examples/demo-tensor/measurement.json"
        ))
        .unwrap();
        m["datasets"]["progress"][0]["rank"] = serde_json::json!(12.5);
        assert!(validate_measurement(&m, &d).is_err());
        d["layout"][0]["panels"][0]["widgets"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!("rank"));
        assert!(validate_definition(&d).is_err());
    }
}
