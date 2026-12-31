use super::*;
type Bin = u16;
include!("../shared/spool.rs");
const DEFINITION: &str = include_str!("probe.json");
include!("../shared/mailbox.rs");

// A worker publishes one experiment. Until a resumed wave finishes importing
// its prefixes, retain its last reported queue instead of showing a false dip.
// The summary is optional display data and never supplies a solver premise.
#[derive(Clone, Copy, Default)]
struct Sat {
    queued: u64,
    checks: u64,
}
impl Sat {
    fn row(p: &Value) -> Self {
        Self {
            queued: p["sat_pending"].as_u64().unwrap_or(0),
            checks: p["stats"]["sat"].as_u64().unwrap_or(0),
        }
    }
}
type Backlog = BTreeMap<String, Sat>;

fn inherited() -> Option<Backlog> {
    let old: Value = serde_json::from_slice(&fs::read("resume/summary.json").ok()?).ok()?;
    if old["fixture"] != false || old["seed"] != digest(&fs::read("level7.json").ok()?) {
        return None;
    }
    let deferred = deferred::Policy::level7() == deferred::Policy::Deferred;
    let mut prior = Backlog::new();
    for row in old["parents"].as_array()? {
        let mut sat = Sat::row(row);
        if !deferred {
            sat.queued = 0;
        }
        if sat.queued > 0 || sat.checks > 0 {
            prior.insert(row["name"].as_str()?.to_owned(), sat);
        }
    }
    Some(prior)
}

// Round the display only, promoting 999.995 G to 1.00 T at the boundary.
fn compact_count(n: u64) -> String {
    if n < 1_000_000 {
        return n.to_string();
    }
    let mut scale = 1_000_000_u64;
    for unit in ["M", "G", "T", "P", "E"] {
        let hundredths = (u128::from(n) * 100 + u128::from(scale / 2)) / u128::from(scale);
        if hundredths < 100_000 {
            return format!("{}.{:02} {unit}", hundredths / 100, hundredths % 100);
        }
        scale *= 1000;
    }
    unreachable!()
}

fn datasets(f: &Frame, prior: &Backlog) -> Value {
    let s = &f.s;
    let rows = s["parents"].as_array().unwrap();
    let active = s["active"].as_u64().unwrap() as usize;
    let mut matrix = vec![];
    let mut detail = vec![];
    let mut closed = 0;
    let mut completed = 0;
    let mut proofs = 0;
    let mut screened = 0;
    let mut cuts = 0;
    let mut backlog = prior.clone();
    let mut deferred = 0;
    let mut checked = 0;
    let mut capacity = 0;
    for (i, p) in rows.iter().enumerate() {
        let label = p["name"].as_str().unwrap();
        let size = p["size"].as_u64().unwrap();
        let n = p["cuts"].as_u64().unwrap();
        let left = p["pending"].as_u64().unwrap();
        let c = &p["stats"];
        cuts += n;
        screened += size - p["unscreened"].as_u64().unwrap();
        completed += usize::from(left == 0);
        closed += usize::from(p["phase"] == "Closed");
        proofs += usize::from(!p["capacity_parent"].is_null());
        let mut current = Sat::row(p);
        if i + active >= rows.len() {
            if let Some(old) = prior.get(label) {
                current.queued = current.queued.max(old.queued);
                current.checks = current.checks.max(old.checks);
            }
        }
        if current.queued > 0 || current.checks > 0 {
            backlog.insert(label.to_owned(), current);
        } else {
            backlog.remove(label);
        }
        checked += c["checked"].as_u64().unwrap();
        capacity += p["capacity_ids"].as_array().unwrap().len();
        let open = size - n - left - p["bypassed"].as_u64().unwrap_or(0);
        deferred += open;
        if i + active >= rows.len() {
            for a in 0..32 {
                matrix.push(json!({"parent":label,"a":format!("{a:02}"),"n":f.map[32*(i+active-rows.len())+a]}))
            }
        }
        if i + 12 >= rows.len() {
            detail.push(json!({"parent":label,"phase":p["phase"],"size":size,"before":p["before"],"cuts":n,"left":left,"open":open,"capacity":p["capacity_ids"].as_array().unwrap().len(),"sat":c["sat"],"unknown":c["unknown"]}));
        }
    }
    let sat = backlog.values().map(|p| p.checks).sum::<u64>();
    let queued = backlog.values().map(|p| p.queued).sum::<u64>();
    let mut waiting: Vec<_> = backlog.iter().filter(|(_, p)| p.queued > 0).collect();
    waiting.sort_by_key(|(_, p)| std::cmp::Reverse(p.queued));
    let leaders: Vec<_> = waiting
        .iter()
        .take(6)
        .map(|(name, p)| json!({"parent":name,"queued":p.queued}))
        .collect();
    let phase = match s["phase"].as_str().unwrap() {
        "AB screening" => "Screen",
        "B refinement" => "Refine",
        "Time budget reached" => "Limit",
        "Queue exhausted" => "Finished",
        "Verified GPU witness" => "GPU hit",
        other => other,
    };
    let elapsed = s["elapsed_ms"].as_u64().unwrap() / 1000;
    let rt = &s["runtime"];
    let mut data = json!({"metrics":[{"phase":phase,"closed":closed,"completed":completed,"remaining":11068-completed,"screened":screened,"cuts":cuts,"deferred":deferred,"proofs":proofs,"checked":checked,"capacity":capacity,"sat":sat,"saved":rt["saved"]}],"trace":[{"s":elapsed,"closed":closed,"completed":completed,"screened":screened,"cuts":cuts}],"detail":detail});
    data["satStatus"] =
        json!([{"queued":queued,"waiting":waiting.len(),"avoided":rt["sat_avoided"]}]);
    data["satTrace"] = json!([{"s":elapsed,"queued":queued}]);
    data["satLeaders"] = json!(leaders);
    if !matrix.is_empty() {
        data["matrix"] = json!(matrix);
    }
    let gpu = &rt["gpu"];
    let flips = gpu["flips"].as_u64().map(compact_count);
    data["counterLabels"] = json!([{"flips":flips,"checked":compact_count(checked)}]);
    if !gpu.is_null() {
        data["device"] = json!([{"orbit":gpu["orbit"],"best":gpu["best"],"current":gpu["current"],"flips":gpu["flips"]}]);
        data["ranks"] = json!([{"s":elapsed,"best":gpu["best"],"current":gpu["current"]}]);
    }
    data
}
fn publish(dir: &Path, id: &str, f: &Frame) {
    static PRIOR: std::sync::OnceLock<Backlog> = std::sync::OnceLock::new();
    let prior = PRIOR.get_or_init(|| inherited().unwrap_or_default());
    let data = datasets(f, prior);
    let now = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%S.%3NZ"])
        .output()
        .unwrap();
    let msg = uid();
    put(
        &dir.join("pending"),
        &format!("{msg}.json"),
        &json!({"protocol_version":1,"experiment_id":id,"definition_version":1,"measurement_id":msg,"observed_at":std::str::from_utf8(&now.stdout).unwrap().trim(),"status":f.status,"datasets":data}),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn large_counter_labels_fit_narrow_tiles() {
        assert_eq!(compact_count(0), "0");
        assert_eq!(compact_count(16_137_682), "16.14 M");
        assert_eq!(compact_count(98_420_000_000), "98.42 G");
        assert_eq!(compact_count(503_396_318_519), "503.40 G");
        assert_eq!(compact_count(999_995_000_000), "1.00 T");
        assert_eq!(compact_count(12_345_678_901_234), "12.35 T");
        assert_eq!(compact_count(u64::MAX), "18.45 E");
    }
    fn row(name: &str, queued: u64, checks: u64) -> Value {
        json!({"name":name,"sat_pending":queued,"pending":queued+10,"size":128,
          "cuts":0,"unscreened":10,"stats":{"sat":checks,"checked":0},"capacity_ids":[]})
    }
    fn sample(rows: Vec<Value>, active: usize, prior: &Backlog) -> Value {
        datasets(
            &Frame {
                s: json!({"parents":rows,"active":active,"phase":"B refinement","elapsed_ms":12500,
                     "runtime":{"saved":5,"sat_avoided":2}}),
                map: vec![0; 32 * active],
                active: vec![],
                status: "running".into(),
            },
            prior,
        )
    }
    #[test]
    fn restored_queues_are_replaced_exactly_once_and_can_be_discharged() {
        let prior = Backlog::from([
            (
                "a".into(),
                Sat {
                    queued: 8,
                    checks: 1,
                },
            ),
            (
                "b".into(),
                Sat {
                    queued: 5,
                    checks: 2,
                },
            ),
        ]);
        let data = sample(vec![row("a", 2, 0)], 1, &prior);
        assert_eq!(
            data["satStatus"][0],
            json!({"queued":13,"waiting":2,"avoided":2})
        );
        assert_eq!(data["metrics"][0]["sat"], 3);
        let data = sample(
            vec![row("a", 0, 1), row("b", 5, 2), row("c", 7, 1)],
            0,
            &prior,
        );
        assert_eq!(data["satTrace"][0], json!({"s":12,"queued":12}));
        assert_eq!(
            data["satLeaders"],
            json!([{"parent":"c","queued":7},{"parent":"b","queued":5}])
        );
        assert_eq!(data["metrics"][0]["sat"], 4);
        let mut legacy = row("b", 0, 3);
        legacy.as_object_mut().unwrap().remove("sat_pending");
        let empty = sample(vec![row("a", 0, 1), legacy], 0, &prior);
        assert_eq!(empty["satLeaders"], json!([]));
        assert_eq!(empty["satStatus"][0]["waiting"], 0);
        assert_eq!(empty["satTrace"][0]["queued"], 0);
    }
    #[test]
    fn leader_limit_does_not_truncate_totals() {
        let rows = (1..=8).map(|k| row(&k.to_string(), k, 0)).collect();
        let data = sample(rows, 0, &Backlog::new());
        assert_eq!(data["satStatus"][0]["queued"], 36);
        assert_eq!(data["satStatus"][0]["waiting"], 8);
        assert_eq!(data["satLeaders"].as_array().unwrap().len(), 6);
        assert_eq!(data["satLeaders"][0]["queued"], 8);
    }
}

fn run_title(variant: &str, id: &str, seconds: u64) -> String {
    let name = variant
        .trim()
        .strip_prefix("ss4-level7-")
        .unwrap_or(variant.trim());
    let name: String = name.chars().filter(|c| !c.is_control()).take(24).collect();
    let name = if name.is_empty() { "Resume" } else { &name };
    let short: String = id.chars().take(8).collect();
    format!("{name} · {short} · SS4 L7 · {seconds}s")
}

pub(super) fn level_view(seconds: u64) -> View {
    View::with_title(Some(seconds), |id, session| {
        let variant = env::var("SS4_VARIANT").unwrap_or_else(|_| session.into());
        Some(run_title(&variant, id, seconds))
    })
}

#[test]
fn selector_distinguishes_repeats() {
    assert_eq!(
        run_title("After", "dc567890-ab", 60),
        "After · dc567890 · SS4 L7 · 60s"
    );
    assert_ne!(
        run_title("ss4-level7-a", "11111111", 60),
        run_title("ss4-level7-a", "22222222", 60)
    );
}
