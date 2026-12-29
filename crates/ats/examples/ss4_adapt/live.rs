//! Native Visualis producer. Only the initial sample gates CUDA startup.
use anyhow::{ensure, Context, Result};
use chrono::{SecondsFormat, Utc};
use serde_json::{json, Value};
use std::ffi::CString;
use std::fs;
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

const POLICIES: [&str; 4] = ["Uniform", "Frozen", "Rank", "Learned"];
const TITLE: &str = "SS4 GPU | 2 min training + 20 min adaptive test";

fn integer(id: &str, label: &str) -> Value {
    json!({"id":id,"label":label,"type":"integer","domain":"discrete","min":0,"quantization":1})
}

fn card(field: &str, title: &str) -> Value {
    json!({"kind":"kpi","id":field,"title":title,"datasets":["results"],"field":field,"reduce":"last"})
}

fn line(key: &str, label: &str, step: bool) -> Value {
    let mut s = json!({"type":"line","name":label,"datasetIndex":0,"showSymbol":false,
        "encode":{"x":"elapsed","y":key}});
    if step {
        s["step"] = json!("end");
    }
    s
}

fn by_policy(key: impl Fn(usize) -> String, step: bool) -> Vec<Value> {
    POLICIES
        .iter()
        .enumerate()
        .map(|(p, name)| {
            let mut s = line(&key(p), name, step);
            // Distinguish policies even when they reach the same length.
            if step {
                s["lineStyle"] = json!({"width":([5,4,3,2][p]),
                "type":(["solid","dashed","dotted","solid"][p])});
            }
            s
        })
        .collect()
}

fn chart(id: &str, title: &str, y: Value, series: Vec<Value>) -> Value {
    json!({"kind":"chart","id":id,"title":title,"datasets":["results"],"option":{
        "xAxis":{"type":"value","name":"Elapsed (s)","min":0},"yAxis":y,"series":series}})
}

fn definition(id: &str, session: &str) -> Result<Value> {
    let mut dims = vec![
        json!({"id":"elapsed","label":"Elapsed","type":"number","domain":"continuous",
            "unit":"s","min":0,"precision":2}),
        json!({"id":"phase","label":"Phase","type":"string","domain":"categorical"}),
        json!({"id":"speed","label":"GPU throughput","type":"number","domain":"continuous",
            "unit":"Mflip/s","min":0,"precision":2,"nullable":true}),
        json!({"id":"val_auc","label":"Validation AUC","type":"number","domain":"continuous",
            "min":0,"max":1,"precision":4,"nullable":true}),
    ];
    let mut widgets = vec![
        card("phase", "Phase"),
        card("speed", "GPU throughput (Mflip/s)"),
        card("val_auc", "Validation AUC"),
    ];
    for (field, title) in [
        ("train_windows", "Training windows"),
        ("train_hits", "Training hits"),
        ("groups", "Matched test groups"),
        ("best", "Best F2 length"),
        ("replacements", "Learned walker copies"),
    ] {
        let mut dim = integer(field, title);
        if field == "best" {
            dim["nullable"] = json!(true);
        }
        dims.push(dim);
        widgets.push(card(field, title));
    }
    dims.push(integer("target", "Target length"));
    let mut warm = integer("warm_best", "Warm-up minimum");
    warm["nullable"] = json!(true);
    dims.push(warm);
    for (p, name) in POLICIES.iter().enumerate() {
        let key = format!("source{p}");
        dims.push(json!({"id":key,"type":"string","label":format!("{name} best source")}));
        widgets.push(card(&key, name));
        let mut dim = integer(&format!("best{p}"), &format!("{name} best"));
        dim["nullable"] = json!(true);
        dims.push(dim);
        for r in 31..=35 {
            dims.push(integer(
                &format!("p{p}_le{r}"),
                &format!("{name} groups ≤{r}"),
            ));
        }
        for start in [36, 35] {
            for r in 31..start {
                dims.push(json!({"id":format!("p{p}_s{start}_r{r}"),
                    "label":format!("{name} · {start} → ≤{r}"),"type":"number",
                    "domain":"continuous","unit":"%","min":0,"max":100,
                    "precision":5,"nullable":true}));
            }
        }
    }

    let mut best = by_policy(|p| format!("best{p}"), true);
    for (p, s) in best.iter_mut().enumerate() {
        s["encode"]["tooltip"] = json!([format!("best{p}"), format!("source{p}")]);
    }
    best[0]["markLine"] = json!({"symbol":"none","data":[{"name":"Prior F2 best","yAxis":32}]});
    best.push(line("target", "Target", true));
    widgets.push(chart(
        "lengths",
        "Best F2 length by policy · lower is better",
        json!({"type":"value","name":"Length","scale":true,"max":36,"minInterval":1}),
        best,
    ));

    let mut counts = vec![];
    for r in 31..=35 {
        let key = format!("le{r}");
        let title = match r {
            35 => "≤35 · includes all length-35 starts".to_owned(),
            32 => "≤32 · prior F2 best".to_owned(),
            31 => "≤31 · target".to_owned(),
            _ => format!("≤{r}"),
        };
        widgets.push(chart(
            &key,
            &title,
            json!({"type":"value","name":"Groups","min":0,"minInterval":1}),
            by_policy(|p| format!("p{p}_le{r}"), true),
        ));
        counts.push(key);
    }
    let mut rates = vec![];
    for r in [33, 32, 31, 34, 35] {
        for start in [36, 35] {
            if r >= start {
                continue;
            }
            let key = format!("s{start}_r{r}");
            widgets.push(chart(
                &key,
                &format!("Length {start} → ≤{r}"),
                json!({"type":"value","name":"Groups (%)","min":0}),
                by_policy(|p| format!("p{p}_{key}"), false),
            ));
            rates.push(key);
        }
    }
    widgets.push(chart(
        "throughput",
        "GPU throughput",
        json!({"type":"value","name":"Mflip/s","min":0}),
        vec![line("speed", "GPU", false)],
    ));
    widgets.push(chart(
        "training",
        "Training progress",
        json!({"type":"value","name":"Windows","min":0,"minInterval":1}),
        vec![
            line("train_windows", "Windows", true),
            line("train_hits", "Hits", true),
        ],
    ));

    widgets.push(chart(
        "warm_length",
        "GPU warm-up · best length from 40",
        json!({"type":"value","name":"Length","scale":true,"max":40,"minInterval":1}),
        vec![line("warm_best", "Warm-up", true)],
    ));
    let mut d = json!({
        "protocol_version":1,"experiment_id":id,"version":1,"title":TITLE,
        "session":{"id":session,"title":TITLE,"group_id":"ss4adapt",
            "group_title":"Matched SS4 groups","planned_trials":1},
        "description":concat!(
            "SS4 over F2 has no catalog entry. Previous best 32, target 31. ",
            "The best length card follows warm-up until the first matched test batch. ",
            "The CPU fits Ridge on GPU trajectories at lengths 40 to 38. ",
            "Uniform uses four starts twice each. Frozen uses the CPU model to choose one of four. ",
            "Rank and Learned begin from that choice and copy two walkers within the group every 4,096 steps. ",
            "Both favor shorter lengths. Rank breaks ties randomly and Learned uses the trained model. ",
            "Each completed group contributes one minimum across eight walks after 16 chunks of 4,096 steps. ",
            "Counts pool both starting lengths. The ≤35 count includes every group starting at 35. ",
            "Percentages use only completed groups of the indicated starting length for each policy."
        ),
        "datasets":[{"id":"results","mode":"append","dimensions":dims}],"widgets":widgets,
        "layout":[{"title":"SS4 · F2 search","panels":[
            {"title":"Live status","columns":4,"widgets":["phase","best","groups","speed"]},
            {"title":"Training and adaptation","columns":4,"widgets":["train_windows","train_hits","val_auc","replacements"]},
            {"title":"Training and GPU activity","columns":3,"widgets":["training","warm_length","throughput"]},
            {"title":"Best result and source by policy","columns":4,"widgets":["source0","source1","source2","source3"]},
            {"title":"Progress toward length 31","columns":1,"widgets":["lengths"]}
        ]},{"title":"Evaluation · 8 walks × 65,536 steps","panels":[
            {"title":"Cumulative groups by threshold · both starting lengths","columns":2,"widgets":counts},
            {"title":"Cumulative success by starting length","columns":2,"widgets":rates}
        ]}]
    });
    // The pinned validator predates the optional Visualis run metadata.
    mv_protocol::validate_definition(&d)?;
    d["run"] = json!({"budget_s":1320,"cadence_s":5});
    Ok(d)
}

fn publish(path: &Path, doc: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(doc)?;
    ensure!(
        bytes.len() <= mv_protocol::MAX_FILE_BYTES,
        "Visualis file exceeds 1 MiB"
    );
    let tmp = path.with_extension("tmp");
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    let src = CString::new(tmp.as_os_str().as_bytes())?;
    let dst = CString::new(path.as_os_str().as_bytes())?;
    if unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    fs::File::open(path.parent().unwrap())?.sync_all()?;
    Ok(())
}

pub struct Live {
    pending: PathBuf,
    definition: Value,
}

impl Live {
    pub fn new(id: &str, session: &str) -> Result<Self> {
        let definition = definition(id, session)?;
        let spool = std::env::var_os("VISUALIS_SPOOL")
            .filter(|p| !p.is_empty())
            .context("VISUALIS_SPOOL is required")?;
        let dir = PathBuf::from(spool).join(id);
        let pending = dir.join("pending");
        fs::create_dir_all(&pending)?;
        fs::create_dir_all(dir.join("definitions"))?;
        publish(&dir.join("definitions/00000001.json"), &definition)?;
        Ok(Self {
            pending,
            definition,
        })
    }

    /// Register before writing so even an immediate ACK wakes us. Later
    /// checkpoints only write files and do not depend on collector availability.
    pub fn start(&self, row: Value) -> Result<()> {
        let dir = CString::new(self.pending.as_os_str().as_bytes())?;
        let raw = unsafe { libc::inotify_init1(libc::IN_CLOEXEC | libc::IN_NONBLOCK) };
        ensure!(raw >= 0, "cannot open Visualis readiness watcher");
        let watch = unsafe { OwnedFd::from_raw_fd(raw) };
        ensure!(
            unsafe { libc::inotify_add_watch(watch.as_raw_fd(), dir.as_ptr(), libc::IN_DELETE) }
                >= 0,
            "cannot watch Visualis pending directory"
        );
        let path = self.write_sample(row, "running")?;
        println!("Initial measurement {}", path.display());
        let mut fd = libc::pollfd {
            fd: watch.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        ensure!(
            unsafe { libc::poll(&mut fd, 1, 25_000) } > 0
                && fd.revents & libc::POLLIN != 0
                && self.pending.is_dir()
                && !path.try_exists()?,
            "no Visualis collection within 25 s, refusing CUDA"
        );
        println!("Visualis collected initial measurement");
        Ok(())
    }

    pub fn emit(&self, row: Value, status: &str) -> Result<()> {
        self.write_sample(row, status)?;
        Ok(())
    }

    fn write_sample(&self, row: Value, status: &str) -> Result<PathBuf> {
        let uuid = fs::read_to_string("/proc/sys/kernel/random/uuid")?;
        let id = uuid.trim();
        let sample = json!({"protocol_version":1,"experiment_id":self.definition["experiment_id"],
            "definition_version":self.definition["version"],"measurement_id":id,
            "observed_at":Utc::now().to_rfc3339_opts(SecondsFormat::Millis,true),
            "datasets":{"results":[row]},"status":status});
        mv_protocol::validate_measurement(&sample, &self.definition)?;
        let path = self.pending.join(format!("{id}.json"));
        publish(&path, &sample)?;
        Ok(path)
    }
}
