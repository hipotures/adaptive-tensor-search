//! Native Visualis producer. No network access or collector credentials.
use super::*;
use chrono::{SecondsFormat, Utc};
use std::ffi::CString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

fn publish(path: &Path, doc: &Value) -> Result<()> {
    let dir = path.parent().unwrap();
    let tmp = path.with_extension("tmp");
    let bytes = serde_json::to_vec(doc)?;
    ensure!(bytes.len() <= 1_048_576);
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    let c = |p: &Path| CString::new(p.as_os_str().as_bytes());
    let src = c(&tmp)?;
    let dest = c(path)?;
    if unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dest.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    fs::File::open(dir)?.sync_all()?;
    Ok(())
}

fn chart(id: &str, title: &str, axis: &str, series: &[(&str, &str)]) -> Value {
    let lines=series.iter().map(|(key,name)|json!({"type":"line","name":name,"datasetIndex":0,"showSymbol":true,"encode":{"x":"time","y":key}})).collect::<Vec<_>>();
    json!({"kind":"chart","id":id,"title":title,"datasets":["results"],"option":{
        "xAxis":{"type":"time"},"yAxis":{"type":"value","name":axis,"scale":true},"series":lines}})
}

fn definition(id: &str, session: &str, replay: bool) -> Result<Value> {
    let mut dims = vec![json!({"id":"time","type":"time","domain":"temporal"})];
    for key in ["best", "walks", "batches", "target"] {
        dims.push(json!({"id":key,"type":"integer","domain":"discrete","min":0,"max":null,"quantization":1}));
    }
    for key in [
        "uniform",
        "state",
        "history",
        "long_uniform",
        "long_state",
        "long_history",
    ] {
        dims.push(json!({"id":key,"type":"number","domain":"continuous","unit":"%","min":0,"max":100,"precision":3,"nullable":true}));
    }
    dims.push(json!({"id":"speed","type":"number","domain":"continuous","unit":"Mflip/s","min":0,"max":null,"precision":2,"nullable":true}));
    let mut widgets = vec![];
    for (field, title) in [
        ("best", "Best verified F2 length"),
        ("target", "Test target"),
        ("walks", "Walks evaluated"),
        ("batches", "Complete batches"),
    ] {
        widgets.push(json!({"id":field,"kind":"kpi","datasets":["results"],"field":field,"title":title,"reduce":"last"}));
    }
    widgets.push(chart(
        "short",
        "36 to 35 or fewer · 4,096 steps",
        "Success (%)",
        &[
            ("uniform", "Uniform"),
            ("state", "State"),
            ("history", "State + history"),
        ],
    ));
    widgets.push(chart(
        "long",
        "36 to 35 or fewer · 65,536 steps",
        "Success (%)",
        &[
            ("long_uniform", "Uniform"),
            ("long_state", "State"),
            ("long_history", "State + history"),
        ],
    ));
    widgets.push(chart(
        "rate",
        "Kernel throughput · latest interval",
        "Mflip/s",
        &[("speed", "GPU flips")],
    ));
    widgets.push(chart(
        "volume",
        "Completed walks",
        "Walks",
        &[("walks", "All starts")],
    ));
    let mut d = json!({"protocol_version":1,"experiment_id":id,"version":1,"title":"SS4 · F2 · 36 → 35 · ATS on GPU",
        "session":{"id":session,"title":"SS4 GPU | 36 to 35 | ATS transfer | 5 min","group_id":"ats36","group_title":"Held-out starts","planned_trials":1},
        "description":"One GPU test. Each of 12 groups has four new length-36 starts, 64 walks each per batch. The three lines estimate the cumulative chance of reaching length 35 or less under uniform selection or a frozen Ridge selector trained at lengths 40 to 38. Baseline uses all four starts. Both horizons use the same walks. No pooling. Prior F2 length 32. No catalog SS4 entry in the local snapshot.",
        "datasets":[{"id":"results","mode":"append","dimensions":dims}],"widgets":widgets,
        "layout":[{"title":"SS4 · policy comparison","panels":[
           {"title":"Verified search","columns":4,"widgets":["best","target","walks","batches"]},
           {"title":"Share of successful walks","columns":2,"widgets":["short","long"]},
           {"title":"GPU work","columns":2,"widgets":["rate","volume"]}]}]});
    depth::add_charts(&mut d, replay);
    if replay {
        d["version"] = json!(2);
    }
    // The pinned ATS validator predates Visualis' optional run metadata.
    mv_protocol::validate_definition(&d)?;
    d["run"] = json!({"budget_s":300,"cadence_s":5});
    Ok(d)
}

pub struct Live {
    dir: PathBuf,
    d: Value,
}
impl Live {
    pub fn new(id: &str, session: &str) -> Result<Self> {
        let dir = PathBuf::from(std::env::var("VISUALIS_SPOOL")?).join(id);
        let d = definition(id, session, false)?;
        fs::create_dir_all(dir.join("definitions"))?;
        fs::create_dir_all(dir.join("pending"))?;
        publish(&dir.join("definitions/00000001.json"), &d)?;
        Ok(Self { dir, d })
    }
    pub fn emit(&self, mut row: Value, mut data: Value, status: &str) -> Result<PathBuf> {
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        row["time"] = json!(now);
        data["results"] = json!([row]);
        let (file, sample) = self.measurement(&now, data, status)?;
        publish(&file, &sample)?;
        Ok(file)
    }
    fn measurement(&self, observed: &str, data: Value, status: &str) -> Result<(PathBuf, Value)> {
        let mid = fs::read_to_string("/proc/sys/kernel/random/uuid")?
            .trim()
            .to_owned();
        let sample = json!({"protocol_version":1,"experiment_id":self.d["experiment_id"],"definition_version":self.d["version"],"measurement_id":mid,
            "observed_at":observed,"datasets":data,"status":status});
        mv_protocol::validate_measurement(&sample, &self.d)?;
        ensure!(serde_json::to_vec(&sample)?.len() <= mv_protocol::MAX_FILE_BYTES);
        Ok((self.dir.join("pending").join(format!("{mid}.json")), sample))
    }

    /// Require collection of our initial measurement before initializing CUDA.
    /// No API calls. Only the source removes acknowledged files.
    pub fn start(&self, row: Value, data: Value) -> Result<()> {
        let dir = CString::new(self.dir.join("pending").as_os_str().as_bytes())?;
        let raw = unsafe { libc::inotify_init1(libc::IN_CLOEXEC | libc::IN_NONBLOCK) };
        ensure!(raw >= 0, "cannot open Visualis readiness watcher");
        let watch = unsafe { OwnedFd::from_raw_fd(raw) };
        ensure!(
            unsafe { libc::inotify_add_watch(watch.as_raw_fd(), dir.as_ptr(), libc::IN_DELETE,) }
                >= 0
        );
        let path = self.emit(row, data, "running")?;
        println!("Initial measurement {}", path.display());
        let mut fd = libc::pollfd {
            fd: raw,
            events: libc::POLLIN,
            revents: 0,
        };
        ensure!(
            unsafe { libc::poll(&mut fd, 1, 25_000) } > 0 && !path.try_exists()?,
            "no Visualis collection within 25 s, refusing CUDA"
        );
        println!("Visualis collected initial measurement");
        Ok(())
    }
}

/// Only add new datasets. The terminal checkpoint timestamp keeps the original
/// time range intact. Batches do not contain individual wall-clock timestamps.
pub fn backfill(p: &Panel, session: &str) -> Result<()> {
    use std::io::{BufRead, BufReader};
    #[derive(Deserialize)]
    struct Batch {
        seed: u64,
        r4096: Vec<u8>,
        r65536: Vec<u8>,
    }
    let summary = fs::File::open("summary.json")?;
    let time: chrono::DateTime<Utc> = summary.metadata()?.modified()?.into();
    let s: Value = serde_json::from_reader(summary)?;
    ensure!(
        s["status"] == "completed"
            && s["walks_per_anchor_per_batch"] == EACH
            && s["picks"] == json!(p.picks)
    );
    let id = mv_protocol::id(&s["run_id"])?;
    let dir = PathBuf::from(std::env::var("VISUALIS_SPOOL")?).join(id);
    let old: Value =
        serde_json::from_reader(fs::File::open(dir.join("definitions/00000001.json"))?)?;
    let d = definition(id, session, true)?;
    mv_protocol::compatible(&old, &d)?;
    ensure!(
        old["version"] == 1
            && old["run"] == d["run"]
            && old["title"] == d["title"]
            && old["datasets"] == json!([d["datasets"][0]])
    );
    let mut t = Totals::new();
    for line in BufReader::new(fs::File::open("batches.jsonl")?).lines() {
        let batch: Batch = serde_json::from_str(&line?)?;
        ensure!(batch.seed == 2026122900360000 + t.batches);
        t.record_batch(p, &batch.r4096, &batch.r65536)?;
    }
    ensure!(
        t.batches > 0
            && s["hits"] == json!(t.hits)
            && s["row"]["batches"] == t.batches
            && s["row"]["walks"] == t.batches * WALKS as u64
            && s["row"]["best"] == t.best
    );
    let live = Live { dir, d };
    let (path, sample) = live.measurement(
        &time.to_rfc3339_opts(SecondsFormat::Millis, true),
        t.depth_data(p),
        "completed",
    )?;
    publish(&live.dir.join("definitions/00000002.json"), &live.d)?;
    publish(&path, &sample)?;
    println!("{} complete batches, {}", t.batches, path.display());
    Ok(())
}
