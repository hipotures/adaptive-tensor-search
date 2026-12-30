//! CPU fixtures write only to the fresh output directory. GPU runs require
//! a matching Agent Angel session and first-measurement collection.
use super::*;
use serde_json::Value;
#[path = "../common/visualis.rs"]
mod visualis;

pub(super) fn integer(id: &str, title: &str, nullable: bool) -> Value {
    json!({"id":id,"label":title,"type":"integer","domain":"discrete","min":0,
        "quantization":1,"nullable":nullable})
}

pub(super) fn line(id: &str, title: &str, unit: &str, keys: &[(&str, &str)]) -> Value {
    let series = keys
        .iter()
        .map(|(key, label)| {
            json!({"type":"line","name":label,
        "datasetIndex":0,"encode":{"x":"index","y":key}})
        })
        .collect::<Vec<_>>();
    json!({"id":id,"title":title,"kind":"chart","datasets":["progress"],"option":{
        "xAxis":{"type":"value","name":"Panel","minInterval":1,"min":0},
        "yAxis":{"type":"value","name":unit,"scale":true},"series":series}})
}

fn definition(id: &str, session: &str, gpu: bool) -> Result<Value> {
    let title = if gpu {
        "SS4 · ATS-E · Rust CUDA · v2.1"
    } else {
        "SS4 · ATS-E · offline CPU fixture"
    };
    let mut dims = vec![
        json!({"id":"phase","label":"Phase","type":"string","domain":"categorical"}),
        integer("index", "Completed panels", false),
        integer("cells", "Occupied cells", false),
        integer("best", "Best verified F2 length", true),
        integer("copies", "Copies", true),
        integer("minimum", "Panel minimum", true),
        integer("target", "Target", false),
        integer("prior", "Prior F2 best", false),
        integer("groups", "Groups", false),
    ];
    for (key, label) in [("wall", "End to end"), ("device", "CUDA pipeline")] {
        dims.push(
            json!({"id":key,"label":label,"type":"number","domain":"continuous",
            "unit":"Mflip/s","precision":3,"min":0,"nullable":true}),
        );
    }
    let mut widgets = vec![];
    for (k, name) in [
        ("phase", "Phase"),
        ("index", "Panels completed"),
        ("groups", "Groups per panel"),
        ("best", "Best verified F2 length"),
        ("prior", "Prior F2 best"),
        ("target", "Target"),
    ] {
        widgets.push(
            json!({"id":k,"kind":"kpi","datasets":["progress"],"title":name,
            "field":k,"reduce":"last"}),
        );
    }
    widgets.push(line(
        "lengths",
        "Verified length by panel",
        "Length",
        &[
            ("minimum", "Panel"),
            ("best", "Best so far"),
            ("target", "Target"),
        ],
    ));
    widgets.push(line(
        "speed",
        "Throughput by panel",
        "Mflip/s",
        &[("wall", "End to end"), ("device", "CUDA pipeline")],
    ));
    widgets.push(line(
        "archive",
        "Archive occupancy",
        "Cells",
        &[("cells", "Occupied out of nine")],
    ));
    widgets.push(line(
        "moves",
        "Actual walker replacements",
        "Copies",
        &[("copies", "Copies")],
    ));
    let mut datasets = vec![json!({"id":"progress","mode":"append","dimensions":dims})];
    for start in [36, 35] {
        let key = format!("from{start}");
        datasets.push(json!({"id":key,"mode":"snapshot","dimensions":[
            {"id":"threshold","label":"Length","type":"string","domain":"categorical"},
            integer("control","Control",true),integer("evolved","Evolved",true)]}));
        widgets.push(json!({"id":key,"kind":"chart","datasets":[key],
            "title":format!("Start {start} · groups reaching each length"),"option":{
                "xAxis":{"type":"category","name":"Length"},"yAxis":{"type":"value","name":"Groups","minInterval":1,"min":0},
                "series":[{"type":"bar","name":"Control","datasetIndex":0,"encode":{"x":"threshold","y":"control"}},
                          {"type":"bar","name":"Evolved","datasetIndex":0,"encode":{"x":"threshold","y":"evolved"}}]}}));
    }
    let d = json!({"protocol_version":1,"experiment_id":id,"version":1,"title":title,
        "session":{"id":session,"title":title,"group_id":"ss4atse","group_title":"SS4 F2","planned_trials":1},
        "description":"Fixed-work smoke test. Panels 1–24 train at 38 and 37. Panels 25 and 26 compare control and frozen winner at 36 and 35. Each group has eight walks. Best is the minimum over verified panel results. Empty bars indicate pending arms. The prior 32 and target 31 are local F2 references.",
        "datasets":datasets,"widgets":widgets,"layout":[
            {"title":"SS4 · F2","panels":[
                {"title":"Status","columns":3,"widgets":["phase","index","groups","best","prior","target"]},
                {"title":"Search","columns":2,"widgets":["lengths","speed","archive","moves"]}]},
            {"title":"Held-out starts · 8192 steps per walk","panels":[
                {"title":"Paired evaluation","columns":2,"widgets":["from36","from35"]}]}]});
    mv_protocol::validate_definition(&d)?;
    Ok(d)
}

#[derive(Default)]
pub struct Monitor {
    live: Option<visualis::Live>,
    progress: Value,
    stats: Option<repeated::Stats>,
    arms: [Option<Vec<usize>>; 2],
}

impl Monitor {
    pub fn new(args: &Args) -> Result<Self> {
        let gpu = args.backend == Backend::Gpu;
        let (spool, d) = if gpu {
            let session = fs::read_to_string("session-id").context("missing ATS session-id")?;
            ensure!(
                session.trim() == std::env::var("A2_SESSION")?,
                "Agent Angel session mismatch"
            );
            let id = std::env::var("A2_RUN_ID")?;
            let dir = std::env::var_os("VISUALIS_SPOOL")
                .filter(|p| !p.is_empty())
                .context("VISUALIS_SPOOL is required")?;
            (PathBuf::from(dir), definition(&id, session.trim(), true)?)
        } else if args.fixture {
            (
                args.out.join("fixture-spool"),
                definition("atse-fixture", "atse-local", false)?,
            )
        } else {
            return Ok(Self::default());
        };
        let d = if let Some(seconds) = args.seconds {
            repeated::definition(d, seconds, gpu)?
        } else {
            d
        };
        let live = visualis::Live::new(&spool, d)?;
        let progress = json!({"phase":"Ready","index":0,"groups":0,"best":null,"minimum":null,
            "prior":32,"target":31,"cells":0,"copies":null,"device":null,"wall":null});
        Ok(Self {
            live: Some(live),
            stats: args.seconds.map(|_| repeated::Stats::default()),
            progress,
            ..Self::default()
        })
    }

    fn datasets(&self) -> Value {
        if let Some(stats) = &self.stats {
            return stats.datasets(self.progress.clone());
        }
        let mut d = json!({"progress":[self.progress]});
        for (i, start) in [36, 35].into_iter().enumerate() {
            let rows = (31..start)
                .map(|r| {
                    let hits = self.arms.each_ref().map(|arm| {
                        arm.as_ref()
                            .map(|mins| mins.iter().skip(i).step_by(2).filter(|&&m| m <= r).count())
                    });
                    json!({"threshold":format!("≤{r}"),"control":hits[0],"evolved":hits[1]})
                })
                .collect::<Vec<_>>();
            d[format!("from{start}")] = json!(rows);
        }
        d
    }

    pub fn start(&self, gpu: bool) -> Result<()> {
        if let Some(live) = &self.live {
            if gpu {
                live.start(self.datasets())?;
            } else {
                live.emit(self.datasets(), "running")?;
            }
        }
        Ok(())
    }

    pub fn panel(&mut self, phase: &str, t: &Trial, cells: usize) -> Result<()> {
        let Some(live) = &self.live else {
            return Ok(());
        };
        let o = &t.o;
        if let Some(arm) = ["control", "evolved"].iter().position(|&s| s == phase) {
            self.arms[arm] = Some(o.best_by_group.clone());
        }
        let minimum = *o
            .best_by_group
            .iter()
            .min()
            .context("missing group minima")? as u64;
        let best = self.progress["best"]
            .as_u64()
            .unwrap_or(minimum)
            .min(minimum);
        let speed = |s: f64| (s > 0.).then(|| o.flips as f64 / (s * 1e6));
        self.progress = json!({"phase":phase,"index":self.progress["index"].as_u64().unwrap()+1,
            "cells":cells,"groups":o.groups,"minimum":minimum,"best":best,"copies":o.copies,
            "device":t.device.and_then(speed),"wall":speed(t.wall),"target":31,"prior":32});
        if let Some(stats) = &mut self.stats {
            stats.account(phase, t);
            return Ok(());
        }
        live.emit(self.datasets(), "running")
    }

    pub fn paired(&mut self, elapsed: f64) -> Result<()> {
        let s = self.stats.as_mut().context("missing paired counters")?;
        let [a, b] = std::mem::take(&mut self.arms);
        s.pair(
            &a.context("missing control")?,
            &b.context("missing evolved")?,
            elapsed,
        )?;
        if s.rounds == 1 || elapsed - s.last_sample >= 5. {
            s.last_sample = elapsed;
            self.progress["phase"] = json!("Evolution + paired tests");
            self.live
                .as_ref()
                .unwrap()
                .emit(self.datasets(), "running")?;
        }
        Ok(())
    }

    pub fn totals(&mut self, elapsed: f64, rounds: u32) -> Result<Value> {
        let s = self.stats.as_mut().context("missing paired counters")?;
        ensure!(s.rounds == rounds, "inconsistent round counts");
        s.elapsed = elapsed;
        Ok(
            json!({"stats":s,"arms":["control","evolved"],"starts":[36,35],
            "thresholds":[31,32,33,34,35],"all_panels":self.progress["index"],"best":self.progress["best"]}),
        )
    }

    pub fn finish(&mut self, status: &str) -> Result<()> {
        if let Some(live) = &self.live {
            self.progress["phase"] = json!(status);
            live.emit(self.datasets(), status)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dashboard_keeps_start_lengths_and_pending_arms_separate() {
        let mut m = Monitor {
            arms: [Some(vec![32, 35, 34, 33]), None],
            ..Default::default()
        };
        let d = m.datasets();
        assert_eq!(d["from36"][1]["control"], 1);
        assert_eq!(d["from35"][1]["control"], 0);
        assert_eq!(d["from35"][2]["control"], 1);
        assert_eq!(d["from36"][4]["control"], 2);
        assert!(d["from35"][2]["evolved"].is_null());
        m.arms[1] = Some(vec![34, 32, 31, 34]);
        let d = m.datasets();
        assert_eq!(d["from36"][0]["evolved"], 1);
        assert_eq!(d["from35"][1]["evolved"], 1);
    }

    #[test]
    fn validate_layout_and_reject_invalid_run_ids_before_writing() {
        assert!(definition("../escape", "ss4", true).is_err());
        assert!(definition("ss4", "", true).is_err());
        for gpu in [false, true] {
            let d = definition("ss4", "test", gpu).unwrap();
            let widgets = d["widgets"].as_array().unwrap();
            assert_eq!(widgets.iter().filter(|w| w["kind"] == "chart").count(), 6);
        }
    }
}
