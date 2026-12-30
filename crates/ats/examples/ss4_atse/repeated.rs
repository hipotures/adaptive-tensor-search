//! Cumulative counts over complete control/winner pairs, split by starting length.
use super::*;
use serde_json::Value;

#[derive(Default, serde::Serialize)]
pub struct Stats {
    pub rounds: u32,
    pub groups: usize,              // paired groups per arm, both starting lengths
    pub hits: [[[usize; 5]; 2]; 2], // arm, start (36/35), threshold (31..=35)
    pub minima: [Option<usize>; 2],
    pub wins_ties_losses: [usize; 3],
    pub evolved_copies: u64,
    pub steps: u64,
    pub flips: u64,
    pub device_s: f64,
    pub panel_wall_s: f64,
    pub verification_s: f64,
    pub elapsed: f64,
    pub last_sample: f64,
}

impl Stats {
    pub fn account(&mut self, phase: &str, trial: &Trial) {
        self.steps += trial.o.steps;
        self.flips += trial.o.flips;
        self.device_s += trial.device.unwrap_or_default();
        self.panel_wall_s += trial.wall;
        self.verification_s += trial.verify;
        if phase == "evolved" {
            self.evolved_copies += trial.o.copies;
        }
    }

    pub fn pair(&mut self, control: &[usize], evolved: &[usize], elapsed: f64) -> Result<()> {
        ensure!(
            !control.is_empty()
                && control.len().is_multiple_of(2)
                && control.len() == evolved.len(),
            "unequal or incomplete paired panels"
        );
        for (i, (&a, &b)) in control.iter().zip(evolved).enumerate() {
            self.wins_ties_losses[if b < a {
                0
            } else if b == a {
                1
            } else {
                2
            }] += 1;
            for (arm, m) in [a, b].into_iter().enumerate() {
                let v = &mut self.minima[arm];
                *v = Some(v.unwrap_or(m).min(m));
                for (j, hits) in self.hits[arm][i % 2].iter_mut().enumerate() {
                    *hits += usize::from(m <= 31 + j);
                }
            }
        }
        self.elapsed = elapsed;
        self.groups += control.len();
        self.rounds += 1;
        Ok(())
    }

    pub fn datasets(&self, mut row: Value) -> Value {
        let rate = |s: f64| (s > 0.).then(|| self.flips as f64 / (s * 1e6));
        row["time"] =
            json!(chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true));
        row["elapsed"] = json!(self.elapsed);
        row["groups"] = json!(self.groups);
        row["rounds"] = json!(self.rounds);
        row["copies"] = json!(self.evolved_copies);
        row["wall"] = json!(rate(self.elapsed));
        row["device"] = json!(rate(self.device_s));
        row["control_min"] = json!(self.minima[0]);
        row["evolved_min"] = json!(self.minima[1]);
        let mut data = json!({});
        for (i, start) in [36, 35].into_iter().enumerate() {
            let mut rows = vec![];
            for r in 31..start {
                let [a, b] = self.hits.map(|h| (self.groups > 0).then_some(h[i][r - 31]));
                rows.push(json!({"threshold":format!("≤{r}"),"control":a,"evolved":b}));
                if r <= 34 {
                    for (key, n) in [("control", a), ("evolved", b)] {
                        row[format!("{key}_{start}_{r}")] =
                            json!(n.map(|x| 100. * x as f64 / (self.groups / 2) as f64));
                    }
                }
            }
            data[format!("from{start}")] = json!(rows);
        }
        data["progress"] = json!([row]);
        data
    }
}

pub fn definition(mut d: Value, seconds: u32, gpu: bool) -> Result<Value> {
    let title = if gpu {
        format!("SS4 · ATS-E · Rust CUDA · {seconds} s")
    } else {
        "SS4 · ATS-E · offline paired fixture".to_owned()
    };
    d["title"] = json!(title);
    d["session"]["title"] = json!(title);
    d["description"]=json!("Each round evolves 24 policies at 38 and 37, then freezes the winner and compares it with control at 36 and 35. New sources each round. Each test quartet repeats with different streams. Rates use paired groups for each start. Length 32 is the local F2 reference. Search time excludes Visualis setup and the CUDA parity check.");
    let dims = d["datasets"][0]["dimensions"].as_array_mut().unwrap();
    dims.extend([
        json!({"id":"time","type":"time","domain":"temporal"}),
        json!({"id":"elapsed","label":"Search time","unit":"s","type":"number","domain":"continuous","min":0}),
        monitor::integer("rounds","Paired rounds",false),
        monitor::integer("control_min","Control best",true),
        monitor::integer("evolved_min","Evolved best",true)
    ]);
    let mut charts = vec![];
    let mut ids = vec![];
    for threshold in [33, 32, 31, 34] {
        for start in [36, 35] {
            let key = format!("hit_{start}_{threshold}");
            let a = format!("control_{start}_{threshold}");
            let b = format!("evolved_{start}_{threshold}");
            for k in [&a, &b] {
                dims.push(
                    json!({"id":k,"label":k,"type":"number","domain":"continuous","min":0,"max":100,
                    "nullable":true,"precision":4,"unit":"%"}),
                );
            }
            charts.push(monitor::line(
                &key,
                &format!("{start} → ≤{threshold}"),
                "Groups (%)",
                &[(&a, "Control"), (&b, "Evolved")],
            ));
            ids.push(key);
        }
    }
    let widgets = d["widgets"].as_array_mut().unwrap();
    widgets.extend(charts);
    for w in widgets {
        match w["id"].as_str().unwrap() {
            "index" => {
                w["title"] = json!("Completed rounds");
                w["field"] = json!("rounds");
            }
            "groups" => w["title"] = json!("Paired test groups"),
            "moves" => w["title"] = json!("Evolved copies in testing · cumulative"),
            "speed" => w["title"] = json!("Throughput · cumulative"),
            "archive" => w["title"] = json!("Archive occupancy · latest round"),
            "lengths" => {
                *w = monitor::line(
                    "lengths",
                    "Best test length by policy",
                    "Length",
                    &[
                        ("control_min", "Control"),
                        ("evolved_min", "Evolved"),
                        ("target", "Target"),
                    ],
                )
            }
            _ => {}
        }
        if w["option"]["xAxis"]["type"] == "value" {
            w["option"]["xAxis"] = json!({"type":"value","name":"Elapsed (s)","min":0});
            for s in w["option"]["series"].as_array_mut().unwrap() {
                s["encode"]["x"] = json!("elapsed");
                if s["name"] == "Evolved" {
                    s["lineStyle"] = json!({"type":"dashed"});
                }
            }
        }
    }
    d["layout"][1]["panels"].as_array_mut().unwrap().insert(
        0,
        json!({"title":"Cumulative success by starting length","columns":2,"widgets":ids}),
    );
    // Installed Visualis supports run metadata newer than the pinned validator.
    mv_protocol::validate_definition(&d)?;
    d["run"] = json!({"budget_s":seconds,"cadence_s":5});
    Ok(d)
}

#[test]
fn paired_rates_and_counts() {
    let mut s = Stats::default();
    let empty = s.datasets(json!({}));
    assert!(empty["progress"][0]["control_35_33"].is_null());
    assert!(s.pair(&[35, 34], &[33], 1.).is_err());
    s.pair(&[34, 35, 34, 32], &[34, 33, 31, 33], 2.).unwrap();
    s.pair(&[34, 35, 34, 35], &[35, 33, 31, 33], 3.).unwrap();
    let d = s.datasets(json!({}));
    assert_eq!(d["progress"][0]["evolved_35_33"], 100.);
    assert_eq!(d["progress"][0]["control_35_33"], 25.);
    assert_eq!(d["progress"][0]["evolved_36_31"], 50.);
    assert_eq!(d["from36"][0]["evolved"], 2);
    assert_eq!(s.wins_ties_losses, [5, 1, 2]);
}
