//! Verified lift diagnostics for a single finite-field search attempt.
#![cfg_attr(not(feature = "gpu"), allow(dead_code))]
use crate::harvester::HarvestSnapshot;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Instant;

#[derive(Default)]
pub struct Events {
    best_z: Option<usize>,
    best_q: Option<usize>,
    best_zt: Option<(usize, Instant)>,
    recent: VecDeque<(Instant, usize, bool)>,
    points: BTreeSet<(usize, u32)>,
    minima: BTreeMap<usize, u32>,
}

impl Events {
    pub fn record(&mut self, now: Instant, rank: usize, class: Option<&str>, nnz: Option<u32>) {
        self.expire(now);
        self.recent.push_back((now, rank, class == Some("ZT")));
        match class {
            Some("ZT") => {
                if self.best_zt.is_none_or(|(r, _)| rank < r) {
                    self.best_zt = Some((rank, now));
                }
                if let Some(n) = nnz {
                    if self.points.len() < 4096 {
                        self.points.insert((rank, n));
                    }
                    self.minima
                        .entry(rank)
                        .and_modify(|x| *x = (*x).min(n))
                        .or_insert(n);
                }
            }
            Some("Z") => self.best_z = Some(self.best_z.unwrap_or(rank).min(rank)),
            Some("Q") => self.best_q = Some(self.best_q.unwrap_or(rank).min(rank)),
            _ => {}
        }
    }

    fn expire(&mut self, now: Instant) {
        while self
            .recent
            .front()
            .is_some_and(|(t, _, _)| now.duration_since(*t).as_secs() >= 300)
        {
            self.recent.pop_front();
        }
    }

    pub fn snapshot(&mut self, now: Instant) -> Summary {
        self.expire(now);
        let mut recent = BTreeMap::new();
        for &(_, rank, ok) in &self.recent {
            let counts = recent.entry(rank).or_insert([0u64; 2]);
            counts[0] += 1;
            counts[1] += ok as u64;
        }
        let mut lowest = u32::MAX;
        let mut frontier = vec![];
        for (&rank, &n) in &self.minima {
            if n < lowest {
                frontier.push((rank, n));
                lowest = n;
            }
        }
        Summary {
            z: self.best_z,
            q: self.best_q,
            zt: self.best_zt,
            recent,
            points: self.points.iter().copied().collect(),
            frontier,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct Summary {
    z: Option<usize>,
    q: Option<usize>,
    zt: Option<(usize, Instant)>,
    recent: BTreeMap<usize, [u64; 2]>,
    points: Vec<(usize, u32)>,
    frontier: Vec<(usize, u32)>,
}

#[derive(Default)]
pub struct View {
    previous: [u64; 4],
    last_s: f64,
    history: Vec<Value>,
}

fn ratio(n: u64, d: u64) -> Option<f64> {
    (d > 0).then(|| 100.0 * n as f64 / d as f64)
}

impl View {
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &mut self,
        h: &HarvestSnapshot,
        start: Instant,
        now: Instant,
        rank: usize,
        last_drop: f64,
        reference: Option<u64>,
        seed: u64,
        reseeds: u64,
        finished: bool,
    ) -> Map<String, Value> {
        let s = &h.details;
        let elapsed = now.duration_since(start).as_secs_f64();
        let dt = elapsed - self.last_s;
        let counts = [
            h.submitted,
            h.tested,
            h.lifted_zt,
            h.submitted + h.duplicates + h.rejected_full,
        ];
        let rates =
            [0, 1, 2, 3].map(|i| (dt > 0.0).then(|| (counts[i] - self.previous[i]) as f64 / dt));
        self.previous = counts;
        self.last_s = elapsed;
        let zt = s.zt.map(|x| x.0);
        let delta = reference.zip(zt).map(|(r, z)| z as i64 - r as i64);
        let zt_age =
            s.zt.filter(|(r, _)| reference.is_none_or(|b| (*r as u64) < b))
                .map_or(elapsed, |(_, t)| now.duration_since(t).as_secs_f64());
        let mut recent = [0u64; 2];
        let by_rank: Vec<_> = h.buckets.iter().map(|(&r,b)| {
            let [tested,ok] = s.recent.get(&r).copied().unwrap_or_default();
            recent[0]+=tested;
            recent[1]+=ok;
            json!({"rank":r,"overall":ratio(b[3],b[0]),"recent":ratio(ok,tested),"tested":b[0],"last_tests":tested})
        }).collect();
        self.history.push(json!({"time":crate::telemetry::now(),"mod":rank,"zt":zt,"z":s.z,"q":s.q,
            "observed":rates[3],"submitted":rates[0],"tested":rates[1],"verified":rates[2],"rolling":ratio(recent[1],recent[0]),
            "overall":ratio(h.lifted_zt,h.tested),"mod_age":(elapsed-last_drop).max(0.0),"zt_age":zt_age}));
        if self.history.len() > 512 {
            self.history = self.history.drain(..).step_by(2).collect();
        }
        let rows = |points: &[(usize, u32)]| {
            Value::Array(
                points
                    .iter()
                    .map(|&(r, n)| json!({"rank":r,"nnz":n}))
                    .collect(),
            )
        };
        Map::from_iter([
            ("lift-trace".into(), json!(self.history)),
            ("lift-yield".into(), json!(by_rank)),
            ("zt-points".into(), rows(&s.points)),
            ("zt-pareto".into(), rows(&s.frontier)),
            (
                "lift-current".into(),
                json!([{"zt":zt,"delta":delta,
                "per_min":(elapsed>0.0).then(||60.0*h.lifted_zt as f64/elapsed),
                "backlog":if finished{0}else{h.queued},"undrained":if finished{h.queued}else{0},
                "seed":seed.to_string(),"reseeds":reseeds,"reference":reference}]),
            ),
        ])
    }
}

pub fn extend(d: &mut Value, ring: &str, reference: Option<u64>) {
    let count =
        |id: &str| json!({"id":id,"type":"integer","domain":"discrete","quantization":1,"min":0});
    let rank = |id: &str| json!({"id":id,"type":"integer","domain":"discrete","quantization":1,"min":1,"nullable":true});
    let real = |id: &str, unit: &str| json!({"id":id,"type":"number","unit":unit,"nullable":true,"precision":3,"min":0});
    let pct = |id: &str| json!({"id":id,"type":"number","unit":"%","nullable":true,"precision":1,"min":0,"max":100});
    let data = d["datasets"].as_array_mut().unwrap();
    data.push(json!({"id":"lift-current","mode":"snapshot","dimensions":[rank("zt"),rank("reference"),
        {"id":"delta","type":"integer","nullable":true},real("per_min","/min"),count("backlog"),count("undrained"),
        {"id":"seed","type":"string"},count("reseeds")]}));
    data.push(json!({"id":"lift-trace","mode":"snapshot","dimensions":[{"id":"time","type":"time"},rank("mod"),rank("zt"),rank("z"),rank("q"),
        real("observed","/s"),real("submitted","/s"),real("tested","/s"),real("verified","/s"),pct("overall"),pct("rolling"),real("mod_age","s"),real("zt_age","s")]}));
    data.push(json!({"id":"lift-yield","mode":"snapshot","dimensions":[count("rank"),pct("overall"),pct("recent"),count("tested"),count("last_tests")]}));
    for id in ["zt-points", "zt-pareto"] {
        data.push(json!({"id":id,"mode":"snapshot","dimensions":[count("rank"),count("nnz")]}));
    }
    let widgets = d["widgets"].as_array_mut().unwrap();
    for (field, title) in [
        ("zt", "Best verified Z_T"),
        ("delta", "Δ rank vs catalog"),
        ("per_min", "Verified Z_T / min"),
        ("backlog", "CPU queue"),
        ("seed", "Trial seed"),
        ("reseeds", "Reseeds"),
        ("reference", "Catalog Z_T"),
        ("undrained", "Untested at shutdown"),
    ] {
        widgets.push(json!({"id":format!("lift-{field}"),"kind":"kpi","datasets":["lift-current"],"field":field,"title":title,"reduce":"last"}));
    }
    let mut trace = |id: &str, title: &str, desc: &str, axis: Value, fields: &[(&str, &str)]| {
        let mut lines: Vec<_> = fields
            .iter()
            .map(|(field, name)| {
                json!({"type":"line","name":name,"datasetIndex":0,
            "showSymbol":true,"encode":{"x":"time","y":field}})
            })
            .collect();
        if id == "lift-rate" {
            lines.push(
                json!({"type":"line","name":"Candidates seen","datasetIndex":0,"yAxisIndex":1,
                "showSymbol":false,"encode":{"x":"time","y":"observed"}}),
            );
        }
        if id == "lift-rank" {
            for l in &mut lines {
                l["step"] = json!("end");
            }
            if let Some(r) = reference {
                lines[0]["markLine"] = json!({"data":[{"name":"Catalog Z_T","yAxis":r}]});
            }
        }
        widgets.push(json!({"id":id,"kind":"chart","title":title,"description":desc,"datasets":["lift-trace"],
            "option":{"xAxis":{"type":"time"},"yAxis":axis,"series":lines}}));
    };
    trace("lift-rank","Verified rank by coefficient class","Z excludes ternary witnesses. Q excludes integer witnesses. The dashed line marks the frozen Z_T record.",
        json!({"type":"value","name":"Rank","scale":true,"minInterval":1}), &[("mod",ring),("zt","Z_T"),("z","Z only"),("q","Q only")]);
    trace("lift-rate","Lifting throughput","Wall-time rates. Seen includes repeated candidates before queue filtering on the right axis. Admitted counts accepted submissions.",
        json!([{"type":"value","name":"Lifts and intake/s","min":0},{"type":"value","position":"right","name":"Seen/s","min":0}]),&[("submitted","Admitted"),("tested","Tested"),("verified","Verified Z_T")]);
    trace("lift-age","Time since improvement","Elapsed since start until the first strict rank drop. Z_T uses the pinned catalog when available.",
        json!({"type":"value","name":"Seconds","min":0}),&[("mod_age",ring),("zt_age","Z_T")]);
    let percent = json!({"type":"value","name":"Success (%)","min":0,"max":100});
    trace(
        "lift-success",
        "Z_T success over time",
        "Verified ternary lifts divided by completed tests. Gaps indicate no tests.",
        percent.clone(),
        &[("overall", "All tests"), ("rolling", "Last 5 min")],
    );
    widgets.push(json!({"id":"lift-by-rank","kind":"chart","title":"Z_T success by rank","datasets":["lift-yield"],
        "option":{"xAxis":{"type":"category","name":"Rank"},"yAxis":percent,"series":[
        {"type":"bar","datasetIndex":0,"name":"All tests","encode":{"x":"rank","y":"overall","tooltip":["overall","tested"]}},
        {"type":"bar","datasetIndex":0,"name":"Last 5 min","encode":{"x":"rank","y":"recent","tooltip":["recent","last_tests"]}}]}}));
    widgets.push(json!({"id":"lift-cloud","kind":"chart","title":"Z_T rank and sparsity","datasets":["zt-points","zt-pareto"],
        "description":"First 4096 distinct pairs. The frontier includes all verified ternary lifts and minimizes both coordinates.",
        "option":{"xAxis":{"type":"value","name":"Rank","scale":true,"minInterval":1},
        "yAxis":{"type":"value","name":"Nonzeros","scale":true,"minInterval":1},"series":[
        {"type":"scatter","name":"Verified Z_T","datasetIndex":0,"symbolSize":6,"encode":{"x":"rank","y":"nnz"}},
        {"type":"line","name":"Pareto frontier","datasetIndex":1,"symbolSize":10,"symbol":"diamond","encode":{"x":"rank","y":"nnz"}}]}}));
    d["layout"].as_array_mut().unwrap().insert(0,json!({"title":"Verified lifts","panels":[
        {"title":"Ternary objective","columns":4,"widgets":["lift-zt","lift-delta","lift-per_min","lift-backlog"]},
        {"title":"Trial context","columns":4,"widgets":["lift-seed","lift-reseeds","lift-reference","lift-undrained"]},
        {"title":"Search progress","columns":3,"widgets":["lift-rank","lift-age","lift-rate","lift-success","lift-by-rank","lift-cloud"]}
    ]}));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{policy::Method, telemetry};
    use std::{path::PathBuf, time::Duration};

    #[test]
    fn exact_classes_expiry_and_pareto() {
        let start = Instant::now();
        let mut events = Events::default();
        for (r, n, k) in [
            (418, 24, "ZT"),
            (418, 25, "ZT"),
            (419, 20, "ZT"),
            (420, 21, "ZT"),
            (415, 18, "Q"),
            (416, 22, "Z"),
        ] {
            events.record(start, r, Some(k), Some(n));
        }
        let now = start + Duration::from_secs(300);
        events.record(now, 418, None, None);
        let snap = events.snapshot(now);
        assert_eq!(snap.recent, BTreeMap::from([(418, [1, 0])]));
        assert_eq!(snap.frontier, [(418, 24), (419, 20)]);
        assert_eq!(snap.points.len(), 4);
        assert_eq!(
            (snap.zt.unwrap().0, snap.z, snap.q),
            (418, Some(416), Some(415))
        );
    }

    #[test]
    fn isolated_harvest_publisher() {
        let root = std::env::var_os("ATS_VIEW_TEST_SPOOL").map(PathBuf::from);
        let tmp = std::env::temp_dir().join(telemetry::id());
        let spool = root.as_ref().unwrap_or(&tmp);
        std::fs::create_dir_all(spool).unwrap();
        let id = format!("ats-test-{}", telemetry::id());
        let mut d = telemetry::definition(&id, "Test sk10", &[Method::Static]);
        extend(&mut d, "F2", Some(418));
        let panel = &d["layout"][0]["panels"][2];
        assert_eq!(panel["columns"], 3);
        assert_eq!(panel["widgets"].as_array().unwrap().len(), 6);
        let p = telemetry::Publisher::open_definition(spool, d).unwrap();
        let mut v = View::default();
        let start = Instant::now();
        let mut h = HarvestSnapshot::default();
        let initial = v.sample(&h, start, start, 418, 0.0, Some(418), 42, 0, false);
        assert!(initial["lift-trace"][0]["rolling"].is_null());
        assert!(initial["lift-current"][0]["zt"].is_null());
        p.emit(initial, "running");
        let mut events = Events::default();
        let end = start + Duration::from_secs(10);
        events.record(start + Duration::from_secs(6), 417, Some("ZT"), Some(5410));
        events.record(end, 417, Some("Q"), Some(6200));
        h.details = events.snapshot(end);
        h.submitted = 5;
        h.tested = 2;
        h.lifted_zt = 1;
        h.queued = 3;
        h.buckets.insert(417, [2, 2, 1, 1, 2]);
        let result = v.sample(&h, start, end, 417, 2.0, Some(418), 42, 1, true);
        let row = &result["lift-trace"][1];
        assert_eq!(row["rolling"], 50.0);
        assert_eq!(row["tested"], 0.2);
        assert_eq!(row["zt_age"], 4.0);
        assert_eq!(result["lift-current"][0]["delta"], -1);
        assert_eq!(result["lift-current"][0]["undrained"], 3);
        p.emit(result, "completed");
        drop(p);
        assert_eq!(
            std::fs::read_dir(spool.join(id).join("pending"))
                .unwrap()
                .count(),
            3
        );
        if root.is_none() {
            std::fs::remove_dir_all(tmp).unwrap();
        }
    }
}
