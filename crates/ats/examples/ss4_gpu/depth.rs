//! Policy attribution stays paired: a walk can belong to all three selections.
//! Both checkpoints refer to the same walk, so never sum across horizons.
use super::*;

const POLICIES: [&str; 3] = ["Uniform", "State", "State + history"];
const HORIZONS: [&str; 2] = ["4,096", "65,536"];
const LEVELS: [u8; 4] = [35, 34, 33, 32];

#[derive(Clone, Copy)]
struct Record {
    best: u8,
    first: Option<(u64, u64, usize)>,
    counts: [u64; 4],
}

impl Record {
    fn observe(&mut self, rank: u8, batch: u64, seed: u64, walker: usize) {
        if rank < self.best {
            self.best = rank;
            self.first = Some((batch, seed, walker));
        }
        for (total, level) in self.counts.iter_mut().zip(LEVELS) {
            *total += u64::from(rank <= level);
        }
    }
}

pub struct Depth {
    records: [[Record; 3]; 2],
    pending: Vec<Value>,
}

impl Default for Depth {
    fn default() -> Self {
        let mut d = Self {
            records: [[Record {
                best: 36,
                first: None,
                counts: [0; 4],
            }; 3]; 2],
            pending: vec![],
        };
        d.point(0);
        d
    }
}

impl Totals {
    // All lengths here are CPU-verified best lengths, never transient ranks.
    pub fn record_batch(&mut self, p: &Panel, short: &[u8], long: &[u8]) -> Result<()> {
        ensure!(short.len() == WALKS && long.len() == WALKS);
        ensure!(short
            .iter()
            .zip(long)
            .all(|(&a, &b)| b > 0 && b <= a && a <= 36));
        self.batches += 1;
        for (h, ranks) in [short, long].iter().enumerate() {
            for (w, &rank) in ranks.iter().enumerate() {
                if rank > 35 {
                    continue;
                }
                let i = owner(w);
                self.hits[h][i] += 1;
                self.best = self.best.min(rank as usize);
                for (k, ids) in p.picks.iter().enumerate() {
                    if k == 0 || ids[i / 4] == i {
                        self.depth.records[h][k].observe(rank, self.batches, p.seeds[i], w);
                    }
                }
            }
        }
        self.depth.point(self.batches);
        Ok(())
    }

    pub fn depth_data(&mut self, p: &Panel) -> Value {
        let mut summary = Vec::new();
        let mut first = json!({});
        for (h, horizon) in HORIZONS.iter().enumerate().rev() {
            for (k, policy) in POLICIES.iter().enumerate() {
                let r = self.depth.records[h][k];
                let walks = self.batches * (EACH * p.picks[k].len()) as u64;
                let [a, b, c, d] = r.counts;
                let mut row = json!({"policy":policy,"steps":horizon,"walks":walks,
                    "best":r.best,"batch":r.first.map(|x|x.0),"seed":r.first.map(|x|x.1),
                    "walker":r.first.map(|x|x.2),"le35":a,"le34":b,"le33":c,"le32":d});
                for (level, count) in LEVELS.iter().zip(r.counts) {
                    row[format!("pct{level}")] = if walks == 0 {
                        Value::Null
                    } else {
                        json!(100.0 * count as f64 / walks as f64)
                    };
                }
                summary.push(row);
                if h == 1 {
                    first[format!("p{k}")] = json!(match r.first {
                        Some((batch, seed, _)) =>
                            format!("{} · seed {seed} · batch {batch}", r.best),
                        None => "36 · start".to_string(),
                    });
                }
            }
        }
        json!({"depth":std::mem::take(&mut self.depth.pending), "breakdown":summary, "first_best":[first]})
    }
}

impl Depth {
    fn point(&mut self, batch: u64) {
        let mut row = json!({"batch":batch});
        for (h, horizon) in self.records.iter().enumerate() {
            for (k, r) in horizon.iter().enumerate() {
                row[format!("b_{h}_{k}")] = json!(r.best);
                for (level, count) in LEVELS.iter().zip(r.counts) {
                    row[format!("n{level}_{h}_{k}")] = json!(count);
                }
            }
        }
        self.pending.push(row);
    }
}

fn integer(id: &str, label: &str) -> Value {
    json!({"id":id,"label":label,"type":"integer","domain":"discrete","min":0,"max":null,"quantization":1})
}
fn string(id: &str, label: &str) -> Value {
    json!({"id":id,"label":label,"type":"string","domain":"categorical"})
}

pub fn add_charts(d: &mut Value, replay: bool) {
    let mut fields = vec![integer("batch", "Complete batches")];
    let mut table = vec![
        string("policy", "Selection"),
        string("steps", "Steps"),
        integer("walks", "Walks"),
        integer("best", "Best"),
    ];
    for (key, title) in [
        ("batch", "First batch"),
        ("seed", "Start seed"),
        ("walker", "Walker"),
    ] {
        let mut f = integer(key, title);
        f["nullable"] = json!(true);
        table.push(f);
    }
    for level in LEVELS {
        table.push(integer(&format!("le{level}"), &format!("≤{level}")));
        table.push(
            json!({"id":format!("pct{level}"),"label":format!("≤{level} (%)"),"type":"number",
            "domain":"continuous","min":0,"max":100,"precision":5,"nullable":true}),
        );
    }
    let mut labels = vec![];
    let mut cards = vec![];
    let widgets = d["widgets"].as_array_mut().unwrap();
    for (k, name) in POLICIES.iter().enumerate() {
        let key = format!("p{k}");
        labels.push(string(&key, name));
        widgets.push(json!({"kind":"kpi","id":key,"title":name,"datasets":["first_best"],"field":key,"reduce":"last"}));
        cards.push(key);
    }
    let mut ranks = vec![];
    let mut counts = vec![];
    for (metric, title) in [
        ("b", "Best F2 length"),
        ("n32", "≤32"),
        ("n33", "≤33"),
        ("n34", "≤34"),
        ("n35", "≤35"),
    ] {
        let best = metric == "b";
        for (h, steps) in HORIZONS.iter().enumerate() {
            let id = format!("{metric}_{h}");
            let mut lines = vec![];
            for (k, name) in POLICIES.iter().enumerate() {
                let key = format!("{id}_{k}");
                fields.push(integer(&key, &format!("{name} · {title}")));
                let mut line = json!({"type":"line","name":name,"datasetIndex":0,"showSymbol":false,
                    "step":"end","encode":{"x":"batch","y":key}});
                if best {
                    // A shared best can otherwise hide the uniform line completely.
                    line["lineStyle"] =
                        json!({"width":([5,3,2][k]),"type":(["solid","dashed","dotted"][k])});
                }
                lines.push(line);
            }
            let mut y = json!({"type":"value","name":"Walks","min":0,"minInterval":1});
            if best {
                y = json!({"type":"value","name":"Length","scale":true,"max":36,"minInterval":1});
            }
            widgets.push(json!({"id":id,"kind":"chart","datasets":["depth"],
                "title":format!("{title} · {steps} steps"),
                "option":{"xAxis":{"type":"value","name":"Batch","min":0,"minInterval":1},"yAxis":y,"series":lines}}));
            if best {
                ranks.push(id);
            } else {
                counts.push(id);
            }
        }
    }
    widgets.push(json!({"kind":"table","id":"by_policy","title":"Walk counts, rates and first best by policy","datasets":["breakdown"]}));
    let datasets = d["datasets"].as_array_mut().unwrap();
    datasets.push(
        json!({"id":"depth","mode":if replay {"snapshot"} else {"append"},"dimensions":fields}),
    );
    datasets.push(json!({"id":"breakdown","mode":"snapshot","dimensions":table}));
    datasets.push(json!({"id":"first_best","mode":"snapshot","dimensions":labels}));
    let panels = d["layout"][0]["panels"].as_array_mut().unwrap();
    panels.insert(1,json!({"title":"Best F2 length at 65,536 steps · first recorded start","columns":3,"widgets":cards}));
    let work = panels.pop().unwrap();
    panels.push(json!({"title":"Best verified length by policy · lower is better","columns":2,"widgets":ranks}));
    panels.push(json!({"title":"Per-policy results","columns":1,"widgets":["by_policy"]}));
    panels.push(json!({"title":"Cumulative walks reaching each threshold · Uniform uses 4× as many walks","columns":2,"widgets":counts}));
    panels.push(work);
    d["description"]=json!(format!("{} Rank charts use completed batches. Counts include all walks reaching the threshold or better. Each batch has 3,072 Uniform walks. Each model selects 768 of those walks. Selections may overlap. Compare rates in the table. First best uses the earliest batch and lowest walker ID at that checkpoint. Seed identifies the starting scheme. Steps are paired checkpoints.", d["description"].as_str().unwrap()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panel() -> Panel {
        let all: Vec<_> = (0..N).collect();
        let state = (0..N).step_by(4).collect();
        let history = (1..N).step_by(4).collect();
        Panel {
            seeds: (200..200 + N as u64).collect(),
            #[cfg(feature = "gpu")]
            starts: Vec::new(),
            picks: [all, state, history],
        }
    }

    #[test]
    fn paired_counts_and_attribution() -> Result<()> {
        let panel = panel();
        let mut totals = Totals::new();
        let init = totals.depth_data(&panel);
        assert!(init["breakdown"][0]["pct35"].is_null());
        assert_eq!(init["depth"][0]["batch"], 0);
        let mut short = vec![36; WALKS];
        let mut long = short.clone();
        short[0] = 35;
        long[0] = 34;
        // The shifted walker class at w=N belongs to start 1.
        long[N] = 32;
        totals.record_batch(&panel, &short, &long)?;
        let first = totals.depth_data(&panel);
        assert_eq!(first["depth"].as_array().unwrap().len(), 1);
        let row = &first["depth"][0];
        assert_eq!(row["n35_1_0"], 2);
        assert_eq!(row["n34_1_0"], 2);
        assert_eq!(row["n33_1_0"], 1);
        assert_eq!(row["n32_1_0"], 1);
        assert_eq!(row["n32_1_1"], 0);
        assert_eq!(row["n32_1_2"], 1);
        assert_eq!(row["n35_0_2"], 0);
        assert_eq!(first["breakdown"][2]["seed"], 201);
        assert_eq!(first["breakdown"][2]["walker"], N);
        assert_eq!(first["breakdown"][2]["walks"], WALKS / 4);
        assert_eq!(first["breakdown"][0]["walks"], WALKS);
        long[0] = 32;
        totals.record_batch(&panel, &short, &long)?;
        let next = totals.depth_data(&panel);
        assert_eq!(next["depth"][0]["n32_1_0"], 3);
        assert_eq!(next["breakdown"][0]["batch"], 1);
        assert_eq!(next["breakdown"][1]["batch"], 2);
        assert_eq!(next["breakdown"][0]["seed"], 201);
        assert_eq!(next["breakdown"][1]["seed"], 200);
        assert_eq!(next["breakdown"][1]["best"], 32);
        assert_eq!(next["breakdown"][4]["best"], 35);
        assert_eq!(next["breakdown"][2]["pct32"], 100.0 / (WALKS / 4) as f64);
        Ok(())
    }

    #[test]
    fn shared_starts_and_invalid_batches() -> Result<()> {
        let mut p = panel();
        p.picks[2][0] = p.picks[1][0];
        let mut t = Totals::new();
        let mut ranks = vec![36; WALKS];
        ranks[0] = 31;
        assert!(t.record_batch(&p, &ranks, &ranks[1..]).is_err());
        assert!(t.record_batch(&p, &ranks, &vec![36; WALKS]).is_err());
        assert_eq!(t.batches, 0);
        t.record_batch(&p, &ranks, &ranks)?;
        let data = t.depth_data(&p);
        for row in data["breakdown"].as_array().unwrap() {
            assert_eq!(row["le32"], 1);
            assert_eq!(row["best"], 31);
        }
        Ok(())
    }
}
