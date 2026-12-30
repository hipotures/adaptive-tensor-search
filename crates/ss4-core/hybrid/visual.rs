use super::*;
include!("../shared/spool.rs");
pub fn summary(s: &Study) -> Value {
    let counts = |f: fn(&Case) -> usize| s.cases.iter().map(f).sum::<usize>();
    let cursors = |f: fn(&Cursor) -> u64| s.cases.iter().flat_map(|x| &x.pivot).map(f).sum::<u64>();
    let profile = s.shapes().into_keys().collect::<Vec<_>>().join(", ");
    json!({"level":s.n,"profile":if profile.is_empty(){"Exhausted"}else{&profile},"open":s.open_masks(),"orbits":counts(|x|x.open() as usize),
 "left":counts(Case::left),"blocked":cursors(|x|x.candidate as u64),"edges":cursors(|x|x.edges),"models":cursors(|x|x.models),"pending":counts(|x|x.cells.len()),
 "confirmed":counts(|x|x.confirmed),"cut":counts(|x|x.rank_cut),"checks":counts(|x|x.checks),"steps":s.gpu.flips,"kernel":s.gpu.kernel_us/1000,"overlap":s.gpu.overlap_ms,"batch":if s.gpu.code.is_empty(){"Starting"}else{&s.gpu.code},"satstarts":s.gpu.sat,"pivotstarts":s.gpu.pivot,"free":s.gpu.free,"verified":s.gpu.verified,"rate":s.gpu.rate,
 "depth":s.cases.iter().map(|x|x.depth).max().unwrap_or(0),"walk_ms":s.gpu.wall_ms,"sat_ms":counts(|x|x.sat_ms as usize)})
}
pub struct View {
    dir: PathBuf,
    id: String,
    seen: usize,
    events: usize,
    best: Option<u64>,
}
impl View {
    pub fn new(seconds: u64) -> Self {
        let id = env::var("A2_RUN_ID").unwrap_or_else(|_| format!("ss4-{}", uid()));
        let session = env::var("A2_SESSION").unwrap_or_else(|_| id.clone());
        let dir = PathBuf::from(env::var("VISUALIS_SPOOL").unwrap()).join(&id);
        fs::create_dir(&dir).unwrap();
        for d in ["definitions", "pending"] {
            fs::create_dir(dir.join(d)).unwrap()
        }
        let mut def: Value = serde_json::from_str(include_str!("definition.json")).unwrap();
        def["experiment_id"] = json!(id);
        def["session"]["id"] = json!(session);
        def["run"]["budget_s"] = json!(seconds);
        put(&dir.join("definitions"), "00000001.json", &def);
        Self {
            dir,
            id,
            seen: 0,
            events: 0,
            best: None,
        }
    }
    pub fn emit(&mut self, s: &Study, phase: &str, status: &str) {
        let out = std::process::Command::new("date")
            .args(["-u", "+%Y-%m-%dT%H:%M:%S.%3NZ"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let utc = String::from_utf8(out.stdout).unwrap();
        let now = utc.trim();
        let mut totals = summary(s);
        totals["phase"] = json!(phase);
        let mut trace = totals.clone();
        trace["utc"] = json!(now);
        trace["seconds"] = json!(s.elapsed / 1000);
        let mut shapes = vec![];
        for (profile, _) in profiles(s.n) {
            let orbits = s
                .cases
                .iter()
                .filter(|x| x.open() && x.profile == profile)
                .count();
            shapes.push(json!({"profile":profile,"orbits":orbits,"open":s.shapes().get(&profile).copied().unwrap_or(0)}))
        }
        let mut ds = json!({"metrics":[totals],"trace":[trace],"shapes":shapes});
        geometry(s, &mut ds);
        let mut rows = vec![];
        // On resume keep the inherited best. Bound the initial replay so
        // old measurements cannot overflow the immutable protocol frame.
        let chunk = &s.events[self.events..];
        for e in chunk.iter().filter(|e| e["phase"] == "CUDA residual") {
            let n = e["best_total"].as_u64().unwrap();
            self.best = Some(self.best.map_or(n, |b| b.min(n)));
            rows.push(json!({"elapsed":e["end_ms"].as_u64().unwrap() as f64/1000.,
                "orbit":e["orbit"],"current":e["current_min"],"median":e["current_median"],
                "maximum":e["current_max"],"residual":e["best_residual"],
                "batchbest":n,"best":self.best,"target":31}));
        }
        self.events = s.events.len();
        if !rows.is_empty() {
            if rows.len() > 512 {
                rows.drain(..rows.len() - 512);
            }
            ds["cudaRanks"] = json!(rows);
        }
        let screens: Vec<_> = s
            .cases
            .iter()
            .flat_map(|x| x.pivot.iter())
            .filter_map(|x| x.screen.as_ref())
            .collect();
        ds["decisions"] = json!([{"status":s.witness.as_ref().map_or_else(||"Searching".to_string(),|w|format!("VERIFIED ≤31 · {}",w.len())),
          "screens":screens.len(),"cuts":screens.iter().filter(|x|x.excluded()).count(),
          "koszul":screens.iter().map(|x|x.koszul_tests).sum::<usize>(), "kcuts":screens.iter().map(|x|x.koszul_cuts).sum::<usize>(), "splits":screens.iter().map(|x|x.split_nodes).sum::<usize>(), "peeled":screens.iter().map(|x|x.removed).sum::<usize>(),
          "reviews":screens.iter().map(|x|x.sat.len()).sum::<usize>()}]);
        if s.history.len() > self.seen {
            let entries:Vec<_>=s.history[self.seen..].iter().map(|e|{
        let p=e["profiles"].as_object().unwrap().keys().cloned().collect::<Vec<_>>().join(", ");
        json!({"utc":now,"level":e["level"],"profile":if p.is_empty(){"Exhausted"}else{&p},"open":e["open"],"seconds":e["elapsed_ms"].as_u64().unwrap_or(0)/1000,
        "state":e["closed"].as_str().map_or_else(||"Enter level".to_string(),|c|format!("Closed {c}"))})
      }).collect();
            ds["changes"] = json!(entries);
            self.seen = s.history.len();
        }
        let msg = uid();
        put(
            &self.dir.join("pending"),
            &format!("{msg}.json"),
            &json!({"protocol_version":1,"experiment_id":self.id,"definition_version":1,"measurement_id":msg,"observed_at":now,"status":status,"datasets":ds}),
        );
    }
}

fn geometry(s: &Study, ds: &mut Value) {
    let mut slots = [vec![], vec![]];
    let mut map = [0; 4096];
    for c in s.cases.iter().filter(|x| x.open()) {
        for p in &c.pivot {
            if !p.closed() {
                map[p.p] += 1
            }
        }
    }
    let mut examples: BTreeMap<&str, Vec<&Case>> = BTreeMap::new();
    for x in s.cases.iter().filter(|x| x.open()) {
        examples.entry(&x.profile).or_default().push(x)
    }
    for c in (0..12)
        .flat_map(|i| examples.values().filter_map(move |v| v.get(i)))
        .take(12)
    {
        let ids = indices(&c.code);
        for j in 0..16 {
            slots[ids.contains(&j) as usize].push(json!({"x":j+1+j/4,"name":format!("{} · {}",c.profile,c.code),"slot":format!("{j:x}")}));
        }
    }
    ds["keep"] = json!(slots[0]);
    ds["release"] = json!(slots[1]);
    let tiles: Vec<_> = if s.n == 7 {
        map.iter().enumerate().map(|(i,count)|json!({"col":format!("{:02}",i%64),"row":format!("{:02}",i/64),"count":count})).collect()
    } else {
        vec![]
    };
    ds["matrix"] = json!(tiles);
    let mut data: [Vec<Value>; 5] = Default::default();
    let recent = s
        .events
        .iter()
        .rev()
        .find(|e| e.get("path").is_some())
        .and_then(|e| e["orbit"].as_str());
    if let Some(c) = s
        .cases
        .iter()
        .find(|c| c.open() && Some(&c.code[..]) == recent)
        .or_else(|| s.cases.iter().find(|x| x.open()))
    {
        let t = Problem::new(&c.code);
        let path = &c.cells.last().unwrap().path;
        let first = path.len().saturating_sub(5);
        let node = |k: usize, d: usize| json!({"k":k,"depth":d,"name":c.code});
        let mut parent = node(
            if first == 0 {
                t.r / 2
            } else {
                path[first - 1] as usize
            },
            first,
        );
        data[4].push(parent.clone());
        data[0].push(parent.clone());
        for depth in first..path.len() {
            let start = Cell {
                path: path[..depth].to_vec(),
                review: false,
            };
            let (children, dead) = t.children(&start);
            let select = path[depth] as usize;
            for k in 0..children.len() + dead {
                if k == select {
                    continue;
                }
                let kind = if !children.iter().any(|a| a.path[depth] as usize == k) {
                    3
                } else if c.cells.iter().any(|a| {
                    a.path.starts_with(&start.path) && a.path.get(depth) == Some(&(k as u8))
                }) {
                    1
                } else {
                    2
                };
                let v = node(k, depth + 1);
                data[kind].push(v.clone());
                // Retrace each edge before descending into the selected child.
                data[0].push(v);
                data[0].push(parent.clone());
            }
            parent = node(select, depth + 1);
            data[4].push(parent.clone());
            data[0].push(parent.clone());
        }
    }
    for (k, v) in ["links", "waiting", "solved", "removed", "route"]
        .into_iter()
        .zip(data)
    {
        ds[k] = json!(v)
    }
}
