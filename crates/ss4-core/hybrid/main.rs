mod gpu;
mod guide;
use ss4_core::{indices, prior, tree};
mod visual;
use nodus::tensor_f2::{Answer, Triple};
use prior::{Cursor, Graphs};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    io::Write,
    path::Path,
    time::{Duration, Instant},
};
use tree::{Cell, Problem};

fn profiles(n: usize) -> BTreeMap<String, Vec<usize>> {
    let mut ans = BTreeMap::new();
    for a in 0..=4 {
        for b in a..=4 {
            for c in b..=4 {
                for d in c..=4 {
                    if a + b + c + d == n {
                        ans.insert(
                            format!("{}+{}+{}+{}", 4 - a, 4 - b, 4 - c, 4 - d),
                            [a, b, c, d].into_iter().filter(|&j| j != 0).collect(),
                        );
                    }
                }
            }
        }
    }
    ans
}
#[derive(Serialize, Deserialize, Default, Clone)]
struct Case {
    code: String,
    profile: String,
    weight: usize,
    closed: String,
    // These are complementary complete covers of the same orbit.
    cells: Vec<Cell>,
    pivot: Vec<Cursor>,
    head: usize,
    anchors: usize,
    expanded: usize,
    rank_cut: usize,
    confirmed: usize,
    unknown: usize,
    checks: usize,
    ms: u64,
    sat_ms: u64,
    walks: u64,
    moves: u64,
    depth: usize,
    initial: usize,
}
impl Case {
    fn new(code: String, weight: usize, profile: String, n: usize) -> Self {
        let mut x = Self {
            code,
            profile,
            weight,
            ms: 1500,
            ..Default::default()
        };
        if n == 7 {
            let row = include_str!("../reference/OPEN.tsv")
                .lines()
                .skip(1)
                .find(|s| s.starts_with(&x.code))
                .unwrap();
            let excluded: BTreeMap<String, Vec<usize>> =
                serde_json::from_str(include_str!("../reference/excluded.json")).unwrap();
            let ps: Vec<usize> = (0..4096)
                .filter(|i| !excluded[&x.code].contains(i))
                .collect();
            assert_eq!(
                ps.len(),
                row.split('\t').nth(9).unwrap().parse::<usize>().unwrap()
            );
            assert!(ps.iter().all(|&p| p < 4096));
            x.pivot = ps.into_iter().rev().map(Cursor::new).collect();
            x.anchors = x.pivot.len();
        }
        // Start from disjoint first-column histograms. Preserve both endpoints.
        let p = Problem::new(&x.code);
        let (cells, cut) = p.children(&Cell::default());
        x.cells = cells;
        x.rank_cut = cut;
        x.initial = x.cells.len() + cut;
        if x.cells.is_empty() {
            x.closed = "rank".into()
        }
        x
    }
    fn open(&self) -> bool {
        self.closed.is_empty()
    }
    fn left(&self) -> usize {
        self.pivot.iter().filter(|p| !p.closed()).count()
    }
    fn active(&self) -> usize {
        self.pivot
            .iter()
            .filter(|p| !p.closed() && !p.candidate)
            .count()
    }
    fn slice(&mut self, g: &Graphs, deadline: Instant) {
        let n = self.pivot.len();
        if n == 0 {
            return;
        }
        // Cycle over concurrent search cursors without losing the DFS positions.
        let mut batch = vec![];
        for _ in 0..n {
            let i = self.head;
            self.head = (self.head + 1) % n;
            let p = &self.pivot[i];
            if !p.closed() && !p.candidate {
                batch.push((i, p.clone()))
            }
            if batch.len() == 16 {
                break;
            }
        }
        std::thread::scope(|s| {
            for (id, (_, p)) in batch.iter_mut().enumerate() {
                s.spawn(move || {
                    nodus::sat_parallel::pin_current_thread(id);
                    p.advance(g, deadline, usize::MAX);
                });
            }
        });
        for (i, p) in batch {
            self.pivot[i] = p
        }
        if self.left() == 0 {
            self.closed = "pivot".into()
        }
    }
    fn sat(&mut self, p: &Problem, available: u64) -> (Value, Option<Vec<Triple>>) {
        // Depth first, with periodic work at the shallow frontier.
        let i = if self.checks % 8 == 7 {
            0
        } else {
            self.cells.len() - 1
        };
        let mut cell = self.cells.remove(i);
        let ms = available.min(if cell.review { 2 * self.ms } else { self.ms });
        let start = Instant::now();
        let result = p.solve(&cell, ms);
        let elapsed = start.elapsed().as_millis() as u64;
        let mut event = json!({"orbit":self.code,"path":cell.path,"ms":ms,"review":cell.review,"wall_ms":elapsed});
        self.checks += 1;
        self.sat_ms += elapsed;
        self.depth = self.depth.max(cell.path.len());
        match result {
            Answer::Verified(ts) => {
                event["result"] = json!("verified");
                self.cells.push(cell); // Preserve the successful cell for replay.
                return (event, Some(p.witness(ts)));
            }
            Answer::Unknown => {
                // Interruption never discards the parent. Replace it by ALL viable children.
                self.unknown += 1;
                let (mut children, cut) = p.children(&cell);
                self.expanded += children.len() + cut;
                self.rank_cut += cut;
                event["result"] = json!("split");
                event["children"] = json!(children.len());
                event["cut"] = json!(cut);
                // Prefer constrained extremes, alternating the order to avoid one bias.
                if self.unknown % 2 == 0 {
                    children.reverse()
                }
                self.cells.extend(children);
                self.ms = if cell.review {
                    (self.ms * 2).min(6000)
                } else {
                    (self.ms * 4 / 5).max(500)
                };
            }
            Answer::Unsat if cell.review || p.leaf(&cell) => {
                event["result"] = json!(if cell.review { "double_unsat" } else { "leaf" });
                self.confirmed += 1;
                self.ms = (self.ms + elapsed.min(600) + 100).min(6000);
            }
            Answer::Unsat => {
                event["result"] = json!("check_cnf");
                cell.review = true;
                self.cells.push(cell)
            }
        }
        if self.cells.is_empty() {
            self.closed = "tree".into()
        }
        (event, None)
    }
}
#[derive(Serialize, Deserialize, Default)]
struct Study {
    #[serde(default)]
    gpu: gpu::Stats,
    n: usize,
    cases: Vec<Case>,
    round: usize,
    seq: u64,
    events: Vec<Value>,
    history: Vec<Value>,
    witness: Option<Vec<Triple>>,
    elapsed: u64,
    next_walk: u64,
    remaining: u64,
    walk_ms: u64,
    turn: usize,
}
impl Study {
    fn level(&mut self, n: usize) {
        assert!(self.cases.iter().all(|x| !x.open()));
        self.n = n;
        self.cases.clear();
        self.turn = 0;
        let mut count = 0;
        for (profile, shape) in profiles(n) {
            for (code, w) in prior::reps(&shape) {
                count += w;
                // A singleton costs one by substitution, conditional on exhaustion of the prior level.
                if shape.contains(&1) || (n == 7 && shape == [2, 2, 3]) {
                    continue;
                }
                self.cases.push(Case::new(code, w, profile.clone(), n));
            }
        }
        assert_eq!(
            count,
            (0u32..65536)
                .filter(|x| x.count_ones() as usize == n)
                .count()
        );
        self.history.push(json!({"elapsed_ms":self.elapsed,"level":n,"total":count,"included":self.cases.len(),"open":self.open_masks(),"profiles":self.shapes()}));
    }
    fn open_masks(&self) -> usize {
        self.cases
            .iter()
            .filter(|x| x.open())
            .map(|x| x.weight)
            .sum()
    }
    fn shapes(&self) -> BTreeMap<String, usize> {
        let mut r = BTreeMap::new();
        for x in self.cases.iter().filter(|x| x.open()) {
            *r.entry(x.profile.clone()).or_default() += x.weight
        }
        r
    }
    fn advance(&mut self) -> bool {
        if self.witness.is_some() || self.open_masks() != 0 || self.n == 16 {
            return false;
        }
        self.level(self.n + 1);
        true
    }
    fn verify(&self) {
        assert!((7..=16).contains(&self.n));
        for x in &self.cases {
            assert_eq!(x.code.len(), self.n);
            assert_eq!(
                x.initial + x.expanded,
                x.cells.len() + x.confirmed + x.rank_cut + x.unknown
            );
            assert_eq!(x.anchors, x.pivot.len());
            if x.open() {
                assert!(!x.cells.is_empty())
            }
            if x.closed == "pivot" {
                assert!(x.anchors > 0 && x.left() == 0)
            }
        }
        if let Some(ts) = &self.witness {
            assert!(ts.len() <= 31);
            prior::verify(ts)
        }
    }
    fn choose(&mut self) -> usize {
        loop {
            let i = self.turn % self.cases.len();
            self.turn += 1;
            if self.cases[i].open() {
                return i;
            }
        }
    }
}
fn atomic(file: &str, bytes: &[u8]) {
    let tmp = format!("{file}.part");
    let mut f = fs::File::create(&tmp).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
    drop(f);
    fs::rename(tmp, file).unwrap();
    fs::File::open(Path::new(file).parent().unwrap())
        .unwrap()
        .sync_all()
        .unwrap();
}
fn save(st: &Study, path: &str) {
    st.verify();
    let data = serde_json::to_vec(st).unwrap();
    let hash = format!("{:x}\n", Sha256::digest(&data));
    atomic(path, &[hash.as_bytes(), &data].concat())
}
fn load(path: &str) -> Study {
    let buf = fs::read(path).unwrap();
    let (h, d) = buf.split_at(65);
    assert_eq!(h, format!("{:x}\n", Sha256::digest(d)).as_bytes());
    let st: Study = serde_json::from_slice(d).unwrap();
    st.verify();
    st
}
fn report(st: &Study) {
    atomic(
        "results/cuda.json",
        &serde_json::to_vec_pretty(&st.gpu).unwrap(),
    );
    let reduced: Vec<_> = st
        .cases
        .iter()
        .flat_map(|x| {
            x.pivot.iter().filter_map(|p| {
                p.screen
                    .as_ref()
                    .map(|r| json!({"orbit":x.code,"index":p.p,"screen":r}))
            })
        })
        .collect();
    atomic(
        "results/reductions.json",
        &serde_json::to_vec(&reduced).unwrap(),
    );
    let stats = visual::summary(st);
    atomic(
        "results/summary.json",
        &serde_json::to_vec_pretty(&stats).unwrap(),
    );
    atomic(
        "results/levels.json",
        &serde_json::to_vec_pretty(&st.history).unwrap(),
    );
    let mut table=String::from("case\tkeep\tmasks\tstatus\tanchors\tremaining\tcandidates_or_cuts\tmodels\tedges\tsat_pending\tsat_calls\tsplit\trank_cut\tconfirmed\tmax_depth\tsat_ms\twalk_steps\n");
    for c in &st.cases {
        table += &format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            c.code,
            c.profile,
            c.weight,
            if c.open() { "open" } else { &c.closed },
            c.anchors,
            c.left(),
            c.pivot.iter().filter(|x| x.candidate).count(),
            c.pivot.iter().map(|x| x.models).sum::<u64>(),
            c.pivot.iter().map(|x| x.edges).sum::<u64>(),
            c.cells.len(),
            c.checks,
            c.unknown,
            c.rank_cut,
            c.confirmed,
            c.depth,
            c.sat_ms,
            c.moves
        );
    }
    atomic("results/branches.tsv", table.as_bytes());
    if let Some(w) = &st.witness {
        atomic(
            "results/witness.json",
            &serde_json::to_vec_pretty(w).unwrap(),
        )
    }
}
fn stopping() -> bool {
    Path::new(".a2/stop").exists() || Path::new("STOP").exists()
}

fn main() {
    let arg = env::args().nth(1).unwrap();
    if arg == "--inspect" {
        let st = load(&env::args().nth(2).unwrap());
        println!("{}", visual::summary(&st));
        return;
    }
    if arg == "--validate-replay" {
        assert!(env::var("A2_RUN_ID").is_err());
        assert_eq!(env::var("VISUALIS_SPOOL").unwrap(), "spool");
        let st = load(&env::args().nth(2).unwrap());
        let mut view = visual::View::new(3600);
        view.emit(&st, "Offline replay", "completed");
        println!("{}", visual::summary(&st));
        return;
    }
    let fixture = arg == "--fixture";
    assert!(fixture || arg == "--run");
    if !fixture {
        assert!(env::var("A2_RUN_ID").is_ok())
    }
    fs::create_dir_all("results").unwrap();
    let seconds: u64 = env::var("SECONDS_LIMIT")
        .unwrap_or("3600".into())
        .parse()
        .unwrap();
    let start = Instant::now();

    let mut st = if Path::new("resume.bin").is_file() {
        load("resume.bin")
    } else {
        let mut s = Study {
            next_walk: 30000,
            ..Default::default()
        };
        s.level(7);
        s
    };
    let available = if fixture {
        seconds * 1000
    } else {
        (seconds * 1000).saturating_sub(st.elapsed)
    };
    assert!(available > 0, "The original budget is exhausted");
    let stop = start + Duration::from_millis(available);
    let seconds = available.div_ceil(1000);
    st.gpu.active = "idle".into();
    let mut device: Option<gpu::Window> = None;
    let mut view = visual::View::new(seconds);
    view.emit(&st, "Start", "running");
    let before = st.elapsed;
    let mut graphs: BTreeMap<String, Graphs> = BTreeMap::new();
    let mut last = start;
    let mut next_record = Instant::now();
    let mut interrupted = false;
    save(&st, "results/state.bin");
    if fixture {
        prior::positive_controls();
        let g = Graphs::build(&st.cases[0].code);
        st.cases[0].pivot[0].advance(&g, stop, 0);
        assert!(st.cases[0].pivot[0].screen.is_some());
        let prob = Problem::new(&st.cases[0].code);
        let mut gpu = gpu::Window::start(&mut st, stop, start, before, true);
        let cpu = Instant::now();
        let (mut event, w) = st.cases[0].sat(&prob, 400);
        event["elapsed_ms"] = json!(start.elapsed().as_millis() as u64);
        event["duration_ms"] = json!(cpu.elapsed().as_millis() as u64);
        event["phase"] = json!("SAT");
        st.events.push(event);
        gpu.complete_control(&mut st);
        if st.witness.is_some() {
            save(&st, "results/state.bin");
            report(&st);
            panic!("Check verified witness in fixture")
        }
        assert!(st.gpu.overlap_ms > 0 && st.gpu.pivot > 0 && st.gpu.sat > 0);
        if w.is_some() {
            st.witness = w;
        }
        save(&st, "results/state.bin");
        st = load("results/state.bin");
        view.emit(&st, "Fixture", "running");
    } else {
        while Instant::now() + Duration::from_millis(150) < stop && st.witness.is_none() {
            if stopping() {
                interrupted = true;
                break;
            }
            if let Some(worker) = device.as_mut() {
                if worker.collect(&mut st, false) {
                    device = None
                }
                if st.witness.is_some() {
                    break;
                }
            }
            if st.advance() {
                graphs.clear();
                view.emit(&st, "Next level", "running");
                save(&st, "results/state.bin");
                continue;
            }
            if st.open_masks() == 0 {
                break;
            }
            if device.is_none() {
                device = Some(gpu::Window::start(&mut st, stop, start, before, false));
            }
            let cases_len = st.cases.len();
            let idx = st.choose();
            let x = &mut st.cases[idx];
            let code = x.code.clone();
            let p = Problem::new(&code);
            let begin = Instant::now();
            let mut phase = "SAT";
            let mut event = json!({"orbit":code});
            if x.active() > 0 && (st.round / cases_len.max(1)) % 3 != 2 {
                phase = "Pivot DFS";
                let g = graphs
                    .entry(code.clone())
                    .or_insert_with(|| Graphs::build(&code));
                x.slice(g, stop.min(Instant::now() + Duration::from_millis(1900)));
                event["anchors_left"] = json!(x.left());
                st.round += 1;
            } else {
                let (v, w) = x.sat(
                    &p,
                    stop.saturating_duration_since(Instant::now())
                        .as_millis()
                        .max(1) as u64,
                );
                if w.is_some() {
                    st.witness = w;
                }
                event = v;
                st.round += 1;
            }
            st.elapsed = before + start.elapsed().as_millis() as u64;
            st.seq += 1;
            event["phase"] = json!(phase);
            event["id"] = json!(st.seq);
            event["elapsed_ms"] = json!(st.elapsed);
            event["duration_ms"] = json!(begin.elapsed().as_millis() as u64);
            st.events.push(event);
            if !x.open() {
                if let Some(mut gpu) = device.take() {
                    gpu.collect(&mut st, true);
                }
                st.history.push(json!({"elapsed_ms":st.elapsed,"level":st.n,"closed":code,"profiles":st.shapes(),"open":st.open_masks()}))
            }
            let now = Instant::now();
            if now >= next_record || st.witness.is_some() {
                save(&st, "results/state.bin");
                report(&st);
                next_record = now + Duration::from_secs(10);
            }
            if now.duration_since(last) >= Duration::from_secs(22) || !st.cases[idx].open() {
                let label = format!("{phase} {code}");
                view.emit(&st, &label, "running");
                println!("{label} {} {}", st.seq, visual::summary(&st));
                last = now;
            }
        }
    }
    if let Some(mut gpu) = device.take() {
        gpu.collect(&mut st, true);
    }
    st.elapsed = before + start.elapsed().as_millis() as u64;
    save(&st, "results/state.bin");
    report(&st);
    let label = if interrupted {
        "Stopped"
    } else if st.witness.is_some() {
        "Verified witness"
    } else if st.open_masks() == 0 {
        "Exhausted"
    } else {
        "Completed with open cases"
    };
    view.emit(
        &st,
        label,
        if interrupted {
            "interrupted"
        } else {
            "completed"
        },
    );
    println!("{label} {}", visual::summary(&st));
    if interrupted {
        std::process::exit(75)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stages() {
        let mut s = Study::default();
        s.level(7);
        assert_eq!(s.open_masks(), 48);
        assert_eq!(s.shapes().get("4+4+1+0"), Some(&48));
        assert!(!s.advance());
        let mut x = s.cases[0].clone();
        let t = Problem::new(&x.code);
        let mut cell = x.cells.pop().unwrap();
        cell.review = true;
        x.cells.push(cell);
        let mut s2: Study = serde_json::from_slice(&serde_json::to_vec(&s).unwrap()).unwrap();
        for x in &mut s2.cases {
            x.closed = "mock".into()
        }
        assert!(s2.advance());
        assert_eq!(s2.n, 8);
        assert_eq!(
            s2.open_masks(),
            6 + 12 * 6 * 6 + 12 * 4 * 4 * 6 + 6usize.pow(4)
        );
        assert_eq!(s2.shapes().len(), 4);
        assert_eq!(
            s2.shapes(),
            BTreeMap::from([
                ("4+4+0+0".into(), 6),
                ("4+2+2+0".into(), 432),
                ("4+2+1+1".into(), 1152),
                ("2+2+2+2".into(), 1296)
            ])
        );
        assert!(!s2.advance());
        assert_eq!(t.r, 22);
        s.verify();
        s2.verify();
    }
    #[test]
    fn cursor_roundtrip() {
        let mut s = Study::default();
        s.level(7);
        let x = &mut s.cases[0];
        let g = Graphs::build(&x.code);
        let stop = Instant::now() + Duration::from_secs(30);
        for j in [0, 5, 205, 3111] {
            let mut u = x.pivot[j].clone();
            let mut v = u.clone();
            u.advance(&g, stop, 80);
            u = serde_json::from_slice(&serde_json::to_vec(&u).unwrap()).unwrap();
            u.advance(&g, stop, 320);
            v.advance(&g, stop, 400);
            assert_eq!(u, v);
            assert!(u.edges > 0)
        }
        x.slice(&g, Instant::now() + Duration::from_millis(100));
        assert!(x.pivot.iter().any(|a| a.edges > 0));
        s.verify();
    }
}
