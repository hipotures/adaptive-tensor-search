fn save(name: &str, value: &impl Serialize) {
    let tmp = format!("{name}.tmp");
    let mut f = fs::File::create(&tmp).unwrap();
    f.write_all(&serde_json::to_vec(value).unwrap()).unwrap();
    f.sync_all().unwrap();
    drop(f);
    fs::rename(tmp, name).unwrap();
    fs::File::open(Path::new(name).parent().unwrap())
        .unwrap()
        .sync_all()
        .unwrap()
}
fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn read(name: &str) -> Value {
    serde_json::from_slice(&fs::read(name).unwrap()).unwrap()
}
fn sealed(name: &str, x: &Value) {
    let sha = digest(&serde_json::to_vec(x).unwrap());
    save(name, &json!({"sha":sha,"data":x}))
}
fn unseal(name: &str) -> Value {
    let mut obj = read(name);
    let data = obj["data"].take();
    assert_eq!(obj["sha"], digest(&serde_json::to_vec(&data).unwrap()));
    data
}

#[derive(Hash, Eq, PartialEq, Clone)]
struct Key {
    dims: [usize; 3],
    bits: Vec<u32>,
    goal: usize,
    limit: usize,
}
impl Key {
    fn new(t: &TensorF2, goal: usize, limit: usize) -> Self {
        Self {
            dims: t.dims,
            bits: t.bits.clone(),
            goal,
            limit,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Row {
    id: usize,
    owner: usize,
    // A cached leaf can have the same local ID in two different covers.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    same_id_alias: bool,
    reason: String,
    h: Option<usize>,
    h_exact: bool,
    nodes: usize,
    extra_ns: u64,
    h_ns: u64,
    alg_ns: u64,
    q_ns: u64,
    model: Option<Vec<Triple>>,
}
impl Row {
    fn decision(&self) -> Decision {
        match self.reason.as_str() {
            "model" => Decision::VerifiedModel(self.model.clone().unwrap()),
            "flattening" | "h" | "koszul" | "centroid" | "quotient" => Decision::Excluded,
            "nodes" | "gap" | "dims" | "light" => Decision::Unresolved,
            _ => panic!("invalid decision"),
        }
    }
    fn cut(&self) -> bool {
        self.decision() == Decision::Excluded
    }
    fn ns(&self) -> u64 {
        self.h_ns + self.alg_ns + self.q_ns
    }
    fn evaluate(id: usize, t: &TensorF2, goal: usize, tree: ReductionTree) -> Self {
        Self::from_report(id, tree.inspect(t, goal))
    }
    fn from_report(id: usize, result: nodus::tensor_f2::reduce::adaptive::Report) -> Self {
        let s = result.stats;
        let (h, h_exact) = match s.span {
            Span::Reached(n) => (Some(n), false),
            Span::Excluded(n) => (Some(n), true),
            _ => (None, false),
        };
        Self {
            id,
            owner: id,
            same_id_alias: false,
            reason: s.reason.into(),
            h,
            h_exact,
            nodes: s.visited,
            extra_ns: s.extra_ns,
            h_ns: s.h_ns,
            alg_ns: s.algebra_ns,
            q_ns: s.quotient_ns,
            model: if let Decision::VerifiedModel(w) = result.decision {
                Some(w)
            } else {
                None
            },
        }
    }
}
#[derive(Default, Serialize, Deserialize)]
struct Stats {
    images: usize,
    unique: usize,
    aliases: usize,
    cuts: usize,
    models: usize,
    open: usize,
    ns: u64,
    extra_ns: u64,
    reasons: BTreeMap<String, usize>,
    // The span filter skips dimensions above 18.
    h_exact: [usize; 19],
    h_lower: [usize; 19],
    dfs: [usize; 4],
    dfs_cuts: [usize; 4],
    dfs_ns: [u64; 4],
    filter_ns: [u64; 3],
}
impl Stats {
    fn add(&mut self, row: &Row) {
        self.images += 1;
        match row.decision() {
            Decision::Excluded => self.cuts += 1,
            Decision::Unresolved => self.open += 1,
            _ => self.models += 1,
        }
        *self.reasons.entry(row.reason.clone()).or_default() += 1;
        if row.same_id_alias || row.owner != row.id {
            self.aliases += 1;
            return;
        }
        self.unique += 1;
        self.ns += row.ns();
        self.extra_ns += row.extra_ns;
        for (a, b) in self
            .filter_ns
            .iter_mut()
            .zip([row.h_ns, row.alg_ns, row.q_ns])
        {
            *a += b
        }
        if let Some(h) = row.h {
            if row.h_exact {
                self.h_exact[h] += 1
            } else {
                self.h_lower[h] += 1
            }
        }
        if row.nodes > 0 {
            let bucket = if row.reason == "nodes" {
                3
            } else if row.nodes <= 4096 {
                0
            } else if row.nodes <= 8192 {
                1
            } else {
                2
            };
            self.dfs[bucket] += 1;
            self.dfs_cuts[bucket] += row.cut() as usize;
            self.dfs_ns[bucket] += row.q_ns
        }
    }
}
#[derive(Default)]
struct Cache {
    by_key: HashMap<Key, usize>,
    values: HashMap<usize, Row>,
}
