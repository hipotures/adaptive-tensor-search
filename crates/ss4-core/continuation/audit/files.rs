//! Bind cached audit results to the sealed resume input. All file bytes
//! are hashed again. A changed parent always takes the full audit path.
use super::*;
use std::io::Read;
type Hashes = BTreeMap<String, String>;
fn paths(dir: &str, out: &mut Vec<String>) {
    for f in fs::read_dir(dir).unwrap() {
        let f = f.unwrap();
        let path = f.path().into_os_string().into_string().unwrap();
        let ty = f.file_type().unwrap();
        if ty.is_dir() {
            paths(&path, out);
        } else {
            assert!(ty.is_file() && !path.contains(['\n', '\\']));
            out.push(path);
        }
    }
}
fn file_hash(path: &Path) -> String {
    let mut f = fs::File::open(path).unwrap();
    let mut sha = Sha256::new();
    let mut buf = [0; 65536];
    loop {
        let n = f.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    format!("{:x}", sha.finalize())
}
pub(super) fn hashes() -> Hashes {
    let mut files = vec![];
    paths("results", &mut files);
    for f in ["stdout.log", "affinity.log"] {
        if Path::new(f).exists() {
            files.push(f.to_string());
        }
    }
    let sums = parallel(files.len(), |i| file_hash(Path::new(&files[i])));
    files.into_iter().zip(sums).collect()
}
fn atomic(path: &str, bytes: &[u8]) {
    let tmp = format!("{path}.tmp");
    let mut file = fs::File::create(&tmp).unwrap();
    file.write_all(bytes).unwrap();
    file.sync_all().unwrap();
    fs::rename(tmp, path).unwrap();
    fs::File::open(".").unwrap().sync_all().unwrap();
}
pub(super) fn publish(hashes: Hashes) {
    let mut text = String::new();
    for (path, hash) in hashes {
        text.push_str(&format!("{hash}  {path}\n"));
    }
    atomic("results.sha256", text.as_bytes());
}
const INDEX: &str = "resume/audit-index.json";
const CACHE: &str = "resume/audit-cache.json";

// A manifest produced by find . uses ./resume, while a rebased
// results manifest uses resume. Accept only the two exact spellings.
fn binds_index(manifest: &str, path: &str, raw: &[u8]) -> bool {
    let sha = digest(raw);
    let bare = format!("{sha}  {path}");
    let relative = format!("{sha}  ./{path}");
    manifest
        .lines()
        .any(|line| line == bare || line == relative)
}

fn inherited() -> Option<Vec<u8>> {
    let path = match (Path::new(INDEX).exists(), Path::new(CACHE).exists()) {
        (true, false) => INDEX,
        (false, true) => CACHE,
        _ => return None,
    };
    let raw = fs::read(path).ok()?;
    let manifest = fs::read_to_string("inputs.sha256").ok()?;
    binds_index(&manifest, path, &raw).then_some(raw)
}

// Carry only previously completed work. Never publish partial reports from
// the interrupted search or finalizer as a successful audit.
pub(super) fn pause() {
    if let Some(raw) = inherited() {
        atomic("results/audit-cache.json", &raw);
    }
    publish(hashes());
}

fn scope(summary: &Value) -> Value {
    json!({"version":2, "seed":summary["seed"], "fixture":summary["fixture"],
        "rules":env!("SS4_AUDIT_RULES")})
}

fn compatible(old: &Value, current: &Value) -> bool {
    if old == current {
        return true;
    }
    // The last v1 release used the executable digest. Only migrate the
    // reviewed pair of executable and replay sources, never a version range.
    let [binary, rules]: [&str; 2] = include_str!("legacy-v1.txt")
        .split_whitespace()
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    current["version"] == 2
        && current["rules"] == rules
        && old
            == &json!({
                "version":1,"seed":current["seed"],"fixture":current["fixture"],"checker":binary
            })
}

fn prior(scope: &Value) -> Value {
    let Some(raw) = inherited() else {
        return Value::Null;
    };
    let Ok(index) = serde_json::from_slice::<Value>(&raw) else {
        return Value::Null;
    };
    if !compatible(&index["scope"], scope) {
        return Value::Null;
    }
    index
}
pub(super) struct Index {
    sums: Hashes,
    scope: Value,
    prior: Value,
}
impl Index {
    pub(super) fn new(summary: &Value) -> Self {
        let scope = scope(summary);
        Self {
            sums: hashes(),
            prior: if env::args().any(|a| a == "--full-audit") {
                Value::Null
            } else {
                prior(&scope)
            },
            scope,
        }
    }
    fn key(&self, row: &Value) -> String {
        let prefix = format!("results/{}/", row["name"].as_str().unwrap());
        let mut h = Sha256::new();
        h.update(serde_json::to_vec(row).unwrap());
        for (path, sum) in self
            .sums
            .range(prefix.clone()..)
            .take_while(|(path, _)| path.starts_with(&prefix))
        {
            h.update(path.as_bytes());
            h.update([0]);
            h.update(sum.as_bytes());
        }
        format!("{:x}", h.finalize())
    }
    pub(super) fn has_entry(&self, name: &str) -> bool {
        self.prior["parents"].get(name).is_some()
    }
    pub(super) fn reuse(&self, row: &Value) -> Option<Value> {
        let entry = &self.prior["parents"][row["name"].as_str()?];
        (entry["key"] == self.key(row) && entry["report"].is_object())
            .then(|| entry["report"].clone())
    }
    pub(super) fn finish(mut self, rows: &[Value], reports: &[Value], reusable: &[bool]) {
        let mut parents = BTreeMap::new();
        assert_eq!(rows.len(), reports.len());
        assert_eq!(rows.len(), reusable.len());
        for ((row, report), &eligible) in rows.iter().zip(reports).zip(reusable) {
            if !eligible {
                continue;
            }
            parents.insert(
                row["name"].as_str().unwrap(),
                json!({"key":self.key(row),"report":report}),
            );
        }
        let index = json!({"scope":self.scope,"parents":parents});
        // Cooperative stops are allowed until publication starts. Once
        // started, finish both reports and the manifest as one critical section.
        checkpoint();
        for (path, value) in [
            ("results/audit.json", json!(reports)),
            ("results/audit-index.json", index),
        ] {
            save(path, &value);
            self.sums
                .insert(path.to_string(), file_hash(Path::new(path)));
        }
        publish(self.sums);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reuse_requires_matching_rules_queue_and_fixture() {
        let now = scope(&json!({"seed":"queue","fixture":false}));
        assert!(compatible(&now, &now));
        for (field, value) in [
            ("seed", json!("different")),
            ("fixture", json!(true)),
            ("rules", json!("other")),
            ("version", json!(1)),
        ] {
            let mut other = now.clone();
            other[field] = value;
            assert!(!compatible(&other, &now));
        }
        let mut words = include_str!("legacy-v1.txt").split_whitespace();
        let mut old =
            json!({"version":1,"fixture":false,"seed":"queue","checker":words.next().unwrap()});
        let mut migrated = now.clone();
        migrated["rules"] = json!(words.next().unwrap());
        assert!(compatible(&old, &migrated));
        let mut changed = migrated.clone();
        changed["rules"] = json!("new verification logic");
        assert!(!compatible(&old, &changed));
        old["checker"] = json!("unknown checker");
        assert!(!compatible(&old, &migrated));
    }
    #[test]
    fn index_receipt_binds_exact_bytes_and_path() {
        let sha = digest(b"index");
        for prefix in ["", "./"] {
            let receipt = format!("{sha}  {prefix}resume/audit-index.json\n");
            assert!(binds_index(&receipt, INDEX, b"index"));
            assert!(!binds_index(&receipt, INDEX, b"other"));
            assert!(!binds_index(&receipt, CACHE, b"index"));
            assert!(binds_index(
                &receipt.replace("audit-index", "audit-cache"),
                CACHE,
                b"index"
            ));
            assert!(!binds_index(
                &receipt.replace("resume/", "other/"),
                INDEX,
                b"index"
            ));
            assert!(!binds_index(
                &receipt.replace(".json", ".json.bak"),
                INDEX,
                b"index"
            ));
        }
    }
    #[test]
    fn reuse_depends_on_every_parent_file_and_the_full_row() {
        let mut index = Index {
            sums: Hashes::new(),
            scope: Value::Null,
            prior: json!({}),
        };
        let row = json!({"name":"1-3","cuts":7,"phase":"SAT","sat_pending":5});
        let path = "results/1-3/map.json".to_string();
        index.sums.insert(path.clone(), digest(b"original"));
        index.prior = json!({"parents":{"1-3":{"key":index.key(&row),"report":{"gain":5}}}});
        index
            .sums
            .insert("results/1-30/map.json".into(), digest(b"another parent"));
        assert_eq!(index.reuse(&row).unwrap()["gain"], 5);
        let mut changed = row.clone();
        changed["sat_pending"] = json!(4);
        assert!(index.reuse(&changed).is_none());
        let pack = "results/1-3/prefixes.bin".to_string();
        index.sums.insert(pack.clone(), digest(b"new SAT attempt"));
        assert!(index.reuse(&row).is_none());
        index.sums.remove(&pack);
        index.sums.insert(path.clone(), digest(b"changed"));
        assert!(index.reuse(&row).is_none());
        index.sums.remove(&path);
        assert!(index.reuse(&row).is_none());
    }
}
