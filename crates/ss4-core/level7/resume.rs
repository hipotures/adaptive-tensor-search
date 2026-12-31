//! Keep the inherited frontier intact even if the segment stops in the
//! middle of importing it. No summary row is used to infer a new cut.
use super::*;

pub(super) fn load(seed: &str, waves: &[Vec<String>]) -> Vec<Value> {
    let path = "resume/summary.json";
    if !Path::new(path).try_exists().unwrap() {
        return vec![];
    }
    let mut prior = read(path);
    assert_eq!(prior["seed"], seed);
    assert_eq!(prior["fixture"], false);
    let rows = prior["parents"].as_array_mut().unwrap();
    let mut pos = 0;
    for group in waves {
        if pos == rows.len() {
            break;
        }
        for name in group {
            assert_eq!(rows[pos]["name"], *name);
            pos += 1;
        }
    }
    assert_eq!(pos, rows.len());
    std::mem::take(rows)
}

pub(super) fn carry(done: &mut Vec<Value>, rows: &[Value], skipped: &mut usize) {
    for row in rows {
        *skipped += row["stats"]["resumed"].as_u64().unwrap() as usize;
        done.push(row.clone());
    }
}

// Rehydrate only the SAT members. Siblings with a parent proof (including
// bypassed prefixes) stay byte-for-byte unchanged and are audited as usual.
pub(super) fn parked(
    index: usize,
    start: usize,
    rows: &[Value],
    roots: &mut Roots,
    deadline: Instant,
) -> Option<SatWave> {
    let mut parents = vec![];
    let mut passes = vec![];
    for row in rows.iter().filter(|r| r["phase"] == "SAT") {
        let name = row["name"].as_str().unwrap();
        let mut p = parent(name, roots, false).with_index();
        assert_eq!(row["stages"], json!(p.plan.stages()));
        assert!(row["capacity_parent"].is_null());
        p.map =
            serde_json::from_slice(&fs::read(format!("results/{name}/map.json")).unwrap()).unwrap();
        assert_eq!(p.map.len(), p.plan.branches());
        assert!(!p.map.iter().any(|s| matches!(s, 0 | 7)));
        p.stats = serde_json::from_value(row["stats"].clone()).unwrap();
        p.capacity_ids = serde_json::from_value(row["capacity_ids"].clone()).unwrap();
        p.before = row["before"].as_u64().unwrap() as usize;
        for (id, &state) in p.map.iter().enumerate() {
            if matches!(state, 8 | 9) {
                if Instant::now() >= deadline || scheduler::stopping() {
                    return None;
                }
                let record = p.prefix(id);
                assert_eq!(status(&record), state);
                if record.remaining_sat().is_some() {
                    p.sat_queue.insert(id);
                }
            }
        }
        assert_eq!(row["sat_pending"], p.sat_queue.len());
        assert_eq!(row["pending"], p.sat_queue.len());
        assert!(!p.sat_queue.is_empty());
        p.index = Default::default();
        parents.push(p);
        passes.push(Refinement {
            held: serde_json::from_value(row["held_directions"].clone()).unwrap(),
            checks: row["parent_checks"].as_u64().unwrap() as usize,
            ms: row["parent_check_ms"].as_u64().unwrap() as u128,
            proof: None,
        });
    }
    assert!(!parents.is_empty());
    Some(SatWave {
        index,
        start,
        parents,
        passes,
        memo: deferred::Memo::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pause_between_parked_waves_preserves_the_whole_tail() {
        let prior = [
            ("SAT", 4),
            ("Closed", 0),
            ("SAT", 1),
            ("Closed", 0),
            ("Prefixes", 6),
        ]
        .map(|(phase, n)| json!({"phase":phase,"pending":n,"stats":{"resumed":2}}));
        let mut done = vec![];
        let mut skipped = 0;
        carry(&mut done, &prior[..2], &mut skipped);
        carry(&mut done, &prior[2..], &mut skipped);
        assert_eq!(done, prior);
        assert_eq!(skipped, 10);
        assert!(!sat_ready(&done, prior.len(), 2));
    }
}

#[test]
#[ignore = "requires a level-seven checkpoint with parked SAT waves"]
fn archived_turn_restores_pending_ids_and_leaves_siblings_intact() {
    let summary = read("results/summary.json");
    let rows = summary["parents"].as_array().unwrap();
    let waves: Vec<Vec<String>> =
        serde_json::from_value(read("level7.json")["waves"].clone()).unwrap();
    let mut roots = Roots::new();
    let mut start = 0;
    let mut restored = 0;
    for (i, names) in waves.iter().enumerate() {
        let Some(chunk) = rows.get(start..start + names.len()) else {
            break;
        };
        if sat_only(chunk) {
            assert!(parked(i, start, chunk, &mut roots, Instant::now()).is_none());
            let wave = parked(
                i,
                start,
                chunk,
                &mut roots,
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            for (p, pass) in wave.parents.iter().zip(&wave.passes) {
                assert!(p.index.ids().next().is_none());
                let original = chunk.iter().find(|row| row["name"] == p.name).unwrap();
                assert_eq!(&describe(p, Some(pass)), original);
                restored += p.sat_queue.len();
            }
        }
        start += names.len();
    }
    assert!(restored > 0);
    eprintln!("Restored {restored} deferred SAT prefixes");
}
