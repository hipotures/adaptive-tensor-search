//! Keep the ordered algebraic decisions and bind them to their inputs.
//! The reader regenerates every child and checks the ordered input digest.
use super::*;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cover {
    name: String,
    id: usize,
    hash: String,
    stage: (usize, u32, usize),
    reasons: String,
    nodes: Vec<usize>,
    inputs_sha256: String,
    ms: u64,
}

const REASONS: [&str; 5] = ["h", "quotient", "flattening", "koszul", "centroid"];

fn commitment(inputs: &[String]) -> String {
    let mut sha = Sha256::new();
    for hash in inputs {
        assert_eq!(hash.len(), 64);
        sha.update(hash.as_bytes());
    }
    format!("{:x}", sha.finalize())
}

fn compact(r: &Record) -> Option<Cover> {
    let [a] = &r.attempts[..] else { return None };
    if r.engine != 1
        || r.capacity.is_some()
        || r.prefix_model.is_some()
        || !a.closed()
        || a.inherited != 0
        || !a.witnesses.is_empty()
        || !a.sources.is_empty()
        || !a.algebra.is_empty()
        || !a.sat.is_empty()
        || a.stage.0 != r.axis
        || a.stage.2 > 8
        || a.size != 1 << a.stage.2
        || a.inputs.len() != a.size
        || a.checks.len() != a.size
    {
        return None;
    }
    let mut reasons = String::with_capacity(a.size);
    for (id, row) in a.checks.iter().enumerate() {
        if row.id != id || row.model.is_some() || row.nodes > NODES {
            return None;
        }
        let code = REASONS.iter().position(|&s| s == row.reason)?;
        reasons.push((b'0' + code as u8) as char);
    }
    Some(Cover {
        name: r.name.clone(),
        id: r.id,
        hash: r.hash.clone(),
        stage: a.stage,
        reasons,
        nodes: a.checks.iter().map(|r| r.nodes).collect(),
        inputs_sha256: commitment(&a.inputs),
        ms: r.ms,
    })
}

const MAX_BYTES: usize = 16 << 20;

// Independent streams keep random access cheap. Raw JSON remains readable.
pub fn compress(data: Vec<u8>) -> Vec<u8> {
    if data.len() > MAX_BYTES {
        return data;
    }
    miniz_oxide::deflate::compress_to_vec_zlib(&data, 1)
        .into_boxed_slice()
        .into_vec()
}
pub fn expand(data: &[u8]) -> Vec<u8> {
    if data.starts_with(b"{") {
        return data.to_vec();
    }
    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(data, MAX_BYTES)
        .expect("invalid compressed prefix")
}
pub fn encode(r: &Record, inherited: bool) -> Vec<u8> {
    compress(seal(r, inherited))
}
fn seal(r: &Record, inherited: bool) -> Vec<u8> {
    if !inherited {
        if let Some(c) = compact(r) {
            return checkpoint::encode(&json!({"all_cut_v1":c}));
        }
    }
    checkpoint::encode(&serde_json::to_value(r).unwrap())
}

pub fn decode(p: &Parent, id: usize, raw: &[u8]) -> Record {
    decode_record(p, id, raw, false)
}

pub fn decode_record(p: &Parent, id: usize, raw: &[u8], audit_inputs: bool) -> Record {
    let data = audit::verified_data(raw);
    if !data.starts_with(br#"{"all_cut_v1":"#) {
        let r: Record = serde_json::from_slice(data).unwrap();
        if audit_inputs {
            let (t, axes) = p.image_axes(id);
            assert_eq!(r.hash, fingerprint(&t));
            a16::check_axis(p, &t, axes, &r);
            let axis = r.axis;
            for a in &r.attempts {
                let plan = Mixed::fixed(&t, &[(axis, a.stage.1)]).unwrap();
                assert_eq!(plan.stages(), &[a.stage]);
                assert_eq!(a.size, plan.branches());
                assert_eq!(a.inputs.len(), a.checks.len());
                // Inherited attempts can contain a sparse subset of leaf IDs.
                for (row, hash) in a.checks.iter().zip(&a.inputs) {
                    assert_eq!(
                        &fingerprint(&plan.child(row.id).unwrap()),
                        hash,
                        "wrong child input"
                    );
                }
            }
        }
        return r;
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Wire {
        all_cut_v1: Cover,
    }
    let c = serde_json::from_slice::<Wire>(data).unwrap().all_cut_v1;
    assert_eq!((&c.name, c.id), (&p.name, id));
    assert_ne!(p.map[id], 8);
    let (t, axes) = p.image_axes(id);
    assert_eq!(c.hash, fingerprint(&t));
    let axis = c.stage.0;
    if axis != axes[1] {
        assert!(a16::allowed(p) && axis == axes[0] && t.dims[axis] == 5 && c.stage == (axis, 1, 4));
    }
    let plan = Mixed::fixed(&t, &[(axis, c.stage.1)]).unwrap();
    assert_eq!(plan.stages()[0], c.stage);
    assert_eq!(plan.target(18), Some(17));
    let size = plan.branches();
    assert!(size <= 256 && size == c.reasons.len() && size == c.nodes.len());
    let checks = c
        .reasons
        .bytes()
        .zip(c.nodes)
        .enumerate()
        .map(|(id, (code, nodes))| {
            assert!(nodes <= NODES);
            let reason = REASONS[usize::from(code.checked_sub(b'0').unwrap())].to_string();
            Row {
                id,
                owner: id,
                same_id_alias: false,
                reason,
                nodes,
                h: None,
                h_exact: false,
                extra_ns: 0,
                h_ns: 0,
                alg_ns: 0,
                q_ns: 0,
                model: None,
            }
        })
        .collect();
    let inputs: Vec<_> = (0..size)
        .map(|i| fingerprint(&plan.child(i).unwrap()))
        .collect();
    assert_eq!(commitment(&inputs), c.inputs_sha256, "wrong child inputs");
    let a = Attempt {
        stage: c.stage,
        size,
        inherited: 0,
        checks,
        inputs,
        sources: Default::default(),
        models: vec![],
        outstanding: vec![],
        algebra: Default::default(),
        sat: vec![],
        witnesses: Default::default(),
    };
    Record {
        engine: 1,
        name: c.name,
        id,
        axis,
        hash: c.hash,
        attempts: vec![a],
        capacity: None,
        prefix_model: None,
        ms: c.ms,
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    #[test]
    fn only_a_complete_unconditional_cover_can_use_the_short_form() {
        let p = level7::parent("0123456-2952", &mut BTreeMap::new(), false);
        let id = 0;
        let (t, axis) = p.image(id);
        let plan = Mixed::fixed(&t, &[(axis, 1)]).unwrap();
        let size = plan.branches();
        let a = Attempt {
            stage: plan.stages()[0],
            size,
            inherited: 0,
            checks: (0..size)
                .map(|id| Row {
                    id,
                    owner: id,
                    same_id_alias: false,
                    reason: REASONS[id % REASONS.len()].to_owned(),
                    nodes: id,
                    h: None,
                    h_exact: false,
                    extra_ns: 0,
                    h_ns: 0,
                    alg_ns: 0,
                    q_ns: 0,
                    model: None,
                })
                .collect(),
            inputs: (0..size)
                .map(|i| fingerprint(&plan.child(i).unwrap()))
                .collect(),
            sources: Default::default(),
            outstanding: vec![],
            models: vec![],
            algebra: Default::default(),
            sat: vec![],
            witnesses: Default::default(),
        };
        let mut r = Record {
            engine: 1,
            name: p.name.clone(),
            id,
            axis,
            hash: fingerprint(&t),
            attempts: vec![a],
            capacity: None,
            prefix_model: None,
            ms: 7,
        };
        let raw = expand(&encode(&r, false));
        assert!(raw.len() < expand(&encode(&r, true)).len() / 3);
        assert_eq!(json!(decode(&p, id, &raw)), json!(r));
        let full = |record: &Record| decode_record(&p, id, &expand(&encode(record, true)), true);
        assert_eq!(json!(full(&r)), json!(r));
        r.attempts[0].inputs[0] = "f".repeat(64);
        assert!(std::panic::catch_unwind(|| full(&r)).is_err());
        assert!(std::panic::catch_unwind(|| decode(&p, id, &expand(&encode(&r, false)))).is_err());
        r.attempts[0].checks[0].reason = "nodes".into();
        assert!(compact(&r).is_none());
        r.attempts[0].checks[0].reason = "h".into();
        r.attempts[0].checks[0].id = 1;
        assert!(compact(&r).is_none());
        r.attempts[0].checks[0].id = 0;
        r.attempts[0].outstanding.push(0);
        assert!(compact(&r).is_none());
    }
}
