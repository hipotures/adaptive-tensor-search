fn leaf_plan(t: &TensorF2, axis: usize, row: &Row, config: ReductionConfig) -> Mixed {
    let p = ReductionTree { config }
        .continuation(t, axis, 18, &row.decision())
        .unwrap();
    assert!(p.branches() <= 256 && p.target(18) == Some(17));
    p
}
fn code(r: &Row) -> u8 {
    match r.reason.as_str() {
        "h" | "flattening" => 1,
        "koszul" => 2,
        "centroid" => 3,
        "quotient" => 4,
        "model" => 5,
        _ => 7,
    }
}
