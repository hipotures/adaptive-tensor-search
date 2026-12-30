use super::*;
type Bin = u16;
include!("../shared/spool.rs");
const DEFINITION: &str = include_str!("probe.json");
include!("../shared/mailbox.rs");
fn publish(dir: &Path, id: &str, f: &Frame) {
    let s = &f.s;
    let rows = s["parents"].as_array().unwrap();
    let mut matrix = vec![];
    let mut detail = vec![];
    let mut closed = 0;
    let mut gain = 0;
    let mut pending = 0;
    for (i, p) in rows.iter().enumerate() {
        let label = p["name"].as_str().unwrap();
        for a in 0..32 {
            matrix.push(json!({"parent":label,"a":format!("{a:02}"),"n":f.map[32*i+a]}));
        }
        closed += (p["phase"] == "Closed") as usize;
        pending += p["pending"].as_u64().unwrap();
        let delta = p["cuts"].as_u64().unwrap() - p["before"].as_u64().unwrap();
        gain += delta;
        let c = &p["stats"];
        detail.push(json!({"parent":label,"phase":p["phase"],"before":p["before"],"cuts":p["cuts"],"gain":delta,"left":p["pending"],"solved":c["repaired"],"alt":c["switched"],"byalt":c["by_switch"],"sat":c["sat"],"unknown":c["unknown"],"defer":c["deferred"]}));
    }
    let elapsed = s["elapsed_ms"].as_u64().unwrap();
    let n = |key: &str| {
        rows.iter()
            .map(|p| p["stats"][key].as_u64().unwrap())
            .sum::<u64>()
    };
    let now = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%S.%3NZ"])
        .output()
        .unwrap();
    let msg = uid();
    let mut data = json!({"metrics":[{"phase":s["phase"],"front":s["dfs_cuts"],"closed":closed,"gain":gain,"left":pending,"fixed":n("repaired"),"checked":n("checked"),"alt":n("switched"),"byalt":n("by_switch"),"sat":n("sat"),"satcut":n("sat_cuts"),"unknown":n("unknown"),"defer":n("deferred"),"models":n("models"),"s":elapsed/1000,"resume":n("resumed")}],"trace":[{"s":elapsed/1000,"gain":gain,"alt":n("switched"),"sat":n("sat"),"unknown":n("unknown")}],"detail":detail,"matrix":matrix});
    let rt = &s["runtime"];
    let metrics = &mut data["metrics"][0];
    metrics["workers"] = rt["workers"].clone();
    metrics["saved"] = rt["saved"].clone();
    metrics["capacity"] = json!(rows
        .iter()
        .map(|p| p["capacity_ids"].as_array().unwrap().len())
        .sum::<usize>());
    metrics["parentsByBound"] = json!(rows
        .iter()
        .filter(|p| !p["capacity_parent"].is_null())
        .count());
    let gpu = &rt["gpu"];
    if !gpu.is_null() {
        data["device"] = json!([{"orbit":gpu["orbit"],"best":gpu["best"],"current":gpu["current"],"flips":gpu["flips"]}]);
        data["ranks"] = json!([{"s":elapsed/1000,"best":gpu["best"],"current":gpu["current"]}]);
    }
    put(
        &dir.join("pending"),
        &format!("{msg}.json"),
        &json!({"protocol_version":1,"experiment_id":id,"definition_version":1,"measurement_id":msg,"observed_at":std::str::from_utf8(&now.stdout).unwrap().trim(),"status":f.status,"datasets":data}),
    );
}
