use super::*;
type Bin = u16;
include!("../shared/spool.rs");
const DEFINITION: &str = include_str!("probe.json");
include!("../shared/mailbox.rs");
fn publish(dir: &Path, id: &str, f: &Frame) {
    let s = &f.s;
    let rows = s["parents"].as_array().unwrap();
    let active = s["active"].as_u64().unwrap() as usize;
    let mut matrix = vec![];
    let mut detail = vec![];
    let mut closed = 0;
    let mut completed = 0;
    let mut proofs = 0;
    let mut screened = 0;
    let mut cuts = 0;
    let mut sat = 0;
    let mut deferred = 0;
    let mut checked = 0;
    let mut capacity = 0;
    for (i, p) in rows.iter().enumerate() {
        let label = p["name"].as_str().unwrap();
        let size = p["size"].as_u64().unwrap();
        let n = p["cuts"].as_u64().unwrap();
        let left = p["pending"].as_u64().unwrap();
        let c = &p["stats"];
        cuts += n;
        screened += size - p["unscreened"].as_u64().unwrap();
        completed += usize::from(left == 0);
        closed += usize::from(p["phase"] == "Closed");
        proofs += usize::from(!p["capacity_parent"].is_null());
        sat += c["sat"].as_u64().unwrap();
        checked += c["checked"].as_u64().unwrap();
        capacity += p["capacity_ids"].as_array().unwrap().len();
        let open = size - n - left - p["bypassed"].as_u64().unwrap_or(0);
        deferred += open;
        if i + active >= rows.len() {
            for a in 0..32 {
                matrix.push(json!({"parent":label,"a":format!("{a:02}"),"n":f.map[32*(i+active-rows.len())+a]}))
            }
        }
        if i + 12 >= rows.len() {
            detail.push(json!({"parent":label,"phase":p["phase"],"size":size,"before":p["before"],"cuts":n,"left":left,"open":open,"capacity":p["capacity_ids"].as_array().unwrap().len(),"sat":c["sat"],"unknown":c["unknown"]}));
        }
    }
    let elapsed = s["elapsed_ms"].as_u64().unwrap() / 1000;
    let rt = &s["runtime"];
    let mut data = json!({"metrics":[{"phase":s["phase"],"closed":closed,"completed":completed,"remaining":11068-completed,"screened":screened,"cuts":cuts,"deferred":deferred,"proofs":proofs,"checked":checked,"capacity":capacity,"sat":sat,"saved":rt["saved"]}],"trace":[{"s":elapsed,"closed":closed,"completed":completed,"screened":screened,"cuts":cuts}],"detail":detail});
    if !matrix.is_empty() {
        data["matrix"] = json!(matrix);
    }
    let gpu = &rt["gpu"];
    if !gpu.is_null() {
        data["device"] = json!([{"orbit":gpu["orbit"],"best":gpu["best"],"current":gpu["current"],"flips":gpu["flips"]}]);
        data["ranks"] = json!([{"s":elapsed,"best":gpu["best"],"current":gpu["current"]}]);
    }
    let now = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%S.%3NZ"])
        .output()
        .unwrap();
    let msg = uid();
    put(
        &dir.join("pending"),
        &format!("{msg}.json"),
        &json!({"protocol_version":1,"experiment_id":id,"definition_version":1,"measurement_id":msg,"observed_at":std::str::from_utf8(&now.stdout).unwrap().trim(),"status":f.status,"datasets":data}),
    );
}
