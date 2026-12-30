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
    let mut finished = 0;
    let mut closed = 0;
    let mut ab = 0;
    let mut b = 0;
    let mut cuts = 0;
    for (i, p) in rows.iter().enumerate() {
        let label = p["name"].as_str().unwrap();
        for a in 0..32 {
            matrix.push(json!({"parent":label,"a":format!("{a:02}"),"n":f.map[32*i+a]}));
        }
        finished += (!matches!(p["phase"].as_str().unwrap(), "AB" | "B")) as usize;
        closed += (p["phase"] == "Closed") as usize;
        ab += p["ab"].as_u64().unwrap();
        b += p["b"].as_u64().unwrap();
        cuts += p["cuts"].as_u64().unwrap();
        detail.push(json!({"parent":label,"band":p["case"]["band"],"pilot":p["case"]["open"],"phase":p["phase"],"ab":p["ab"],"extra":p["stats"][0]["open"],"sub":p["counts"][6],"cuts":p["cuts"],"b":p["b"],"ms":p["ms"]}));
    }
    let elapsed = s["elapsed_ms"].as_u64().unwrap();
    let phase = if f.status != "running" && finished < rows.len() {
        "Partial"
    } else if finished == rows.len() {
        "Finished"
    } else if rows.iter().any(|r| r["phase"] == "AB") {
        "Mixed projections"
    } else {
        "Conditional B"
    };
    let now = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%S.%3NZ"])
        .output()
        .unwrap();
    let msg = uid();
    let data = json!({"metrics":[{"phase":phase,"finished":finished,"closed":closed,"ab":ab,"b":b,"cuts":cuts,"s":elapsed/1000,"open":finished-closed}],"trace":[{"s":elapsed/1000,"cuts":cuts,"ab":ab,"b":b}],"detail":detail,"matrix":matrix});
    put(
        &dir.join("pending"),
        &format!("{msg}.json"),
        &json!({"protocol_version":1,"experiment_id":id,"definition_version":1,"measurement_id":msg,"observed_at":std::str::from_utf8(&now.stdout).unwrap().trim(),"status":f.status,"datasets":data}),
    );
}
