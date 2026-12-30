type Bin = u8;
use super::*;
include!("../shared/spool.rs");
const DEFINITION: &str = include_str!("probe.json");
include!("../shared/mailbox.rs");
fn publish(dir: &Path, id: &str, f: &Frame) {
    let s = &f.s;
    let st = s["stats"].as_array().unwrap();
    let sum = |k: &str| st.iter().map(|r| r[k].as_u64().unwrap()).sum::<u64>();
    let now = String::from_utf8(
        std::process::Command::new("date")
            .args(["-u", "+%Y-%m-%dT%H:%M:%S.%3NZ"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let mut matrix = Vec::with_capacity(TOTAL);
    for a in 0..32 {
        for b in 0..512 {
            matrix.push(json!({"b":format!("{b:03}"),"a":format!("{a:02}"),"s":f.map[a+32*b]}))
        }
    }
    let pol = &s["calibration"];
    let main = &st[2..];
    let hist: Vec<_> = (0..19)
        .map(|h| {
            let total = |k: &str| main.iter().map(|v| v[k][h].as_u64().unwrap()).sum::<u64>();
            json!({"bucket":h.to_string(),"exact":total("h_exact"),"lower":total("h_lower")})
        })
        .collect();
    let mut dfs = vec![];
    for (n, title) in ["Calibration AB", "Calibration B", "AB", "Additional B"]
        .iter()
        .enumerate()
    {
        for (j, band) in ["1–4096", "4097–8192", "8193–16384", "Limit"]
            .iter()
            .enumerate()
        {
            dfs.push(json!({"phase":title,"band":band,"jobs":st[n]["dfs"][j],"cuts":st[n]["dfs_cuts"][j],"ms":st[n]["dfs_ns"][j].as_u64().unwrap()/1000000}))
        }
    }
    let filters:Vec<_>=["h","flattening","koszul","centroid","quotient","model","nodes","gap","dims"].iter().map(|&name|
 json!({"filter":name,"ab":st[2]["reasons"][name].as_u64().unwrap_or(0),"child":st[3]["reasons"][name].as_u64().unwrap_or(0)})).collect();
    let mut links = vec![];
    let mut nodes = vec![];
    let mut alive = vec![];
    let mut models = vec![];
    let point = |k: usize, depth: usize, name: String| json!({"k":k,"depth":depth,"name":name});
    let root = point(50, 0, "Pivot 3266".into());
    alive.push(root.clone());
    for (i, (ab, children)) in f.active.iter().enumerate() {
        let x = 10 + i * 20;
        let prefix = point(x, 1, format!("AB {ab}"));
        links.extend([root.clone(), prefix.clone()]);
        if f.map[*ab] == 6 {
            nodes.push(prefix.clone())
        } else {
            alive.push(prefix.clone())
        }
        for (j, which) in ["Excluded", "Model", "Open"].iter().enumerate() {
            let count = children
                .iter()
                .filter(|&&c| match j {
                    0 => c <= 4,
                    1 => c == 5,
                    _ => c > 5,
                })
                .count();
            if count == 0 {
                continue;
            }
            let child = point(x + 6 * j - 6, 2, format!("AB {ab} · {which} · {count}"));
            links.extend([child.clone(), prefix.clone()]);
            match j {
                0 => nodes.push(child),
                1 => models.push(child),
                _ => alive.push(child),
            }
        }
        links.push(root.clone())
    }
    let times:Vec<_>=["H","Koszul + centroid","Quotient"].iter().enumerate().map(|(i,k)|json!({"filter":k,"ab":st[2]["filter_ns"][i].as_u64().unwrap()/1000000,"child":st[3]["filter_ns"][i].as_u64().unwrap()/1000000})).collect();
    let elapsed = s["elapsed_ms"].as_u64().unwrap();
    let eta = if s["complete"] == true {
        "0 s".into()
    } else if s["phase"] == "Conditional B" && st[3]["images"].as_u64().unwrap() > 0 {
        let left = s["map_counts"][7].as_u64().unwrap();
        let done = st[2]["open"].as_u64().unwrap().saturating_sub(left);
        format!(
            "~{} s",
            elapsed.saturating_sub(s["branch_start"].as_u64().unwrap()) * left / done.max(1) / 1000
        )
    } else {
        "Estimating".into()
    };
    let metrics = json!({"phase":s["phase"],"finished":s["finished"],"closed":s["excluded"],"ab":s["ab_done"],"b":s["b_images"],"limit":pol["limit"].as_u64().unwrap_or(0),"late":pol["late_cuts"].as_u64().unwrap_or(0),"unique":sum("unique"),"hits":sum("aliases"),"saved":s["b_saved"],"eta":eta,"time":elapsed/1000});
    let trace =
        json!({"s":elapsed/1000,"done":s["finished"],"closed":s["excluded"],"ab":s["ab_done"]});
    let ds = json!({"metrics":[metrics],"trace":[trace],"matrix":matrix,"hist":hist,"dfs":dfs,"filters":filters,"times":times,"links":links,"waiting":alive,"solved":nodes,"models":models});
    let msg = uid();
    put(
        &dir.join("pending"),
        &format!("{msg}.json"),
        &json!({"protocol_version":1,"experiment_id":id,"definition_version":1,"measurement_id":msg,"observed_at":now.trim(),"status":f.status,"datasets":ds}),
    );
}
