use super::*;
include!("../shared/spool.rs");
pub struct View {
    dir: PathBuf,
    id: String,
}
impl View {
    pub fn new() -> Self {
        let id = env::var("A2_RUN_ID").unwrap_or_else(|_| format!("probe-{}", uid()));
        let dir = PathBuf::from(env::var("VISUALIS_SPOOL").unwrap()).join(&id);
        fs::create_dir(&dir).unwrap();
        for name in ["definitions", "pending"] {
            fs::create_dir(dir.join(name)).unwrap()
        }
        let mut def: Value = serde_json::from_str(include_str!("probe.json")).unwrap();
        def["experiment_id"] = json!(id);
        def["session"]["id"] = json!(env::var("A2_SESSION").unwrap_or_else(|_| id.clone()));
        put(&dir.join("definitions"), "00000001.json", &def);
        Self { dir, id }
    }
    pub fn emit(&self, rows: &[Value], sat: &[Value], phase: &str, status: &str) {
        let utc = String::from_utf8(
            std::process::Command::new("date")
                .args(["-u", "+%Y-%m-%dT%H:%M:%S.%3NZ"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap();
        let id = uid();
        let count = |s: &str| sat.iter().filter(|v| v["result"] == s).count();
        let ds = json!({"summary":[{"phase":phase,"checked":sat.len(),"sat":count("sat"),"negative":count("double_unsat"),"unknown":count("unknown")+count("unconfirmed")}],"reasons":rows});
        put(
            &self.dir.join("pending"),
            &format!("{id}.json"),
            &json!({"protocol_version":1,"experiment_id":self.id,"definition_version":1,"measurement_id":id,"observed_at":utc.trim(),"status":status,"datasets":ds}),
        );
    }
}
