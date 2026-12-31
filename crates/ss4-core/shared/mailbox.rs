use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
struct Frame {
    s: Value,
    map: Vec<Bin>,
    active: Vec<(usize, Vec<u8>)>,
    status: String,
}
#[derive(Default)]
struct Mailbox {
    latest: Option<Frame>,
    urgent: bool,
    done: bool,
}
pub struct View {
    slot: Arc<(Mutex<Mailbox>, Condvar)>,
    writer: Option<std::thread::JoinHandle<()>>,
}
impl View {
    pub fn new() -> Self {
        Self::with_budget(None)
    }
    pub fn with_budget(budget_s: Option<u64>) -> Self {
        Self::with_title(budget_s, |_, _| None)
    }
    fn with_title(budget_s: Option<u64>, title: impl FnOnce(&str, &str) -> Option<String>) -> Self {
        let id = env::var("A2_RUN_ID").unwrap_or_else(|_| format!("ss4-{}", uid()));
        let dir = PathBuf::from(env::var("VISUALIS_SPOOL").unwrap()).join(&id);
        fs::create_dir(&dir).unwrap();
        for d in ["definitions", "pending"] {
            fs::create_dir(dir.join(d)).unwrap()
        }
        let mut def: Value = serde_json::from_str(DEFINITION).unwrap();
        if let Some(seconds) = budget_s {
            def["run"]["budget_s"] = json!(seconds);
        }
        def["experiment_id"] = json!(id);
        def["session"]["id"] = json!(env::var("A2_SESSION").unwrap_or_else(|_| id.clone()));
        if let Some(name) = title(&id, def["session"]["id"].as_str().unwrap()) {
            def["title"] = json!(name);
        }
        put(&dir.join("definitions"), "00000001.json", &def);
        let slot = Arc::new((Mutex::new(Mailbox::default()), Condvar::new()));
        let rx = slot.clone();
        let writer = std::thread::spawn(move || {
            let mut next = Instant::now() + Duration::from_secs(10);
            let mut current = None;
            loop {
                let (lock, cv) = &*rx;
                let mut mailbox = lock.lock().unwrap();
                while !mailbox.urgent && !mailbox.done && Instant::now() < next {
                    mailbox = cv
                        .wait_timeout(mailbox, next.saturating_duration_since(Instant::now()))
                        .unwrap()
                        .0;
                }
                if let Some(frame) = mailbox.latest.take() {
                    current = Some(frame)
                }
                mailbox.urgent = false;
                let done = mailbox.done;
                drop(mailbox);
                while Instant::now() >= next {
                    next += Duration::from_secs(10)
                }
                if let Some(f) = &current {
                    publish(&dir, &id, f)
                }
                if done {
                    break;
                }
            }
        });
        Self {
            slot,
            writer: Some(writer),
        }
    }
    pub fn emit(&mut self, s: &Value, map: &[Bin], active: &[(usize, Vec<u8>)], status: &str) {
        let frame = Frame {
            s: s.clone(),
            map: map.to_vec(),
            active: active.to_vec(),
            status: status.into(),
        };
        let (lock, cv) = &*self.slot;
        let done = status != "running";
        let mut m = lock.lock().unwrap();
        m.latest = Some(frame);
        m.done = done;
        m.urgent |= s["urgent"] == true || done;
        drop(m);
        if done || s["urgent"] == true {
            cv.notify_one()
        }
        if done {
            self.writer.take().unwrap().join().unwrap()
        }
    }
}
