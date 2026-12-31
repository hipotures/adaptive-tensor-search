//! A single monotonic clock spans all passes, parents and waves. Workers
//! encode records in parallel. Only the timer and final drain publish them.
use super::*;
use std::io::{BufWriter, Read};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};

const PERIOD: Duration = Duration::from_secs(60);
const MAGIC: &[u8; 8] = b"SS4PFX01";
const HEADER: usize = MAGIC.len() + 4 * TOTAL;

pub fn encode(value: &Value) -> Vec<u8> {
    let mut bytes = br#"{"data":"#.to_vec();
    serde_json::to_writer(&mut bytes, value).unwrap();
    let sha = digest(&bytes[8..]);
    write!(&mut bytes, ",\"sha\":\"{sha}\"}}").unwrap();
    bytes
}

// Hold the original inode open across atomic replacements. A running
// pass always reads the exact snapshot it started with.
#[derive(Default)]
pub struct Index {
    pack: Option<fs::File>,
    delta: Option<Box<Index>>,
    offsets: BTreeMap<usize, (u64, usize)>,
}
impl Index {
    pub fn load(dir: &Path) -> Self {
        let mut base = Self::open(&dir.join("prefixes.bin"));
        let delta = Self::open(&dir.join("updates.bin"));
        if delta.pack.is_some() {
            assert!(base.pack.is_some());
            for &id in delta.offsets.keys() {
                base.offsets.entry(id).or_insert((0, 0));
            }
            base.delta = Some(Box::new(delta));
        }
        base
    }
    fn open(path: &Path) -> Self {
        let mut file = match fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(e) => panic!("prefix index: {e}"),
        };
        let mut header = vec![0; HEADER];
        file.read_exact(&mut header).unwrap();
        assert_eq!(&header[..8], MAGIC);
        let mut pos = HEADER as u64;
        let mut offsets = BTreeMap::new();
        for (i, n) in header[8..].chunks_exact(4).enumerate() {
            let len = u32::from_le_bytes(n.try_into().unwrap()) as usize;
            if len > 0 {
                offsets.insert(i, (pos, len));
                pos += len as u64;
            }
        }
        assert_eq!(
            pos,
            file.metadata().unwrap().len(),
            "invalid prefix pack size"
        );
        Self {
            pack: Some(file),
            delta: None,
            offsets,
        }
    }

    #[cfg(all(test, feature = "gpu"))]
    pub fn updated_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.delta.iter().flat_map(|d| d.ids())
    }
    pub fn ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.offsets.keys().copied()
    }
    fn bytes(&self, id: usize) -> Vec<u8> {
        if let Some(delta) = &self.delta {
            if delta.offsets.contains_key(&id) {
                return delta.bytes(id);
            }
        }
        let (offset, len) = self.offsets[&id];
        let mut bytes = vec![0; len];
        self.pack
            .as_ref()
            .unwrap()
            .read_exact_at(&mut bytes, offset)
            .unwrap();
        bytes
    }
    fn merge(&self, dir: &Path, updates: BTreeMap<usize, Vec<u8>>) {
        // The large initial pack is immutable. Publish only modified
        // slots in a second atomic pack, retaining all older overrides.
        if self.pack.is_some() {
            self.delta
                .as_deref()
                .unwrap_or(&Self::default())
                .write(&dir.join("updates.bin"), updates);
        } else {
            self.write(&dir.join("prefixes.bin"), updates);
        }
    }
    fn write(&self, path: &Path, updates: BTreeMap<usize, Vec<u8>>) {
        assert!(self.delta.is_none());
        let mut lengths = vec![0u32; TOTAL];
        for (&id, &(_, len)) in &self.offsets {
            lengths[id] = len.try_into().unwrap();
        }
        for (&id, bytes) in &updates {
            lengths[id] = bytes.len().try_into().unwrap();
        }
        publish(path, |out| {
            out.write_all(MAGIC).unwrap();
            for len in &lengths {
                out.write_all(&len.to_le_bytes()).unwrap();
            }
            for (id, len) in lengths.into_iter().enumerate() {
                if let Some(bytes) = updates.get(&id) {
                    out.write_all(bytes).unwrap();
                } else if len != 0 {
                    out.write_all(&self.bytes(id)).unwrap();
                }
            }
        });
    }
}
impl Parent {
    // Limit live file descriptors to active search or audit tasks.
    pub fn with_index(mut self) -> Self {
        self.index = Index::load(&Path::new("results").join(&self.name)).into();
        self
    }
    pub fn has_prefix(&self, id: usize) -> bool {
        self.index.offsets.contains_key(&id)
            || Path::new(&format!("results/{}/prefix-{id:05}.json", self.name)).exists()
    }
    pub fn prefix(&self, id: usize) -> Record {
        self.read_prefix(id, false)
    }
    pub fn audit_prefix(&self, id: usize) -> Record {
        self.read_prefix(id, true)
    }
    fn read_prefix(&self, id: usize, audit: bool) -> Record {
        let bytes = if self.index.offsets.contains_key(&id) {
            compact::expand(&self.index.bytes(id))
        } else {
            fs::read(format!("results/{}/prefix-{id:05}.json", self.name)).unwrap()
        };
        let r = compact::decode_record(self, id, &bytes, audit);
        assert_eq!((&r.name, r.id), (&self.name, id));
        r
    }
}

// Temporary files are invisible to the legacy prefix and screen readers.
fn publish(path: &Path, write: impl FnOnce(&mut BufWriter<fs::File>)) {
    let tmp = path.with_file_name(format!(
        ".{}.tmp",
        path.file_name().unwrap().to_str().unwrap()
    ));
    let mut out = BufWriter::with_capacity(256 * 1024, fs::File::create(&tmp).unwrap());
    write(&mut out);
    out.flush().unwrap();
    out.get_ref().sync_all().unwrap();
    drop(out);
    fs::rename(tmp, path).unwrap();
}

#[derive(Default)]
struct Batch {
    files: BTreeMap<PathBuf, Vec<u8>>,
    prefixes: BTreeMap<PathBuf, BTreeMap<usize, Vec<u8>>>,
    waves: BTreeMap<PathBuf, Vec<u8>>,
}
fn sync(path: &Path) {
    fs::File::open(path).unwrap().sync_all().unwrap();
}
impl Batch {
    fn flush(self, root: &Path) {
        let mut dirs = std::collections::BTreeSet::new();
        // Screens (including the selected plan at offset zero) precede
        // their prefixes. Only durable prerequisites may justify a wave.
        for (path, bytes) in self.files {
            publish(&path, |out| out.write_all(&bytes).unwrap());
            dirs.insert(path.parent().unwrap().to_owned());
        }
        // Persist screen renames before making a pack visible on restart.
        for dir in dirs.iter() {
            sync(dir);
        }
        dirs.clear();
        for (dir, updates) in self.prefixes {
            Index::load(&dir).merge(&dir, updates);
            dirs.insert(dir);
        }
        for dir in dirs {
            sync(&dir);
        }
        for log in ["starts.jsonl", "cuda.jsonl"] {
            let path = root.join(log);
            if path.exists() {
                sync(&path);
            }
        }
        sync(root);
        for (path, bytes) in self.waves {
            publish(&path, |out| out.write_all(&bytes).unwrap());
            // Each wave is independently durable. Earlier SAT work may remain open.
            sync(root);
        }
    }
}

pub struct Clock {
    publication: Arc<Mutex<()>>,
    pending: Arc<Mutex<Batch>>,
    stop: mpsc::Sender<()>,
    writer: Option<std::thread::JoinHandle<()>>,
}
impl Default for Clock {
    fn default() -> Self {
        Self::start("results".into())
    }
}
impl Clock {
    fn start(root: PathBuf) -> Self {
        let pending = Arc::new(Mutex::new(Batch::default()));
        let work = pending.clone();
        let publication = Arc::new(Mutex::new(()));
        let publishing = publication.clone();
        let (stop, rx) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            let mut last = Instant::now();
            loop {
                let drain = match rx.recv_timeout(PERIOD.saturating_sub(last.elapsed())) {
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    Err(mpsc::RecvTimeoutError::Timeout) => false,
                    Ok(()) => true,
                };
                let _guard = publishing.lock().unwrap();
                let batch = std::mem::take(&mut *work.lock().unwrap());
                last = Instant::now();
                batch.flush(&root);
                if drain {
                    return;
                }
            }
        });
        Self {
            publication,
            pending,
            stop,
            writer: Some(writer),
        }
    }
    fn batch(&self) -> std::sync::MutexGuard<'_, Batch> {
        assert!(
            !self.writer.as_ref().unwrap().is_finished(),
            "checkpoint writer failed"
        );
        self.pending.lock().unwrap()
    }
    pub fn file(&self, path: &str, bytes: Vec<u8>) {
        self.batch().files.insert(path.into(), bytes);
    }
    pub fn prefix(&self, r: &Record, bytes: Vec<u8>) {
        self.encoded_prefix(&r.name, r.id, bytes)
    }
    pub fn encoded_prefix(&self, name: &str, id: usize, bytes: Vec<u8>) {
        let dir = PathBuf::from("results").join(name);
        let legacy = dir.join(format!("prefix-{:05}.json", id));
        if legacy.try_exists().unwrap() {
            self.batch().files.insert(legacy, compact::expand(&bytes));
        } else {
            self.batch()
                .prefixes
                .entry(dir)
                .or_default()
                .insert(id, bytes);
        }
    }
    // A parked SAT wave owns only IDs. Synchronize with the handoff from
    // pending memory to the atomic pack so there is no stale-read interval.
    fn latest_bytes(&self, dir: &Path, id: usize) -> Vec<u8> {
        let _guard = self.publication.lock().unwrap();
        let legacy = dir.join(format!("prefix-{id:05}.json"));
        {
            let batch = self.batch();
            if let Some(bytes) = batch.prefixes.get(dir).and_then(|m| m.get(&id)) {
                return compact::expand(bytes);
            }
            if let Some(bytes) = batch.files.get(&legacy) {
                return bytes.clone();
            }
        }
        let index = Index::load(dir);
        if index.offsets.contains_key(&id) {
            compact::expand(&index.bytes(id))
        } else {
            fs::read(legacy).unwrap()
        }
    }
    pub fn latest_prefix(&self, p: &Parent, id: usize) -> Record {
        let bytes = self.latest_bytes(&Path::new("results").join(&p.name), id);
        compact::decode(p, id, &bytes)
    }
    pub fn wave(&self, path: &str, data: &Value) {
        let bytes = encode(data);
        self.batch().waves.insert(path.into(), bytes);
    }
    pub fn finish(&mut self) {
        let _ = self.stop.send(());
        self.writer.take().unwrap().join().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sandbox(label: &str) -> PathBuf {
        let p = env::temp_dir().join(format!("ss4-{label}-{}", std::process::id()));
        fs::create_dir(&p).unwrap();
        p
    }
    #[test]
    fn data_volume_never_triggers_a_checkpoint() {
        assert_eq!(PERIOD, Duration::from_secs(60));
        let root = sandbox("clock");
        let mut clock = Clock::start(root.clone());
        let target = root.join("map.json");
        let wave = root.join("wave-00000.json");
        for i in 0..10000 {
            clock.file(target.to_str().unwrap(), serde_json::to_vec(&i).unwrap());
        }
        clock.wave(wave.to_str().unwrap(), &json!({"pending":0}));
        assert!(!wave.exists() && !target.exists());
        clock.finish();
        assert_eq!(read(target.to_str().unwrap()), 9999);
        assert_eq!(unseal(wave.to_str().unwrap())["pending"], 0);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn parked_sat_reads_updates_before_and_after_publication() {
        let dir = sandbox("sat");
        let old = encode(&json!({"sat":[]}));
        let new = encode(&json!({"sat":["unknown"]}));
        Index::default().merge(&dir, BTreeMap::from([(8, old.clone())]));
        let mut clock = Clock::start(dir.clone());
        assert_eq!(clock.latest_bytes(&dir, 8), old);
        clock
            .batch()
            .prefixes
            .entry(dir.clone())
            .or_default()
            .insert(8, compact::compress(new.clone()));
        assert_eq!(clock.latest_bytes(&dir, 8), new);
        assert_eq!(Index::load(&dir).bytes(8), old);
        clock.finish();
        let mut resumed = Clock::start(dir.clone());
        assert_eq!(resumed.latest_bytes(&dir, 8), new);
        resumed.finish();
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn sparse_merge_preserves_seals_holes_and_live_readers() {
        let dir = sandbox("merge");
        let a = encode(&json!({"id":4,"sat":[]}));
        let b = encode(&json!({"id":TOTAL-1}));
        let c = encode(&json!({"id":4,"sat":["unknown"]}));
        Index::default().merge(
            &dir,
            BTreeMap::from([(4, a.clone()), (TOTAL - 1, b.clone())]),
        );
        let first = Index::load(&dir);
        first.merge(&dir, BTreeMap::from([(4, c.clone())]));
        let second = Index::load(&dir);
        second.merge(&dir, BTreeMap::from([(6, b.clone())]));
        let third = Index::load(&dir);
        assert_eq!(third.bytes(4), c);
        assert_eq!(third.bytes(6), b);
        assert_eq!(third.ids().collect::<Vec<_>>(), [4, 6, TOTAL - 1]);
        assert_eq!(Index::open(&dir.join("prefixes.bin")).bytes(4), a);
        assert_eq!(first.bytes(4), a);
        assert_eq!(second.bytes(4), c);
        assert_eq!(second.bytes(TOTAL - 1), b);
        assert_eq!(second.ids().collect::<Vec<_>>(), [4, TOTAL - 1]);
        fs::remove_dir_all(dir).unwrap();
    }
}
