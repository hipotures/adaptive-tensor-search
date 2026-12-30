//! Native Visualis producer. Only the initial sample gates CUDA startup.
use anyhow::{ensure, Result};
use chrono::{SecondsFormat, Utc};
use serde_json::{json, Value};
use std::ffi::CString;
use std::fs;
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

fn publish(path: &Path, doc: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(doc)?;
    ensure!(
        bytes.len() <= mv_protocol::MAX_FILE_BYTES,
        "Visualis file exceeds 1 MiB"
    );
    let tmp = path.with_extension("tmp");
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    let src = CString::new(tmp.as_os_str().as_bytes())?;
    let dst = CString::new(path.as_os_str().as_bytes())?;
    if unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    fs::File::open(path.parent().unwrap())?.sync_all()?;
    Ok(())
}

pub struct Live {
    pending: PathBuf,
    definition: Value,
}

impl Live {
    pub fn new(spool: &Path, definition: Value) -> Result<Self> {
        let id = mv_protocol::id(&definition["experiment_id"])?;
        let dir = spool.join(id);
        let pending = dir.join("pending");
        fs::create_dir_all(&pending)?;
        fs::create_dir_all(dir.join("definitions"))?;
        publish(&dir.join("definitions/00000001.json"), &definition)?;
        Ok(Self {
            pending,
            definition,
        })
    }

    /// Register before writing so even an immediate ACK wakes us. Later
    /// checkpoints only write files and do not depend on collector availability.
    pub fn start(&self, datasets: Value) -> Result<()> {
        let dir = CString::new(self.pending.as_os_str().as_bytes())?;
        let raw = unsafe { libc::inotify_init1(libc::IN_CLOEXEC | libc::IN_NONBLOCK) };
        ensure!(raw >= 0, "cannot open Visualis readiness watcher");
        let watch = unsafe { OwnedFd::from_raw_fd(raw) };
        ensure!(
            unsafe { libc::inotify_add_watch(watch.as_raw_fd(), dir.as_ptr(), libc::IN_DELETE) }
                >= 0,
            "cannot watch Visualis pending directory"
        );
        let path = self.write_sample(datasets, "running")?;
        println!("Initial measurement {}", path.display());
        let mut fd = libc::pollfd {
            fd: watch.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        ensure!(
            unsafe { libc::poll(&mut fd, 1, 25_000) } > 0
                && fd.revents & libc::POLLIN != 0
                && self.pending.is_dir()
                && !path.try_exists()?,
            "no Visualis collection within 25 s, refusing CUDA"
        );
        println!("Visualis collected initial measurement");
        Ok(())
    }

    pub fn emit(&self, datasets: Value, status: &str) -> Result<()> {
        self.write_sample(datasets, status)?;
        Ok(())
    }

    fn write_sample(&self, datasets: Value, status: &str) -> Result<PathBuf> {
        let uuid = fs::read_to_string("/proc/sys/kernel/random/uuid")?;
        let id = uuid.trim();
        let sample = json!({"protocol_version":1,"experiment_id":self.definition["experiment_id"],
            "definition_version":self.definition["version"],"measurement_id":id,
            "observed_at":Utc::now().to_rfc3339_opts(SecondsFormat::Millis,true),
            "datasets":datasets,"status":status});
        mv_protocol::validate_measurement(&sample, &self.definition)?;
        let path = self.pending.join(format!("{id}.json"));
        publish(&path, &sample)?;
        Ok(path)
    }
}
