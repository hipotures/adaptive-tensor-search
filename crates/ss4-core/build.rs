//! Version the replay rules independently of the search binary. Include new
//! verification modules by default. Keep the exclusion list scheduling-only.
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn add(h: &mut Sha256, path: &Path) {
    println!("cargo:rerun-if-changed={}", path.display());
    if path.is_dir() {
        let mut files: Vec<_> = fs::read_dir(path)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        files.sort();
        for f in files {
            if f.is_dir() || f.extension().is_some_and(|ext| ext == "rs") {
                add(h, &f);
            }
        }
        return;
    }
    let name = path.to_str().unwrap();
    if matches!(
        name,
        "continuation/scheduler.rs"
            | "continuation/device.rs"
            | "continuation/display.rs"
            | "level7/run.rs"
            | "level7/view.rs"
            | "level7/screen.rs"
            | "level7/resume.rs"
            | "level7/algebra.rs"
            | "shared/cuda.rs"
            | "shared/mailbox.rs"
            | "shared/spool.rs"
            | "shared/starts.rs"
    ) {
        return;
    }
    let bytes = fs::read(path).unwrap();
    h.update(name.as_bytes());
    h.update([0]);
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn main() {
    let mut h = Sha256::new();
    for path in [
        "build.rs",
        "Cargo.toml",
        "Cargo.lock",
        "src",
        "shared",
        "continuation",
        "level7",
        "../../../nodus/Cargo.toml",
        "../../../nodus/src",
    ] {
        add(&mut h, Path::new(path));
    }
    println!("cargo:rustc-env=SS4_AUDIT_RULES={:x}", h.finalize());
}
