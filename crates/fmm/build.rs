//! Compiles modular cuda/*.cu units in parallel with nvcc into libfmmgpu.a when `gpu` is enabled.
//! Environment: CUDA_HOME (toolkit root; `source code/env.sh`), FMM_CUDA_ARCH (default sm_89),
//! FMM_NVCC_DEFS (extra whitespace-separated nvcc arguments, e.g. `-DFMM_WPB=2 -DFMM_LEAN_RNG`),
//! FMM_PREBUILT_GPU_LIB (optional prebuilt libfmmgpu.a path).

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::SystemTime,
};

const HEADERS: &[&str] = &["cuda/walk_common.cuh", "cuda/walk_kernel.cuh"];

const UNITS: &[&str] = &[
    // Schedule heaviest units first so shorter units fill remaining slots at the tail.
    "cuda/walk_zt_wide.cu",
    "cuda/walk_f3_wide.cu",
    "cuda/walk_zt_wide_tabu.cu",
    "cuda/walk_f3_wide_tabu.cu",
    "cuda/walk_f5_wide.cu",
    "cuda/walk_f5_wide_tabu.cu",
    "cuda/walk_zt.cu",
    "cuda/walk_f3.cu",
    "cuda/walk_zt_tabu.cu",
    "cuda/walk_f3_tabu.cu",
    "cuda/walk_f5.cu",
    "cuda/walk_f5_tabu.cu",
    "cuda/walk_f2_wide_hi.cu",
    "cuda/walk_f2_wide_tabu_hi.cu",
    "cuda/walk_f2_wide_lo.cu",
    "cuda/walk_f2_wide_tabu_lo.cu",
    "cuda/walk_f2_tabu.cu",
    "cuda/walk_f2_mid.cu",
    "cuda/walk_f2.cu",
    "cuda/walk_ss4_escape.cu",
    "cuda/walk_host.cu",
];

fn mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Deterministic 128-bit content hash (two independent FNV-1a lanes with length separation).
struct Hash128(u64, u64);

impl Hash128 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325, 0x8422_2325_cbf2_9ce4)
    }

    fn update_raw(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(Self::FNV_PRIME);
            self.1 ^= (b as u64).wrapping_add(0x9e);
            self.1 = self.1.wrapping_mul(Self::FNV_PRIME);
            self.1 = self.1.rotate_left(7);
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        self.update_raw(bytes);
        let len = bytes.len() as u64;
        self.update_raw(&len.to_le_bytes());
    }

    fn hex(&self) -> String {
        format!("{:016x}{:016x}", self.0, self.1)
    }
}

fn resolve_target_dir(out: &Path) -> PathBuf {
    if let Ok(t) = env::var("CARGO_TARGET_DIR") {
        let p = PathBuf::from(t);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    for anc in out.ancestors() {
        if anc.file_name().and_then(|n| n.to_str()) == Some("target") {
            return anc.to_path_buf();
        }
    }
    PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../target")
}

fn cuda_cache_hash(arch: &str, defs: &str, nvcc: &str) -> String {
    let mut h = Hash128::new();
    h.update(arch.as_bytes());
    h.update(defs.as_bytes());
    let ver = Command::new(nvcc)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {nvcc} --version: {e}"));
    assert!(ver.status.success(), "{nvcc} --version failed");
    h.update(&ver.stdout);
    for &path in HEADERS.iter().chain(UNITS.iter()) {
        h.update(path.as_bytes());
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
        h.update(&bytes);
    }
    h.hex()
}

fn main() {
    for h in HEADERS {
        println!("cargo:rerun-if-changed={h}");
    }
    for u in UNITS {
        println!("cargo:rerun-if-changed={u}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=FMM_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=FMM_NVCC_DEFS");
    println!("cargo:rerun-if-env-changed=FMM_PREBUILT_GPU_LIB");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    println!("cargo:rerun-if-env-changed=MAX_JOBS");
    if env::var_os("CARGO_FEATURE_GPU").is_none() {
        return;
    }
    let cuda = env::var("CUDA_HOME")
        .expect("CUDA_HOME must point to the CUDA toolkit (source code/env.sh), or build with --no-default-features");
    let arch = env::var("FMM_CUDA_ARCH").unwrap_or_else(|_| "sm_89".into());
    let defs = env::var("FMM_NVCC_DEFS").unwrap_or_default();
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let lib = out.join("libfmmgpu.a");

    let link_dir = if let Ok(prebuilt) = env::var("FMM_PREBUILT_GPU_LIB") {
        let p = PathBuf::from(&prebuilt);
        assert!(p.is_file(), "FMM_PREBUILT_GPU_LIB does not exist: {prebuilt}");
        if p.file_name().and_then(|n| n.to_str()) == Some("libfmmgpu.a") {
            p.parent().expect("FMM_PREBUILT_GPU_LIB must have a parent dir").to_path_buf()
        } else {
            fs::copy(&p, &lib).expect("failed to copy FMM_PREBUILT_GPU_LIB to OUT_DIR/libfmmgpu.a");
            out
        }
    } else {
        let nvcc = format!("{cuda}/bin/nvcc");
        let hash = cuda_cache_hash(&arch, &defs, &nvcc);
        let cache_root = resolve_target_dir(&out).join("fmm-cuda-cache");
        let cache_dir = cache_root.join(&hash);
        let cached_lib = cache_dir.join("libfmmgpu.a");
        if cached_lib.is_file() {
            cache_dir
        } else {
            fs::create_dir_all(&cache_dir).expect("failed to create CUDA cache directory");
            let nvcc_tmp = cache_root.join("tmp");
            fs::create_dir_all(&nvcc_tmp).expect("failed to create repo-local nvcc tmp directory");
            let obj_dir = out.join("objs");
            fs::create_dir_all(&obj_dir).expect("failed to create nvcc object directory");
            let want_stamp = format!("{arch}\n{defs}\n");
            let hdr_mtime = HEADERS.iter().filter_map(|h| mtime(Path::new(h))).max();

            let mut objs = Vec::with_capacity(UNITS.len());
            let mut stale = Vec::new();
            for &unit in UNITS {
                let stem = Path::new(unit).file_stem().and_then(|s| s.to_str()).unwrap();
                let obj = obj_dir.join(format!("{stem}.o"));
                let stamp = obj_dir.join(format!("{stem}.stamp"));
                let src_mtime = match (mtime(Path::new(unit)), hdr_mtime) {
                    (Some(u), Some(h)) => Some(u.max(h)),
                    (u, h) => u.or(h),
                };
                let fresh = obj.is_file()
                    && fs::read_to_string(&stamp).ok().as_deref() == Some(want_stamp.as_str())
                    && match (src_mtime, mtime(&obj)) {
                        (Some(s), Some(o)) => o >= s,
                        _ => false,
                    };
                if !fresh {
                    stale.push((unit, obj.clone(), stamp));
                }
                objs.push(obj);
            }

            if !stale.is_empty() {
                let max_jobs = env::var("MAX_JOBS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .or_else(|| {
                        env::var("NUM_JOBS")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok())
                            .filter(|&n| n > 0)
                    })
                    .unwrap_or_else(|| thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
                let workers = stale.len().min(max_jobs);
                let next = AtomicUsize::new(0);
                let def_args: Vec<&str> = defs.split_whitespace().collect();
                thread::scope(|scope| {
                    for _ in 0..workers {
                        scope.spawn(|| {
                            loop {
                                let idx = next.fetch_add(1, Ordering::Relaxed);
                                if idx >= stale.len() {
                                    break;
                                }
                                let (unit, ref obj, ref stamp) = stale[idx];
                                let status = Command::new(&nvcc)
                                    .env("TMPDIR", &nvcc_tmp)
                                    .args(["-O3", "--std=c++17", &format!("-arch={arch}"), "-lineinfo", "-Xcompiler", "-fPIC"])
                                    .args(&def_args)
                                    .args(["-Xptxas", "-warn-spills", "-I", "cuda", "-c", unit, "-o"])
                                    .arg(obj)
                                    .status()
                                    .unwrap_or_else(|e| panic!("failed to run nvcc on {unit}: {e}"));
                                assert!(status.success(), "nvcc failed on {unit}");
                                let _ = fs::write(stamp, &want_stamp);
                            }
                        });
                    }
                });
            }

            let tmp_lib = cache_dir.join(format!("libfmmgpu.a.tmp.{}", std::process::id()));
            if tmp_lib.exists() {
                let _ = fs::remove_file(&tmp_lib);
            }
            let status = Command::new(&nvcc)
                .env("TMPDIR", &nvcc_tmp)
                .arg("-lib")
                .args(&objs)
                .arg("-o")
                .arg(&tmp_lib)
                .status()
                .expect("failed to run nvcc -lib");
            assert!(status.success(), "nvcc -lib failed");
            fs::rename(&tmp_lib, &cached_lib).expect("failed to atomically install cached libfmmgpu.a");
            cache_dir
        }
    };

    println!("cargo:rustc-link-search=native={}", link_dir.display());
    println!("cargo:rustc-link-lib=static=fmmgpu");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=static=cudart_static");
    for l in ["stdc++", "dl", "rt", "pthread"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
}
