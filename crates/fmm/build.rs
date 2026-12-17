//! Compiles cuda/walk.cu with nvcc into a static library when the `gpu` feature is enabled.
//! Environment: CUDA_HOME (toolkit root; `source code/env.sh`), FMM_CUDA_ARCH (default sm_89),
//! FMM_NVCC_DEFS (extra whitespace-separated nvcc arguments, e.g. `-DFMM_WPB=2 -DFMM_LEAN_RNG`).

use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=cuda/walk.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=FMM_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=FMM_NVCC_DEFS");
    println!("cargo:rerun-if-env-changed=FMM_PREBUILT_GPU_LIB");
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
        let stamp = out.join(".nvcc_stamp");
        let want_stamp = format!("{arch}\n{defs}\n");
        let cu_mtime = fs::metadata("cuda/walk.cu").and_then(|m| m.modified()).ok();
        let lib_mtime = fs::metadata(&lib).and_then(|m| m.modified()).ok();
        let fresh = lib.is_file()
            && fs::read_to_string(&stamp).ok().as_deref() == Some(want_stamp.as_str())
            && match (cu_mtime, lib_mtime) {
                (Some(c), Some(l)) => l >= c,
                _ => false,
            };
        if !fresh {
            let status = Command::new(format!("{cuda}/bin/nvcc"))
                .args(["-O3", "--std=c++17", &format!("-arch={arch}"), "-lineinfo", "-Xcompiler", "-fPIC"])
                .args(defs.split_whitespace())
                .args(["-Xptxas", "-warn-spills", "-lib", "cuda/walk.cu", "-o"])
                .arg(&lib)
                .status()
                .expect("failed to run nvcc");
            assert!(status.success(), "nvcc failed");
            let _ = fs::write(&stamp, want_stamp);
        }
        out
    };
    println!("cargo:rustc-link-search=native={}", link_dir.display());
    println!("cargo:rustc-link-lib=static=fmmgpu");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=static=cudart_static");
    for l in ["stdc++", "dl", "rt", "pthread"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
}
