use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn main() {
    if std::env::var_os("CARGO_FEATURE_ATSE_GPU").is_some() {
        build_atse();
    }
    println!("cargo:rerun-if-changed=build.rs");
    // A source archive extracted under another Git tree must not inherit its revision.
    if git(&["ls-files", "--error-unmatch", "src/main.rs"]).is_none() {
        return;
    }
    for name in ["HEAD", "packed-refs"] {
        if let Some(path) = git(&["rev-parse", "--git-path", name]) {
            if std::path::Path::new(&path).is_file() {
                println!("cargo:rerun-if-changed={path}");
            }
        }
    }
    if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
        if let Some(path) = git(&["rev-parse", "--git-path", &branch]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if let Some(sha) = git(&["rev-parse", "--verify", "HEAD"]) {
        println!("cargo:rustc-env=ATS_BUILD_REVISION={sha}");
    }
}

// Compile the two Rust kernels and the host-only CUDA Runtime adapter.
// No changes to the FMM CUDA translation units or their cache key.
fn build_atse() {
    use std::{env, fs, path::PathBuf};
    let src = PathBuf::from("examples/ss4_atse");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").expect("atse-gpu requires CUDA_HOME"));
    for k in [
        "ATSE_SYSROOT",
        "CUDA_HOME",
        "PTXAS",
        "FMM_CUDA_ARCH",
        "CXX",
        "AR",
    ] {
        println!("cargo:rerun-if-env-changed={k}");
    }
    for f in [
        "build-device.sh",
        "device.rs",
        "transfer.rs",
        "policy.rs",
        "bridge.cc",
    ] {
        println!("cargo:rerun-if-changed={}", src.join(f).display());
    }
    let mut device = Command::new("bash");
    device.arg(src.join("build-device.sh")).arg(&out);
    if env::var_os("PTXAS").is_none() {
        device.env("PTXAS", cuda.join("bin/ptxas"));
    }
    assert!(device.status().unwrap().success(), "Rust CUDA build failed. Install the matching nvptx64-nvidia-cuda target or set ATSE_SYSROOT");
    let header = "../fmm/cuda/walk_common.cuh";
    println!("cargo:rerun-if-changed={header}");
    // Only the layout declarations can be included by a host C++ compiler.
    // Take them verbatim, including the actual dispatch prototype. Fail closed on header drift.
    let text = fs::read_to_string(header).unwrap();
    let (layout, _) = text
        .split_once("template <typename F>\ninline DevState<F> dev_state(")
        .expect("review FMM Handle layout");
    let dispatch = text
        .lines()
        .find(|line| line.starts_with("bool dispatch_f2("))
        .expect("review FMM F2 dispatch");
    fs::write(
        out.join("walk_layout.hpp"),
        format!("{layout}{dispatch}\n}}\n"),
    )
    .unwrap();
    let obj = out.join("bridge.o");
    assert!(
        Command::new(env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(["-std=c++17", "-O2", "-fPIC", "-I"])
            .arg(cuda.join("include"))
            .arg("-I")
            .arg(&out)
            .arg("-c")
            .arg(src.join("bridge.cc"))
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap()
            .success(),
        "ATS-E CUDA host adapter failed"
    );
    assert!(
        Command::new(env::var_os("AR").unwrap_or_else(|| "ar".into()))
            .arg("crs")
            .arg(out.join("libatse_bridge.a"))
            .arg(obj)
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
}
