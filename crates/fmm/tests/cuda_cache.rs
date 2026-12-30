//! Exercise the real build script with a deterministic stand-in for the compiler.
//! No CUDA toolkit, GPU, prebuilt library or existing object cache required.
#![cfg(unix)]
use std::{fs, os::unix::fs::PermissionsExt, process::Command};

#[test]
fn shared_objects_follow_transitive_inputs() {
    let dir = std::env::temp_dir().join(format!(
        "fmm-cache-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs");
    let build = dir.join("build");
    assert!(
        Command::new("rustc")
            .arg("--edition=2024")
            .arg(&script)
            .arg("-o")
            .arg(&build)
            .status()
            .unwrap()
            .success()
    );
    for name in ["bin", "cuda", "first", "second"] {
        fs::create_dir(dir.join(name)).unwrap();
    }
    let nvcc = dir.join("bin/nvcc");
    fs::write(
        &nvcc,
        r#"#!/bin/sh
set -eu
if [ "$1" = "--version" ]; then echo test-v1; exit; fi
last=""
for arg in "$@"; do
  [ "$arg" != "-M" ] || deps=yes
  last="$arg"
done
if [ "${deps:-no}" = yes ]; then
  printf 'deps: %s common.h' "$last"
  if [ "$last" = cuda/walk_ss4_escape.cu ]; then printf ' ss4.h'; fi
  echo
else
  printf 'test object' > "$last"
fi
"#,
    )
    .unwrap();
    fs::set_permissions(&nvcc, fs::Permissions::from_mode(0o755)).unwrap();
    for x in ["common.h", "ss4.h"] {
        fs::write(dir.join(x), "v1").unwrap();
    }
    let units = fs::read_to_string(&script).unwrap();
    let mut total = 0;
    for name in units
        .split('"')
        .filter(|v| v.starts_with("cuda/") && v.ends_with(".cu"))
    {
        fs::write(dir.join(name), "original").unwrap();
        total += 1;
    }
    assert!(total > 1);
    let check = |out: &str, arch: &str, n: usize| {
        let run = Command::new(&build)
            .current_dir(&dir)
            .env("OUT_DIR", dir.join(out))
            .env("CARGO_TARGET_DIR", dir.join("target"))
            .env("CARGO_FEATURE_GPU", "1")
            .env("FMM_CUDA_ARCH", arch)
            .env("CUDA_HOME", &dir)
            .env("MAX_JOBS", "2")
            .env("NVCC_CCBIN", &nvcc)
            .env_remove("FMM_NVCC_DEFS")
            .env_remove("FMM_PREBUILT_GPU_LIB")
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let stdout = String::from_utf8(run.stdout).unwrap();
        assert!(
            stdout
                .lines()
                .any(|line| line == format!("cargo:metadata=CUDA_COMPILED_UNITS={n}")),
            "{stdout}"
        );
    };
    check("first", "sm_89", total);
    check("second", "sm_89", 0);
    fs::write(dir.join("cuda/walk_ss4_escape.cu"), "changed").unwrap();
    check("second", "sm_89", 1);
    fs::write(dir.join("ss4.h"), "v2").unwrap();
    check("first", "sm_89", 1);
    fs::write(dir.join("common.h"), "v2").unwrap();
    check("first", "sm_89", total);
    check("first", "sm_90", total);
    check("second", "sm_89", 0);
    fs::remove_dir_all(dir).unwrap();
}
