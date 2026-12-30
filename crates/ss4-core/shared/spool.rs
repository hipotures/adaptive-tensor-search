use std::io::Read;
use std::path::PathBuf;
fn uid() -> String {
    let mut b = [0; 16];
    fs::File::open("/dev/urandom")
        .unwrap()
        .read_exact(&mut b)
        .unwrap();
    format!("{:032x}", u128::from_le_bytes(b))
}
fn put(dir: &Path, name: &str, x: &Value) {
    let data = serde_json::to_vec(x).unwrap();
    assert!(data.len() < 1048576);
    let tmp = dir.join(format!(".{}.tmp", uid()));
    let mut f = fs::File::create_new(&tmp).unwrap();
    f.write_all(&data).unwrap();
    f.sync_all().unwrap();
    drop(f);
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    extern "C" {
        fn renameat2(fd: i32, src: *const i8, fd2: i32, dst: *const i8, flags: u32) -> i32;
    }
    let cs = |p: &Path| CString::new(p.as_os_str().as_bytes()).unwrap();
    let a = cs(&tmp);
    let b = cs(&dir.join(name));
    // Both paths are local to the directory. RENAME_NOREPLACE prevents overwrites.
    assert_eq!(
        unsafe { renameat2(-100, a.as_ptr(), -100, b.as_ptr(), 1) },
        0
    );
    fs::File::open(dir).unwrap().sync_all().unwrap();
}
