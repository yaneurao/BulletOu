//! Safe log-file replacement and summary lock handling.
use std::path::Path;

// Write a complete replacement next to the destination so interruption never
// truncates the previous log. On Windows rename cannot replace an existing file.
#[cfg(windows)]
pub fn lock_summary_for_update(output_dir: &Path) -> std::io::Result<Option<std::fs::File>> {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped { internal: usize, internal_high: usize, offset: u32, offset_high: u32, event: *mut std::ffi::c_void }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LockFileEx(handle: *mut std::ffi::c_void, flags: u32, reserved: u32, low: u32, high: u32, overlapped: *mut Overlapped) -> i32;
    }
    let file = std::fs::OpenOptions::new().read(true).write(true).create(true)
        .open(output_dir.join("summary-learn.lock"))?;
    let mut overlapped = Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, event: std::ptr::null_mut() };
    if unsafe { LockFileEx(file.as_raw_handle(), 2, 0, 1, 0, &mut overlapped) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(Some(file)) // Closing the handle releases the lock.
}

#[cfg(not(windows))]
pub fn lock_summary_for_update(_output_dir: &Path) -> std::io::Result<Option<std::fs::File>> { Ok(None) }

pub fn atomic_replace_file(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing filename"))?;
    let mut temp_name = name.to_os_string();
    temp_name.push(format!(".tmp-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let temp = parent.join(temp_name);
    let result = (|| {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        #[cfg(windows)] {
            use std::os::windows::ffi::OsStrExt;
            #[link(name = "kernel32")]
            unsafe extern "system" { fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32; }
            let from: Vec<u16> = temp.as_os_str().encode_wide().chain(Some(0)).collect();
            let to: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
            // MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH; both paths are on the same volume.
            let mut attempt = 0;
            loop {
                if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0x1 | 0x8) } != 0 { break; }
                let err = std::io::Error::last_os_error();
                // Readers or other processes may temporarily prevent replacement.
                if attempt >= 10 {
                    return Err(err);
                }
                attempt += 1;
                eprintln!("  WARN: failed to replace {}: {err}; retry {attempt}/10 in 5 seconds", path.display());
                std::thread::sleep(std::time::Duration::from_secs(5));
            }
        }
        #[cfg(not(windows))]
        std::fs::rename(&temp, path)?;
        Ok(())
    })();
    if result.is_err() { let _ = std::fs::remove_file(&temp); }
    result
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(windows)]
    fn windows_summary_lock_coordinates_with_python_reader() {
        let dir = std::env::temp_dir().join(format!("bulletou-summary-lock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let guard = super::lock_summary_for_update(&dir).unwrap();
        let marker = dir.join("acquired");
        let script = "import msvcrt,sys; f=open(sys.argv[1], 'a+b'); f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1); open(sys.argv[2], 'w').close()";
        let mut child = std::process::Command::new("python").arg("-c").arg(script)
            .arg(dir.join("summary-learn.lock")).arg(&marker).spawn().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(!marker.exists(), "Python reader acquired the writer lock too early");
        drop(guard);
        assert!(child.wait().unwrap().success());
        assert!(marker.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
