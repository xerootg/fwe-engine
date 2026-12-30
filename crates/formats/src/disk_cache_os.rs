//! Operating-system primitives for on-disk caches: an exclusive directory lock,
//! filesystem free-space queries, and page-cache release for completed writes.
//!
//! Every raw system call of a disk-backed cache lives here so callers stay entirely
//! in safe Rust.

use std::fs::File;
use std::io;
use std::path::Path;

/// An exclusive advisory lock on a directory, held through an open lock file.
///
/// The lock is `flock(2)` on the file `<dir>/.lock`, so it is released when this value
/// is dropped (closing the file) and contended per open file description: two separate
/// `File` opens of the same lock file contend even within one process.
#[derive(Debug)]
pub struct DirLock {
    _file: File,
}

impl DirLock {
    /// Takes the exclusive lock on `dir`, creating the directory (`0700` on Unix) and its
    /// lock file (`0600` on Unix) when missing, and tightening permissions on pre-existing
    /// directories and `.lock` files once the lock is held. Returns `Ok(None)` when another
    /// process (or another open file in this process) already holds the lock, and `Err` for
    /// any other I/O error.
    pub fn try_acquire(dir: &Path) -> io::Result<Option<Self>> {
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(dir)?;
        let path = dir.join(".lock");
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            use std::os::unix::io::AsRawFd;
            // SAFETY: `flock` only reads its scalar arguments; the descriptor belongs to
            // the `File` moved into the returned lock for the lock's whole lifetime.
            let acquired = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if acquired != 0 {
                let err = io::Error::last_os_error();
                return match err.raw_os_error() {
                    Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN => Ok(None),
                    _ => Err(err),
                };
            }
            let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
            let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
        }
        #[cfg(not(unix))]
        {
            let _ = &file;
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "directory locking requires Unix",
            ));
        }
        #[cfg(unix)]
        Ok(Some(Self { _file: file }))
    }
}

/// Capacity and free space of the filesystem holding a directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsSpace {
    pub capacity_bytes: u64,
    pub available_bytes: u64,
}

#[cfg(unix)]
trait WidenStatvfsField {
    fn widen_u64(self) -> u64;
}

#[cfg(unix)]
impl WidenStatvfsField for u32 {
    fn widen_u64(self) -> u64 {
        u64::from(self)
    }
}

#[cfg(unix)]
impl WidenStatvfsField for u64 {
    fn widen_u64(self) -> u64 {
        self
    }
}

/// Queries the filesystem holding `dir` (`statvfs`): total capacity and the space
/// available to unprivileged users.
pub fn fs_space(dir: &Path) -> io::Result<FsSpace> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let path = CString::new(dir.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains a NUL"))?;
        // SAFETY: `statvfs` only reads the NUL-terminated path and writes its own
        // output structure, which is stack-allocated and fully initialized by the call.
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: see above; `st` is a valid `statvfs` destination for the duration.
        let rc = unsafe { libc::statvfs(path.as_ptr(), &mut st) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        let frsize = st.f_frsize.widen_u64();
        let block_bytes = if frsize > 0 {
            frsize
        } else {
            st.f_bsize.widen_u64()
        };
        Ok(FsSpace {
            capacity_bytes: st.f_blocks.widen_u64().saturating_mul(block_bytes),
            available_bytes: st.f_bavail.widen_u64().saturating_mul(block_bytes),
        })
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "free-space queries require Unix",
        ))
    }
}

/// Advises the kernel that `file`'s pages are not needed again
/// (`posix_fadvise(POSIX_FADV_DONTNEED)`), releasing them from the page cache. The
/// hint is advisory: the return code is ignored, so a completed write or read never
/// fails on it.
pub fn release_file_page_cache(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `posix_fadvise` only reads its scalar arguments; the descriptor belongs
        // to the open `File` borrowed through `file` for the duration of the call.
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn dir_lock_contends_within_one_process_and_releases_on_drop()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempfile::tempdir()?;
        let cache_dir = root.path().join("private-cache");
        let lock = DirLock::try_acquire(&cache_dir)?.ok_or("first acquire holds the lock")?;
        let lock_path = cache_dir.join(".lock");
        assert!(lock_path.is_file(), "the lock file exists");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&cache_dir)?.permissions().mode() & 0o777;
            let lock_mode = std::fs::metadata(&lock_path)?.permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "cache directory created with 0700 mode");
            assert_eq!(lock_mode, 0o600, "lock file created with 0600 mode");
        }
        // POSIX `flock` operates per open file description, so a second `open()` of the
        // same lock file contends even inside this process — and a contended acquire MUST
        // NOT alter directory or lock-file permissions held by the active lock owner.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&cache_dir, std::fs::Permissions::from_mode(0o755))?;
            std::fs::set_permissions(&lock_path, std::fs::Permissions::from_mode(0o644))?;
        }
        let second = DirLock::try_acquire(&cache_dir)?;
        assert!(
            second.is_none(),
            "a held lock refuses a second acquire in the same process"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&cache_dir)?.permissions().mode() & 0o777;
            let lock_mode = std::fs::metadata(&lock_path)?.permissions().mode() & 0o777;
            assert_eq!(
                dir_mode, 0o755,
                "contended acquire must not chmod a directory held by another lock owner"
            );
            assert_eq!(
                lock_mode, 0o644,
                "contended acquire must not chmod a lock file held by another lock owner"
            );
        }
        drop(lock);
        let third =
            DirLock::try_acquire(&cache_dir)?.ok_or("dropping the lock frees the directory")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&cache_dir)?.permissions().mode() & 0o777;
            let lock_mode = std::fs::metadata(&lock_path)?.permissions().mode() & 0o777;
            assert_eq!(
                dir_mode, 0o700,
                "pre-existing cache directory tightened to 0700"
            );
            assert_eq!(lock_mode, 0o600, "pre-existing lock file tightened to 0600");
        }
        drop(third);
        Ok(())
    }

    #[test]
    fn fs_space_reports_capacity_and_availability() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let space = fs_space(dir.path())?;
        assert!(space.capacity_bytes > 0, "capacity is non-zero");
        assert!(space.available_bytes > 0, "available space is non-zero");
        assert!(
            space.available_bytes <= space.capacity_bytes,
            "available space never exceeds capacity"
        );
        Ok(())
    }

    #[test]
    fn release_file_page_cache_succeeds_on_a_temp_file() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("pages.bin");
        let mut file = File::create(&path)?;
        file.write_all(b"release my pages")?;
        file.sync_all()?;
        release_file_page_cache(&file);
        Ok(())
    }
}
