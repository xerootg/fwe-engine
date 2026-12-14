//! Bounded byte readers enforcing strict size limits on untrusted or manifest files.

use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Atomically writes `payload` to `path` via a sibling `.tmp` file, `sync_all`, and `rename`,
/// removing the temporary file if any step fails.
pub fn write_atomic(path: &Path, payload: &[u8]) -> Result<(), std::io::Error> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    let res = (|| -> Result<(), std::io::Error> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(payload)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(err) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Reads a file up to `max_bytes`, failing explicitly if the file exceeds the cap.
pub fn read_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, BoundedIoError> {
    let file = File::open(path).map_err(BoundedIoError::Io)?;
    let metadata = file.metadata().map_err(BoundedIoError::Io)?;
    if metadata.len() > max_bytes {
        return Err(BoundedIoError::ExceedsLimit {
            actual: metadata.len(),
            limit: max_bytes,
        });
    }
    let mut reader = file.take(max_bytes.saturating_add(1));
    let mut buf = Vec::with_capacity(metadata.len() as usize);
    reader.read_to_end(&mut buf).map_err(BoundedIoError::Io)?;
    if (buf.len() as u64) > max_bytes {
        return Err(BoundedIoError::ExceedsLimit {
            actual: buf.len() as u64,
            limit: max_bytes,
        });
    }
    Ok(buf)
}

/// Errors returned by bounded file reads.
#[derive(Debug)]
pub enum BoundedIoError {
    Io(std::io::Error),
    ExceedsLimit { actual: u64, limit: u64 },
}

impl fmt::Display for BoundedIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::ExceedsLimit { actual, limit } => {
                write!(f, "file size ({actual} bytes) exceeds cap ({limit} bytes)")
            }
        }
    }
}

impl std::error::Error for BoundedIoError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn read_bounded_rejects_oversized_file() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("oversized.bin");
        let mut f = File::create(&path)?;
        f.write_all(&[0x55; 64])?;
        let err = read_bounded(&path, 32);
        assert!(matches!(
            err,
            Err(BoundedIoError::ExceedsLimit {
                actual: 64,
                limit: 32
            })
        ));
        Ok(())
    }
}
