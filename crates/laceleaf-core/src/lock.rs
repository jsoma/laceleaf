use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::error::CoreResult;

/// Permanent `pins/gc.lock` coordinator.
///
/// Readers take blocking shared flock (`LOCK_SH`) before opening a SQLite read snapshot
/// and hold it until the query stream drops. GC takes non-blocking exclusive flock
/// (`LOCK_EX | LOCK_NB`) and skips cleanly when any reader stream is open.
/// Writers never touch `pins/gc.lock`.
#[derive(Debug, Clone)]
pub struct GcLock {
    path: PathBuf,
}

#[derive(Debug)]
pub struct SharedGcGuard {
    _file: File,
}

#[derive(Debug)]
pub struct ExclusiveGcGuard {
    _file: File,
}

impl GcLock {
    pub fn ensure(bucket_dir: &Path) -> CoreResult<Self> {
        let pins_dir = bucket_dir.join("pins");
        std::fs::create_dir_all(&pins_dir)?;
        let path = pins_dir.join("gc.lock");
        if !path.exists() {
            let _ = OpenOptions::new().create(true).write(true).open(&path)?;
        }
        Ok(Self { path })
    }

    pub fn open_existing(bucket_dir: &Path) -> CoreResult<Self> {
        let path = bucket_dir.join("pins").join("gc.lock");
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Acquire blocking shared lock (`LOCK_SH`) for a query snapshot + stream lifetime.
    pub fn acquire_shared(&self) -> CoreResult<SharedGcGuard> {
        let file = OpenOptions::new().read(true).open(&self.path)?;
        loop {
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH) };
            if rc == 0 {
                return Ok(SharedGcGuard { _file: file });
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err.into());
        }
    }

    /// Try non-blocking exclusive lock (`LOCK_EX | LOCK_NB`) for GC.
    /// Returns `Ok(None)` if any reader currently holds `LOCK_SH`.
    pub fn try_acquire_exclusive(&self) -> CoreResult<Option<ExclusiveGcGuard>> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&self.path)?;
        loop {
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc == 0 {
                return Ok(Some(ExclusiveGcGuard { _file: file }));
            }
            let err = std::io::Error::last_os_error();
            match err.kind() {
                std::io::ErrorKind::Interrupted => continue,
                std::io::ErrorKind::WouldBlock => return Ok(None),
                _ => return Err(err.into()),
            }
        }
    }
}
