use std::fs;
use std::path::Path;
use std::sync::Mutex;

use rusqlite::{Connection, TransactionBehavior};
use serde::{Deserialize, Serialize};

use crate::blobs::blob_abs_path;
use crate::error::{CoreError, CoreResult};
use crate::lock::GcLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GcResult {
    pub skipped_busy: bool,
    pub reclaimed_parts: usize,
    pub reclaimed_blobs: usize,
}

fn lock_conn(conn: &Mutex<Connection>) -> CoreResult<std::sync::MutexGuard<'_, Connection>> {
    conn.lock()
        .map_err(|_| CoreError::Internal("sqlite connection mutex poisoned".into()))
}

/// Garbage-collect retired Parquet parts and unreferenced blobs.
///
/// Acquires non-blocking `LOCK_EX | LOCK_NB` on `pins/gc.lock`. If any reader holds `LOCK_SH`,
/// skips cleanly (`skipped_busy: true`). Parquet unlinks run outside `conn_mutex`; unreferenced
/// blob recheck and unlink run serialized inside SQLite `BEGIN IMMEDIATE` so `put_blob` cannot race.
pub fn gc(
    conn_mutex: &Mutex<Connection>,
    bucket_dir: &Path,
    gc_lock: &GcLock,
) -> CoreResult<GcResult> {
    let Some(_exclusive_guard) = gc_lock.try_acquire_exclusive()? else {
        return Ok(GcResult {
            skipped_busy: true,
            reclaimed_parts: 0,
            reclaimed_blobs: 0,
        });
    };

    // 1. Read pending_reclaim paths, unlink outside conn_mutex, then delete reclaimed rows.
    let mut reclaimed_parts = 0usize;
    let pending_paths: Vec<String> = {
        let conn = lock_conn(conn_mutex)?;
        let mut stmt = conn.prepare("SELECT rel_path FROM pending_reclaim")?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };
    if !pending_paths.is_empty() {
        let mut removed = Vec::new();
        for rel_path in &pending_paths {
            let abs = bucket_dir.join(rel_path);
            match fs::remove_file(&abs) {
                Ok(()) => {
                    reclaimed_parts += 1;
                    removed.push(rel_path.clone());
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    removed.push(rel_path.clone());
                }
                Err(e) => return Err(e.into()),
            }
        }
        let mut conn = lock_conn(conn_mutex)?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        for rel_path in removed {
            tx.execute(
                "DELETE FROM pending_reclaim WHERE rel_path = ?1",
                [rel_path],
            )?;
        }
        tx.commit()?;
    }

    // 2. Serialize unreferenced blob check + unlink inside BEGIN IMMEDIATE so put_blob cannot race.
    let mut reclaimed_blobs = 0usize;
    {
        let mut conn = lock_conn(conn_mutex)?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let dead_shas: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT b.sha256 FROM blobs b
                 WHERE NOT EXISTS (SELECT 1 FROM files f WHERE f.sha256 = b.sha256)
                   AND NOT EXISTS (SELECT 1 FROM retained_blobs rb WHERE rb.sha256 = b.sha256)",
            )?;
            let rows = stmt.query_map([], |r| r.get(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        for sha in dead_shas {
            tx.execute("DELETE FROM blobs WHERE sha256 = ?1", [&sha])?;
            let abs = blob_abs_path(bucket_dir, &sha)?;
            match fs::remove_file(&abs) {
                Ok(()) => reclaimed_blobs += 1,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        tx.commit()?;
    }

    Ok(GcResult {
        skipped_busy: false,
        reclaimed_parts,
        reclaimed_blobs,
    })
}
