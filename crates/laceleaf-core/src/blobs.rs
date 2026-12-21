use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};
use crate::identity::digest;
use crate::schema::{bump_head_rev, current_head_rev, now_iso};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PutBlobResult {
    pub sha256: String,
    pub size_bytes: i64,
    pub rel_path: String,
    pub existed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncFolderResult {
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub unchanged: usize,
    pub rev: i64,
    /// Every added, updated or removed file, in path order. A removed file carries its last `unit_ref`/`sha256`.
    pub changes: Vec<FileChange>,
    /// Entries left out of the sync: broken symlinks, symlink cycles, sockets, devices and FIFOs.
    pub skipped: Vec<SkippedPath>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileChange {
    pub path: String,
    /// `added`, `updated` or `removed`.
    pub change: String,
    pub unit_ref: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedPath {
    pub path: String,
    pub reason: String,
}

pub fn blob_rel_path(sha256: &str) -> CoreResult<String> {
    if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CoreError::InvalidArgument(format!(
            "invalid sha256 hex digest: {sha256:?}"
        )));
    }
    Ok(format!("blobs/{}/{}", &sha256[..2], sha256))
}

pub fn blob_abs_path(bucket_dir: &Path, sha256: &str) -> CoreResult<PathBuf> {
    Ok(bucket_dir.join(blob_rel_path(sha256)?))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

const COPY_CHUNK: usize = 1 << 20;

/// SHA-256 and byte length of a file, read in fixed-size chunks.
fn sha256_file(path: &Path) -> CoreResult<(String, u64)> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; COPY_CHUNK];
    let mut size = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        size += n as u64;
    }
    Ok((hex::encode(h.finalize()), size))
}

fn lock_conn(conn: &Mutex<Connection>) -> CoreResult<std::sync::MutexGuard<'_, Connection>> {
    conn.lock()
        .map_err(|_| CoreError::Internal("sqlite connection mutex poisoned".into()))
}

struct StagedBlob {
    sha: String,
    rel_path: String,
    dest_path: PathBuf,
    tmp_path: PathBuf,
}

impl StagedBlob {
    fn stage(bucket_dir: &Path, bytes: &[u8]) -> CoreResult<Self> {
        let sha = sha256_bytes(bytes);
        let rel_path = blob_rel_path(&sha)?;
        let dest_path = bucket_dir.join(&rel_path);
        if let Some(parent) = dest_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_name = format!(".{sha}.{}.tmp", uuid::Uuid::new_v4());
        let tmp_path = dest_path.with_file_name(tmp_name);
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(bytes)?;
            f.sync_all()?;
        }
        Ok(Self {
            sha,
            rel_path,
            dest_path,
            tmp_path,
        })
    }

    /// Copy `src` into the blob store in fixed-size chunks, hashing the bytes as they are written.
    /// The returned digest and size describe the staged copy, so a file that changes during the
    /// copy still yields a blob whose name matches its content.
    fn stage_file(bucket_dir: &Path, src: &Path) -> CoreResult<(Self, u64)> {
        let blobs_dir = bucket_dir.join("blobs");
        fs::create_dir_all(&blobs_dir)?;
        let copy_path = blobs_dir.join(format!(".copy.{}.tmp", uuid::Uuid::new_v4()));
        let copied = (|| -> CoreResult<(String, u64)> {
            let mut input = File::open(src)?;
            let mut out = File::create(&copy_path)?;
            let mut h = Sha256::new();
            let mut buf = vec![0u8; COPY_CHUNK];
            let mut size = 0u64;
            loop {
                let n = input.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                h.update(&buf[..n]);
                out.write_all(&buf[..n])?;
                size += n as u64;
            }
            out.sync_all()?;
            Ok((hex::encode(h.finalize()), size))
        })();
        let (sha, size) = match copied {
            Ok(v) => v,
            Err(e) => {
                let _ = fs::remove_file(&copy_path);
                return Err(e);
            }
        };
        let rel_path = blob_rel_path(&sha)?;
        let dest_path = bucket_dir.join(&rel_path);
        let tmp_path = dest_path.with_file_name(format!(".{sha}.{}.tmp", uuid::Uuid::new_v4()));
        let moved = dest_path
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| fs::rename(&copy_path, &tmp_path));
        if let Err(e) = moved {
            let _ = fs::remove_file(&copy_path);
            return Err(e.into());
        }
        Ok((
            Self {
                sha,
                rel_path,
                dest_path,
                tmp_path,
            },
            size,
        ))
    }

    /// Install the staged temp file into `dest_path` while holding SQLite `BEGIN IMMEDIATE`
    /// so GC cannot unlink an unreferenced blob between staging and inserting the reference.
    fn install_under_tx(self) -> CoreResult<()> {
        if self.dest_path.exists() {
            let _ = fs::remove_file(&self.tmp_path);
            Ok(())
        } else {
            fs::rename(&self.tmp_path, &self.dest_path)?;
            Ok(())
        }
    }

    fn cleanup(&self) {
        let _ = fs::remove_file(&self.tmp_path);
    }
}

/// Stage and commit a content-addressed blob. Hashing and `fsync` run outside `conn` mutex.
pub fn put_blob(
    conn_mutex: &Mutex<Connection>,
    bucket_dir: &Path,
    bytes: &[u8],
    mime: Option<&str>,
) -> CoreResult<PutBlobResult> {
    let size_bytes = bytes.len() as i64;
    let staged = StagedBlob::stage(bucket_dir, bytes)?;
    let sha = staged.sha.clone();
    let rel_path = staged.rel_path.clone();

    let mut conn = match lock_conn(conn_mutex) {
        Ok(c) => c,
        Err(e) => {
            staged.cleanup();
            return Err(e);
        }
    };
    let tx = match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
        Ok(tx) => tx,
        Err(e) => {
            staged.cleanup();
            return Err(e.into());
        }
    };
    let existed = match tx
        .query_row("SELECT 1 FROM blobs WHERE sha256 = ?1", [&sha], |_| Ok(()))
        .optional()
    {
        Ok(opt) => opt.is_some(),
        Err(e) => {
            staged.cleanup();
            return Err(e.into());
        }
    };
    staged.install_under_tx()?;
    if !existed {
        tx.execute(
            "INSERT INTO blobs (sha256, size_bytes, mime, created_at) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![&sha, size_bytes, mime, now_iso()],
        )?;
    }
    tx.commit()?;
    Ok(PutBlobResult {
        sha256: sha,
        size_bytes,
        rel_path,
        existed,
    })
}

pub fn read_blob(bucket_dir: &Path, sha256: &str) -> CoreResult<Vec<u8>> {
    let path = blob_abs_path(bucket_dir, sha256)?;
    if !path.exists() {
        return Err(CoreError::NotFound(format!("blob {sha256} not found")));
    }
    Ok(fs::read(path)?)
}

fn rel_str(root: &Path, path: &Path) -> CoreResult<String> {
    let rel = path.strip_prefix(root).map_err(|e| CoreError::Internal(e.to_string()))?;
    Ok(rel
        .to_str()
        .ok_or_else(|| CoreError::InvalidArgument("non-UTF-8 file path".into()))?
        .replace('\\', "/"))
}

/// Regular files under `root`, following symlinks to files and directories. Every real directory is walked
/// before any directory link, so a link can never take a path away from the real tree. A directory reached
/// again through a link (an alias, a second link or a cycle) is reported in `skipped`.
fn collect_folder_files(root: &Path, skipped: &mut Vec<SkippedPath>) -> CoreResult<BTreeMap<String, PathBuf>> {
    let mut out = BTreeMap::new();
    let mut visited = BTreeSet::new();
    let mut links = VecDeque::new();
    walk_dir(root, root, &mut visited, &mut out, skipped, &mut links)?;
    while let Some(link) = links.pop_front() {
        walk_dir(root, &link, &mut visited, &mut out, skipped, &mut links)?;
    }
    Ok(out)
}

/// Walk `dir` and its real subdirectories; directory symlinks are queued in `links` for later.
fn walk_dir(
    root: &Path,
    dir: &Path,
    visited: &mut BTreeSet<PathBuf>,
    out: &mut BTreeMap<String, PathBuf>,
    skipped: &mut Vec<SkippedPath>,
    links: &mut VecDeque<PathBuf>,
) -> CoreResult<()> {
    if !visited.insert(fs::canonicalize(dir)?) {
        let reason = "directory already synced through another path (alias, second link or cycle)";
        skipped.push(SkippedPath { path: rel_str(root, dir)?, reason: reason.into() });
        return Ok(());
    }
    let mut entries = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let is_link = entry.file_type()?.is_symlink();
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(e) if is_link => {
                skipped.push(SkippedPath { path: rel_str(root, &path)?, reason: format!("broken symlink: {e}") });
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        if meta.is_dir() && is_link {
            links.push_back(path);
        } else if meta.is_dir() {
            walk_dir(root, &path, visited, out, skipped, links)?;
        } else if meta.is_file() {
            out.insert(rel_str(root, &path)?, path);
        } else {
            skipped.push(SkippedPath { path: rel_str(root, &path)?, reason: "not a regular file".into() });
        }
    }
    Ok(())
}

/// Sync all regular files under `folder` into `blobs` and `files`.
///
/// Every file is hashed by content (streaming SHA-256 outside `conn_mutex`) so same-size,
/// same-mtime replacements (`cp -p`, `utime`) are never missed. Temp blob staging and `fsync`
/// are skipped whenever the content SHA already exists on disk; new/changed blobs are renamed
/// into place inside `BEGIN IMMEDIATE`.
pub fn sync_folder(
    conn_mutex: &Mutex<Connection>,
    bucket_dir: &Path,
    folder: &Path,
) -> CoreResult<SyncFolderResult> {
    if !folder.is_dir() {
        return Err(CoreError::InvalidArgument(format!(
            "sync_folder path is not a directory: {}",
            folder.display()
        )));
    }
    let mut skipped = Vec::new();
    let disk_files = collect_folder_files(folder, &mut skipped)?;

    // Short read-only lookup of existing file hashes outside disk I/O.
    let existing_shas: BTreeMap<String, String> = {
        let conn = lock_conn(conn_mutex)?;
        let mut stmt = conn.prepare("SELECT path, sha256 FROM files")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        rows.collect::<Result<BTreeMap<_, _>, _>>()?
    };

    // Always verify content SHA-256 outside `conn_mutex`; only write/fsync temp blob files
    // when content is new or its blob file is missing on disk.
    let mut staged: Vec<(String, Option<StagedBlob>, String, i64, i64, String)> = Vec::new();
    let mut unchanged_paths: BTreeSet<String> = BTreeSet::new();
    // Any error while staging removes every blob copy this call already staged.
    let stage_all = |staged: &mut Vec<(String, Option<StagedBlob>, String, i64, i64, String)>,
                     unchanged_paths: &mut BTreeSet<String>|
     -> CoreResult<()> {
        for (rel_path, abs_path) in &disk_files {
            let meta = fs::metadata(abs_path)?;
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as i64)
                .unwrap_or(0);
            let (sha, _) = sha256_file(abs_path)?;
            let blob_present = blob_abs_path(bucket_dir, &sha)?.exists();
            if existing_shas.get(rel_path).map(String::as_str) == Some(sha.as_str()) && blob_present {
                unchanged_paths.insert(rel_path.clone());
                continue;
            }
            // Always stage new/changed files so `install_under_tx` installs under `BEGIN IMMEDIATE`,
            // preventing GC from racing against an unreferenced pre-existing blob file.
            let (blob, size) = StagedBlob::stage_file(bucket_dir, abs_path)?;
            let sha = blob.sha.clone();
            let actual_size = size as i64;
            let sb = Some(blob);
            let entity = digest(&[serde_json::Value::String(rel_path.clone())], 6)?;
            let ver = &sha[..12];
            let unit_ref = format!("files:{entity}.{ver}");
            staged.push((rel_path.clone(), sb, sha, actual_size, mtime_ns, unit_ref));
        }
        Ok(())
    };
    if let Err(e) = stage_all(&mut staged, &mut unchanged_paths) {
        for (_, sb, ..) in &staged {
            if let Some(sb) = sb {
                sb.cleanup();
            }
        }
        return Err(e);
    }

    let cleanup_all = |items: &[(String, Option<StagedBlob>, String, i64, i64, String)]| {
        for (_, sb_opt, _, _, _, _) in items {
            if let Some(sb) = sb_opt {
                sb.cleanup();
            }
        }
    };

    let mut conn = match lock_conn(conn_mutex) {
        Ok(c) => c,
        Err(e) => {
            cleanup_all(&staged);
            return Err(e);
        }
    };
    let tx = match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
        Ok(tx) => tx,
        Err(e) => {
            cleanup_all(&staged);
            return Err(e.into());
        }
    };

    let mut existing: BTreeMap<String, (String, String)> = BTreeMap::new();
    {
        let mut stmt = tx.prepare("SELECT path, sha256, unit_ref FROM files")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
        for row in rows {
            let (p, s, u) = row?;
            existing.insert(p, (s, u));
        }
    }
    let mut changes = Vec::new();

    let now = now_iso();
    let mut seen: BTreeSet<String> = unchanged_paths.clone();
    let (mut added, mut updated, mut unchanged) = (0usize, 0usize, unchanged_paths.len());

    for (rel_path, sb_opt, sha, size_bytes, mtime_ns, unit_ref) in staged {
        if let Some(sb) = sb_opt {
            sb.install_under_tx()?;
        }
        seen.insert(rel_path.clone());
        tx.execute(
            "INSERT OR IGNORE INTO blobs (sha256, size_bytes, mime, created_at) VALUES (?1, ?2, NULL, ?3)",
            rusqlite::params![&sha, size_bytes, &now],
        )?;
        let change = |kind: &str| FileChange {
            path: rel_path.clone(),
            change: kind.into(),
            unit_ref: unit_ref.clone(),
            sha256: sha.clone(),
        };
        match existing.get(&rel_path).map(|(s, _)| s) {
            None => {
                changes.push(change("added"));
                tx.execute(
                    "INSERT INTO files (path, sha256, size_bytes, mtime_ns, unit_ref) VALUES (?1, ?2, ?3, ?4, ?5)",
                    rusqlite::params![&rel_path, &sha, size_bytes, mtime_ns, &unit_ref],
                )?;
                added += 1;
            }
            Some(old_sha) if old_sha != &sha => {
                changes.push(change("updated"));
                tx.execute(
                    "UPDATE files SET sha256 = ?2, size_bytes = ?3, mtime_ns = ?4, unit_ref = ?5 WHERE path = ?1",
                    rusqlite::params![&rel_path, &sha, size_bytes, mtime_ns, &unit_ref],
                )?;
                updated += 1;
            }
            Some(_) => {
                unchanged += 1;
            }
        }
    }

    let mut removed = 0usize;
    for (old_path, (old_sha, old_unit)) in &existing {
        if !seen.contains(old_path) {
            tx.execute("DELETE FROM files WHERE path = ?1", [old_path])?;
            removed += 1;
            changes.push(FileChange {
                path: old_path.clone(),
                change: "removed".into(),
                unit_ref: old_unit.clone(),
                sha256: old_sha.clone(),
            });
        }
    }
    changes.sort_by(|a, b| a.path.cmp(&b.path));

    let rev = if added > 0 || updated > 0 || removed > 0 {
        bump_head_rev(&tx)?
    } else {
        current_head_rev(&tx)?
    };
    tx.commit()?;

    Ok(SyncFolderResult {
        added,
        updated,
        removed,
        unchanged,
        rev,
        changes,
        skipped,
    })
}
