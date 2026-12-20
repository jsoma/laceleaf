use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rusqlite::Transaction;
use serde::{Deserialize, Serialize};

use crate::error::CoreResult;
use crate::schema::{current_head_rev, ColSpec, RelationKind};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelationMeta {
    pub name: String,
    pub kind: RelationKind,
    pub key_cols: Vec<String>,
    pub schema: Vec<ColSpec>,
    pub sql_def: Option<String>,
    pub live_rows: i64,
    pub stale_rows: i64,
    pub updated_rev: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveBulkPart {
    pub relation: String,
    pub part_id: String,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub row_count: i64,
    pub added_rev: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BulkTombstone {
    pub relation: String,
    pub unit_id: String,
    pub min_rev: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutableRowRecord {
    pub relation: String,
    pub key_json: String,
    pub row_json: String,
    pub unit_ref: String,
    pub deleted: bool,
    pub updated_rev: i64,
    pub reviewer: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverrideRecord {
    pub target_relation: String,
    pub subject_key_json: String,
    pub field: String,
    pub value_json: String,
    pub unit_ref: String,
    pub reviewer: Option<String>,
    pub updated_rev: i64,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitationRecord {
    pub citation_ref: String,
    pub unit_ref: String,
    pub kind: String,
    pub version: i64,
    pub payload_json: String,
    pub quote: Option<String>,
    pub label: Option<String>,
    pub updated_rev: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewRecord {
    pub layer: String,
    pub target: String,
    pub reviewer: String,
    pub aspect: String,
    pub verdict: String,
    pub note: Option<String>,
    pub expected_results_sig: String,
    pub reviewed_at: String,
    pub updated_rev: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    pub path: String,
    pub sha256: String,
    pub size_bytes: i64,
    pub mtime_ns: i64,
    pub unit_ref: String,
}

/// Complete single-revision catalog snapshot read from ONE SQLite `BEGIN DEFERRED` transaction
/// while holding `LOCK_SH` on `pins/gc.lock`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogSnapshot {
    pub head_rev: i64,
    pub bucket_dir: PathBuf,
    pub files: Vec<FileRecord>,
    pub retained_blob_shas: Vec<String>,
    pub relations: Vec<RelationMeta>,
    pub bulk_parts: Vec<ActiveBulkPart>,
    pub bulk_tombstones: Vec<BulkTombstone>,
    pub mutable_rows: Vec<MutableRowRecord>,
    pub overrides: Vec<OverrideRecord>,
    pub mutable_citations: Vec<CitationRecord>,
    pub reviews: Vec<ReviewRecord>,
}

/// Which row-level catalog data a snapshot loads. Relation metadata is always loaded.
/// `relations: None` means every relation's parts, tombstones, mutable rows and overrides.
#[derive(Debug, Clone, Default)]
pub struct Want {
    pub relations: Option<BTreeSet<String>>,
    pub citations: bool,
    pub files: bool,
    pub reviews: bool,
    pub retained_blobs: bool,
}

impl Want {
    pub fn everything() -> Self {
        Self { relations: None, citations: true, files: true, reviews: true, retained_blobs: true }
    }
}

/// Read all catalog metadata, active Parquet part paths, tombstones, and mutable tables
/// from a single SQLite read transaction.
pub fn read_snapshot(tx: &Transaction<'_>, bucket_dir: &Path) -> CoreResult<CatalogSnapshot> {
    read_snapshot_for(tx, bucket_dir, |_, _| Want::everything())
}

/// Like `read_snapshot`, but `select` sees relation metadata and the distinct override targets
/// first and decides which row-level tables to read, all in the same transaction.
pub fn read_snapshot_for(
    tx: &Transaction<'_>,
    bucket_dir: &Path,
    select: impl FnOnce(&[RelationMeta], &[String]) -> Want,
) -> CoreResult<CatalogSnapshot> {
    let head_rev = current_head_rev(tx)?;

    let relations = {
        let mut stmt = tx.prepare(
            "SELECT name, kind, key_cols_json, schema_json, sql_def, live_rows, stale_rows, updated_rev
             FROM relations ORDER BY name",
        )?;
        let raw_rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)?,
            ))
        })?;
        let mut out = Vec::new();
        for item in raw_rows {
            let (name, kind_s, key_s, schema_s, sql_def, live_rows, stale_rows, updated_rev) =
                item?;
            out.push(RelationMeta {
                name,
                kind: RelationKind::parse(&kind_s)?,
                key_cols: serde_json::from_str(&key_s)?,
                schema: serde_json::from_str(&schema_s)?,
                sql_def,
                live_rows,
                stale_rows,
                updated_rev,
            });
        }
        out
    };

    let targets: Vec<String> = {
        let mut stmt = tx.prepare("SELECT DISTINCT target_relation FROM overrides")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };
    let want = select(&relations, &targets);
    // A JSON array of relation names, or NULL for every relation.
    let names: Option<String> =
        want.relations.as_ref().map(|r| serde_json::to_string(r)).transpose()?;
    // `?1 IS NULL OR ...` would hide the relation index from SQLite's planner, so the filter is built per case.
    let in_names = |col: &str| match names {
        Some(_) => format!("{col} IN (SELECT value FROM json_each(?1))"),
        None => "?1 IS NULL".to_string(),
    };

    let files = if !want.files { Vec::new() } else {
        let mut stmt = tx.prepare(
            "SELECT path, sha256, size_bytes, mtime_ns, unit_ref FROM files ORDER BY path",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(FileRecord {
                path: r.get(0)?,
                sha256: r.get(1)?,
                size_bytes: r.get(2)?,
                mtime_ns: r.get(3)?,
                unit_ref: r.get(4)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let retained_blob_shas = if !want.retained_blobs { Vec::new() } else {
        let mut stmt = tx.prepare("SELECT DISTINCT sha256 FROM retained_blobs ORDER BY sha256")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let bulk_parts = {
        let mut stmt = tx.prepare(&format!(
            "SELECT relation, part_id, rel_path, row_count, added_rev
             FROM bulk_parts WHERE retired_rev IS NULL AND {} ORDER BY relation, added_rev, part_id",
            in_names("relation")
        ))?;
        let rows = stmt.query_map([&names], |r| {
            let rel_path: String = r.get(2)?;
            Ok(ActiveBulkPart {
                relation: r.get(0)?,
                part_id: r.get(1)?,
                abs_path: bucket_dir.join(&rel_path),
                rel_path,
                row_count: r.get(3)?,
                added_rev: r.get(4)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let bulk_tombstones = {
        let mut stmt = tx.prepare(&format!(
            "SELECT relation, unit_id, min_rev FROM bulk_tombstones WHERE {} ORDER BY relation, unit_id",
            in_names("relation")
        ))?;
        let rows = stmt.query_map([&names], |r| {
            Ok(BulkTombstone {
                relation: r.get(0)?,
                unit_id: r.get(1)?,
                min_rev: r.get(2)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let mutable_rows = {
        let mut stmt = tx.prepare(&format!(
            "SELECT relation, key_json, row_json, unit_ref, deleted, updated_rev, reviewer, updated_at
             FROM mutable_rows WHERE deleted = 0 AND {} ORDER BY relation, key_json",
            in_names("relation")
        ))?;
        let rows = stmt.query_map([&names], |r| {
            Ok(MutableRowRecord {
                relation: r.get(0)?,
                key_json: r.get(1)?,
                row_json: r.get(2)?,
                unit_ref: r.get(3)?,
                deleted: r.get::<_, i64>(4)? != 0,
                updated_rev: r.get(5)?,
                reviewer: r.get(6)?,
                updated_at: r.get(7)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let overrides = {
        let mut stmt = tx.prepare(&format!(
            "SELECT target_relation, subject_key_json, field, value_json, unit_ref, reviewer, updated_rev, updated_at
             FROM overrides WHERE {} ORDER BY target_relation, subject_key_json, field",
            in_names("target_relation")
        ))?;
        let rows = stmt.query_map([&names], |r| {
            Ok(OverrideRecord {
                target_relation: r.get(0)?,
                subject_key_json: r.get(1)?,
                field: r.get(2)?,
                value_json: r.get(3)?,
                unit_ref: r.get(4)?,
                reviewer: r.get(5)?,
                updated_rev: r.get(6)?,
                updated_at: r.get(7)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let mutable_citations = if !want.citations { Vec::new() } else {
        let mut stmt = tx.prepare(
            "SELECT citation_ref, unit_ref, kind, version, payload_json, quote, label, updated_rev
             FROM mutable_citations ORDER BY citation_ref",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(CitationRecord {
                citation_ref: r.get(0)?,
                unit_ref: r.get(1)?,
                kind: r.get(2)?,
                version: r.get(3)?,
                payload_json: r.get(4)?,
                quote: r.get(5)?,
                label: r.get(6)?,
                updated_rev: r.get(7)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let reviews = if !want.reviews { Vec::new() } else {
        let mut stmt = tx.prepare(
            "SELECT layer, target, reviewer, aspect, verdict, note, expected_results_sig, reviewed_at, updated_rev
             FROM reviews ORDER BY layer, target, reviewer, aspect",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(ReviewRecord {
                layer: r.get(0)?,
                target: r.get(1)?,
                reviewer: r.get(2)?,
                aspect: r.get(3)?,
                verdict: r.get(4)?,
                note: r.get(5)?,
                expected_results_sig: r.get(6)?,
                reviewed_at: r.get(7)?,
                updated_rev: r.get(8)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    Ok(CatalogSnapshot {
        head_rev,
        bucket_dir: bucket_dir.to_path_buf(),
        files,
        retained_blob_shas,
        relations,
        bulk_parts,
        bulk_tombstones,
        mutable_rows,
        overrides,
        mutable_citations,
        reviews,
    })
}
