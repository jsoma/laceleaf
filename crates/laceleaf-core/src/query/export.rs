use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::Path;

use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use super::views::{self, ident, CITATIONS, CITATIONS_BULK, UNMATCHED_OVERRIDES};
use super::{duck, QueryEngine};
use crate::error::{CoreError, CoreResult};
use crate::lock::SharedGcGuard;
use crate::schema::RelationKind;
use crate::snapshot::Want;
use crate::Bucket;

pub struct ExportedTable {
    pub name: String,
    pub kind: &'static str,
    pub key_cols: Vec<String>,
    /// Relative to the export directory.
    pub path: String,
    pub rows: usize,
}

/// One revision's shipped relations. `guard` keeps `LOCK_SH`, so the blobs in `blob_shas` stay on disk
/// until the caller has copied them and dropped this value.
pub struct Export {
    pub rev: i64,
    pub tables: Vec<ExportedTable>,
    /// Saved views in dependency order: each one's definition only reads tables and earlier views.
    pub views: Vec<(String, String)>,
    pub blob_shas: BTreeSet<String>,
    pub guard: SharedGcGuard,
}

impl QueryEngine {
    /// Write each bulk and mutable relation, `citations` and `unmatched_overrides` to
    /// `<out_dir>/tables/<name>.parquet` exactly as live SQL sees them, from one snapshot. Fails if a saved
    /// view reaches something an edition leaves out (`_citations_bulk`, `files`, `reviews`).
    pub fn export(&self, bucket: &Bucket, out_dir: &Path) -> CoreResult<Export> {
        let mut needed = BTreeSet::new();
        let (guard, snap) = bucket.open_snapshot_for(|rels, _| {
            needed = views::everything(rels);
            Want { relations: None, citations: true, files: true, reviews: false, retained_blobs: true }
        })?;
        for v in snap.relations.iter().filter(|r| r.kind == RelationKind::View) {
            if views::tokens(v.sql_def.as_deref().unwrap_or("")).contains(CITATIONS_BULK) {
                return Err(CoreError::Query(format!(
                    "saved view {} reads {CITATIONS_BULK}, which editions do not ship; read {CITATIONS}",
                    v.name
                )));
            }
        }
        let conn = self.connection()?;
        let order = views::install(&conn, &snap, &needed)
            .map_err(|e| CoreError::Query(format!("edition cannot ship its saved views: {e}")))?;

        let mut shipped: Vec<(String, &'static str, Vec<String>)> = snap
            .relations
            .iter()
            .filter(|r| r.name != CITATIONS_BULK)
            .filter_map(|r| match r.kind {
                RelationKind::Bulk => Some((r.name.clone(), "bulk", r.key_cols.clone())),
                RelationKind::Mutable => Some((r.name.clone(), "mutable", r.key_cols.clone())),
                RelationKind::View => None,
            })
            .collect();
        shipped.push((CITATIONS.into(), "citations", Vec::new()));
        shipped.push((UNMATCHED_OVERRIDES.into(), "system", Vec::new()));

        let mut tables = Vec::new();
        for (name, kind, key_cols) in shipped {
            let path = format!("tables/{name}.parquet");
            let rows = write_select(&conn, &format!("SELECT * FROM {}", ident(&name)), &out_dir.join(&path))?;
            tables.push(ExportedTable { name, kind, key_cols, path, rows });
        }
        let views = order
            .into_iter()
            .filter_map(|name| {
                let def = snap.relations.iter().find(|r| r.name == name)?.sql_def.clone()?;
                Some((name, def))
            })
            .collect();
        let mut blob_shas: BTreeSet<String> = snap.files.iter().map(|f| f.sha256.clone()).collect();
        blob_shas.extend(snap.retained_blob_shas.iter().cloned());
        Ok(Export { rev: snap.head_rev, tables, views, blob_shas, guard })
    }
}

/// Stream `sql`'s Arrow batches into a Parquet file at `path` (temp file, fsync, rename). Returns the row count.
fn write_select(conn: &duckdb::Connection, sql: &str, path: &Path) -> CoreResult<usize> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("parquet.{}.tmp", uuid::Uuid::new_v4()));
    let mut stmt = conn.prepare(sql).map_err(duck)?;
    let stream = stmt.stream_arrow([]).map_err(duck)?;
    let props = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
    let mut writer = ArrowWriter::try_new(File::create(&tmp)?, stream.get_schema(), Some(props))?;
    let mut rows = 0;
    for batch in stream {
        let batch = batch.map_err(duck)?;
        rows += batch.num_rows();
        writer.write(&batch)?;
    }
    writer.into_inner()?.sync_all()?;
    fs::rename(&tmp, path)?;
    Ok(rows)
}
