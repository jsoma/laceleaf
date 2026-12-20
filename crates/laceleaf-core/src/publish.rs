use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanBuilder, Float64Builder, Int64Builder, ListBuilder, StringBuilder};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use rusqlite::{Connection, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::blobs::{blob_abs_path, blob_rel_path};
use crate::bulk::{read_active_bulk_rows, write_parquet_atomic};
use crate::error::{CoreError, CoreResult};
use crate::identity::canonical_json;
use crate::lock::GcLock;
use crate::mutable::extract_row_key;
use crate::schema::{
    build_arrow_schema, citations_bulk_schema, ColSpec, RelationKind, CITATIONS_BULK_RELATION,
};
use crate::snapshot::read_snapshot;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishEditionRequest {
    pub out_dir: String,
    #[serde(default)]
    pub edition_id: Option<String>,
    #[serde(default = "default_true")]
    pub include_blobs: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishEditionResult {
    pub out_dir: String,
    pub rev: i64,
    pub tables: Vec<String>,
    pub views: Vec<String>,
    pub blobs_copied: usize,
    pub manifest_path: String,
}

fn rows_to_plain_batch(cols: &[ColSpec], rows: &[Map<String, Value>]) -> CoreResult<RecordBatch> {
    let schema = build_arrow_schema(cols, false)?;
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(cols.len());
    for col in cols {
        let dt = schema.field_with_name(&col.name)?.data_type();
        let arr: ArrayRef = match dt {
            DataType::Utf8 => {
                let mut b = StringBuilder::new();
                for r in rows {
                    match r.get(&col.name) {
                        None | Some(Value::Null) => b.append_null(),
                        Some(Value::String(s)) => b.append_value(s),
                        Some(other) => b.append_value(canonical_json(other)?),
                    }
                }
                Arc::new(b.finish())
            }
            DataType::Int64 => {
                let mut b = Int64Builder::new();
                for r in rows {
                    match r.get(&col.name) {
                        None | Some(Value::Null) => b.append_null(),
                        Some(Value::Number(n)) if n.is_i64() => b.append_value(n.as_i64().unwrap()),
                        Some(other) => {
                            return Err(CoreError::InvalidArgument(format!(
                                "column {:?} expects BIGINT, got {other}",
                                col.name
                            )))
                        }
                    }
                }
                Arc::new(b.finish())
            }
            DataType::Float64 => {
                let mut b = Float64Builder::new();
                for r in rows {
                    match r.get(&col.name) {
                        None | Some(Value::Null) => b.append_null(),
                        Some(Value::Number(n)) if n.as_f64().is_some() => {
                            b.append_value(n.as_f64().unwrap())
                        }
                        Some(other) => {
                            return Err(CoreError::InvalidArgument(format!(
                                "column {:?} expects DOUBLE, got {other}",
                                col.name
                            )))
                        }
                    }
                }
                Arc::new(b.finish())
            }
            DataType::Boolean => {
                let mut b = BooleanBuilder::new();
                for r in rows {
                    match r.get(&col.name) {
                        None | Some(Value::Null) => b.append_null(),
                        Some(Value::Bool(v)) => b.append_value(*v),
                        Some(other) => {
                            return Err(CoreError::InvalidArgument(format!(
                                "column {:?} expects BOOLEAN, got {other}",
                                col.name
                            )))
                        }
                    }
                }
                Arc::new(b.finish())
            }
            DataType::List(field) => match field.data_type() {
                DataType::Utf8 => {
                    let mut b = ListBuilder::new(StringBuilder::new());
                    for r in rows {
                        match r.get(&col.name) {
                            None | Some(Value::Null) => b.append(false),
                            Some(Value::Array(items)) => {
                                for it in items {
                                    match it {
                                        Value::Null => b.values().append_null(),
                                        Value::String(s) => b.values().append_value(s),
                                        other => b.values().append_value(canonical_json(other)?),
                                    }
                                }
                                b.append(true);
                            }
                            Some(other) => {
                                return Err(CoreError::InvalidArgument(format!(
                                    "column {:?} expects VARCHAR[], got {other}",
                                    col.name
                                )))
                            }
                        }
                    }
                    Arc::new(b.finish())
                }
                DataType::Float64 => {
                    let mut b = ListBuilder::new(Float64Builder::new());
                    for r in rows {
                        match r.get(&col.name) {
                            None | Some(Value::Null) => b.append(false),
                            Some(Value::Array(items)) => {
                                for it in items {
                                    match it {
                                        Value::Null => b.values().append_null(),
                                        Value::Number(n) if n.as_f64().is_some() => {
                                            b.values().append_value(n.as_f64().unwrap())
                                        }
                                        other => {
                                            return Err(CoreError::InvalidArgument(format!(
                                                "column {:?} expects DOUBLE[], got {other}",
                                                col.name
                                            )))
                                        }
                                    }
                                }
                                b.append(true);
                            }
                            Some(other) => {
                                return Err(CoreError::InvalidArgument(format!(
                                    "column {:?} expects DOUBLE[], got {other}",
                                    col.name
                                )))
                            }
                        }
                    }
                    Arc::new(b.finish())
                }
                other => {
                    return Err(CoreError::InvalidArgument(format!(
                        "unsupported list element type: {other}"
                    )))
                }
            },
            other => {
                return Err(CoreError::InvalidArgument(format!(
                    "unsupported arrow type: {other}"
                )))
            }
        };
        arrays.push(arr);
    }
    Ok(RecordBatch::try_new(schema, arrays)?)
}

/// Export a static Parquet + `citations.parquet` + saved views + blobs edition at a single revision.
pub fn publish_edition(
    conn: &mut Connection,
    bucket_dir: &Path,
    gc_lock: &GcLock,
    req: &PublishEditionRequest,
) -> CoreResult<PublishEditionResult> {
    let out_dir = PathBuf::from(&req.out_dir);
    fs::create_dir_all(out_dir.join("tables"))?;

    let _guard = gc_lock.acquire_shared()?;
    let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;
    let snap = read_snapshot(&tx, bucket_dir)?;
    drop(tx);

    let mut exported_tables = Vec::new();
    let mut manifest_tables = Map::new();
    let mut manifest_views = Map::new();
    let mut exported_views = Vec::new();

    // Group overrides by (target_relation, subject_key_json).
    let mut ov_by_rel: HashMap<&str, HashMap<&str, Vec<(&str, Value)>>> = HashMap::new();
    for ov in &snap.overrides {
        let val: Value = serde_json::from_str(&ov.value_json)?;
        ov_by_rel
            .entry(ov.target_relation.as_str())
            .or_default()
            .entry(ov.subject_key_json.as_str())
            .or_default()
            .push((ov.field.as_str(), val));
    }

    let mut unmatched_override_rows: Vec<Map<String, Value>> = Vec::new();

    for rel in &snap.relations {
        if rel.name == CITATIONS_BULK_RELATION {
            continue;
        }
        match rel.kind {
            RelationKind::Bulk => {
                let parts: Vec<_> = snap
                    .bulk_parts
                    .iter()
                    .filter(|p| p.relation == rel.name)
                    .map(|p| (p.part_id.clone(), p.abs_path.clone(), p.added_rev))
                    .collect();
                let tombs: HashMap<_, _> = snap
                    .bulk_tombstones
                    .iter()
                    .filter(|t| t.relation == rel.name)
                    .map(|t| (t.unit_id.clone(), t.min_rev))
                    .collect();
                let (mut rows, _) = read_active_bulk_rows(&rel.schema, &parts, &tombs)?;

                // Apply overrides on stable subject keys and track unmatched overrides.
                let mut matched_keys: BTreeSet<String> = BTreeSet::new();
                if let Some(rel_ovs) = ov_by_rel.get(rel.name.as_str()) {
                    for row in &mut rows {
                        if let Ok(kv) = extract_row_key(row, &rel.key_cols) {
                            let kj = canonical_json(&kv)?;
                            if let Some(field_vals) = rel_ovs.get(kj.as_str()) {
                                matched_keys.insert(kj);
                                for (field, val) in field_vals {
                                    row.insert((*field).to_string(), val.clone());
                                }
                            }
                        }
                    }
                    for ov in snap.overrides.iter().filter(|o| o.target_relation == rel.name) {
                        if !matched_keys.contains(&ov.subject_key_json) {
                            let mut m = Map::new();
                            m.insert("target_relation".into(), Value::String(ov.target_relation.clone()));
                            m.insert("subject_key_json".into(), Value::String(ov.subject_key_json.clone()));
                            m.insert("field".into(), Value::String(ov.field.clone()));
                            m.insert("value_json".into(), Value::String(ov.value_json.clone()));
                            m.insert("unit_ref".into(), Value::String(ov.unit_ref.clone()));
                            unmatched_override_rows.push(m);
                        }
                    }
                }

                let batch = rows_to_plain_batch(&rel.schema, &rows)?;
                let rel_pq = format!("tables/{}.parquet", rel.name);
                write_parquet_atomic(&out_dir.join(&rel_pq), batch.schema(), &[batch])?;
                manifest_tables.insert(
                    rel.name.clone(),
                    serde_json::json!({
                        "path": rel_pq,
                        "kind": "bulk",
                        "key_cols": rel.key_cols,
                        "rows": rows.len(),
                    }),
                );
                exported_tables.push(rel.name.clone());
            }
            RelationKind::Mutable => {
                let mut rows = Vec::new();
                for mr in snap.mutable_rows.iter().filter(|r| r.relation == rel.name) {
                    let mut m: Map<String, Value> = serde_json::from_str(&mr.row_json)?;
                    m.insert("unit_ref".into(), Value::String(mr.unit_ref.clone()));
                    rows.push(m);
                }
                let mut cols = rel.schema.clone();
                if !cols.iter().any(|c| c.name == "unit_ref") {
                    cols.push(ColSpec {
                        name: "unit_ref".into(),
                        col_type: "VARCHAR".into(),
                        nullable: false,
                    });
                }
                let batch = rows_to_plain_batch(&cols, &rows)?;
                let rel_pq = format!("tables/{}.parquet", rel.name);
                write_parquet_atomic(&out_dir.join(&rel_pq), batch.schema(), &[batch])?;
                manifest_tables.insert(
                    rel.name.clone(),
                    serde_json::json!({
                        "path": rel_pq,
                        "kind": "mutable",
                        "key_cols": rel.key_cols,
                        "rows": rows.len(),
                    }),
                );
                exported_tables.push(rel.name.clone());
            }
            RelationKind::View => {
                if let Some(sql) = &rel.sql_def {
                    manifest_views.insert(rel.name.clone(), Value::String(sql.clone()));
                    exported_views.push(rel.name.clone());
                }
            }
        }
    }

    // Export unioned `citations.parquet` (active `_citations_bulk` + `mutable_citations`, mutable wins).
    let cite_cols = citations_bulk_schema();
    let cite_parts: Vec<_> = snap
        .bulk_parts
        .iter()
        .filter(|p| p.relation == CITATIONS_BULK_RELATION)
        .map(|p| (p.part_id.clone(), p.abs_path.clone(), p.added_rev))
        .collect();
    let cite_tombs: HashMap<_, _> = snap
        .bulk_tombstones
        .iter()
        .filter(|t| t.relation == CITATIONS_BULK_RELATION)
        .map(|t| (t.unit_id.clone(), t.min_rev))
        .collect();
    let (bulk_cite_rows, _) = read_active_bulk_rows(&cite_cols, &cite_parts, &cite_tombs)?;
    let mut cite_map: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    for r in bulk_cite_rows {
        if let Some(cref) = r.get("citation_ref").and_then(|v| v.as_str()) {
            cite_map.insert(cref.to_string(), r);
        }
    }
    for mc in &snap.mutable_citations {
        let mut m = Map::new();
        m.insert("citation_ref".into(), Value::String(mc.citation_ref.clone()));
        m.insert("unit_ref".into(), Value::String(mc.unit_ref.clone()));
        m.insert("kind".into(), Value::String(mc.kind.clone()));
        m.insert("version".into(), Value::Number(mc.version.into()));
        m.insert("payload_json".into(), Value::String(mc.payload_json.clone()));
        m.insert(
            "quote".into(),
            mc.quote.clone().map(Value::String).unwrap_or(Value::Null),
        );
        m.insert(
            "label".into(),
            mc.label.clone().map(Value::String).unwrap_or(Value::Null),
        );
        cite_map.insert(mc.citation_ref.clone(), m);
    }
    let cite_rows: Vec<_> = cite_map.into_values().collect();
    let cite_batch = rows_to_plain_batch(&cite_cols, &cite_rows)?;
    write_parquet_atomic(&out_dir.join("tables/citations.parquet"), cite_batch.schema(), &[cite_batch])?;
    manifest_tables.insert(
        "citations".into(),
        serde_json::json!({
            "path": "tables/citations.parquet",
            "kind": "citations",
            "rows": cite_rows.len(),
        }),
    );
    exported_tables.push("citations".into());

    // Export `unmatched_overrides.parquet`.
    let unmatched_cols = vec![
        ColSpec { name: "target_relation".into(), col_type: "VARCHAR".into(), nullable: false },
        ColSpec { name: "subject_key_json".into(), col_type: "VARCHAR".into(), nullable: false },
        ColSpec { name: "field".into(), col_type: "VARCHAR".into(), nullable: false },
        ColSpec { name: "value_json".into(), col_type: "VARCHAR".into(), nullable: false },
        ColSpec { name: "unit_ref".into(), col_type: "VARCHAR".into(), nullable: false },
    ];
    let u_batch = rows_to_plain_batch(&unmatched_cols, &unmatched_override_rows)?;
    write_parquet_atomic(
        &out_dir.join("tables/unmatched_overrides.parquet"),
        u_batch.schema(),
        &[u_batch],
    )?;
    manifest_tables.insert(
        "unmatched_overrides".into(),
        serde_json::json!({
            "path": "tables/unmatched_overrides.parquet",
            "kind": "system",
            "rows": unmatched_override_rows.len(),
        }),
    );

    // Copy active file blobs and retained source blobs (surviving accept_changes) if requested.
    let mut blobs_copied = 0usize;
    if req.include_blobs {
        let mut shas: BTreeSet<&str> = BTreeSet::new();
        for f in &snap.files {
            shas.insert(f.sha256.as_str());
        }
        for sha in &snap.retained_blob_shas {
            shas.insert(sha.as_str());
        }
        for sha in shas {
            let src = blob_abs_path(bucket_dir, sha)?;
            if src.exists() {
                let rel = blob_rel_path(sha)?;
                let dst = out_dir.join(&rel);
                if let Some(p) = dst.parent() {
                    fs::create_dir_all(p)?;
                }
                fs::copy(&src, &dst)?;
                blobs_copied += 1;
            }
        }
    }

    let manifest = serde_json::json!({
        "format": "laceleaf-edition@core-v1",
        "edition_id": req.edition_id.clone().unwrap_or_else(|| format!("rev-{}", snap.head_rev)),
        "rev": snap.head_rev,
        "tables": manifest_tables,
        "views": manifest_views,
    });
    let manifest_path = out_dir.join("manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;

    Ok(PublishEditionResult {
        out_dir: out_dir.to_string_lossy().into_owned(),
        rev: snap.head_rev,
        tables: exported_tables,
        views: exported_views,
        blobs_copied,
        manifest_path: manifest_path.to_string_lossy().into_owned(),
    })
}
