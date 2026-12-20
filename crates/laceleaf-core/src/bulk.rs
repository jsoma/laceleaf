use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use arrow::array::{
    Array, ArrayRef, BinaryBuilder, BooleanArray, BooleanBuilder, Float32Array, Float32Builder,
    Float64Array, Float64Builder, Int64Array, Int64Builder, ListArray, ListBuilder, StringArray,
    StringBuilder, StructArray, TimestampMicrosecondBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::reader::StreamReader;
use arrow::record_batch::RecordBatch;
use arrow_select::filter::filter_record_batch;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{CoreError, CoreResult};
use crate::identity::canonical_json;
use crate::lock::GcLock;
use crate::mutable::{
    CitationInput, ExpectedUnitRefPair, KeyConflict, OverrideInput, WriteOverridesRequest,
    commit_prepared_overrides_in_tx, normalize_citation_input, prepare_overrides_in_tx,
};
use crate::schema::{
    CITATIONS_BULK_RELATION, ColSpec, RelationKind, build_arrow_schema, bump_head_rev,
    citations_bulk_schema, current_head_rev, line_fields, now_iso, point_fields,
    validate_relation_name,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DefineRelationRequest {
    pub name: String,
    pub kind: RelationKind,
    #[serde(default)]
    pub key_cols: Vec<String>,
    #[serde(default)]
    pub schema: Vec<ColSpec>,
    #[serde(default)]
    pub sql_def: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BulkLedgerEntry {
    pub layer: String,
    pub unit_id: String,
    pub produced_input_hash: String,
    pub tool_version: String,
    pub settings_hash: String,
    #[serde(default = "default_ok_status")]
    pub status: String,
    #[serde(default)]
    pub source_sha256s: Vec<String>,
}

fn default_ok_status() -> String {
    "ok".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BulkCitationRow {
    pub unit_id: String,
    #[serde(flatten)]
    pub citation: CitationInput,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitBulkRequest {
    pub relation: String,
    /// Rows to append/commit (ignored when Arrow IPC bytes are supplied via `in_bytes`).
    #[serde(default)]
    pub rows: Vec<Map<String, Value>>,
    #[serde(default)]
    pub default_unit_id: Option<String>,
    /// Explicit unit IDs replaced by this commit (required so zero-row reruns still tombstone old rows).
    #[serde(default)]
    pub replaced_unit_ids: Vec<String>,
    #[serde(default)]
    pub replace_all: bool,
    /// Optional bulk citations emitted by this commit (stored in `_citations_bulk` scoped by `[relation, unit_id]`).
    #[serde(default)]
    pub citations: Vec<BulkCitationRow>,
    /// Optional unit ledger entries committed in the same SQLite transaction.
    #[serde(default)]
    pub ledger_entries: Vec<BulkLedgerEntry>,
    /// Optional overrides applied atomically inside the same SQLite transaction.
    #[serde(default)]
    pub overrides: Vec<OverrideInput>,
    #[serde(default)]
    pub expected_unit_refs: Vec<ExpectedUnitRefPair>,
    #[serde(default)]
    pub overwrite_overrides: bool,
    #[serde(default)]
    pub reviewer: Option<String>,
    /// Set `false` to skip automatic compaction even when `stale_rows > live_rows`.
    #[serde(default = "default_true")]
    pub auto_compact: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitBulkResult {
    pub rev: i64,
    pub part_id: Option<String>,
    pub row_count: usize,
    pub citation_part_id: Option<String>,
    pub citation_count: usize,
    pub overrides_applied: usize,
    pub conflicts: Vec<KeyConflict>,
    pub auto_compacted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactBulkResult {
    pub relation: String,
    pub compacted: bool,
    pub raced: bool,
    pub part_id: Option<String>,
    pub live_rows: usize,
    pub retired_parts: usize,
    pub rev: i64,
}

fn lock_conn(conn: &Mutex<Connection>) -> CoreResult<std::sync::MutexGuard<'_, Connection>> {
    conn.lock()
        .map_err(|_| CoreError::Internal("sqlite connection mutex poisoned".into()))
}

/// Scope a `_citations_bulk` unit_id by producing relation as canonical JSON `[producer_relation, unit_id]`.
pub fn scoped_citation_unit_id(producer_relation: &str, unit_id: &str) -> CoreResult<String> {
    canonical_json(&Value::Array(vec![
        Value::String(producer_relation.to_string()),
        Value::String(unit_id.to_string()),
    ]))
}

pub fn define_relation(conn: &mut Connection, req: &DefineRelationRequest) -> CoreResult<i64> {
    validate_relation_name(&req.name)?;
    if req.kind == RelationKind::View
        && req
            .sql_def
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
    {
        return Err(CoreError::InvalidArgument(format!(
            "view relation {:?} requires non-empty sql_def",
            req.name
        )));
    }
    if req.kind != RelationKind::View {
        let _ = build_arrow_schema(&req.schema, false)?;
    }
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let rev = bump_head_rev(&tx)?;
    let key_cols_json = serde_json::to_string(&req.key_cols)?;
    let schema_json = serde_json::to_string(&req.schema)?;
    tx.execute(
        "INSERT INTO relations (name, kind, key_cols_json, schema_json, sql_def, live_rows, stale_rows, updated_rev)
         VALUES (?1, ?2, ?3, ?4, ?5, 0, 0, ?6)
         ON CONFLICT(name) DO UPDATE SET
           kind = excluded.kind,
           key_cols_json = excluded.key_cols_json,
           schema_json = excluded.schema_json,
           sql_def = excluded.sql_def,
           updated_rev = excluded.updated_rev",
        rusqlite::params![
            &req.name,
            req.kind.as_str(),
            &key_cols_json,
            &schema_json,
            &req.sql_def,
            rev
        ],
    )?;
    tx.commit()?;
    Ok(rev)
}

fn parse_timestamp_us(val: &Value, col_name: &str) -> CoreResult<i64> {
    match val {
        Value::Number(n) if n.is_i64() => Ok(n.as_i64().unwrap()),
        Value::String(s) => chrono::DateTime::parse_from_rfc3339(s)
            .map(|dt| dt.timestamp_micros())
            .map_err(|e| {
                CoreError::InvalidArgument(format!(
                    "column {col_name:?} invalid RFC3339 timestamp {s:?}: {e}"
                ))
            }),
        other => Err(CoreError::InvalidArgument(format!(
            "column {col_name:?} expects TIMESTAMP (RFC3339 string or int64 micros), got {other}"
        ))),
    }
}

fn json_rows_to_batch(
    cols: &[ColSpec],
    rows: &[Map<String, Value>],
    part_id: &str,
    unit_ids: &[String],
) -> CoreResult<RecordBatch> {
    let schema = build_arrow_schema(cols, true)?;
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(cols.len() + 2);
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
                            )));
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
                            )));
                        }
                    }
                }
                Arc::new(b.finish())
            }
            DataType::Float32 => {
                let mut b = Float32Builder::new();
                for r in rows {
                    match r.get(&col.name) {
                        None | Some(Value::Null) => b.append_null(),
                        Some(Value::Number(n)) if n.as_f64().is_some() => {
                            b.append_value(n.as_f64().unwrap() as f32)
                        }
                        Some(other) => {
                            return Err(CoreError::InvalidArgument(format!(
                                "column {:?} expects FLOAT32, got {other}",
                                col.name
                            )));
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
                            )));
                        }
                    }
                }
                Arc::new(b.finish())
            }
            DataType::Binary => {
                let mut b = BinaryBuilder::new();
                for r in rows {
                    match r.get(&col.name) {
                        None | Some(Value::Null) => b.append_null(),
                        Some(Value::String(s)) => {
                            let raw = hex::decode(s).map_err(|e| {
                                CoreError::InvalidArgument(format!(
                                    "column {:?} BINARY expects hex string: {e}",
                                    col.name
                                ))
                            })?;
                            b.append_value(raw);
                        }
                        Some(other) => {
                            return Err(CoreError::InvalidArgument(format!(
                                "column {:?} expects BINARY hex string, got {other}",
                                col.name
                            )));
                        }
                    }
                }
                Arc::new(b.finish())
            }
            DataType::Timestamp(_, _) => {
                let mut b = TimestampMicrosecondBuilder::new().with_timezone("UTC");
                for r in rows {
                    match r.get(&col.name) {
                        None | Some(Value::Null) => b.append_null(),
                        Some(v) => b.append_value(parse_timestamp_us(v, &col.name)?),
                    }
                }
                Arc::new(b.finish())
            }
            DataType::Struct(_) => {
                let mut lat_b = Float64Builder::new();
                let mut lon_b = Float64Builder::new();
                let mut nulls = Vec::with_capacity(rows.len());
                for r in rows {
                    match r.get(&col.name) {
                        None | Some(Value::Null) => {
                            lat_b.append_value(0.0);
                            lon_b.append_value(0.0);
                            nulls.push(false);
                        }
                        Some(Value::Object(m)) => {
                            let lat = m.get("lat").and_then(|v| v.as_f64()).ok_or_else(|| {
                                CoreError::InvalidArgument(format!(
                                    "column {:?} POINT missing numeric lat",
                                    col.name
                                ))
                            })?;
                            let lon = m.get("lon").and_then(|v| v.as_f64()).ok_or_else(|| {
                                CoreError::InvalidArgument(format!(
                                    "column {:?} POINT missing numeric lon",
                                    col.name
                                ))
                            })?;
                            lat_b.append_value(lat);
                            lon_b.append_value(lon);
                            nulls.push(true);
                        }
                        Some(other) => {
                            return Err(CoreError::InvalidArgument(format!(
                                "column {:?} expects POINT object, got {other}",
                                col.name
                            )));
                        }
                    }
                }
                let sa = StructArray::try_new(
                    point_fields(),
                    vec![Arc::new(lat_b.finish()), Arc::new(lon_b.finish())],
                    Some(arrow::buffer::NullBuffer::from(nulls)),
                )?;
                Arc::new(sa)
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
                                )));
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
                                            )));
                                        }
                                    }
                                }
                                b.append(true);
                            }
                            Some(other) => {
                                return Err(CoreError::InvalidArgument(format!(
                                    "column {:?} expects DOUBLE[], got {other}",
                                    col.name
                                )));
                            }
                        }
                    }
                    Arc::new(b.finish())
                }
                DataType::Float32 => {
                    let mut b = ListBuilder::new(Float32Builder::new());
                    for r in rows {
                        match r.get(&col.name) {
                            None | Some(Value::Null) => b.append(false),
                            Some(Value::Array(items)) => {
                                for it in items {
                                    match it {
                                        Value::Null => b.values().append_null(),
                                        Value::Number(n) if n.as_f64().is_some() => {
                                            b.values().append_value(n.as_f64().unwrap() as f32)
                                        }
                                        other => {
                                            return Err(CoreError::InvalidArgument(format!(
                                                "column {:?} expects FLOAT32[], got {other}",
                                                col.name
                                            )));
                                        }
                                    }
                                }
                                b.append(true);
                            }
                            Some(other) => {
                                return Err(CoreError::InvalidArgument(format!(
                                    "column {:?} expects FLOAT32[], got {other}",
                                    col.name
                                )));
                            }
                        }
                    }
                    Arc::new(b.finish())
                }
                DataType::Struct(_) => {
                    // LINES: LIST<STRUCT(text VARCHAR, x0 DOUBLE, y0 DOUBLE, x1 DOUBLE, y1 DOUBLE)>
                    let mut offsets: Vec<i32> = Vec::with_capacity(rows.len() + 1);
                    offsets.push(0);
                    let mut list_nulls = Vec::with_capacity(rows.len());
                    let mut text_b = StringBuilder::new();
                    let mut x0_b = Float64Builder::new();
                    let mut y0_b = Float64Builder::new();
                    let mut x1_b = Float64Builder::new();
                    let mut y1_b = Float64Builder::new();
                    let mut item_nulls = Vec::new();
                    let mut count: i32 = 0;

                    for r in rows {
                        match r.get(&col.name) {
                            None | Some(Value::Null) => {
                                list_nulls.push(false);
                                offsets.push(count);
                            }
                            Some(Value::Array(items)) => {
                                list_nulls.push(true);
                                for it in items {
                                    match it {
                                        Value::Null => {
                                            text_b.append_value("");
                                            x0_b.append_value(0.0);
                                            y0_b.append_value(0.0);
                                            x1_b.append_value(0.0);
                                            y1_b.append_value(0.0);
                                            item_nulls.push(false);
                                            count += 1;
                                        }
                                        Value::Object(m) => {
                                            let txt = m
                                                .get("text")
                                                .and_then(|v| v.as_str())
                                                .ok_or_else(|| {
                                                    CoreError::InvalidArgument(format!(
                                                        "column {:?} LINES item missing string text",
                                                        col.name
                                                    ))
                                                })?;
                                            let get_f = |k: &str| -> CoreResult<f64> {
                                                m.get(k).and_then(|v| v.as_f64()).ok_or_else(|| {
                                                    CoreError::InvalidArgument(format!(
                                                        "column {:?} LINES item missing numeric {k}",
                                                        col.name
                                                    ))
                                                })
                                            };
                                            text_b.append_value(txt);
                                            x0_b.append_value(get_f("x0")?);
                                            y0_b.append_value(get_f("y0")?);
                                            x1_b.append_value(get_f("x1")?);
                                            y1_b.append_value(get_f("y1")?);
                                            item_nulls.push(true);
                                            count += 1;
                                        }
                                        other => {
                                            return Err(CoreError::InvalidArgument(format!(
                                                "column {:?} LINES item expects object, got {other}",
                                                col.name
                                            )));
                                        }
                                    }
                                }
                                offsets.push(count);
                            }
                            Some(other) => {
                                return Err(CoreError::InvalidArgument(format!(
                                    "column {:?} expects LINES array, got {other}",
                                    col.name
                                )));
                            }
                        }
                    }

                    let item_struct = StructArray::try_new(
                        line_fields(),
                        vec![
                            Arc::new(text_b.finish()),
                            Arc::new(x0_b.finish()),
                            Arc::new(y0_b.finish()),
                            Arc::new(x1_b.finish()),
                            Arc::new(y1_b.finish()),
                        ],
                        Some(arrow::buffer::NullBuffer::from(item_nulls)),
                    )?;
                    let list_arr = ListArray::try_new(
                        Arc::new(Field::new("item", DataType::Struct(line_fields()), true)),
                        arrow::buffer::OffsetBuffer::new(offsets.into()),
                        Arc::new(item_struct),
                        Some(arrow::buffer::NullBuffer::from(list_nulls)),
                    )?;
                    Arc::new(list_arr)
                }
                other => {
                    return Err(CoreError::InvalidArgument(format!(
                        "unsupported list element type: {other}"
                    )));
                }
            },
            other => {
                return Err(CoreError::InvalidArgument(format!(
                    "unsupported arrow type: {other}"
                )));
            }
        };
        arrays.push(arr);
    }

    let part_arr = Arc::new(StringArray::from(vec![part_id; rows.len()]));
    let unit_arr = Arc::new(StringArray::from(
        unit_ids.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
    ));
    arrays.push(part_arr);
    arrays.push(unit_arr);

    Ok(RecordBatch::try_new(schema, arrays)?)
}

pub fn write_parquet_atomic(
    path: &Path,
    schema: Arc<Schema>,
    batches: &[RecordBatch],
) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("part"),
        uuid::Uuid::new_v4()
    );
    let tmp_path = path.with_file_name(tmp_name);
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    {
        let file = File::create(&tmp_path)?;
        let mut writer = ArrowWriter::try_new(file, schema, Some(props))?;
        for batch in batches {
            writer.write(batch)?;
        }
        let file = writer.into_inner()?;
        file.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

pub(crate) struct StagedPart {
    pub part_id: String,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub row_count: usize,
    pub per_unit_counts: BTreeMap<String, i64>,
}

fn stage_json_part(
    bucket_dir: &Path,
    relation: &str,
    cols: &[ColSpec],
    rows: &[Map<String, Value>],
    unit_ids: &[String],
) -> CoreResult<StagedPart> {
    let part_id = uuid::Uuid::new_v4().simple().to_string();
    let rel_path = format!("tables/{relation}/{part_id}.parquet");
    let abs_path = bucket_dir.join(&rel_path);
    let batch = json_rows_to_batch(cols, rows, &part_id, unit_ids)?;
    write_parquet_atomic(&abs_path, batch.schema(), &[batch])?;
    let mut per_unit_counts = BTreeMap::new();
    for uid in unit_ids {
        *per_unit_counts.entry(uid.clone()).or_insert(0) += 1;
    }
    Ok(StagedPart {
        part_id,
        rel_path,
        abs_path,
        row_count: rows.len(),
        per_unit_counts,
    })
}

/// Stream an Arrow IPC stream directly into a staged Parquet part outside SQLite locks,
/// injecting `_ll_part_id` (and `_ll_unit_id` from `default_unit_id` if absent) with zero JSON.
fn stage_arrow_ipc_part(
    bucket_dir: &Path,
    relation: &str,
    cols: &[ColSpec],
    ipc_bytes: &[u8],
    default_unit_id: Option<&str>,
) -> CoreResult<Option<StagedPart>> {
    let expected_schema = build_arrow_schema(cols, true)?;
    let reader = StreamReader::try_new(Cursor::new(ipc_bytes), None)?;
    let in_schema = reader.schema();

    // Validate all declared user columns exist with matching data types.
    let mut user_indices = Vec::with_capacity(cols.len());
    for col in cols {
        let idx = in_schema.index_of(&col.name).map_err(|_| {
            CoreError::InvalidArgument(format!(
                "Arrow IPC input missing declared column {:?} for relation {relation:?}",
                col.name
            ))
        })?;
        let exp_dt = expected_schema.field_with_name(&col.name)?.data_type();
        let got_dt = in_schema.field(idx).data_type();
        if got_dt != exp_dt {
            return Err(CoreError::InvalidArgument(format!(
                "Arrow IPC column {:?} type mismatch: expected {exp_dt:?}, got {got_dt:?}",
                col.name
            )));
        }
        user_indices.push(idx);
    }
    let in_uid_idx = in_schema.index_of("_ll_unit_id").ok();

    let part_id = uuid::Uuid::new_v4().simple().to_string();
    let rel_path = format!("tables/{relation}/{part_id}.parquet");
    let abs_path = bucket_dir.join(&rel_path);
    if let Some(parent) = abs_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = abs_path.with_file_name(format!(".{part_id}.{}.tmp", uuid::Uuid::new_v4()));
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();

    let mut total_rows = 0usize;
    let mut per_unit_counts: BTreeMap<String, i64> = BTreeMap::new();
    let fallback_uid = default_unit_id.unwrap_or("__default__");

    let write_res: CoreResult<()> = (|| {
        let file = File::create(&tmp_path)?;
        let mut writer = ArrowWriter::try_new(file, expected_schema.clone(), Some(props))?;
        for batch_res in reader {
            let batch = batch_res?;
            let n = batch.num_rows();
            if n == 0 {
                continue;
            }
            let mut cols_out: Vec<ArrayRef> = Vec::with_capacity(cols.len() + 2);
            for &idx in &user_indices {
                cols_out.push(batch.column(idx).clone());
            }
            cols_out.push(Arc::new(StringArray::from(vec![part_id.as_str(); n])));
            let uid_arr: ArrayRef = match in_uid_idx {
                Some(u_idx) => {
                    let s_arr = batch
                        .column(u_idx)
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .ok_or_else(|| {
                            CoreError::InvalidArgument(
                                "Arrow IPC _ll_unit_id column must be Utf8".into(),
                            )
                        })?;
                    for i in 0..n {
                        if s_arr.is_null(i) {
                            return Err(CoreError::InvalidArgument(
                                "Arrow IPC _ll_unit_id column cannot contain NULL".into(),
                            ));
                        }
                        *per_unit_counts
                            .entry(s_arr.value(i).to_string())
                            .or_insert(0) += 1;
                    }
                    batch.column(u_idx).clone()
                }
                None => {
                    *per_unit_counts.entry(fallback_uid.to_string()).or_insert(0) += n as i64;
                    Arc::new(StringArray::from(vec![fallback_uid; n]))
                }
            };
            cols_out.push(uid_arr);
            let out_batch = RecordBatch::try_new(expected_schema.clone(), cols_out)?;
            writer.write(&out_batch)?;
            total_rows += n;
        }
        let file = writer.into_inner()?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if total_rows == 0 {
        let _ = fs::remove_file(&tmp_path);
        return Ok(None);
    }
    fs::rename(&tmp_path, &abs_path)?;
    Ok(Some(StagedPart {
        part_id,
        rel_path,
        abs_path,
        row_count: total_rows,
        per_unit_counts,
    }))
}

fn load_bulk_schema(conn: &Connection, relation: &str) -> CoreResult<Vec<ColSpec>> {
    let row: Option<(String, String)> = conn
        .query_row(
            "SELECT kind, schema_json FROM relations WHERE name = ?1",
            [relation],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    let (kind_s, schema_json) =
        row.ok_or_else(|| CoreError::NotFound(format!("relation {relation:?} not found")))?;
    if RelationKind::parse(&kind_s)? != RelationKind::Bulk {
        return Err(CoreError::InvalidArgument(format!(
            "relation {relation:?} is not a bulk relation"
        )));
    }
    Ok(serde_json::from_str(&schema_json)?)
}

fn update_bulk_catalog_in_tx(
    tx: &rusqlite::Transaction<'_>,
    relation: &str,
    staged: Option<&StagedPart>,
    replaced_unit_ids: &[String],
    replace_all: bool,
    rev: i64,
) -> CoreResult<(i64, i64)> {
    let (mut live_rows, mut stale_rows): (i64, i64) = tx.query_row(
        "SELECT live_rows, stale_rows FROM relations WHERE name = ?1",
        [relation],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;

    if replace_all {
        let mut stmt = tx.prepare(
            "SELECT rel_path FROM bulk_parts WHERE relation = ?1 AND retired_rev IS NULL",
        )?;
        let old_paths: Vec<String> = stmt
            .query_map([relation], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);
        tx.execute(
            "UPDATE bulk_parts SET retired_rev = ?2 WHERE relation = ?1 AND retired_rev IS NULL",
            rusqlite::params![relation, rev],
        )?;
        for p in old_paths {
            tx.execute(
                "INSERT OR IGNORE INTO pending_reclaim (rel_path, retired_rev) VALUES (?1, ?2)",
                rusqlite::params![p, rev],
            )?;
        }
        tx.execute(
            "DELETE FROM bulk_tombstones WHERE relation = ?1",
            [relation],
        )?;
        tx.execute(
            "DELETE FROM bulk_unit_counts WHERE relation = ?1",
            [relation],
        )?;
        live_rows = 0;
        stale_rows = 0;
    } else {
        for uid in replaced_unit_ids {
            tx.execute(
                "INSERT INTO bulk_tombstones (relation, unit_id, min_rev) VALUES (?1, ?2, ?3)
                 ON CONFLICT(relation, unit_id) DO UPDATE SET min_rev = excluded.min_rev",
                rusqlite::params![relation, uid, rev],
            )?;
            let prev_count: Option<i64> = tx
                .query_row(
                    "SELECT row_count FROM bulk_unit_counts WHERE relation = ?1 AND unit_id = ?2",
                    rusqlite::params![relation, uid],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(prev) = prev_count {
                live_rows = (live_rows - prev).max(0);
                stale_rows += prev;
                tx.execute(
                    "DELETE FROM bulk_unit_counts WHERE relation = ?1 AND unit_id = ?2",
                    rusqlite::params![relation, uid],
                )?;
            }
        }
    }

    if let Some(part) = staged {
        tx.execute(
            "INSERT INTO bulk_parts (relation, part_id, rel_path, row_count, added_rev, retired_rev)
             VALUES (?1, ?2, ?3, ?4, ?5, NULL)",
            rusqlite::params![
                relation,
                &part.part_id,
                &part.rel_path,
                part.row_count as i64,
                rev
            ],
        )?;
        for (uid, cnt) in &part.per_unit_counts {
            let existing: i64 = tx
                .query_row(
                    "SELECT row_count FROM bulk_unit_counts WHERE relation = ?1 AND unit_id = ?2",
                    rusqlite::params![relation, uid],
                    |r| r.get(0),
                )
                .optional()?
                .unwrap_or(0);
            let new_cnt = existing + *cnt;
            tx.execute(
                "INSERT INTO bulk_unit_counts (relation, unit_id, row_count) VALUES (?1, ?2, ?3)
                 ON CONFLICT(relation, unit_id) DO UPDATE SET row_count = excluded.row_count",
                rusqlite::params![relation, uid, new_cnt],
            )?;
            live_rows += *cnt;
        }
    }

    tx.execute(
        "UPDATE relations SET live_rows = ?2, stale_rows = ?3, updated_rev = ?4 WHERE name = ?1",
        rusqlite::params![relation, live_rows, stale_rows, rev],
    )?;
    Ok((live_rows, stale_rows))
}

pub fn commit_bulk_parquet(
    conn_mutex: &Mutex<Connection>,
    bucket_dir: &Path,
    gc_lock: &GcLock,
    req: &CommitBulkRequest,
    ipc_bytes: Option<&[u8]>,
) -> CoreResult<CommitBulkResult> {
    // 1. Read bulk schema under a short lock, then release mutex before any Parquet I/O.
    let cols = {
        let conn = lock_conn(conn_mutex)?;
        load_bulk_schema(&conn, &req.relation)?
    };

    // 2. Stage bulk rows Parquet file OUTSIDE both `conn_mutex` and SQLite writer lock.
    let staged_main = if let Some(bytes) = ipc_bytes.filter(|b| !b.is_empty()) {
        stage_arrow_ipc_part(
            bucket_dir,
            &req.relation,
            &cols,
            bytes,
            req.default_unit_id.as_deref(),
        )?
    } else if !req.rows.is_empty() {
        let mut unit_ids = Vec::with_capacity(req.rows.len());
        for r in &req.rows {
            let uid = r
                .get("_ll_unit_id")
                .and_then(|v| v.as_str())
                .map(String::from)
                .or_else(|| req.default_unit_id.clone())
                .unwrap_or_else(|| "__default__".to_string());
            unit_ids.push(uid);
        }
        Some(stage_json_part(
            bucket_dir,
            &req.relation,
            &cols,
            &req.rows,
            &unit_ids,
        )?)
    } else {
        None
    };

    // 3. Stage optional bulk citations Parquet file OUTSIDE `conn_mutex` and SQLite lock.
    let staged_cites = if !req.citations.is_empty() {
        let cite_cols = citations_bulk_schema();
        let mut cite_rows = Vec::with_capacity(req.citations.len());
        let mut cite_uids = Vec::with_capacity(req.citations.len());
        for bc in &req.citations {
            let (cref, kind, version, payload_json) = normalize_citation_input(&bc.citation)?;
            let mut m = Map::new();
            m.insert("citation_ref".into(), Value::String(cref));
            m.insert(
                "unit_ref".into(),
                Value::String(bc.citation.unit_ref.clone()),
            );
            m.insert("kind".into(), Value::String(kind));
            m.insert("version".into(), Value::Number(version.into()));
            m.insert("payload_json".into(), Value::String(payload_json));
            m.insert(
                "quote".into(),
                bc.citation
                    .quote
                    .clone()
                    .map(Value::String)
                    .unwrap_or(Value::Null),
            );
            m.insert(
                "label".into(),
                bc.citation
                    .label
                    .clone()
                    .map(Value::String)
                    .unwrap_or(Value::Null),
            );
            cite_rows.push(m);
            cite_uids.push(scoped_citation_unit_id(&req.relation, &bc.unit_id)?);
        }
        Some(stage_json_part(
            bucket_dir,
            CITATIONS_BULK_RELATION,
            &cite_cols,
            &cite_rows,
            &cite_uids,
        )?)
    } else {
        None
    };

    let cleanup_staged = || {
        if let Some(p) = &staged_main {
            let _ = fs::remove_file(&p.abs_path);
        }
        if let Some(p) = &staged_cites {
            let _ = fs::remove_file(&p.abs_path);
        }
    };

    // 4. Commit atomically inside ONE short SQLite BEGIN IMMEDIATE transaction.
    let (rev, main_live, main_stale, cite_counts, overrides_applied) = {
        let mut conn = match lock_conn(conn_mutex) {
            Ok(c) => c,
            Err(e) => {
                cleanup_staged();
                return Err(e);
            }
        };
        let tx = match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
            Ok(tx) => tx,
            Err(e) => {
                cleanup_staged();
                return Err(e.into());
            }
        };

        // Pre-check optional overrides BEFORE bumping head_rev so conflicts return true committed rev.
        let prepared_overrides = if !req.overrides.is_empty() {
            let ov_req = WriteOverridesRequest {
                overrides: req.overrides.clone(),
                expected_unit_refs: req.expected_unit_refs.clone(),
                overwrite: req.overwrite_overrides,
                reviewer: req.reviewer.clone(),
            };
            match prepare_overrides_in_tx(&tx, &ov_req) {
                Ok((prep, conflicts)) => {
                    if !conflicts.is_empty() {
                        let cur_rev = current_head_rev(&tx)?;
                        drop(tx);
                        cleanup_staged();
                        return Ok(CommitBulkResult {
                            rev: cur_rev,
                            part_id: None,
                            row_count: 0,
                            citation_part_id: None,
                            citation_count: 0,
                            overrides_applied: 0,
                            conflicts,
                            auto_compacted: false,
                        });
                    }
                    prep
                }
                Err(e) => {
                    drop(tx);
                    cleanup_staged();
                    return Err(e);
                }
            }
        } else {
            Vec::new()
        };

        let rev = match bump_head_rev(&tx) {
            Ok(r) => r,
            Err(e) => {
                drop(tx);
                cleanup_staged();
                return Err(e);
            }
        };

        let overrides_applied = if !prepared_overrides.is_empty() {
            match commit_prepared_overrides_in_tx(&tx, prepared_overrides, rev) {
                Ok(ov_res) => ov_res.applied + ov_res.deleted,
                Err(e) => {
                    drop(tx);
                    cleanup_staged();
                    return Err(e);
                }
            }
        } else {
            0
        };

        let (main_live, main_stale) = match update_bulk_catalog_in_tx(
            &tx,
            &req.relation,
            staged_main.as_ref(),
            &req.replaced_unit_ids,
            req.replace_all,
            rev,
        ) {
            Ok(counts) => counts,
            Err(e) => {
                drop(tx);
                cleanup_staged();
                return Err(e);
            }
        };

        // Apply producer-scoped tombstones to `_citations_bulk` for every replaced unit_id
        // (and all prior producer units on `replace_all: true`) while preserving other producers.
        let mut scoped_set = BTreeSet::new();
        for uid in &req.replaced_unit_ids {
            scoped_set.insert(scoped_citation_unit_id(&req.relation, uid)?);
        }
        if req.replace_all {
            let mut stmt =
                tx.prepare("SELECT unit_id FROM bulk_unit_counts WHERE relation = ?1")?;
            let prior_cite_uids: Vec<String> = stmt
                .query_map([CITATIONS_BULK_RELATION], |r| r.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);
            for scoped_uid in prior_cite_uids {
                if let Ok(Value::Array(parts)) = serde_json::from_str::<Value>(&scoped_uid) {
                    if parts.first().and_then(|v| v.as_str()) == Some(req.relation.as_str()) {
                        scoped_set.insert(scoped_uid);
                    }
                }
            }
        }
        let scoped_replaced: Vec<String> = scoped_set.into_iter().collect();

        let cite_counts = if staged_cites.is_some() || !scoped_replaced.is_empty() {
            match update_bulk_catalog_in_tx(
                &tx,
                CITATIONS_BULK_RELATION,
                staged_cites.as_ref(),
                &scoped_replaced,
                false,
                rev,
            ) {
                Ok(c) => Some(c),
                Err(e) => {
                    drop(tx);
                    cleanup_staged();
                    return Err(e);
                }
            }
        } else {
            None
        };

        let now = now_iso();
        for le in &req.ledger_entries {
            tx.execute(
                "INSERT INTO unit_ledger (layer, unit_id, produced_input_hash, accepted_input_hash, tool_version, settings_hash, status, output_rev, updated_at)
                 VALUES (?1, ?2, ?3, NULL, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(layer, unit_id) DO UPDATE SET
                   produced_input_hash = excluded.produced_input_hash,
                   accepted_input_hash = NULL,
                   tool_version = excluded.tool_version,
                   settings_hash = excluded.settings_hash,
                   status = excluded.status,
                   output_rev = excluded.output_rev,
                   updated_at = excluded.updated_at",
                rusqlite::params![
                    &le.layer,
                    &le.unit_id,
                    &le.produced_input_hash,
                    &le.tool_version,
                    &le.settings_hash,
                    &le.status,
                    rev,
                    &now
                ],
            )?;
            tx.execute(
                "DELETE FROM retained_blobs WHERE layer = ?1 AND unit_id = ?2",
                rusqlite::params![&le.layer, &le.unit_id],
            )?;
            for sha in &le.source_sha256s {
                tx.execute(
                    "INSERT OR IGNORE INTO retained_blobs (sha256, layer, unit_id) VALUES (?1, ?2, ?3)",
                    rusqlite::params![sha, &le.layer, &le.unit_id],
                )?;
            }
        }

        tx.commit()?;
        (rev, main_live, main_stale, cite_counts, overrides_applied)
    };

    // 5. Automatic compaction trigger when stale_rows > live_rows (runs outside conn_mutex).
    let mut auto_compacted = false;
    if req.auto_compact && main_stale > main_live {
        let c = compact_bulk(conn_mutex, bucket_dir, gc_lock, &req.relation)?;
        auto_compacted = c.compacted;
    }
    if req.auto_compact {
        if let Some((clive, cstale)) = cite_counts {
            if cstale > clive {
                let _ = compact_bulk(conn_mutex, bucket_dir, gc_lock, CITATIONS_BULK_RELATION)?;
            }
        }
    }

    Ok(CommitBulkResult {
        rev,
        part_id: staged_main.as_ref().map(|p| p.part_id.clone()),
        row_count: staged_main.as_ref().map(|p| p.row_count).unwrap_or(0),
        citation_part_id: staged_cites.as_ref().map(|p| p.part_id.clone()),
        citation_count: staged_cites.as_ref().map(|p| p.row_count).unwrap_or(0),
        overrides_applied,
        conflicts: Vec::new(),
        auto_compacted,
    })
}

/// Read all active (non-tombstoned) rows from a bulk relation's Parquet parts as JSON rows + `_ll_unit_id`.
/// Retained for legacy `publish.rs` until `QueryEngine::export` replaces it.
pub fn read_active_bulk_rows(
    cols: &[ColSpec],
    parts: &[(String, PathBuf, i64)],
    tombstones: &HashMap<String, i64>,
) -> CoreResult<(Vec<Map<String, Value>>, Vec<String>)> {
    let mut out_rows = Vec::new();
    let mut out_uids = Vec::new();

    for (_part_id, abs_path, added_rev) in parts {
        let file = File::open(abs_path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
        for batch_res in reader {
            let batch = batch_res?;
            let schema = batch.schema();
            let uid_idx = schema.index_of("_ll_unit_id")?;
            let uid_arr = batch
                .column(uid_idx)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| CoreError::Internal("_ll_unit_id is not StringArray".into()))?;

            let col_indices: Vec<Option<usize>> =
                cols.iter().map(|c| schema.index_of(&c.name).ok()).collect();

            for row_i in 0..batch.num_rows() {
                let uid = uid_arr.value(row_i);
                if let Some(&min_rev) = tombstones.get(uid) {
                    if *added_rev < min_rev {
                        continue;
                    }
                }
                let mut m = Map::new();
                for (c_spec, idx_opt) in cols.iter().zip(col_indices.iter()) {
                    let val = match idx_opt {
                        None => Value::Null,
                        Some(ci) => arrow_cell_to_json(batch.column(*ci).as_ref(), row_i)?,
                    };
                    m.insert(c_spec.name.clone(), val);
                }
                out_rows.push(m);
                out_uids.push(uid.to_string());
            }
        }
    }
    Ok((out_rows, out_uids))
}

fn arrow_cell_to_json(arr: &dyn Array, row_i: usize) -> CoreResult<Value> {
    if arr.is_null(row_i) {
        return Ok(Value::Null);
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        return Ok(Value::String(a.value(row_i).to_string()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return Ok(Value::Number(a.value(row_i).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        let n = serde_json::Number::from_f64(a.value(row_i))
            .ok_or_else(|| CoreError::Internal("non-finite float in parquet".into()))?;
        return Ok(Value::Number(n));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        let n = serde_json::Number::from_f64(a.value(row_i) as f64)
            .ok_or_else(|| CoreError::Internal("non-finite float32 in parquet".into()))?;
        return Ok(Value::Number(n));
    }
    if let Some(a) = arr.as_any().downcast_ref::<BooleanArray>() {
        return Ok(Value::Bool(a.value(row_i)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<ListArray>() {
        let sub = a.value(row_i);
        let mut items = Vec::with_capacity(sub.len());
        for j in 0..sub.len() {
            items.push(arrow_cell_to_json(sub.as_ref(), j)?);
        }
        return Ok(Value::Array(items));
    }
    Err(CoreError::Internal(format!(
        "unsupported parquet column type: {:?}",
        arr.data_type()
    )))
}

/// Stream active Arrow `RecordBatch`es from existing Parquet parts directly into a compacted
/// Parquet part using `arrow_select::filter::filter_record_batch` (constant memory, zero JSON).
fn stream_compact_parquet(
    bucket_dir: &Path,
    relation: &str,
    cols: &[ColSpec],
    parts: &[(String, PathBuf, i64)],
    tombstones: &HashMap<String, i64>,
) -> CoreResult<Option<StagedPart>> {
    let target_schema = build_arrow_schema(cols, true)?;
    let part_id = uuid::Uuid::new_v4().simple().to_string();
    let rel_path = format!("tables/{relation}/{part_id}.parquet");
    let abs_path = bucket_dir.join(&rel_path);
    if let Some(parent) = abs_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = abs_path.with_file_name(format!(".{part_id}.{}.tmp", uuid::Uuid::new_v4()));
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();

    let mut total_rows = 0usize;
    let mut per_unit_counts: BTreeMap<String, i64> = BTreeMap::new();

    let write_res: CoreResult<()> = (|| {
        let file = File::create(&tmp_path)?;
        let mut writer = ArrowWriter::try_new(file, target_schema.clone(), Some(props))?;

        for (_old_pid, abs_in, added_rev) in parts {
            let in_file = File::open(abs_in)?;
            let reader = ParquetRecordBatchReaderBuilder::try_new(in_file)?.build()?;
            for batch_res in reader {
                let batch = batch_res?;
                if batch.num_rows() == 0 {
                    continue;
                }
                let in_schema = batch.schema();
                let uid_idx = in_schema.index_of("_ll_unit_id")?;
                let uid_arr = batch
                    .column(uid_idx)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| CoreError::Internal("_ll_unit_id is not StringArray".into()))?;

                let mut mask_vals = Vec::with_capacity(batch.num_rows());
                let mut kept = 0usize;
                for row_i in 0..batch.num_rows() {
                    let uid = uid_arr.value(row_i);
                    let alive = match tombstones.get(uid) {
                        Some(&min_rev) => *added_rev >= min_rev,
                        None => true,
                    };
                    mask_vals.push(alive);
                    if alive {
                        kept += 1;
                        *per_unit_counts.entry(uid.to_string()).or_insert(0) += 1;
                    }
                }
                if kept == 0 {
                    continue;
                }
                let filtered = if kept == batch.num_rows() {
                    batch
                } else {
                    let mask = BooleanArray::from(mask_vals);
                    filter_record_batch(&batch, &mask)?
                };
                let f_schema = filtered.schema();
                let mut cols_out: Vec<ArrayRef> = Vec::with_capacity(cols.len() + 2);
                for col in cols {
                    let ci = f_schema.index_of(&col.name)?;
                    cols_out.push(filtered.column(ci).clone());
                }
                cols_out.push(Arc::new(StringArray::from(vec![
                    part_id.as_str();
                    filtered.num_rows()
                ])));
                let f_uid_idx = f_schema.index_of("_ll_unit_id")?;
                cols_out.push(filtered.column(f_uid_idx).clone());

                let out_batch = RecordBatch::try_new(target_schema.clone(), cols_out)?;
                writer.write(&out_batch)?;
                total_rows += out_batch.num_rows();
            }
        }
        let file = writer.into_inner()?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if total_rows == 0 {
        let _ = fs::remove_file(&tmp_path);
        return Ok(None);
    }
    fs::rename(&tmp_path, &abs_path)?;
    Ok(Some(StagedPart {
        part_id,
        rel_path,
        abs_path,
        row_count: total_rows,
        per_unit_counts,
    }))
}

/// Private staged compaction payload so tests can deterministically inject a concurrent rerun
/// between `stage_compaction` and `publish_compaction` (Codex #20129).
pub(crate) struct StagedCompaction {
    pub relation: String,
    pub snapshot_rel_rev: i64,
    pub old_part_ids: Vec<(String, String)>,
    pub snapshotted_tombstones: Vec<(String, i64)>,
    pub staged: Option<StagedPart>,
}

pub(crate) fn stage_compaction(
    conn_mutex: &Mutex<Connection>,
    bucket_dir: &Path,
    gc_lock: &GcLock,
    relation: &str,
) -> CoreResult<StagedCompaction> {
    let _guard = gc_lock.acquire_shared()?;

    // Read snapshot metadata under a short lock, then drop lock before streaming Parquet I/O.
    let (cols, rel_rev, old_parts, tombstones, snap_tombs) = {
        let mut conn = lock_conn(conn_mutex)?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let (kind_s, schema_json, rel_rev): (String, String, i64) = tx
            .query_row(
                "SELECT kind, schema_json, updated_rev FROM relations WHERE name = ?1",
                [relation],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?
            .ok_or_else(|| CoreError::NotFound(format!("relation {relation:?} not found")))?;
        if RelationKind::parse(&kind_s)? != RelationKind::Bulk {
            return Err(CoreError::InvalidArgument(format!(
                "relation {relation:?} is not a bulk relation"
            )));
        }
        let cols: Vec<ColSpec> = serde_json::from_str(&schema_json)?;

        let mut old_parts: Vec<(String, String, PathBuf, i64)> = Vec::new();
        {
            let mut stmt = tx.prepare(
                "SELECT part_id, rel_path, added_rev FROM bulk_parts
                 WHERE relation = ?1 AND retired_rev IS NULL ORDER BY added_rev, part_id",
            )?;
            let rows = stmt.query_map([relation], |r| {
                let pid: String = r.get(0)?;
                let rp: String = r.get(1)?;
                let ar: i64 = r.get(2)?;
                Ok((pid, rp.clone(), bucket_dir.join(rp), ar))
            })?;
            for r in rows {
                old_parts.push(r?);
            }
        }

        let mut tombstones = HashMap::new();
        let mut snap_tombs = Vec::new();
        {
            let mut stmt =
                tx.prepare("SELECT unit_id, min_rev FROM bulk_tombstones WHERE relation = ?1")?;
            let rows = stmt.query_map([relation], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
            })?;
            for r in rows {
                let (u, mr) = r?;
                tombstones.insert(u.clone(), mr);
                snap_tombs.push((u, mr));
            }
        }
        drop(tx);
        (cols, rel_rev, old_parts, tombstones, snap_tombs)
    };

    // Stream-compact Parquet OUTSIDE `conn_mutex` and SQLite lock while holding `LOCK_SH`.
    let part_tuples: Vec<(String, PathBuf, i64)> = old_parts
        .iter()
        .map(|(pid, _, ap, ar)| (pid.clone(), ap.clone(), *ar))
        .collect();
    let staged = stream_compact_parquet(bucket_dir, relation, &cols, &part_tuples, &tombstones)?;

    Ok(StagedCompaction {
        relation: relation.to_string(),
        snapshot_rel_rev: rel_rev,
        old_part_ids: old_parts
            .into_iter()
            .map(|(pid, rp, _, _)| (pid, rp))
            .collect(),
        snapshotted_tombstones: snap_tombs,
        staged,
    })
}

pub(crate) fn publish_compaction(
    conn_mutex: &Mutex<Connection>,
    plan: StagedCompaction,
) -> CoreResult<CompactBulkResult> {
    let mut conn = lock_conn(conn_mutex)?;
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let cur_rel_rev: i64 = tx.query_row(
        "SELECT updated_rev FROM relations WHERE name = ?1",
        [&plan.relation],
        |r| r.get(0),
    )?;
    if cur_rel_rev != plan.snapshot_rel_rev {
        let head = current_head_rev(&tx)?;
        drop(tx);
        if let Some(p) = &plan.staged {
            let _ = fs::remove_file(&p.abs_path);
        }
        return Ok(CompactBulkResult {
            relation: plan.relation,
            compacted: false,
            raced: true,
            part_id: None,
            live_rows: 0,
            retired_parts: 0,
            rev: head,
        });
    }

    let rev = bump_head_rev(&tx)?;
    for (pid, rp) in &plan.old_part_ids {
        tx.execute(
            "UPDATE bulk_parts SET retired_rev = ?3 WHERE relation = ?1 AND part_id = ?2",
            rusqlite::params![&plan.relation, pid, rev],
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO pending_reclaim (rel_path, retired_rev) VALUES (?1, ?2)",
            rusqlite::params![rp, rev],
        )?;
    }

    for (uid, min_rev) in &plan.snapshotted_tombstones {
        tx.execute(
            "DELETE FROM bulk_tombstones WHERE relation = ?1 AND unit_id = ?2 AND min_rev = ?3",
            rusqlite::params![&plan.relation, uid, *min_rev],
        )?;
    }

    tx.execute(
        "DELETE FROM bulk_unit_counts WHERE relation = ?1",
        [&plan.relation],
    )?;
    let mut live_rows = 0usize;
    let mut part_id = None;
    if let Some(part) = &plan.staged {
        tx.execute(
            "INSERT INTO bulk_parts (relation, part_id, rel_path, row_count, added_rev, retired_rev)
             VALUES (?1, ?2, ?3, ?4, ?5, NULL)",
            rusqlite::params![
                &plan.relation,
                &part.part_id,
                &part.rel_path,
                part.row_count as i64,
                rev
            ],
        )?;
        for (uid, cnt) in &part.per_unit_counts {
            tx.execute(
                "INSERT INTO bulk_unit_counts (relation, unit_id, row_count) VALUES (?1, ?2, ?3)",
                rusqlite::params![&plan.relation, uid, *cnt],
            )?;
        }
        live_rows = part.row_count;
        part_id = Some(part.part_id.clone());
    }

    tx.execute(
        "UPDATE relations SET live_rows = ?2, stale_rows = 0, updated_rev = ?3 WHERE name = ?1",
        rusqlite::params![&plan.relation, live_rows as i64, rev],
    )?;
    tx.commit()?;

    Ok(CompactBulkResult {
        relation: plan.relation,
        compacted: true,
        raced: false,
        part_id,
        live_rows,
        retired_parts: plan.old_part_ids.len(),
        rev,
    })
}

pub fn compact_bulk(
    conn_mutex: &Mutex<Connection>,
    bucket_dir: &Path,
    gc_lock: &GcLock,
    relation: &str,
) -> CoreResult<CompactBulkResult> {
    let plan = stage_compaction(conn_mutex, bucket_dir, gc_lock, relation)?;
    publish_compaction(conn_mutex, plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{configure_connection, initialize_database};
    use serde_json::json;

    #[test]
    fn compaction_aborts_on_concurrent_rerun_race() {
        let td = tempfile::tempdir().unwrap();
        let db_path = td.path().join("project.sqlite");
        let gc_lock = GcLock::ensure(td.path()).unwrap();
        let mut conn = Connection::open(&db_path).unwrap();
        configure_connection(&conn, false).unwrap();
        initialize_database(&mut conn).unwrap();

        define_relation(
            &mut conn,
            &DefineRelationRequest {
                name: "ocr".into(),
                kind: RelationKind::Bulk,
                key_cols: vec!["unit".into(), "idx".into()],
                schema: vec![
                    ColSpec {
                        name: "unit".into(),
                        col_type: "VARCHAR".into(),
                        nullable: false,
                    },
                    ColSpec {
                        name: "idx".into(),
                        col_type: "BIGINT".into(),
                        nullable: false,
                    },
                    ColSpec {
                        name: "text".into(),
                        col_type: "VARCHAR".into(),
                        nullable: false,
                    },
                ],
                sql_def: None,
            },
        )
        .unwrap();
        let conn_mutex = Mutex::new(conn);

        let mk_row = |u: &str, idx: i64, t: &str| {
            let mut m = Map::new();
            m.insert("unit".into(), json!(u));
            m.insert("idx".into(), json!(idx));
            m.insert("text".into(), json!(t));
            m.insert("_ll_unit_id".into(), json!(u));
            m
        };

        commit_bulk_parquet(
            &conn_mutex,
            td.path(),
            &gc_lock,
            &CommitBulkRequest {
                relation: "ocr".into(),
                rows: vec![mk_row("unit_7", 0, "OLD_7"), mk_row("unit_8", 0, "KEEP_8")],
                default_unit_id: None,
                replaced_unit_ids: vec![],
                replace_all: false,
                citations: vec![],
                ledger_entries: vec![],
                overrides: vec![],
                expected_unit_refs: vec![],
                overwrite_overrides: false,
                reviewer: None,
                auto_compact: false,
            },
            None,
        )
        .unwrap();

        let staged_plan = stage_compaction(&conn_mutex, td.path(), &gc_lock, "ocr").unwrap();
        let staged_abs = staged_plan.staged.as_ref().unwrap().abs_path.clone();
        assert!(staged_abs.exists());

        commit_bulk_parquet(
            &conn_mutex,
            td.path(),
            &gc_lock,
            &CommitBulkRequest {
                relation: "ocr".into(),
                rows: vec![mk_row("unit_7", 0, "NEW_7")],
                default_unit_id: None,
                replaced_unit_ids: vec!["unit_7".into()],
                replace_all: false,
                citations: vec![],
                ledger_entries: vec![],
                overrides: vec![],
                expected_unit_refs: vec![],
                overwrite_overrides: false,
                reviewer: None,
                auto_compact: false,
            },
            None,
        )
        .unwrap();

        let res = publish_compaction(&conn_mutex, staged_plan).unwrap();
        assert!(!res.compacted);
        assert!(res.raced);
        assert!(
            !staged_abs.exists(),
            "raced staged parquet must be unlinked"
        );

        let mut conn = conn_mutex.lock().unwrap();
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .unwrap();
        let snap = crate::snapshot::read_snapshot(&tx, td.path()).unwrap();
        drop(tx);
        let rel = snap.relations.iter().find(|r| r.name == "ocr").unwrap();
        let parts: Vec<_> = snap
            .bulk_parts
            .iter()
            .filter(|p| p.relation == "ocr")
            .map(|p| (p.part_id.clone(), p.abs_path.clone(), p.added_rev))
            .collect();
        let tombs: HashMap<_, _> = snap
            .bulk_tombstones
            .iter()
            .filter(|t| t.relation == "ocr")
            .map(|t| (t.unit_id.clone(), t.min_rev))
            .collect();
        let (rows, _) = read_active_bulk_rows(&rel.schema, &parts, &tombs).unwrap();
        let mut texts: Vec<String> = rows
            .iter()
            .map(|r| r["text"].as_str().unwrap().to_string())
            .collect();
        texts.sort();
        assert_eq!(texts, vec!["KEEP_8", "NEW_7"]);
    }
}
