use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Fields, Schema, TimeUnit};
use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};

pub const CORE_USER_VERSION: i32 = 3;
pub const FORMAT_VERSION: &str = "core-v1";
pub const CITATIONS_BULK_RELATION: &str = "_citations_bulk";

pub const SCHEMA_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blobs (
  sha256     TEXT PRIMARY KEY,
  size_bytes INTEGER NOT NULL,
  mime       TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
  path       TEXT PRIMARY KEY,
  sha256     TEXT NOT NULL REFERENCES blobs(sha256),
  size_bytes INTEGER NOT NULL,
  mtime_ns   INTEGER NOT NULL,
  unit_ref   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS retained_blobs (
  sha256  TEXT NOT NULL REFERENCES blobs(sha256),
  layer   TEXT NOT NULL,
  unit_id TEXT NOT NULL,
  PRIMARY KEY (sha256, layer, unit_id)
);

CREATE TABLE IF NOT EXISTS relations (
  name          TEXT PRIMARY KEY,
  kind          TEXT NOT NULL CHECK (kind IN ('mutable', 'bulk', 'view')),
  key_cols_json TEXT NOT NULL,
  schema_json   TEXT NOT NULL,
  sql_def       TEXT,
  live_rows     INTEGER NOT NULL DEFAULT 0,
  stale_rows    INTEGER NOT NULL DEFAULT 0,
  updated_rev   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS bulk_unit_counts (
  relation  TEXT NOT NULL REFERENCES relations(name),
  unit_id   TEXT NOT NULL,
  row_count INTEGER NOT NULL,
  PRIMARY KEY (relation, unit_id)
);

CREATE TABLE IF NOT EXISTS bulk_parts (
  relation    TEXT NOT NULL REFERENCES relations(name),
  part_id     TEXT NOT NULL,
  rel_path    TEXT NOT NULL,
  row_count   INTEGER NOT NULL,
  added_rev   INTEGER NOT NULL,
  retired_rev INTEGER,
  PRIMARY KEY (relation, part_id)
);

CREATE TABLE IF NOT EXISTS bulk_tombstones (
  relation TEXT NOT NULL REFERENCES relations(name),
  unit_id  TEXT NOT NULL,
  min_rev  INTEGER NOT NULL,
  PRIMARY KEY (relation, unit_id)
);

CREATE TABLE IF NOT EXISTS pending_reclaim (
  rel_path    TEXT PRIMARY KEY,
  retired_rev INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS mutable_rows (
  relation    TEXT NOT NULL REFERENCES relations(name),
  key_json    TEXT NOT NULL,
  row_json    TEXT NOT NULL,
  unit_ref    TEXT NOT NULL,
  deleted     INTEGER NOT NULL DEFAULT 0,
  updated_rev INTEGER NOT NULL,
  reviewer    TEXT,
  updated_at  TEXT NOT NULL,
  PRIMARY KEY (relation, key_json)
);

CREATE TABLE IF NOT EXISTS overrides (
  target_relation  TEXT NOT NULL REFERENCES relations(name),
  subject_key_json TEXT NOT NULL,
  field            TEXT NOT NULL,
  value_json       TEXT NOT NULL,
  unit_ref         TEXT NOT NULL,
  reviewer         TEXT,
  updated_rev      INTEGER NOT NULL,
  updated_at       TEXT NOT NULL,
  PRIMARY KEY (target_relation, subject_key_json, field)
);

CREATE TABLE IF NOT EXISTS unit_ledger (
  layer               TEXT NOT NULL,
  unit_id             TEXT NOT NULL,
  produced_input_hash TEXT NOT NULL,
  accepted_input_hash TEXT,
  tool_version        TEXT NOT NULL,
  settings_hash       TEXT NOT NULL,
  status              TEXT NOT NULL CHECK (status IN ('ok', 'error', 'skipped')),
  output_rev          INTEGER NOT NULL,
  updated_at          TEXT NOT NULL,
  PRIMARY KEY (layer, unit_id)
);

CREATE TABLE IF NOT EXISTS mutable_citations (
  citation_ref TEXT PRIMARY KEY,
  unit_ref     TEXT NOT NULL,
  kind         TEXT NOT NULL,
  version      INTEGER NOT NULL,
  payload_json TEXT NOT NULL,
  quote        TEXT,
  label        TEXT,
  updated_rev  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS reviews (
  layer                TEXT NOT NULL,
  target               TEXT NOT NULL,
  reviewer             TEXT NOT NULL,
  aspect               TEXT NOT NULL DEFAULT '',
  verdict              TEXT NOT NULL,
  note                 TEXT,
  expected_results_sig TEXT NOT NULL DEFAULT '',
  reviewed_at          TEXT NOT NULL,
  updated_rev          INTEGER NOT NULL,
  PRIMARY KEY (layer, target, reviewer, aspect)
);
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RelationKind {
    Mutable,
    Bulk,
    View,
}

impl RelationKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mutable => "mutable",
            Self::Bulk => "bulk",
            Self::View => "view",
        }
    }

    pub fn parse(s: &str) -> CoreResult<Self> {
        match s {
            "mutable" => Ok(Self::Mutable),
            "bulk" => Ok(Self::Bulk),
            "view" => Ok(Self::View),
            other => Err(CoreError::InvalidArgument(format!(
                "invalid relation kind: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColSpec {
    pub name: String,
    #[serde(rename = "type")]
    pub col_type: String,
    #[serde(default = "default_true")]
    pub nullable: bool,
}

fn default_true() -> bool {
    true
}

pub fn point_fields() -> Fields {
    Fields::from(vec![
        Field::new("lat", DataType::Float64, false),
        Field::new("lon", DataType::Float64, false),
    ])
}

pub fn line_fields() -> Fields {
    Fields::from(vec![
        Field::new("text", DataType::Utf8, false),
        Field::new("x0", DataType::Float64, false),
        Field::new("y0", DataType::Float64, false),
        Field::new("x1", DataType::Float64, false),
        Field::new("y1", DataType::Float64, false),
    ])
}

pub fn col_type_to_arrow(t: &str) -> CoreResult<DataType> {
    let norm = t.trim().to_ascii_uppercase();
    match norm.as_str() {
        "VARCHAR" | "STRING" | "TEXT" | "STR" | "CITE" | "DOC" => Ok(DataType::Utf8),
        "BIGINT" | "INT64" | "INTEGER" | "INT" => Ok(DataType::Int64),
        "DOUBLE" | "FLOAT64" | "FLOAT" | "REAL" => Ok(DataType::Float64),
        "FLOAT32" | "REAL32" => Ok(DataType::Float32),
        "BOOLEAN" | "BOOL" => Ok(DataType::Boolean),
        "BINARY" | "BLOB" | "BYTES" => Ok(DataType::Binary),
        "TIMESTAMP" | "TIMESTAMPTZ" => Ok(DataType::Timestamp(
            TimeUnit::Microsecond,
            Some("UTC".into()),
        )),
        "POINT" => Ok(DataType::Struct(point_fields())),
        "LINES" => Ok(DataType::List(Arc::new(Field::new(
            "item",
            DataType::Struct(line_fields()),
            true,
        )))),
        "VARCHAR[]" | "LIST[STR]" => Ok(DataType::List(Arc::new(Field::new(
            "item",
            DataType::Utf8,
            true,
        )))),
        "DOUBLE[]" | "LIST[FLOAT]" => Ok(DataType::List(Arc::new(Field::new(
            "item",
            DataType::Float64,
            true,
        )))),
        "FLOAT[]" | "FLOAT32[]" | "LIST[FLOAT32]" => Ok(DataType::List(Arc::new(Field::new(
            "item",
            DataType::Float32,
            true,
        )))),
        other => Err(CoreError::InvalidArgument(format!(
            "unsupported column type: {other}"
        ))),
    }
}

/// Strictly validate a JSON value against a declared `ColSpec` type at write boundaries
/// (used for subject keys and override field values so string `"1"` cannot silently coerce to `BIGINT`).
pub fn validate_json_value_for_col_type(
    val: &serde_json::Value,
    col_type: &str,
    nullable: bool,
    label: &str,
) -> CoreResult<()> {
    use serde_json::Value;
    if val.is_null() {
        if nullable {
            return Ok(());
        }
        return Err(CoreError::InvalidArgument(format!(
            "{label} cannot be null for non-nullable {col_type}"
        )));
    }
    let dt = col_type_to_arrow(col_type)?;
    match dt {
        DataType::Utf8 => match val {
            Value::String(_) => Ok(()),
            other => Err(CoreError::InvalidArgument(format!(
                "{label} expects {col_type} (string), got {other}"
            ))),
        },
        DataType::Binary => match val {
            Value::String(s) => hex::decode(s).map(|_| ()).map_err(|e| {
                CoreError::InvalidArgument(format!(
                    "{label} expects {col_type} (valid hex string): {e}"
                ))
            }),
            other => Err(CoreError::InvalidArgument(format!(
                "{label} expects {col_type} (hex string), got {other}"
            ))),
        },
        DataType::Timestamp(_, _) => match val {
            Value::Number(n) if n.is_i64() => Ok(()),
            Value::String(s) => chrono::DateTime::parse_from_rfc3339(s)
                .map(|_| ())
                .map_err(|e| {
                    CoreError::InvalidArgument(format!(
                        "{label} expects {col_type} (RFC3339 string or int64 micros): {e}"
                    ))
                }),
            other => Err(CoreError::InvalidArgument(format!(
                "{label} expects {col_type} (RFC3339 string or int64 micros), got {other}"
            ))),
        },
        DataType::Int64 => match val {
            Value::Number(n) if n.is_i64() => Ok(()),
            other => Err(CoreError::InvalidArgument(format!(
                "{label} expects {col_type} (integer), got {other}"
            ))),
        },
        DataType::Float64 | DataType::Float32 => match val {
            Value::Number(n) if n.as_f64().is_some_and(f64::is_finite) => Ok(()),
            other => Err(CoreError::InvalidArgument(format!(
                "{label} expects {col_type} (finite number), got {other}"
            ))),
        },
        DataType::Boolean => match val {
            Value::Bool(_) => Ok(()),
            other => Err(CoreError::InvalidArgument(format!(
                "{label} expects {col_type} (boolean), got {other}"
            ))),
        },
        DataType::Struct(fields) => match val {
            Value::Object(map) => {
                for f in fields.iter() {
                    let v = map.get(f.name()).ok_or_else(|| {
                        CoreError::InvalidArgument(format!(
                            "{label} struct missing field {:?}",
                            f.name()
                        ))
                    })?;
                    let sub_ty = match f.data_type() {
                        DataType::Utf8 => "VARCHAR",
                        DataType::Float64 => "DOUBLE",
                        _ => "VARCHAR",
                    };
                    validate_json_value_for_col_type(v, sub_ty, f.is_nullable(), f.name())?;
                }
                Ok(())
            }
            other => Err(CoreError::InvalidArgument(format!(
                "{label} expects {col_type} (object), got {other}"
            ))),
        },
        DataType::List(item) => match val {
            Value::Array(items) => {
                let item_ty = match item.data_type() {
                    DataType::Utf8 => "VARCHAR",
                    DataType::Float64 => "DOUBLE",
                    DataType::Float32 => "FLOAT32",
                    DataType::Struct(_) => "LINES_ITEM",
                    _ => "VARCHAR",
                };
                for (i, it) in items.iter().enumerate() {
                    if item_ty == "LINES_ITEM" {
                        if it.is_null() {
                            continue;
                        }
                        let obj = it.as_object().ok_or_else(|| {
                            CoreError::InvalidArgument(format!(
                                "{label}[{i}] expects line struct object, got {it}"
                            ))
                        })?;
                        for f in line_fields().iter() {
                            let v = obj.get(f.name()).ok_or_else(|| {
                                CoreError::InvalidArgument(format!(
                                    "{label}[{i}] missing field {:?}",
                                    f.name()
                                ))
                            })?;
                            let sub_ty = if matches!(f.data_type(), DataType::Utf8) {
                                "VARCHAR"
                            } else {
                                "DOUBLE"
                            };
                            validate_json_value_for_col_type(v, sub_ty, f.is_nullable(), f.name())?;
                        }
                    } else {
                        validate_json_value_for_col_type(
                            it,
                            item_ty,
                            true,
                            &format!("{label}[{i}]"),
                        )?;
                    }
                }
                Ok(())
            }
            other => Err(CoreError::InvalidArgument(format!(
                "{label} expects {col_type} (array), got {other}"
            ))),
        },
        other => Err(CoreError::InvalidArgument(format!(
            "unsupported column type: {other}"
        ))),
    }
}

pub fn build_arrow_schema(cols: &[ColSpec], include_bulk_meta: bool) -> CoreResult<Arc<Schema>> {
    let mut fields = Vec::with_capacity(cols.len() + if include_bulk_meta { 2 } else { 0 });
    for c in cols {
        let dt = col_type_to_arrow(&c.col_type)?;
        fields.push(Field::new(&c.name, dt, c.nullable));
    }
    if include_bulk_meta {
        fields.push(Field::new("_ll_part_id", DataType::Utf8, false));
        fields.push(Field::new("_ll_unit_id", DataType::Utf8, false));
    }
    Ok(Arc::new(Schema::new(fields)))
}

pub fn citations_bulk_schema() -> Vec<ColSpec> {
    vec![
        ColSpec {
            name: "citation_ref".into(),
            col_type: "VARCHAR".into(),
            nullable: false,
        },
        ColSpec {
            name: "unit_ref".into(),
            col_type: "VARCHAR".into(),
            nullable: false,
        },
        ColSpec {
            name: "kind".into(),
            col_type: "VARCHAR".into(),
            nullable: false,
        },
        ColSpec {
            name: "version".into(),
            col_type: "BIGINT".into(),
            nullable: false,
        },
        ColSpec {
            name: "payload_json".into(),
            col_type: "VARCHAR".into(),
            nullable: false,
        },
        ColSpec {
            name: "quote".into(),
            col_type: "VARCHAR".into(),
            nullable: true,
        },
        ColSpec {
            name: "label".into(),
            col_type: "VARCHAR".into(),
            nullable: true,
        },
    ]
}

pub fn configure_connection(conn: &Connection, read_only: bool) -> CoreResult<()> {
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    conn.execute_batch("PRAGMA foreign_keys = ON;")?;
    if !read_only {
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
    }
    let user_version: i32 = conn.query_row("PRAGMA user_version;", [], |r| r.get(0))?;
    if user_version > CORE_USER_VERSION {
        return Err(CoreError::UnsupportedVersion(format!(
            "bucket user_version {user_version} is newer than supported version {CORE_USER_VERSION}"
        )));
    }
    Ok(())
}

pub fn initialize_database(conn: &mut Connection) -> CoreResult<()> {
    let user_version: i32 = conn.query_row("PRAGMA user_version;", [], |r| r.get(0))?;
    if user_version > CORE_USER_VERSION {
        return Err(CoreError::UnsupportedVersion(format!(
            "bucket user_version {user_version} is newer than supported version {CORE_USER_VERSION}"
        )));
    }
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    tx.execute_batch(SCHEMA_DDL)?;
    let has_format: Option<String> = tx
        .query_row(
            "SELECT value FROM meta WHERE key = 'format_version'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    if has_format.is_none() {
        let bucket_id = uuid::Uuid::new_v4().to_string();
        tx.execute(
            "INSERT INTO meta (key, value) VALUES ('format_version', ?1)",
            [FORMAT_VERSION],
        )?;
        tx.execute(
            "INSERT INTO meta (key, value) VALUES ('bucket_id', ?1)",
            [bucket_id],
        )?;
        tx.execute("INSERT INTO meta (key, value) VALUES ('head_rev', '0')", [])?;
    }
    // Always ensure built-in `_citations_bulk` relation exists.
    let has_cite_bulk: Option<String> = tx
        .query_row(
            "SELECT name FROM relations WHERE name = ?1",
            [CITATIONS_BULK_RELATION],
            |r| r.get(0),
        )
        .optional()?;
    if has_cite_bulk.is_none() {
        let schema_json = serde_json::to_string(&citations_bulk_schema())?;
        tx.execute(
            "INSERT INTO relations (name, kind, key_cols_json, schema_json, sql_def, live_rows, stale_rows, updated_rev)
             VALUES (?1, 'bulk', '[\"citation_ref\"]', ?2, NULL, 0, 0, 0)",
            rusqlite::params![CITATIONS_BULK_RELATION, schema_json],
        )?;
    }
    tx.pragma_update(None, "user_version", CORE_USER_VERSION)?;
    tx.commit()?;
    Ok(())
}

pub fn bump_head_rev(tx: &rusqlite::Transaction<'_>) -> CoreResult<i64> {
    let cur: String = tx.query_row("SELECT value FROM meta WHERE key = 'head_rev'", [], |r| {
        r.get(0)
    })?;
    let next = cur
        .parse::<i64>()
        .map_err(|e| CoreError::Internal(format!("invalid head_rev: {e}")))?
        + 1;
    tx.execute(
        "UPDATE meta SET value = ?1 WHERE key = 'head_rev'",
        [next.to_string()],
    )?;
    Ok(next)
}

pub fn current_head_rev(tx: &rusqlite::Transaction<'_>) -> CoreResult<i64> {
    let cur: String = tx.query_row("SELECT value FROM meta WHERE key = 'head_rev'", [], |r| {
        r.get(0)
    })?;
    cur.parse::<i64>()
        .map_err(|e| CoreError::Internal(format!("invalid head_rev: {e}")))
}

pub fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

pub fn validate_relation_name(name: &str) -> CoreResult<()> {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
    {
        return Err(CoreError::InvalidArgument(format!(
            "invalid relation name: {name:?}"
        )));
    }
    Ok(())
}
