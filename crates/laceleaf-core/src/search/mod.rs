pub mod fts;
pub mod vectors;

use arrow::array::{
    Array, BinaryArray, BooleanArray, Date32Array, Date64Array, FixedSizeBinaryArray,
    FixedSizeListArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeBinaryArray, LargeListArray, LargeStringArray, ListArray, StringArray, StructArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use chrono::{DateTime, NaiveDate, SecondsFormat, Utc};
use serde_json::{Map, Number, Value};

use crate::error::{CoreError, CoreResult};
use crate::identity::canonical_json;

pub use fts::{
    BuildFtsIndexRequest, BuildFtsIndexResult, FtsHit, FtsMatch, SearchFtsRequest, SearchFtsResult,
    build_fts_index, search_fts,
};
pub use vectors::{SearchVectorsRequest, SearchVectorsResult, VectorHit, search_vectors};

pub(crate) fn validate_index_name(name: &str) -> CoreResult<()> {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || bytes.len() > 128
        || !(bytes[0].is_ascii_alphanumeric() || bytes[0] == b'_')
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
    {
        return Err(CoreError::InvalidArgument(format!(
            "invalid search index name: {name:?}"
        )));
    }
    Ok(())
}

fn format_utc_rfc3339(dt: Option<DateTime<Utc>>) -> CoreResult<Value> {
    let dt = dt.ok_or_else(|| CoreError::InvalidArgument("timestamp out of range".into()))?;
    Ok(Value::String(
        dt.to_rfc3339_opts(SecondsFormat::AutoSi, true),
    ))
}

/// Extract a JSON value from any Arrow column returned by DuckDB, matching how the core write
/// side represents declared types (`TIMESTAMP` as RFC 3339, `BINARY` as lowercase hex, lists as
/// JSON arrays, structs as JSON objects).
pub(crate) fn arrow_scalar_to_json(arr: &dyn Array, row: usize) -> CoreResult<Value> {
    if arr.is_null(row) {
        return Ok(Value::Null);
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        return Ok(Value::String(a.value(row).to_string()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        return Ok(Value::String(a.value(row).to_string()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return Ok(Value::Number(a.value(row).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return Ok(Value::Number(i64::from(a.value(row)).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int16Array>() {
        return Ok(Value::Number(i64::from(a.value(row)).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int8Array>() {
        return Ok(Value::Number(i64::from(a.value(row)).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() {
        return Ok(Value::Number(a.value(row).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() {
        return Ok(Value::Number(u64::from(a.value(row)).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt16Array>() {
        return Ok(Value::Number(u64::from(a.value(row)).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt8Array>() {
        return Ok(Value::Number(u64::from(a.value(row)).into()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        let n = Number::from_f64(a.value(row))
            .ok_or_else(|| CoreError::InvalidArgument("non-finite float key".into()))?;
        return Ok(Value::Number(n));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        let n = Number::from_f64(f64::from(a.value(row)))
            .ok_or_else(|| CoreError::InvalidArgument("non-finite float32 key".into()))?;
        return Ok(Value::Number(n));
    }
    if let Some(a) = arr.as_any().downcast_ref::<BooleanArray>() {
        return Ok(Value::Bool(a.value(row)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<BinaryArray>() {
        return Ok(Value::String(hex::encode(a.value(row))));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeBinaryArray>() {
        return Ok(Value::String(hex::encode(a.value(row))));
    }
    if let Some(a) = arr.as_any().downcast_ref::<FixedSizeBinaryArray>() {
        return Ok(Value::String(hex::encode(a.value(row))));
    }
    if let Some(a) = arr.as_any().downcast_ref::<TimestampMicrosecondArray>() {
        return format_utc_rfc3339(DateTime::from_timestamp_micros(a.value(row)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<TimestampMillisecondArray>() {
        return format_utc_rfc3339(DateTime::from_timestamp_millis(a.value(row)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<TimestampSecondArray>() {
        return format_utc_rfc3339(DateTime::from_timestamp(a.value(row), 0));
    }
    if let Some(a) = arr.as_any().downcast_ref::<TimestampNanosecondArray>() {
        return format_utc_rfc3339(Some(DateTime::from_timestamp_nanos(a.value(row))));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Date32Array>() {
        let base = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        let d = base
            .checked_add_signed(chrono::Duration::days(i64::from(a.value(row))))
            .ok_or_else(|| CoreError::InvalidArgument("date32 out of range".into()))?;
        return Ok(Value::String(d.format("%Y-%m-%d").to_string()));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Date64Array>() {
        return format_utc_rfc3339(DateTime::from_timestamp_millis(a.value(row)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<ListArray>() {
        let sub = a.value(row);
        let mut items = Vec::with_capacity(sub.len());
        for i in 0..sub.len() {
            items.push(arrow_scalar_to_json(sub.as_ref(), i)?);
        }
        return Ok(Value::Array(items));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeListArray>() {
        let sub = a.value(row);
        let mut items = Vec::with_capacity(sub.len());
        for i in 0..sub.len() {
            items.push(arrow_scalar_to_json(sub.as_ref(), i)?);
        }
        return Ok(Value::Array(items));
    }
    if let Some(a) = arr.as_any().downcast_ref::<FixedSizeListArray>() {
        let sub = a.value(row);
        let mut items = Vec::with_capacity(sub.len());
        for i in 0..sub.len() {
            items.push(arrow_scalar_to_json(sub.as_ref(), i)?);
        }
        return Ok(Value::Array(items));
    }
    if let Some(a) = arr.as_any().downcast_ref::<StructArray>() {
        let mut obj = Map::with_capacity(a.num_columns());
        for (field, col) in a.fields().iter().zip(a.columns().iter()) {
            obj.insert(
                field.name().clone(),
                arrow_scalar_to_json(col.as_ref(), row)?,
            );
        }
        return Ok(Value::Object(obj));
    }
    Err(CoreError::InvalidArgument(format!(
        "unsupported key/text column type in search: {:?}",
        arr.data_type()
    )))
}

/// Convert an Arrow cell into indexable text for `build_fts_index`.
/// Lists (such as `VARCHAR[]` tags) are joined with single spaces; timestamps render as RFC 3339.
pub(crate) fn arrow_text_to_string(arr: &dyn Array, row: usize) -> CoreResult<Option<String>> {
    fn json_to_index_text(v: &Value) -> CoreResult<Option<String>> {
        match v {
            Value::Null => Ok(None),
            Value::String(s) => Ok(Some(s.clone())),
            Value::Array(items) => {
                let mut parts = Vec::new();
                for item in items {
                    if let Some(part) = json_to_index_text(item)? {
                        if !part.is_empty() {
                            parts.push(part);
                        }
                    }
                }
                if parts.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(parts.join(" ")))
                }
            }
            other => Ok(Some(canonical_json(other)?)),
        }
    }

    let val = arrow_scalar_to_json(arr, row)?;
    json_to_index_text(&val)
}
