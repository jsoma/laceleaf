pub mod fts;
pub mod vectors;

use arrow::array::{
    Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray,
    StringArray,
};
use serde_json::{Number, Value};

use crate::error::{CoreError, CoreResult};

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

/// Extract a scalar JSON key cell from an Arrow column returned by DuckDB.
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
    Err(CoreError::InvalidArgument(format!(
        "unsupported key/text column type in search: {:?}",
        arr.data_type()
    )))
}
