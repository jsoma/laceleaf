use std::collections::HashMap;

use arrow::array::{Array, FixedSizeListArray, Float32Array, Float64Array, ListArray};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Bucket;
use crate::error::{CoreError, CoreResult};
use crate::identity::canonical_json;
use crate::query::QueryEngine;
use crate::query::views::ident;
use crate::search::arrow_scalar_to_json;
use crate::search::fts::{SearchFtsRequest, search_fts_with_meta};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchVectorsRequest {
    pub relation: String,
    pub key_cols: Vec<String>,
    pub vector_col: String,
    pub query_vector: Vec<f64>,
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// Optional Tantivy index name for hybrid Reciprocal Rank Fusion (RRF).
    #[serde(default)]
    pub fts_index: Option<String>,
    /// Query string for `fts_index` when hybrid RRF is requested.
    #[serde(default)]
    pub fts_query: Option<String>,
    #[serde(default)]
    pub fts_fuzzy_distance: u8,
    #[serde(default = "default_rrf_k")]
    pub rrf_k: f64,
}

fn default_limit() -> usize {
    20
}

fn default_rrf_k() -> f64 {
    60.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorHit {
    pub key: Vec<Value>,
    pub score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fts_score: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchVectorsResult {
    pub rev: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fts_index_rev: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fts_stale: Option<bool>,
    pub hits: Vec<VectorHit>,
}

fn cosine_f32(q: &[f64], q_norm: f64, values: &[f32]) -> CoreResult<f64> {
    if values.len() != q.len() {
        return Err(CoreError::InvalidArgument(format!(
            "vector dimension mismatch: query has {}, row has {}",
            q.len(),
            values.len()
        )));
    }
    let mut dot = 0.0f64;
    let mut norm_sq = 0.0f64;
    for (&af, &b) in q.iter().zip(values.iter()) {
        let bf = f64::from(b);
        dot += af * bf;
        norm_sq += bf * bf;
    }
    if norm_sq == 0.0 || q_norm == 0.0 || !dot.is_finite() || !norm_sq.is_finite() {
        return Ok(0.0);
    }
    Ok(dot / (q_norm * norm_sq.sqrt()))
}

fn cosine_f64(q: &[f64], q_norm: f64, values: &[f64]) -> CoreResult<f64> {
    if values.len() != q.len() {
        return Err(CoreError::InvalidArgument(format!(
            "vector dimension mismatch: query has {}, row has {}",
            q.len(),
            values.len()
        )));
    }
    let mut dot = 0.0f64;
    let mut norm_sq = 0.0f64;
    for (&a, &b) in q.iter().zip(values.iter()) {
        dot += a * b;
        norm_sq += b * b;
    }
    if norm_sq == 0.0 || q_norm == 0.0 || !dot.is_finite() || !norm_sq.is_finite() {
        return Ok(0.0);
    }
    Ok(dot / (q_norm * norm_sq.sqrt()))
}

fn score_vector_list_cell(
    arr: &dyn Array,
    row: usize,
    q64: &[f64],
    q_norm: f64,
) -> CoreResult<Option<f64>> {
    if arr.is_null(row) {
        return Ok(None);
    }
    if let Some(list) = arr.as_any().downcast_ref::<ListArray>() {
        let sub = list.value(row);
        if let Some(f32s) = sub.as_any().downcast_ref::<Float32Array>() {
            if f32s.null_count() > 0 {
                return Ok(None);
            }
            return Ok(Some(cosine_f32(q64, q_norm, f32s.values())?));
        }
        if let Some(f64s) = sub.as_any().downcast_ref::<Float64Array>() {
            if f64s.null_count() > 0 {
                return Ok(None);
            }
            return Ok(Some(cosine_f64(q64, q_norm, f64s.values())?));
        }
        return Err(CoreError::InvalidArgument(format!(
            "vector column list element must be FLOAT or DOUBLE, got {:?}",
            sub.data_type()
        )));
    }
    if let Some(list) = arr.as_any().downcast_ref::<FixedSizeListArray>() {
        let sub = list.value(row);
        if let Some(f32s) = sub.as_any().downcast_ref::<Float32Array>() {
            if f32s.null_count() > 0 {
                return Ok(None);
            }
            return Ok(Some(cosine_f32(q64, q_norm, f32s.values())?));
        }
        if let Some(f64s) = sub.as_any().downcast_ref::<Float64Array>() {
            if f64s.null_count() > 0 {
                return Ok(None);
            }
            return Ok(Some(cosine_f64(q64, q_norm, f64s.values())?));
        }
        return Err(CoreError::InvalidArgument(format!(
            "vector column fixed-list element must be FLOAT or DOUBLE, got {:?}",
            sub.data_type()
        )));
    }
    Err(CoreError::InvalidArgument(format!(
        "vector column must be FLOAT[] or DOUBLE[], got {:?}",
        arr.data_type()
    )))
}

/// Exact cosine top-k vector search over live effective views (`FLOAT[]` / `DOUBLE[]`),
/// with optional Reciprocal Rank Fusion (RRF) combining vector ranks and Tantivy BM25 ranks.
pub fn search_vectors(
    bucket: &Bucket,
    req: &SearchVectorsRequest,
) -> CoreResult<SearchVectorsResult> {
    if req.key_cols.is_empty() {
        return Err(CoreError::InvalidArgument(
            "search_vectors requires non-empty key_cols".into(),
        ));
    }
    if req.query_vector.is_empty() {
        return Err(CoreError::InvalidArgument(
            "search_vectors requires non-empty query_vector".into(),
        ));
    }
    if !req.query_vector.iter().all(|v| v.is_finite()) {
        return Err(CoreError::InvalidArgument(
            "search_vectors query_vector must contain only finite numbers".into(),
        ));
    }
    if req.limit == 0 {
        let (_g, snap) = bucket.open_snapshot_for(|_, _| crate::snapshot::Want::default())?;
        return Ok(SearchVectorsResult {
            rev: snap.head_rev,
            fts_index_rev: None,
            fts_stale: None,
            hits: Vec::new(),
        });
    }

    let hybrid = req.fts_index.is_some()
        && req
            .fts_query
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
    if req.fts_index.is_some() != req.fts_query.is_some() {
        return Err(CoreError::InvalidArgument(
            "hybrid search requires both 'fts_index' and 'fts_query'".into(),
        ));
    }
    if hybrid && (!req.rrf_k.is_finite() || req.rrf_k <= 0.0) {
        return Err(CoreError::InvalidArgument(
            "rrf_k must be a positive finite number".into(),
        ));
    }

    let q64 = &req.query_vector;
    let q_norm = q64.iter().map(|v| v * v).sum::<f64>().sqrt();

    let mut select_cols: Vec<String> = req.key_cols.iter().map(|c| ident(c)).collect();
    select_cols.push(ident(&req.vector_col));
    let sql = format!(
        "SELECT {} FROM {}",
        select_cols.join(", "),
        ident(&req.relation)
    );

    let engine = QueryEngine::open(bucket)?;
    let keep_k = if hybrid {
        req.limit.saturating_mul(4).max(100)
    } else {
        req.limit
    };
    let prune_at = keep_k.saturating_mul(4).max(256);
    let cmp_scored = |a: &(Vec<Value>, f64), b: &(Vec<Value>, f64)| {
        b.1.total_cmp(&a.1).then_with(|| {
            canonical_json(&Value::Array(a.0.clone()))
                .unwrap_or_default()
                .cmp(&canonical_json(&Value::Array(b.0.clone())).unwrap_or_default())
        })
    };

    const MAX_HYBRID_ATTEMPTS: usize = 3;
    let mut attempt = 0usize;
    let (rev, scored, fts_opt) = loop {
        attempt += 1;
        let reader = engine.query(bucket, &sql, None)?;
        let rev = reader.snapshot_rev();

        let mut scored: Vec<(Vec<Value>, f64)> = Vec::new();
        let k_count = req.key_cols.len();
        for batch_res in reader {
            let batch = batch_res.map_err(|e| CoreError::Query(e.to_string()))?;
            let vec_col = batch.column(k_count).as_ref();
            for row in 0..batch.num_rows() {
                let Some(sim) = score_vector_list_cell(vec_col, row, q64, q_norm)? else {
                    continue;
                };
                let mut key = Vec::with_capacity(k_count);
                for ki in 0..k_count {
                    key.push(arrow_scalar_to_json(batch.column(ki).as_ref(), row)?);
                }
                scored.push((key, sim));
                if scored.len() >= prune_at {
                    scored.select_nth_unstable_by(keep_k, cmp_scored);
                    scored.truncate(keep_k);
                }
            }
        }

        scored.sort_by(cmp_scored);
        scored.truncate(keep_k);

        if !hybrid {
            break (rev, scored, None);
        }

        let fts_name = req.fts_index.clone().unwrap();
        let (fts_meta, fts_res) = search_fts_with_meta(
            bucket,
            &SearchFtsRequest {
                index_name: fts_name.clone(),
                query: req.fts_query.clone().unwrap(),
                limit: keep_k,
                fuzzy_distance: req.fts_fuzzy_distance,
            },
        )?;
        if fts_meta.relation != req.relation {
            return Err(CoreError::InvalidArgument(format!(
                "hybrid search relation {:?} does not match fts_index {:?} relation {:?}",
                req.relation, fts_name, fts_meta.relation
            )));
        }
        if fts_meta.key_cols != req.key_cols {
            return Err(CoreError::InvalidArgument(format!(
                "hybrid search key_cols {:?} do not match fts_index {:?} key_cols {:?}",
                req.key_cols, fts_name, fts_meta.key_cols
            )));
        }
        if fts_res.index_rev > rev {
            if attempt < MAX_HYBRID_ATTEMPTS {
                continue;
            }
            return Err(CoreError::Query(format!(
                "fts_index {fts_name:?} (rev {}) is newer than vector snapshot (rev {rev}); retry",
                fts_res.index_rev
            )));
        }
        break (rev, scored, Some(fts_res));
    };

    let Some(fts_res) = fts_opt else {
        let hits = scored
            .into_iter()
            .take(req.limit)
            .map(|(key, sim)| VectorHit {
                key,
                score: sim,
                vector_score: Some(sim),
                fts_score: None,
            })
            .collect();
        return Ok(SearchVectorsResult {
            rev,
            fts_index_rev: None,
            fts_stale: None,
            hits,
        });
    };

    struct FusedEntry {
        key: Vec<Value>,
        rrf: f64,
        vector_score: Option<f64>,
        fts_score: Option<f64>,
    }

    let mut by_key: HashMap<String, FusedEntry> = HashMap::new();
    for (rank0, (key, sim)) in scored.into_iter().enumerate() {
        let kj = canonical_json(&Value::Array(key.clone()))?;
        let rrf_add = 1.0 / (req.rrf_k + (rank0 as f64) + 1.0);
        by_key.insert(
            kj,
            FusedEntry {
                key,
                rrf: rrf_add,
                vector_score: Some(sim),
                fts_score: None,
            },
        );
    }
    for (rank0, hit) in fts_res.hits.into_iter().enumerate() {
        let kj = canonical_json(&Value::Array(hit.key.clone()))?;
        let rrf_add = 1.0 / (req.rrf_k + (rank0 as f64) + 1.0);
        by_key
            .entry(kj)
            .and_modify(|e| {
                e.rrf += rrf_add;
                e.fts_score = Some(hit.score);
            })
            .or_insert(FusedEntry {
                key: hit.key,
                rrf: rrf_add,
                vector_score: None,
                fts_score: Some(hit.score),
            });
    }

    let mut fused: Vec<FusedEntry> = by_key.into_values().collect();
    fused.sort_by(|a, b| {
        b.rrf.total_cmp(&a.rrf).then_with(|| {
            canonical_json(&Value::Array(a.key.clone()))
                .unwrap_or_default()
                .cmp(&canonical_json(&Value::Array(b.key.clone())).unwrap_or_default())
        })
    });
    fused.truncate(req.limit);

    let hits = fused
        .into_iter()
        .map(|e| VectorHit {
            key: e.key,
            score: e.rrf,
            vector_score: e.vector_score,
            fts_score: e.fts_score,
        })
        .collect();

    Ok(SearchVectorsResult {
        rev,
        fts_index_rev: Some(fts_res.index_rev),
        fts_stale: Some(fts_res.index_rev < rev),
        hits,
    })
}
