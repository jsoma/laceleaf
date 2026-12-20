use std::collections::BTreeMap;

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{CoreError, CoreResult};
use crate::identity::{
    canonical_json, citation_ref, digest, location_from_fixture_args, validate_plugin_kind,
    CitationOptions,
};
use crate::schema::{bump_head_rev, now_iso, RelationKind};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct KeyConflict {
    pub key: Value,
    pub expected_unit_ref: Option<String>,
    pub actual_unit_ref: Option<String>,
    pub actual_row: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedUnitRefPair(pub Value, pub Option<String>);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteMutableRequest {
    pub relation: String,
    #[serde(default)]
    pub key: Option<Vec<String>>,
    #[serde(default)]
    pub rows: Vec<Map<String, Value>>,
    #[serde(default)]
    pub partial: bool,
    #[serde(default)]
    pub delete_keys: Vec<Value>,
    #[serde(default)]
    pub expected_unit_refs: Vec<ExpectedUnitRefPair>,
    #[serde(default)]
    pub overwrite: bool,
    #[serde(default)]
    pub reviewer: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteMutableResult {
    pub applied: usize,
    pub deleted: usize,
    pub conflicts: Vec<KeyConflict>,
    pub rev: i64,
    pub unit_refs: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverrideInput {
    pub target_relation: String,
    pub subject_key: Value,
    pub field: String,
    /// `None` deletes the override; `Some(val)` sets the field value (including `Value::Null`).
    pub value: Option<Value>,
    #[serde(default)]
    pub reviewer: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteOverridesRequest {
    pub overrides: Vec<OverrideInput>,
    #[serde(default)]
    pub expected_unit_refs: Vec<ExpectedUnitRefPair>,
    #[serde(default)]
    pub overwrite: bool,
    #[serde(default)]
    pub reviewer: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteOverridesResult {
    pub applied: usize,
    pub deleted: usize,
    pub conflicts: Vec<KeyConflict>,
    pub rev: i64,
    pub unit_refs: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitationInput {
    pub unit_ref: String,
    pub kind: String,
    #[serde(default = "default_one")]
    pub version: i64,
    /// Canonical JSON object for `OpaqueLocation` or structured location payload.
    #[serde(default)]
    pub payload: Value,
    /// Optional fixture-style args for built-ins (`WholeUnit`, `WholeFile`, `TextSpan`, `Box`, `TimeRange`, `OpaqueLocation`).
    #[serde(default)]
    pub args: Option<Vec<Value>>,
    #[serde(default)]
    pub citation_ref: Option<String>,
    #[serde(default)]
    pub quote: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub meta: Option<Value>,
}

fn default_one() -> i64 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteCitationsResult {
    pub written: usize,
    pub citation_refs: Vec<String>,
    pub rev: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewInput {
    pub layer: String,
    pub target: String,
    pub reviewer: String,
    #[serde(default)]
    pub aspect: String,
    pub verdict: String,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub expected_results_sig: String,
    #[serde(default)]
    pub reviewed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteReviewsResult {
    pub written: usize,
    pub rev: i64,
}

pub fn normalize_key_value(raw: &Value, expected_len: usize) -> CoreResult<Value> {
    let arr = match raw {
        Value::Array(a) => a.clone(),
        scalar if expected_len == 1 => vec![scalar.clone()],
        _ => {
            return Err(CoreError::InvalidArgument(format!(
                "key must be an array of length {expected_len}, got {raw}"
            )))
        }
    };
    if arr.len() != expected_len {
        return Err(CoreError::InvalidArgument(format!(
            "key length mismatch: expected {expected_len}, got {}",
            arr.len()
        )));
    }
    Ok(Value::Array(arr))
}

pub fn extract_row_key(row: &Map<String, Value>, key_cols: &[String]) -> CoreResult<Value> {
    if key_cols.is_empty() {
        return Err(CoreError::InvalidArgument(
            "relation has no key columns".into(),
        ));
    }
    let mut vals = Vec::with_capacity(key_cols.len());
    for col in key_cols {
        let v = row.get(col).cloned().ok_or_else(|| {
            CoreError::InvalidArgument(format!("row missing required key column {col:?}"))
        })?;
        vals.push(v);
    }
    Ok(Value::Array(vals))
}

pub fn make_unit_ref(relation: &str, key_json: &str, rev: i64) -> CoreResult<String> {
    let entity = digest(
        &[
            Value::String(relation.to_string()),
            Value::String(key_json.to_string()),
        ],
        6,
    )?;
    Ok(format!("{relation}:{entity}.{rev}"))
}

fn load_relation_key_cols(
    tx: &Transaction<'_>,
    relation: &str,
    expected_kind: RelationKind,
) -> CoreResult<Vec<String>> {
    let row: Option<(String, String)> = tx
        .query_row(
            "SELECT kind, key_cols_json FROM relations WHERE name = ?1",
            [relation],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    let (kind_s, key_cols_json) = row
        .ok_or_else(|| CoreError::NotFound(format!("relation {relation:?} not found")))?;
    let kind = RelationKind::parse(&kind_s)?;
    if kind != expected_kind {
        return Err(CoreError::InvalidArgument(format!(
            "relation {relation:?} has kind {:?}, expected {:?}",
            kind, expected_kind
        )));
    }
    let key_cols: Vec<String> = serde_json::from_str(&key_cols_json)?;
    if key_cols.is_empty() {
        return Err(CoreError::InvalidArgument(format!(
            "relation {relation:?} must declare at least one key column"
        )));
    }
    Ok(key_cols)
}

pub fn write_mutable_in_tx(
    tx: &Transaction<'_>,
    req: &WriteMutableRequest,
    bump_rev: bool,
) -> CoreResult<WriteMutableResult> {
    let key_cols = load_relation_key_cols(tx, &req.relation, RelationKind::Mutable)?;
    if let Some(declared_key) = &req.key {
        if declared_key != &key_cols {
            return Err(CoreError::InvalidArgument(format!(
                "key mismatch for relation {:?}: got {:?}, declared {:?}",
                req.relation, declared_key, key_cols
            )));
        }
    }
    let mut expected_map: BTreeMap<String, Option<String>> = BTreeMap::new();
    for ExpectedUnitRefPair(k, exp) in &req.expected_unit_refs {
        let norm_k = normalize_key_value(k, key_cols.len())?;
        expected_map.insert(canonical_json(&norm_k)?, exp.clone());
    }

    // Collect all touched keys in deterministic order.
    let mut touched_upserts: Vec<(String, Value, Map<String, Value>)> = Vec::new();
    for row in &req.rows {
        let kv = extract_row_key(row, &key_cols)?;
        let kj = canonical_json(&kv)?;
        touched_upserts.push((kj, kv, row.clone()));
    }
    let mut touched_deletes: Vec<(String, Value)> = Vec::new();
    for dk in &req.delete_keys {
        let kv = normalize_key_value(dk, key_cols.len())?;
        let kj = canonical_json(&kv)?;
        touched_deletes.push((kj, kv));
    }

    let mut conflicts = Vec::new();
    let check_key = |kj: &str, kv: &Value, conflicts: &mut Vec<KeyConflict>| -> CoreResult<()> {
        if req.overwrite {
            return Ok(());
        }
        let exp = expected_map.get(kj).ok_or_else(|| {
            CoreError::InvalidArgument(format!(
                "missing expected_unit_refs entry for key {kj} (pass overwrite: true to bypass)"
            ))
        })?;
        let cur: Option<(String, String, i64)> = tx
            .query_row(
                "SELECT unit_ref, row_json, deleted FROM mutable_rows WHERE relation = ?1 AND key_json = ?2",
                rusqlite::params![&req.relation, kj],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let (actual_ref, actual_row) = match cur {
            Some((uref, rjson, deleted)) if deleted == 0 => {
                (Some(uref), Some(serde_json::from_str::<Value>(&rjson)?))
            }
            _ => (None, None),
        };
        if &actual_ref != exp {
            conflicts.push(KeyConflict {
                key: kv.clone(),
                expected_unit_ref: exp.clone(),
                actual_unit_ref: actual_ref,
                actual_row,
            });
        }
        Ok(())
    };

    for (kj, kv, _) in &touched_upserts {
        check_key(kj, kv, &mut conflicts)?;
    }
    for (kj, kv) in &touched_deletes {
        check_key(kj, kv, &mut conflicts)?;
    }

    if !conflicts.is_empty() {
        let rev = crate::schema::current_head_rev(tx)?;
        return Ok(WriteMutableResult {
            applied: 0,
            deleted: 0,
            conflicts,
            rev,
            unit_refs: BTreeMap::new(),
        });
    }

    if touched_upserts.is_empty() && touched_deletes.is_empty() {
        let rev = crate::schema::current_head_rev(tx)?;
        return Ok(WriteMutableResult {
            applied: 0,
            deleted: 0,
            conflicts: Vec::new(),
            rev,
            unit_refs: BTreeMap::new(),
        });
    }

    let rev = if bump_rev {
        bump_head_rev(tx)?
    } else {
        crate::schema::current_head_rev(tx)?
    };
    let now = now_iso();
    let mut unit_refs = BTreeMap::new();

    for (kj, _, row) in &touched_upserts {
        let uref = make_unit_ref(&req.relation, kj, rev)?;
        let final_row = if req.partial {
            let existing: Option<(String, i64)> = tx
                .query_row(
                    "SELECT row_json, deleted FROM mutable_rows WHERE relation = ?1 AND key_json = ?2",
                    rusqlite::params![&req.relation, kj],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let mut merged = match existing {
                Some((rjson, deleted)) if deleted == 0 => {
                    serde_json::from_str::<Map<String, Value>>(&rjson)?
                }
                _ => Map::new(),
            };
            for (k, v) in row {
                merged.insert(k.clone(), v.clone());
            }
            merged
        } else {
            row.clone()
        };
        let row_json = canonical_json(&Value::Object(final_row))?;
        tx.execute(
            "INSERT INTO mutable_rows (relation, key_json, row_json, unit_ref, deleted, updated_rev, reviewer, updated_at)
             VALUES (?1, ?2, ?3, ?4, 0, ?5, ?6, ?7)
             ON CONFLICT(relation, key_json) DO UPDATE SET
               row_json = excluded.row_json,
               unit_ref = excluded.unit_ref,
               deleted = 0,
               updated_rev = excluded.updated_rev,
               reviewer = excluded.reviewer,
               updated_at = excluded.updated_at",
            rusqlite::params![&req.relation, kj, &row_json, &uref, rev, &req.reviewer, &now],
        )?;
        unit_refs.insert(kj.clone(), uref);
    }

    for (kj, _) in &touched_deletes {
        let uref = make_unit_ref(&req.relation, kj, rev)?;
        tx.execute(
            "INSERT INTO mutable_rows (relation, key_json, row_json, unit_ref, deleted, updated_rev, reviewer, updated_at)
             VALUES (?1, ?2, '{}', ?3, 1, ?4, ?5, ?6)
             ON CONFLICT(relation, key_json) DO UPDATE SET
               deleted = 1,
               unit_ref = excluded.unit_ref,
               updated_rev = excluded.updated_rev,
               reviewer = excluded.reviewer,
               updated_at = excluded.updated_at",
            rusqlite::params![&req.relation, kj, &uref, rev, &req.reviewer, &now],
        )?;
    }

    tx.execute(
        "UPDATE relations SET updated_rev = ?2 WHERE name = ?1",
        rusqlite::params![&req.relation, rev],
    )?;

    Ok(WriteMutableResult {
        applied: touched_upserts.len(),
        deleted: touched_deletes.len(),
        conflicts: Vec::new(),
        rev,
        unit_refs,
    })
}

pub fn write_mutable(
    conn: &mut Connection,
    req: &WriteMutableRequest,
) -> CoreResult<WriteMutableResult> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let res = write_mutable_in_tx(&tx, req, true)?;
    if res.conflicts.is_empty() {
        tx.commit()?;
    }
    Ok(res)
}

fn override_composite_key(target_relation: &str, subject_key_json: &str, field: &str) -> Value {
    Value::Array(vec![
        Value::String(target_relation.to_string()),
        serde_json::from_str(subject_key_json).unwrap_or(Value::String(subject_key_json.to_string())),
        Value::String(field.to_string()),
    ])
}

/// Apply overrides inside an existing SQLite `BEGIN IMMEDIATE` transaction (shared with `commit_bulk_parquet`).
/// When `conflicts` is non-empty, nothing was mutated in `tx` so the caller can roll back cleanly.
pub fn apply_overrides_in_tx(
    tx: &Transaction<'_>,
    req: &WriteOverridesRequest,
    rev: i64,
) -> CoreResult<WriteOverridesResult> {
    let mut expected_map: BTreeMap<String, Option<String>> = BTreeMap::new();
    for ExpectedUnitRefPair(k, exp) in &req.expected_unit_refs {
        expected_map.insert(canonical_json(k)?, exp.clone());
    }

    let mut prepared: Vec<(String, String, String, Value, Option<Value>, Option<String>)> =
        Vec::with_capacity(req.overrides.len());
    let mut conflicts = Vec::new();

    for ov in &req.overrides {
        let key_cols = load_relation_key_cols(tx, &ov.target_relation, RelationKind::Bulk)?;
        let norm_subj = normalize_key_value(&ov.subject_key, key_cols.len())?;
        let subj_json = canonical_json(&norm_subj)?;
        let full_key = override_composite_key(&ov.target_relation, &subj_json, &ov.field);
        let full_key_json = canonical_json(&full_key)?;
        let short_key_json = canonical_json(&Value::Array(vec![
            norm_subj.clone(),
            Value::String(ov.field.clone()),
        ]))?;

        if !req.overwrite {
            let exp = expected_map
                .get(&full_key_json)
                .or_else(|| expected_map.get(&short_key_json))
                .ok_or_else(|| {
                    CoreError::InvalidArgument(format!(
                        "missing expected_unit_refs entry for override {full_key_json} (pass overwrite: true to bypass)"
                    ))
                })?;
            let cur: Option<(String, String)> = tx
                .query_row(
                    "SELECT unit_ref, value_json FROM overrides
                     WHERE target_relation = ?1 AND subject_key_json = ?2 AND field = ?3",
                    rusqlite::params![&ov.target_relation, &subj_json, &ov.field],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let (actual_ref, actual_val) = match cur {
                Some((uref, vjson)) => (Some(uref), Some(serde_json::from_str::<Value>(&vjson)?)),
                None => (None, None),
            };
            if &actual_ref != exp {
                conflicts.push(KeyConflict {
                    key: full_key,
                    expected_unit_ref: exp.clone(),
                    actual_unit_ref: actual_ref,
                    actual_row: actual_val,
                });
                continue;
            }
        }
        let reviewer = ov.reviewer.clone().or_else(|| req.reviewer.clone());
        prepared.push((
            ov.target_relation.clone(),
            subj_json,
            ov.field.clone(),
            full_key,
            ov.value.clone(),
            reviewer,
        ));
    }

    if !conflicts.is_empty() {
        return Ok(WriteOverridesResult {
            applied: 0,
            deleted: 0,
            conflicts,
            rev: crate::schema::current_head_rev(tx)?,
            unit_refs: BTreeMap::new(),
        });
    }

    let now = now_iso();
    let mut applied = 0usize;
    let mut deleted = 0usize;
    let mut unit_refs = BTreeMap::new();

    for (rel, subj_json, field, full_key, val_opt, reviewer) in prepared {
        let full_key_json = canonical_json(&full_key)?;
        match val_opt {
            Some(val) => {
                let uref = make_unit_ref(&format!("_ov_{rel}"), &full_key_json, rev)?;
                let val_json = canonical_json(&val)?;
                tx.execute(
                    "INSERT INTO overrides (target_relation, subject_key_json, field, value_json, unit_ref, reviewer, updated_rev, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                     ON CONFLICT(target_relation, subject_key_json, field) DO UPDATE SET
                       value_json = excluded.value_json,
                       unit_ref = excluded.unit_ref,
                       reviewer = excluded.reviewer,
                       updated_rev = excluded.updated_rev,
                       updated_at = excluded.updated_at",
                    rusqlite::params![&rel, &subj_json, &field, &val_json, &uref, &reviewer, rev, &now],
                )?;
                unit_refs.insert(full_key_json, uref);
                applied += 1;
            }
            None => {
                tx.execute(
                    "DELETE FROM overrides WHERE target_relation = ?1 AND subject_key_json = ?2 AND field = ?3",
                    rusqlite::params![&rel, &subj_json, &field],
                )?;
                deleted += 1;
            }
        }
    }

    Ok(WriteOverridesResult {
        applied,
        deleted,
        conflicts: Vec::new(),
        rev,
        unit_refs,
    })
}

pub fn write_overrides(
    conn: &mut Connection,
    req: &WriteOverridesRequest,
) -> CoreResult<WriteOverridesResult> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let rev = if req.overrides.is_empty() {
        crate::schema::current_head_rev(&tx)?
    } else {
        bump_head_rev(&tx)?
    };
    let res = apply_overrides_in_tx(&tx, req, rev)?;
    if res.conflicts.is_empty() {
        tx.commit()?;
    }
    Ok(res)
}

pub fn normalize_citation_input(input: &CitationInput) -> CoreResult<(String, String, i64, String)> {
    let opts = CitationOptions {
        quote: input.quote.clone(),
        label: input.label.clone(),
        meta: input.meta.clone(),
    };
    if let Some(args) = &input.args {
        let loc = location_from_fixture_args(&input.kind, args)?;
        let cref = match &input.citation_ref {
            Some(c) => c.clone(),
            None => citation_ref(&input.unit_ref, &loc, &opts)?,
        };
        let (kind_str, version, payload_json) = match &loc {
            crate::identity::Location::OpaqueLocation {
                kind,
                version,
                payload,
            } => (kind.clone(), *version, canonical_json(payload)?),
            other => {
                let v = serde_json::to_value(other)?;
                (input.kind.clone(), input.version, canonical_json(&v)?)
            }
        };
        return Ok((cref, kind_str, version, payload_json));
    }

    // Structured payload path (supports built-ins and arbitrary plugin kinds via OpaqueLocation).
    let is_builtin = matches!(
        input.kind.as_str(),
        "WholeUnit" | "WholeFile" | "TextSpan" | "Box" | "TimeRange"
    );
    if !is_builtin {
        validate_plugin_kind(&input.kind)?;
        if input.version < 1 {
            return Err(CoreError::CitationMismatch(format!(
                "plugin location version must be >= 1, got {}",
                input.version
            )));
        }
        if !input.payload.is_object() {
            return Err(CoreError::CitationMismatch(
                "plugin citation payload must be a JSON object".into(),
            ));
        }
        let loc = crate::identity::Location::OpaqueLocation {
            kind: input.kind.clone(),
            version: input.version,
            payload: input.payload.clone(),
        };
        let cref = match &input.citation_ref {
            Some(c) => c.clone(),
            None => citation_ref(&input.unit_ref, &loc, &opts)?,
        };
        let payload_json = canonical_json(&input.payload)?;
        return Ok((cref, input.kind.clone(), input.version, payload_json));
    }

    let payload_obj = if input.payload.is_null() {
        Value::Object(Map::new())
    } else {
        input.payload.clone()
    };
    let payload_json = canonical_json(&payload_obj)?;
    let cref = match &input.citation_ref {
        Some(c) => c.clone(),
        None => {
            let mut tagged = payload_obj.as_object().cloned().unwrap_or_default();
            tagged.insert("kind".into(), Value::String(input.kind.clone()));
            let loc: crate::identity::Location = serde_json::from_value(Value::Object(tagged))
                .map_err(|e| CoreError::CitationMismatch(format!("invalid builtin location: {e}")))?;
            citation_ref(&input.unit_ref, &loc, &opts)?
        }
    };
    Ok((cref, input.kind.clone(), input.version, payload_json))
}

pub fn write_citations(
    conn: &mut Connection,
    citations: &[CitationInput],
) -> CoreResult<WriteCitationsResult> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let rev = if citations.is_empty() {
        crate::schema::current_head_rev(&tx)?
    } else {
        bump_head_rev(&tx)?
    };
    let mut refs = Vec::with_capacity(citations.len());
    for c in citations {
        let (cref, kind, version, payload_json) = normalize_citation_input(c)?;
        tx.execute(
            "INSERT INTO mutable_citations (citation_ref, unit_ref, kind, version, payload_json, quote, label, updated_rev)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(citation_ref) DO UPDATE SET
               unit_ref = excluded.unit_ref,
               kind = excluded.kind,
               version = excluded.version,
               payload_json = excluded.payload_json,
               quote = excluded.quote,
               label = excluded.label,
               updated_rev = excluded.updated_rev",
            rusqlite::params![
                &cref,
                &c.unit_ref,
                &kind,
                version,
                &payload_json,
                &c.quote,
                &c.label,
                rev
            ],
        )?;
        refs.push(cref);
    }
    tx.commit()?;
    Ok(WriteCitationsResult {
        written: refs.len(),
        citation_refs: refs,
        rev,
    })
}

pub fn write_reviews_in_tx(
    tx: &Transaction<'_>,
    reviews: &[ReviewInput],
    rev: i64,
) -> CoreResult<usize> {
    let now = now_iso();
    for r in reviews {
        let reviewed_at = r.reviewed_at.clone().unwrap_or_else(|| now.clone());
        tx.execute(
            "INSERT INTO reviews (layer, target, reviewer, aspect, verdict, note, expected_results_sig, reviewed_at, updated_rev)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(layer, target, reviewer, aspect) DO UPDATE SET
               verdict = excluded.verdict,
               note = excluded.note,
               expected_results_sig = excluded.expected_results_sig,
               reviewed_at = excluded.reviewed_at,
               updated_rev = excluded.updated_rev",
            rusqlite::params![
                &r.layer,
                &r.target,
                &r.reviewer,
                &r.aspect,
                &r.verdict,
                &r.note,
                &r.expected_results_sig,
                &reviewed_at,
                rev
            ],
        )?;
    }
    Ok(reviews.len())
}

pub fn write_reviews(conn: &mut Connection, reviews: &[ReviewInput]) -> CoreResult<WriteReviewsResult> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let rev = if reviews.is_empty() {
        crate::schema::current_head_rev(&tx)?
    } else {
        bump_head_rev(&tx)?
    };
    let written = write_reviews_in_tx(&tx, reviews, rev)?;
    tx.commit()?;
    Ok(WriteReviewsResult { written, rev })
}
