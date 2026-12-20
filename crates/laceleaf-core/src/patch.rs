use rusqlite::{Connection, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{CoreError, CoreResult};
use crate::mutable::{
    ExpectedUnitRefPair, KeyConflict, ReviewInput, WriteMutableRequest,
    check_mutable_conflicts_in_tx, write_mutable_in_tx, write_reviews_in_tx,
};
use crate::schema::{bump_head_rev, current_head_rev};

pub const PATCH_V2_FORMAT: &str = "laceleaf-patch@2";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchEditV2 {
    pub table: String,
    pub key: Vec<String>,
    #[serde(default)]
    pub rows: Vec<Map<String, Value>>,
    #[serde(default)]
    pub partial: bool,
    #[serde(default)]
    pub delete_keys: Vec<Value>,
    #[serde(default)]
    pub expected_unit_refs: Vec<ExpectedUnitRefPair>,
    #[serde(default)]
    pub reviewer: Option<String>,
    #[serde(default)]
    pub edited_at: Option<String>,
    #[serde(default)]
    pub overwrite: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchReviewV2 {
    pub layer: String,
    pub target: String,
    pub verdict: String,
    #[serde(default)]
    pub aspect: String,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub reviewer: Option<String>,
    #[serde(default)]
    pub reviewed_at: Option<String>,
    #[serde(default)]
    pub expected_results_sig: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchV2 {
    pub format: String,
    #[serde(default)]
    pub base_edition: Option<String>,
    #[serde(default)]
    pub reviewer: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub edits: Vec<PatchEditV2>,
    #[serde(default)]
    pub reviews: Vec<PatchReviewV2>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchEditConflict {
    pub table: String,
    pub conflicts: Vec<KeyConflict>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApplyPatchResult {
    pub applied_rows: usize,
    pub deleted_rows: usize,
    pub applied_reviews: usize,
    pub conflicts: Vec<PatchEditConflict>,
    pub rev: i64,
}

/// Apply a `laceleaf-patch@2` document atomically (with per-key `expected_unit_refs` checks
/// matching the live online rule). If any table edit reports conflicts, no edits are committed
/// and conflicts are returned cleanly.
pub fn apply_patch_v2(conn: &mut Connection, patch: &PatchV2) -> CoreResult<ApplyPatchResult> {
    if patch.format != PATCH_V2_FORMAT {
        return Err(CoreError::InvalidArgument(format!(
            "unsupported patch format {:?}, expected {:?}",
            patch.format, PATCH_V2_FORMAT
        )));
    }

    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

    // Pre-check all edits BEFORE bumping head_rev so conflicts return the true committed rev.
    let edit_reqs: Vec<WriteMutableRequest> = patch
        .edits
        .iter()
        .map(|edit| WriteMutableRequest {
            relation: edit.table.clone(),
            key: Some(edit.key.clone()),
            rows: edit.rows.clone(),
            partial: edit.partial,
            delete_keys: edit.delete_keys.clone(),
            expected_unit_refs: edit.expected_unit_refs.clone(),
            overwrite: edit.overwrite,
            reviewer: edit.reviewer.clone().or_else(|| patch.reviewer.clone()),
        })
        .collect();

    let mut all_conflicts = Vec::new();
    for req in &edit_reqs {
        let conflicts = check_mutable_conflicts_in_tx(&tx, req)?;
        if !conflicts.is_empty() {
            all_conflicts.push(PatchEditConflict {
                table: req.relation.clone(),
                conflicts,
            });
        }
    }

    if !all_conflicts.is_empty() {
        let cur_rev = current_head_rev(&tx)?;
        return Ok(ApplyPatchResult {
            applied_rows: 0,
            deleted_rows: 0,
            applied_reviews: 0,
            conflicts: all_conflicts,
            rev: cur_rev,
        });
    }

    let has_work = edit_reqs
        .iter()
        .any(|r| !r.rows.is_empty() || !r.delete_keys.is_empty())
        || !patch.reviews.is_empty();
    let rev = if has_work {
        bump_head_rev(&tx)?
    } else {
        current_head_rev(&tx)?
    };

    let mut applied_rows = 0usize;
    let mut deleted_rows = 0usize;
    for req in &edit_reqs {
        let res = write_mutable_in_tx(&tx, req, false)?;
        applied_rows += res.applied;
        deleted_rows += res.deleted;
    }

    let review_inputs: Vec<ReviewInput> = patch
        .reviews
        .iter()
        .map(|r| ReviewInput {
            layer: r.layer.clone(),
            target: r.target.clone(),
            reviewer: r
                .reviewer
                .clone()
                .or_else(|| patch.reviewer.clone())
                .unwrap_or_else(|| "anonymous".to_string()),
            aspect: r.aspect.clone(),
            verdict: r.verdict.clone(),
            note: r.note.clone(),
            expected_results_sig: r.expected_results_sig.clone(),
            reviewed_at: r.reviewed_at.clone(),
        })
        .collect();
    let applied_reviews = write_reviews_in_tx(&tx, &review_inputs, rev)?;
    tx.commit()?;

    Ok(ApplyPatchResult {
        applied_rows,
        deleted_rows,
        applied_reviews,
        conflicts: Vec::new(),
        rev,
    })
}
