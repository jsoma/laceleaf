use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};

use crate::error::CoreResult;
use crate::schema::{bump_head_rev, now_iso};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerCandidate {
    pub unit_id: String,
    pub input_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerPendingResult {
    pub pending: Vec<String>,
    pub settled: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcceptChangesEntry {
    pub unit_id: String,
    pub new_input_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcceptChangesResult {
    pub accepted: usize,
    pub rev: i64,
}

/// Return which candidate units need to run given explicit `tool_version` and `settings_hash`.
/// A unit is settled when `status == 'ok'`, `tool_version` and `settings_hash` match,
/// and `input_hash` matches either `produced_input_hash` or `accepted_input_hash`.
pub fn ledger_pending(
    conn: &Connection,
    layer: &str,
    tool_version: &str,
    settings_hash: &str,
    candidates: &[LedgerCandidate],
) -> CoreResult<LedgerPendingResult> {
    let mut stmt = conn.prepare(
        "SELECT produced_input_hash, accepted_input_hash, tool_version, settings_hash, status
         FROM unit_ledger WHERE layer = ?1 AND unit_id = ?2",
    )?;
    let mut pending = Vec::new();
    let mut settled = Vec::new();
    for cand in candidates {
        let row: Option<(String, Option<String>, String, String, String)> = stmt
            .query_row(rusqlite::params![layer, &cand.unit_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })
            .optional()?;
        let is_settled = match row {
            Some((prod_h, acc_h, tv, sh, status)) => {
                status == "ok"
                    && tv == tool_version
                    && sh == settings_hash
                    && (prod_h == cand.input_hash
                        || acc_h.as_deref() == Some(cand.input_hash.as_str()))
            }
            None => false,
        };
        if is_settled {
            settled.push(cand.unit_id.clone());
        } else {
            pending.push(cand.unit_id.clone());
        }
    }
    Ok(LedgerPendingResult { pending, settled })
}

/// Accept a newer source input hash without rerunning. Preserves `produced_input_hash`,
/// `tool_version`, and `retained_blobs` so existing citations stay openable after GC.
pub fn ledger_accept_changes(
    conn: &mut Connection,
    layer: &str,
    entries: &[AcceptChangesEntry],
) -> CoreResult<AcceptChangesResult> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let now = now_iso();
    let mut accepted = 0usize;
    for entry in entries {
        let n = tx.execute(
            "UPDATE unit_ledger
             SET accepted_input_hash = ?3, updated_at = ?4
             WHERE layer = ?1 AND unit_id = ?2 AND status = 'ok'",
            rusqlite::params![layer, &entry.unit_id, &entry.new_input_hash, &now],
        )?;
        accepted += n;
    }
    let rev = if accepted > 0 {
        bump_head_rev(&tx)?
    } else {
        crate::schema::current_head_rev(&tx)?
    };
    tx.commit()?;
    Ok(AcceptChangesResult { accepted, rev })
}
