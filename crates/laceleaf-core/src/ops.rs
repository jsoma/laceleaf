use std::path::Path;

use serde_json::Value;

use crate::Bucket;
use crate::bulk::{CommitBulkRequest, DefineRelationRequest};
use crate::error::{CoreError, CoreResult};
use crate::identity::handle_identity_op;
use crate::ledger::{AcceptChangesEntry, LedgerCandidate};
use crate::mutable::{CitationInput, ReviewInput, WriteMutableRequest, WriteOverridesRequest};
use crate::patch::PatchV2;
use crate::publish::PublishEditionRequest;
use crate::search::{BuildFtsIndexRequest, SearchFtsRequest, SearchVectorsRequest};

/// Unified JSON dispatcher behind `ll_call(handle, op_json, in_bytes, in_len, ...)`.
pub fn dispatch(bucket: &Bucket, op_json: &str, in_bytes: Option<&[u8]>) -> CoreResult<Value> {
    let req: Value = serde_json::from_str(op_json)?;
    let op = req.get("op").and_then(|v| v.as_str()).ok_or_else(|| {
        CoreError::InvalidArgument("op_json must include string field 'op'".into())
    })?;

    match op {
        "identity" => handle_identity_op(&req),
        "put_blob" => {
            let bytes = match in_bytes {
                Some(b) => b.to_vec(),
                None => {
                    if let Some(text) = req.get("text").and_then(|v| v.as_str()) {
                        text.as_bytes().to_vec()
                    } else if let Some(hex_s) = req.get("hex").and_then(|v| v.as_str()) {
                        hex::decode(hex_s).map_err(|e| {
                            CoreError::InvalidArgument(format!("invalid hex in put_blob: {e}"))
                        })?
                    } else {
                        return Err(CoreError::InvalidArgument(
                            "put_blob requires in_bytes, 'text', or 'hex'".into(),
                        ));
                    }
                }
            };
            let mime = req.get("mime").and_then(|v| v.as_str());
            let res = bucket.put_blob(&bytes, mime)?;
            Ok(serde_json::to_value(res)?)
        }
        "read_blob" => {
            let sha = req
                .get("sha256")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CoreError::InvalidArgument("read_blob requires 'sha256'".into()))?;
            let bytes = bucket.read_blob(sha)?;
            Ok(serde_json::json!({
                "sha256": sha,
                "size_bytes": bytes.len(),
                "hex": hex::encode(&bytes),
            }))
        }
        "sync_folder" => {
            let folder = req.get("folder").and_then(|v| v.as_str()).ok_or_else(|| {
                CoreError::InvalidArgument("sync_folder requires 'folder'".into())
            })?;
            let res = bucket.sync_folder(Path::new(folder))?;
            Ok(serde_json::to_value(res)?)
        }
        "define_relation" => {
            let parsed: DefineRelationRequest = serde_json::from_value(req)?;
            let rev = bucket.define_relation(&parsed)?;
            Ok(serde_json::json!({ "rev": rev }))
        }
        "commit_bulk_parquet" => {
            let parsed: CommitBulkRequest = serde_json::from_value(req)?;
            let res = bucket.commit_bulk_parquet_ipc(&parsed, in_bytes)?;
            Ok(serde_json::to_value(res)?)
        }
        "compact_bulk" => {
            let relation = req
                .get("relation")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    CoreError::InvalidArgument("compact_bulk requires 'relation'".into())
                })?;
            let res = bucket.compact_bulk(relation)?;
            Ok(serde_json::to_value(res)?)
        }
        "write_mutable" => {
            let parsed: WriteMutableRequest = serde_json::from_value(req)?;
            let res = bucket.write_mutable(&parsed)?;
            Ok(serde_json::to_value(res)?)
        }
        "write_override" => {
            let parsed: WriteOverridesRequest = serde_json::from_value(req)?;
            let res = bucket.write_overrides(&parsed)?;
            Ok(serde_json::to_value(res)?)
        }
        "ledger_pending" => {
            let layer = req.get("layer").and_then(|v| v.as_str()).ok_or_else(|| {
                CoreError::InvalidArgument("ledger_pending requires 'layer'".into())
            })?;
            let tool_version = req
                .get("tool_version")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    CoreError::InvalidArgument("ledger_pending requires 'tool_version'".into())
                })?;
            let settings_hash = req
                .get("settings_hash")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let candidates: Vec<LedgerCandidate> = match req.get("candidates") {
                Some(v) => serde_json::from_value(v.clone())?,
                None => Vec::new(),
            };
            let res = bucket.ledger_pending(layer, tool_version, settings_hash, &candidates)?;
            Ok(serde_json::to_value(res)?)
        }
        "ledger_accept_changes" => {
            let layer = req.get("layer").and_then(|v| v.as_str()).ok_or_else(|| {
                CoreError::InvalidArgument("ledger_accept_changes requires 'layer'".into())
            })?;
            let entries: Vec<AcceptChangesEntry> = match req.get("entries") {
                Some(v) => serde_json::from_value(v.clone())?,
                None => Vec::new(),
            };
            let res = bucket.ledger_accept_changes(layer, &entries)?;
            Ok(serde_json::to_value(res)?)
        }
        "write_citations" => {
            let citations: Vec<CitationInput> = match req.get("citations") {
                Some(v) => serde_json::from_value(v.clone())?,
                None => Vec::new(),
            };
            let res = bucket.write_citations(&citations)?;
            Ok(serde_json::to_value(res)?)
        }
        "write_reviews" => {
            let reviews: Vec<ReviewInput> = match req.get("reviews") {
                Some(v) => serde_json::from_value(v.clone())?,
                None => Vec::new(),
            };
            let res = bucket.write_reviews(&reviews)?;
            Ok(serde_json::to_value(res)?)
        }
        "apply_patch_v2" => {
            let patch_val = req.get("patch").cloned().unwrap_or(req);
            let patch: PatchV2 = serde_json::from_value(patch_val)?;
            let res = bucket.apply_patch_v2(&patch)?;
            Ok(serde_json::to_value(res)?)
        }
        "publish_edition" => {
            let parsed: PublishEditionRequest = serde_json::from_value(req)?;
            let res = bucket.publish_edition(&parsed)?;
            Ok(serde_json::to_value(res)?)
        }
        "build_fts_index" => {
            let parsed: BuildFtsIndexRequest = serde_json::from_value(req)?;
            let res = bucket.build_fts_index(&parsed)?;
            Ok(serde_json::to_value(res)?)
        }
        "search_fts" => {
            let parsed: SearchFtsRequest = serde_json::from_value(req)?;
            let res = bucket.search_fts(&parsed)?;
            Ok(serde_json::to_value(res)?)
        }
        "search_vectors" => {
            let parsed: SearchVectorsRequest = serde_json::from_value(req)?;
            let res = bucket.search_vectors(&parsed)?;
            Ok(serde_json::to_value(res)?)
        }
        "gc" => {
            let res = bucket.gc()?;
            Ok(serde_json::to_value(res)?)
        }
        "snapshot_meta" => {
            let (_guard, snap) = bucket.open_snapshot()?;
            Ok(serde_json::to_value(snap)?)
        }
        other => Err(CoreError::InvalidArgument(format!("unknown op: {other:?}"))),
    }
}
