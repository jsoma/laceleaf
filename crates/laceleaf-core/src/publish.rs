use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::blobs::{blob_abs_path, blob_rel_path};
use crate::error::CoreResult;
use crate::query::QueryEngine;
use crate::Bucket;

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

/// Export a static edition at one revision: every relation as live SQL sees it, saved views, and blobs.
pub fn publish_edition(bucket: &Bucket, req: &PublishEditionRequest) -> CoreResult<PublishEditionResult> {
    let out_dir = PathBuf::from(&req.out_dir);
    let export = QueryEngine::open(bucket)?.export(bucket, &out_dir)?;

    let mut blobs_copied = 0usize;
    if req.include_blobs {
        for sha in &export.blob_shas {
            let src = blob_abs_path(bucket.path(), sha)?;
            if src.exists() {
                let dst = out_dir.join(blob_rel_path(sha)?);
                if let Some(p) = dst.parent() {
                    fs::create_dir_all(p)?;
                }
                fs::copy(&src, &dst)?;
                blobs_copied += 1;
            }
        }
    }

    let mut tables = Map::new();
    for t in &export.tables {
        let mut entry = serde_json::json!({"path": t.path, "kind": t.kind, "rows": t.rows});
        if !t.key_cols.is_empty() {
            entry["key_cols"] = serde_json::json!(t.key_cols);
        }
        tables.insert(t.name.clone(), entry);
    }
    let views: Map<String, Value> =
        export.views.iter().map(|(n, sql)| (n.clone(), Value::String(sql.clone()))).collect();
    let manifest = serde_json::json!({
        "format": "laceleaf-edition@core-v1",
        "edition_id": req.edition_id.clone().unwrap_or_else(|| format!("rev-{}", export.rev)),
        "rev": export.rev,
        "tables": tables,
        "views": views,
        "view_order": export.views.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
    });
    let manifest_path = out_dir.join("manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;

    Ok(PublishEditionResult {
        out_dir: out_dir.to_string_lossy().into_owned(),
        rev: export.rev,
        tables: export.tables.iter().filter(|t| t.kind != "system").map(|t| t.name.clone()).collect(),
        views: export.views.into_iter().map(|(n, _)| n).collect(),
        blobs_copied,
        manifest_path: manifest_path.to_string_lossy().into_owned(),
    })
}
