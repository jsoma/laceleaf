pub mod blobs;
pub mod bulk;
pub mod error;
pub mod gc;
pub mod identity;
pub mod ledger;
pub mod lock;
pub mod mutable;
pub mod ops;
pub mod patch;
pub mod publish;
pub mod query;
pub mod schema;
pub mod search;
pub mod snapshot;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{Connection, OpenFlags, TransactionBehavior};
use serde_json::Value;

use crate::blobs::{PutBlobResult, SyncFolderResult};
use crate::bulk::{CommitBulkRequest, CommitBulkResult, CompactBulkResult, DefineRelationRequest};
use crate::error::{CoreError, CoreResult};
use crate::gc::GcResult;
use crate::ledger::{
    AcceptChangesEntry, AcceptChangesResult, LedgerCandidate, LedgerPendingResult,
};
use crate::lock::{GcLock, SharedGcGuard};
use crate::mutable::{
    CitationInput, ReviewInput, WriteCitationsResult, WriteMutableRequest, WriteMutableResult,
    WriteOverridesRequest, WriteOverridesResult, WriteReviewsResult,
};
use crate::patch::{ApplyPatchResult, PatchV2};
use crate::publish::{PublishEditionRequest, PublishEditionResult};
use crate::schema::{configure_connection, initialize_database};
use crate::search::{
    BuildFtsIndexRequest, BuildFtsIndexResult, SearchFtsRequest, SearchFtsResult,
    SearchVectorsRequest, SearchVectorsResult,
};
use crate::snapshot::{CatalogSnapshot, read_snapshot};

/// Thread-safe handle to a Laceleaf Option B bucket (`project.sqlite` + Parquet parts + blobs).
pub struct Bucket {
    dir: PathBuf,
    read_only: bool,
    gc_lock: GcLock,
    conn: Mutex<Connection>,
}

impl Bucket {
    /// Open or create a read-write bucket at `dir`.
    pub fn open(dir: impl AsRef<Path>) -> CoreResult<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let gc_lock = GcLock::ensure(&dir)?;
        let db_path = dir.join("project.sqlite");
        let mut conn = Connection::open(&db_path)?;
        configure_connection(&conn, false)?;
        initialize_database(&mut conn)?;
        Ok(Self {
            dir,
            read_only: false,
            gc_lock,
            conn: Mutex::new(conn),
        })
    }

    /// Open an existing bucket in read-only mode (fails closed if `PRAGMA user_version > 3`).
    pub fn open_read_only(dir: impl AsRef<Path>) -> CoreResult<Self> {
        let dir = dir.as_ref().to_path_buf();
        let db_path = dir.join("project.sqlite");
        if !db_path.exists() {
            return Err(CoreError::NotFound(format!(
                "bucket database not found at {}",
                db_path.display()
            )));
        }
        let gc_lock = GcLock::open_existing(&dir)?;
        let conn = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        configure_connection(&conn, true)?;
        Ok(Self {
            dir,
            read_only: true,
            gc_lock,
            conn: Mutex::new(conn),
        })
    }

    pub fn path(&self) -> &Path {
        &self.dir
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn gc_lock(&self) -> &GcLock {
        &self.gc_lock
    }

    fn require_rw(&self) -> CoreResult<()> {
        if self.read_only {
            return Err(CoreError::ReadOnly(
                "cannot mutate a bucket opened in read-only mode".into(),
            ));
        }
        Ok(())
    }

    fn lock_conn(&self) -> CoreResult<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| CoreError::Internal("sqlite connection mutex poisoned".into()))
    }

    /// Acquire `LOCK_SH` on `pins/gc.lock` and capture a single-revision `CatalogSnapshot`
    /// from one SQLite `BEGIN DEFERRED` transaction. Hold the returned `SharedGcGuard` until
    /// all Parquet reads / Arrow query streams built from this snapshot have closed.
    pub fn open_snapshot(&self) -> CoreResult<(SharedGcGuard, CatalogSnapshot)> {
        let guard = self.gc_lock.acquire_shared()?;
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let snap = read_snapshot(&tx, &self.dir)?;
        drop(tx);
        Ok((guard, snap))
    }

    /// `open_snapshot`, reading only the row-level tables `select` asks for.
    pub fn open_snapshot_for(
        &self,
        select: impl FnOnce(&[snapshot::RelationMeta], &[String]) -> snapshot::Want,
    ) -> CoreResult<(SharedGcGuard, CatalogSnapshot)> {
        let guard = self.gc_lock.acquire_shared()?;
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let snap = snapshot::read_snapshot_for(&tx, &self.dir, select)?;
        drop(tx);
        Ok((guard, snap))
    }

    /// Unified JSON op entrypoint matching `ll_call`.
    pub fn call(&self, op_json: &str, in_bytes: Option<&[u8]>) -> CoreResult<Value> {
        ops::dispatch(self, op_json, in_bytes)
    }

    pub fn put_blob(&self, bytes: &[u8], mime: Option<&str>) -> CoreResult<PutBlobResult> {
        self.require_rw()?;
        blobs::put_blob(&self.conn, &self.dir, bytes, mime)
    }

    pub fn read_blob(&self, sha256: &str) -> CoreResult<Vec<u8>> {
        blobs::read_blob(&self.dir, sha256)
    }

    pub fn sync_folder(&self, folder: &Path) -> CoreResult<SyncFolderResult> {
        self.require_rw()?;
        blobs::sync_folder(&self.conn, &self.dir, folder)
    }

    pub fn define_relation(&self, req: &DefineRelationRequest) -> CoreResult<i64> {
        self.require_rw()?;
        let mut conn = self.lock_conn()?;
        bulk::define_relation(&mut conn, req)
    }

    pub fn commit_bulk_parquet(&self, req: &CommitBulkRequest) -> CoreResult<CommitBulkResult> {
        self.commit_bulk_parquet_ipc(req, None)
    }

    pub fn commit_bulk_parquet_ipc(
        &self,
        req: &CommitBulkRequest,
        ipc_bytes: Option<&[u8]>,
    ) -> CoreResult<CommitBulkResult> {
        self.require_rw()?;
        bulk::commit_bulk_parquet(&self.conn, &self.dir, &self.gc_lock, req, ipc_bytes)
    }

    pub fn compact_bulk(&self, relation: &str) -> CoreResult<CompactBulkResult> {
        self.require_rw()?;
        bulk::compact_bulk(&self.conn, &self.dir, &self.gc_lock, relation)
    }

    pub fn write_mutable(&self, req: &WriteMutableRequest) -> CoreResult<WriteMutableResult> {
        self.require_rw()?;
        let mut conn = self.lock_conn()?;
        mutable::write_mutable(&mut conn, req)
    }

    pub fn write_overrides(&self, req: &WriteOverridesRequest) -> CoreResult<WriteOverridesResult> {
        self.require_rw()?;
        let mut conn = self.lock_conn()?;
        mutable::write_overrides(&mut conn, req)
    }

    pub fn write_citations(&self, citations: &[CitationInput]) -> CoreResult<WriteCitationsResult> {
        self.require_rw()?;
        let mut conn = self.lock_conn()?;
        mutable::write_citations(&mut conn, citations)
    }

    pub fn write_reviews(&self, reviews: &[ReviewInput]) -> CoreResult<WriteReviewsResult> {
        self.require_rw()?;
        let mut conn = self.lock_conn()?;
        mutable::write_reviews(&mut conn, reviews)
    }

    pub fn ledger_pending(
        &self,
        layer: &str,
        tool_version: &str,
        settings_hash: &str,
        candidates: &[LedgerCandidate],
    ) -> CoreResult<LedgerPendingResult> {
        let conn = self.lock_conn()?;
        ledger::ledger_pending(&conn, layer, tool_version, settings_hash, candidates)
    }

    pub fn ledger_accept_changes(
        &self,
        layer: &str,
        entries: &[AcceptChangesEntry],
    ) -> CoreResult<AcceptChangesResult> {
        self.require_rw()?;
        let mut conn = self.lock_conn()?;
        ledger::ledger_accept_changes(&mut conn, layer, entries)
    }

    pub fn apply_patch_v2(&self, patch: &PatchV2) -> CoreResult<ApplyPatchResult> {
        self.require_rw()?;
        let mut conn = self.lock_conn()?;
        patch::apply_patch_v2(&mut conn, patch)
    }

    pub fn publish_edition(&self, req: &PublishEditionRequest) -> CoreResult<PublishEditionResult> {
        publish::publish_edition(self, req)
    }

    pub fn build_fts_index(&self, req: &BuildFtsIndexRequest) -> CoreResult<BuildFtsIndexResult> {
        search::build_fts_index(self, req)
    }

    pub fn search_fts(&self, req: &SearchFtsRequest) -> CoreResult<SearchFtsResult> {
        search::search_fts(self, req)
    }

    pub fn search_vectors(&self, req: &SearchVectorsRequest) -> CoreResult<SearchVectorsResult> {
        search::search_vectors(self, req)
    }

    pub fn gc(&self) -> CoreResult<GcResult> {
        self.require_rw()?;
        gc::gc(&self.conn, &self.dir, &self.gc_lock)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bulk::{BulkCitationRow, BulkLedgerEntry};
    use crate::mutable::{ExpectedUnitRefPair, OverrideInput};
    use crate::schema::{CITATIONS_BULK_RELATION, ColSpec, RelationKind};
    use serde_json::{Map, json};
    use std::collections::HashMap;

    fn mk_labels_relation(b: &Bucket) {
        b.define_relation(&DefineRelationRequest {
            name: "labels".into(),
            kind: RelationKind::Mutable,
            key_cols: vec!["page".into(), "code".into()],
            schema: vec![
                ColSpec {
                    name: "page".into(),
                    col_type: "BIGINT".into(),
                    nullable: false,
                },
                ColSpec {
                    name: "code".into(),
                    col_type: "VARCHAR".into(),
                    nullable: false,
                },
                ColSpec {
                    name: "label".into(),
                    col_type: "VARCHAR".into(),
                    nullable: true,
                },
            ],
            sql_def: None,
        })
        .unwrap();
    }

    #[test]
    fn user_version_fail_closed_rw_and_ro() {
        let td = tempfile::tempdir().unwrap();
        {
            let _b = Bucket::open(td.path()).unwrap();
        }
        {
            let conn = Connection::open(td.path().join("project.sqlite")).unwrap();
            conn.pragma_update(None, "user_version", 99i32).unwrap();
        }
        assert_eq!(
            Bucket::open(td.path()).err().unwrap().code(),
            "unsupported_version"
        );
        assert_eq!(
            Bucket::open_read_only(td.path()).err().unwrap().code(),
            "unsupported_version"
        );
    }

    #[test]
    fn golden_patch_v2_and_alice_bob_conflicts() {
        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();
        mk_labels_relation(&b);

        // Seed [7, "old"] so its unit_ref matches the fixture precondition (or check conflict first).
        let fixture_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/patch_v2.json");
        let patch_raw = fs::read_to_string(&fixture_path).unwrap();
        let mut patch: PatchV2 = serde_json::from_str(&patch_raw).unwrap();

        // Initially [7, "old"] does not exist, so expecting "labels:1.0" MUST return a conflict.
        let conflict_res = b.apply_patch_v2(&patch).unwrap();
        assert_eq!(conflict_res.applied_rows, 0);
        assert_eq!(conflict_res.conflicts.len(), 1);
        assert_eq!(conflict_res.conflicts[0].table, "labels");
        assert_eq!(
            conflict_res.conflicts[0].conflicts[0]
                .expected_unit_ref
                .as_deref(),
            Some("labels:1.0")
        );
        assert_eq!(conflict_res.conflicts[0].conflicts[0].actual_unit_ref, None);

        // Insert [7, "old"] and capture its actual unit_ref.
        let mut old_row = Map::new();
        old_row.insert("page".into(), json!(7));
        old_row.insert("code".into(), json!("old"));
        old_row.insert("label".into(), json!("Old"));
        let seed = b
            .write_mutable(&WriteMutableRequest {
                relation: "labels".into(),
                key: None,
                rows: vec![old_row],
                partial: false,
                delete_keys: vec![],
                expected_unit_refs: vec![ExpectedUnitRefPair(json!([7, "old"]), None)],
                overwrite: false,
                reviewer: Some("Alice".into()),
            })
            .unwrap();
        assert_eq!(seed.applied, 1);
        let actual_old_ref = seed.unit_refs.values().next().unwrap().clone();

        // Update fixture precondition to actual_old_ref and apply patch_v2 cleanly.
        patch.edits[0].expected_unit_refs[1].1 = Some(actual_old_ref.clone());
        let ok = b.apply_patch_v2(&patch).unwrap();
        assert!(ok.conflicts.is_empty());
        assert_eq!(ok.applied_rows, 1);
        assert_eq!(ok.deleted_rows, 1);
        assert_eq!(ok.applied_reviews, 1);

        // Second reviewer's verdict coexists independently.
        let rev2 = b
            .write_reviews(&[ReviewInput {
                layer: "ex".into(),
                target: "src:3.0".into(),
                reviewer: "Bob".into(),
                aspect: "".into(),
                verdict: "needs_fix".into(),
                note: Some("Check page 2".into()),
                expected_results_sig: "".into(),
                reviewed_at: None,
            }])
            .unwrap();
        assert_eq!(rev2.written, 1);

        let (_g, snap) = b.open_snapshot().unwrap();
        assert_eq!(snap.reviews.len(), 2);
        assert_eq!(snap.mutable_rows.len(), 1);
        assert!(snap.mutable_rows[0].row_json.contains("Caf"));
    }

    #[test]
    fn accept_changes_retains_blob_through_gc_and_publish() {
        let td = tempfile::tempdir().unwrap();
        let src_dir = td.path().join("src");
        let bucket_dir = td.path().join("bucket");
        let pub_dir = td.path().join("pub");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(src_dir.join("doc.pdf"), b"PDF_A_BYTES").unwrap();

        let b = Bucket::open(&bucket_dir).unwrap();
        let s1 = b.sync_folder(&src_dir).unwrap();
        assert_eq!(s1.added, 1);
        let sha_a = {
            let (_g, snap) = b.open_snapshot().unwrap();
            snap.files[0].sha256.clone()
        };

        b.define_relation(&DefineRelationRequest {
            name: "ocr".into(),
            kind: RelationKind::Bulk,
            key_cols: vec!["unit".into()],
            schema: vec![
                ColSpec {
                    name: "unit".into(),
                    col_type: "VARCHAR".into(),
                    nullable: false,
                },
                ColSpec {
                    name: "text".into(),
                    col_type: "VARCHAR".into(),
                    nullable: false,
                },
            ],
            sql_def: None,
        })
        .unwrap();

        let mut row = Map::new();
        row.insert("unit".into(), json!("doc.pdf"));
        row.insert("text".into(), json!("from A"));
        row.insert("_ll_unit_id".into(), json!("doc.pdf"));
        b.commit_bulk_parquet(&CommitBulkRequest {
            relation: "ocr".into(),
            rows: vec![row],
            default_unit_id: None,
            replaced_unit_ids: vec![],
            replace_all: false,
            citations: vec![],
            ledger_entries: vec![BulkLedgerEntry {
                layer: "ocr".into(),
                unit_id: "doc.pdf".into(),
                produced_input_hash: format!("in:{sha_a}"),
                tool_version: "1".into(),
                settings_hash: "s0".into(),
                status: "ok".into(),
                source_sha256s: vec![sha_a.clone()],
            }],
            overrides: vec![],
            expected_unit_refs: vec![],
            overwrite_overrides: false,
            reviewer: None,
            auto_compact: false,
        })
        .unwrap();

        // Replace doc.pdf with B, accept B, and run GC.
        fs::write(src_dir.join("doc.pdf"), b"PDF_B_BYTES").unwrap();
        let s2 = b.sync_folder(&src_dir).unwrap();
        assert_eq!(s2.updated, 1);
        let sha_b = {
            let (_g, snap) = b.open_snapshot().unwrap();
            snap.files[0].sha256.clone()
        };
        assert_ne!(sha_a, sha_b);

        let pend_before = b
            .ledger_pending(
                "ocr",
                "1",
                "s0",
                &[LedgerCandidate {
                    unit_id: "doc.pdf".into(),
                    input_hash: format!("in:{sha_b}"),
                }],
            )
            .unwrap();
        assert_eq!(pend_before.pending, vec!["doc.pdf"]);

        b.ledger_accept_changes(
            "ocr",
            &[AcceptChangesEntry {
                unit_id: "doc.pdf".into(),
                new_input_hash: format!("in:{sha_b}"),
            }],
        )
        .unwrap();

        let pend_after = b
            .ledger_pending(
                "ocr",
                "1",
                "s0",
                &[LedgerCandidate {
                    unit_id: "doc.pdf".into(),
                    input_hash: format!("in:{sha_b}"),
                }],
            )
            .unwrap();
        assert_eq!(pend_after.settled, vec!["doc.pdf"]);

        // Third input hash C marks unit stale again.
        let pend_c = b
            .ledger_pending(
                "ocr",
                "1",
                "s0",
                &[LedgerCandidate {
                    unit_id: "doc.pdf".into(),
                    input_hash: "in:C".into(),
                }],
            )
            .unwrap();
        assert_eq!(pend_c.pending, vec!["doc.pdf"]);

        // GC MUST keep PDF A openable via retained_blobs!
        let gc_res = b.gc().unwrap();
        assert!(!gc_res.skipped_busy);
        assert_eq!(b.read_blob(&sha_a).unwrap(), b"PDF_A_BYTES");

        // publish_edition(include_blobs=true) MUST export both B (active file) and A (retained_blobs)!
        let pub_res = b
            .publish_edition(&PublishEditionRequest {
                out_dir: pub_dir.to_string_lossy().into_owned(),
                edition_id: Some("ed1".into()),
                include_blobs: true,
            })
            .unwrap();
        assert_eq!(pub_res.blobs_copied, 2);
        assert!(pub_dir.join(blobs::blob_rel_path(&sha_a).unwrap()).exists());
        assert!(pub_dir.join(blobs::blob_rel_path(&sha_b).unwrap()).exists());
    }

    #[test]
    fn producer_scoped_citations_and_atomic_bulk_override_rollback_and_gc_busy() {
        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();

        for rel in ["ocr", "extract"] {
            b.define_relation(&DefineRelationRequest {
                name: rel.into(),
                kind: RelationKind::Bulk,
                key_cols: vec!["page".into()],
                schema: vec![
                    ColSpec {
                        name: "page".into(),
                        col_type: "VARCHAR".into(),
                        nullable: false,
                    },
                    ColSpec {
                        name: "val".into(),
                        col_type: "VARCHAR".into(),
                        nullable: false,
                    },
                ],
                sql_def: None,
            })
            .unwrap();
        }

        let mk_row = |p: &str, v: &str| {
            let mut m = Map::new();
            m.insert("page".into(), json!(p));
            m.insert("val".into(), json!(v));
            m.insert("_ll_unit_id".into(), json!(p));
            m
        };

        // Both ocr and extract emit citations on page_7.
        b.commit_bulk_parquet(&CommitBulkRequest {
            relation: "ocr".into(),
            rows: vec![mk_row("page_7", "Alice")],
            default_unit_id: None,
            replaced_unit_ids: vec![],
            replace_all: false,
            citations: vec![BulkCitationRow {
                unit_id: "page_7".into(),
                citation: CitationInput {
                    unit_ref: "src:7.0".into(),
                    kind: "TextSpan".into(),
                    version: 1,
                    payload: Value::Null,
                    args: Some(vec![json!(0), json!(5), json!("body")]),
                    citation_ref: None,
                    quote: Some("Alice".into()),
                    label: Some("ocr_label".into()),
                    meta: None,
                },
            }],
            ledger_entries: vec![],
            overrides: vec![],
            expected_unit_refs: vec![],
            overwrite_overrides: false,
            reviewer: None,
            auto_compact: false,
        })
        .unwrap();

        b.commit_bulk_parquet(&CommitBulkRequest {
            relation: "extract".into(),
            rows: vec![mk_row("page_7", "EntityAlice")],
            default_unit_id: None,
            replaced_unit_ids: vec![],
            replace_all: false,
            citations: vec![BulkCitationRow {
                unit_id: "page_7".into(),
                citation: CitationInput {
                    unit_ref: "src:7.0".into(),
                    kind: "TextSpan".into(),
                    version: 1,
                    payload: Value::Null,
                    args: Some(vec![json!(0), json!(5), json!("body")]),
                    citation_ref: None,
                    quote: Some("Alice".into()),
                    label: Some("extract_label".into()),
                    meta: None,
                },
            }],
            ledger_entries: vec![],
            overrides: vec![],
            expected_unit_refs: vec![],
            overwrite_overrides: false,
            reviewer: None,
            auto_compact: false,
        })
        .unwrap();

        // Zero-row rerun of ocr on page_7 hides ocr's rows & citations, leaving extract's citation intact.
        b.commit_bulk_parquet(&CommitBulkRequest {
            relation: "ocr".into(),
            rows: vec![],
            default_unit_id: None,
            replaced_unit_ids: vec!["page_7".into()],
            replace_all: false,
            citations: vec![],
            ledger_entries: vec![],
            overrides: vec![],
            expected_unit_refs: vec![],
            overwrite_overrides: false,
            reviewer: None,
            auto_compact: false,
        })
        .unwrap();

        let (guard, snap) = b.open_snapshot().unwrap();
        let cite_parts: Vec<_> = snap
            .bulk_parts
            .iter()
            .filter(|p| p.relation == CITATIONS_BULK_RELATION)
            .map(|p| (p.part_id.clone(), p.abs_path.clone(), p.added_rev))
            .collect();
        let cite_tombs: HashMap<_, _> = snap
            .bulk_tombstones
            .iter()
            .filter(|t| t.relation == CITATIONS_BULK_RELATION)
            .map(|t| (t.unit_id.clone(), t.min_rev))
            .collect();
        let (cite_rows, _) =
            bulk::read_active_bulk_rows(&schema::citations_bulk_schema(), &cite_parts, &cite_tombs)
                .unwrap();
        assert_eq!(cite_rows.len(), 1);
        assert_eq!(cite_rows[0]["label"], json!("extract_label"));

        // While guard is held, replace_all + gc MUST report skipped_busy = true and keep old files.
        let r_rep = b
            .commit_bulk_parquet(&CommitBulkRequest {
                relation: "ocr".into(),
                rows: vec![mk_row("page_8", "Bob")],
                default_unit_id: None,
                replaced_unit_ids: vec![],
                replace_all: true,
                citations: vec![],
                ledger_entries: vec![],
                overrides: vec![OverrideInput {
                    target_relation: "ocr".into(),
                    subject_key: json!(["page_8"]),
                    field: "val".into(),
                    value: Some(json!("Robert")),
                    reviewer: Some("Sam".into()),
                }],
                expected_unit_refs: vec![ExpectedUnitRefPair(
                    json!(["ocr", ["page_8"], "val"]),
                    Some("stale:bad.999".into()),
                )],
                overwrite_overrides: false,
                reviewer: Some("Sam".into()),
                auto_compact: false,
            })
            .unwrap();
        // Stale override ref MUST roll back BOTH bulk part and override!
        assert_eq!(r_rep.conflicts.len(), 1);
        assert!(r_rep.part_id.is_none());

        // Now commit replace_all + valid override atomically.
        let r_ok = b
            .commit_bulk_parquet(&CommitBulkRequest {
                relation: "ocr".into(),
                rows: vec![mk_row("page_8", "Bob")],
                default_unit_id: None,
                replaced_unit_ids: vec![],
                replace_all: true,
                citations: vec![],
                ledger_entries: vec![],
                overrides: vec![OverrideInput {
                    target_relation: "ocr".into(),
                    subject_key: json!(["page_8"]),
                    field: "val".into(),
                    value: Some(json!("Robert")),
                    reviewer: Some("Sam".into()),
                }],
                expected_unit_refs: vec![ExpectedUnitRefPair(
                    json!(["ocr", ["page_8"], "val"]),
                    None,
                )],
                overwrite_overrides: false,
                reviewer: Some("Sam".into()),
                auto_compact: false,
            })
            .unwrap();
        assert!(r_ok.conflicts.is_empty());
        assert!(r_ok.part_id.is_some());
        assert_eq!(r_ok.overrides_applied, 1);

        let gc_busy = b.gc().unwrap();
        assert!(gc_busy.skipped_busy);
        drop(guard);

        let gc_clean = b.gc().unwrap();
        assert!(!gc_clean.skipped_busy);
        assert!(gc_clean.reclaimed_parts >= 1);
    }

    #[test]
    fn opaque_location_round_trip_preserved_verbatim() {
        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();
        let payload = json!({"polygon": [[0, 0], [1, 1]], "bands": [4, 3, 2]});
        let w = b
            .write_citations(&[CitationInput {
                unit_ref: "src:3.0".into(),
                kind: "raster_region".into(),
                version: 2,
                payload: payload.clone(),
                args: None,
                citation_ref: None,
                quote: None,
                label: Some("field_a".into()),
                meta: None,
            }])
            .unwrap();
        assert_eq!(w.written, 1);
        let cref = &w.citation_refs[0];
        assert!(cref.starts_with("src:3.0#k:raster_region:"));

        let (_g, snap) = b.open_snapshot().unwrap();
        let c = &snap.mutable_citations[0];
        assert_eq!(c.citation_ref, *cref);
        assert_eq!(c.kind, "raster_region");
        assert_eq!(c.version, 2);
        let parsed: Value = serde_json::from_str(&c.payload_json).unwrap();
        assert_eq!(parsed, payload);
    }

    #[test]
    fn partial_patch_merges_omitted_fields_preserves_explicit_null_and_checks_key() {
        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();
        b.define_relation(&DefineRelationRequest {
            name: "items".into(),
            kind: RelationKind::Mutable,
            key_cols: vec!["id".into()],
            schema: vec![
                ColSpec {
                    name: "id".into(),
                    col_type: "BIGINT".into(),
                    nullable: false,
                },
                ColSpec {
                    name: "caption".into(),
                    col_type: "VARCHAR".into(),
                    nullable: true,
                },
                ColSpec {
                    name: "note".into(),
                    col_type: "VARCHAR".into(),
                    nullable: true,
                },
                ColSpec {
                    name: "extra".into(),
                    col_type: "VARCHAR".into(),
                    nullable: true,
                },
            ],
            sql_def: None,
        })
        .unwrap();

        let mut init_row = Map::new();
        init_row.insert("id".into(), json!(1));
        init_row.insert("caption".into(), json!("A"));
        init_row.insert("note".into(), json!("KEEP"));
        init_row.insert("extra".into(), json!("DROP_TO_NULL"));
        let w = b
            .write_mutable(&WriteMutableRequest {
                relation: "items".into(),
                key: Some(vec!["id".into()]),
                rows: vec![init_row],
                partial: false,
                delete_keys: vec![],
                expected_unit_refs: vec![ExpectedUnitRefPair(json!([1]), None)],
                overwrite: false,
                reviewer: Some("Alice".into()),
            })
            .unwrap();
        let cur_ref = w.unit_refs.values().next().unwrap().clone();

        // Wrong key declared in patch must be rejected before writing.
        let bad_patch: PatchV2 = serde_json::from_value(json!({
            "format": "laceleaf-patch@2",
            "edits": [{
                "table": "items",
                "key": ["caption"],
                "rows": [{"id": 1, "caption": "B"}],
                "partial": true,
                "expected_unit_refs": [[[1], cur_ref]]
            }]
        }))
        .unwrap();
        assert_eq!(
            b.apply_patch_v2(&bad_patch).err().unwrap().code(),
            "invalid_argument"
        );

        // Partial patch updates caption, preserves omitted `note`, and applies explicit `extra: null`.
        let good_patch: PatchV2 = serde_json::from_value(json!({
            "format": "laceleaf-patch@2",
            "edits": [{
                "table": "items",
                "key": ["id"],
                "rows": [{"id": 1, "caption": "B", "extra": null}],
                "partial": true,
                "expected_unit_refs": [[[1], cur_ref]]
            }]
        }))
        .unwrap();
        let ok = b.apply_patch_v2(&good_patch).unwrap();
        assert!(ok.conflicts.is_empty());
        assert_eq!(ok.applied_rows, 1);

        let (_g, snap) = b.open_snapshot().unwrap();
        let stored: Value = serde_json::from_str(&snap.mutable_rows[0].row_json).unwrap();
        assert_eq!(
            stored,
            json!({"id": 1, "caption": "B", "note": "KEEP", "extra": null})
        );
    }

    #[test]
    fn replace_all_clears_all_prior_producer_citations_preserving_other_producers() {
        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();
        for rel in ["people", "extract"] {
            b.define_relation(&DefineRelationRequest {
                name: rel.into(),
                kind: RelationKind::Bulk,
                key_cols: vec!["page".into()],
                schema: vec![
                    ColSpec {
                        name: "page".into(),
                        col_type: "VARCHAR".into(),
                        nullable: false,
                    },
                    ColSpec {
                        name: "name".into(),
                        col_type: "VARCHAR".into(),
                        nullable: false,
                    },
                ],
                sql_def: None,
            })
            .unwrap();
        }
        let mk_row = |p: &str, n: &str| {
            let mut m = Map::new();
            m.insert("page".into(), json!(p));
            m.insert("name".into(), json!(n));
            m.insert("_ll_unit_id".into(), json!(p));
            m
        };
        let mk_cite = |uid: &str, lbl: &str| BulkCitationRow {
            unit_id: uid.into(),
            citation: CitationInput {
                unit_ref: format!("src:{uid}.0"),
                kind: "WholeUnit".into(),
                version: 1,
                payload: Value::Null,
                args: Some(vec![]),
                citation_ref: None,
                quote: None,
                label: Some(lbl.into()),
                meta: None,
            },
        };

        // `people` emits page7 row + page7 citation + citation-only page9 citation.
        b.commit_bulk_parquet(&CommitBulkRequest {
            relation: "people".into(),
            rows: vec![mk_row("page7", "Alice")],
            default_unit_id: None,
            replaced_unit_ids: vec![],
            replace_all: false,
            citations: vec![
                mk_cite("page7", "people_p7"),
                mk_cite("page9", "people_p9_cite_only"),
            ],
            ledger_entries: vec![],
            overrides: vec![],
            expected_unit_refs: vec![],
            overwrite_overrides: false,
            reviewer: None,
            auto_compact: false,
        })
        .unwrap();

        // `extract` also emits a citation on page7.
        b.commit_bulk_parquet(&CommitBulkRequest {
            relation: "extract".into(),
            rows: vec![mk_row("page7", "Other")],
            default_unit_id: None,
            replaced_unit_ids: vec![],
            replace_all: false,
            citations: vec![mk_cite("page7", "extract_p7")],
            ledger_entries: vec![],
            overrides: vec![],
            expected_unit_refs: vec![],
            overwrite_overrides: false,
            reviewer: None,
            auto_compact: false,
        })
        .unwrap();

        // Full replace_all on `people` with ONLY page8 in rows & replaced_unit_ids.
        b.commit_bulk_parquet(&CommitBulkRequest {
            relation: "people".into(),
            rows: vec![mk_row("page8", "Bob")],
            default_unit_id: None,
            replaced_unit_ids: vec!["page8".into()],
            replace_all: true,
            citations: vec![mk_cite("page8", "people_p8")],
            ledger_entries: vec![],
            overrides: vec![],
            expected_unit_refs: vec![],
            overwrite_overrides: false,
            reviewer: None,
            auto_compact: false,
        })
        .unwrap();

        let (_g, snap) = b.open_snapshot().unwrap();
        let cite_parts: Vec<_> = snap
            .bulk_parts
            .iter()
            .filter(|p| p.relation == CITATIONS_BULK_RELATION)
            .map(|p| (p.part_id.clone(), p.abs_path.clone(), p.added_rev))
            .collect();
        let cite_tombs: HashMap<_, _> = snap
            .bulk_tombstones
            .iter()
            .filter(|t| t.relation == CITATIONS_BULK_RELATION)
            .map(|t| (t.unit_id.clone(), t.min_rev))
            .collect();
        let (cite_rows, _) =
            bulk::read_active_bulk_rows(&schema::citations_bulk_schema(), &cite_parts, &cite_tombs)
                .unwrap();
        let mut labels: Vec<String> = cite_rows
            .iter()
            .map(|r| r["label"].as_str().unwrap().to_string())
            .collect();
        labels.sort();
        assert_eq!(labels, vec!["extract_p7", "people_p8"]);
    }

    #[test]
    fn override_rejects_wrong_key_type_key_field_unknown_field_and_wrong_value_type() {
        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();
        b.define_relation(&DefineRelationRequest {
            name: "items".into(),
            kind: RelationKind::Bulk,
            key_cols: vec!["id".into()],
            schema: vec![
                ColSpec {
                    name: "id".into(),
                    col_type: "BIGINT".into(),
                    nullable: false,
                },
                ColSpec {
                    name: "caption".into(),
                    col_type: "VARCHAR".into(),
                    nullable: true,
                },
            ],
            sql_def: None,
        })
        .unwrap();

        let err_str_key = b
            .write_overrides(&WriteOverridesRequest {
                overrides: vec![OverrideInput {
                    target_relation: "items".into(),
                    subject_key: json!(["1"]),
                    field: "caption".into(),
                    value: Some(json!("Bob")),
                    reviewer: None,
                }],
                expected_unit_refs: vec![],
                overwrite: true,
                reviewer: None,
            })
            .err()
            .unwrap();
        assert_eq!(err_str_key.code(), "invalid_argument");

        let err_key_col = b
            .write_overrides(&WriteOverridesRequest {
                overrides: vec![OverrideInput {
                    target_relation: "items".into(),
                    subject_key: json!([1]),
                    field: "id".into(),
                    value: Some(json!(2)),
                    reviewer: None,
                }],
                expected_unit_refs: vec![],
                overwrite: true,
                reviewer: None,
            })
            .err()
            .unwrap();
        assert_eq!(err_key_col.code(), "invalid_argument");

        let err_unknown_field = b
            .write_overrides(&WriteOverridesRequest {
                overrides: vec![OverrideInput {
                    target_relation: "items".into(),
                    subject_key: json!([1]),
                    field: "ghost".into(),
                    value: Some(json!("x")),
                    reviewer: None,
                }],
                expected_unit_refs: vec![],
                overwrite: true,
                reviewer: None,
            })
            .err()
            .unwrap();
        assert_eq!(err_unknown_field.code(), "invalid_argument");

        let err_wrong_val = b
            .write_overrides(&WriteOverridesRequest {
                overrides: vec![OverrideInput {
                    target_relation: "items".into(),
                    subject_key: json!([1]),
                    field: "caption".into(),
                    value: Some(json!(123)),
                    reviewer: None,
                }],
                expected_unit_refs: vec![],
                overwrite: true,
                reviewer: None,
            })
            .err()
            .unwrap();
        assert_eq!(err_wrong_val.code(), "invalid_argument");
    }

    #[test]
    fn conflicts_return_true_unbumped_head_rev() {
        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();
        mk_labels_relation(&b);
        b.define_relation(&DefineRelationRequest {
            name: "bulk_t".into(),
            kind: RelationKind::Bulk,
            key_cols: vec!["id".into()],
            schema: vec![
                ColSpec {
                    name: "id".into(),
                    col_type: "BIGINT".into(),
                    nullable: false,
                },
                ColSpec {
                    name: "name".into(),
                    col_type: "VARCHAR".into(),
                    nullable: true,
                },
            ],
            sql_def: None,
        })
        .unwrap();

        let head = b.open_snapshot().unwrap().1.head_rev;

        // 1. write_overrides conflict
        let ov_res = b
            .write_overrides(&WriteOverridesRequest {
                overrides: vec![OverrideInput {
                    target_relation: "bulk_t".into(),
                    subject_key: json!([1]),
                    field: "name".into(),
                    value: Some(json!("Bob")),
                    reviewer: None,
                }],
                expected_unit_refs: vec![ExpectedUnitRefPair(
                    json!(["bulk_t", [1], "name"]),
                    Some("stale:1.1".into()),
                )],
                overwrite: false,
                reviewer: None,
            })
            .unwrap();
        assert_eq!(ov_res.conflicts.len(), 1);
        assert_eq!(ov_res.rev, head);

        // 2. apply_patch_v2 conflict
        let bad_patch: PatchV2 = serde_json::from_value(json!({
            "format": "laceleaf-patch@2",
            "edits": [{
                "table": "labels",
                "key": ["page", "code"],
                "rows": [{"page": 1, "code": "a", "label": "X"}],
                "expected_unit_refs": [[[1, "a"], "stale:1.1"]]
            }]
        }))
        .unwrap();
        let p_res = b.apply_patch_v2(&bad_patch).unwrap();
        assert_eq!(p_res.conflicts.len(), 1);
        assert_eq!(p_res.rev, head);

        // 3. commit_bulk_parquet override conflict
        let mut r = Map::new();
        r.insert("id".into(), json!(1));
        r.insert("name".into(), json!("Alice"));
        r.insert("_ll_unit_id".into(), json!("u1"));
        let b_res = b
            .commit_bulk_parquet(&CommitBulkRequest {
                relation: "bulk_t".into(),
                rows: vec![r],
                default_unit_id: None,
                replaced_unit_ids: vec![],
                replace_all: false,
                citations: vec![],
                ledger_entries: vec![],
                overrides: vec![OverrideInput {
                    target_relation: "bulk_t".into(),
                    subject_key: json!([1]),
                    field: "name".into(),
                    value: Some(json!("Bob")),
                    reviewer: None,
                }],
                expected_unit_refs: vec![ExpectedUnitRefPair(
                    json!(["bulk_t", [1], "name"]),
                    Some("stale:1.1".into()),
                )],
                overwrite_overrides: false,
                reviewer: None,
                auto_compact: false,
            })
            .unwrap();
        assert_eq!(b_res.conflicts.len(), 1);
        assert_eq!(b_res.rev, head);
    }

    #[test]
    fn sync_folder_skips_unchanged_and_detects_same_size_same_mtime_replacement() {
        let td = tempfile::tempdir().unwrap();
        let src = td.path().join("src");
        let bucket_dir = td.path().join("bucket");
        fs::create_dir_all(&src).unwrap();
        let p = src.join("a.txt");
        fs::write(&p, b"AAAA").unwrap();
        let fixed_time = fs::metadata(&p).unwrap().modified().unwrap();

        let b = Bucket::open(&bucket_dir).unwrap();
        let s1 = b.sync_folder(&src).unwrap();
        assert_eq!(s1.added, 1);
        assert_eq!(s1.unchanged, 0);

        let s2 = b.sync_folder(&src).unwrap();
        assert_eq!(s2.added, 0);
        assert_eq!(s2.updated, 0);
        assert_eq!(s2.unchanged, 1);
        assert_eq!(s2.rev, s1.rev);

        // Replace with same-size bytes and restore identical mtime -> MUST detect update!
        fs::write(&p, b"BBBB").unwrap();
        fs::File::options()
            .write(true)
            .open(&p)
            .unwrap()
            .set_modified(fixed_time)
            .unwrap();
        let s3 = b.sync_folder(&src).unwrap();
        assert_eq!(s3.updated, 1);
        assert_eq!(s3.unchanged, 0);
        assert!(s3.rev > s2.rev);
        let (_g, snap) = b.open_snapshot().unwrap();
        assert_eq!(snap.files[0].sha256, blobs::sha256_bytes(b"BBBB"));
    }

    #[test]
    fn mutable_rejects_wrong_key_type_in_rows_deletes_and_patches() {
        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();
        b.define_relation(&DefineRelationRequest {
            name: "nums".into(),
            kind: RelationKind::Mutable,
            key_cols: vec!["id".into()],
            schema: vec![
                ColSpec { name: "id".into(), col_type: "BIGINT".into(), nullable: false },
                ColSpec { name: "label".into(), col_type: "VARCHAR".into(), nullable: true },
            ],
            sql_def: None,
        })
        .unwrap();

        let mut bad_row = Map::new();
        bad_row.insert("id".into(), json!("1"));
        bad_row.insert("label".into(), json!("str key"));
        let err_row = b
            .write_mutable(&WriteMutableRequest {
                relation: "nums".into(),
                key: None,
                rows: vec![bad_row],
                partial: false,
                delete_keys: vec![],
                expected_unit_refs: vec![ExpectedUnitRefPair(json!(["1"]), None)],
                overwrite: false,
                reviewer: None,
            })
            .err()
            .unwrap();
        assert_eq!(err_row.code(), "invalid_argument");

        let err_del = b
            .write_mutable(&WriteMutableRequest {
                relation: "nums".into(),
                key: None,
                rows: vec![],
                partial: false,
                delete_keys: vec![json!(["1"])],
                expected_unit_refs: vec![ExpectedUnitRefPair(json!(["1"]), None)],
                overwrite: false,
                reviewer: None,
            })
            .err()
            .unwrap();
        assert_eq!(err_del.code(), "invalid_argument");

        let bad_patch: PatchV2 = serde_json::from_value(json!({
            "format": "laceleaf-patch@2",
            "edits": [{
                "table": "nums",
                "key": ["id"],
                "rows": [{"id": "1", "label": "bad"}],
                "expected_unit_refs": [[["1"], null]]
            }]
        }))
        .unwrap();
        assert_eq!(b.apply_patch_v2(&bad_patch).err().unwrap().code(), "invalid_argument");
    }

    #[test]
    fn arrow_ipc_ingest_and_streaming_compaction_and_extended_types() {
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::ipc::writer::StreamWriter;
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;

        let td = tempfile::tempdir().unwrap();
        let b = Bucket::open(td.path()).unwrap();

        // 1. Arrow IPC ingest + streaming Arrow-native compaction
        b.define_relation(&DefineRelationRequest {
            name: "docs".into(),
            kind: RelationKind::Bulk,
            key_cols: vec!["id".into()],
            schema: vec![
                ColSpec {
                    name: "id".into(),
                    col_type: "BIGINT".into(),
                    nullable: false,
                },
                ColSpec {
                    name: "title".into(),
                    col_type: "VARCHAR".into(),
                    nullable: false,
                },
            ],
            sql_def: None,
        })
        .unwrap();

        let ipc_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("title", DataType::Utf8, false),
            Field::new("_ll_unit_id", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            ipc_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["Doc One", "Doc Two"])),
                Arc::new(StringArray::from(vec!["u1", "u2"])),
            ],
        )
        .unwrap();
        let mut ipc_buf = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut ipc_buf, &ipc_schema).unwrap();
            w.write(&batch).unwrap();
            w.finish().unwrap();
        }

        let res = b
            .call(
                &json!({"op": "commit_bulk_parquet", "relation": "docs", "auto_compact": false})
                    .to_string(),
                Some(&ipc_buf),
            )
            .unwrap();
        assert_eq!(res["row_count"], json!(2));

        // Replace u1 via IPC and stream-compact via filter_record_batch.
        let batch2 = RecordBatch::try_new(
            ipc_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["Doc One v2"])),
                Arc::new(StringArray::from(vec!["u1"])),
            ],
        )
        .unwrap();
        let mut ipc_buf2 = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut ipc_buf2, &ipc_schema).unwrap();
            w.write(&batch2).unwrap();
            w.finish().unwrap();
        }
        b.call(
            &json!({
                "op": "commit_bulk_parquet",
                "relation": "docs",
                "replaced_unit_ids": ["u1"],
                "auto_compact": false
            })
            .to_string(),
            Some(&ipc_buf2),
        )
        .unwrap();

        let cmp = b.compact_bulk("docs").unwrap();
        assert!(cmp.compacted);
        assert_eq!(cmp.live_rows, 2);

        let (_g, snap) = b.open_snapshot().unwrap();
        let rel = snap.relations.iter().find(|r| r.name == "docs").unwrap();
        let parts: Vec<_> = snap
            .bulk_parts
            .iter()
            .filter(|p| p.relation == "docs")
            .map(|p| (p.part_id.clone(), p.abs_path.clone(), p.added_rev))
            .collect();
        let (rows, _) = bulk::read_active_bulk_rows(&rel.schema, &parts, &HashMap::new()).unwrap();
        let mut titles: Vec<&str> = rows.iter().map(|r| r["title"].as_str().unwrap()).collect();
        titles.sort();
        assert_eq!(titles, vec!["Doc One v2", "Doc Two"]);

        // 2. Extended journalism types (POINT, LINES, FLOAT32[], TIMESTAMP, BINARY)
        b.define_relation(&DefineRelationRequest {
            name: "media".into(),
            kind: RelationKind::Bulk,
            key_cols: vec!["id".into()],
            schema: vec![
                ColSpec {
                    name: "id".into(),
                    col_type: "BIGINT".into(),
                    nullable: false,
                },
                ColSpec {
                    name: "loc".into(),
                    col_type: "POINT".into(),
                    nullable: true,
                },
                ColSpec {
                    name: "lines".into(),
                    col_type: "LINES".into(),
                    nullable: true,
                },
                ColSpec {
                    name: "vec".into(),
                    col_type: "FLOAT[]".into(),
                    nullable: true,
                },
                ColSpec {
                    name: "ts".into(),
                    col_type: "TIMESTAMP".into(),
                    nullable: true,
                },
                ColSpec {
                    name: "raw".into(),
                    col_type: "BINARY".into(),
                    nullable: true,
                },
            ],
            sql_def: None,
        })
        .unwrap();

        let mut mrow = Map::new();
        mrow.insert("id".into(), json!(1));
        mrow.insert("loc".into(), json!({"lat": 40.71, "lon": -74.0}));
        mrow.insert(
            "lines".into(),
            json!([{"text": "Hello", "x0": 0.1, "y0": 0.2, "x1": 0.5, "y1": 0.3}]),
        );
        mrow.insert("vec".into(), json!([0.1, 0.2, 0.3]));
        mrow.insert("ts".into(), json!("2026-12-20T12:00:00Z"));
        mrow.insert("raw".into(), json!("deadbeef"));
        mrow.insert("_ll_unit_id".into(), json!("m1"));
        let mr = b
            .commit_bulk_parquet(&CommitBulkRequest {
                relation: "media".into(),
                rows: vec![mrow],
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
            })
            .unwrap();
        assert_eq!(mr.row_count, 1);
        let cmp_media = b.compact_bulk("media").unwrap();
        assert!(cmp_media.compacted);
        assert_eq!(cmp_media.live_rows, 1);

        // Invalid hex for BINARY and invalid/integer TIMESTAMP must fail on overrides, bulk, and mutable.
        assert_eq!(
            b.write_overrides(&WriteOverridesRequest {
                overrides: vec![OverrideInput {
                    target_relation: "media".into(),
                    subject_key: json!([1]),
                    field: "raw".into(),
                    value: Some(json!("not-hex!")),
                    reviewer: None,
                }],
                expected_unit_refs: vec![],
                overwrite: true,
                reviewer: None,
            })
            .err()
            .unwrap()
            .code(),
            "invalid_argument"
        );
        assert_eq!(
            b.write_overrides(&WriteOverridesRequest {
                overrides: vec![OverrideInput {
                    target_relation: "media".into(),
                    subject_key: json!([1]),
                    field: "ts".into(),
                    value: Some(json!("not-a-timestamp")),
                    reviewer: None,
                }],
                expected_unit_refs: vec![],
                overwrite: true,
                reviewer: None,
            })
            .err()
            .unwrap()
            .code(),
            "invalid_argument"
        );
        let mut ok_ts_bulk = Map::new();
        ok_ts_bulk.insert("id".into(), json!(2));
        ok_ts_bulk.insert("ts".into(), json!(1700000000000000i64));
        ok_ts_bulk.insert("_ll_unit_id".into(), json!("m2"));
        let r_ts = b
            .commit_bulk_parquet(&CommitBulkRequest {
                relation: "media".into(),
                rows: vec![ok_ts_bulk],
                default_unit_id: None,
                replaced_unit_ids: vec![],
                replace_all: false,
                citations: vec![],
                ledger_entries: vec![],
                overrides: vec![OverrideInput {
                    target_relation: "media".into(),
                    subject_key: json!([2]),
                    field: "ts".into(),
                    value: Some(json!(1700000000000000i64)),
                    reviewer: None,
                }],
                expected_unit_refs: vec![],
                overwrite_overrides: true,
                reviewer: None,
                auto_compact: false,
            })
            .unwrap();
        assert_eq!(r_ts.row_count, 1);
        assert_eq!(r_ts.overrides_applied, 1);
        b.define_relation(&DefineRelationRequest {
            name: "mut_media".into(),
            kind: RelationKind::Mutable,
            key_cols: vec!["id".into()],
            schema: vec![
                ColSpec { name: "id".into(), col_type: "BIGINT".into(), nullable: false },
                ColSpec { name: "raw".into(), col_type: "BINARY".into(), nullable: true },
                ColSpec { name: "ts".into(), col_type: "TIMESTAMP".into(), nullable: true },
            ],
            sql_def: None,
        })
        .unwrap();
        let mut bad_mut = Map::new();
        bad_mut.insert("id".into(), json!(1));
        bad_mut.insert("raw".into(), json!("zz"));
        assert_eq!(
            b.write_mutable(&WriteMutableRequest {
                relation: "mut_media".into(),
                key: None,
                rows: vec![bad_mut],
                partial: false,
                delete_keys: vec![],
                expected_unit_refs: vec![],
                overwrite: true,
                reviewer: None,
            })
            .err()
            .unwrap()
            .code(),
            "invalid_argument"
        );
    }
}
