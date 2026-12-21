
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;

use arrow::array::{Array, Int64Array, StringArray};
use arrow::record_batch::RecordBatch;
use laceleaf_core::query::QueryEngine;
use laceleaf_core::Bucket;
use serde_json::{json, Value};

fn call(b: &Bucket, op: Value) -> Value {
    b.call(&op.to_string(), None).unwrap_or_else(|e| panic!("{op}: {e}"))
}

fn rows(engine: &QueryEngine, b: &Bucket, sql: &str) -> Vec<RecordBatch> {
    engine.query(b, sql, None).unwrap().map(|r| r.unwrap()).collect()
}

fn strings(batches: &[RecordBatch], col: &str) -> Vec<Option<String>> {
    let mut out = Vec::new();
    for b in batches {
        let a = b.column_by_name(col).unwrap().as_any().downcast_ref::<StringArray>().unwrap();
        out.extend((0..a.len()).map(|i| (!a.is_null(i)).then(|| a.value(i).to_string())));
    }
    out
}

fn ints(batches: &[RecordBatch], col: &str) -> Vec<i64> {
    let mut out = Vec::new();
    for b in batches {
        let a = b.column_by_name(col).unwrap().as_any().downcast_ref::<Int64Array>().unwrap();
        out.extend((0..a.len()).map(|i| a.value(i)));
    }
    out
}

fn some(v: &[&str]) -> Vec<Option<String>> {
    v.iter().map(|s| Some(s.to_string())).collect()
}

/// Two pages of items (Alice on doc1/f1 and doc2/f1, Bob on doc1/f2), a people table, and two dependent views.
fn tape() -> (tempfile::TempDir, Bucket) {
    let dir = tempfile::tempdir().unwrap();
    let b = Bucket::open(dir.path()).unwrap();
    call(&b, json!({"op": "define_relation", "name": "items", "kind": "bulk", "key_cols": ["source_id", "item_key"],
        "schema": [{"name": "source_id", "type": "VARCHAR"}, {"name": "item_key", "type": "VARCHAR"},
                   {"name": "person", "type": "VARCHAR"}, {"name": "page", "type": "BIGINT"}]}));
    call(&b, json!({"op": "define_relation", "name": "people", "kind": "mutable", "key_cols": ["person"],
        "schema": [{"name": "person", "type": "VARCHAR"}, {"name": "name", "type": "VARCHAR"}]}));
    call(&b, json!({"op": "define_relation", "name": "labeled_items", "kind": "view",
        "sql_def": "SELECT i.source_id, i.item_key, i.page, p.name FROM items i LEFT JOIN people p USING (person)"}));
    call(&b, json!({"op": "define_relation", "name": "labeled_summary", "kind": "view",
        "sql_def": "SELECT name, count(*) AS n FROM labeled_items GROUP BY name"}));
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "items", "replaced_unit_ids": ["u1", "u2"], "rows": [
        {"source_id": "doc1", "item_key": "f1", "person": "a", "page": 1, "_ll_unit_id": "u1"},
        {"source_id": "doc1", "item_key": "f2", "person": "b", "page": 1, "_ll_unit_id": "u1"},
        {"source_id": "doc2", "item_key": "f1", "person": "a", "page": 2, "_ll_unit_id": "u2"}]}));
    call(&b, json!({"op": "write_mutable", "relation": "people", "overwrite": true,
        "rows": [{"person": "a", "name": "Alice"}, {"person": "b", "name": "Bob"}]}));
    (dir, b)
}

#[test]
fn dependent_views_see_a_mutable_rename() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    let q = "SELECT name, n FROM labeled_summary ORDER BY name";
    let before = rows(&e, &b, q);
    assert_eq!(strings(&before, "name"), some(&["Alice", "Bob"]));
    assert_eq!(ints(&before, "n"), vec![2, 1]);
    call(&b, json!({"op": "write_mutable", "relation": "people", "overwrite": true,
        "rows": [{"person": "a", "name": "Alicia"}]}));
    let after = rows(&e, &b, q);
    assert_eq!(strings(&after, "name"), some(&["Alicia", "Bob"]));
    let refs = rows(&e, &b, "SELECT unit_ref FROM people ORDER BY person");
    assert!(strings(&refs, "unit_ref").iter().all(|r| r.is_some()));
}

#[test]
fn a_rerun_hides_the_units_old_rows_and_a_zero_row_rerun_hides_all_of_them() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "items", "replaced_unit_ids": ["u1"], "rows": [
        {"source_id": "doc1", "item_key": "f1", "person": "b", "page": 1, "_ll_unit_id": "u1"}]}));
    let r = rows(&e, &b, "SELECT source_id, person FROM items ORDER BY source_id, item_key");
    assert_eq!(strings(&r, "source_id"), some(&["doc1", "doc2"]));
    assert_eq!(strings(&r, "person"), some(&["b", "a"]));
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "items", "replaced_unit_ids": ["u2"], "rows": []}));
    let r = rows(&e, &b, "SELECT source_id FROM items");
    assert_eq!(strings(&r, "source_id"), some(&["doc1"]));
}

#[test]
fn overrides_follow_the_subject_and_unmatched_ones_stay_visible() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    call(&b, json!({"op": "write_override", "overwrite": true, "overrides": [
        {"target_relation": "items", "subject_key": ["doc1", "f1"], "field": "person", "value": "b"},
        {"target_relation": "items", "subject_key": ["doc1", "f1"], "field": "page", "value": 7}]}));
    let r = rows(&e, &b, "SELECT person, page FROM items WHERE source_id = 'doc1' ORDER BY item_key");
    assert_eq!(strings(&r, "person"), some(&["b", "b"]));
    assert_eq!(ints(&r, "page"), vec![7, 1]);
    let s = rows(&e, &b, "SELECT name, n FROM labeled_summary ORDER BY name");
    assert_eq!(strings(&s, "name"), some(&["Alice", "Bob"]));
    assert_eq!(ints(&s, "n"), vec![1, 2]);

    // The person moves: a rerun swaps the subjects. The correction stays with ["doc1","f1"].
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "items", "replaced_unit_ids": ["u1"], "rows": [
        {"source_id": "doc1", "item_key": "f2", "person": "a", "page": 1, "_ll_unit_id": "u1"},
        {"source_id": "doc1", "item_key": "f1", "person": "a", "page": 1, "_ll_unit_id": "u1"}]}));
    let r = rows(&e, &b, "SELECT item_key, person FROM items WHERE source_id = 'doc1' ORDER BY item_key");
    assert_eq!(strings(&r, "person"), some(&["b", "a"]));

    // The subject disappears: the correction is not applied to anything and shows as unmatched.
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "items", "replaced_unit_ids": ["u1"], "rows": [
        {"source_id": "doc1", "item_key": "f2", "person": "a", "page": 1, "_ll_unit_id": "u1"}]}));
    let r = rows(&e, &b, "SELECT person FROM items WHERE source_id = 'doc1'");
    assert_eq!(strings(&r, "person"), some(&["a"]));
    let un = rows(&e, &b, "SELECT field FROM unmatched_overrides ORDER BY field");
    assert_eq!(strings(&un, "field"), some(&["page", "person"]));
}

#[test]
fn citations_union_bulk_and_hand_made_and_rerun_hides_only_that_producers() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    let cite = |unit: &str, quote: &str| json!({"unit_id": unit, "unit_ref": "doc1:1.0", "kind": "WholeUnit",
        "version": 1, "payload": {}, "quote": quote});
    call(&b, json!({"op": "define_relation", "name": "extract", "kind": "bulk", "key_cols": ["k"],
        "schema": [{"name": "k", "type": "VARCHAR"}]}));
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "items", "replaced_unit_ids": ["u1"],
        "rows": [{"source_id": "doc1", "item_key": "f1", "person": "a", "page": 1, "_ll_unit_id": "u1"}],
        "citations": [cite("u1", "from ocr")]}));
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "extract", "replaced_unit_ids": ["u1"],
        "rows": [{"k": "x", "_ll_unit_id": "u1"}], "citations": [cite("u1", "from extract")]}));
    call(&b, json!({"op": "write_citations", "citations": [{"unit_ref": "doc1:1.0", "kind": "raster_region",
        "version": 2, "payload": {"polygon": [[0, 0], [1, 1]], "bands": [3, 2, 1]}, "quote": "hand"}]}));
    let r = rows(&e, &b, "SELECT quote FROM citations ORDER BY quote");
    assert_eq!(strings(&r, "quote"), some(&["from extract", "from ocr", "hand"]));
    let raster = rows(&e, &b, "SELECT payload_json FROM citations WHERE kind = 'raster_region'");
    let payload: Value = serde_json::from_str(strings(&raster, "payload_json")[0].as_deref().unwrap()).unwrap();
    assert_eq!(payload["bands"], json!([3, 2, 1]));

    call(&b, json!({"op": "commit_bulk_parquet", "relation": "items", "replaced_unit_ids": ["u1"], "rows": []}));
    let r = rows(&e, &b, "SELECT quote FROM citations ORDER BY quote");
    assert_eq!(strings(&r, "quote"), some(&["from extract", "hand"]));
}

#[test]
fn empty_results_carry_the_schema_and_params_bind() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    let reader = e.query(&b, "SELECT source_id, page FROM items WHERE page > ?", Some("[100]")).unwrap();
    let schema = reader.schema();
    assert_eq!(schema.field(0).name(), "source_id");
    assert_eq!(schema.field(1).name(), "page");
    assert_eq!(reader.map(|b| b.unwrap().num_rows()).sum::<usize>(), 0);
}

#[test]
fn writes_outside_files_and_second_statements_are_refused() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    for sql in [
        "SELECT 1; DROP TABLE people",
        "COPY (SELECT 1) TO '/tmp/ll-escape.csv'",
        "SELECT * FROM read_csv('/etc/passwd')",
        "ATTACH '/tmp/ll-x.db'",
        "SET enable_external_access = true",
    ] {
        let err = e.query(&b, sql, None).err().unwrap_or_else(|| panic!("{sql} should be refused"));
        assert_eq!(err.code(), "query_error", "{sql}");
    }
}

#[test]
fn a_one_row_reader_keeps_the_shared_lock_until_dropped() {
    let (d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    let lock_path = d.path().join("pins").join("gc.lock");
    let exclusive_free = || {
        let f = OpenOptions::new().read(true).write(true).open(&lock_path).unwrap();
        unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 }
    };
    let mut reader = e.query(&b, "SELECT source_id FROM items LIMIT 1", None).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(!exclusive_free(), "GC must stay busy while a one-row stream is open");
    assert!(reader.next_batch().is_some());
    assert!(!exclusive_free(), "draining is not closing");
    drop(reader);
    assert!(exclusive_free(), "dropping the reader releases LOCK_SH");
}

#[test]
fn an_open_stream_reads_its_own_revision_after_gc_is_refused() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    let mut reader = e.query(&b, "SELECT source_id FROM items ORDER BY source_id", None).unwrap();
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "items", "replace_all": true,
        "rows": [{"source_id": "doc7", "item_key": "f1", "person": "a", "page": 1, "_ll_unit_id": "u7"}]}));
    let gc = call(&b, json!({"op": "gc"}));
    assert_eq!(gc["skipped_busy"], json!(true), "{gc}");
    let mut seen = Vec::new();
    while let Some(batch) = reader.next_batch() {
        seen.extend(strings(&[batch.unwrap()], "source_id"));
    }
    assert_eq!(seen, some(&["doc1", "doc1", "doc2"]));
    drop(reader);
    let gc = call(&b, json!({"op": "gc"}));
    assert_eq!(gc["skipped_busy"], json!(false), "{gc}");
    let r = rows(&e, &b, "SELECT source_id FROM items");
    assert_eq!(strings(&r, "source_id"), some(&["doc7"]));
}

#[test]
fn a_subject_key_named_field_still_gets_its_correction() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    call(&b, json!({"op": "define_relation", "name": "notes", "kind": "bulk", "key_cols": ["field"],
        "schema": [{"name": "field", "type": "VARCHAR"}, {"name": "caption", "type": "VARCHAR"}]}));
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "notes", "replaced_unit_ids": ["n1"],
        "rows": [{"field": "author", "caption": "Alice", "_ll_unit_id": "n1"}]}));
    call(&b, json!({"op": "write_override", "overwrite": true, "overrides": [
        {"target_relation": "notes", "subject_key": ["author"], "field": "caption", "value": "Bob"},
        {"target_relation": "notes", "subject_key": ["editor"], "field": "caption", "value": "Cy"}]}));
    assert_eq!(strings(&rows(&e, &b, "SELECT caption FROM notes"), "caption"), some(&["Bob"]));
    let un = rows(&e, &b, "SELECT subject_key_json FROM unmatched_overrides WHERE target_relation = 'notes'");
    assert_eq!(strings(&un, "subject_key_json").len(), 1);
}

#[test]
fn file_sizes_aggregate_as_numbers() {
    let (d, b) = tape();
    let src = d.path().join("incoming");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("small.txt"), b"ab").unwrap();
    std::fs::write(src.join("big.txt"), b"0123456789").unwrap();
    call(&b, json!({"op": "sync_folder", "folder": src.to_string_lossy()}));
    let e = QueryEngine::open(&b).unwrap();
    assert_eq!(ints(&rows(&e, &b, "SELECT max(size_bytes) AS largest FROM files"), "largest"), vec![10]);
}

#[test]
fn quotes_inside_literals_and_comments_do_not_hide_relations() {
    let (_d, b) = tape();
    let e = QueryEngine::open(&b).unwrap();
    for sql in [
        "SELECT '\"' AS quote_char, person FROM people ORDER BY person",
        "SELECT person -- a \" in a comment\nFROM people ORDER BY person",
        "SELECT person /* \" */ FROM people ORDER BY person",
        "SELECT 'it''s \"' AS q, person FROM people ORDER BY person",
    ] {
        let r = e.query(&b, sql, None).unwrap_or_else(|err| panic!("{sql}: {err}"));
        assert_eq!(r.map(|b| b.unwrap().num_rows()).sum::<usize>(), 2, "{sql}");
    }
}

#[test]
fn a_saved_view_cannot_carry_a_second_statement() {
    let (_d, b) = tape();
    call(&b, json!({"op": "define_relation", "name": "sneaky", "kind": "view",
        "sql_def": "SELECT 1 AS x; CREATE TEMP TABLE leaked AS SELECT 2"}));
    let e = QueryEngine::open(&b).unwrap();
    assert!(e.query(&b, "SELECT * FROM sneaky", None).is_err());
}

/// Every row of `sql`, rendered as text, from a plain DuckDB connection with the edition's tables and views.
fn edition_rows(dir: &std::path::Path, sql: &str) -> Vec<String> {
    let m: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let db = duckdb::Connection::open_in_memory().unwrap();
    for (name, t) in m["tables"].as_object().unwrap() {
        let path = dir.join(t["path"].as_str().unwrap());
        db.execute_batch(&format!("CREATE VIEW \"{name}\" AS SELECT * FROM read_parquet('{}')", path.display()))
            .unwrap();
    }
    for name in m["view_order"].as_array().unwrap() {
        let name = name.as_str().unwrap();
        db.execute_batch(&format!("CREATE VIEW \"{name}\" AS {}", m["views"][name].as_str().unwrap())).unwrap();
    }
    text_rows(&db, sql)
}

fn text_rows(db: &duckdb::Connection, sql: &str) -> Vec<String> {
    let mut stmt = db.prepare(&format!("SELECT CAST(COLUMNS(*) AS VARCHAR) FROM ({sql})")).unwrap();
    let n = stmt.column_count();
    let mut out = Vec::new();
    let mut q = stmt.query([]).unwrap();
    while let Some(r) = q.next().unwrap() {
        out.push((0..n).map(|i| r.get::<_, Option<String>>(i).unwrap().unwrap_or("∅".into())).collect::<Vec<_>>().join("|"));
    }
    out
}

fn live_rows(e: &QueryEngine, b: &Bucket, sql: &str) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let db = duckdb::Connection::open_in_memory().unwrap();
    let p = dir.path().join("live.parquet");
    let batches = rows(e, b, sql);
    let schema = batches.first().map(|b| b.schema()).unwrap_or_else(|| e.query(b, sql, None).unwrap().schema());
    let mut w = parquet::arrow::ArrowWriter::try_new(std::fs::File::create(&p).unwrap(), schema, None).unwrap();
    for batch in &batches {
        w.write(batch).unwrap();
    }
    w.close().unwrap();
    text_rows(&db, &format!("SELECT * FROM read_parquet('{}')", p.display()))
}

#[test]
fn a_published_edition_matches_live_sql() {
    let (d, b) = tape();
    // Sorts before the view it reads, so an edition reader needs `view_order`.
    call(&b, json!({"op": "define_relation", "name": "a_top_name", "kind": "view",
        "sql_def": "SELECT name FROM labeled_summary ORDER BY n DESC, name LIMIT 1"}));
    call(&b, json!({"op": "write_override", "overwrite": true, "overrides": [
        {"target_relation": "items", "subject_key": ["doc1", "f2"], "field": "person", "value": "a"},
        {"target_relation": "items", "subject_key": ["doc9", "f9"], "field": "page", "value": 9}]}));
    call(&b, json!({"op": "write_citations", "citations": [{"unit_ref": "doc1:1.0", "kind": "page",
        "version": 1, "payload": {"page": 2}, "quote": "hand"}]}));
    let out = d.path().join("edition");
    call(&b, json!({"op": "publish_edition", "out_dir": out.to_string_lossy(), "include_blobs": false}));
    let e = QueryEngine::open(&b).unwrap();
    for sql in [
        "SELECT * FROM items ORDER BY ALL",
        "SELECT * FROM people ORDER BY ALL",
        "SELECT * FROM labeled_items ORDER BY ALL",
        "SELECT * FROM labeled_summary ORDER BY ALL",
        "SELECT * FROM citations ORDER BY ALL",
        "SELECT * FROM unmatched_overrides ORDER BY ALL",
        "SELECT * FROM a_top_name",
    ] {
        let live = live_rows(&e, &b, sql);
        assert!(!live.is_empty(), "{sql}");
        assert_eq!(edition_rows(&out, sql), live, "{sql}");
    }
}

#[test]
fn publishing_refuses_saved_views_an_edition_cannot_run() {
    for def in ["SELECT count(*) AS n FROM files", "SELECT citation_ref FROM _citations_bulk"] {
        let (d, b) = tape();
        call(&b, json!({"op": "define_relation", "name": "leaky", "kind": "view", "sql_def": def}));
        let out = d.path().join("edition");
        let err = b.call(&json!({"op": "publish_edition", "out_dir": out.to_string_lossy()}).to_string(), None);
        let msg = err.expect_err(def).to_string();
        assert!(msg.contains("leaky") || msg.contains("_citations_bulk"), "{def}: {msg}");
        assert!(!out.join("manifest.json").exists(), "{def}");
    }
}

#[test]
fn binary_and_timestamp_values_decode_the_same_on_every_path() {
    let (d, b) = tape();
    let schema = json!([{"name": "id", "type": "BIGINT"}, {"name": "bin", "type": "BINARY"},
                        {"name": "ts", "type": "TIMESTAMP"}]);
    call(&b, json!({"op": "define_relation", "name": "bk", "kind": "bulk", "key_cols": ["id"], "schema": schema}));
    call(&b, json!({"op": "define_relation", "name": "mt", "kind": "mutable", "key_cols": ["id"], "schema": schema}));
    let rows = json!([
        {"id": 1, "bin": "616263", "ts": "2024-01-02T03:04:05+02:00"},
        {"id": 2, "bin": "00ff", "ts": 1704164645123456_i64},
        {"id": 3, "bin": "6869", "ts": "2024-01-02T01:04:05Z"}]);
    let mut bulk_rows = rows.clone();
    for r in bulk_rows.as_array_mut().unwrap() {
        r["_ll_unit_id"] = json!("u");
    }
    call(&b, json!({"op": "commit_bulk_parquet", "relation": "bk", "replaced_unit_ids": ["u"], "rows": bulk_rows}));
    call(&b, json!({"op": "write_mutable", "relation": "mt", "overwrite": true, "rows": rows}));
    let e = QueryEngine::open(&b).unwrap();
    let shape = |rel: &str| format!("SELECT id, hex(bin) AS bin, CAST(ts AS VARCHAR) AS ts FROM {rel} ORDER BY id");
    let bulk = live_rows(&e, &b, &shape("bk"));
    assert_eq!(bulk[0], "1|616263|2024-01-02 01:04:05+00");
    assert_eq!(bulk[1], "2|00FF|2024-01-02 03:04:05.123456+00");
    assert_eq!(live_rows(&e, &b, &shape("mt")), bulk);

    call(&b, json!({"op": "write_override", "overwrite": true, "overrides": [
        {"target_relation": "bk", "subject_key": [3], "field": "bin", "value": "00ff"},
        {"target_relation": "bk", "subject_key": [3], "field": "ts", "value": 1704164645123456_i64}]}));
    let corrected = live_rows(&e, &b, &shape("bk"));
    assert_eq!(corrected[2], "3|00FF|2024-01-02 03:04:05.123456+00");

    let out = d.path().join("edition");
    call(&b, json!({"op": "publish_edition", "out_dir": out.to_string_lossy(), "include_blobs": false}));
    assert_eq!(edition_rows(&out, &shape("bk")), corrected);
    assert_eq!(edition_rows(&out, &shape("mt")), bulk);
}
