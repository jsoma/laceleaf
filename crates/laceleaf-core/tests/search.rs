use laceleaf_core::Bucket;
use serde_json::{Value, json};

fn call(b: &Bucket, op: Value) -> Value {
    b.call(&op.to_string(), None)
        .unwrap_or_else(|e| panic!("op {op} failed: {e}"))
}

fn scalar_slice(s: &str, start: usize, end: usize) -> String {
    s.chars().skip(start).take(end - start).collect()
}

#[test]
fn fts_non_ascii_unicode_scalar_offsets_phrase_fuzzy_and_stale() {
    let td = tempfile::tempdir().unwrap();
    let b = Bucket::open(td.path()).unwrap();

    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "docs",
            "kind": "bulk",
            "key_cols": ["id"],
            "schema": [
                {"name": "id", "type": "BIGINT", "nullable": false},
                {"name": "body", "type": "VARCHAR", "nullable": true}
            ]
        }),
    );

    let non_ascii = "字🐭e\u{0301} café Alice lives in New York today";
    let reversed = "York has New rules without the phrase";
    call(
        &b,
        json!({
            "op": "commit_bulk_parquet",
            "relation": "docs",
            "replaced_unit_ids": ["d1", "d2"],
            "rows": [
                {"id": 1, "body": non_ascii, "_ll_unit_id": "d1"},
                {"id": 2, "body": reversed, "_ll_unit_id": "d2"}
            ]
        }),
    );

    let built = call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "docs_fts",
            "relation": "docs",
            "key_cols": ["id"],
            "text_cols": ["body"],
            "tokenizer": "default"
        }),
    );
    assert_eq!(built["doc_count"], json!(2));
    let idx_rev = built["rev"].as_i64().unwrap();

    // 1. Non-ASCII Unicode scalar offsets: '字'(0) '🐭'(1) 'e'(2) '\u{0301}'(3) ' '(4) 'café'(5..9) ' '(9) 'Alice'(10..15)
    let r_cafe = call(
        &b,
        json!({"op": "search_fts", "index_name": "docs_fts", "query": "café", "limit": 5}),
    );
    assert_eq!(r_cafe["stale"], json!(false));
    assert_eq!(r_cafe["index_rev"], json!(idx_rev));
    let h0 = &r_cafe["hits"][0];
    assert_eq!(h0["key"], json!([1]));
    let m0 = &h0["matches"][0];
    assert_eq!(m0["field"], json!("body"));
    let s = m0["start"].as_u64().unwrap() as usize;
    let e = m0["end"].as_u64().unwrap() as usize;
    assert_eq!((s, e), (5, 9));
    assert_eq!(scalar_slice(non_ascii, s, e), "café");

    // 2. Quoted exact phrase matches doc 1 only, not doc 2 ("York has New...").
    let r_phrase = call(
        &b,
        json!({"op": "search_fts", "index_name": "docs_fts", "query": "\"new york\"", "limit": 5}),
    );
    let hits = r_phrase["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["key"], json!([1]));
    let pm = &hits[0]["matches"][0];
    let ps = pm["start"].as_u64().unwrap() as usize;
    let pe = pm["end"].as_u64().unwrap() as usize;
    assert_eq!(scalar_slice(non_ascii, ps, pe), "New York");

    // 3. Fuzzy edit distance 1 matches "Alcie" -> "Alice" at exact scalar range [10, 15).
    let r_fuzzy = call(
        &b,
        json!({"op": "search_fts", "index_name": "docs_fts", "query": "Alcie", "limit": 5, "fuzzy_distance": 1}),
    );
    let fh = r_fuzzy["hits"].as_array().unwrap();
    assert_eq!(fh.len(), 1);
    assert_eq!(fh[0]["key"], json!([1]));
    let fm = &fh[0]["matches"][0];
    let fs = fm["start"].as_u64().unwrap() as usize;
    let fe = fm["end"].as_u64().unwrap() as usize;
    assert_eq!((fs, fe), (10, 15));
    assert_eq!(scalar_slice(non_ascii, fs, fe), "Alice");

    // 4. Override marks index stale -> rebuild picks up override text and clears stale flag.
    call(
        &b,
        json!({
            "op": "write_override",
            "overwrite": true,
            "overrides": [{
                "target_relation": "docs",
                "subject_key": [2],
                "field": "body",
                "value": "Override mentions Whistleblower clearly"
            }]
        }),
    );
    let r_stale = call(
        &b,
        json!({"op": "search_fts", "index_name": "docs_fts", "query": "Whistleblower", "limit": 5}),
    );
    assert_eq!(r_stale["stale"], json!(true));
    assert!(r_stale["rev"].as_i64().unwrap() > r_stale["index_rev"].as_i64().unwrap());
    assert_eq!(r_stale["hits"].as_array().unwrap().len(), 0);

    let rebuilt = call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "docs_fts",
            "relation": "docs",
            "key_cols": ["id"],
            "text_cols": ["body"]
        }),
    );
    assert_eq!(rebuilt["doc_count"], json!(2));
    let r_fresh = call(
        &b,
        json!({"op": "search_fts", "index_name": "docs_fts", "query": "Whistleblower", "limit": 5}),
    );
    assert_eq!(r_fresh["stale"], json!(false));
    assert_eq!(r_fresh["hits"][0]["key"], json!([2]));

    // 5. Disposable rebuild: wiping `<bucket>/search` fails cleanly then rebuilds.
    std::fs::remove_dir_all(td.path().join("search")).unwrap();
    let err = b
        .call(
            &json!({"op": "search_fts", "index_name": "docs_fts", "query": "Alice"}).to_string(),
            None,
        )
        .err()
        .unwrap();
    assert_eq!(err.code(), "not_found");
    call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "docs_fts",
            "relation": "docs",
            "key_cols": ["id"],
            "text_cols": ["body"]
        }),
    );
    let r_rebuilt = call(
        &b,
        json!({"op": "search_fts", "index_name": "docs_fts", "query": "Alice"}),
    );
    assert_eq!(r_rebuilt["hits"][0]["key"], json!([1]));
}

#[test]
fn fts_cjk_tokenizer_exact_scalar_offsets() {
    let td = tempfile::tempdir().unwrap();
    let b = Bucket::open(td.path()).unwrap();

    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "jp",
            "kind": "bulk",
            "key_cols": ["id"],
            "schema": [
                {"name": "id", "type": "BIGINT", "nullable": false},
                {"name": "text", "type": "VARCHAR", "nullable": false}
            ]
        }),
    );
    let s1 = "東京都新宿区の議事録";
    let s2 = "大阪府梅田の報告書";
    call(
        &b,
        json!({
            "op": "commit_bulk_parquet",
            "relation": "jp",
            "replaced_unit_ids": ["j1", "j2"],
            "rows": [
                {"id": 1, "text": s1, "_ll_unit_id": "j1"},
                {"id": 2, "text": s2, "_ll_unit_id": "j2"}
            ]
        }),
    );
    call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "jp_cjk",
            "relation": "jp",
            "key_cols": ["id"],
            "text_cols": ["text"],
            "tokenizer": "cjk"
        }),
    );
    let r = call(
        &b,
        json!({"op": "search_fts", "index_name": "jp_cjk", "query": "新宿", "limit": 5}),
    );
    let hits = r["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["key"], json!([1]));
    let m = &hits[0]["matches"][0];
    let start = m["start"].as_u64().unwrap() as usize;
    let end = m["end"].as_u64().unwrap() as usize;
    assert_eq!((start, end), (3, 5));
    assert_eq!(scalar_slice(s1, start, end), "新宿");
}

#[test]
fn vector_cosine_top_k_and_hybrid_rrf_fusion() {
    let td = tempfile::tempdir().unwrap();
    let b = Bucket::open(td.path()).unwrap();

    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "clips",
            "kind": "bulk",
            "key_cols": ["clip_id"],
            "schema": [
                {"name": "clip_id", "type": "VARCHAR", "nullable": false},
                {"name": "transcript", "type": "VARCHAR", "nullable": true},
                {"name": "emb", "type": "FLOAT[]", "nullable": true}
            ]
        }),
    );
    call(
        &b,
        json!({
            "op": "commit_bulk_parquet",
            "relation": "clips",
            "replaced_unit_ids": ["c1", "c2", "c3", "c4"],
            "rows": [
                {"clip_id": "c1", "transcript": "budget hearing at city hall", "emb": [1.0, 0.0, 0.0], "_ll_unit_id": "c1"},
                {"clip_id": "c2", "transcript": "budget hearing with mayor", "emb": [0.95, 0.31, 0.0], "_ll_unit_id": "c2"},
                {"clip_id": "c3", "transcript": "weather forecast sunny", "emb": [0.0, 1.0, 0.0], "_ll_unit_id": "c3"},
                {"clip_id": "c4", "transcript": "missing embedding clip", "emb": null, "_ll_unit_id": "c4"}
            ]
        }),
    );

    // 1. Pure cosine top-k (null embedding skipped cleanly).
    let v_res = call(
        &b,
        json!({
            "op": "search_vectors",
            "relation": "clips",
            "key_cols": ["clip_id"],
            "vector_col": "emb",
            "query_vector": [1.0, 0.0, 0.0],
            "limit": 2
        }),
    );
    let hits = v_res["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["key"], json!(["c1"]));
    assert!((hits[0]["score"].as_f64().unwrap() - 1.0).abs() < 1e-5);
    assert_eq!(hits[1]["key"], json!(["c2"]));

    // 2. Dimension mismatch fails cleanly with invalid_argument.
    let err = b
        .call(
            &json!({
                "op": "search_vectors",
                "relation": "clips",
                "key_cols": ["clip_id"],
                "vector_col": "emb",
                "query_vector": [1.0, 0.0],
                "limit": 2
            })
            .to_string(),
            None,
        )
        .err()
        .unwrap();
    assert_eq!(err.code(), "invalid_argument");

    // 3. Hybrid RRF fusion combining vector similarity + Tantivy BM25.
    call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "clips_fts",
            "relation": "clips",
            "key_cols": ["clip_id"],
            "text_cols": ["transcript"]
        }),
    );
    let h_res = call(
        &b,
        json!({
            "op": "search_vectors",
            "relation": "clips",
            "key_cols": ["clip_id"],
            "vector_col": "emb",
            "query_vector": [0.95, 0.31, 0.0],
            "limit": 3,
            "fts_index": "clips_fts",
            "fts_query": "mayor",
            "rrf_k": 60
        }),
    );
    assert_eq!(h_res["fts_stale"], json!(false));
    let hhits = h_res["hits"].as_array().unwrap();
    assert_eq!(hhits[0]["key"], json!(["c2"]));
    assert!(hhits[0]["vector_score"].as_f64().is_some());
    assert!(hhits[0]["fts_score"].as_f64().is_some());
}

#[test]
fn search_read_only_saved_view_and_validation_guards() {
    let td = tempfile::tempdir().unwrap();
    let b = Bucket::open(td.path()).unwrap();

    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "notes",
            "kind": "mutable",
            "key_cols": ["id"],
            "schema": [
                {"name": "id", "type": "BIGINT", "nullable": false},
                {"name": "text", "type": "VARCHAR", "nullable": false},
                {"name": "vec", "type": "FLOAT[]", "nullable": false}
            ]
        }),
    );
    call(
        &b,
        json!({
            "op": "write_mutable",
            "relation": "notes",
            "overwrite": true,
            "rows": [
                {"id": 10, "text": "municipal bond audit", "vec": [1.0, 0.0]},
                {"id": 20, "text": "park tree survey", "vec": [0.0, 1.0]}
            ]
        }),
    );
    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "notes_v",
            "kind": "view",
            "key_cols": ["id"],
            "sql_def": "SELECT id, text, vec FROM notes"
        }),
    );

    // Validation guards on RW handle.
    for bad in [
        json!({"op": "build_fts_index", "index_name": "../escape", "relation": "notes_v", "key_cols": ["id"], "text_cols": ["text"]}),
        json!({"op": "build_fts_index", "index_name": "ok", "relation": "notes_v", "key_cols": ["id"], "text_cols": ["_ll_key_json"]}),
        json!({"op": "search_fts", "index_name": "ok", "query": "bond", "fuzzy_distance": 3}),
        json!({"op": "search_vectors", "relation": "notes_v", "key_cols": ["id"], "vector_col": "vec", "query_vector": []}),
        json!({"op": "search_vectors", "relation": "notes_v", "key_cols": ["id"], "vector_col": "vec", "query_vector": [1.0, 0.0], "fts_index": "ok", "fts_query": "bond", "rrf_k": 0.0}),
    ] {
        assert_eq!(
            b.call(&bad.to_string(), None).err().unwrap().code(),
            "invalid_argument",
            "expected invalid_argument for {bad}"
        );
    }

    // Build index over a saved view.
    let built = call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "notes_v_fts",
            "relation": "notes_v",
            "key_cols": ["id"],
            "text_cols": ["text"]
        }),
    );
    assert_eq!(built["doc_count"], json!(2));

    // Read-only handle rejects build_fts_index but serves search_fts and search_vectors.
    let ro = Bucket::open_read_only(td.path()).unwrap();
    let ro_err = ro
        .call(
            &json!({
                "op": "build_fts_index",
                "index_name": "notes_v_fts",
                "relation": "notes_v",
                "key_cols": ["id"],
                "text_cols": ["text"]
            })
            .to_string(),
            None,
        )
        .err()
        .unwrap();
    assert_eq!(ro_err.code(), "read_only");

    let fts = call(
        &ro,
        json!({"op": "search_fts", "index_name": "notes_v_fts", "query": "bond", "limit": 5}),
    );
    assert_eq!(fts["stale"], json!(false));
    assert_eq!(fts["hits"][0]["key"], json!([10]));

    let vec = call(
        &ro,
        json!({
            "op": "search_vectors",
            "relation": "notes_v",
            "key_cols": ["id"],
            "vector_col": "vec",
            "query_vector": [0.0, 1.0],
            "limit": 1
        }),
    );
    assert_eq!(vec["hits"][0]["key"], json!([20]));
}

#[test]
fn cjk_quoted_phrase_excludes_non_contiguous_and_handles_dotted_i() {
    let td = tempfile::tempdir().unwrap();
    let b = Bucket::open(td.path()).unwrap();

    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "caps",
            "kind": "bulk",
            "key_cols": ["id"],
            "schema": [
                {"name": "id", "type": "BIGINT", "nullable": false},
                {"name": "caption", "type": "VARCHAR", "nullable": false},
                {"name": "emb", "type": "FLOAT[]", "nullable": false}
            ]
        }),
    );
    let r2 = "İ東京都";
    call(
        &b,
        json!({
            "op": "commit_bulk_parquet",
            "relation": "caps",
            "replaced_unit_ids": ["u0", "u1", "u2", "u3"],
            "rows": [
                {"id": 0, "caption": "東京都", "emb": [1.0, 0.0], "_ll_unit_id": "u0"},
                {"id": 1, "caption": "東京X京都", "emb": [0.9, 0.1], "_ll_unit_id": "u1"},
                {"id": 2, "caption": r2, "emb": [0.8, 0.2], "_ll_unit_id": "u2"},
                {"id": 3, "caption": "Alice", "emb": [0.0, 1.0], "_ll_unit_id": "u3"}
            ]
        }),
    );
    call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "caps_cjk",
            "relation": "caps",
            "key_cols": ["id"],
            "text_cols": ["caption"],
            "tokenizer": "cjk"
        }),
    );

    // Quoted "東京都" must NOT return "東京X京都" (id 1), and must return exact span [1, 4) on "İ東京都" (id 2).
    let q_res = call(
        &b,
        json!({"op": "search_fts", "index_name": "caps_cjk", "query": "\"東京都\"", "limit": 2}),
    );
    let hits = q_res["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2, "expected only ids 0 and 2, got {hits:?}");
    let mut keys: Vec<i64> = hits.iter().map(|h| h["key"][0].as_i64().unwrap()).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec![0, 2]);
    let hit2 = hits.iter().find(|h| h["key"] == json!([2])).unwrap();
    let m2 = &hit2["matches"][0];
    let s2 = m2["start"].as_u64().unwrap() as usize;
    let e2 = m2["end"].as_u64().unwrap() as usize;
    assert_eq!((s2, e2), (1, 4));
    assert_eq!(scalar_slice(r2, s2, e2), "東京都");

    // Unquoted 東京 also returns exact scalar span [1, 3) on "İ東京都".
    let u_res = call(
        &b,
        json!({"op": "search_fts", "index_name": "caps_cjk", "query": "東京", "limit": 5}),
    );
    let u_hit2 = u_res["hits"]
        .as_array()
        .unwrap()
        .iter()
        .find(|h| h["key"] == json!([2]))
        .unwrap();
    let um = &u_hit2["matches"][0];
    let us = um["start"].as_u64().unwrap() as usize;
    let ue = um["end"].as_u64().unwrap() as usize;
    assert_eq!((us, ue), (1, 3));
    assert_eq!(scalar_slice(r2, us, ue), "東京");

    // Hybrid search must reject mismatched key_cols or relation against fts_index metadata.
    call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "caps_by_caption",
            "relation": "caps",
            "key_cols": ["caption"],
            "text_cols": ["caption"]
        }),
    );
    let bad_keys = b
        .call(
            &json!({
                "op": "search_vectors",
                "relation": "caps",
                "key_cols": ["id"],
                "vector_col": "emb",
                "query_vector": [1.0, 0.0],
                "limit": 5,
                "fts_index": "caps_by_caption",
                "fts_query": "Alice"
            })
            .to_string(),
            None,
        )
        .err()
        .unwrap();
    assert_eq!(bad_keys.code(), "invalid_argument");

    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "other_caps",
            "kind": "bulk",
            "key_cols": ["id"],
            "schema": [
                {"name": "id", "type": "BIGINT", "nullable": false},
                {"name": "emb", "type": "FLOAT[]", "nullable": false}
            ]
        }),
    );
    let bad_rel = b
        .call(
            &json!({
                "op": "search_vectors",
                "relation": "other_caps",
                "key_cols": ["id"],
                "vector_col": "emb",
                "query_vector": [1.0, 0.0],
                "limit": 5,
                "fts_index": "caps_cjk",
                "fts_query": "東京"
            })
            .to_string(),
            None,
        )
        .err()
        .unwrap();
    assert_eq!(bad_rel.code(), "invalid_argument");
}

#[test]
fn ordinary_journalistic_queries_multi_token_highlights_and_huge_limit() {
    let td = tempfile::tempdir().unwrap();
    let b = Bucket::open(td.path()).unwrap();

    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "quotes",
            "kind": "bulk",
            "key_cols": ["id"],
            "schema": [
                {"name": "id", "type": "BIGINT", "nullable": false},
                {"name": "text", "type": "VARCHAR", "nullable": false},
                {"name": "emb", "type": "FLOAT[]", "nullable": false}
            ]
        }),
    );
    let s1 = "Mr. O'Brien (D) said yes";
    let s2 = "starts at 10:30 with covid-19 updates";
    let s3 = "e-mail me at mail e";
    let s4 = "İ Alice testified at §12:4";
    call(
        &b,
        json!({
            "op": "commit_bulk_parquet",
            "relation": "quotes",
            "replaced_unit_ids": ["q1", "q2", "q3", "q4"],
            "rows": [
                {"id": 1, "text": s1, "emb": [1.0, 0.0], "_ll_unit_id": "q1"},
                {"id": 2, "text": s2, "emb": [0.5, 0.5], "_ll_unit_id": "q2"},
                {"id": 3, "text": s3, "emb": [0.0, 1.0], "_ll_unit_id": "q3"},
                {"id": 4, "text": s4, "emb": [0.2, 0.8], "_ll_unit_id": "q4"}
            ]
        }),
    );
    call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "quotes_fts",
            "relation": "quotes",
            "key_cols": ["id"],
            "text_cols": ["text"]
        }),
    );

    // Apostrophe: O'Brien
    let r_ob = call(
        &b,
        json!({"op": "search_fts", "index_name": "quotes_fts", "query": "O'Brien", "limit": 5}),
    );
    assert_eq!(r_ob["hits"].as_array().unwrap().len(), 1);
    assert_eq!(r_ob["hits"][0]["key"], json!([1]));
    let m_ob = &r_ob["hits"][0]["matches"][0];
    assert_eq!(
        scalar_slice(
            s1,
            m_ob["start"].as_u64().unwrap() as usize,
            m_ob["end"].as_u64().unwrap() as usize
        ),
        "O'Brien"
    );

    // Colon in time (non-field prefix): 10:30
    let r_time = call(
        &b,
        json!({"op": "search_fts", "index_name": "quotes_fts", "query": "10:30", "limit": 5}),
    );
    assert_eq!(r_time["hits"].as_array().unwrap().len(), 1);
    assert_eq!(r_time["hits"][0]["key"], json!([2]));
    let m_time = &r_time["hits"][0]["matches"][0];
    assert_eq!(
        scalar_slice(
            s2,
            m_time["start"].as_u64().unwrap() as usize,
            m_time["end"].as_u64().unwrap() as usize
        ),
        "10:30"
    );

    // Unbalanced parenthesis and section citation do not error.
    let r_paren = call(
        &b,
        json!({"op": "search_fts", "index_name": "quotes_fts", "query": "said (yes", "limit": 5}),
    );
    assert_eq!(r_paren["hits"][0]["key"], json!([1]));
    let r_sec = call(
        &b,
        json!({"op": "search_fts", "index_name": "quotes_fts", "query": "§12:4", "limit": 5}),
    );
    assert_eq!(r_sec["hits"][0]["key"], json!([4]));

    // Multi-token word `e-mail` highlights ONLY (0, 6), never lone `mail` or `e`.
    let r_mail = call(
        &b,
        json!({"op": "search_fts", "index_name": "quotes_fts", "query": "e-mail", "limit": 5}),
    );
    let m_mail = r_mail["hits"][0]["matches"].as_array().unwrap();
    assert_eq!(m_mail.len(), 1, "expected only e-mail span, got {m_mail:?}");
    assert_eq!(
        (
            m_mail[0]["start"].as_u64().unwrap(),
            m_mail[0]["end"].as_u64().unwrap()
        ),
        (0, 6)
    );
    assert_eq!(scalar_slice(s3, 0, 6), "e-mail");

    // Dotted I with default tokenizer preserves exact scalar offset for Alice: [2, 7).
    let r_alice = call(
        &b,
        json!({"op": "search_fts", "index_name": "quotes_fts", "query": "Alice", "limit": 5}),
    );
    let m_a = &r_alice["hits"][0]["matches"][0];
    assert_eq!(
        (m_a["start"].as_u64().unwrap(), m_a["end"].as_u64().unwrap()),
        (2, 7)
    );
    assert_eq!(scalar_slice(s4, 2, 7), "Alice");

    // Huge limit (1 trillion) must clamp safely without aborting or overflowing.
    let r_huge_fts = call(
        &b,
        json!({"op": "search_fts", "index_name": "quotes_fts", "query": "Alice", "limit": 1_000_000_000_000u64}),
    );
    assert_eq!(r_huge_fts["hits"].as_array().unwrap().len(), 1);
    let r_huge_vec = call(
        &b,
        json!({
            "op": "search_vectors",
            "relation": "quotes",
            "key_cols": ["id"],
            "vector_col": "emb",
            "query_vector": [1.0, 0.0],
            "limit": 1_000_000_000_000u64,
            "fts_index": "quotes_fts",
            "fts_query": "Alice"
        }),
    );
    assert_eq!(r_huge_vec["hits"].as_array().unwrap().len(), 4);
}

#[test]
fn extended_column_types_and_concurrent_rebuild_safety() {
    let td = tempfile::tempdir().unwrap();
    let b = Bucket::open(td.path()).unwrap();

    call(
        &b,
        json!({
            "op": "define_relation",
            "name": "events",
            "kind": "bulk",
            "key_cols": ["at"],
            "schema": [
                {"name": "at", "type": "TIMESTAMP", "nullable": false},
                {"name": "tags", "type": "VARCHAR[]", "nullable": true},
                {"name": "note", "type": "VARCHAR", "nullable": true}
            ]
        }),
    );
    let ts1 = "2026-01-02T03:04:05Z";
    let ts2 = "2026-01-03T04:05:06Z";
    call(
        &b,
        json!({
            "op": "commit_bulk_parquet",
            "relation": "events",
            "replaced_unit_ids": ["e1", "e2"],
            "rows": [
                {"at": ts1, "tags": ["city hall", "budget"], "note": "gen0", "_ll_unit_id": "e1"},
                {"at": ts2, "tags": ["parks"], "note": "gen0", "_ll_unit_id": "e2"}
            ]
        }),
    );
    call(
        &b,
        json!({
            "op": "build_fts_index",
            "index_name": "events_fts",
            "relation": "events",
            "key_cols": ["at"],
            "text_cols": ["tags", "note", "at"]
        }),
    );
    let r_tag = call(
        &b,
        json!({"op": "search_fts", "index_name": "events_fts", "query": "budget", "limit": 5}),
    );
    assert_eq!(r_tag["hits"][0]["key"], json!([ts1]));

    // Returned TIMESTAMP key works directly as a write_override subject_key.
    call(
        &b,
        json!({
            "op": "write_override",
            "overwrite": true,
            "overrides": [{
                "target_relation": "events",
                "subject_key": r_tag["hits"][0]["key"],
                "field": "note",
                "value": "gen1"
            }]
        }),
    );

    // Concurrent rebuilds + searches across separate Bucket handles must never see a missing or corrupted index.
    let dir = td.path().to_path_buf();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut readers = Vec::new();
    for _ in 0..2 {
        let rdir = dir.clone();
        let rstop = stop.clone();
        readers.push(std::thread::spawn(move || {
            let rb = Bucket::open_read_only(&rdir).unwrap();
            let mut reads = 0usize;
            while !rstop.load(std::sync::atomic::Ordering::Relaxed) || reads < 5 {
                let res = rb
                    .call(
                        &json!({"op": "search_fts", "index_name": "events_fts", "query": "budget", "limit": 5})
                            .to_string(),
                        None,
                    )
                    .expect("concurrent search_fts must not fail during swap");
                assert_eq!(res["hits"].as_array().unwrap().len(), 1);
                reads += 1;
            }
        }));
    }
    for i in 0..10 {
        call(
            &b,
            json!({
                "op": "write_override",
                "overwrite": true,
                "overrides": [{
                    "target_relation": "events",
                    "subject_key": [ts1],
                    "field": "note",
                    "value": format!("gen{i}")
                }]
            }),
        );
        call(
            &b,
            json!({
                "op": "build_fts_index",
                "index_name": "events_fts",
                "relation": "events",
                "key_cols": ["at"],
                "text_cols": ["tags", "note", "at"]
            }),
        );
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for h in readers {
        h.join().unwrap();
    }

    // Tight zero-pause search loop must not leak background file-watcher threads.
    for _ in 0..200 {
        let res = call(
            &b,
            json!({"op": "search_fts", "index_name": "events_fts", "query": "budget", "limit": 5}),
        );
        assert_eq!(res["hits"].as_array().unwrap().len(), 1);
    }
}
