use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{
    Field, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions,
    Value as TantivyValue,
};
use tantivy::tokenizer::{LowerCaser, NgramTokenizer, SimpleTokenizer, TextAnalyzer, TokenStream};
use tantivy::{Index, TantivyDocument};

use crate::Bucket;
use crate::error::{CoreError, CoreResult};
use crate::identity::canonical_json;
use crate::query::QueryEngine;
use crate::query::views::ident;
use crate::search::{arrow_scalar_to_json, validate_index_name};

const TOK_DEFAULT: &str = "ll_default";
const TOK_CJK: &str = "ll_cjk";
const WRITER_HEAP_BYTES: usize = 15_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildFtsIndexRequest {
    pub index_name: String,
    pub relation: String,
    pub key_cols: Vec<String>,
    pub text_cols: Vec<String>,
    #[serde(default = "default_tokenizer")]
    pub tokenizer: String,
}

fn default_tokenizer() -> String {
    "default".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildFtsIndexResult {
    pub index_name: String,
    pub rev: i64,
    pub doc_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchFtsRequest {
    pub index_name: String,
    pub query: String,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default)]
    pub fuzzy_distance: u8,
}

fn default_limit() -> usize {
    20
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FtsMatch {
    pub field: String,
    /// Zero-based inclusive Unicode scalar offset in the full field text.
    pub start: usize,
    /// Zero-based exclusive Unicode scalar offset in the full field text.
    pub end: usize,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtsHit {
    pub key: Vec<Value>,
    pub score: f64,
    pub matches: Vec<FtsMatch>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchFtsResult {
    pub rev: i64,
    pub index_rev: i64,
    pub stale: bool,
    pub hits: Vec<FtsHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct IndexMeta {
    index_name: String,
    relation: String,
    key_cols: Vec<String>,
    text_cols: Vec<String>,
    tokenizer: String,
    indexed_rev: i64,
    doc_count: usize,
}

fn tantivy_err(e: impl std::fmt::Display) -> CoreError {
    CoreError::Internal(format!("tantivy: {e}"))
}

fn tokenizer_id(name: &str) -> CoreResult<&'static str> {
    match name {
        "default" => Ok(TOK_DEFAULT),
        "cjk" => Ok(TOK_CJK),
        other => Err(CoreError::InvalidArgument(format!(
            "unsupported tokenizer {other:?}; expected \"default\" or \"cjk\""
        ))),
    }
}

fn make_analyzer(tok_name: &str) -> CoreResult<TextAnalyzer> {
    match tok_name {
        "default" => Ok(TextAnalyzer::builder(SimpleTokenizer::default())
            .filter(LowerCaser)
            .build()),
        "cjk" => {
            let ngram = NgramTokenizer::new(1, 2, false).map_err(tantivy_err)?;
            Ok(TextAnalyzer::builder(ngram).filter(LowerCaser).build())
        }
        other => Err(CoreError::InvalidArgument(format!(
            "unsupported tokenizer {other:?}; expected \"default\" or \"cjk\""
        ))),
    }
}

fn register_tokenizers(index: &Index) -> CoreResult<()> {
    let mgr = index.tokenizers();
    mgr.register(TOK_DEFAULT, make_analyzer("default")?);
    mgr.register(TOK_CJK, make_analyzer("cjk")?);
    Ok(())
}

fn index_dir(bucket_dir: &Path, index_name: &str) -> PathBuf {
    bucket_dir.join("search").join(index_name)
}

/// Build (or atomically rebuild) a disposable Tantivy BM25 index under `<bucket>/search/<index_name>/`
/// from the live effective view of `req.relation`.
pub fn build_fts_index(
    bucket: &Bucket,
    req: &BuildFtsIndexRequest,
) -> CoreResult<BuildFtsIndexResult> {
    if bucket.is_read_only() {
        return Err(CoreError::ReadOnly(
            "cannot build_fts_index on a read-only bucket".into(),
        ));
    }
    validate_index_name(&req.index_name)?;
    if req.key_cols.is_empty() {
        return Err(CoreError::InvalidArgument(
            "build_fts_index requires non-empty key_cols".into(),
        ));
    }
    if req.text_cols.is_empty() {
        return Err(CoreError::InvalidArgument(
            "build_fts_index requires non-empty text_cols".into(),
        ));
    }
    let tok_id = tokenizer_id(&req.tokenizer)?;

    // Ensure no duplicate or reserved text_cols.
    let mut seen_cols = BTreeSet::new();
    for c in &req.text_cols {
        if c == "_ll_key_json" {
            return Err(CoreError::InvalidArgument(
                "text_col \"_ll_key_json\" is reserved".into(),
            ));
        }
        if !seen_cols.insert(c.as_str()) {
            return Err(CoreError::InvalidArgument(format!(
                "duplicate text_col {c:?}"
            )));
        }
    }

    // Read rows from the live effective view (bulk+overrides, mutable, or saved view).
    let mut select_cols: Vec<String> = req.key_cols.iter().map(|c| ident(c)).collect();
    select_cols.extend(req.text_cols.iter().map(|c| ident(c)));
    let sql = format!(
        "SELECT {} FROM {}",
        select_cols.join(", "),
        ident(&req.relation)
    );

    let engine = QueryEngine::open(bucket)?;
    let reader = engine.query(bucket, &sql, None)?;
    let indexed_rev = reader.snapshot_rev();

    // Build Tantivy schema.
    let mut sb = Schema::builder();
    let key_field = sb.add_text_field("_ll_key_json", STRING | STORED);
    let text_opts = TextOptions::default()
        .set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer(tok_id)
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
        )
        .set_stored();
    let mut text_fields: Vec<(String, Field)> = Vec::with_capacity(req.text_cols.len());
    for col in &req.text_cols {
        let f = sb.add_text_field(col, text_opts.clone());
        text_fields.push((col.clone(), f));
    }
    let schema = sb.build();

    let search_root = bucket.path().join("search");
    fs::create_dir_all(&search_root)?;
    let tmp_dir = search_root.join(format!(".{}.{}.tmp", req.index_name, uuid::Uuid::new_v4()));
    fs::create_dir_all(&tmp_dir)?;

    let build_res: CoreResult<usize> = (|| {
        let index = Index::create_in_dir(&tmp_dir, schema).map_err(tantivy_err)?;
        register_tokenizers(&index)?;
        let mut writer = index.writer(WRITER_HEAP_BYTES).map_err(tantivy_err)?;

        let k_count = req.key_cols.len();
        let mut doc_count = 0usize;
        for batch_res in reader {
            let batch = batch_res.map_err(|e| CoreError::Query(e.to_string()))?;
            for row in 0..batch.num_rows() {
                let mut key_vals = Vec::with_capacity(k_count);
                for ki in 0..k_count {
                    key_vals.push(arrow_scalar_to_json(batch.column(ki).as_ref(), row)?);
                }
                let key_json = canonical_json(&Value::Array(key_vals))?;

                let mut doc = TantivyDocument::new();
                doc.add_text(key_field, &key_json);
                for (ti, (_col_name, field)) in text_fields.iter().enumerate() {
                    let val = arrow_scalar_to_json(batch.column(k_count + ti).as_ref(), row)?;
                    if let Some(s) = match val {
                        Value::Null => None,
                        Value::String(s) => Some(s),
                        other => Some(canonical_json(&other)?),
                    } {
                        doc.add_text(*field, &s);
                    }
                }
                writer.add_document(doc).map_err(tantivy_err)?;
                doc_count += 1;
            }
        }
        writer.commit().map_err(tantivy_err)?;

        let meta = IndexMeta {
            index_name: req.index_name.clone(),
            relation: req.relation.clone(),
            key_cols: req.key_cols.clone(),
            text_cols: req.text_cols.clone(),
            tokenizer: req.tokenizer.clone(),
            indexed_rev,
            doc_count,
        };
        fs::write(
            tmp_dir.join("laceleaf_meta.json"),
            serde_json::to_string_pretty(&meta)?,
        )?;
        Ok(doc_count)
    })();

    let doc_count = match build_res {
        Ok(n) => n,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }
    };

    // Atomically swap new index directory into place.
    let final_dir = index_dir(bucket.path(), &req.index_name);
    let old_dir = search_root.join(format!(".{}.{}.old", req.index_name, uuid::Uuid::new_v4()));
    let moved_old = if final_dir.exists() {
        fs::rename(&final_dir, &old_dir)?;
        true
    } else {
        false
    };
    if let Err(e) = fs::rename(&tmp_dir, &final_dir) {
        if moved_old {
            let _ = fs::rename(&old_dir, &final_dir);
        }
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(e.into());
    }
    if moved_old {
        let _ = fs::remove_dir_all(&old_dir);
    }

    Ok(BuildFtsIndexResult {
        index_name: req.index_name.clone(),
        rev: indexed_rev,
        doc_count,
    })
}

#[derive(Debug)]
struct QuerySpec {
    /// `(optional_field, phrase_tokens)`
    phrases: Vec<(Option<String>, Vec<String>)>,
    /// `(optional_field, single_token)`
    terms: Vec<(Option<String>, String)>,
}

fn tokenize_with_offsets(analyzer: &mut TextAnalyzer, text: &str) -> Vec<(String, usize, usize)> {
    let mut stream = analyzer.token_stream(text);
    let mut out = Vec::new();
    while stream.advance() {
        let tok = stream.token();
        out.push((tok.text.clone(), tok.offset_from, tok.offset_to));
    }
    out
}

fn parse_query_for_highlights(raw: &str, tokenizer_name: &str) -> CoreResult<QuerySpec> {
    let mut analyzer = make_analyzer(tokenizer_name)?;
    let mut phrases = Vec::new();
    let mut terms = Vec::new();
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut i = 0;

    while i < n {
        while i < n && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        // Skip negated clauses (`-term` or `-"phrase"`).
        let negated = if chars[i] == '-' {
            i += 1;
            true
        } else {
            false
        };
        if i >= n {
            break;
        }

        // Optional `field:` prefix.
        let mut field_prefix: Option<String> = None;
        let start = i;
        if chars[i] != '"' {
            let mut j = i;
            while j < n && (chars[j].is_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            if j > i && j < n && chars[j] == ':' {
                field_prefix = Some(chars[i..j].iter().collect());
                i = j + 1;
            }
        }
        if i >= n {
            break;
        }

        if chars[i] == '"' {
            i += 1;
            let p_start = i;
            while i < n && chars[i] != '"' {
                i += 1;
            }
            let phrase_text: String = chars[p_start..i].iter().collect();
            if i < n && chars[i] == '"' {
                i += 1;
            }
            if !negated {
                let p_toks: Vec<String> = tokenize_with_offsets(&mut analyzer, &phrase_text)
                    .into_iter()
                    .map(|(t, _, _)| t)
                    .collect();
                if !p_toks.is_empty() {
                    phrases.push((field_prefix, p_toks));
                }
            }
        } else {
            let t_start = i;
            while i < n && !chars[i].is_whitespace() && chars[i] != '"' {
                i += 1;
            }
            let word: String = chars[t_start..i].iter().collect();
            if start == t_start && matches!(word.as_str(), "AND" | "OR" | "NOT") {
                continue;
            }
            if !negated {
                let w_toks: Vec<String> = tokenize_with_offsets(&mut analyzer, &word)
                    .into_iter()
                    .map(|(t, _, _)| t)
                    .collect();
                if tokenizer_name == "cjk" && w_toks.len() > 1 {
                    phrases.push((field_prefix, w_toks));
                } else {
                    for t in w_toks {
                        terms.push((field_prefix.clone(), t));
                    }
                }
            }
        }
    }

    Ok(QuerySpec { phrases, terms })
}

/// Optimal string alignment (Damerau-Levenshtein) distance matching Tantivy fuzzy search.
fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut d = vec![vec![0usize; n + 1]; m + 1];
    for i in 0..=m {
        d[i][0] = i;
    }
    for j in 0..=n {
        d[0][j] = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            let mut best = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && ac[i - 1] == bc[j - 2] && ac[i - 2] == bc[j - 1] {
                best = best.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = best;
        }
    }
    d[m][n]
}

fn byte_to_scalar(text: &str, byte_idx: usize) -> usize {
    let clamped = byte_idx.min(text.len());
    text[..clamped].chars().count()
}

fn extract_snippet(chars: &[char], start: usize, end: usize) -> String {
    let win_start = start.saturating_sub(32);
    let win_end = (end + 32).min(chars.len());
    chars[win_start..win_end].iter().collect()
}

/// Find zero-based half-open Unicode scalar spans `[start, end)` in `full_text` for matched
/// phrases and terms.
fn find_field_matches(
    field_name: &str,
    full_text: &str,
    spec: &QuerySpec,
    tokenizer_name: &str,
    fuzzy_distance: u8,
) -> CoreResult<Vec<FtsMatch>> {
    let mut analyzer = make_analyzer(tokenizer_name)?;
    let toks = tokenize_with_offsets(&mut analyzer, full_text);
    if toks.is_empty() {
        return Ok(Vec::new());
    }

    let mut byte_spans: Vec<(usize, usize)> = Vec::new();

    // 1. Exact phrase matches (also covers multi-char CJK spans).
    for (opt_field, p_toks) in &spec.phrases {
        if let Some(f) = opt_field {
            if f != field_name {
                continue;
            }
        }
        let plen = p_toks.len();
        if plen == 0 || plen > toks.len() {
            continue;
        }
        if tokenizer_name == "cjk" {
            // For NgramTokenizer(1,2), tokens overlap at multiple lengths at the same position;
            // match by finding exact substring occurrence in lowercased text.
            // Reconstruct target substring from 1-gram tokens (every single char is emitted!).
            let needle: String = p_toks
                .iter()
                .filter(|t| t.chars().count() == 1)
                .cloned()
                .collect();
            if !needle.is_empty() {
                let lower = full_text.to_lowercase();
                let mut search_from = 0usize;
                while let Some(pos) = lower[search_from..].find(&needle) {
                    let abs_start = search_from + pos;
                    let abs_end = abs_start + needle.len();
                    // Verify boundaries align in full_text when byte lengths match.
                    if abs_end <= full_text.len()
                        && full_text.is_char_boundary(abs_start)
                        && full_text.is_char_boundary(abs_end)
                    {
                        byte_spans.push((abs_start, abs_end));
                    }
                    let step = needle.chars().next().map(char::len_utf8).unwrap_or(1);
                    search_from = abs_start + step;
                }
            }
        } else {
            for i in 0..=toks.len() - plen {
                if toks[i..i + plen]
                    .iter()
                    .zip(p_toks.iter())
                    .all(|((t, _, _), pt)| t == pt)
                {
                    byte_spans.push((toks[i].1, toks[i + plen - 1].2));
                }
            }
        }
    }

    // 2. Single-term matches (exact or fuzzy within `fuzzy_distance`).
    let max_dist = usize::from(fuzzy_distance);
    for (opt_field, q_term) in &spec.terms {
        if let Some(f) = opt_field {
            if f != field_name {
                continue;
            }
        }
        for (tok_text, b_start, b_end) in &toks {
            let matched = if max_dist == 0 {
                tok_text == q_term
            } else {
                tok_text == q_term || damerau_levenshtein(tok_text, q_term) <= max_dist
            };
            if matched {
                byte_spans.push((*b_start, *b_end));
            }
        }
    }

    if byte_spans.is_empty() {
        return Ok(Vec::new());
    }

    // Convert UTF-8 byte spans to zero-based half-open Unicode scalar spans, sort & deduplicate.
    let mut scalar_spans: Vec<(usize, usize)> = byte_spans
        .into_iter()
        .map(|(bs, be)| (byte_to_scalar(full_text, bs), byte_to_scalar(full_text, be)))
        .filter(|(s, e)| s < e)
        .collect();
    scalar_spans.sort_unstable();
    scalar_spans.dedup();

    // Merge overlapping spans (e.g., overlapping n-grams or phrase + term overlap).
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(scalar_spans.len());
    for (s, e) in scalar_spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }

    let chars: Vec<char> = full_text.chars().collect();
    Ok(merged
        .into_iter()
        .map(|(start, end)| FtsMatch {
            field: field_name.to_string(),
            start,
            end,
            snippet: extract_snippet(&chars, start, end),
        })
        .collect())
}

/// Query a built Tantivy BM25 index, returning explicit staleness (`rev`, `index_rev`, `stale`)
/// and exact zero-based half-open Unicode scalar `[start, end)` match offsets in the full field.
pub fn search_fts(bucket: &Bucket, req: &SearchFtsRequest) -> CoreResult<SearchFtsResult> {
    validate_index_name(&req.index_name)?;
    if req.fuzzy_distance > 2 {
        return Err(CoreError::InvalidArgument(
            "fuzzy_distance must be 0, 1, or 2".into(),
        ));
    }

    let dir = index_dir(bucket.path(), &req.index_name);
    let meta_path = dir.join("laceleaf_meta.json");
    if !meta_path.exists() {
        return Err(CoreError::NotFound(format!(
            "search index {:?} not found; call build_fts_index first",
            req.index_name
        )));
    }
    let meta: IndexMeta = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;

    // Check current bucket head_rev cheaply (lazy empty snapshot).
    let rev = {
        let (_g, snap) = bucket.open_snapshot_for(|_, _| crate::snapshot::Want::default())?;
        snap.head_rev
    };
    let stale = meta.indexed_rev < rev;

    if req.limit == 0 || req.query.trim().is_empty() {
        return Ok(SearchFtsResult {
            rev,
            index_rev: meta.indexed_rev,
            stale,
            hits: Vec::new(),
        });
    }

    let index = Index::open_in_dir(&dir).map_err(tantivy_err)?;
    register_tokenizers(&index)?;
    let schema = index.schema();
    let key_field = schema
        .get_field("_ll_key_json")
        .map_err(|e| CoreError::Internal(format!("index missing key field: {e}")))?;
    let mut text_fields: Vec<(String, Field)> = Vec::with_capacity(meta.text_cols.len());
    for col in &meta.text_cols {
        let f = schema
            .get_field(col)
            .map_err(|e| CoreError::Internal(format!("index missing field {col:?}: {e}")))?;
        text_fields.push((col.clone(), f));
    }
    let field_list: Vec<Field> = text_fields.iter().map(|(_, f)| *f).collect();

    let mut parser = QueryParser::for_index(&index, field_list.clone());
    if req.fuzzy_distance > 0 {
        for f in &field_list {
            parser.set_field_fuzzy(*f, false, req.fuzzy_distance, true);
        }
    }
    // For CJK queries without explicit quotes, wrap unspaced multi-char CJK queries cleanly
    // by requiring all n-gram tokens (conjunction by default makes multi-char CJK precise!).
    if meta.tokenizer == "cjk" {
        parser.set_conjunction_by_default();
    }
    let query = parser
        .parse_query(&req.query)
        .map_err(|e| CoreError::InvalidArgument(format!("invalid search query: {e}")))?;

    let reader = index.reader().map_err(tantivy_err)?;
    let searcher = reader.searcher();
    let top_docs = searcher
        .search(&query, &TopDocs::with_limit(req.limit).order_by_score())
        .map_err(tantivy_err)?;

    let q_spec = parse_query_for_highlights(&req.query, &meta.tokenizer)?;
    let mut hits = Vec::with_capacity(top_docs.len());

    for (score, doc_addr) in top_docs {
        let doc: TantivyDocument = searcher.doc(doc_addr).map_err(tantivy_err)?;
        let key_json = doc
            .get_first(key_field)
            .and_then(|v| v.as_str())
            .ok_or_else(|| CoreError::Internal("indexed doc missing _ll_key_json".into()))?;
        let key_val: Value = serde_json::from_str(key_json)?;
        let key = key_val
            .as_array()
            .cloned()
            .ok_or_else(|| CoreError::Internal("_ll_key_json is not an array".into()))?;

        let mut matches = Vec::new();
        for (col_name, field) in &text_fields {
            if let Some(full_text) = doc.get_first(*field).and_then(|v| v.as_str()) {
                matches.extend(find_field_matches(
                    col_name,
                    full_text,
                    &q_spec,
                    &meta.tokenizer,
                    req.fuzzy_distance,
                )?);
            }
        }

        hits.push(FtsHit {
            key,
            score: f64::from(score),
            matches,
        });
    }

    Ok(SearchFtsResult {
        rev,
        index_rev: meta.indexed_rev,
        stale,
        hits,
    })
}
