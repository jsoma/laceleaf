use std::collections::{BTreeSet, HashSet};
use std::fs::{self, File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, FuzzyTermQuery, Occur, PhraseQuery, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions,
    Value as TantivyValue,
};
use tantivy::tokenizer::{LowerCaser, NgramTokenizer, SimpleTokenizer, TextAnalyzer, TokenStream};
use tantivy::{Index, TantivyDocument, Term};

use crate::Bucket;
use crate::error::{CoreError, CoreResult};
use crate::identity::canonical_json;
use crate::query::QueryEngine;
use crate::query::views::ident;
use crate::search::{arrow_scalar_to_json, arrow_text_to_string, validate_index_name};

const TOK_DEFAULT: &str = "ll_default";
const TOK_CJK: &str = "ll_cjk";
const WRITER_HEAP_BYTES: usize = 15_000_000;
const META_FILE: &str = "laceleaf_meta.json";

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
pub(crate) struct IndexMeta {
    pub(crate) index_name: String,
    pub(crate) relation: String,
    pub(crate) key_cols: Vec<String>,
    pub(crate) text_cols: Vec<String>,
    pub(crate) tokenizer: String,
    pub(crate) indexed_rev: i64,
    pub(crate) doc_count: usize,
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

fn index_lock_path(bucket_dir: &Path, index_name: &str) -> PathBuf {
    bucket_dir
        .join("search")
        .join(format!(".{index_name}.lock"))
}

struct IndexLockGuard {
    _file: File,
}

fn flock_blocking(file: &File, op: libc::c_int) -> CoreResult<()> {
    loop {
        let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
        if rc == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err.into());
    }
}

/// Acquire blocking shared lock (`LOCK_SH`) on `<bucket>/search/.<index_name>.lock`.
/// Works on read-only buckets across threads and processes; returns `Ok(None)` if the lock file does not exist.
fn acquire_index_shared(bucket_dir: &Path, index_name: &str) -> CoreResult<Option<IndexLockGuard>> {
    let path = index_lock_path(bucket_dir, index_name);
    let file = match OpenOptions::new().read(true).open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    flock_blocking(&file, libc::LOCK_SH)?;
    Ok(Some(IndexLockGuard { _file: file }))
}

/// Acquire blocking exclusive lock (`LOCK_EX`) on `<bucket>/search/.<index_name>.lock`
/// only around the atomic directory swap so readers never observe a half-swapped or mixed generation.
fn acquire_index_exclusive(bucket_dir: &Path, index_name: &str) -> CoreResult<IndexLockGuard> {
    let path = index_lock_path(bucket_dir, index_name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(&path)?;
    flock_blocking(&file, libc::LOCK_EX)?;
    Ok(IndexLockGuard { _file: file })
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
        let mut writer = index
            .writer_with_num_threads(1, WRITER_HEAP_BYTES)
            .map_err(tantivy_err)?;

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
                    if let Some(s) = arrow_text_to_string(batch.column(k_count + ti).as_ref(), row)?
                    {
                        doc.add_text(*field, &s);
                    }
                }
                writer.add_document(doc).map_err(tantivy_err)?;
                doc_count += 1;
            }
        }
        writer.commit().map_err(tantivy_err)?;
        writer.wait_merging_threads().map_err(tantivy_err)?;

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
            tmp_dir.join(META_FILE),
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

    // Serialize ONLY the short directory swap against concurrent readers on this index.
    let final_dir = index_dir(bucket.path(), &req.index_name);
    let old_dir = search_root.join(format!(".{}.{}.old", req.index_name, uuid::Uuid::new_v4()));
    let moved_old = {
        let _swap_guard = match acquire_index_exclusive(bucket.path(), &req.index_name) {
            Ok(g) => g,
            Err(e) => {
                let _ = fs::remove_dir_all(&tmp_dir);
                return Err(e);
            }
        };
        let moved = if final_dir.exists() {
            if let Err(e) = fs::rename(&final_dir, &old_dir) {
                let _ = fs::remove_dir_all(&tmp_dir);
                return Err(e.into());
            }
            true
        } else {
            false
        };
        if let Err(e) = fs::rename(&tmp_dir, &final_dir) {
            if moved && fs::rename(&old_dir, &final_dir).is_err() {
                let _ = fs::remove_dir_all(&old_dir);
            }
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(e.into());
        }
        moved
    };
    if moved_old {
        let _ = fs::remove_dir_all(&old_dir);
    }

    Ok(BuildFtsIndexResult {
        index_name: req.index_name.clone(),
        rev: indexed_rev,
        doc_count,
    })
}

#[derive(Debug, Clone)]
enum ClauseKind {
    /// Quoted exact phrase `"..."`.
    QuotedPhrase { raw: String, tokens: Vec<String> },
    /// Bare whitespace-delimited search token (may tokenize into 1+ sub-tokens, e.g. `O'Brien`, `10:30`).
    BareTerm { raw: String, tokens: Vec<String> },
}

#[derive(Debug, Clone)]
struct QueryClause {
    negated: bool,
    /// Only `Some(col)` when `col` is an actual indexed text column in `meta.text_cols`.
    field: Option<String>,
    kind: ClauseKind,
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

/// Lenient, deterministic parser shared by both Tantivy query construction and highlighting.
/// Never rejects ordinary journalistic text (`O'Brien`, `10:30`, `said (yes`, `§12:4`).
/// Recognizes `"quoted phrases"`, leading `-negation`, and `field:` ONLY when `field` is an indexed text column.
fn parse_search_query(
    raw: &str,
    tokenizer_name: &str,
    text_cols: &[String],
) -> CoreResult<Vec<QueryClause>> {
    let mut analyzer = make_analyzer(tokenizer_name)?;
    let valid_fields: HashSet<&str> = text_cols.iter().map(String::as_str).collect();
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut clauses = Vec::new();

    while i < n {
        while i < n && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }

        // Leading `-` negates the clause only when immediately followed by non-whitespace.
        let negated = if chars[i] == '-' && i + 1 < n && !chars[i + 1].is_whitespace() {
            i += 1;
            true
        } else {
            false
        };

        // Optional `field:` prefix ONLY when `field` is an actual indexed column.
        let mut field_prefix: Option<String> = None;
        if chars[i] != '"' {
            let mut j = i;
            while j < n && (chars[j].is_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            if j > i && j < n && chars[j] == ':' {
                let candidate: String = chars[i..j].iter().collect();
                if valid_fields.contains(candidate.as_str()) {
                    field_prefix = Some(candidate);
                    i = j + 1;
                    if i >= n || chars[i].is_whitespace() {
                        continue;
                    }
                }
            }
        }

        if chars[i] == '"' {
            i += 1;
            let p_start = i;
            while i < n && chars[i] != '"' {
                i += 1;
            }
            let phrase_raw: String = chars[p_start..i].iter().collect();
            if i < n && chars[i] == '"' {
                i += 1;
            }
            let tokens: Vec<String> = tokenize_with_offsets(&mut analyzer, &phrase_raw)
                .into_iter()
                .map(|(t, _, _)| t)
                .collect();
            if !tokens.is_empty() {
                clauses.push(QueryClause {
                    negated,
                    field: field_prefix,
                    kind: ClauseKind::QuotedPhrase {
                        raw: phrase_raw,
                        tokens,
                    },
                });
            }
        } else {
            let t_start = i;
            while i < n && !chars[i].is_whitespace() && chars[i] != '"' {
                i += 1;
            }
            let word: String = chars[t_start..i].iter().collect();
            if !negated && field_prefix.is_none() && matches!(word.as_str(), "AND" | "OR" | "NOT") {
                continue;
            }
            let tokens: Vec<String> = tokenize_with_offsets(&mut analyzer, &word)
                .into_iter()
                .map(|(t, _, _)| t)
                .collect();
            if !tokens.is_empty() {
                clauses.push(QueryClause {
                    negated,
                    field: field_prefix,
                    kind: ClauseKind::BareTerm { raw: word, tokens },
                });
            }
        }
    }

    Ok(clauses)
}

fn build_field_clause_query(
    field: Field,
    clause: &QueryClause,
    tokenizer_name: &str,
    fuzzy_distance: u8,
) -> Box<dyn Query> {
    match (&clause.kind, tokenizer_name) {
        (ClauseKind::QuotedPhrase { tokens, .. }, "cjk")
        | (ClauseKind::BareTerm { tokens, .. }, "cjk") => {
            // Require all unique n-gram tokens within this field (exact contiguous phrase
            // verification for QuotedPhrase runs before applying req.limit).
            let mut seen = HashSet::new();
            let mut subs: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            for t in tokens {
                if seen.insert(t.as_str()) {
                    let term = Term::from_field_text(field, t);
                    let q: Box<dyn Query> = if fuzzy_distance > 0
                        && matches!(clause.kind, ClauseKind::BareTerm { .. })
                    {
                        Box::new(FuzzyTermQuery::new(term, fuzzy_distance, true))
                    } else {
                        Box::new(TermQuery::new(
                            term,
                            IndexRecordOption::WithFreqsAndPositions,
                        ))
                    };
                    subs.push((Occur::Must, q));
                }
            }
            if subs.len() == 1 {
                subs.pop().unwrap().1
            } else {
                Box::new(BooleanQuery::new(subs))
            }
        }
        (ClauseKind::QuotedPhrase { tokens, .. }, _) => {
            if tokens.len() == 1 {
                Box::new(TermQuery::new(
                    Term::from_field_text(field, &tokens[0]),
                    IndexRecordOption::WithFreqsAndPositions,
                ))
            } else {
                let terms: Vec<Term> = tokens
                    .iter()
                    .map(|t| Term::from_field_text(field, t))
                    .collect();
                Box::new(PhraseQuery::new(terms))
            }
        }
        (ClauseKind::BareTerm { tokens, .. }, _) => {
            if tokens.len() == 1 {
                let term = Term::from_field_text(field, &tokens[0]);
                if fuzzy_distance > 0 {
                    Box::new(FuzzyTermQuery::new(term, fuzzy_distance, true))
                } else {
                    Box::new(TermQuery::new(
                        term,
                        IndexRecordOption::WithFreqsAndPositions,
                    ))
                }
            } else if fuzzy_distance == 0 {
                // Multi-subtoken bare words like `O'Brien` or `10:30` match contiguously as a phrase.
                let terms: Vec<Term> = tokens
                    .iter()
                    .map(|t| Term::from_field_text(field, t))
                    .collect();
                Box::new(PhraseQuery::new(terms))
            } else {
                let subs: Vec<(Occur, Box<dyn Query>)> = tokens
                    .iter()
                    .map(|t| {
                        let term = Term::from_field_text(field, t);
                        (
                            Occur::Must,
                            Box::new(FuzzyTermQuery::new(term, fuzzy_distance, true))
                                as Box<dyn Query>,
                        )
                    })
                    .collect();
                Box::new(BooleanQuery::new(subs))
            }
        }
    }
}

fn build_tantivy_query(
    clauses: &[QueryClause],
    text_fields: &[(String, Field)],
    tokenizer_name: &str,
    fuzzy_distance: u8,
) -> Option<Box<dyn Query>> {
    let has_positive = clauses.iter().any(|c| !c.negated);
    if !has_positive {
        return None;
    }

    let mut top_subs: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(clauses.len());
    for clause in clauses {
        let target_fields: Vec<Field> = match &clause.field {
            Some(name) => text_fields
                .iter()
                .filter(|(col, _)| col == name)
                .map(|(_, f)| *f)
                .collect(),
            None => text_fields.iter().map(|(_, f)| *f).collect(),
        };
        if target_fields.is_empty() {
            continue;
        }
        let clause_query: Box<dyn Query> = if target_fields.len() == 1 {
            build_field_clause_query(target_fields[0], clause, tokenizer_name, fuzzy_distance)
        } else {
            let disjs: Vec<(Occur, Box<dyn Query>)> = target_fields
                .into_iter()
                .map(|f| {
                    (
                        Occur::Should,
                        build_field_clause_query(f, clause, tokenizer_name, fuzzy_distance),
                    )
                })
                .collect();
            Box::new(BooleanQuery::new(disjs))
        };

        let occur = if clause.negated {
            Occur::MustNot
        } else if matches!(clause.kind, ClauseKind::QuotedPhrase { .. }) {
            Occur::Must
        } else {
            Occur::Should
        };
        top_subs.push((occur, clause_query));
    }

    if top_subs.is_empty() {
        None
    } else {
        Some(Box::new(BooleanQuery::new(top_subs)))
    }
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

/// Find exact zero-based half-open Unicode scalar spans `[start, end)` in `full_text` where
/// case-folded `needle` occurs contiguously. Maps every case-folded char back to its original
/// scalar index in `full_text`, so 1-to-many casefolds (e.g. `'İ' -> "i\u{0307}"`) never drift.
fn find_case_folded_scalar_spans(full_text: &str, needle: &str) -> Vec<(usize, usize)> {
    let needle_chars: Vec<char> = needle.chars().flat_map(char::to_lowercase).collect();
    if needle_chars.is_empty() {
        return Vec::new();
    }
    let mut folded: Vec<char> = Vec::new();
    let mut orig_idx: Vec<usize> = Vec::new();
    for (si, ch) in full_text.chars().enumerate() {
        for lc in ch.to_lowercase() {
            folded.push(lc);
            orig_idx.push(si);
        }
    }
    if needle_chars.len() > folded.len() {
        return Vec::new();
    }
    let mut spans = Vec::new();
    for i in 0..=(folded.len() - needle_chars.len()) {
        if folded[i..i + needle_chars.len()] == needle_chars[..] {
            let start = orig_idx[i];
            let end = orig_idx[i + needle_chars.len() - 1] + 1;
            spans.push((start, end));
        }
    }
    spans
}

fn extract_snippet(chars: &[char], start: usize, end: usize) -> String {
    let win_start = start.saturating_sub(32);
    let win_end = (end + 32).min(chars.len());
    chars[win_start..win_end].iter().collect()
}

/// Verify that a candidate document satisfies all CJK quoted phrase clauses contiguously
/// in its stored field text (preventing n-gram false positives like `"東京X京都"` for `"東京都"`).
fn doc_satisfies_cjk_quoted_phrases(
    doc_fields: &[(String, String)],
    clauses: &[QueryClause],
) -> bool {
    for clause in clauses {
        let ClauseKind::QuotedPhrase { raw, .. } = &clause.kind else {
            continue;
        };
        let matched = doc_fields.iter().any(|(col, text)| {
            if let Some(target) = &clause.field {
                if target != col {
                    return false;
                }
            }
            !find_case_folded_scalar_spans(text, raw).is_empty()
        });
        if clause.negated {
            if matched {
                return false;
            }
        } else if !matched {
            return false;
        }
    }
    true
}

/// Find zero-based half-open Unicode scalar spans `[start, end)` in `full_text` for matched
/// positive clauses.
fn find_field_matches(
    field_name: &str,
    full_text: &str,
    clauses: &[QueryClause],
    tokenizer_name: &str,
    fuzzy_distance: u8,
) -> CoreResult<Vec<FtsMatch>> {
    let mut scalar_spans: Vec<(usize, usize)> = Vec::new();

    if tokenizer_name == "cjk" {
        let mut analyzer = make_analyzer("cjk")?;
        let toks = tokenize_with_offsets(&mut analyzer, full_text);
        let max_dist = usize::from(fuzzy_distance);

        for clause in clauses {
            if clause.negated {
                continue;
            }
            if let Some(f) = &clause.field {
                if f != field_name {
                    continue;
                }
            }
            match &clause.kind {
                ClauseKind::QuotedPhrase { raw, .. } => {
                    scalar_spans.extend(find_case_folded_scalar_spans(full_text, raw));
                }
                ClauseKind::BareTerm { raw, tokens } => {
                    let exact = find_case_folded_scalar_spans(full_text, raw);
                    if !exact.is_empty() {
                        scalar_spans.extend(exact);
                    } else {
                        for q_tok in tokens {
                            for (tok_text, b_start, b_end) in &toks {
                                let ok = if max_dist == 0 {
                                    tok_text == q_tok
                                } else {
                                    tok_text == q_tok
                                        || damerau_levenshtein(tok_text, q_tok) <= max_dist
                                };
                                if ok {
                                    scalar_spans.push((
                                        byte_to_scalar(full_text, *b_start),
                                        byte_to_scalar(full_text, *b_end),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        let mut analyzer = make_analyzer(tokenizer_name)?;
        let toks = tokenize_with_offsets(&mut analyzer, full_text);
        if toks.is_empty() {
            return Ok(Vec::new());
        }
        let max_dist = usize::from(fuzzy_distance);

        for clause in clauses {
            if clause.negated {
                continue;
            }
            if let Some(f) = &clause.field {
                if f != field_name {
                    continue;
                }
            }
            match &clause.kind {
                ClauseKind::QuotedPhrase { tokens, .. } => {
                    let plen = tokens.len();
                    if plen > 0 && plen <= toks.len() {
                        for i in 0..=toks.len() - plen {
                            if toks[i..i + plen]
                                .iter()
                                .zip(tokens.iter())
                                .all(|((t, _, _), pt)| t == pt)
                            {
                                scalar_spans.push((
                                    byte_to_scalar(full_text, toks[i].1),
                                    byte_to_scalar(full_text, toks[i + plen - 1].2),
                                ));
                            }
                        }
                    }
                }
                ClauseKind::BareTerm { tokens, .. } => {
                    if tokens.len() > 1 && max_dist == 0 {
                        let plen = tokens.len();
                        if plen <= toks.len() {
                            for i in 0..=toks.len() - plen {
                                if toks[i..i + plen]
                                    .iter()
                                    .zip(tokens.iter())
                                    .all(|((t, _, _), pt)| t == pt)
                                {
                                    scalar_spans.push((
                                        byte_to_scalar(full_text, toks[i].1),
                                        byte_to_scalar(full_text, toks[i + plen - 1].2),
                                    ));
                                }
                            }
                        }
                    } else {
                        for q_term in tokens {
                            for (tok_text, b_start, b_end) in &toks {
                                let matched = if max_dist == 0 {
                                    tok_text == q_term
                                } else {
                                    tok_text == q_term
                                        || damerau_levenshtein(tok_text, q_term) <= max_dist
                                };
                                if matched {
                                    scalar_spans.push((
                                        byte_to_scalar(full_text, *b_start),
                                        byte_to_scalar(full_text, *b_end),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    scalar_spans.retain(|(s, e)| s < e);
    if scalar_spans.is_empty() {
        return Ok(Vec::new());
    }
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

/// Internal search entry point returning both the locked `IndexMeta` generation and hits,
/// serialized against concurrent rebuild swaps via `LOCK_SH` on `<bucket>/search/.<index_name>.lock`.
pub(crate) fn search_fts_with_meta(
    bucket: &Bucket,
    req: &SearchFtsRequest,
) -> CoreResult<(IndexMeta, SearchFtsResult)> {
    validate_index_name(&req.index_name)?;
    if req.fuzzy_distance > 2 {
        return Err(CoreError::InvalidArgument(
            "fuzzy_distance must be 0, 1, or 2".into(),
        ));
    }

    let Some(_read_guard) = acquire_index_shared(bucket.path(), &req.index_name)? else {
        return Err(CoreError::NotFound(format!(
            "search index {:?} not found; call build_fts_index first",
            req.index_name
        )));
    };

    let dir = index_dir(bucket.path(), &req.index_name);
    let meta_path = dir.join(META_FILE);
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
        return Ok((
            meta.clone(),
            SearchFtsResult {
                rev,
                index_rev: meta.indexed_rev,
                stale,
                hits: Vec::new(),
            },
        ));
    }

    let clauses = parse_search_query(&req.query, &meta.tokenizer, &meta.text_cols)?;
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

    let Some(query) =
        build_tantivy_query(&clauses, &text_fields, &meta.tokenizer, req.fuzzy_distance)
    else {
        return Ok((
            meta.clone(),
            SearchFtsResult {
                rev,
                index_rev: meta.indexed_rev,
                stale,
                hits: Vec::new(),
            },
        ));
    };

    let reader = index
        .reader_builder()
        .reload_policy(tantivy::ReloadPolicy::Manual)
        .try_into()
        .map_err(tantivy_err)?;
    let searcher = reader.searcher();
    let total_docs = usize::try_from(searcher.num_docs()).unwrap_or(usize::MAX);
    let effective_limit = req.limit.min(total_docs);
    if effective_limit == 0 {
        return Ok((
            meta.clone(),
            SearchFtsResult {
                rev,
                index_rev: meta.indexed_rev,
                stale,
                hits: Vec::new(),
            },
        ));
    }
    let needs_cjk_phrase_filter = meta.tokenizer == "cjk"
        && clauses
            .iter()
            .any(|c| matches!(c.kind, ClauseKind::QuotedPhrase { .. }));
    let fetch_limit = if needs_cjk_phrase_filter {
        total_docs
    } else {
        effective_limit
    };

    let top_docs = searcher
        .search(&query, &TopDocs::with_limit(fetch_limit).order_by_score())
        .map_err(tantivy_err)?;

    let mut hits = Vec::with_capacity(effective_limit.min(top_docs.len()));
    for (score, doc_addr) in top_docs {
        let doc: TantivyDocument = searcher.doc(doc_addr).map_err(tantivy_err)?;
        let mut doc_texts: Vec<(String, String)> = Vec::with_capacity(text_fields.len());
        for (col_name, field) in &text_fields {
            if let Some(full_text) = doc.get_first(*field).and_then(|v| v.as_str()) {
                doc_texts.push((col_name.clone(), full_text.to_string()));
            }
        }

        if needs_cjk_phrase_filter && !doc_satisfies_cjk_quoted_phrases(&doc_texts, &clauses) {
            continue;
        }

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
        for (col_name, full_text) in &doc_texts {
            matches.extend(find_field_matches(
                col_name,
                full_text,
                &clauses,
                &meta.tokenizer,
                req.fuzzy_distance,
            )?);
        }

        hits.push(FtsHit {
            key,
            score: f64::from(score),
            matches,
        });
        if hits.len() >= effective_limit {
            break;
        }
    }

    let result = SearchFtsResult {
        rev,
        index_rev: meta.indexed_rev,
        stale,
        hits,
    };
    Ok((meta, result))
}

/// Query a built Tantivy BM25 index, returning explicit staleness (`rev`, `index_rev`, `stale`)
/// and exact zero-based half-open Unicode scalar `[start, end)` match offsets in the full field.
pub fn search_fts(bucket: &Bucket, req: &SearchFtsRequest) -> CoreResult<SearchFtsResult> {
    Ok(search_fts_with_meta(bucket, req)?.1)
}
