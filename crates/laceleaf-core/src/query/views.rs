//! Expose one `CatalogSnapshot` to DuckDB as temp tables and views on a single connection.

use std::collections::BTreeSet;

use duckdb::types::Value as DuckValue;
use duckdb::{appender_params_from_iter, Connection};

use crate::error::{CoreError, CoreResult};
use crate::schema::RelationKind;
use crate::snapshot::{CatalogSnapshot, RelationMeta, Want};

pub const CITATIONS: &str = "citations";
pub const CITATIONS_BULK: &str = "_citations_bulk";
pub const UNMATCHED_OVERRIDES: &str = "unmatched_overrides";
const SYSTEM_TABLES: [&str; 2] = ["reviews", "files"];

pub fn ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn lit(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn duck(e: duckdb::Error) -> CoreError {
    CoreError::Query(e.to_string())
}

/// DuckDB type for a `schema_json` column type, derived from the core's own parser so both sides agree.
pub fn duck_type(ty: &str) -> CoreResult<String> {
    arrow_to_duck(&crate::schema::col_type_to_arrow(ty)?)
        .ok_or_else(|| CoreError::Query(format!("column type {ty} has no query mapping")))
}

fn arrow_to_duck(dt: &arrow::datatypes::DataType) -> Option<String> {
    use arrow::datatypes::DataType as D;
    Some(match dt {
        D::Utf8 => "VARCHAR".into(),
        D::Int64 => "BIGINT".into(),
        D::Float64 => "DOUBLE".into(),
        D::Float32 => "FLOAT".into(),
        D::Boolean => "BOOLEAN".into(),
        D::Binary => "BLOB".into(),
        D::Timestamp(_, Some(_)) => "TIMESTAMPTZ".into(),
        D::Timestamp(_, None) => "TIMESTAMP".into(),
        D::List(f) => format!("{}[]", arrow_to_duck(f.data_type())?),
        D::Struct(fields) => {
            let parts: Option<Vec<String>> =
                fields.iter().map(|f| Some(format!("{} {}", ident(f.name()), arrow_to_duck(f.data_type())?))).collect();
            format!("STRUCT({})", parts?.join(", "))
        }
        _ => return None,
    })
}

/// Typed value at JSON pointer `pointer` (empty for the whole document) inside the JSON text `expr`.
fn json_typed(expr: &str, pointer: &str, ty: &str) -> CoreResult<String> {
    let duck = duck_type(ty)?;
    let pointer = lit(if pointer.is_empty() { "$" } else { pointer });
    // BLOB values travel as hex strings; TIMESTAMPTZ as RFC 3339 text or integer microseconds since the epoch.
    Ok(match duck.as_str() {
        "VARCHAR" => format!("json_extract_string({expr}, {pointer})"),
        "BLOB" => format!("from_hex(json_extract_string({expr}, {pointer}))"),
        "TIMESTAMPTZ" | "TIMESTAMP" => format!(
            "CASE WHEN json_type({expr}, {pointer}) IN ('BIGINT', 'UBIGINT') \
             THEN CAST(make_timestamp(CAST(json_extract({expr}, {pointer}) AS BIGINT)) AS {duck}) \
             ELSE CAST(json_extract_string({expr}, {pointer}) AS {duck}) END"
        ),
        _ => format!("CAST(json_extract({expr}, {pointer}) AS {duck})"),
    })
}

fn pointer_key(key: &str) -> String {
    format!("/{}", key.replace('~', "~0").replace('/', "~1"))
}

/// Identifier-like tokens in `sql`, lowercased, with quoted identifiers unquoted. Over-inclusion only costs time.
pub fn tokens(sql: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let chars: Vec<char> = sql.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '\'' {
            i += 1;
            while i < n {
                if chars[i] == '\'' {
                    if chars.get(i + 1) == Some(&'\'') {
                        i += 2;
                        continue;
                    }
                    break;
                }
                i += 1;
            }
            i += 1;
        } else if c == '-' && next == Some('-') {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && next == Some('*') {
            i += 2;
            while i < n && !(chars[i] == '*' && chars.get(i + 1) == Some(&'/')) {
                i += 1;
            }
            i += 2;
        } else if c == '$' && next == Some('$') {
            i += 2;
            while i < n && !(chars[i] == '$' && chars.get(i + 1) == Some(&'$')) {
                i += 1;
            }
            i += 2;
        } else if c == '"' {
            let mut s = String::new();
            i += 1;
            while i < n {
                if chars[i] == '"' {
                    if chars.get(i + 1) == Some(&'"') {
                        s.push('"');
                        i += 2;
                        continue;
                    }
                    break;
                }
                s.push(chars[i]);
                i += 1;
            }
            out.insert(s.to_lowercase());
            i += 1;
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < n && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '$') {
                i += 1;
            }
            out.insert(chars[start..i].iter().collect::<String>().to_lowercase());
        } else {
            i += 1;
        }
    }
    out
}

/// Lowercased names `sql` can reach, directly or through saved views, `citations` and `unmatched_overrides`.
pub fn reachable(sql: &str, relations: &[RelationMeta], targets: &[String]) -> BTreeSet<String> {
    let find = |name: &str| relations.iter().find(|r| r.name.to_lowercase() == name);
    let mut seen = BTreeSet::new();
    let mut pending: Vec<String> = tokens(sql).into_iter().collect();
    while let Some(tok) = pending.pop() {
        if !seen.insert(tok.clone()) {
            continue;
        }
        if let Some(def) = find(&tok).and_then(|r| r.sql_def.as_deref()) {
            pending.extend(tokens(def));
        }
        if tok == CITATIONS {
            pending.push(CITATIONS_BULK.to_string());
        }
        if tok == UNMATCHED_OVERRIDES {
            pending.extend(targets.iter().map(|t| t.to_lowercase()));
        }
    }
    seen
}

/// Every name an edition ships: all relations, `citations` and `unmatched_overrides`, without system tables.
pub fn everything(relations: &[RelationMeta]) -> BTreeSet<String> {
    let mut out: BTreeSet<String> = relations.iter().map(|r| r.name.to_lowercase()).collect();
    out.extend([CITATIONS, CITATIONS_BULK, UNMATCHED_OVERRIDES].map(String::from));
    out
}

/// The snapshot rows `install` needs for the lowercased names in `needed`.
pub fn want(needed: &BTreeSet<String>, relations: &[RelationMeta], targets: &[String]) -> Want {
    let mut names: BTreeSet<String> =
        relations.iter().filter(|r| needed.contains(&r.name.to_lowercase())).map(|r| r.name.clone()).collect();
    if needed.contains(UNMATCHED_OVERRIDES) {
        names.extend(targets.iter().cloned());
    }
    Want {
        relations: Some(names),
        citations: needed.contains(CITATIONS),
        files: needed.contains("files"),
        reviews: needed.contains("reviews"),
        retained_blobs: false,
    }
}

/// Create temp table `name` with typed `columns` and append `rows` through the appender.
fn load(conn: &Connection, name: &str, columns: &[(&str, &str)], rows: Vec<Vec<DuckValue>>) -> CoreResult<()> {
    let cols: Vec<String> = columns.iter().map(|(c, t)| format!("{} {t}", ident(c))).collect();
    conn.execute_batch(&format!("CREATE TEMP TABLE {} ({})", ident(name), cols.join(", "))).map_err(duck)?;
    let mut app = conn.appender(name).map_err(duck)?;
    for row in &rows {
        app.append_row(appender_params_from_iter(row.iter())).map_err(duck)?;
    }
    app.flush().map_err(duck)?;
    Ok(())
}

fn s(v: &str) -> DuckValue {
    DuckValue::Text(v.to_string())
}

fn opt(v: &Option<String>) -> DuckValue {
    v.clone().map_or(DuckValue::Null, DuckValue::Text)
}

fn empty_select(rel: &RelationMeta, extra: &[(&str, &str)]) -> CoreResult<String> {
    let mut cols = rel
        .schema
        .iter()
        .map(|c| Ok(format!("CAST(NULL AS {}) AS {}", duck_type(&c.col_type)?, ident(&c.name))))
        .collect::<CoreResult<Vec<String>>>()?;
    cols.extend(extra.iter().map(|(n, t)| format!("CAST(NULL AS {t}) AS {}", ident(n))));
    Ok(format!("SELECT {} WHERE false", cols.join(", ")))
}

/// Override-side key columns get positional names so a key called `field` or `value_json` cannot collide.
fn ov_key(i: usize) -> String {
    ident(&format!("__ll_k{i}"))
}

/// Match a row alias `left` (real key names) to an override alias `right` (positional key names).
fn key_match(rel: &RelationMeta, left: &str, right: &str) -> String {
    if rel.key_cols.is_empty() {
        return "false".into();
    }
    rel.key_cols
        .iter()
        .enumerate()
        .map(|(i, k)| format!("{left}.{} IS NOT DISTINCT FROM {right}.{}", ident(k), ov_key(i)))
        .collect::<Vec<_>>()
        .join(" AND ")
}

fn has_col(rel: &RelationMeta, name: &str) -> bool {
    rel.schema.iter().any(|c| c.name == name)
}

fn create_bulk(conn: &Connection, snap: &CatalogSnapshot, rel: &RelationMeta) -> CoreResult<()> {
    let paths: Vec<String> = snap
        .bulk_parts
        .iter()
        .filter(|p| p.relation == rel.name)
        .map(|p| lit(&p.abs_path.to_string_lossy()))
        .collect();
    let raw = format!("__ll_raw_{}", rel.name);
    let raw_sql = if paths.is_empty() {
        empty_select(rel, &[("_ll_part_id", "VARCHAR"), ("_ll_unit_id", "VARCHAR")])?
    } else {
        format!("SELECT * FROM read_parquet([{}], union_by_name = true)", paths.join(", "))
    };
    conn.execute_batch(&format!("CREATE TEMP VIEW {} AS {raw_sql}", ident(&raw))).map_err(duck)?;

    let mut cols: Vec<String> = rel.schema.iter().map(|c| format!("r.{}", ident(&c.name))).collect();
    if !has_col(rel, "_ll_unit_id") {
        cols.push("r._ll_unit_id".into());
    }
    let active = format!("__ll_active_{}", rel.name);
    let name = lit(&rel.name);
    conn.execute_batch(&format!(
        "CREATE TEMP VIEW {} AS SELECT {} FROM {} r \
         JOIN __ll_parts p ON p.relation = {name} AND p.part_id = r._ll_part_id \
         LEFT JOIN __ll_tombstones t ON t.relation = {name} AND t.unit_id = r._ll_unit_id \
         WHERE t.min_rev IS NULL OR p.added_rev >= t.min_rev",
        ident(&active),
        cols.join(", "),
        ident(&raw)
    ))
    .map_err(duck)?;

    let ov = format!("__ll_ov_{}", rel.name);
    let key_exprs = rel
        .key_cols
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let ty = rel.schema.iter().find(|c| &c.name == k).map(|c| c.col_type.as_str()).unwrap_or("VARCHAR");
            Ok(format!("{} AS {}", json_typed("subject_key_json", &format!("/{i}"), ty)?, ov_key(i)))
        })
        .collect::<CoreResult<Vec<String>>>()?;
    let key_select = if key_exprs.is_empty() { String::new() } else { format!("{}, ", key_exprs.join(", ")) };
    conn.execute_batch(&format!(
        "CREATE TEMP VIEW {} AS SELECT {key_select}target_relation, subject_key_json, field, value_json, unit_ref, \
         reviewer, updated_rev, updated_at FROM __ll_overrides WHERE target_relation = {name}",
        ident(&ov)
    ))
    .map_err(duck)?;

    let fields: BTreeSet<&str> = snap
        .overrides
        .iter()
        .filter(|o| o.target_relation == rel.name && !rel.key_cols.contains(&o.field))
        .map(|o| o.field.as_str())
        .collect();
    let mut select = Vec::new();
    let mut joins = Vec::new();
    for (i, c) in rel.schema.iter().enumerate() {
        if fields.contains(c.name.as_str()) {
            let alias = format!("o{i}");
            select.push(format!(
                "CASE WHEN {alias}.field IS NOT NULL THEN {} ELSE a.{1} END AS {1}",
                json_typed(&format!("{alias}.value_json"), "", &c.col_type)?,
                ident(&c.name)
            ));
            joins.push(format!(
                "LEFT JOIN (SELECT * FROM {} WHERE field = {}) {alias} ON {}",
                ident(&ov),
                lit(&c.name),
                key_match(rel, "a", &alias)
            ));
        } else {
            select.push(format!("a.{}", ident(&c.name)));
        }
    }
    if !has_col(rel, "_ll_unit_id") {
        select.push("a._ll_unit_id".into());
    }
    conn.execute_batch(&format!(
        "CREATE TEMP VIEW {} AS SELECT {} FROM {} a {}",
        ident(&rel.name),
        select.join(", "),
        ident(&active),
        joins.join(" ")
    ))
    .map_err(duck)?;
    Ok(())
}

fn create_mutable(conn: &Connection, rel: &RelationMeta) -> CoreResult<()> {
    let mut cols = rel
        .schema
        .iter()
        .map(|c| Ok(format!("{} AS {}", json_typed("row_json", &pointer_key(&c.name), &c.col_type)?, ident(&c.name))))
        .collect::<CoreResult<Vec<String>>>()?;
    if !has_col(rel, "unit_ref") {
        cols.push("unit_ref".into());
    }
    conn.execute_batch(&format!(
        "CREATE TEMP VIEW {} AS SELECT {} FROM __ll_mutable_rows WHERE relation = {}",
        ident(&rel.name),
        cols.join(", "),
        lit(&rel.name)
    ))
    .map_err(duck)?;
    Ok(())
}

fn create_unmatched(conn: &Connection, snap: &CatalogSnapshot, rels: &[&RelationMeta]) -> CoreResult<()> {
    let cols = "o.target_relation, o.subject_key_json, o.field, o.value_json, o.unit_ref, o.reviewer, \
                o.updated_rev, o.updated_at";
    let mut parts = Vec::new();
    for rel in rels.iter().filter(|r| r.kind == RelationKind::Bulk) {
        if !snap.overrides.iter().any(|o| o.target_relation == rel.name) {
            continue;
        }
        parts.push(format!(
            "SELECT {cols} FROM {} o WHERE NOT EXISTS (SELECT 1 FROM {} a WHERE {})",
            ident(&format!("__ll_ov_{}", rel.name)),
            ident(&format!("__ll_active_{}", rel.name)),
            key_match(rel, "a", "o")
        ));
    }
    let known: BTreeSet<&str> =
        rels.iter().filter(|r| r.kind == RelationKind::Bulk).map(|r| r.name.as_str()).collect();
    let orphans: Vec<String> = snap
        .overrides
        .iter()
        .map(|o| o.target_relation.as_str())
        .filter(|t| !known.contains(t))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(lit)
        .collect();
    if !orphans.is_empty() {
        parts.push(format!("SELECT {cols} FROM __ll_overrides o WHERE o.target_relation IN ({})", orphans.join(", ")));
    }
    if parts.is_empty() {
        parts.push(format!("SELECT {cols} FROM __ll_overrides o WHERE false"));
    }
    conn.execute_batch(&format!("CREATE TEMP VIEW {} AS {}", ident(UNMATCHED_OVERRIDES), parts.join(" UNION ALL ")))
        .map_err(duck)?;
    Ok(())
}

fn create_citations(conn: &Connection, has_bulk: bool) -> CoreResult<()> {
    let cols = "citation_ref, unit_ref, kind, version, payload_json, quote, label";
    let mut sql = format!("SELECT {cols} FROM __ll_mutable_citations");
    if has_bulk {
        sql.push_str(&format!(
            " UNION ALL SELECT {cols} FROM {} b WHERE NOT EXISTS \
             (SELECT 1 FROM __ll_mutable_citations m WHERE m.citation_ref = b.citation_ref)",
            ident(CITATIONS_BULK)
        ));
    }
    conn.execute_batch(&format!("CREATE TEMP VIEW {} AS {sql}", ident(CITATIONS))).map_err(duck)?;
    Ok(())
}

/// Create saved views, retrying until dependencies exist. Returns their names in creation (dependency) order.
fn create_saved_views(conn: &Connection, views: Vec<&RelationMeta>) -> CoreResult<Vec<String>> {
    let mut pending = views;
    let mut created = Vec::new();
    while !pending.is_empty() {
        let mut failed = Vec::new();
        let mut last_err = String::new();
        for rel in &pending {
            let def = rel.sql_def.as_deref().unwrap_or("SELECT NULL WHERE false");
            let def = def.trim().trim_end_matches(';').trim_end();
            let sql = format!("CREATE TEMP VIEW {} AS SELECT * FROM ({def}\n) AS __ll_view", ident(&rel.name));
            if let Err(e) = conn.execute(&sql, []) {
                last_err = format!("saved view {}: {e}", rel.name);
                failed.push(*rel);
            } else {
                created.push(rel.name.clone());
            }
        }
        if failed.len() == pending.len() {
            return Err(CoreError::Query(last_err));
        }
        pending = failed;
    }
    Ok(created)
}

/// Create every relation `sql` can reach on `conn`, loading only the snapshot rows those relations use.
/// Returns the installed saved views in dependency order.
pub fn install(conn: &Connection, snap: &CatalogSnapshot, needed: &BTreeSet<String>) -> CoreResult<Vec<String>> {
    let rels: Vec<&RelationMeta> =
        snap.relations.iter().filter(|r| needed.contains(&r.name.to_lowercase())).collect();
    let bulk: BTreeSet<&str> =
        rels.iter().filter(|r| r.kind == RelationKind::Bulk).map(|r| r.name.as_str()).collect();
    let mutable: BTreeSet<&str> =
        rels.iter().filter(|r| r.kind == RelationKind::Mutable).map(|r| r.name.as_str()).collect();

    load(
        conn,
        "__ll_parts",
        &[("relation", "VARCHAR"), ("part_id", "VARCHAR"), ("added_rev", "BIGINT")],
        snap.bulk_parts
            .iter()
            .filter(|p| bulk.contains(p.relation.as_str()))
            .map(|p| vec![s(&p.relation), s(&p.part_id), DuckValue::BigInt(p.added_rev)])
            .collect(),
    )?;
    load(
        conn,
        "__ll_tombstones",
        &[("relation", "VARCHAR"), ("unit_id", "VARCHAR"), ("min_rev", "BIGINT")],
        snap.bulk_tombstones
            .iter()
            .filter(|t| bulk.contains(t.relation.as_str()))
            .map(|t| vec![s(&t.relation), s(&t.unit_id), DuckValue::BigInt(t.min_rev)])
            .collect(),
    )?;
    load(
        conn,
        "__ll_overrides",
        &[("target_relation", "VARCHAR"), ("subject_key_json", "VARCHAR"), ("field", "VARCHAR"), ("value_json", "VARCHAR"), ("unit_ref", "VARCHAR"), ("reviewer", "VARCHAR"), ("updated_rev", "BIGINT"), ("updated_at", "VARCHAR")],
        snap.overrides
            .iter()
            .filter(|o| bulk.contains(o.target_relation.as_str()) || needed.contains(UNMATCHED_OVERRIDES))
            .map(|o| {
                vec![
                    s(&o.target_relation),
                    s(&o.subject_key_json),
                    s(&o.field),
                    s(&o.value_json),
                    s(&o.unit_ref),
                    opt(&o.reviewer),
                    DuckValue::BigInt(o.updated_rev),
                    s(&o.updated_at),
                ]
            })
            .collect(),
    )?;
    load(
        conn,
        "__ll_mutable_rows",
        &[("relation", "VARCHAR"), ("row_json", "VARCHAR"), ("unit_ref", "VARCHAR")],
        snap.mutable_rows
            .iter()
            .filter(|m| !m.deleted && mutable.contains(m.relation.as_str()))
            .map(|m| vec![s(&m.relation), s(&m.row_json), s(&m.unit_ref)])
            .collect(),
    )?;

    for rel in &rels {
        match rel.kind {
            RelationKind::Bulk => create_bulk(conn, snap, rel)?,
            RelationKind::Mutable => create_mutable(conn, rel)?,
            RelationKind::View => {}
        }
    }
    if needed.contains(UNMATCHED_OVERRIDES) {
        create_unmatched(conn, snap, &rels)?;
    }
    if needed.contains(CITATIONS) && !rels.iter().any(|r| r.name == CITATIONS) {
        load(
            conn,
            "__ll_mutable_citations",
            &[("citation_ref", "VARCHAR"), ("unit_ref", "VARCHAR"), ("kind", "VARCHAR"), ("version", "BIGINT"), ("payload_json", "VARCHAR"), ("quote", "VARCHAR"), ("label", "VARCHAR")],
            snap.mutable_citations
                .iter()
                .map(|c| {
                    vec![
                        s(&c.citation_ref),
                        s(&c.unit_ref),
                        s(&c.kind),
                        DuckValue::BigInt(c.version),
                        s(&c.payload_json),
                        opt(&c.quote),
                        opt(&c.label),
                    ]
                })
                .collect(),
        )?;
        create_citations(conn, bulk.contains(CITATIONS_BULK))?;
    }
    for name in SYSTEM_TABLES {
        if !needed.contains(name) || rels.iter().any(|r| r.name.to_lowercase() == name) {
            continue;
        }
        if name == "reviews" {
            load(
                conn,
                name,
                &[
                    ("layer", "VARCHAR"),
                    ("target", "VARCHAR"),
                    ("reviewer", "VARCHAR"),
                    ("aspect", "VARCHAR"),
                    ("verdict", "VARCHAR"),
                    ("note", "VARCHAR"),
                    ("expected_results_sig", "VARCHAR"),
                    ("reviewed_at", "VARCHAR"),
                    ("updated_rev", "BIGINT"),
                ],
                snap.reviews
                    .iter()
                    .map(|r| {
                        vec![
                            s(&r.layer),
                            s(&r.target),
                            s(&r.reviewer),
                            s(&r.aspect),
                            s(&r.verdict),
                            opt(&r.note),
                            s(&r.expected_results_sig),
                            s(&r.reviewed_at),
                            DuckValue::BigInt(r.updated_rev),
                        ]
                    })
                    .collect(),
            )?;
        } else {
            load(
                conn,
                name,
                &[
                    ("path", "VARCHAR"),
                    ("sha256", "VARCHAR"),
                    ("size_bytes", "BIGINT"),
                    ("mtime_ns", "BIGINT"),
                    ("unit_ref", "VARCHAR"),
                ],
                snap.files
                    .iter()
                    .map(|f| {
                        vec![
                            s(&f.path),
                            s(&f.sha256),
                            DuckValue::BigInt(f.size_bytes),
                            DuckValue::BigInt(f.mtime_ns),
                            s(&f.unit_ref),
                        ]
                    })
                    .collect(),
            )?;
        }
    }
    create_saved_views(conn, rels.iter().copied().filter(|r| r.kind == RelationKind::View).collect())
}
