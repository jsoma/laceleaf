"""Citation registry constants, DuckDB SQL macros, and evidence/citations view binders."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

import duckdb

from ..schema import lit, primary_cite_column, q
from ..storage.catalog import RelationDescriptor, Revision
from ..storage.graph import (
    _source_allows_file_children,
    _splitter_parent_sql,
    duckdb_evidence_ref,
    duckdb_ref,
    public_kind,
)
from ..storage.refs import CHUNK_UNIT, COLLECTION_NAME_RE, FILE_SUFFIX_SQL, FILE_UNIT, REGION_UNIT
from ..storage.row_types import _ROW_DELETED, _ROW_SEQ, _carries_file_key

CITATION_REGISTRY_NAME = "_laceleaf_citations"
SYNTHETIC_UNIT_PREFIX = "unit:"


def is_synthetic_unit_ref(ref: str) -> bool:
    """True for a plain whole-unit ref (`unit:<unit_ref>`). Unit refs never contain `#`, and every stored
    citation ref does, so a stored citation on a table named `unit` (`unit:1.0#...`) is not synthetic."""
    return ref.startswith(SYNTHETIC_UNIT_PREFIX) and "#" not in ref


def cited_unit_ref(ref: str) -> str:
    """The unit_ref a citation ref points into: the body of a plain whole-unit ref, else the part before `#`."""
    return ref[len(SYNTHETIC_UNIT_PREFIX):] if is_synthetic_unit_ref(ref) else ref.partition("#")[0]

ATTACHED_PREFIX = "edition/"
PROTECTED_NAMES = frozenset({"citations", CITATION_REGISTRY_NAME})

REGISTRY_SCHEMA: tuple[tuple[str, str], ...] = (
    ("cite", "VARCHAR"), ("target_unit_ref", "VARCHAR"), ("source", "VARCHAR"),
    ("kind", "VARCHAR"), ("version", "BIGINT"), ("location_json", "VARCHAR"),
    ("quote", "VARCHAR"), ("label", "VARCHAR"), ("meta_json", "VARCHAR"),
)
PUBLIC_CITATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("cite", "VARCHAR"), ("unit_ref", "VARCHAR"), ("source", "VARCHAR"),
    ("kind", "VARCHAR"), ("version", "BIGINT"), ("location_json", "VARCHAR"),
    ("quote", "VARCHAR"), ("label", "VARCHAR"), ("meta_json", "VARCHAR"),
)

_CITE_PAGES = '_laceleaf."cite_pages"'
_CITE_PAGES_EMPTY = "SELECT NULL::VARCHAR AS unit_ref, NULL::BIGINT AS page WHERE false"


def is_internal_name(name: str) -> bool:
    return name.startswith("_laceleaf")


def _schema_types(desc: RelationDescriptor) -> dict[str, str]:
    return {col: dtype.upper() for col, dtype in desc.schema}


def _primary_cite_col(desc: RelationDescriptor) -> str | None:
    return primary_cite_column(desc.cite_columns)


def _is_list_type(dtype: str | None) -> bool:
    return dtype is not None and dtype.upper().endswith("[]")


def _strip_unit_prefix_sql(expr: str) -> str:
    # the SQL twin of is_synthetic_unit_ref: only a ref with no `#` is a plain whole-unit ref
    return (
        f"CASE WHEN starts_with({expr}::VARCHAR, 'unit:') AND strpos({expr}::VARCHAR, '#') = 0 "
        f"THEN substr({expr}::VARCHAR, 6) ELSE {expr}::VARCHAR END"
    )


def _ref_page_sql(ref_expr: str) -> str:
    pat = lit(FILE_UNIT.format(COLLECTION_NAME_RE))
    return f"TRY_CAST(nullif(regexp_extract(split_part({_strip_unit_prefix_sql(ref_expr)}, '#', 1), {pat}, 2), '') AS BIGINT)"


# The cite_* helpers take a citation ref or a layer's `cite` list. A list must hold at most one
# citation: NULL and [] give NULL, [x] gives x, and a longer list raises instead of guessing.
_ONE_CITE_MACRO = (
    "CREATE OR REPLACE MACRO _laceleaf.one_cite(ref) AS CASE "
    "WHEN typeof(ref) NOT LIKE '%[]' THEN ref::VARCHAR "
    "WHEN len(ref) <= 1 THEN ref[1] "
    "ELSE error('cite holds ' || len(ref) || ' citations; use UNNEST(cite) for all of them "
    "or cite_page(cite[1]) for the first') END"
)


def install_citation_macros(con: duckdb.DuckDBPyConnection) -> None:
    unit = (
        "list_transform([_laceleaf.one_cite(ref)], "
        "lambda _r: CASE WHEN starts_with(_r, 'unit:') AND strpos(_r, '#') = 0 "
        "THEN substr(_r, 6) ELSE split_part(_r, '#', 1) END)[1]"
    )
    pat, chunk, region = (
        lit(FILE_UNIT.format(COLLECTION_NAME_RE)),
        lit(CHUNK_UNIT.format(COLLECTION_NAME_RE)),
        lit(REGION_UNIT.format(COLLECTION_NAME_RE)),
    )
    file_m = f"regexp_extract({unit}, {pat}, ['e', 'p', 'c', 'u', 'v'])"
    chunk_m = f"regexp_extract({unit}, {chunk}, ['e', 'f', 's', 'd', 'v'])"
    region_m = f"regexp_extract({unit}, {region}, ['e', 't', 'p', 'b', 'v'])"
    page_expr = (
        f"coalesce("
        f"TRY_CAST(nullif(regexp_extract({unit}, {pat}, 2), '') AS BIGINT), "
        f"TRY_CAST(nullif(regexp_extract({unit}, {region}, 3), '') AS BIGINT)"
        f")"
    )
    con.execute(
        f"CREATE SCHEMA IF NOT EXISTS _laceleaf; CREATE OR REPLACE VIEW {_CITE_PAGES} AS {_CITE_PAGES_EMPTY}; "
        f"{_ONE_CITE_MACRO}; "
        f"CREATE OR REPLACE MACRO file_ref(ref) AS coalesce("
        f"list_transform([{file_m}], lambda _m: CASE WHEN _m.e <> '' THEN _m.e || '.' || _m.v END)[1], "
        f"list_transform([{region_m}], lambda _m: CASE WHEN _m.e <> '' THEN _m.e || '.' || _m.v END)[1]); "
        f"CREATE OR REPLACE MACRO page_of(ref) AS {page_expr}; "
        f"CREATE OR REPLACE MACRO cite_page(ref) AS coalesce({page_expr}, (SELECT page FROM {_CITE_PAGES} WHERE unit_ref = {unit})); "
        f"CREATE OR REPLACE MACRO chunk_parent(ref) AS list_transform([{chunk_m}], lambda _m: CASE WHEN _m.e <> '' THEN _m.e || '.' || _m.v END)[1]; "
        f"CREATE OR REPLACE MACRO region_parent(ref) AS list_transform([{region_m}], lambda _m: CASE WHEN _m.e <> '' THEN _m.e || '.' || _m.v END)[1]"
    )


def _file_pages_unit_sql(desc: RelationDescriptor, rev: Revision) -> str | None:
    entity_expr = "left(unit_ref, length(unit_ref) - length(split_part(unit_ref, '.', -1)) - 1) || 'p' || page || '.' || split_part(unit_ref, '.', -1) AS unit_ref"
    pub = desc.meta.get("public_name")
    src_name = str(pub) if isinstance(pub, str) and pub in rev.relations else desc.name
    src_desc = rev.relations.get(src_name) or desc
    src_ref = duckdb_ref(src_name, src_desc)
    if "page_count" in _schema_types(src_desc):
        return f"SELECT {entity_expr} FROM (SELECT unit_ref, unnest(range(1, CAST(page_count AS BIGINT) + 1)) AS page FROM {src_ref} WHERE page_count IS NOT NULL AND page_count > 0)"
    if desc.name.startswith("_files__"):
        probe = f"_probe__{desc.name[len('_files__'):]}"
        if probe in rev.relations and "page_count" in _schema_types(rev.relations[probe]):
            return (
                f"SELECT {entity_expr} FROM (SELECT f.unit_ref, unnest(range(1, CAST(p.page_count AS BIGINT) + 1)) AS page "
                f"FROM {src_ref} f JOIN {duckdb_ref(probe, rev.relations.get(probe))} p "
                f"ON p.input_unit_ref IN (f.sha256, f.sha256 || ':' || {FILE_SUFFIX_SQL}) "
                f"WHERE p.page_count IS NOT NULL AND p.page_count > 0)"
            )
    return None


def bind_citation_registry(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    *,
    scan_sql: Callable[[RelationDescriptor], str],
) -> None:
    if CITATION_REGISTRY_NAME in rev.relations:
        con.execute(
            f"CREATE OR REPLACE VIEW main.{q(CITATION_REGISTRY_NAME)} AS {scan_sql(rev.relations[CITATION_REGISTRY_NAME])}"
        )
    else:
        cols = ", ".join(f"CAST(NULL AS {t}) AS {q(c)}" for c, t in (("unit_ref", "VARCHAR"), *REGISTRY_SCHEMA))
        con.execute(f"CREATE OR REPLACE VIEW main.{q(CITATION_REGISTRY_NAME)} AS SELECT {cols} WHERE false")


EVIDENCE_VIEW_KEY = "\0evidence views"


def evidence_view_key(name: str) -> str:
    return f"{EVIDENCE_VIEW_KEY}:{name}"


def bind_evidence_view(
    con: duckdb.DuckDBPyConnection,
    name: str,
    desc: RelationDescriptor,
    view_sql: dict[str, str] | None = None,
) -> None:
    if is_internal_name(name) or not desc.cite_columns:
        return
    ref = duckdb_ref(name, desc)
    ev_ref = duckdb_evidence_ref(name, desc)
    tmap = _schema_types(desc)
    branches = [
        f"SELECT unit_ref AS result_ref, {'unnest(' + q(c) + ')' if _is_list_type(tmap.get(c)) else q(c)} AS cite FROM {ref} WHERE {q(c)} IS NOT NULL"
        for c in desc.cite_columns
    ]
    ddl = (
        f"CREATE OR REPLACE VIEW {ev_ref} AS SELECT e.result_ref, c.label, e.cite "
        f"FROM ({' UNION ALL '.join(branches)}) e LEFT JOIN main.{q(CITATION_REGISTRY_NAME)} c ON c.cite = e.cite WHERE e.cite IS NOT NULL"
    )
    key = evidence_view_key(name)
    if view_sql is not None and view_sql.get(key) == ddl:
        return
    con.execute(ddl)
    if view_sql is not None:
        view_sql[key] = ddl


CITATION_VIEW_KEY = "\0citation views"   # where a connection's bound state records the SQL below


def _create_view(con: duckdb.DuckDBPyConnection, name: str, sql: str, created: dict[str, str] | None) -> None:
    """CREATE OR REPLACE `name`, unless `created` shows this connection already holds it with this SQL."""
    key = f"{CITATION_VIEW_KEY}:{name}"
    if created is not None and created.get(key) == sql:
        return
    con.execute(f"CREATE OR REPLACE VIEW {name} AS {sql}")
    if created is not None:
        created[key] = sql


def _primary_cite_expr(desc: RelationDescriptor) -> str | None:
    if desc.policy == "files" or (col := _primary_cite_col(desc)) is None:
        return None
    if _is_list_type(_schema_types(desc).get(col)):
        return f"CASE WHEN len({q(col)}) = 1 THEN {q(col)}[1] ELSE NULL END"
    return q(col)


def _direct_carried_branches(desc: RelationDescriptor) -> list[str]:
    ref = duckdb_ref(desc.name, desc)
    tmap = _schema_types(desc)
    out: list[str] = []
    for c in desc.cite_columns:
        if _is_list_type(tmap.get(c)):
            out.append(
                f"SELECT _c AS cite FROM (SELECT unnest({q(c)}) AS _c FROM {ref} WHERE {q(c)} IS NOT NULL) "
                f"WHERE _c IS NOT NULL"
            )
        else:
            out.append(f"SELECT {q(c)} AS cite FROM {ref} WHERE {q(c)} IS NOT NULL")
    return out


def _cite_list_expr(desc: RelationDescriptor) -> str:
    if not desc.cite_columns:
        return "CAST(NULL AS VARCHAR[])"
    tmap = _schema_types(desc)
    parts: list[str] = []
    for c in desc.cite_columns:
        if _is_list_type(tmap.get(c)):
            parts.append(f"coalesce(CAST({q(c)} AS VARCHAR[]), CAST([] AS VARCHAR[]))")
        else:
            parts.append(f"CASE WHEN {q(c)} IS NOT NULL THEN [CAST({q(c)} AS VARCHAR)] ELSE CAST([] AS VARCHAR[]) END")
    expr = parts[0]
    for nxt in parts[1:]:
        expr = f"list_concat({expr}, {nxt})"
    return expr


def _driving_deps(desc: RelationDescriptor) -> list[str]:
    raw_sources = desc.meta.get("sources")
    deps = [str(s) for s in raw_sources] if isinstance(raw_sources, list) else list(desc.dependencies)
    return list(dict.fromkeys(deps))


def _is_live_file_dep(desc: RelationDescriptor, dep_desc: RelationDescriptor) -> bool:
    return (
        _carries_file_key(desc)
        and (
            dep_desc.policy == "files"
            or public_kind(dep_desc) == "collection"
            or (dep_desc.policy == "derived" and _carries_file_key(dep_desc))
        )
        and any(c == "file" for c, _ in dep_desc.schema)
    )


def _flattenable_derived(
    rels: Mapping[str, RelationDescriptor],
    bound_names: AbstractSet[str],
    deferred: AbstractSet[str],
) -> tuple[dict[str, list[tuple[str, bool]]], set[str]]:
    """Derived layers whose chained liveness can be resolved in O(N) instead of O(N^2) nested view expansion."""
    cand: dict[str, list[str]] = {}
    for n, d in sorted(rels.items()):
        if (
            is_internal_name(n)
            or d.policy != "derived"
            or not d.parts
            or n not in bound_names
            or n in deferred
            or d.meta.get("selection")
            or not any(c == "input_unit_ref" for c, _ in d.schema)
        ):
            continue
        present = [dep for dep in _driving_deps(d) if dep in rels]
        if not present:
            continue
        if all(
            dep in bound_names
            and dep not in deferred
            and (rels[dep].policy != "view" or public_kind(rels[dep]) == "collection")
            for dep in present
        ):
            cand[n] = present
    if not any(dep in cand for deps in cand.values() for dep in deps):
        return {}, set()
    flat_deps: dict[str, list[tuple[str, bool]]] = {
        n: [
            (dep, _is_live_file_dep(rels[n], rels[dep]) or _source_allows_file_children(rels[dep]))
            for dep in deps
        ]
        for n, deps in cand.items()
    }
    flat_roots = {dep for deps in flat_deps.values() for dep, _ in deps if dep not in flat_deps}
    return flat_deps, flat_roots


def _raw_derived_scan_sql(
    data_dir: Path,
    desc: RelationDescriptor,
    select_exprs: Sequence[str],
    extra_cols: Sequence[tuple[str, str]],
) -> str:
    paths = ", ".join(lit(data_dir / p) for p in desc.parts)
    raw = f"read_parquet([{paths}], union_by_name = true)"
    stub_cols = (
        ("unit_ref", "VARCHAR"),
        ("input_unit_ref", "VARCHAR"),
        *extra_cols,
        (_ROW_SEQ, "BIGINT"),
        (_ROW_DELETED, "BOOLEAN"),
    )
    empty = ", ".join(f"CAST(NULL AS {t}) AS {q(c)}" for c, t in stub_cols)
    typed = f"(SELECT * FROM {raw} UNION ALL BY NAME SELECT {empty} WHERE false)"
    if len(desc.parts) > 1:
        typed = f"(SELECT * FROM {typed} QUALIFY {_ROW_SEQ} = max({_ROW_SEQ}) OVER (PARTITION BY input_unit_ref))"
    return f"SELECT {lit(desc.name)} AS rel, unit_ref, input_unit_ref, {', '.join(select_exprs)} FROM {typed} WHERE NOT {_ROW_DELETED}"


def _flat_live_ctes(
    flat_deps: Mapping[str, list[tuple[str, bool]]],
    flat_roots: AbstractSet[str],
    rels: Mapping[str, RelationDescriptor],
) -> str:
    dep_rows = ", ".join(
        f"({lit(rel)}, {lit(dep)}, {'true' if fc else 'false'})"
        for rel, deps in sorted(flat_deps.items())
        for dep, fc in deps
    )
    has_fc = any(fc for deps in flat_deps.values() for _, fc in deps)
    has_non_fc = any(not fc for deps in flat_deps.values() for _, fc in deps)
    if has_fc and has_non_fc:
        parent_fc = _splitter_parent_sql(allow_file_children=True, col="r.input_unit_ref")
        parent_nf = _splitter_parent_sql(allow_file_children=False, col="r.input_unit_ref")
        match_expr = f"CASE WHEN d.fc THEN coalesce({parent_fc}, r.input_unit_ref) ELSE coalesce({parent_nf}, r.input_unit_ref) END"
    else:
        parent_sql = _splitter_parent_sql(allow_file_children=has_fc, col="r.input_unit_ref")
        match_expr = f"coalesce({parent_sql}, r.input_unit_ref)"

    base_branches = [
        f"SELECT {lit(root)} AS rel, unit_ref FROM {duckdb_ref(root, rels[root])}"
        for root in sorted(flat_roots)
        if rels[root].policy == "view" or rels[root].parts
    ]
    base_branches.append("SELECT rel, unit_ref FROM _raw WHERE input_unit_ref IS NULL")
    return (
        f"_deps(rel, dep, fc) AS (VALUES {dep_rows}), "
        f"_live(rel, unit_ref) AS ("
        f"{' UNION '.join(base_branches)} "
        f"UNION "
        f"SELECT r.rel, r.unit_ref FROM _raw r JOIN _deps d ON d.rel = r.rel "
        f"JOIN _live l ON l.rel = d.dep AND l.unit_ref = {match_expr} "
        f"WHERE r.input_unit_ref IS NOT NULL)"
    )


@dataclass(frozen=True, slots=True)
class _FlatPlan:
    deps: dict[str, list[tuple[str, bool]]]
    roots: set[str]
    data_dir: Path


def _live_unit_branches(
    rev: Revision,
    active: Sequence[tuple[str, RelationDescriptor]],
    bound_names: AbstractSet[str],
    *,
    skip_rels: AbstractSet[str] = frozenset(),
    skip_roots: AbstractSet[str] = frozenset(),
) -> list[str]:
    rels = rev.relations
    branches: list[str] = []
    for n, d in active:
        if n in skip_rels:
            continue
        pub = d.meta.get("public_name") if d.policy == "files" else None
        src_name = pub if isinstance(pub, str) and pub in bound_names and pub in rels else n
        if src_name not in skip_roots:
            branches.append(f"SELECT unit_ref FROM {duckdb_ref(src_name, rels[src_name])}")
        if d.policy == "files" and (pc_sql := _file_pages_unit_sql(d, rev)) is not None:
            branches.append(pc_sql)
    return branches


def _bind_cite_pages_view(
    con: duckdb.DuckDBPyConnection,
    rels: Mapping[str, RelationDescriptor],
    citing: Sequence[RelationDescriptor],
    flat: _FlatPlan | None,
    created: dict[str, str] | None,
) -> None:
    flat_deps = flat.deps if flat is not None else {}
    flat_edges_citing = [d for d in citing if d.name in flat_deps and _primary_cite_expr(d) is not None]
    plain_edges = [
        f"SELECT unit_ref, {expr} AS parent FROM {duckdb_ref(d.name, d)} WHERE {expr} IS NOT NULL"
        for d in citing
        if d.name not in flat_deps and (expr := _primary_cite_expr(d)) is not None
    ]
    if flat_edges_citing and flat is not None:
        raw_branches: list[str] = []
        for n in sorted(flat.deps):
            d = rels[n]
            tmap = _schema_types(d)
            col = _primary_cite_col(d) if d.policy != "files" else None
            expr = _primary_cite_expr(d)
            extra = ((col, tmap.get(col, "VARCHAR")),) if col is not None else ()
            sel_expr = f"{expr} AS parent" if expr is not None else "CAST(NULL AS VARCHAR) AS parent"
            raw_branches.append(_raw_derived_scan_sql(flat.data_dir, d, (sel_expr,), extra))
        edge_branches = [
            "SELECT r.unit_ref, r.parent FROM _raw r JOIN _live l ON l.rel = r.rel AND l.unit_ref = r.unit_ref WHERE r.parent IS NOT NULL",
            *plain_edges,
        ]
        _create_view(con, _CITE_PAGES, (
            f"WITH RECURSIVE _raw AS MATERIALIZED ({' UNION ALL '.join(raw_branches)}), "
            f"{_flat_live_ctes(flat.deps, flat.roots, rels)}, "
            f"edges AS MATERIALIZED ("
            f"SELECT unit_ref, parent, {_ref_page_sql('parent')} AS page FROM ({' UNION ALL '.join(edge_branches)})"
            f"), paged(unit_ref, page) AS (SELECT unit_ref, page FROM edges WHERE page IS NOT NULL UNION "
            f"SELECT e.unit_ref, p.page FROM paged p JOIN edges e ON split_part({_strip_unit_prefix_sql('e.parent')}, '#', 1) = p.unit_ref WHERE e.page IS NULL"
            f") SELECT unit_ref, min(page) AS page FROM paged GROUP BY unit_ref"
        ), created)
        return
    if plain_edges:
        _create_view(con, _CITE_PAGES, (
            f"WITH RECURSIVE edges AS ("
            f"SELECT unit_ref, parent, {_ref_page_sql('parent')} AS page FROM ({' UNION ALL '.join(plain_edges)})"
            f"), paged(unit_ref, page) AS (SELECT unit_ref, page FROM edges WHERE page IS NOT NULL UNION "
            f"SELECT e.unit_ref, p.page FROM paged p JOIN edges e ON split_part({_strip_unit_prefix_sql('e.parent')}, '#', 1) = p.unit_ref WHERE e.page IS NULL"
            f") SELECT unit_ref, min(page) AS page FROM paged GROUP BY unit_ref"
        ), created)
        return
    _create_view(con, _CITE_PAGES, _CITE_PAGES_EMPTY, created)


def _parse_accepted_source(
    rels: Mapping[str, RelationDescriptor],
    bound_names: AbstractSet[str],
    old_ref: object,
    rec: object,
) -> tuple[str, str, str, int | None] | None:
    if not isinstance(rec, Mapping):
        return None
    col, acc_as = rec.get("collection"), rec.get("accepted_as")
    if not (isinstance(col, str) and isinstance(acc_as, str) and col and acc_as):
        return None
    col_desc = rels.get(col)
    if col_desc is None or col_desc.policy != "files" or col not in bound_names:
        return None
    pc = rec.get("page_count")
    page_count = pc if isinstance(pc, int) and not isinstance(pc, bool) and pc > 0 else None
    return col, str(old_ref), acc_as, page_count


def _render_accepted_unit_branches(
    rels: Mapping[str, RelationDescriptor],
    files_by_col: Mapping[str, list[tuple[str, str]]],
    pages_by_col: Mapping[str, list[tuple[str, str, int]]],
) -> list[str]:
    branches: list[str] = []
    for col, pairs in sorted(files_by_col.items()):
        col_ref = duckdb_ref(col, rels[col])
        vals = ", ".join(f"({lit(old_r)}, {lit(acc_r)})" for old_r, acc_r in pairs)
        branches.append(
            f"SELECT _a.old_ref AS unit_ref FROM (VALUES {vals}) _a(old_ref, acc_as) "
            f"WHERE EXISTS (SELECT 1 FROM {col_ref} _f WHERE _f.unit_ref = _a.acc_as)"
        )
    for col, triples in sorted(pages_by_col.items()):
        col_ref = duckdb_ref(col, rels[col])
        vals = ", ".join(f"({lit(old_r)}, {lit(acc_r)}, {pc})" for old_r, acc_r, pc in triples)
        branches.append(
            "SELECT left(_a.old_ref, length(_a.old_ref) - length(split_part(_a.old_ref, '.', -1)) - 1) "
            "|| 'p' || _a.page || '.' || split_part(_a.old_ref, '.', -1) AS unit_ref "
            f"FROM (SELECT old_ref, acc_as, unnest(range(1, CAST(pc AS BIGINT) + 1)) AS page "
            f"FROM (VALUES {vals}) _v(old_ref, acc_as, pc)) _a "
            f"WHERE EXISTS (SELECT 1 FROM {col_ref} _f WHERE _f.unit_ref = _a.acc_as)"
        )
    return branches


def _accepted_unit_branches(
    rev: Revision,
    bound_names: AbstractSet[str],
) -> list[str]:
    rels = rev.relations
    if not any(d.meta.get("accepted_sources") for d in rels.values()):
        return []
    files_by_col: dict[str, list[tuple[str, str]]] = {}
    pages_by_col: dict[str, list[tuple[str, str, int]]] = {}
    seen_files: set[tuple[str, str, str]] = set()
    seen_pages: set[tuple[str, str, str, int]] = set()
    for n, d in sorted(rels.items()):
        raw = None if is_internal_name(n) else d.meta.get("accepted_sources")
        if not isinstance(raw, Mapping) or not raw:
            continue
        for old_ref, rec in sorted(raw.items()):
            parsed = _parse_accepted_source(rels, bound_names, old_ref, rec)
            if parsed is None:
                continue
            col, old_str, acc_as, page_count = parsed
            if (fkey := (col, old_str, acc_as)) not in seen_files:
                seen_files.add(fkey)
                files_by_col.setdefault(col, []).append((old_str, acc_as))
            if page_count is not None and (pkey := (col, old_str, acc_as, page_count)) not in seen_pages:
                seen_pages.add(pkey)
                pages_by_col.setdefault(col, []).append((old_str, acc_as, page_count))
    return _render_accepted_unit_branches(rels, files_by_col, pages_by_col)


def _bind_public_citations_view(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    active: Sequence[tuple[str, RelationDescriptor]],
    citing: Sequence[RelationDescriptor],
    bound_names: AbstractSet[str],
    flat: _FlatPlan | None,
    created: dict[str, str] | None,
) -> None:
    rels = rev.relations
    sel = "c.cite, c.target_unit_ref AS unit_ref, c.source, c.kind, c.version, c.location_json, c.quote, c.label, c.meta_json"
    if not citing or CITATION_REGISTRY_NAME not in rels:
        _create_view(con, 'main."citations"', f"SELECT {sel} FROM main.{q(CITATION_REGISTRY_NAME)} c WHERE false", created)
        return
    accepted_branches = _accepted_unit_branches(rev, bound_names)

    if flat is not None:
        cit_raw_branches = [
            _raw_derived_scan_sql(
                flat.data_dir,
                rels[n],
                (f"{_cite_list_expr(rels[n])} AS cites",),
                tuple((c, _schema_types(rels[n]).get(c, "VARCHAR")) for c in rels[n].cite_columns),
            )
            for n in sorted(flat.deps)
        ]
        carried_branches = [
            *(
                [
                    "SELECT _c AS cite FROM (SELECT unnest(r.cites) AS _c FROM _raw r "
                    "JOIN _live l ON l.rel = r.rel AND l.unit_ref = r.unit_ref WHERE r.cites IS NOT NULL) WHERE _c IS NOT NULL"
                ]
                if any(d.name in flat.deps for d in citing)
                else []
            ),
            *(branch for d in citing if d.name not in flat.deps for branch in _direct_carried_branches(d)),
        ]
        live_branches = [
            "SELECT unit_ref FROM _live",
            *_live_unit_branches(rev, active, bound_names, skip_rels=flat.deps.keys(), skip_roots=flat.roots),
            *accepted_branches,
        ]
        _create_view(con, 'main."citations"', (
            f"WITH RECURSIVE _raw AS MATERIALIZED ({' UNION ALL '.join(cit_raw_branches)}), "
            f"{_flat_live_ctes(flat.deps, flat.roots, rels)} "
            f"SELECT {sel} FROM main.{q(CITATION_REGISTRY_NAME)} c "
            f"WHERE c.cite IN ({' UNION '.join(carried_branches)}) "
            f"AND c.target_unit_ref IN ({' UNION '.join(live_branches)})"
        ), created)
        return

    live_units = [*_live_unit_branches(rev, active, bound_names), *accepted_branches]
    if live_units:
        carried = [branch for d in citing for branch in _direct_carried_branches(d)]
        _create_view(con, 'main."citations"', (
            f'SELECT {sel} FROM main.{q(CITATION_REGISTRY_NAME)} c '
            f'WHERE c.cite IN ({" UNION ".join(carried)}) AND c.target_unit_ref IN ({" UNION ".join(live_units)})'
        ), created)
        return
    _create_view(con, 'main."citations"', f"SELECT {sel} FROM main.{q(CITATION_REGISTRY_NAME)} c WHERE false", created)


def bind_citation_views(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    deferred: AbstractSet[str],
    bound_names: AbstractSet[str],
    created: dict[str, str] | None = None,
    *,
    data_dir: Path | None = None,
) -> None:
    rels = rev.relations
    active = [
        (n, d) for n, d in sorted(rels.items())
        if not is_internal_name(n) and d.policy != "view" and n in bound_names and n not in deferred and d.parts
    ]
    citing = [d for _, d in active if d.cite_columns]
    flat_deps, flat_roots = _flattenable_derived(rels, bound_names, deferred)
    flat = _FlatPlan(flat_deps, flat_roots, data_dir) if (flat_deps and data_dir is not None) else None
    _bind_cite_pages_view(con, rels, citing, flat, created)
    _bind_public_citations_view(con, rev, active, citing, bound_names, flat, created)
