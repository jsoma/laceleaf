"""Per-unit status storage and SQL projections."""
from __future__ import annotations

import datetime
import re
from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa

from ..core.engine import _ROW_DELETED, _ROW_HASH, _ROW_SEQ, Core, duckdb_ref, public_kind
from ..errors import LaceleafError
from ..schema import SETTLED, UnitState, duck_to_arrow, lit, q
from ..storage.catalog import JsonValue, RelationDescriptor, Revision, Transaction
from ..storage.refs import CHUNK_UNIT, COLLECTION_NAME_RE, ENTITY_RE, ENTITY_SQL, FIELD_RE, FILE_UNIT, REGION_UNIT
from ..storage.status_sql import STATUS_SCHEMA, STATUS_VIEW_COLUMNS, key_col, not_removed_sql, refk_col, unit_state_sql
from .scopes import KIND_LAYER, scopes_backing_name

_STATUS_VIEW_BASE_COLS: str = "input_unit_ref AS unit_ref, " + ", ".join(c for c, _ in STATUS_VIEW_COLUMNS[1:])

_STATUS_KEY_MIRRORS: tuple[tuple[str, str], ...] = (
    ("file", "VARCHAR"),
    ("page", "BIGINT"),
)

_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1


def _normalize_status_page(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and _INT64_MIN <= val <= _INT64_MAX:
        return val
    return None


def _status_mirror_cols(gk_cols: Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    gk_lower = {k.lower() for k, _ in gk_cols}
    return tuple((c, t) for c, t in _STATUS_KEY_MIRRORS if c not in gk_lower)

_STATUS_PART_COLS: tuple[tuple[str, str], ...] = (
    ("unit_ref", "VARCHAR"),
    *STATUS_SCHEMA,
    (_ROW_HASH, "VARCHAR"),
    (_ROW_SEQ, "BIGINT"),
    (_ROW_DELETED, "BOOLEAN"),
)


def _status_backing_name(into: str) -> str:
    return f"_status__{into}"


def _status_view_name(into: str) -> str:
    return f"{into}_status"


def _check_status_ownership(relations: Mapping[str, RelationDescriptor], into: str) -> None:
    """Refuse occupied `<into>_status` or `_status__<into>` names unless owned by `into`."""
    view_name = _status_view_name(into)
    backing = _status_backing_name(into)
    view_low = view_name.lower()
    backing_low = backing.lower()
    for rel_name, desc in relations.items():
        low = rel_name.lower()
        if low == view_low:
            if rel_name != view_name or desc.policy != "view" or desc.meta.get("status_for") != into:
                raise LaceleafError(
                    "name_collision",
                    f"cannot publish {into!r}: status relation name {rel_name!r} is already used by another relation",
                )
        elif low == backing_low and (
            rel_name != backing or desc.policy != "keyed" or desc.meta.get("status_for") != into
        ):
            raise LaceleafError(
                "name_collision",
                f"cannot publish {into!r}: internal status name {rel_name!r} is already used by another relation",
            )


def _status_arrow_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    extra_cols: Sequence[tuple[str, str]] = (),
) -> pa.Table:
    arrays: dict[str, pa.Array] = {}
    for col, dtype_name in (*_STATUS_PART_COLS, *extra_cols):
        pa_type = duck_to_arrow(dtype_name)
        arrays[col] = pa.array([row.get(col) for row in rows], type=pa_type)
    return pa.table(arrays)


def _read_prior_status(core: Core, rev: Revision, into: str) -> dict[str, dict[str, Any]]:
    backing = _status_backing_name(into)
    if backing not in rev.relations:
        return {}
    with core._read_cursor(rev, targets=[backing]) as con:
        cur = con.execute(f"SELECT * FROM main.{q(backing)}")
        cols = [d[0] for d in (cur.description or ())]
        rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
    return {str(r["input_unit_ref"]): r for r in rows if r.get("input_unit_ref") is not None}


def _live_status_by_entity(status_map: Mapping[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Latest live status row per entity (`unit_ref` without `.version`), matching `plan.plan_sql`."""
    best: dict[str, dict[str, Any]] = {}
    for ref, rec in status_map.items():
        if rec.get("live") is None:
            continue
        entity = ref.rpartition(".")[0]
        prev = best.get(entity)
        if prev is None or int(rec.get("seq") or 0) >= int(prev.get("seq") or 0):
            best[entity] = rec
    return best


def _source_text_fields_for_status(desc: RelationDescriptor, kind: str) -> list[str]:
    from . import plan as planning

    if kind == "collection":
        return [] if desc.meta.get("made_for") else ["text"]
    if kind == "layer":
        skip = set(desc.cite_columns)
        return [
            c
            for c, t in planning.layer_columns(desc)
            if t.upper() == "VARCHAR" and c not in skip and re.fullmatch(FIELD_RE, c)
        ]
    if kind == "table":
        skip = {*desc.cite_columns, "unit_ref", "input_unit_ref"}
        return [
            c
            for c, t in desc.schema
            if t.upper() == "VARCHAR" and c not in skip and not c.startswith("_laceleaf") and re.fullmatch(FIELD_RE, c)
        ]
    return []


def per_unit_current_sql(
    relations: Mapping[str, RelationDescriptor],
    sources: Sequence[str],
    status_ref: str,
    *,
    unit_ref_col: str = "input_unit_ref",
) -> str | None:
    """Pure catalog SQL returning current `unit_ref`s of `sources` (rows, files, pages, clips, plugins, chunks)."""
    col = q(unit_ref_col)
    branches: list[str] = []
    for src in sources:
        sdesc = relations.get(src)
        if sdesc is None:
            continue
        skind = public_kind(sdesc)
        if skind is None or (sdesc.policy == "view" and not sdesc.meta.get("has_unit_ref")):
            continue
        sref = duckdb_ref(src, sdesc)
        branches.append(f"SELECT unit_ref FROM {sref}")
        fields = _source_text_fields_for_status(sdesc, skind)
        if skind == "collection":
            if fields:
                col_pat = lit(
                    f"^({COLLECTION_NAME_RE}:{ENTITY_RE})"
                    r"(?:p([1-9][0-9]*)"
                    r"|c(0|[1-9][0-9]*)u([1-9][0-9]*)"
                    r"|@([a-z][a-z0-9_]*):([^\s#.]+)"
                    r"|~text:(0|[1-9][0-9]*)-([1-9][0-9]*))"
                    r"[.]([0-9a-f]+)$"
                )
                groups = "['e', 'p', 'ci', 'cu', 'pk', 'pu', 'cs', 'ce', 'v']"
                proj = "m.e AS entity, m.p AS p_raw, m.ci AS ci_raw, m.cu AS cu_raw, m.cs AS cs_raw, m.ce AS ce_raw"
                chunk_when = (
                    "WHEN c.cs_raw <> '' THEN TRY_CAST(c.cs_raw AS BIGINT) < TRY_CAST(c.ce_raw AS BIGINT) "
                    "AND p.kind = 'text' AND p.blob IS NOT NULL "
                    "AND TRY_CAST(c.ce_raw AS BIGINT) <= laceleaf_text_chars(p.blob) "
                )
            else:
                col_pat = lit(
                    f"^({COLLECTION_NAME_RE}:{ENTITY_RE})"
                    r"(?:p([1-9][0-9]*)"
                    r"|c(0|[1-9][0-9]*)u([1-9][0-9]*)"
                    r"|@([a-z][a-z0-9_]*):([^\s#.]+))"
                    r"[.]([0-9a-f]+)$"
                )
                groups = "['e', 'p', 'ci', 'cu', 'pk', 'pu', 'v']"
                proj = "m.e AS entity, m.p AS p_raw, m.ci AS ci_raw, m.cu AS cu_raw"
                chunk_when = ""
            branches.append(
                f"SELECT c.sub_ent || '.' || split_part(p.unit_ref, '.', -1) AS unit_ref "
                f"FROM (SELECT DISTINCT {ENTITY_SQL.format('ref')} AS sub_ent, {proj} "
                f"FROM (SELECT {col} AS ref, regexp_extract({col}, {col_pat}, {groups}) AS m "
                f"FROM {status_ref}) _m "
                f"WHERE m.e <> '') c "
                f"JOIN {sref} p ON {ENTITY_SQL.format('p.unit_ref')} = c.entity "
                "WHERE CASE "
                "WHEN c.p_raw <> '' THEN p.page_count IS NOT NULL "
                "AND TRY_CAST(c.p_raw AS BIGINT) >= 1 AND TRY_CAST(c.p_raw AS BIGINT) <= CAST(p.page_count AS BIGINT) "
                "WHEN c.ci_raw <> '' THEN p.duration IS NOT NULL AND p.duration > 0 "
                "AND TRY_CAST(c.cu_raw AS BIGINT) > 0 "
                "AND TRY_CAST(c.ci_raw AS BIGINT) < 1 + CAST(floor((round(p.duration * 1000000) - 1) "
                "/ TRY_CAST(c.cu_raw AS BIGINT)) AS BIGINT) "
                f"{chunk_when}"
                "ELSE TRUE END"
            )
            reg_pat = lit(REGION_UNIT.format(COLLECTION_NAME_RE))
            branches.append(
                f"SELECT c.sub_ent || '.' || split_part(p.unit_ref, '.', -1) AS unit_ref "
                f"FROM (SELECT DISTINCT {ENTITY_SQL.format('ref')} AS sub_ent, m.e AS entity, m.p AS p_raw "
                f"FROM (SELECT {col} AS ref, regexp_extract({col}, {reg_pat}, ['e', 't', 'p', 'b', 'v']) AS m "
                f"FROM {status_ref} WHERE contains({col}, '^')) _m "
                f"WHERE m.e <> '') c "
                f"JOIN {sref} p ON {ENTITY_SQL.format('p.unit_ref')} = c.entity "
                "WHERE CASE WHEN c.p_raw <> '' THEN p.page_count IS NOT NULL "
                "AND TRY_CAST(c.p_raw AS BIGINT) >= 1 AND TRY_CAST(c.p_raw AS BIGINT) <= CAST(p.page_count AS BIGINT) "
                "ELSE TRUE END"
            )
        else:
            if fields:
                chunk_pat = lit(CHUNK_UNIT.format(COLLECTION_NAME_RE))
                text_expr = "CASE c.field " + " ".join(f"WHEN {lit(f)} THEN p.{q(f)}" for f in fields) + " END"
                cond = f"c.field IN ({', '.join(lit(f) for f in fields)}) AND c.s < c.e AND c.e <= length({text_expr})"
                branches.append(
                    f"SELECT c.sub_ent || '.' || split_part(p.unit_ref, '.', -1) AS unit_ref "
                    f"FROM (SELECT DISTINCT {ENTITY_SQL.format('ref')} AS sub_ent, "
                    "m.e AS entity, m.f AS field, TRY_CAST(m.s AS BIGINT) AS s, TRY_CAST(m.d AS BIGINT) AS e "
                    f"FROM (SELECT {col} AS ref, regexp_extract({col}, {chunk_pat}, ['e', 'f', 's', 'd', 'v']) AS m "
                    f"FROM {status_ref} WHERE contains({col}, '~')) _m "
                    "WHERE m.e <> '') c "
                    f"JOIN {sref} p ON {ENTITY_SQL.format('p.unit_ref')} = c.entity AND {cond}"
                )
            reg_pat = lit(REGION_UNIT.format(COLLECTION_NAME_RE))
            branches.append(
                f"SELECT c.sub_ent || '.' || split_part(p.unit_ref, '.', -1) AS unit_ref "
                f"FROM (SELECT DISTINCT {ENTITY_SQL.format('ref')} AS sub_ent, m.e AS entity "
                f"FROM (SELECT {col} AS ref, regexp_extract({col}, {reg_pat}, ['e', 't', 'p', 'b', 'v']) AS m "
                f"FROM {status_ref} WHERE contains({col}, '^')) _m "
                f"WHERE m.e <> '') c "
                f"JOIN {sref} p ON {ENTITY_SQL.format('p.unit_ref')} = c.entity"
            )
    if not branches:
        return None
    if len(branches) == 1:
        return f"SELECT DISTINCT unit_ref FROM ({branches[0]})"
    return "SELECT DISTINCT unit_ref FROM (" + " UNION ALL ".join(branches) + ")"


def _scope_live_entities_sql(
    into: str,
    target_meta: Mapping[str, JsonValue],
    relations: Mapping[str, RelationDescriptor],
) -> str | None:
    """SQL returning live entity refs (`unit_ref` without version) held by any scope in `target_meta`."""
    raw = target_meta.get("scopes")
    if not isinstance(raw, Mapping) or not raw:
        return None
    branches: list[str] = []
    table_owners: list[str] = []
    for owner, rec in raw.items():
        if not isinstance(rec, Mapping):
            continue
        sql = rec.get("sql")
        if isinstance(sql, str) and sql.strip():
            branches.append(
                f"SELECT {ENTITY_SQL.format('unit_ref')} AS e FROM ({sql}) WHERE unit_ref IS NOT NULL"
            )
        else:
            table_owners.append(str(owner))
    backing = scopes_backing_name(into)
    if table_owners and backing in relations:
        owners_sql = ", ".join(lit(o) for o in sorted(table_owners))
        branches.append(
            f"SELECT entity AS e FROM main.{q(backing)} "
            f"WHERE scope_kind = {lit(KIND_LAYER)} AND owner IN ({owners_sql})"
        )
    if not branches:
        return "SELECT NULL::VARCHAR AS e WHERE false"
    return " UNION ".join(dict.fromkeys(branches))


def _render_non_selection_status_sql(
    backing_ref: str,
    cur_sql: str | None,
    stale_terms: Sequence[str],
    gk_cols: Sequence[tuple[str, str]],
) -> str:
    state_expr = unit_state_sql("s", stale_sql=" OR ".join(stale_terms) if stale_terms else None)
    mirror_cols = _status_mirror_cols(gk_cols)
    mirror_proj = "".join(f", s.{c}" for c, _ in mirror_cols)
    key_proj = "".join(f", s.{q(key_col(k))} AS {q(k)}" for k, _ in gk_cols)
    if cur_sql is not None:
        page_pat = lit(FILE_UNIT.format(COLLECTION_NAME_RE))
        ood_page = f"TRY_CAST(NULLIF(regexp_extract(c.unit_ref, {page_pat}, 2), '') AS BIGINT)"
        ood_mirrors = "".join(
            f", {ood_page} AS {c}" if c == "page" else f", NULL::{t} AS {c}"
            for c, t in mirror_cols
        )
        null_keys = "".join(f", NULL::{t} AS {q(k)}" for k, t in gk_cols)
        return (
            f"WITH _active AS MATERIALIZED (SELECT * FROM {backing_ref} WHERE {not_removed_sql()}), "
            f"_cur AS MATERIALIZED ({cur_sql}) "
            f"SELECT s.input_unit_ref AS unit_ref, {state_expr} AS state, "
            "s.made_by, s.message, s.code, s.last_attempt, s.live, s.seq, s.fn, "
            "s.recipe_sig, s.run_sig, s.using_sig, s.results_sig, s.ran_at, "
            f"s.tokens_in, s.tokens_out, s.cost, s.model, s.settings{mirror_proj}{key_proj} "
            "FROM _active s "
            "WHERE s.input_unit_ref IN (SELECT unit_ref FROM _cur) "
            "UNION ALL "
            f"SELECT c.unit_ref, {lit(UnitState.OUT_OF_DATE)} AS state, "
            "NULL::VARCHAR AS made_by, NULL::VARCHAR AS message, NULL::VARCHAR AS code, "
            "NULL::VARCHAR AS last_attempt, NULL::BIGINT AS live, NULL::BIGINT AS seq, "
            "NULL::VARCHAR AS fn, NULL::VARCHAR AS recipe_sig, NULL::VARCHAR AS run_sig, "
            "NULL::VARCHAR AS using_sig, NULL::VARCHAR AS results_sig, NULL::TIMESTAMPTZ AS ran_at, "
            f"NULL::BIGINT AS tokens_in, NULL::BIGINT AS tokens_out, NULL::DOUBLE AS cost, NULL::VARCHAR AS model, "
            f"NULL::VARCHAR AS settings{ood_mirrors}{null_keys} "
            "FROM _cur c "
            "WHERE c.unit_ref NOT LIKE '%.0' "
            f"AND NOT EXISTS (SELECT 1 FROM {backing_ref} s WHERE s.input_unit_ref = c.unit_ref) "
            f"AND {ENTITY_SQL.format('c.unit_ref')} IN "
            f"(SELECT {ENTITY_SQL.format('input_unit_ref')} FROM _active)"
        )
    if stale_terms:
        return (
            f"SELECT s.input_unit_ref AS unit_ref, {state_expr} AS state, "
            "s.made_by, s.message, s.code, s.last_attempt, s.live, s.seq, s.fn, "
            "s.recipe_sig, s.run_sig, s.using_sig, s.results_sig, s.ran_at, "
            f"s.tokens_in, s.tokens_out, s.cost, s.model, s.settings{mirror_proj}{key_proj} "
            f"FROM {backing_ref} s "
            f"WHERE {not_removed_sql('s')}"
        )
    mirror_proj_plain = "".join(f", {c}" for c, _ in mirror_cols)
    key_proj_plain = "".join(f", {q(key_col(k))} AS {q(k)}" for k, _ in gk_cols)
    return (
        f"SELECT {_STATUS_VIEW_BASE_COLS}{mirror_proj_plain}{key_proj_plain} FROM {backing_ref} s "
        f"WHERE {not_removed_sql('s')}"
    )


def _write_status_backing(
    core: Core,
    tx: Transaction,
    backing: str,
    entries: Sequence[Mapping[str, Any]],
    *,
    reset: bool,
    extra_schema: tuple[tuple[str, str], ...],
    base_meta: Mapping[str, JsonValue],
) -> None:
    existing_backing = tx.relations.get(backing)
    backing_schema = (*STATUS_SCHEMA, *extra_schema)
    parts: tuple[str, ...] = () if (reset or existing_backing is None) else existing_backing.parts
    if entries:
        part_seq = next(iter(tx.allocate_ids(f"part_seq:{backing}", 1)))
        id_range = tx.allocate_ids(f"row:{backing}", len(entries))
        out_rows: list[dict[str, Any]] = []
        for uid, rec in zip(id_range, entries, strict=True):
            live_val = part_seq if rec["last_attempt"] in SETTLED else rec.get("live")
            out_rows.append(
                {
                    "unit_ref": f"{backing}:{uid}.0",
                    **rec,
                    "page": _normalize_status_page(rec.get("page")),
                    "live": live_val,
                    "seq": part_seq,
                    _ROW_HASH: "",
                    _ROW_SEQ: part_seq,
                    _ROW_DELETED: False,
                }
            )
        promoted = core._stage_and_promote(backing, _status_arrow_table(out_rows, extra_cols=extra_schema))
        parts = core._append_run_part(backing, parts, promoted)
    elif existing_backing is not None and not reset and parts:
        existing_cols = {c for c, _ in existing_backing.schema}
        if any(c not in existing_cols for c, _ in backing_schema):
            promoted = core._stage_and_promote(backing, _status_arrow_table([], extra_cols=extra_schema))
            parts = core._append_run_part(backing, parts, promoted)

    backing_meta: dict[str, JsonValue] = {} if (reset or existing_backing is None) else dict(existing_backing.meta)
    backing_meta.update(base_meta)
    if (
        existing_backing is None
        or reset
        or entries
        or existing_backing.schema != backing_schema
        or existing_backing.meta != backing_meta
    ):
        tx.set_relation(
            RelationDescriptor(
                name=backing,
                schema=backing_schema,
                policy="keyed",
                parts=parts,
                keys=("input_unit_ref",),
                meta=backing_meta,
            )
        )


def _selection_status_sql(
    backing: str,
    group_current_sql: str | None,
    gk_cols: Sequence[tuple[str, str]],
) -> str:
    state_expr = unit_state_sql(
        "s", stale_sql=f"s.input_unit_ref NOT IN ({group_current_sql})" if group_current_sql else None
    )
    mirror_proj = "".join(f", s.{c}" for c, _ in _status_mirror_cols(gk_cols))
    key_proj = "".join(f", s.{q(key_col(k))} AS {q(k)}" for k, _ in gk_cols)
    part_by = (
        "CASE WHEN starts_with(input_unit_ref, '_group:') "
        "THEN split_part(input_unit_ref, '.', 1) ELSE input_unit_ref END"
    )
    return (
        f"WITH _latest AS ("
        f"SELECT * FROM main.{q(backing)} "
        f"QUALIFY row_number() OVER (PARTITION BY {part_by} ORDER BY seq DESC) = 1"
        f") SELECT s.input_unit_ref AS unit_ref, {state_expr} AS state, "
        "s.made_by, s.message, s.code, s.last_attempt, s.live, s.seq, s.fn, "
        "s.recipe_sig, s.run_sig, s.using_sig, s.results_sig, s.ran_at, "
        f"s.tokens_in, s.tokens_out, s.cost, s.model, s.settings{mirror_proj}{key_proj} "
        f"FROM _latest s WHERE {not_removed_sql('s')}"
    )


def _non_selection_status_sql(
    tx: Transaction,
    into: str,
    backing: str,
    target_meta: Mapping[str, JsonValue],
    using_layers: Sequence[str],
    gk_cols: Sequence[tuple[str, str]],
    base_meta: dict[str, JsonValue],
) -> str:
    stale_terms: list[str] = []
    for idx, u_layer in enumerate(using_layers, start=1):
        u_status = f"{u_layer}_status"
        u_desc = tx.relations.get(u_status)
        if u_desc is None:
            continue
        u_ref = duckdb_ref(u_status, u_desc)
        stale_terms.append(
            f"NOT EXISTS (SELECT 1 FROM {u_ref} u "
            "WHERE u.unit_ref = s.input_unit_ref "
            "AND u.live IS NOT NULL "
            f"AND u.state IS DISTINCT FROM {lit(UnitState.OUT_OF_DATE)} "
            f"AND (u.results_sig IS NULL OR s.using_sig IS NULL OR split_part(s.using_sig, '|', {idx}) = u.results_sig))"
        )
    scope_live_sql = _scope_live_entities_sql(into, target_meta, tx.relations)
    live_stale_terms = (
        [*stale_terms, f"{ENTITY_SQL.format('s.input_unit_ref')} NOT IN ({scope_live_sql})"]
        if scope_live_sql is not None
        else stale_terms
    )
    raw_sources = target_meta.get("sources")
    source_list = [str(s) for s in raw_sources] if isinstance(raw_sources, list) else []
    backing_ref = f"main.{q(backing)}"
    cur_sql = per_unit_current_sql(tx.relations, source_list, "_active") if source_list else None
    if cur_sql is not None:
        base_meta["current_projected"] = True
    status_sql = _render_non_selection_status_sql(backing_ref, cur_sql, live_stale_terms, gk_cols)
    fallback_sql = (
        _render_non_selection_status_sql(backing_ref, cur_sql, stale_terms, gk_cols)
        if scope_live_sql is not None
        else None
    )
    base_meta["stage_fallback_sql"] = fallback_sql
    base_meta["stage_live_sql"] = status_sql if fallback_sql is not None else None
    base_meta["stage_fallback_active"] = False
    return status_sql


def _write_status_tx(
    core: Core,
    tx: Transaction,
    into: str,
    entries: Sequence[Mapping[str, Any]],
    *,
    reset: bool,
    target_meta: Mapping[str, JsonValue],
    group_key_columns: Sequence[tuple[str, str]] = (),
    ref_key_columns: Sequence[tuple[str, str]] = (),
    group_current_sql: str | None = None,
    using_layers: Sequence[str] = (),
) -> None:
    """Update the backing keyed status table and `<into>_status` view inside `tx`."""
    _check_status_ownership(tx.relations, into)
    backing = _status_backing_name(into)
    view_name = _status_view_name(into)
    gk_cols = tuple((str(k), str(t)) for k, t in group_key_columns)
    rk_cols = tuple((str(k), str(t)) for k, t in ref_key_columns)
    extra_schema = (
        tuple((key_col(k), t) for k, t in gk_cols)
        + tuple((refk_col(k), t) for k, t in rk_cols)
    )
    base_meta: dict[str, JsonValue] = {"internal": True, "status_for": into}
    if target_meta.get("recipe_layer"):
        base_meta["recipe_layer"] = True
    if gk_cols:
        base_meta["group_keys"] = [k for k, _ in gk_cols]

    _write_status_backing(
        core, tx, backing, entries, reset=reset, extra_schema=extra_schema, base_meta=base_meta
    )
    if target_meta.get("selection"):
        status_sql = _selection_status_sql(backing, group_current_sql, gk_cols)
    else:
        status_sql = _non_selection_status_sql(tx, into, backing, target_meta, using_layers, gk_cols, base_meta)
    core.save_view(view_name, status_sql, meta_extra=base_meta, _transaction=tx)


def _status_entry(
    *,
    input_unit_ref: str,
    state: str,
    last_attempt: str,
    made_by: str,
    fn: str | None,
    recipe_sig: str | None,
    run_sig: str | None,
    using_sig: str | None,
    results_sig: str | None,
    ran_at: datetime.datetime | None,
    message: str | None = None,
    code: str | None = None,
    live: int | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    cost: float | None = None,
    model: str | None = None,
    settings: str | None = None,
    file: str | None = None,
    page: int | None = None,
    source_sig: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "input_unit_ref": input_unit_ref,
        "state": state,
        "made_by": made_by,
        "message": message,
        "code": code,
        "last_attempt": last_attempt,
        "live": live,
        "fn": fn,
        "recipe_sig": recipe_sig,
        "run_sig": run_sig,
        "using_sig": using_sig,
        "results_sig": results_sig,
        "ran_at": ran_at,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost": cost,
        "model": model,
        "settings": settings,
        "file": file,
        "page": _normalize_status_page(page),
        "_laceleaf_source_sig": source_sig,
    }
    if extra:
        row.update(extra)
    return row
