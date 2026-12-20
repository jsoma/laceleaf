"""Status-view SQL helpers: unit-state expressions, staleness evaluation, reference fingerprints, and key codecs.

Distinct from `laceleaf.pipeline.plan.status_sql(spec, layer)`, which builds the planning query over a layer's status view for
a `RunSpec`. This module sits below `core.bind`, `plan`, and `run.*` with zero imports from `attach`, `citations`,
`plan`, or `run`.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

import duckdb

from ..errors import LaceleafError
from ..schema import UnitState, lit, q
from .catalog import RelationDescriptor, Revision
from .graph import _attachments_registry, _transitive_identity, duckdb_ref, public_kind
from .refs import owner_ref_sql

# The `_status__<layer>` backing table a run writes, in column order.
STATUS_SCHEMA: tuple[tuple[str, str], ...] = (
    ("input_unit_ref", "VARCHAR"),
    ("state", "VARCHAR"),
    ("made_by", "VARCHAR"),
    ("message", "VARCHAR"),
    ("code", "VARCHAR"),
    ("last_attempt", "VARCHAR"),
    ("live", "BIGINT"),
    ("seq", "BIGINT"),
    ("fn", "VARCHAR"),
    ("recipe_sig", "VARCHAR"),
    ("run_sig", "VARCHAR"),
    ("using_sig", "VARCHAR"),
    ("results_sig", "VARCHAR"),
    ("ran_at", "TIMESTAMPTZ"),
    ("tokens_in", "BIGINT"),
    ("tokens_out", "BIGINT"),
    ("cost", "DOUBLE"),
    ("model", "VARCHAR"),
    ("settings", "VARCHAR"),
    ("file", "VARCHAR"),
    ("page", "BIGINT"),
    ("_laceleaf_source_sig", "VARCHAR"),
)
# The 19 built-in columns of a runner's status view: `input_unit_ref` shown as `unit_ref`, then `state` through
# `settings`. Deliberately excludes "file" and "page" so a selection tool grouped by `file` or `page` projects
# `_st."file"` / `_st."page"` directly without colliding with `_laceleaf_key_*`.
STATUS_VIEW_COLUMNS: tuple[tuple[str, str], ...] = (("unit_ref", "VARCHAR"), *STATUS_SCHEMA[1:19])
BUILTIN_STATUS_COLS: frozenset[str] = frozenset(c for c, _ in STATUS_VIEW_COLUMNS)
STATUS_TYPES: dict[str, str] = dict(STATUS_SCHEMA[1:]) | {"unit_ref": "VARCHAR"}

KEY_COL_PREFIX: str = "_laceleaf_key_"
REFK_COL_PREFIX: str = "_laceleaf_refk_"

# Callback signature for attached-edition lookup:
#   None             -> ref_name is not an attached alias
#   (ref_sql, False) -> attached relation exists and is online
#   (None, True)     -> attached alias is currently offline (do not mark stale)
#   (None, False)    -> attached alias is online, relation is missing (mark stale)
type AttachedRefResolver = Callable[[str], tuple[str | None, bool] | None]


def key_col(name: str) -> str:
    return f"{KEY_COL_PREFIX}{name}"


def refk_col(name: str) -> str:
    return f"{REFK_COL_PREFIX}{name}"


def strip_key_col(col: str) -> str | None:
    return col[len(KEY_COL_PREFIX):] if col.startswith(KEY_COL_PREFIX) else None


def strip_refk_col(col: str) -> str | None:
    return col[len(REFK_COL_PREFIX):] if col.startswith(REFK_COL_PREFIX) else None


def encode_refk(col_type: str, value: Any) -> str | None:
    """Encode a keyed-reference left value with its DuckDB type for `_status__<layer>` storage."""
    return None if value is None else json.dumps([col_type, str(value)], separators=(",", ":"))


def not_removed_sql(alias: str | None = None) -> str:
    """The condition keeping status rows of units that have not left the selection (stored `state` = removed)."""
    col = f"{alias}.state" if alias else "state"
    return f"{col} IS DISTINCT FROM {lit(UnitState.REMOVED)}"


def unit_state_sql(alias: str, *, stale_sql: str | None = None, has_results: str | None = None) -> str:
    """The public state of the status row `alias`: its stored `state`, shown as out_of_date when the row has
    visible results (`has_results`, by default `<alias>.live IS NOT NULL`) and the caller's `stale_sql` holds.

    The stored state already reads out_of_date for a failed retry over prior results; a waiting retry over prior
    results keeps the prior state."""
    if stale_sql is None:
        return f"{alias}.state"
    guard = has_results if has_results is not None else f"{alias}.live IS NOT NULL"
    return f"CASE WHEN {guard} AND ({stale_sql}) THEN {lit(UnitState.OUT_OF_DATE)} ELSE {alias}.state END"


def stage_published_layer(relations: Mapping[str, RelationDescriptor], name: str) -> str | None:
    """Return the published physical layer for recipe stage view `name`, or None if unrefreshed/not a stage."""
    desc = relations.get(name)
    if desc is None or "stage" not in desc.meta:
        return None
    stage = desc.meta.get("stage")
    if not (isinstance(stage, list) and len(stage) == 2):
        return None
    state = relations.get("_laceleaf_recipes")
    published_map = state.meta.get("published") if state is not None else None
    if not isinstance(published_map, dict):
        return None
    ns_map = published_map.get(str(stage[0]))
    if not isinstance(ns_map, dict):
        return None
    made = ns_map.get(str(stage[1]))
    return str(made) if isinstance(made, str) and made in relations else None


def whole_ref_fingerprint_sql(ref_sql: str) -> str:
    """SQL computing the order-independent MD5 whole-relation fingerprint (uses `sum` to match persisted pins)."""
    return (
        "SELECT md5(count(*)::VARCHAR || ':' "
        "|| coalesce(sum(md5_number_lower(CAST(row(*COLUMNS(*)) AS VARCHAR)))::VARCHAR, '0') || ':' "
        "|| coalesce(sum(md5_number_upper(CAST(row(*COLUMNS(*)) AS VARCHAR)))::VARCHAR, '0')) "
        f"FROM {ref_sql}"
    )


def whole_ref_fingerprint(con: duckdb.DuckDBPyConnection, ref_sql: str) -> str:
    row = con.execute(whole_ref_fingerprint_sql(ref_sql)).fetchone()
    return str(row[0]) if row is not None and row[0] is not None else "empty"


def keyed_ref_fingerprints_sql(ref_sql: str, right_col: str) -> str:
    """SQL returning `(_k, _fp)` per non-null key via `bit_xor` MD5 (matches persisted `using_sig` hashes)."""
    row_expr = "CAST(row(*COLUMNS(*)) AS VARCHAR)"
    return (
        f"SELECT {q(right_col)} AS _k, "
        f"md5(count(*)::VARCHAR || ':' || coalesce(bit_xor(md5_number_lower({row_expr}))::VARCHAR, '0') "
        f"|| ':' || coalesce(bit_xor(md5_number_upper({row_expr}))::VARCHAR, '0')) AS _fp "
        f"FROM {ref_sql} WHERE {q(right_col)} IS NOT NULL GROUP BY {q(right_col)}"
    )


def refk_lookup_sql(
    con: duckdb.DuckDBPyConnection,
    backing_sql: str,
    rkcol: str,
    fps_sql: str,
) -> str:
    """Decode `_laceleaf_refk_<col>` JSON `[type, str(val)]` entries in `backing_sql` and join against `fps_sql`."""
    try:
        type_rows = con.execute(
            f"SELECT DISTINCT json_extract_string({q(rkcol)}, '$[0]') "
            f"FROM {backing_sql} WHERE {q(rkcol)} IS NOT NULL"
        ).fetchall()
        left_types = [str(r[0]) for r in type_rows if r[0]]
    except duckdb.Error:
        left_types = []
    branches = [
        f"SELECT input_unit_ref AS unit_ref, 'NULL' AS _fp "
        f"FROM {backing_sql} WHERE {q(rkcol)} IS NULL"
    ]
    for ltype in left_types:
        val_expr = (
            f"json_extract_string({q(rkcol)}, '$[1]')"
            if ltype.upper() == "VARCHAR"
            else f"TRY_CAST(json_extract_string({q(rkcol)}, '$[1]') AS {ltype})"
        )
        branches.append(
            f"SELECT _u.unit_ref, coalesce(_rf._fp, 'EMPTY') AS _fp "
            f"FROM (SELECT input_unit_ref AS unit_ref, {val_expr} AS _k "
            f"FROM {backing_sql} WHERE json_extract_string({q(rkcol)}, '$[0]') = {lit(ltype)}) _u "
            f"LEFT JOIN ({fps_sql}) _rf ON _rf._k = _u._k"
        )
    return " UNION ALL ".join(branches)


def _iter_input_held_items(inputs: Mapping[Any, Any]) -> Iterator[Any]:
    for entry in inputs.values():
        if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], (list, tuple)):
            yield from entry[1]


def _is_stage_or_keyed_item(item: Any) -> bool:
    return (
        isinstance(item, (list, tuple))
        and len(item) == 4
        and isinstance(item[0], str)
        and item[1] in ("stage", "keyed")
    )


def status_extra_deps(rev: Revision, layer_name: str) -> list[str]:
    """Local relations needed bound before `<layer>_status` checks stage/keyed reference staleness."""
    layer_desc = rev.relations.get(layer_name)
    inputs = layer_desc.meta.get("inputs") if layer_desc is not None else None
    if layer_desc is None or not isinstance(inputs, Mapping):
        return []
    deps: list[str] = []
    seen: set[str] = set()
    need_sources = False
    for item in _iter_input_held_items(inputs):
        if not _is_stage_or_keyed_item(item):
            continue
        if item[0] in rev.relations and item[0] not in seen:
            seen.add(item[0])
            deps.append(item[0])
        if item[1] == "keyed":
            need_sources = True
    raw_sources = layer_desc.meta.get("sources") if (need_sources and not layer_desc.meta.get("selection")) else None
    if isinstance(raw_sources, list):
        for src in raw_sources:
            if isinstance(src, str) and src in rev.relations and src not in seen:
                seen.add(src)
                deps.append(src)
    return deps


def _stage_ref_fingerprint(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    ref_name: str,
    cache: dict[str, str | None],
) -> str | None:
    if ref_name not in cache:
        ref_sql = duckdb_ref(ref_name, rev.relations.get(ref_name))
        try:
            cache[ref_name] = whole_ref_fingerprint(con, ref_sql)
        except duckdb.Error:
            cache[ref_name] = None
    return cache[ref_name]


def _relation_columns(
    con: duckdb.DuckDBPyConnection,
    ref_sql: str,
    cache: dict[str, dict[str, str] | None],
) -> dict[str, str] | None:
    if ref_sql not in cache:
        try:
            cache[ref_sql] = {
                str(r[0]): str(r[1])
                for r in con.execute(f"DESCRIBE SELECT * FROM {ref_sql}").fetchall()
            }
        except duckdb.Error:
            cache[ref_sql] = None
    return cache[ref_sql]


def _edition_pin(rev: Revision, ref_name: str) -> str | None:
    alias, dot, _ = ref_name.partition(".")
    if not dot:
        return None
    reg = _attachments_registry(rev.relations)
    if reg is None:
        return None
    att = reg[1].get(alias)
    if isinstance(att, Mapping) and att.get("edition") is not None:
        return str(att["edition"])
    return None


@dataclass(slots=True)
class _StalenessCtx:
    rev: Revision
    layer_name: str
    con: duckdb.DuckDBPyConnection | None
    resolve_attached: AttachedRefResolver | None
    fp_cache: dict[str, str | None]
    col_cache: dict[str, dict[str, str] | None]
    current_ids: dict[str, str | None]
    is_selection: bool
    source_names: list[str]


def _current_rel_id(rev: Revision, ref_name: str, current_ids: dict[str, str | None]) -> str | None:
    if ref_name not in current_ids:
        if ref_name not in rev.relations:
            current_ids[ref_name] = None
        else:
            try:
                current_ids[ref_name] = _transitive_identity(rev.relations, ref_name)
            except LaceleafError:
                current_ids[ref_name] = None
    return current_ids[ref_name]


def _is_str_at(item: Sequence[Any], indices: tuple[int, ...]) -> bool:
    return all(isinstance(item[i], str) for i in indices)


def _stage_item_stale(sctx: _StalenessCtx, ref_name: str, recorded_published: str, recorded_fp: str) -> bool:
    if stage_published_layer(sctx.rev.relations, ref_name) != recorded_published:
        return True
    return sctx.con is not None and _stage_ref_fingerprint(sctx.con, sctx.rev, ref_name, sctx.fp_cache) != recorded_fp


def _evaluate_held_items(
    sctx: _StalenessCtx,
    held: Sequence[Any],
) -> tuple[bool, list[tuple[str, str, str]]]:
    keyed_refs: list[tuple[str, str, str]] = []
    for item in held:
        if not isinstance(item, (list, tuple)):
            continue
        if len(item) == 2 and _is_str_at(item, (0, 1)):
            if _current_rel_id(sctx.rev, item[0], sctx.current_ids) != item[1]:
                return True, []
        elif len(item) == 3 and item[1] == "edition" and _is_str_at(item, (0, 2)):
            if _edition_pin(sctx.rev, item[0]) != item[2]:
                return True, []
        elif len(item) == 4 and item[1] == "stage" and _is_str_at(item, (0, 2, 3)):
            if _stage_item_stale(sctx, item[0], item[2], item[3]):
                return True, []
        elif len(item) == 4 and item[1] == "keyed" and _is_str_at(item, (0, 2, 3)):
            keyed_refs.append((item[0], item[2], item[3]))
    return False, keyed_refs


def _resolve_keyed_ref_sql(
    sctx: _StalenessCtx,
    ref_name: str,
    right_col: str,
) -> tuple[str | None, bool]:
    """Return `(ref_sql, skip_offline)`. `(None, False)` signals the whole run_sig is stale."""
    assert sctx.con is not None
    attached = sctx.resolve_attached(ref_name) if sctx.resolve_attached is not None else None
    if attached is not None:
        ref_sql, is_offline = attached
        if ref_sql is None:
            return None, is_offline
    elif ref_name in sctx.rev.relations:
        ref_desc = sctx.rev.relations[ref_name]
        if "stage" in ref_desc.meta and stage_published_layer(sctx.rev.relations, ref_name) is None:
            return None, False
        ref_sql = duckdb_ref(ref_name, ref_desc)
    else:
        return None, False
    ref_cols = _relation_columns(sctx.con, ref_sql, sctx.col_cache)
    if ref_cols is None or right_col not in ref_cols:
        return None, False
    return ref_sql, False


def _selection_keyed_term(sctx: _StalenessCtx, left_col: str, fps_sql: str, ref_pos: int) -> str | None:
    assert sctx.con is not None
    if left_col.lower() not in BUILTIN_STATUS_COLS:
        key_expr = f"_st.{q(left_col)}"
        return (
            f"CASE WHEN {key_expr} IS NULL THEN 'NULL' "
            f"ELSE coalesce((SELECT _rf._fp FROM ({fps_sql}) _rf WHERE _rf._k = {key_expr} LIMIT 1), 'EMPTY') "
            f"END IS DISTINCT FROM split_part(_st.using_sig, '|', {ref_pos})"
        )
    backing = f"_status__{sctx.layer_name}"
    backing_desc = sctx.rev.relations.get(backing)
    if backing_desc is None:
        return None
    kcol = key_col(left_col)
    backing_sql = duckdb_ref(backing, backing_desc)
    bcols = _relation_columns(sctx.con, backing_sql, sctx.col_cache)
    if bcols is None or kcol not in bcols:
        return None
    uk_sql = f"SELECT input_unit_ref AS unit_ref, {q(kcol)} AS _k FROM {backing_sql}"
    return (
        f"(SELECT CASE WHEN _uk._k IS NULL THEN 'NULL' ELSE coalesce(_rf._fp, 'EMPTY') END "
        f"FROM ({uk_sql}) _uk LEFT JOIN ({fps_sql}) _rf ON _rf._k = _uk._k "
        f"WHERE _uk.unit_ref = _st.unit_ref LIMIT 1) "
        f"IS DISTINCT FROM split_part(_st.using_sig, '|', {ref_pos})"
    )


def _layer_keyed_term(
    sctx: _StalenessCtx,
    left_col: str,
    fps_sql: str,
    ref_pos: int,
) -> tuple[str | None, bool]:
    """Return `(term_sql, is_whole_stale)`. `(None, False)` skips when no sources are declared."""
    assert sctx.con is not None
    backing = f"_status__{sctx.layer_name}"
    rkcol = refk_col(left_col)
    backing_desc = sctx.rev.relations.get(backing)
    if backing_desc is not None:
        backing_sql = duckdb_ref(backing, backing_desc)
        bcols = _relation_columns(sctx.con, backing_sql, sctx.col_cache)
        if bcols is not None and rkcol in bcols:
            lookup_sql = refk_lookup_sql(sctx.con, backing_sql, rkcol, fps_sql)
            return (
                f"(SELECT _lk._fp FROM ({lookup_sql}) _lk "
                f"WHERE _lk.unit_ref = _st.unit_ref LIMIT 1) "
                f"IS DISTINCT FROM split_part(_st.using_sig, '|', {ref_pos})",
                False,
            )
    matching_sources: list[str] = []
    for h in sctx.source_names:
        if h not in sctx.rev.relations:
            continue
        h_sql = duckdb_ref(h, sctx.rev.relations[h])
        h_cols = _relation_columns(sctx.con, h_sql, sctx.col_cache)
        if h_cols is not None and left_col in h_cols:
            matching_sources.append(h_sql)
    if not matching_sources:
        return None, bool(sctx.source_names)
    keys_sql = " UNION ALL ".join(
        f"SELECT unit_ref, {q(left_col)} AS _k FROM {h_sql}" for h_sql in matching_sources
    )
    return (
        f"(SELECT CASE WHEN _uk._k IS NULL THEN 'NULL' ELSE coalesce(_rf._fp, 'EMPTY') END "
        f"FROM ({keys_sql}) _uk LEFT JOIN ({fps_sql}) _rf ON _rf._k = _uk._k "
        f"WHERE _uk.unit_ref = {owner_ref_sql('_st.unit_ref')} LIMIT 1) "
        f"IS DISTINCT FROM split_part(_st.using_sig, '|', {ref_pos})",
        False,
    )


def _evaluate_keyed_refs(
    sctx: _StalenessCtx,
    keyed_refs: Sequence[tuple[str, str, str]],
    base_offset: int,
) -> tuple[bool, list[str]]:
    keyed_terms: list[str] = []
    for idx, (ref_name, left_col, right_col) in enumerate(keyed_refs):
        ref_pos = base_offset + idx + 1
        ref_sql, skip_offline = _resolve_keyed_ref_sql(sctx, ref_name, right_col)
        if ref_sql is None:
            if skip_offline:
                continue
            return True, []
        fps_sql = keyed_ref_fingerprints_sql(ref_sql, right_col)
        if sctx.is_selection:
            term = _selection_keyed_term(sctx, left_col, fps_sql, ref_pos)
            if term is None:
                return True, []
            keyed_terms.append(term)
        else:
            term, whole_stale = _layer_keyed_term(sctx, left_col, fps_sql, ref_pos)
            if whole_stale:
                return True, []
            if term is not None:
                keyed_terms.append(term)
    return False, keyed_terms


def evaluate_status_staleness(
    rev: Revision,
    layer_name: str,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
    resolve_attached: AttachedRefResolver | None = None,
    stage_fp_cache: dict[str, str | None] | None = None,
    cols_cache: dict[str, dict[str, str] | None] | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    layer_desc = rev.relations.get(layer_name)
    inputs = layer_desc.meta.get("inputs") if layer_desc is not None else None
    if layer_desc is None or not isinstance(inputs, Mapping):
        return [], {}
    raw_sources = layer_desc.meta.get("sources")
    sctx = _StalenessCtx(
        rev=rev,
        layer_name=layer_name,
        con=con,
        resolve_attached=resolve_attached,
        fp_cache=stage_fp_cache if stage_fp_cache is not None else {},
        col_cache=cols_cache if cols_cache is not None else {},
        current_ids={},
        is_selection=bool(layer_desc.meta.get("selection")),
        source_names=[str(s) for s in raw_sources if isinstance(s, str)] if isinstance(raw_sources, list) else [],
    )
    unconditional_stale: list[str] = []
    keyed_cases: dict[str, list[str]] = {}

    for sig, entry in inputs.items():
        if not isinstance(sig, str) or not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        using = entry[0] if isinstance(entry[0], (list, tuple)) else ()
        held = entry[1]
        if not isinstance(held, (list, tuple)):
            continue
        whole_stale, keyed_refs = _evaluate_held_items(sctx, held)
        if whole_stale:
            unconditional_stale.append(sig)
            continue
        if not keyed_refs or con is None:
            continue
        base_offset = (1 if using else 0) if sctx.is_selection else len(using)
        whole_stale, keyed_terms = _evaluate_keyed_refs(sctx, keyed_refs, base_offset)
        if whole_stale:
            unconditional_stale.append(sig)
        elif keyed_terms:
            keyed_cases.setdefault(" OR ".join(keyed_terms), []).append(sig)
    return unconditional_stale, keyed_cases


def status_stale_sql(
    rev: Revision,
    layer_name: str,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
    resolve_attached: AttachedRefResolver | None = None,
    stage_fp_cache: dict[str, str | None] | None = None,
    cols_cache: dict[str, dict[str, str] | None] | None = None,
) -> str | None:
    unconditional_stale, keyed_cases = evaluate_status_staleness(
        rev,
        layer_name,
        con=con,
        resolve_attached=resolve_attached,
        stage_fp_cache=stage_fp_cache,
        cols_cache=cols_cache,
    )
    clauses: list[str] = []
    if unconditional_stale:
        sigs_sql = ", ".join(lit(s) for s in unconditional_stale)
        clauses.append(f"_st.run_sig IN ({sigs_sql})")
    for cond, sigs in keyed_cases.items():
        sigs_sql = ", ".join(lit(s) for s in sigs)
        clauses.append(f"(_st.run_sig IN ({sigs_sql}) AND ({cond}))")
    return " OR ".join(clauses) if clauses else None


def _has_varchar_file_col(desc: RelationDescriptor) -> bool:
    return any(c == "file" and t.upper() == "VARCHAR" for c, t in desc.schema)


def status_live_file_sources_sql(
    rev: Revision,
    layer_name: str,
    status_desc: RelationDescriptor,
    *,
    bound_names: AbstractSet[str] | None = None,
) -> str | None:
    """SQL returning `(unit_ref, file)` from current live sources of `layer_name` that have a `VARCHAR` `file` column."""
    if not status_desc.meta.get("current_projected"):
        return None
    if not _has_varchar_file_col(status_desc):
        return None
    layer_desc = rev.relations.get(layer_name)
    if layer_desc is None or layer_desc.meta.get("selection"):
        return None
    raw_sources = layer_desc.meta.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        return None
    branches: list[str] = []
    seen: set[str] = set()
    for raw in raw_sources:
        if not isinstance(raw, str) or raw in seen:
            continue
        seen.add(raw)
        if bound_names is not None and raw not in bound_names:
            continue
        sdesc = rev.relations.get(raw)
        if sdesc is None:
            continue
        if public_kind(sdesc) is None or (sdesc.policy == "view" and not sdesc.meta.get("has_unit_ref")):
            continue
        if not _has_varchar_file_col(sdesc):
            continue
        branches.append(f'SELECT unit_ref, "file" AS file FROM {duckdb_ref(raw, sdesc)}')
    if not branches:
        return None
    body = branches[0] if len(branches) == 1 else " UNION ALL ".join(branches)
    return f"SELECT unit_ref, MAX(file) AS file FROM ({body}) _u GROUP BY unit_ref"


def wrap_stale_status_sql(view_sql: str, stale_cond: str) -> str:
    """Overlay `out_of_date` onto live rows matching `stale_cond`."""
    return f"SELECT * REPLACE ({unit_state_sql('_st', stale_sql=stale_cond)} AS state) FROM ({view_sql}) _st"


def wrap_status_view_sql(
    view_sql: str,
    *,
    stale_cond: str | None = None,
    live_file_sql: str | None = None,
) -> str:
    """Apply bind-time staleness and live `file` overlays onto a persisted status view query."""
    if stale_cond is None and live_file_sql is None:
        return view_sql
    if live_file_sql is None:
        assert stale_cond is not None
        return wrap_stale_status_sql(view_sql, stale_cond)
    replaces: list[str] = []
    if stale_cond is not None:
        replaces.append(f"{unit_state_sql('_st', stale_sql=stale_cond)} AS state")
    ood_cond = f"_st.last_attempt IS NULL AND _st.state = {lit(UnitState.OUT_OF_DATE)}"
    replaces.append(f"CASE WHEN {ood_cond} THEN _lf.file ELSE _st.file END AS file")
    return (
        f"SELECT _st.* REPLACE ({', '.join(replaces)}) "
        f"FROM ({view_sql}) _st "
        f"LEFT JOIN ({live_file_sql}) _lf "
        f"ON {ood_cond} AND _lf.unit_ref = {owner_ref_sql('_st.unit_ref')}"
    )
