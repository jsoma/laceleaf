"""Plan and run tools over individual units or grouped selections.

Saved runs and previews share input readers, signature checks, dispatch and result
validation. The run context builds tool arguments and holds the session cache.
"""
from __future__ import annotations

import contextlib
import copy
import datetime
import json
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ..core.engine import duckdb_evidence_ref, duckdb_ref
from ..core.spec import ReferenceSpec
from ..errors import LaceleafError
from ..schema import POINT_DUCK_TYPE, arrow_to_duck, check_name, col_arrow_type, has_cite, lit, q
from ..storage.handles import _meta
from ..storage.refs import ENTITY_SQL
from ..storage.status_sql import not_removed_sql
from ..units import Citation, Point, Unit
from . import calls as run_core
from . import scopes
from .accept import AcceptSummary as AcceptSummary
from .accept import accept_changes as accept_changes
from .calls import RunProgress as RunProgress
from .calls import _check_max_cost as _check_max_cost
from .calls import _check_on_progress as _check_on_progress
from .context import (
    PREVIEW_LAYER,
    _build_unit_callbacks,
    _build_units_for_refs,
    _CachedUnit,
    _HeldReferences,
    _populate_selection_sides,
    _register_unsaved_cite,
    _resolve_preview_cites,
    _run_rev,
    _RunContext,
    _snapshot_value,
    _warn_on_tracked_global_mutation,
)
from .context import Preview as Preview
from .context import SessionCache as SessionCache
from .context import Summary as Summary
from .context import TrackedGlobalWarning as TrackedGlobalWarning
from .context import _cache_key as _cache_key
from .context import failure_message as failure_message
from .context import first_failure_line as first_failure_line
from .engine import _Pending
from .journal import Journal
from .plan import (
    TOOL_CHANGED,
    Plan,
    RunOptions,
    RunSpec,
    _code_notices,
    build_spec,
    check_layer,
    check_unsaved_inputs,
    close_spec,
    count_plan,
    describe_grain,
    inputs_sql_for,
    plan_sql,
    select_units,
    status_sql,
    waiting_notice,
)
from .plan import is_selection_layer as derived_selection
from .plan import layer_columns as derived_columns
from .results import ValidatedRecord, ValidatedUnit

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..relation import Relation


def _compatible_saved_layers(spec: RunSpec) -> list[str]:
    """Current saved layers whose schema and grouping can hold `spec.tool`'s outputs."""
    want_cols: list[tuple[str, str, str]] = [
        (n.lower(), t, arrow_to_duck(col_arrow_type(t)).upper()) for n, t in spec.columns
    ]
    out: list[str] = []
    for name, entry in sorted(spec.relations.items()):
        if entry.policy != "derived" or entry.meta.get("unfilled") or entry.meta.get("status_for"):
            continue
        if derived_selection(entry) != spec.selection or (spec.selection and entry.meta.get("group_by") != list(spec.group_by)):
            continue
        have_map = {n.lower(): str(t).upper() for n, t in derived_columns(entry)}
        cite_lower = {c.lower() for c in entry.cite_columns}
        ok = True
        for col_low, raw_t, duck_t in want_cols:
            if col_low not in have_map:
                ok = False
                break
            if raw_t == "cite":
                if col_low not in cite_lower and have_map[col_low] not in ("VARCHAR", "VARCHAR[]"):
                    ok = False
                    break
            elif have_map[col_low] != duck_t:
                ok = False
                break
        if ok:
            out.append(name)
    return out


def _find_saved_per_unit_matches(
    spec: RunSpec,
    candidates: Mapping[str, tuple[str, str]],
) -> dict[str, list[str]]:
    """Map `{layer_name: [matched_unit_refs]}` across compatible current saved layers for `{unit_ref: (using_sig, source_sig)}`."""
    if not candidates:
        return {}
    remaining = dict(candidates)
    matched: dict[str, list[str]] = {}
    for layer in _compatible_saved_layers(spec):
        if not remaining:
            break
        rows = spec.con.execute(
            f"SELECT unit_ref, using_sig, source_sig FROM ({status_sql(spec, layer)}) "
            "WHERE unit_ref IN (SELECT unnest(?::VARCHAR[])) AND live IS NOT NULL AND NOT stale "
            f"AND made_by = {lit(spec.tool.name)} AND fn = {lit(spec.tool.code)} "
            f"AND recipe_sig = {lit(spec.recipe_sig)} AND run_sig = {lit(spec.run_sig)}",
            [list(remaining)],
        ).fetchall()
        # Only a result whose recorded source signature equals this unit's is reused. A row saved before
        # source signatures existed has none to compare, so the preview runs it again.
        layer_hits = [str(u) for u, sig, src in rows if remaining.get(str(u)) == (str(sig), str(src))]
        if layer_hits:
            matched[layer] = layer_hits
            for u in layer_hits:
                remaining.pop(u, None)
    return matched


def _collect_saved_cite_refs(
    saved_records: Sequence[dict[str, Any]],
    spec: RunSpec,
    ev_by_result: Mapping[str, list[str]],
    *,
    uses_default_cite: bool,
    cite_type_cols: set[str],
) -> list[str]:
    cite_refs: list[str] = []
    for rec in saved_records:
        for col_name, _ in spec.columns:
            if col_name in cite_type_cols:
                val = rec.get(col_name)
                if isinstance(val, str):
                    cite_refs.append(val)
        if uses_default_cite:
            ev_refs = ev_by_result.get(str(rec.get("unit_ref") or ""), [])
            cite_refs.extend(ev_refs or rec.get("cite") or ())
    return cite_refs


def _point_col_sets(columns: Sequence[Sequence[str]]) -> tuple[frozenset[str], frozenset[str]]:
    pts: set[str] = set()
    pt_lists: set[str] = set()
    point_list_type = f"{POINT_DUCK_TYPE}[]"
    for col_name, col_type in columns:
        if col_type == "point" or col_type == POINT_DUCK_TYPE:
            pts.add(col_name)
        elif col_type == point_list_type:
            pt_lists.add(col_name)
    return frozenset(pts), frozenset(pt_lists)


def _hydrate_point_scalar(val: Any) -> Any:
    if isinstance(val, Point):
        return val
    if isinstance(val, Mapping) and len(val) == 2 and "lat" in val and "lon" in val:
        try:
            return Point(val["lat"], val["lon"])
        except LaceleafError:
            return val
    return val


def _hydrate_point_value(col_name: str, val: Any, point_cols: frozenset[str], point_list_cols: frozenset[str]) -> Any:
    if val is None:
        return None
    if col_name in point_cols:
        return _hydrate_point_scalar(val)
    if col_name in point_list_cols and isinstance(val, list):
        return [None if item is None else _hydrate_point_scalar(item) for item in val]
    return val


def _project_saved_row(
    rec: Mapping[str, Any],
    spec: RunSpec,
    ev_by_result: Mapping[str, list[str]],
    read_cite: Callable[[str], Any],
    *,
    uses_default_cite: bool,
    cite_type_cols: set[str],
    point_cols: frozenset[str] = frozenset(),
    point_list_cols: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    row_out: dict[str, Any] = {
        col_name: _hydrate_point_value(col_name, rec.get(col_name), point_cols, point_list_cols)
        for col_name, _ in spec.source_keys
    }
    row_out["input_unit_ref"] = rec.get("input_unit_ref")
    for col_name, _ in spec.columns:
        val = rec.get(col_name)
        if col_name in cite_type_cols and isinstance(val, str):
            val = read_cite(val)
        else:
            val = _hydrate_point_value(col_name, val, point_cols, point_list_cols)
        row_out[col_name] = val
    if uses_default_cite:
        refs = ev_by_result.get(str(rec.get("unit_ref") or ""), []) or rec.get("cite") or []
        row_out["cite"] = [read_cite(str(r)) for r in refs] or None
    if rec.get("key") is not None:
        row_out["key"] = rec["key"]
    return row_out


def _load_saved_rows(
    bucket: Bucket,
    spec: RunSpec,
    layer: str,
    reused_refs: Sequence[str] | None,
) -> list[dict[str, Any]]:
    """Load saved current results from `layer` into Preview row dicts without mutating the bucket."""
    if reused_refs is not None and not reused_refs:
        return []
    layer_sql = duckdb_ref(layer)
    if reused_refs is None:
        rel = spec.con.sql(f"SELECT * FROM {layer_sql}")
    else:
        rel = spec.con.sql(
            f"SELECT * FROM {layer_sql} WHERE input_unit_ref IN (SELECT unnest(?::VARCHAR[]))",
            params=[list(reused_refs)],
        )
    saved_records: list[dict[str, Any]] = rel.to_arrow_table().to_pylist()
    if not saved_records:
        return []
    uses_default_cite = has_cite(spec.columns)
    cite_type_cols = {n for n, t in spec.columns if t == "cite"}
    res_refs = [str(r["unit_ref"]) for r in saved_records if r.get("unit_ref") is not None]
    ev_by_result: dict[str, list[str]] = {}
    desc = spec.relations.get(layer)
    if uses_default_cite and res_refs and desc is not None and desc.policy != "view" and desc.cite_columns:
        for r_ref, c_ref in spec.con.execute(
            f"SELECT result_ref, cite FROM {duckdb_evidence_ref(layer, desc)} "
            f"WHERE result_ref IN (SELECT unnest($1::VARCHAR[]))",
            [res_refs],
        ).fetchall():
            if c_ref is not None:
                ev_by_result.setdefault(str(r_ref), []).append(str(c_ref))

    cite_refs = _collect_saved_cite_refs(
        saved_records, spec, ev_by_result, uses_default_cite=uses_default_cite, cite_type_cols=cite_type_cols
    )
    from ..relation import _batch_read_citations_safe, _clone_if_seen

    resolved: dict[str, Citation] = _batch_read_citations_safe(bucket, cite_refs) if cite_refs else {}
    for cite in resolved.values():
        _register_unsaved_cite(bucket, cite)
    seen_refs: set[str] = set()

    def _read_cite(ref: str) -> Any:
        if ref in resolved:
            return _clone_if_seen(resolved[ref], seen_refs)
        try:
            got = bucket.read(ref)
            if isinstance(got, Citation):
                _register_unsaved_cite(bucket, got)
            return got
        except LaceleafError:
            return ref

    point_cols, point_list_cols = _point_col_sets([*spec.source_keys, *spec.columns])
    return [
        _project_saved_row(
            rec,
            spec,
            ev_by_result,
            _read_cite,
            uses_default_cite=uses_default_cite,
            cite_type_cols=cite_type_cols,
            point_cols=point_cols,
            point_list_cols=point_list_cols,
        )
        for rec in saved_records
    ]


def _unsaved_ready_units(bucket: Bucket, spec: RunSpec) -> tuple[int, list[str], dict[str, tuple[str, str]]]:
    """Count waiting units and map each ready unit to `(using_sig, source_sig)`, the signatures reuse must match."""
    unit_rows = spec.con.execute(
        f"SELECT unit_ref, waiting, using_sig, source_sig FROM ({inputs_sql_for(spec)})"
    ).fetchall()
    waiting = sum(1 for _, w, _, _ in unit_rows if w)
    notices = [waiting_notice(waiting, spec)] if waiting else []
    ready = {str(u): (str(sig), str(src)) for u, w, sig, src in unit_rows if not w}
    return waiting, notices, ready


def _rebind_held_source(spec: RunSpec) -> tuple[Any, str | None]:
    """Rebind a held-revision `spec.source` onto `spec.con` via an in-memory scratch table."""
    assert spec.source is not None
    source = spec.source
    rebound_scratch: str | None = None
    if not spec.selection and spec.pin is not None and source.handle is not spec.pin:
        rebound_scratch = f"_laceleaf.rebound_{id(spec)}"
        with contextlib.closing(source.con.cursor()) as src_cur:
            tbl = src_cur.sql(source.sql).to_arrow_table()
        with contextlib.closing(spec.con.cursor()) as dst_cur:
            dst_cur.register("_laceleaf_rebound", tbl)
            try:
                dst_cur.execute(f"CREATE OR REPLACE TABLE {rebound_scratch} AS SELECT * FROM _laceleaf_rebound")
            finally:
                dst_cur.unregister("_laceleaf_rebound")
        rebound_deps = tuple(d for d in source.deps if d in spec.relations) or tuple(spec.homes)
        source = replace(
            source,
            con=spec.con,
            handle=spec.pin,
            scratch=rebound_scratch,
            name=None,
            descriptor=None,
            deps=rebound_deps,
            sql=f"SELECT * FROM {rebound_scratch}",
        )
    return source, rebound_scratch


def _drop_rebound_scratch(spec: RunSpec, rebound_scratch: str | None) -> None:
    if rebound_scratch is not None:
        with contextlib.suppress(Exception), contextlib.closing(spec.con.cursor()) as cur:
            cur.execute(f"DROP TABLE IF EXISTS {rebound_scratch}")


def _reuse_unsaved_units(
    bucket: Bucket,
    spec: RunSpec,
    ready: dict[str, tuple[str, str]],
    pin_token: int,
    rows: list[dict[str, Any]],
) -> list[str]:
    reused_refs: list[str] = []
    remaining: dict[str, tuple[str, str]] = {}
    for u_ref, u_sig in ready.items():
        key = _cache_key(spec, u_ref, *u_sig)
        hit = bucket._session_cache.get(key)
        if hit is not None:
            for cite in hit.cites:
                _register_unsaved_cite(bucket, cite)
            rows.extend(_snapshot_value(hit.display_rows))
            reused_refs.append(u_ref)
            bucket._session_cache.add_pin(pin_token, key)
        else:
            remaining[u_ref] = u_sig
    for layer, layer_refs in _find_saved_per_unit_matches(spec, remaining).items():
        rows.extend(_load_saved_rows(bucket, spec, layer, layer_refs))
        reused_refs.extend(layer_refs)
    return reused_refs


def _order_unsaved_rows(spec: RunSpec, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    if spec.sel_table is not None:
        ordered_refs = [
            str(r[0]) for r in spec.con.execute(f"SELECT unit_ref FROM {spec.sel_table} ORDER BY _laceleaf_ord").fetchall()
        ]
    elif spec.source is not None and spec.source.ordered:
        with contextlib.closing(spec.source.con.cursor()) as src_cur:
            ordered_refs = [str(r[0]) for r in src_cur.execute(f"SELECT unit_ref FROM ({spec.source.sql})").fetchall()]
    else:
        ordered_refs = [
            str(r[0]) for r in spec.con.execute(f"SELECT unit_ref FROM ({spec.sel_sql}) ORDER BY unit_ref").fetchall()
        ]
    order_pos = {ref: idx for idx, ref in enumerate(ordered_refs)}
    rows.sort(key=lambda r: order_pos.get(str(r.get("input_unit_ref")), len(order_pos)))


def _run_ref_sql(spec: RunSpec, refs: Collection[str]) -> str:
    """Source SQL is reused on sibling cursors. Keep the filter with the plan's other scratch tables."""
    if not refs:
        return "NULL"
    name = f"_laceleaf.run_refs_{id(spec)}"
    spec.con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT unnest(?::VARCHAR[]) AS ref", [list(refs)])
    if name not in spec.ref_key_tables:
        spec.ref_key_tables.append(name)
    return f"SELECT ref FROM {name}"


def _build_preview_source(spec: RunSpec, source: Any, run_refs: Collection[str]) -> Any:
    """Filter `source` to uncached `run_refs` while preserving explicit selection order."""
    run_refs_sql = _run_ref_sql(spec, run_refs)
    where_run = f"unit_ref IN ({run_refs_sql})" if run_refs else "false"
    if spec.selection:
        assert spec.sel_table is not None and spec.pin is not None
        return replace(
            source,
            con=spec.con,
            handle=spec.pin,
            scratch=None,
            name=None,
            descriptor=None,
            deps=tuple(spec.homes) or source.deps,
            ordered=True,
            keys=(),
            sql=f"SELECT * FROM {spec.sel_table} WHERE {where_run} ORDER BY _laceleaf_ord",
        )
    if spec.sel_table is not None:
        sql = (
            f"SELECT s.* EXCLUDE (_laceleaf_sel_ord) FROM ("
            f"SELECT _src.*, _o._laceleaf_ord AS _laceleaf_sel_ord "
            f"FROM ({source.sql}) _src "
            f"JOIN {spec.sel_table} _o ON CAST(_src.unit_ref AS VARCHAR) = _o.unit_ref "
            f"WHERE _o.unit_ref IN ({run_refs_sql}) "
            f"QUALIFY row_number() OVER (PARTITION BY _o.unit_ref ORDER BY _o._laceleaf_ord) = 1"
            f") s ORDER BY s._laceleaf_sel_ord"
        )
        return replace(source, ordered=True, sql=sql)
    if source.ordered:
        sql = (
            f"SELECT s.* EXCLUDE (_laceleaf_sel_ord) FROM ("
            f"SELECT _src.*, row_number() OVER () AS _laceleaf_sel_ord FROM ({source.sql}) _src"
            f") s WHERE s.unit_ref IN ({run_refs_sql}) "
            f"QUALIFY row_number() OVER (PARTITION BY s.unit_ref ORDER BY s._laceleaf_sel_ord) = 1 "
            f"ORDER BY s._laceleaf_sel_ord"
        )
        return replace(source, ordered=True, sql=sql)
    return replace(source, sql=f"SELECT * FROM ({source.sql}) WHERE {where_run}")


@dataclass(frozen=True, slots=True)
class _PreviewProjection:
    bucket: Bucket
    spec: RunSpec
    cite_col_set: frozenset[str]
    doc_col_set: frozenset[str]
    point_cols: frozenset[str]
    point_list_cols: frozenset[str]
    uses_default_cite: bool
    seen_cites: set[str]


@dataclass(slots=True)
class _PreviewExec:
    bucket: Bucket
    spec: RunSpec
    ready: dict[str, tuple[str, str]]
    run_using_sigs: dict[str, str]
    rows: list[dict[str, Any]]
    pin_token: int
    waiting: int
    reused_count: int
    started_at: float
    on_progress: Callable[[RunProgress], Any] | None
    max_cost: float | None


def _resolve_preview_cite_val(
    bucket: Bucket,
    val: Any,
    col: str,
    unit_cites: list[Citation],
    seen_cites: set[str],
) -> tuple[Any, Any]:
    from ..relation import _clone_if_seen

    if val is None:
        return None, None
    if isinstance(val, Citation):
        unit_cites.append(val)
        return _clone_if_seen(val, seen_cites), val
    if isinstance(val, str):
        try:
            resolved = bucket.core.read(val)
        except LaceleafError:
            raise LaceleafError("citation_mismatch", f"column {col!r} has unknown citation ref {val!r}") from None
        unit_cites.append(resolved)
        return _clone_if_seen(resolved, seen_cites), resolved
    if isinstance(val, list):
        disp_list: list[Any] = []
        raw_list: list[Any] = []
        for item in val:
            d_item, r_item = _resolve_preview_cite_val(bucket, item, col, unit_cites, seen_cites)
            disp_list.append(d_item)
            raw_list.append(r_item)
        return disp_list, raw_list
    raise LaceleafError("citation_mismatch", f"citation column {col!r} expects a Citation, got {type(val).__name__}")


def _preview_doc_column(doc_info: Any, unit_cites: list[Citation]) -> tuple[Any, Any]:
    if doc_info is None:
        return None, None
    orig_doc, checked, doc_cite = doc_info
    if doc_cite is not None:
        unit_cites.append(doc_cite)
    if orig_doc.made == "new":
        copied = copy.copy(orig_doc)
        copied.data = checked.data
        return checked.name, _snapshot_value(copied)
    return checked.name, _snapshot_value(orig_doc)


def _project_preview_record(
    proj: _PreviewProjection,
    vrec: ValidatedRecord,
    carried: Mapping[str, Any],
    ref: str,
    unit_cites: list[Citation],
) -> tuple[dict[str, Any], dict[str, Any]]:
    disp_row: dict[str, Any] = {
        **{k: _hydrate_point_value(k, v, proj.point_cols, proj.point_list_cols) for k, v in carried.items()},
        "input_unit_ref": ref,
    }
    raw_row: dict[str, Any] = {}
    for col_name, _ in proj.spec.columns:
        if col_name in proj.cite_col_set:
            d_val, r_val = _resolve_preview_cite_val(
                proj.bucket, vrec.values.get(col_name), col_name, unit_cites, proj.seen_cites
            )
            disp_row[col_name], raw_row[col_name] = d_val, r_val
        elif col_name in proj.doc_col_set:
            d_val, r_val = _preview_doc_column(vrec.docs.get(col_name), unit_cites)
            disp_row[col_name], raw_row[col_name] = d_val, r_val
        else:
            val = vrec.values.get(col_name)
            disp_row[col_name] = _hydrate_point_value(col_name, _snapshot_value(val), proj.point_cols, proj.point_list_cols)
            raw_row[col_name] = _snapshot_value(val)
    if proj.uses_default_cite:
        if vrec.has_cite:
            d_cite, r_cite = _resolve_preview_cite_val(
                proj.bucket, vrec.values.get("cite"), "cite", unit_cites, proj.seen_cites
            )
            disp_row["cite"], raw_row["cite"] = d_cite, r_cite
        else:
            disp_row["cite"] = None
    if vrec.key_val is not None:
        disp_row["key"] = vrec.key_val
        raw_row["key"] = vrec.key_val
    return disp_row, raw_row


def _format_preview_failure(spec: RunSpec, pending_unit: _Pending, err: Exception) -> str:
    err_text = f"LaceleafError({err.code}): {err.message}" if isinstance(err, LaceleafError) else f"{type(err).__name__}: {err}"
    if spec.selection and spec.group_by:
        key_dict = {k: pending_unit.row.get(k) for k in spec.group_by}
        return f"{json.dumps(key_dict, default=str, ensure_ascii=False)}: {err_text}"
    return err_text


def _register_preview_row_cites(bucket: Bucket, rows: Sequence[Mapping[str, Any]]) -> None:
    for row in rows:
        for value in row.values():
            for c in (value if isinstance(value, list) else (value,)):
                if isinstance(c, Citation):
                    _register_unsaved_cite(bucket, c)


def _execute_unsaved_units(state: _PreviewExec) -> Summary:
    bucket, spec = state.bucket, state.spec
    point_cols, point_list_cols = _point_col_sets([*spec.source_keys, *spec.columns])
    proj = _PreviewProjection(
        bucket=bucket,
        spec=spec,
        cite_col_set=frozenset(n for n, t in spec.columns if t == "cite"),
        doc_col_set=frozenset(n for n, t in spec.columns if t == "doc"),
        point_cols=point_cols,
        point_list_cols=point_list_cols,
        uses_default_cite=has_cite(spec.columns),
        seen_cites=set(),
    )

    def on_accept(pending_unit: _Pending, validated: ValidatedUnit) -> None:
        display_rows: list[dict[str, Any]] = []
        raw_rows: list[dict[str, Any]] = []
        unit_cites: list[Citation] = []
        carried = _snapshot_value(pending_unit.carried)
        for vrec in validated.records:
            disp_row, raw_row = _project_preview_record(proj, vrec, carried, pending_unit.ref, unit_cites)
            display_rows.append(disp_row)
            raw_rows.append(raw_row)
        # Register unsaved citations only after every row and column of this unit has passed validation.
        for c in unit_cites:
            _register_unsaved_cite(bucket, c)
        state.rows.extend(display_rows)
        bucket._session_cache.put(
            _cache_key(spec, pending_unit.ref, pending_unit.using_sig, state.ready[pending_unit.ref][1]),
            _CachedUnit(
                cites=unit_cites,
                display_rows=_snapshot_value(display_rows),
                ran_at=datetime.datetime.now(datetime.UTC),
                usage=pending_unit.usage,
                raw_rows=_snapshot_value(raw_rows),
            ),
            pin_token=state.pin_token,
        )

    def on_fail(pending_unit: _Pending, err: Exception) -> str:
        return _format_preview_failure(spec, pending_unit, err)

    ctx = _RunContext(bucket, spec)
    rebound_scratch: str | None = None
    try:
        source, rebound_scratch = _rebind_held_source(spec)
        source = _build_preview_source(spec, source, state.run_using_sigs)
        side_inputs, invoke, invoke_batch = _build_unit_callbacks(spec, ctx, source, state.run_using_sigs)
        with _warn_on_tracked_global_mutation(spec.tool):
            return run_core.run_preview(
                bucket.core,
                spec.tool,
                over=source,
                reference=side_inputs,
                carry_columns=spec.source_keys,
                options=spec.options,
                using_sigs=state.run_using_sigs,
                invoke=invoke,
                invoke_batch=invoke_batch,
                is_selection_target=spec.selection,
                source_discriminator=spec.source_discriminator,
                on_accept=on_accept,
                on_fail=on_fail,
                on_progress=state.on_progress,
                max_cost=state.max_cost,
                _total_units=len(state.run_using_sigs),
                _reused_units=state.reused_count,
                _waiting_units=state.waiting,
                _started_at=state.started_at,
            )
    finally:
        _drop_rebound_scratch(spec, rebound_scratch)
        ctx.close()


def run_unsaved(
    bucket: Bucket,
    fn: Callable[..., Any],
    options: RunOptions,
    *,
    reuse: bool | None = None,
    on_progress: Callable[[RunProgress], Any] | None = None,
    max_cost: float | None = None,
) -> Preview:
    """Run `fn` in memory over the full selection (no row cap) without writing a named layer."""
    _check_on_progress(on_progress)
    _check_max_cost(max_cost)
    started_at = monotonic()
    if reuse is not None:
        options = replace(options, reuse=reuse)
    spec = build_spec(bucket, fn, options)
    try:
        select_units(spec)
        check_unsaved_inputs(spec)
        col_pairs = [(n, t) for n, t in spec.columns]
        waiting, notices, ready = _unsaved_ready_units(bucket, spec)
        rows: list[dict[str, Any]] = []
        pin_token = bucket._session_cache.begin_pin()
        pin_bound = False
        try:
            reused_refs = _reuse_unsaved_units(bucket, spec, ready, pin_token, rows) if (spec.reuse and ready) else []
            reused_set = set(reused_refs)
            run_using_sigs = {u: sig for u, (sig, _) in ready.items() if u not in reused_set}

            preview = Summary(PREVIEW_LAYER)
            if run_using_sigs:
                preview = _execute_unsaved_units(
                    _PreviewExec(
                        bucket=bucket,
                        spec=spec,
                        ready=ready,
                        run_using_sigs=run_using_sigs,
                        rows=rows,
                        pin_token=pin_token,
                        waiting=waiting,
                        reused_count=len(reused_refs),
                        started_at=started_at,
                        on_progress=on_progress,
                        max_cost=max_cost,
                    )
                )
            elif on_progress is not None:
                run_core._ProgressTracker(
                    on_progress,
                    layer=None,
                    total=0,
                    reused=len(reused_refs),
                    started_at=started_at,
                    notices=notices,
                ).emit(waiting=waiting, committed=False)

            _order_unsaved_rows(spec, rows)
            _register_preview_row_cites(bucket, rows)
            rev = _run_rev(spec)
            reader = _resolve_preview_cites(bucket.core, rev, rows) if rev is not None else None
            result = Preview(
                rows,
                col_pairs,
                failures=preview.failures,
                failed_count=preview.failed,
                stop_reason=preview.stop_reason,
                processed=preview.processed,
                reused=len(reused_refs),
                waiting=waiting,
                notices=notices + preview.notices,
                with_results=preview.with_results,
                nothing_found=preview.nothing_found,
                usage=preview.usage,
                cost=preview.cost,
                cost_limit_reached=preview.cost_limit_reached,
                _reader=reader,
            )
            bucket._session_cache.bind_pin(pin_token, result)
            pin_bound = True
            return result
        finally:
            if not pin_bound:
                bucket._session_cache.release_pin(pin_token)
    finally:
        close_spec(spec)


def _plan_unsaved(bucket: Bucket, spec: RunSpec) -> Plan:
    check_unsaved_inputs(spec)
    waiting, notices, ready = _unsaved_ready_units(bucket, spec)
    session_hits = 0
    saved_hits = 0
    if spec.reuse:
        remaining: dict[str, tuple[str, str]] = {}
        for u_ref, u_sig in ready.items():
            if _cache_key(spec, u_ref, *u_sig) in bucket._session_cache:
                session_hits += 1
            else:
                remaining[u_ref] = u_sig
        saved_hits = sum(len(v) for v in _find_saved_per_unit_matches(spec, remaining).values())
    total_reused = session_hits + saved_hits
    to_run = len(ready) - total_reused
    grain = describe_grain(spec, waiting=waiting)
    return Plan(
        None,
        to_run=to_run,
        reused=total_reused,
        waiting=waiting,
        notices=notices,
        grain=grain,
        reused_from_preview=session_hits,
        paid=spec.tool.paid,
        batch=spec.options.batch,
    )


def _hold(unit: Unit) -> list[Any]:
    return []


def row_unit(
    bucket: Bucket,
    over: Relation,
    reference: ReferenceSpec = (),
    *,
    project: str | None = None,
) -> Unit | None:
    """The first unit of `over` on `Core` at `over`'s held revision, with `reference=` materialized in key order."""
    held_handle = _meta(over).rev_handle
    spec = build_spec(
        bucket,
        _hold,
        RunOptions(over=over, columns={}, reference=reference, reuse=False, project=project),
        rev=held_handle.rev if held_handle is not None else None,
    )
    try:
        select_units(spec)
        orig_refs = list(spec.reference_names)
        check_unsaved_inputs(spec)
        for orig, phys in zip(orig_refs, spec.reference_names, strict=True):
            if orig != phys:
                spec.signed_names.setdefault(phys, orig)
        row = spec.con.execute(f"SELECT unit_ref FROM ({spec.sel_sql}) LIMIT 1").fetchone()
        if row is None or row[0] is None:
            return None
        ref = str(row[0])
        sel_row: dict[str, Any] = {}
        if spec.source is not None:
            with contextlib.closing(spec.source.con.cursor()) as src_cur:
                sel_tbl = src_cur.sql(f"SELECT * FROM ({spec.source.sql}) s WHERE s.unit_ref = {lit(ref)} LIMIT 1").to_arrow_table()
            if sel_tbl.num_rows:
                from ..core.engine import arrow_to_row_list

                sel_row = arrow_to_row_list(sel_tbl)[0]

        ctx = _RunContext(bucket, spec)
        try:
            if sel_row:
                ctx.bind([{**sel_row, "unit_ref": ref}])
            units = _build_units_for_refs(bucket, spec, ctx._cursor(), ctx, [(ref, "")])
            if not units:
                return None
            unit = units[0]
            held_rows = {
                ctx._shown.get(phys, phys): ctx.reference_rows(unit, ctx._shown.get(phys, phys), key_order=True)
                for phys in ctx.reference_layers
            }
            unit._run = _HeldReferences(bucket, held_rows)
            return unit
        finally:
            ctx.close()
    finally:
        close_spec(spec)


def plan(bucket: Bucket, fn: Callable[..., Any], options: RunOptions) -> Plan:
    """Plan a run without mutating the bucket or allocating write/worker state."""
    spec = build_spec(bucket, fn, options)
    try:
        select_units(spec)
        if spec.into is None:
            return _plan_unsaved(bucket, spec)
        check_layer(spec)
        need_session = spec.reuse and bool(bucket._session_cache)
        need_run_refs = spec.scope is not None
        counts = count_plan(spec, include_run_items=need_session or need_run_refs)
        session_hits = (
            sum(
                _cache_key(spec, u_ref, u_sig, s_sig) in bucket._session_cache
                for u_ref, u_sig, s_sig in counts["run_items"]
            )
            if need_session
            else 0
        )
        run_refs = frozenset(u_ref for u_ref, _, _ in counts["run_items"]) if need_run_refs else frozenset()
        grain = describe_grain(spec, waiting=counts["wait"])
        return Plan(
            spec.into,
            run_refs=run_refs,
            rerun_by_ref=counts["rerun_by_ref"],
            notices=Journal(bucket.path, spec.into).plan_notices(spec.into) + counts["notices"],
            to_remove=scopes.removed(spec),
            to_run=counts["run"] - session_hits,
            rerun=counts["rerun"],
            reused=counts["reuse"] + session_hits,
            waiting=counts["wait"],
            grain=grain,
            reused_from_preview=session_hits,
            paid=spec.tool.paid,
            batch=spec.options.batch,
        )
    finally:
        close_spec(spec)


@dataclass(slots=True)
class _SavedPlan:
    planned_count: int
    using_sigs: dict[str, str]
    source_sigs: dict[str, str]
    rerun_reasons: dict[str, str]
    waiting_units: list[str]
    waiting_message: str | None
    reused_count: int
    plan_notices: list[str]


def _classify_saved_plan(spec: RunSpec) -> _SavedPlan:
    # The planner is the single source of truth for saved-run reuse, waiting, and rerun reasons:
    # one query classifies every unit or selection group before handing only `action = 'run'` units to run_core.
    planned = spec.con.execute(
        f"SELECT unit_ref, action, using_sig, source_sig, rerun, "
        f"CASE WHEN rerun = {lit(TOOL_CHANGED)} AND prior.made_by = {lit(spec.tool.name)} THEN prior.fn END "
        f"FROM ({plan_sql(spec)})"
    ).fetchall()
    using_sigs: dict[str, str] = {}
    source_sigs: dict[str, str] = {}
    rerun_reasons: dict[str, str] = {}   # the planner's reason per unit it runs, counted as each call settles
    waiting_units: list[str] = []
    reused_count = 0
    edited_fns: dict[str, int] = {}
    for u, action, u_sig, s_sig, why, prior_fn in planned:
        if action == "run":
            ref = str(u)
            using_sigs[ref] = str(u_sig)
            source_sigs[ref] = str(s_sig)
            if why is not None:
                rerun_reasons[ref] = str(why)
            if prior_fn is not None:
                edited_fns[str(prior_fn)] = edited_fns.get(str(prior_fn), 0) + 1
        elif action == "reuse":
            reused_count += 1
        elif action == "wait":
            waiting_units.append(str(u))
    plan_notices: list[str] = []
    waiting_message: str | None = None
    if waiting_units:
        plan_notices.append(waiting_notice(len(waiting_units), spec))
        if spec.using:
            waiting_message = "waiting for " + ", ".join(spec.signed_names.get(u, u) for u in spec.using)
    plan_notices += _code_notices(spec, edited_fns)
    return _SavedPlan(
        planned_count=len(planned),
        using_sigs=using_sigs,
        source_sigs=source_sigs,
        rerun_reasons=rerun_reasons,
        waiting_units=waiting_units,
        waiting_message=waiting_message,
        reused_count=reused_count,
        plan_notices=plan_notices,
    )


def _selection_saved_source(
    spec: RunSpec,
    source: Any,
    where_run: str,
    waiting_units: list[str],
) -> tuple[Any, list[str], dict[str, dict[str, Any]] | None]:
    # The groups, with their keys, live on the plan's connection, also when over= is a Relation
    # held at its own revision.
    assert spec.sel_table is not None and spec.pin is not None
    source = replace(
        source,
        con=spec.con,
        handle=spec.pin,
        scratch=None,
        name=None,
        descriptor=None,
        deps=tuple(spec.homes) or source.deps,
        ordered=True,
        keys=(),
        sql=f"SELECT * FROM {spec.sel_table} WHERE {where_run} ORDER BY _laceleaf_ord",
    )
    removed_refs = [
        str(u) for u, in spec.con.execute(f"SELECT unit_ref FROM ({scopes.removed_sql(spec)})").fetchall()
    ]
    waiting_group_keys: dict[str, dict[str, Any]] | None = None
    if waiting_units and spec.group_by:
        key_cols_sql = ", ".join(q(c) for c in spec.group_by)
        waiting_group_keys = {
            str(row_vals[0]): dict(zip(spec.group_by, row_vals[1:], strict=True))
            for row_vals in spec.con.execute(
                f"SELECT unit_ref, {key_cols_sql} FROM {spec.sel_table} WHERE unit_ref IN (SELECT unnest(?::VARCHAR[]))",
                [waiting_units],
            ).fetchall()
        }
    return source, removed_refs, waiting_group_keys


def _non_selection_removed_refs(
    spec: RunSpec,
    source: Any,
    old: Any,
    meta: Mapping[str, Any],
) -> tuple[Any, list[str]]:
    if spec.scope is None or old is None:
        return source, []
    backing = f"_status__{spec.into}"
    if backing not in spec.relations:
        return source, []
    rem_sql = scopes.removed_sql(spec)
    removed_refs = [
        str(u)
        for u, in spec.con.execute(
            f"SELECT DISTINCT input_unit_ref FROM {duckdb_ref(backing, spec.relations[backing])} "
            f"WHERE {not_removed_sql()} "
            f"AND {ENTITY_SQL.format('input_unit_ref')} IN (SELECT e FROM ({rem_sql}))"
        ).fetchall()
    ]
    if removed_refs:
        base_deps = tuple(
            dict.fromkeys(
                d for d in (*source.deps, *spec.homes, *(meta.get("sources") or ()))
                if d in spec.relations
            )
        )
        if base_deps:
            source = replace(source, name=None, descriptor=None, deps=base_deps)
    return source, removed_refs


def _prepare_saved_source(
    spec: RunSpec,
    source: Any,
    old: Any,
    meta: Mapping[str, Any],
    saved_plan: _SavedPlan,
) -> tuple[Any, list[str], dict[str, dict[str, Any]] | None]:
    if spec.selection or len(saved_plan.using_sigs) < saved_plan.planned_count:
        where_run = f"unit_ref IN ({_run_ref_sql(spec, saved_plan.using_sigs)})"
        if spec.selection:
            return _selection_saved_source(spec, source, where_run, saved_plan.waiting_units)
        source = replace(source, sql=f"SELECT * FROM ({source.sql}) WHERE {where_run}")
    source, removed_refs = _non_selection_removed_refs(spec, source, old, meta)
    return source, removed_refs, None


def _saved_meta_extra(
    spec: RunSpec,
    meta: Mapping[str, Any],
    scope_delta: scopes.ScopeDelta | None,
) -> dict[str, Any]:
    meta_extra: dict[str, Any] = {
        **({"selection": True, "group_by": list(spec.group_by)} if spec.selection else {}),
        "sources": list(dict.fromkeys([*meta.get("sources", []), *spec.homes])),
        "code_parts": {spec.tool.code: spec.tool.code_parts, **(meta.get("code_parts") or {})},
        "inputs": {**meta.get("inputs", {}), spec.run_sig: [spec.using, spec.held]},
    }
    if scope_delta is not None and scope_delta.meta_scopes is not None:
        meta_extra["scopes"] = scope_delta.meta_scopes
    if spec.tool.bindings is not None:
        meta_extra["bindings"] = spec.tool.bindings if spec.tool.bindings else None
    return meta_extra


def _count_saved_session_hits(
    spec: RunSpec,
    using_sigs: Mapping[str, str],
    source_sigs: Mapping[str, str],
    *,
    enabled: bool,
) -> int:
    if not (enabled and spec.reuse and using_sigs):
        return 0
    return sum(
        _cache_key(spec, u_ref, u_sig, source_sigs.get(u_ref, "")) in spec.bucket._session_cache
        for u_ref, u_sig in using_sigs.items()
    )


def _run_saved_rows(
    spec: RunSpec,
    *,
    on_progress: Callable[[RunProgress], Any] | None = None,
    max_cost: float | None = None,
    started_at: float | None = None,
) -> Summary:
    """Execute a saved tool with units built at the selection revision."""
    assert spec.source is not None and spec.into is not None

    ctx = _RunContext(spec.bucket, spec)
    rebound_scratch: str | None = None
    try:
        old = spec.layer(spec.into)
        meta = old.meta if old is not None else {}
        source, rebound_scratch = _rebind_held_source(spec)
        if source.scratch and not source.deps:
            # Arrow-backed selections have no SQL dependencies. Pin the relations
            # whose live units the planner verified before publishing their results.
            source = replace(source, deps=tuple(spec.homes))
        saved_plan = _classify_saved_plan(spec)
        source_sigs = saved_plan.source_sigs

        def session_hit(ref: str, using_sig: str, sides: dict[str, list[dict[str, Any]]]) -> tuple[Any, Any, Any] | None:
            """A preview run's result for this unit under the same tool, code and inputs: saved without a new call."""
            if not spec.reuse:   # reuse=False calls the tool for every unit
                return None
            hit = spec.bucket._session_cache.get(_cache_key(spec, ref, using_sig, source_sigs.get(ref, "")))
            if hit is None:
                return None
            if spec.selection:
                # Building a group adds its members and their `using` rows to its side rows, which are what its
                # results may cite. A group saved from a preview is not called, so it is populated here for them.
                _populate_selection_sides(spec, ctx, ref, sides)
            return _snapshot_value(hit.raw_rows), hit.usage, hit.ran_at

        group_key_columns = [(c, t) for c, t in spec.group_keys_types] if spec.selection and spec.group_by else None
        source, removed_refs, waiting_group_keys = _prepare_saved_source(spec, source, old, meta, saved_plan)
        scope_delta = scopes.prepare_layer_update(spec, old)
        meta_extra = _saved_meta_extra(spec, meta, scope_delta)
        side_inputs, invoke, invoke_batch = _build_unit_callbacks(spec, ctx, source, saved_plan.using_sigs)
        session_hits = _count_saved_session_hits(
            spec, saved_plan.using_sigs, source_sigs, enabled=(on_progress is not None)
        )
        with _warn_on_tracked_global_mutation(spec.tool):
            result = run_core.run(
                spec.bucket.core, spec.tool, over=source, into=spec.into, reference=side_inputs,
                carry_columns=spec.source_keys if spec.selection else spec.source_keys or spec.source.keys,
                options=spec.options, recipe_sig=spec.recipe_sig, run_sig=spec.run_sig,
                using_sigs=saved_plan.using_sigs,
                source_sigs=source_sigs,
                rerun_reasons=saved_plan.rerun_reasons,
                session_hit=session_hit,
                meta_extra=meta_extra,
                invoke=invoke,
                invoke_batch=invoke_batch,
                waiting_units=saved_plan.waiting_units or None,
                waiting_message=saved_plan.waiting_message,
                removed_refs=removed_refs or None,
                group_key_columns=group_key_columns,
                waiting_group_keys=waiting_group_keys,
                group_current_sql=(spec.group_current_sql if spec.selection else None),
                using_layers=(tuple(spec.using) if not spec.selection else None),
                source_discriminator=spec.source_discriminator,
                on_progress=on_progress,
                max_cost=max_cost,
                scope_delta=scope_delta,
                _total_units=len(saved_plan.using_sigs) - session_hits,
                _reused_units=saved_plan.reused_count + session_hits,
                _started_at=started_at,
                _worker_lock_held=True,
            )
        removed_count = (
            len({r.rpartition(".")[0] for r in removed_refs})
            if not spec.selection and removed_refs and result.removed == len(removed_refs)
            else result.removed
        )
        result.reused = saved_plan.reused_count + result.reused_from_preview
        result.waiting = len(saved_plan.waiting_units)
        result.removed = removed_count
        result.notices += saved_plan.plan_notices
        return result
    finally:
        _drop_rebound_scratch(spec, rebound_scratch)
        ctx.close()


def _plan_and_run_locked(
    bucket: Bucket,
    fn: Callable[..., Any],
    options: RunOptions,
    *,
    on_progress: Callable[[RunProgress], Any] | None,
    max_cost: float | None,
    started_at: float,
) -> Summary:
    spec = build_spec(bucket, fn, options)
    assert spec.into is not None
    try:
        select_units(spec)
        check_layer(spec)
        return _run_saved_rows(spec, on_progress=on_progress, max_cost=max_cost, started_at=started_at)
    finally:
        close_spec(spec)


def _probe_priority_plan(
    bucket: Bucket,
    fn: Callable[..., Any],
    options: RunOptions,
) -> tuple[int, list[str], int, int, bool, bool, list[str]]:
    """Plan at current head without holding the pin after returning, for foreground `priority=True` polling."""
    spec = build_spec(bucket, fn, options)
    assert spec.into is not None
    try:
        select_units(spec)
        check_layer(spec)
        rev_num = spec.pin.revision if spec.pin is not None else -1
        old = spec.layer(spec.into)
        layer_exists = old is not None
        if spec.sel_table is not None:
            plan_query = (
                f"SELECT p.unit_ref, p.action, "
                f"CASE WHEN p.rerun = {lit(TOOL_CHANGED)} AND p.prior.made_by = {lit(spec.tool.name)} THEN p.prior.fn END "
                f"FROM ({plan_sql(spec)}) p "
                f"LEFT JOIN {spec.sel_table} _o ON _o.unit_ref = p.unit_ref "
                f"ORDER BY _o._laceleaf_ord, p.unit_ref"
            )
        else:
            plan_query = (
                f"SELECT unit_ref, action, "
                f"CASE WHEN rerun = {lit(TOOL_CHANGED)} AND prior.made_by = {lit(spec.tool.name)} THEN prior.fn END "
                f"FROM ({plan_sql(spec)}) ORDER BY unit_ref"
            )
        planned = spec.con.execute(plan_query).fetchall()
        to_run_refs: list[str] = []
        reused_count = 0
        waiting_count = 0
        edited_fns: dict[str, int] = {}
        for u, action, prior_fn in planned:
            if action == "run":
                to_run_refs.append(str(u))
                if prior_fn is not None:
                    edited_fns[str(prior_fn)] = edited_fns.get(str(prior_fn), 0) + 1
            elif action == "reuse":
                reused_count += 1
            elif action == "wait":
                waiting_count += 1
        plan_notices: list[str] = []
        if waiting_count:
            plan_notices.append(waiting_notice(waiting_count, spec))
        plan_notices += _code_notices(spec, edited_fns)
        has_removed = bool(scopes.removed(spec)) if (layer_exists and (spec.selection or spec.scope is not None)) else False
        return rev_num, to_run_refs, reused_count, waiting_count, has_removed, layer_exists, plan_notices
    finally:
        close_spec(spec)


def _priority_settled_summary(
    into: str,
    reused_count: int,
    waiting_count: int,
    notices: list[str],
    *,
    on_progress: Callable[[RunProgress], Any] | None,
    started_at: float,
) -> Summary:
    if on_progress is not None:
        run_core._ProgressTracker(
            on_progress,
            layer=into,
            total=0,
            reused=reused_count,
            started_at=started_at,
            notices=notices,
        ).emit(waiting=waiting_count, committed=True)
    return Summary(into, reused=reused_count, waiting=waiting_count, notices=notices)


def _try_acquire_layer_lock_now(bucket: Bucket, into: str) -> contextlib.AbstractContextManager[None] | None:
    lock_cm = bucket.catalog.worker_lock(timeout=0.0, layer=into)
    try:
        lock_cm.__enter__()
    except LaceleafError as err:
        if err.code == "bucket_busy":
            return None
        raise
    return lock_cm


def _is_priority_settled(
    to_run_refs: Sequence[str],
    layer_exists: bool,
    has_removed: bool,
    waiting_count: int,
) -> bool:
    return not to_run_refs and layer_exists and not has_removed and waiting_count == 0


def _enqueue_new_priority_refs(
    bucket: Bucket,
    into: str,
    req_id: str,
    to_run_refs: Sequence[str],
    requested_refs: list[str],
    requested_set: set[str],
) -> None:
    new_refs = [r for r in to_run_refs if r not in requested_set]
    if new_refs:
        requested_refs.extend(new_refs)
        requested_set.update(new_refs)
        bucket.catalog.prioritize_units(into, new_refs, request_id=req_id)


def _sleep_priority_poll(bucket: Bucket, deadline: float | None, into: str) -> None:
    if deadline is None:
        time.sleep(0.02)
        return
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise LaceleafError("bucket_busy", bucket.catalog.busy_message(layer=into))
    time.sleep(min(0.02, remaining))


def _run_priority_waiting(
    bucket: Bucket,
    fn: Callable[..., Any],
    options: RunOptions,
    *,
    into: str,
    on_progress: Callable[[RunProgress], Any] | None,
    max_cost: float | None,
    started_at: float,
) -> Summary:
    """Coordinate with an active background worker on `into` via `priority_queue` until requested units settle."""
    rev_num, to_run_refs, reused_count, waiting_count, has_removed, layer_exists, plan_notices = (
        _probe_priority_plan(bucket, fn, options)
    )
    if _is_priority_settled(to_run_refs, layer_exists, has_removed, waiting_count):
        return _priority_settled_summary(
            into, reused_count, waiting_count, plan_notices, on_progress=on_progress, started_at=started_at
        )

    req_id = uuid4().hex
    requested_refs = list(dict.fromkeys(to_run_refs))
    requested_set = set(requested_refs)
    if requested_refs:
        bucket.catalog.prioritize_units(into, requested_refs, request_id=req_id)

    eff_timeout = float(getattr(bucket, "_lock_timeout", 0.0))
    deadline = (monotonic() + eff_timeout) if eff_timeout > 0 else None
    last_checked_rev = rev_num
    try:
        while True:
            lock_cm = _try_acquire_layer_lock_now(bucket, into)
            if lock_cm is not None:
                try:
                    if requested_refs:
                        bucket.catalog.clear_priority_units(into, requested_refs, request_id=req_id)
                    return _plan_and_run_locked(
                        bucket, fn, options, on_progress=on_progress, max_cost=max_cost, started_at=started_at
                    )
                finally:
                    lock_cm.__exit__(*sys.exc_info())

            cur_rev = bucket.catalog.head_revision()
            if cur_rev != last_checked_rev:
                last_checked_rev = cur_rev
                _, to_run_refs, reused_count, waiting_count, has_removed, layer_exists, plan_notices = (
                    _probe_priority_plan(bucket, fn, options)
                )
                if _is_priority_settled(to_run_refs, layer_exists, has_removed, waiting_count):
                    return _priority_settled_summary(
                        into, reused_count, waiting_count, plan_notices, on_progress=on_progress, started_at=started_at
                    )
                _enqueue_new_priority_refs(bucket, into, req_id, to_run_refs, requested_refs, requested_set)

            _sleep_priority_poll(bucket, deadline, into)
    finally:
        if requested_refs:
            with contextlib.suppress(Exception):
                bucket.catalog.clear_priority_units(into, requested_refs, request_id=req_id)


def run(
    bucket: Bucket,
    fn: Callable[..., Any],
    options: RunOptions,
    *,
    on_progress: Callable[[RunProgress], Any] | None = None,
    max_cost: float | None = None,
    priority: bool = False,
) -> Summary:
    """Execute a tool over selected units and commit results and status atomically."""
    _check_on_progress(on_progress)
    _check_max_cost(max_cost)
    if type(priority) is not bool:
        raise LaceleafError("invalid_argument", "priority must be boolean")
    started_at = monotonic()
    into = check_name(options.into, "layer name") if options.into is not None else None
    assert into is not None
    if priority:
        lock_cm = _try_acquire_layer_lock_now(bucket, into)
        if lock_cm is not None:
            try:
                return _plan_and_run_locked(
                    bucket, fn, options, on_progress=on_progress, max_cost=max_cost, started_at=started_at
                )
            finally:
                lock_cm.__exit__(*sys.exc_info())
        if not bucket.catalog.is_whole_bucket_locked():
            return _run_priority_waiting(
                bucket, fn, options, into=into, on_progress=on_progress, max_cost=max_cost, started_at=started_at
            )
    # Pin and plan after the previous worker on this layer has published its results.
    with bucket.catalog.worker_lock(layer=into):
        return _plan_and_run_locked(
            bucket, fn, options, on_progress=on_progress, max_cost=max_cost, started_at=started_at
        )
