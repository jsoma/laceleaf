"""Execute keyed row tools on the catalog with one worker and short publication transactions."""
from __future__ import annotations

import datetime
import json
import threading
import warnings
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from decimal import Decimal
from time import monotonic
from typing import Any

import duckdb

from ..core import bind as core_bind
from ..core.engine import Core, _input_identity, pin_inputs
from ..core.spec import ColumnsSpec, Tool
from ..errors import LaceleafError, Stop
from ..schema import UnitState, arrow_to_duck, check_name, col_arrow_type, digest, has_cite, lit, q
from ..storage.catalog import JsonValue, RelationDescriptor
from ..storage.refs import parse_file_unit, parse_region
from ..storage.status_sql import encode_refk, key_col, refk_col, strip_key_col, strip_refk_col
from ..units import Citation
from . import documents, usage
from .accept import _prune_accepted_sources_tx
from .context import PREVIEW_LAYER, Summary
from .engine import _call_split, _Calls, _Outcome, _Pending, _RateGate, _Settler, _strict_error, call_units
from .inputs import (
    CallInputs,
    CarrySpec,
    RowData,
    SelectionLike,
    SideInputs,
    _batch_allowed_refs,
    _CiteScope,
    _input_windows,
    _normalize_carry_columns,
    _owner_of_ref,
    _pinned_context,
    _read_inputs,
    _read_selection_refs,
    _read_sql_inputs,
    _resolve_carried_values,
    _selection_windows,
    _side_relations,
    _sql_target,
    _unit_allowed_refs,
)
from .journal import Journal
from .plan import RunOptions
from .results import (
    _MADE_DOCS_SCHEMA,
    FETCH_ROWS,
    ValidatedUnit,
    _BlobRunAdapter,
    _check_made_ownership,
    _made_pub_name,
    _write_made_docs_tx,
    result_coercers,
    validate_unit_results,
)
from .scopes import ScopeDelta, _check_scopes_ownership
from .scopes import split_delta_table as _split_scopes_delta
from .scopes import write_delta_tx as _write_scopes_delta_tx
from .signatures import (
    _hydrate_sig_row,
    _hydrated_unit_sig,
    _unit_sig,
    _using_sig_for,
    _view_definitions,
    _volatile_sig_cols,
)
from .status import (
    _check_status_ownership,
    _live_status_by_entity,
    _normalize_status_page,
    _read_prior_status,
    _status_backing_name,
    _status_entry,
    _status_view_name,
    _write_status_tx,
)

_MAX_FAILURES = 1000
# A saved run commits after this many settled units, or after FLUSH_SECONDS, whichever comes first.
FLUSH_UNITS = 4096
FLUSH_SECONDS = 2.0


def _page_from_unit_ref(unit_ref: str) -> int | None:
    if ":" not in unit_ref:
        return None
    region = parse_region(unit_ref)
    if region is not None:
        return region.page
    parsed = parse_file_unit(unit_ref.partition(":")[0], unit_ref)
    return parsed.page if parsed is not None else None


def _extract_unit_page(ref: str, row: Mapping[str, Any], carried_vals: Mapping[str, Any]) -> int | None:
    page = _normalize_status_page(row.get("page"))
    if page is not None:
        return page
    page = _normalize_status_page(carried_vals.get("page"))
    if page is not None:
        return page
    return _page_from_unit_ref(ref)


@contextmanager
def _closing_journal(journal: Journal) -> Iterator[Journal]:
    try:
        yield journal
    finally:
        with suppress(OSError):   # the journal is a diagnostic: it never costs results or masks an interrupt
            journal.close()


class _BatchSettler(_Settler):
    """`_Settler` that prefetches carried evidence for multi-unit batch leaves in O(1) query per owner."""

    def __init__(
        self,
        accept: Callable[[_Pending, Any], None],
        fail: Callable[[_Pending, Exception], None],
        notices: list[str],
        *,
        prefetch: Callable[[Sequence[_Pending], Sequence[Any]], dict[str, set[str]]],
        prefetched_allowed: dict[str, set[str]],
        after_settle: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(accept, fail, notices, after_settle=after_settle)
        self._prefetch = prefetch
        self._prefetched_allowed = prefetched_allowed

    def settle(self, outcome: _Outcome) -> None:
        for units, raws, err in outcome.leaves:
            if err is None and raws is not None:
                unsettled_units: list[_Pending] = []
                unsettled_raws: list[Any] = []
                for unit, raw in zip(units, raws, strict=True):
                    if unit.ref not in self.settled_refs:
                        unsettled_units.append(unit)
                        unsettled_raws.append(raw)
                if len(unsettled_units) > 1:
                    self._prefetched_allowed.update(self._prefetch(unsettled_units, unsettled_raws))
            try:
                for i, unit in enumerate(units):
                    if unit.ref in self.settled_refs:
                        continue
                    self.settled_refs.add(unit.ref)
                    if err is None:
                        assert raws is not None
                        self.accept(unit, raws[i])
                    else:
                        self.fail(unit, err)
            finally:
                self._prefetched_allowed.clear()


@dataclass(frozen=True, slots=True)
class RunProgress:
    """Frozen progress snapshot delivered to `on_progress=` callbacks on the calling thread."""

    layer: str | None
    total: int
    done: int
    processed: int
    with_results: int
    nothing_found: int
    failed: int
    reused: int
    waiting: int
    committed: bool
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable dict describing current run progress."""
        return {
            "layer": self.layer,
            "total": self.total,
            "done": self.done,
            "processed": self.processed,
            "with_results": self.with_results,
            "nothing_found": self.nothing_found,
            "failed": self.failed,
            "reused": self.reused,
            "waiting": self.waiting,
            "committed": self.committed,
            "elapsed_s": self.elapsed_s,
        }


def _check_on_progress(on_progress: Callable[[RunProgress], Any] | None) -> None:
    if on_progress is not None and not callable(on_progress):
        raise LaceleafError("invalid_argument", "on_progress must be callable or None")


class _GuardedOnProgress:
    """Wraps a user `on_progress` callback so a broken callback warns once and disables itself."""

    __slots__ = ("_callback", "_disabled")

    def __init__(self, callback: Callable[[RunProgress], Any]) -> None:
        self._callback = callback
        self._disabled = False

    def __call__(self, progress: RunProgress) -> Any:
        if self._disabled:
            return None
        try:
            return self._callback(progress)
        except Stop:
            raise
        except Exception as exc:
            self._disabled = True
            warnings.warn(
                f"on_progress callback raised {type(exc).__name__}: {exc}; disabling further progress callbacks "
                "for this run. RunProgress fields: .layer, .done, .total, .failed, .reused, .elapsed_s, .to_dict().",
                UserWarning,
                stacklevel=2,
            )
            return None


def _guard_on_progress(
    on_progress: Callable[[RunProgress], Any] | None,
) -> Callable[[RunProgress], Any] | None:
    """Return an idempotent guarded `on_progress` callback, or `on_progress` unchanged if None/not callable."""
    if on_progress is None or not callable(on_progress) or isinstance(on_progress, _GuardedOnProgress):
        return on_progress
    return _GuardedOnProgress(on_progress)


def _check_max_cost(max_cost: float | None) -> Decimal | None:
    return usage.check_cost(max_cost, "max_cost")


def _count_over_units(core: Core, source_rev: Any, over: str | SelectionLike) -> int:
    if isinstance(over, str):
        src_ref = _sql_target(source_rev.relations, over)
        with closing(core_bind.bind_connection(core, source_rev)) as rcon:
            row = rcon.execute(f"SELECT count(*) FROM {src_ref}").fetchone()
            return int(row[0]) if row is not None and row[0] is not None else 0
    with closing(over.con.cursor()) as cur:
        row = cur.execute(f"SELECT count(*) FROM ({over.sql})").fetchone()
        return int(row[0]) if row is not None and row[0] is not None else 0


def _resolve_progress_total(
    core: Core,
    source_rev: Any,
    over: str | SelectionLike,
    using_sigs: Mapping[str, str] | None,
    total_units: int | None,
    *,
    enabled: bool,
) -> int:
    if not enabled:
        return 0
    if total_units is not None:
        return total_units
    if using_sigs is not None:
        return len(using_sigs)
    return _count_over_units(core, source_rev, over)


class _ProgressTracker:
    """Builds deduplicated `RunProgress` snapshots, delivers callbacks, and handles `Stop`."""

    __slots__ = (
        "_on_progress",
        "_layer",
        "_total",
        "_reused",
        "_started_at",
        "_notices",
        "_closed",
        "_last_emitted",
        "stop_reason",
        "draining",
    )

    def __init__(
        self,
        on_progress: Callable[[RunProgress], Any] | None,
        *,
        layer: str | None,
        total: int,
        reused: int = 0,
        started_at: float,
        notices: list[str],
        closed: threading.Event | None = None,
    ) -> None:
        self._on_progress = _guard_on_progress(on_progress)
        self._layer = layer
        self._total = total
        self._reused = reused
        self._started_at = started_at
        self._notices = notices
        self._closed = closed
        self._last_emitted: tuple[int, bool] | None = None
        self.stop_reason: str | None = None
        self.draining = False

    @property
    def emitted(self) -> bool:
        return self._last_emitted is not None

    def emit(
        self,
        *,
        with_results: int = 0,
        nothing_found: int = 0,
        failed: int = 0,
        waiting: int = 0,
        committed: bool = False,
    ) -> None:
        if self._on_progress is None or self.stop_reason is not None or self.draining:
            return
        processed = with_results + nothing_found
        done = processed + failed
        key = (done, committed)
        if self._last_emitted == key:
            return
        self._last_emitted = key
        snapshot = RunProgress(
            layer=self._layer,
            total=self._total,
            done=done,
            processed=processed,
            with_results=with_results,
            nothing_found=nothing_found,
            failed=failed,
            reused=self._reused,
            waiting=waiting,
            committed=committed,
            elapsed_s=max(0.0, monotonic() - self._started_at),
        )
        try:
            self._on_progress(snapshot)
        except Stop as stop:
            self.stop_reason = str(stop)
            if self._closed is not None:
                self._closed.set()
            self._notices.append(f"stopped by on_progress: {stop}")


def _populate_owner_refks(
    rcon: duckdb.DuckDBPyConnection,
    relations: Mapping[str, RelationDescriptor],
    unit_refs: Sequence[str],
    missing_rk: Sequence[str],
    refk_by_unit: dict[str, dict[str, str | None]],
) -> None:
    by_owner: dict[str, list[tuple[str, str]]] = {}
    for uref in unit_refs:
        owner_rel, owner_ref = _owner_of_ref(uref, relations)
        if owner_rel is not None:
            by_owner.setdefault(owner_rel, []).append((uref, owner_ref))
    for owner_rel, pairs in by_owner.items():
        owner_table = _sql_target(relations, owner_rel)
        owner_types = {
            str(c): str(t)
            for c, t, *_ in rcon.execute(f"DESCRIBE SELECT * FROM {owner_table}").fetchall()
        }
        owner_cols = [k for k in missing_rk if k in owner_types]
        if not owner_cols:
            continue
        owner_proj = ", ".join(
            f"CASE WHEN {q(k)} IS NULL THEN NULL ELSE CAST({q(k)} AS VARCHAR) END AS {q(k)}"
            for k in owner_cols
        )
        uniq_owners = list(dict.fromkeys(o for _, o in pairs))
        owner_vals: dict[str, dict[str, str | None]] = {}
        for start in range(0, len(uniq_owners), 1000):
            in_list = ", ".join(lit(o) for o in uniq_owners[start : start + 1000])
            for oref, *vals in rcon.execute(
                f"SELECT unit_ref, {owner_proj} FROM {owner_table} WHERE unit_ref IN ({in_list})"
            ).fetchall():
                if oref is not None:
                    owner_vals[str(oref)] = {
                        col: encode_refk(owner_types[col], v)
                        for col, v in zip(owner_cols, vals, strict=True)
                    }
        for uref, oref in pairs:
            if oref in owner_vals:
                refk_by_unit.setdefault(uref, {}).update(owner_vals[oref])


def _rate_gate(options: RunOptions) -> _RateGate | None:
    return _RateGate(options.rate_limit) if options.rate_limit else None


def _check_call_args(batch: int | None, parallel: int, invoke_batch: object) -> None:
    if batch is not None and (type(batch) is not int or batch < 1 or invoke_batch is None):
        raise LaceleafError("invalid_argument", "batch must be a positive integer, with invoke_batch")
    if type(parallel) is not int or parallel < 1:
        raise LaceleafError("invalid_argument", "parallel must be a positive integer")


@dataclass(frozen=True, slots=True)
class _Outputs:
    """The output columns a unit's results are checked against, once the default `cite`/`key` columns are decided."""

    names: set[str]
    cite_cols: list[str]
    default_cite: bool
    default_key: bool


@dataclass(frozen=True, slots=True)
class _ToolPlan:
    """What a run takes from its tool and arguments before it reads anything."""

    tool: Tool
    references: dict[str, Any]
    carried: dict[str, str]
    doc_cols: list[str]
    default_cite: bool   # the tool cites, and no tool or carried column is already named `cite`
    default_key: bool   # no tool or carried column is already named `key`

    @classmethod
    def build(
        cls,
        fn: Callable[..., Any] | Tool,
        columns: ColumnsSpec | None,
        settings: dict[str, Any] | None,
        reference: SideInputs | None,
        carry_columns: CarrySpec | None,
    ) -> _ToolPlan:
        # A caller's Tool is used as it is: building another would hash its tracked globals again.
        tool = fn if isinstance(fn, Tool) else Tool(fn, columns, settings)
        references = dict(reference or {})
        carried = _normalize_carry_columns(carry_columns, tool.columns)
        taken = {c.lower() for c in carried} | {n.lower() for n, _ in tool.columns}
        return cls(
            tool=tool,
            references=references,
            carried=carried,
            doc_cols=[n for n, t in tool.columns if t == "doc"],
            default_cite=has_cite(tool.columns) and "cite" not in taken,
            default_key="key" not in taken,
        )

    def outputs(self, target: RelationDescriptor | None) -> _Outputs:
        """The outputs for writing into `target`: an existing layer keeps the default columns only if it has them."""
        cite = self.default_cite and (target is None or "cite" in target.cite_columns)
        key = self.default_key and (target is None or "key" in {c for c, _ in target.schema})
        names = {n for n, _ in self.tool.columns}
        if cite:
            names.add("cite")
        if key:
            names.add("key")
        cite_cols = ["cite"] if cite else [n for n, t in self.tool.columns if t == "cite"]
        return _Outputs(names, cite_cols, cite, key)


def _base_schema(plan: _ToolPlan) -> dict[str, str]:
    schema: dict[str, str] = {**plan.carried}
    for n, t in plan.tool.columns:
        schema[n] = arrow_to_duck(col_arrow_type(t))
    if any(n.lower() == "input_unit_ref" for n in schema):
        raise LaceleafError("invalid_argument", "input_unit_ref is assigned by the runner")
    schema["input_unit_ref"] = "VARCHAR"
    return schema


def _merged_meta(
    meta_extra: Mapping[str, JsonValue] | None,
    carried: Mapping[str, str],
    *,
    source_discriminator: bool,
    group_current_sql: str | None,
    using_layers: tuple[str, ...] | None,
) -> dict[str, JsonValue] | None:
    merged: dict[str, JsonValue] = dict(meta_extra) if meta_extra else {}
    if carried:
        merged["source_keys"] = [[c, t] for c, t in carried.items()]
    if source_discriminator:
        merged["source_discriminator"] = True
    if group_current_sql is not None or merged.get("selection"):
        merged["group_current_sql"] = group_current_sql
    if using_layers is not None:
        merged["using_layers"] = list(using_layers)
    return merged or None


class _AllowedRefs:
    """The refs a unit's results may cite, served from the settler's batch prefetch when it made one."""

    def __init__(self, core: Core, source_rev: Any, references: Mapping[str, Any], scope: _CiteScope) -> None:
        self.core, self.source_rev, self.references, self.scope = core, source_rev, references, scope
        self.prefetched: dict[str, set[str]] = {}

    def __call__(
        self, ref: str, sides: Mapping[str, list[RowData]], raw: Any, row: Mapping[str, Any] | None = None
    ) -> set[str]:
        if (cached := self.prefetched.pop(ref, None)) is not None:
            return cached
        return _unit_allowed_refs(
            self.core,
            self.source_rev,
            ref,
            sides,
            references=self.references,
            raw=raw,
            scope=self.scope,
            row=row,
        )

    def prefetch(self, units: Sequence[_Pending], raws: Sequence[Any]) -> dict[str, set[str]]:
        return _batch_allowed_refs(
            self.core,
            self.source_rev,
            [(u.ref, u.sides, r, u.row) for u, r in zip(units, raws, strict=True)],
            references=self.references,
            scope=self.scope,
        )

    def settler(
        self,
        accept: Callable[[_Pending, Any], None],
        fail: Callable[[_Pending, Exception], None],
        notices: list[str],
        *,
        after_settle: Callable[[], None] | None = None,
    ) -> _BatchSettler:
        return _BatchSettler(
            accept, fail, notices, prefetch=self.prefetch, prefetched_allowed=self.prefetched, after_settle=after_settle
        )


def _unit_caller(
    tool: Tool,
    *,
    invoke: Callable[[RowData, dict[str, list[RowData]]], Any] | None,
    invoke_batch: Callable[[list[RowData], list[dict[str, list[RowData]]]], Sequence[Any]] | None,
    batch: int | None,
    journal: Journal | None,
    token_usage: usage.Totals,
) -> Callable[[list[_Pending]], list[Any]]:
    def call(units: list[_Pending]) -> list[Any]:
        return call_units(
            units,
            tool,
            invoke=invoke,
            invoke_batch=invoke_batch,
            batch=batch,
            journal=journal,
            token_usage=token_usage,
        )

    return call


def _finish_usage(result: Summary, token_usage: usage.Totals, max_cost: Decimal | None) -> None:
    result.usage = token_usage.as_dict()
    result.cost = token_usage.total_cost()
    result.cost_limit_reached = token_usage.cost_limit_reached
    if result.cost_limit_reached:
        assert max_cost is not None and result.cost is not None
        result.stop_reason = "max_cost reached"
        result.notices.append(
            f"stopped at max_cost ({usage.format_cost(result.cost)} >= {usage.format_cost(float(max_cost))})"
        )


def _unit_location(ref: str, row: RowData, carried_vals: Mapping[str, Any]) -> tuple[str | None, int | None]:
    """The file and page a unit's status records."""
    unit_file = (
        row.get("file")
        if isinstance(row.get("file"), str)
        else (carried_vals.get("file") if isinstance(carried_vals.get("file"), str) else None)
    )
    return unit_file, _extract_unit_page(ref, row, carried_vals)


def _prior_refk(prior_row: Mapping[str, Any] | None, col: str) -> str | None:
    if prior_row is None:
        return None
    raw = prior_row.get(refk_col(col))
    return None if raw is None else str(raw)


def _prior_str(prior: Mapping[str, Any], key: str) -> str | None:
    value = prior.get(key)
    return None if value is None else str(value)


def _source_types(over: str | SelectionLike, source_rev: Any) -> dict[str, str]:
    if isinstance(over, str):
        src_desc = source_rev.relations.get(over)
        return dict(src_desc.schema) if src_desc is not None else {}
    with closing(over.con.cursor()) as cur:
        return {str(c): str(t) for c, t, *_ in cur.execute(f"DESCRIBE SELECT * FROM ({over.sql})").fetchall()}


def _ref_key_names(existing_status: RelationDescriptor | None, references: Mapping[str, Any]) -> list[str]:
    """The reference join columns a status table keys on: those it already has, then those of `references`."""
    names: list[str] = []
    if existing_status is not None:
        names.extend(k for c, _ in existing_status.schema if (k := strip_refk_col(c)) is not None)
    for spec in references.values():
        if spec is not None:
            names.append(spec if isinstance(spec, str) else spec[-2])
    return list(dict.fromkeys(names))


def _ref_key_values(
    core: Core,
    source_rev: Any,
    over: str | SelectionLike,
    rk_names: Sequence[str],
) -> dict[str, dict[str, str | None]]:
    """Each source unit's encoded values of `rk_names`, from the source or else from the unit's owner."""
    refk_by_unit: dict[str, dict[str, str | None]] = {}
    src_types = _source_types(over, source_rev)
    enc_cols = [k for k in rk_names if k in src_types]
    missing_rk = [k for k in rk_names if k not in src_types]
    if isinstance(over, str):
        rcon_cm = closing(core_bind.bind_connection(core, source_rev))
        src_from = _sql_target(source_rev.relations, over)
    else:
        rcon_cm = closing(over.con.cursor())
        src_from = f"({over.sql})"
    with rcon_cm as rcon:
        if enc_cols:
            proj = ", ".join(
                f"CASE WHEN {q(k)} IS NULL THEN NULL ELSE CAST({q(k)} AS VARCHAR) END AS {q(k)}" for k in enc_cols
            )
            for uref, *vals in rcon.execute(f"SELECT unit_ref, {proj} FROM {src_from}").fetchall():
                if uref is not None:
                    refk_by_unit[str(uref)] = {
                        col: encode_refk(src_types[col], v) for col, v in zip(enc_cols, vals, strict=True)
                    }
        if missing_rk:
            unit_refs = (
                list(refk_by_unit)
                if enc_cols
                else [str(r[0]) for r in rcon.execute(f"SELECT unit_ref FROM {src_from}").fetchall() if r[0] is not None]
            )
            _populate_owner_refks(rcon, source_rev.relations, unit_refs, missing_rk, refk_by_unit)
    return refk_by_unit


def _made_view_descriptor(pub_name: str, backing_name: str, into: str, d_col: str, pub_sql: str) -> RelationDescriptor:
    return RelationDescriptor(
        name=pub_name,
        schema=(("unit_ref", "VARCHAR"), *_MADE_DOCS_SCHEMA),
        policy="view",
        parts=(),
        dependencies=(backing_name, into),
        meta={
            "sql": pub_sql,
            "public_kind": "collection",
            "backing": backing_name,
            "made_for": into,
            "made_col": d_col,
            "has_unit_ref": True,
        },
    )


@dataclass(frozen=True, slots=True)
class _RunArgs:
    """The arguments of `run` the saved-run loop reads, past its tool plan."""

    over: str | SelectionLike
    into: str
    flush_units: int
    recipe_sig: str | None
    run_sig: str | None
    using_sigs: Mapping[str, str] | None
    source_sigs: Mapping[str, str] | None
    rerun_reasons: Mapping[str, str] | None
    session_hit: Callable[[str, str, dict[str, list[RowData]]], tuple[Any, Any, Any] | None] | None
    invoke: Callable[[RowData, dict[str, list[RowData]]], Any] | None
    invoke_batch: Callable[[list[RowData], list[dict[str, list[RowData]]]], Sequence[Any]] | None
    options: RunOptions
    gate: _RateGate | None
    waiting_units: Sequence[str] | None
    waiting_message: str | None
    removed_refs: Sequence[str] | None
    group_key_columns: Sequence[tuple[str, str]] | None
    waiting_group_keys: Mapping[str, Mapping[str, Any]] | None
    group_current_sql: str | None
    using_layers: tuple[str, ...] | None
    source_discriminator: bool
    on_progress: Callable[[RunProgress], Any] | None
    max_cost: Decimal | None
    total_units: int | None
    reused_units: int
    started_at: float
    merged_meta: dict[str, JsonValue] | None
    scope_delta: ScopeDelta | None
    schema: dict[str, str]   # the layer's columns; the default `key` / `cite` columns join once the target is read


@dataclass(slots=True)
class _Buffers:
    """What the run has settled since its last flush."""

    pending_docs: dict[str, list[tuple[RowData, documents.Checked, Citation | None]]]
    pending: dict[str, str] = field(default_factory=dict)   # unit ref -> unit sig
    pending_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_waiting: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_removed: list[str] = field(default_factory=list)
    allowed_by_unit: dict[str, set[str]] = field(default_factory=dict)
    outputs: list[RowData] = field(default_factory=list)

    def clear(self, *, include_removed: bool) -> None:
        self.pending.clear()
        self.pending_status.clear()
        self.failed_status.clear()
        self.pending_waiting.clear()
        if include_removed:
            self.pending_removed.clear()
        self.allowed_by_unit.clear()
        self.outputs.clear()
        for lst in self.pending_docs.values():
            lst.clear()


class _SavedRun:
    """One saved run of a tool into a layer, inside its worker lock, pinned revisions and journal.

    The caller's thread schedules units (`groups`), settles each call's results (`accept` / `fail`) into
    buffers, and commits them in short transactions (`flush`); worker threads only call the tool."""

    def __init__(
        self,
        core: Core,
        plan: _ToolPlan,
        args: _RunArgs,
        *,
        source_rev: Any,
        target_rev: Any,
        journal: Journal,
        result: Summary,
    ) -> None:
        self.core, self.plan, self.args, self.schema = core, plan, args, args.schema
        self.tool = plan.tool
        self.into, self.over = args.into, args.over
        self.source_rev, self.target_rev, self.result = source_rev, target_rev, result
        over = args.over
        self.source_names = [over] if isinstance(over, str) else ([over.name] if over.name else list(over.deps))
        self.pin = pin_inputs(
            source_rev, sources=self.source_names, references=_side_relations(plan.references), core=core
        )
        self.inputs = (
            _input_windows(core, source_rev, over, plan.references, FETCH_ROWS)
            if isinstance(over, str)
            else _selection_windows(over, source_rev, plan.references, FETCH_ROWS)
        )
        self.empty_source = True
        _check_status_ownership(target_rev.relations, self.into)
        _check_scopes_ownership(target_rev.relations, self.into)
        if plan.doc_cols:
            _check_made_ownership(target_rev.relations, self.into, plan.doc_cols)
        self.scopes_additions_written = args.scope_delta is None
        self.scopes_tombstones_written = args.scope_delta is None
        self.expected_target: RelationDescriptor | None = target_rev.relations.get(self.into)
        self.out = plan.outputs(self.expected_target)
        if self.out.default_key:
            self.schema["key"] = "VARCHAR"
        if self.out.default_cite:
            self.schema["cite"] = "VARCHAR[]"
        self.blob_runner = _BlobRunAdapter(core)
        self._prior_status_cache: dict[str, dict[str, Any]] | None = None
        self._prior_live_cache: dict[str, dict[str, Any]] | None = None
        self.status_initialized = (
            _status_view_name(self.into) in target_rev.relations
            and _status_backing_name(self.into) in target_rev.relations
        )
        self.reset_status = self.expected_target is None
        self.view_inputs = _view_definitions(source_rev, self.pin)
        tool = self.tool
        self.code = digest(tool.code, tool.settings_sig, tool.columns, plan.references, list(plan.carried.items()), size=32)
        self.recipe_sig = args.recipe_sig if args.recipe_sig is not None else digest(
            tool.settings_sig, tool.columns, sorted(plan.references), size=16
        )
        self.run_sig = args.run_sig if args.run_sig is not None else self.code
        self.buf = _Buffers({c: [] for c in plan.doc_cols})
        self._init_status_keys()
        self._init_waiting()
        self.buf.pending_removed = self._removed_refs()
        self.last_flush = monotonic()
        self.is_selection = not isinstance(self.over, str)
        self.src_con = None if isinstance(self.over, str) else self.over.con
        self.flush_ok = True   # False once a flush raised: an interrupted run never commits the same work twice
        self.closed = threading.Event()   # once set, no tool call starts
        self.progress = _ProgressTracker(
            args.on_progress,
            layer=self.into,
            total=_resolve_progress_total(
                core, source_rev, self.over, args.using_sigs, args.total_units, enabled=args.on_progress is not None
            ),
            reused=args.reused_units,
            started_at=args.started_at,
            notices=result.notices,
            closed=self.closed,
        )
        self.dispatched: set[str] = set()
        self.prio_missed: set[str] = set()
        self.prio_buffer: deque[_Pending] = deque()
        self.token_usage = usage.Totals(max_cost=args.max_cost, on_cost_limit=self.closed.set)
        self.call = _unit_caller(
            tool,
            invoke=args.invoke,
            invoke_batch=args.invoke_batch,
            batch=args.options.batch,
            journal=journal,
            token_usage=self.token_usage,
        )
        self.allowed = _AllowedRefs(
            core,
            source_rev,
            plan.references,
            _CiteScope(tuple(self.out.cite_cols), tuple(plan.doc_cols), self.is_selection_target),
        )
        # A value its column cannot hold fails that unit, as in a preview, instead of the whole flush.
        self.coercers = result_coercers(tool.columns)
        self.strict_error: LaceleafError | None = None

    # -- setup -------------------------------------------------------------------------------------------------

    def _init_status_keys(self) -> None:
        """The group-key and reference-key columns the status table records for each unit."""
        args = self.args
        existing = self.target_rev.relations.get(_status_backing_name(self.into))
        if existing is None or self.reset_status:
            existing = None
        if args.group_key_columns:
            self.gk_cols: tuple[tuple[str, str], ...] = tuple((str(k), str(t)) for k, t in args.group_key_columns)
        elif existing is not None:
            self.gk_cols = tuple((k, t) for c, t in existing.schema if (k := strip_key_col(c)) is not None)
        else:
            self.gk_cols = ()
        self.is_selection_target = bool(
            (self.expected_target.meta if self.expected_target is not None else {}).get("selection")
            or (args.merged_meta or {}).get("selection")
        )
        rk_names: list[str] = []
        self.refk_by_unit: dict[str, dict[str, str | None]] = {}
        if not self.is_selection_target:
            rk_names = _ref_key_names(existing, self.plan.references)
            if rk_names:
                self.refk_by_unit = _ref_key_values(self.core, self.source_rev, self.over, rk_names)
        self.rk_cols: tuple[tuple[str, str], ...] = tuple((k, "VARCHAR") for k in rk_names)

    def _init_waiting(self) -> None:
        waiting_refs = list(dict.fromkeys(str(ref) for ref in (self.args.waiting_units or ())))
        self.result.waiting = len(waiting_refs)
        for ref in waiting_refs:
            entry = self._waiting_entry(ref)
            if entry is not None:
                self.buf.pending_waiting[ref] = entry

    def _removed_refs(self) -> list[str]:
        removed_refs = self.args.removed_refs
        if not removed_refs or self.expected_target is None:
            return []
        return [
            ref
            for ref in dict.fromkeys(str(r) for r in removed_refs)
            if not ref.startswith("_group:") or self.is_selection_target
        ]

    # -- prior status --------------------------------------------------------------------------------------------

    def _prior_status(self) -> dict[str, dict[str, Any]]:
        if self._prior_status_cache is None:
            self._prior_status_cache = (
                _read_prior_status(self.core, self.target_rev, self.into) if self.expected_target is not None else {}
            )
        return self._prior_status_cache

    def _prior_live_by_entity(self) -> dict[str, dict[str, Any]]:
        if self._prior_live_cache is None:
            self._prior_live_cache = _live_status_by_entity(self._prior_status())
        return self._prior_live_cache

    def _prior_for(self, ref: str, prior: dict[str, Any] | None) -> dict[str, Any] | None:
        """`prior`, or on a selection target with no live row for `ref`, the live row of its entity."""
        if self.is_selection_target and (prior is None or prior.get("live") is None):
            return self._prior_live_by_entity().get(ref.rpartition(".")[0]) or prior
        return prior

    def _encode_refk(self, uref: str, col: str) -> str | None:
        return self.refk_by_unit.get(uref, {}).get(col)

    # -- status entries ------------------------------------------------------------------------------------------

    def _waiting_entry(self, ref: str) -> dict[str, Any] | None:
        prior = self._prior_status().get(ref)
        if prior is not None and prior.get("last_attempt") == UnitState.WAITING:
            return None
        prior = self._prior_for(ref, prior)
        wgk = (self.args.waiting_group_keys or {}).get(ref) or {}
        extra = {
            **{
                key_col(k): (wgk[k] if k in wgk else (prior.get(key_col(k)) if prior is not None else None))
                for k, _ in self.gk_cols
            },
            **{refk_col(k): _prior_refk(prior, k) for k, _ in self.rk_cols},
        }
        if prior is None or prior.get("live") is None:
            return _status_entry(
                input_unit_ref=ref,
                state=UnitState.WAITING,
                last_attempt=UnitState.WAITING,
                made_by=self.tool.name,
                fn=None,
                recipe_sig=None,
                run_sig=None,
                using_sig=None,
                results_sig=None,
                settings=None,
                ran_at=None,
                message=self.args.waiting_message or "waiting",
                code=None,
                live=None,
                file=None,
                page=_page_from_unit_ref(ref),
                source_sig=None,
                extra=extra,
            )
        # A unit with a live result keeps it while it waits; only its last attempt changes.
        page = _normalize_status_page(prior.get("page"))
        return _status_entry(
            input_unit_ref=ref,
            state=str(prior["state"]),
            last_attempt=UnitState.WAITING,
            made_by=(str(prior["made_by"]) if prior.get("made_by") else self.tool.name),
            fn=_prior_str(prior, "fn"),
            recipe_sig=_prior_str(prior, "recipe_sig"),
            run_sig=_prior_str(prior, "run_sig"),
            using_sig=_prior_str(prior, "using_sig"),
            results_sig=prior.get("results_sig"),
            settings=prior.get("settings"),
            ran_at=None,
            message=prior.get("message"),
            code=prior.get("code"),
            live=int(prior["live"]),
            file=(str(prior["file"]) if isinstance(prior.get("file"), str) else None),
            page=(page if page is not None else _page_from_unit_ref(ref)),
            source_sig=prior.get("_laceleaf_source_sig"),
            extra=extra,
        )

    def _removed_entry(self, ref: str) -> dict[str, Any]:
        prior = self._prior_status().get(ref)
        extra = {
            **{key_col(k): (prior.get(key_col(k)) if prior is not None else None) for k, _ in self.gk_cols},
            **{refk_col(k): _prior_refk(prior, k) for k, _ in self.rk_cols},
        }
        return _status_entry(
            input_unit_ref=ref,
            state=UnitState.REMOVED,
            last_attempt=UnitState.REMOVED,
            made_by=(str(prior["made_by"]) if prior is not None and prior.get("made_by") else self.tool.name),
            fn=None,
            recipe_sig=None,
            run_sig=None,
            using_sig=None,
            results_sig=None,
            ran_at=None,
            message=None,
            code=None,
            live=None,
            file=(str(prior["file"]) if prior is not None and isinstance(prior.get("file"), str) else None),
            page=(_normalize_status_page(prior.get("page")) if prior is not None else _page_from_unit_ref(ref)),
            extra=extra,
        )

    def _done_entry(self, unit: _Pending, completed: list[RowData]) -> dict[str, Any]:
        ref = unit.ref
        unit_state = UnitState.DONE if completed else UnitState.NOTHING_FOUND
        tokens_in, tokens_out, cost, model = usage.columns(unit.usage)
        return _status_entry(
            input_unit_ref=ref,
            state=unit_state,
            last_attempt=unit_state,
            made_by=self.tool.name,
            fn=self.tool.code,
            recipe_sig=self.recipe_sig,
            run_sig=self.run_sig,
            settings=self.tool.settings_json,
            using_sig=unit.using_sig,
            results_sig=(digest(completed, size=16) if completed else ""),
            ran_at=unit.ran_at or datetime.datetime.now(datetime.UTC),   # a unit saved from a preview ran then
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            model=model,
            file=unit.file,
            page=unit.page,
            source_sig=unit.source_sig,
            extra={
                **{key_col(k): unit.row.get(k) for k, _ in self.gk_cols},
                **{refk_col(k): self._encode_refk(ref, k) for k, _ in self.rk_cols},
            },
        )

    def _failed_entry(self, unit: _Pending, err: Exception) -> dict[str, Any]:
        ref, row = unit.ref, unit.row
        ran_at = datetime.datetime.now(datetime.UTC)
        previous = self._prior_status().get(ref)
        unit.previously_failed = previous is not None and previous.get("last_attempt") == UnitState.FAILED
        prior = self._prior_for(ref, previous)
        tokens_in, tokens_out, cost, model = usage.columns(unit.usage)
        fresh: dict[str, Any] = {
            "state": UnitState.FAILED,
            "made_by": self.tool.name,
            "fn": self.tool.code,
            "recipe_sig": self.recipe_sig,
            "run_sig": self.run_sig,
            "settings": self.tool.settings_json,
            "using_sig": unit.using_sig,
            "results_sig": None,
            "live": None,
            "source_sig": None,
        }
        prior_done = prior is not None and prior.get("live") is not None
        if prior_done:
            assert prior is not None
            # A unit with a live result keeps it, now out of date, and the signatures it was made with.
            fresh = {
                "state": UnitState.OUT_OF_DATE,
                "made_by": str(prior["made_by"]) if prior.get("made_by") else fresh["made_by"],
                "fn": str(prior["fn"]) if prior.get("fn") else fresh["fn"],
                "recipe_sig": str(prior["recipe_sig"]) if prior.get("recipe_sig") else fresh["recipe_sig"],
                "run_sig": str(prior["run_sig"]) if prior.get("run_sig") else fresh["run_sig"],
                "settings": prior.get("settings"),
                "using_sig": str(prior["using_sig"]) if prior.get("using_sig") is not None else fresh["using_sig"],
                "results_sig": prior.get("results_sig"),
                "live": int(prior["live"]),
                "source_sig": prior.get("_laceleaf_source_sig"),
            }
        extra = {
            **{key_col(k): row.get(k) for k, _ in self.gk_cols},
            **{
                refk_col(k): (_prior_refk(prior, k) if prior_done else self._encode_refk(ref, k))
                for k, _ in self.rk_cols
            },
        }
        return _status_entry(
            input_unit_ref=ref,
            last_attempt=UnitState.FAILED,
            ran_at=ran_at,
            message=(err.message if isinstance(err, LaceleafError) else str(err)),
            code=(err.code if isinstance(err, LaceleafError) else "tool_error"),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            model=model,
            file=unit.file,
            page=unit.page,
            extra=extra,
            **fresh,
        )

    # -- flush -------------------------------------------------------------------------------------------------

    def _needs_meta_update(self, desc: RelationDescriptor | None) -> bool:
        merged_meta = self.args.merged_meta
        if not (merged_meta and desc is not None):
            return False
        for k, v in merged_meta.items():
            if k == "bindings" and (v is None or v == {}):
                if "bindings" in desc.meta:
                    return True
            elif desc.meta.get(k) != v:
                return True
        return False

    def _flush_scopes_tx(
        self,
        tx: Any,
        current: Any,
        target_desc: RelationDescriptor | None,
        *,
        include_removed: bool,
    ) -> tuple[bool, bool]:
        """Write scope additions once and scope tombstones only when removals actually commit."""
        scope_delta = self.args.scope_delta
        if scope_delta is None or (self.scopes_additions_written and self.scopes_tombstones_written):
            return False, False
        target_meta = target_desc.meta if target_desc is not None else {}
        can_commit_tombstones = (
            include_removed
            and current.source_identities == self.pin.source_identities
            and current.pinned_identities == self.pin.pinned_identities
        )
        if not self.scopes_additions_written and not self.scopes_tombstones_written and can_commit_tombstones:
            _write_scopes_delta_tx(
                self.core,
                tx,
                self.into,
                scope_delta.delta_table,
                ensure_table=scope_delta.ensure_table,
                target_meta=target_meta,
            )
            return True, True
        adds, dels = _split_scopes_delta(scope_delta.delta_table)
        wrote_adds = False
        wrote_dels = False
        if not self.scopes_additions_written:
            _write_scopes_delta_tx(
                self.core,
                tx,
                self.into,
                adds,
                ensure_table=scope_delta.ensure_table,
                target_meta=target_meta,
            )
            wrote_adds = True
            if dels is None:
                wrote_dels = True
        if can_commit_tombstones and not self.scopes_tombstones_written and not wrote_dels:
            if dels is not None:
                _write_scopes_delta_tx(
                    self.core,
                    tx,
                    self.into,
                    dels,
                    ensure_table=False,
                    target_meta=target_meta,
                )
            wrote_dels = True
        return wrote_adds, wrote_dels

    def flush(self, *, include_removed: bool = False) -> None:
        """Commit what was settled since the last flush in one transaction, keeping only units whose inputs
        are still current; drop everything when an input relation is gone."""
        core, into, buf = self.core, self.into, self.buf
        committed_removed = 0
        wrote_adds = False
        wrote_dels = False
        with core.transaction() as tx:
            if tx.relations.get(into) != self.expected_target:
                raise LaceleafError("layer_changed", f"{into!r} changed during the run")
            _check_status_ownership(tx.relations, into)
            _check_scopes_ownership(tx.relations, into)
            if self.plan.doc_cols:
                _check_made_ownership(tx.relations, into, self.plan.doc_cols)
            if any(_input_identity(tx.relations, n, core=core) is None for n in (*self.pin.sources, *self.pin.references)):
                self.result.dropped += len(buf.pending)
                buf.clear(include_removed=include_removed)
                return
            current = pin_inputs(
                tx, sources=self.source_names, references=_side_relations(self.plan.references), core=core
            )
            valid, valid_removed = self._valid_units(tx, current, include_removed=include_removed)
            self.result.dropped += len(buf.pending) - len(valid)
            if (
                valid
                or valid_removed
                or (self.empty_source and self.args.rerun_reasons is None)
                or self.expected_target is None
            ):
                self._publish(tx, current, valid, valid_removed)
            target_desc = self._sync_target_meta(tx)
            if target_desc is not None and (valid or valid_removed):
                target_desc = _prune_accepted_sources_tx(core, tx, target_desc, (*valid, *valid_removed))
            wrote_adds, wrote_dels = self._flush_scopes_tx(
                tx, current, target_desc, include_removed=include_removed
            )
            status_entries = self._status_entries(valid, valid_removed)
            committed_removed = len(valid_removed)
            if (
                status_entries
                or self.reset_status
                or not self.status_initialized
                or self._status_sql_changed(target_desc)
            ):
                _write_status_tx(
                    core,
                    tx,
                    into,
                    status_entries,
                    reset=self.reset_status,
                    target_meta=(target_desc.meta if target_desc is not None else {}),
                    group_key_columns=self.gk_cols,
                    ref_key_columns=self.rk_cols,
                    group_current_sql=self.args.group_current_sql,
                    using_layers=self.args.using_layers or (),
                )
                self.reset_status = False
                self.status_initialized = True
            self.expected_target = tx.relations.get(into)
        if wrote_adds:
            self.scopes_additions_written = True
        if wrote_dels:
            self.scopes_tombstones_written = True
        self.result.removed += committed_removed
        buf.clear(include_removed=include_removed)
        self.last_flush = monotonic()

    def _valid_units(self, tx: Any, current: Any, *, include_removed: bool) -> tuple[dict[str, str], list[str]]:
        """The pending units (ref -> sig) whose inputs are unchanged at `tx`, and the removals still to commit."""
        pending, pin = self.buf.pending, self.pin
        if current.source_identities == pin.source_identities and current.pinned_identities == pin.pinned_identities:
            pending_removed = self.buf.pending_removed
            removed = [ref for ref in pending_removed if ref not in pending] if include_removed and pending_removed else []
            return pending, removed
        if _view_definitions(tx, current) != self.view_inputs:
            return {}, []
        if not pending:
            return {}, []
        return self._still_live(tx, current), []

    def _still_live(self, tx: Any, current: Any) -> dict[str, str]:
        """After an input changed: the pending units whose inputs at `tx` still give their signature."""
        core, over, references, pending = self.core, self.over, self.plan.references, self.buf.pending
        if isinstance(over, str):
            return self._match_live(tx, _read_inputs(core, tx, over, references, pending))
        if over.name:
            return self._match_live(tx, _read_inputs(core, tx, over.name, references, pending))
        live_sql = (None if self.is_selection_target else getattr(over, "bound_sql", None)) or over.sql
        try:
            live = _read_sql_inputs(core, tx, live_sql, references, pending)
        except (duckdb.Error, LaceleafError):
            if current.pinned_identities != self.pin.pinned_identities or not self.source_names:
                return {}
            live_set = self._live_source_refs(tx)
            return {ref: sig for ref, sig in pending.items() if ref in live_set}
        return self._match_live(tx, live)

    def _match_live(self, tx: Any, live_map: Mapping[str, CallInputs]) -> dict[str, str]:
        if not live_map:
            return {}
        live_con: duckdb.DuckDBPyConnection | None = None

        def _get_live_con() -> duckdb.DuckDBPyConnection:
            nonlocal live_con
            if live_con is None:
                live_con = core_bind.bind_connection(self.core, tx)
            return live_con

        try:
            return {
                ref: sig
                for ref, sig in self.buf.pending.items()
                if ref in live_map
                and _hydrated_unit_sig(
                    self.core,
                    tx,
                    _get_live_con,
                    self.code,
                    ref,
                    live_map[ref][0],
                    live_map[ref][1],
                    _using_sig_for(ref, live_map[ref][1], self.args.using_sigs),
                ) == sig
            }
        finally:
            if live_con is not None:
                live_con.close()

    def _live_source_refs(self, tx: Any) -> set[str]:
        """Every unit ref the run's source relations hold at `tx`."""
        live_set: set[str] = set()
        with closing(core_bind.bind_connection(self.core, tx)) as live_con:
            for src_name in self.source_names:
                src_desc = tx.relations.get(src_name)
                if src_desc is not None and src_desc.policy == "view" and not src_desc.meta.get("has_unit_ref"):
                    continue
                src_ref = _sql_target(tx.relations, src_name)
                if src_desc is None:
                    dep_cols = {
                        str(c).lower() for c, *_ in live_con.execute(f"DESCRIBE SELECT * FROM {src_ref}").fetchall()
                    }
                    if "unit_ref" not in dep_cols:
                        continue
                live_set.update(str(r[0]) for r in live_con.execute(f"SELECT unit_ref FROM {src_ref}").fetchall())
        return live_set

    def _publish(self, tx: Any, current: Any, valid: dict[str, str], valid_removed: list[str]) -> None:
        buf = self.buf
        valid_outputs = [r for r in buf.outputs if r["input_unit_ref"] in valid]
        valid_allowed = {u: buf.allowed_by_unit[u] for u in valid if u in buf.allowed_by_unit}
        made_views = self._write_made_docs(tx, valid, valid_outputs, valid_allowed)
        pub_meta = (
            {k: v for k, v in self.args.merged_meta.items() if not (k == "bindings" and (v is None or v == {}))}
            if self.args.merged_meta
            else None
        )
        self.core.publish_derived(
            self.into,
            valid_outputs,
            pin=current,
            completed_source_refs=[*valid, *valid_removed],
            extra_schema=self.schema,
            cite_columns=self.out.cite_cols,
            allowed_forwarded_refs=valid_allowed,
            meta_extra=pub_meta,
            allow_new_columns=True,
            _transaction=tx,
            _run_signatures={**dict.fromkeys(valid_removed, ""), **valid} if valid_removed else valid,
        )
        for pub_name, backing_name, d_col, pub_sql in made_views:
            tx.set_relation(_made_view_descriptor(pub_name, backing_name, self.into, d_col, pub_sql))

    def _write_made_docs(
        self,
        tx: Any,
        valid: Mapping[str, str],
        valid_outputs: list[RowData],
        valid_allowed: dict[str, set[str]],
    ) -> list[tuple[str, str, str, str]]:
        doc_cols, into = self.plan.doc_cols, self.into
        if not doc_cols or not (valid_outputs or any(_made_pub_name(into, c) in tx.relations for c in doc_cols)):
            return []
        made_views: list[tuple[str, str, str, str]] = []
        for d_col in doc_cols:
            col_docs = [item for item in self.buf.pending_docs[d_col] if item[0]["input_unit_ref"] in valid]
            pub_name, backing_desc, pub_sql = _write_made_docs_tx(
                self.core, tx, into, d_col, col_docs, valid_allowed, self.blob_runner
            )
            made_views.append((pub_name, backing_desc.name, d_col, pub_sql))
        return made_views

    def _sync_target_meta(self, tx: Any) -> RelationDescriptor | None:
        """The target layer at `tx`, with the run's meta set on it where its columns allow."""
        target_desc: RelationDescriptor | None = tx.relations.get(self.into)
        merged_meta = self.args.merged_meta
        if target_desc is None or not merged_meta:
            return target_desc
        schema_cols = {c.lower() for c, _ in target_desc.schema}
        new_meta = dict(target_desc.meta)
        for k, v in merged_meta.items():
            if k in ("source_keys", "source_discriminator") and not all(c.lower() in schema_cols for c in self.plan.carried):
                continue
            if k == "bindings" and (v is None or v == {}):
                new_meta.pop("bindings", None)
            else:
                new_meta[k] = v
        if new_meta != target_desc.meta:
            target_desc = replace(target_desc, meta=new_meta)
            tx.set_relation(target_desc)
        return target_desc

    def _status_entries(self, valid: Mapping[str, str], valid_removed: list[str]) -> list[dict[str, Any]]:
        buf = self.buf
        entries = [buf.pending_status[ref] for ref in valid]
        entries.extend(buf.failed_status.values())
        entries.extend(
            entry for ref, entry in buf.pending_waiting.items() if ref not in valid and ref not in buf.failed_status
        )
        entries.extend(
            self._removed_entry(ref)
            for ref in valid_removed
            if ref not in valid and ref not in buf.failed_status and ref not in buf.pending_waiting
        )
        return entries

    def _status_sql_changed(self, target_desc: RelationDescriptor | None) -> bool:
        """Whether the status view's SQL must be rebuilt even with no new entries."""
        expected, args = self.expected_target, self.args
        if self.is_selection_target:
            return expected is None or expected.meta.get("group_current_sql") != args.group_current_sql
        if args.using_layers is not None and (
            expected is None or expected.meta.get("using_layers") != list(args.using_layers)
        ):
            return True
        return target_desc is not None and (
            expected is None
            or expected.meta.get("sources") != target_desc.meta.get("sources")
            or expected.meta.get("scopes") != target_desc.meta.get("scopes")
        )

    def _checked_flush(self, **kwargs: bool) -> None:
        self.flush_ok = False
        self.flush(**kwargs)
        self.flush_ok = True

    def _maybe_flush(self) -> bool:
        buf = self.buf
        if len(buf.pending) + len(buf.failed_status) >= self.args.flush_units or monotonic() - self.last_flush >= FLUSH_SECONDS:
            self._checked_flush()
            return True
        return False

    def _flush_if_prioritized(self, unit: _Pending) -> bool:
        if unit.priority or (unit.ref in self.core.catalog.list_priority_units(self.into)):
            self._checked_flush()
            self.core.catalog.clear_priority_units(self.into, [unit.ref])
            return True
        return False

    def after_settle(self) -> None:
        """Commit once per call, so a batch of 2,000 units is not cut into 128-unit commits."""
        if not (self.buf.pending or self.buf.failed_status) or not self._maybe_flush():
            return
        result = self.result
        if result.with_results + result.nothing_found + result.failed > 0:   # preview hits alone are not progress
            self._emit(committed=True)

    # -- scheduling ------------------------------------------------------------------------------------------------

    def _make_pending(
        self,
        ref: str,
        row: RowData,
        sides: dict[str, list[RowData]],
        hydrate_cur: duckdb.DuckDBPyConnection | None,
        *,
        is_priority: bool = False,
    ) -> _Pending:
        args, source_rev = self.args, self.source_rev
        self.empty_source = False
        unit_using_sig = _using_sig_for(ref, sides, args.using_sigs)
        sig_row = _hydrate_sig_row(self.core, source_rev, hydrate_cur, ref, row)
        sig = _unit_sig(
            self.code,
            sig_row,
            sides,
            unit_using_sig,
            ignore_cols=_volatile_sig_cols(source_rev.relations, ref),
        )
        unit_source_sig = args.source_sigs.get(ref) if args.source_sigs is not None else None
        reason = args.rerun_reasons.get(ref) if args.rerun_reasons is not None else None
        carried_vals = _resolve_carried_values(
            self.core,
            source_rev,
            self.src_con,
            ref,
            row,
            self.plan.carried,
            source_discriminator=args.source_discriminator,
        )
        unit_file, unit_page = _unit_location(ref, row, carried_vals)
        return _Pending(
            ref, row, sides, sig, unit_using_sig, carried_vals, unit_file,
            page=unit_page, reason=reason, source_sig=unit_source_sig, priority=is_priority,
        )

    def _apply_session_hit(self, unit: _Pending) -> bool:
        session_hit = self.args.session_hit
        if session_hit is not None and (hit := session_hit(unit.ref, unit.using_sig, unit.sides)) is not None:
            unit.cached, unit.usage, unit.ran_at, unit.from_session = hit[0], hit[1], hit[2], True
            return True
        return False

    def groups(self) -> Iterator[list[_Pending]]:
        """The calls to make, in selection order, preempting for queued priority units at each boundary.
        A unit a preview run of this tool already answered goes alone, with the preview's result and usage,
        and is never part of a call, so a failed batch splits only units that reached the tool. The preview
        cache is read here, on the caller's thread."""
        hydrate_cur = self.src_con.cursor() if self.src_con is not None else None
        inputs_iter = iter(self.inputs)
        group: list[_Pending] = []
        size = self.args.options.batch or 1
        try:
            while True:
                self._pull_priority(group, hydrate_cur)
                if self.prio_buffer:
                    unit = self.prio_buffer.popleft()
                    self._apply_session_hit(unit)
                    yield [unit]
                    continue
                raw_item = next(inputs_iter, None)
                if raw_item is None:
                    if group:
                        yield group
                    return
                ref, (row, sides) = raw_item
                if ref in self.dispatched:
                    continue
                self.dispatched.add(ref)
                unit = self._make_pending(ref, row, sides, hydrate_cur, is_priority=False)
                if self._apply_session_hit(unit):
                    if group:   # earlier units go first, so a strict failure among them stops before this one
                        yield group
                        group = []
                    yield [unit]
                    continue
                group.append(unit)
                if len(group) >= size:
                    yield group
                    group = []
        finally:
            if hydrate_cur is not None:
                hydrate_cur.close()

    def _pull_priority(self, group: list[_Pending], hydrate_cur: duckdb.DuckDBPyConnection | None) -> None:
        """Move queued priority units to the front: commit those already settled, take those in the open
        `group` out of it, and read the others from the source."""
        prio_refs = self.core.catalog.list_priority_units(self.into)
        if not prio_refs:
            return
        buf = self.buf
        already_buffered = [r for r in prio_refs if r in buf.pending or r in buf.failed_status]
        if already_buffered:
            self._checked_flush()
            self.core.catalog.clear_priority_units(self.into, already_buffered)
        if group:
            self._promote_from_group(group, prio_refs)
        wanted = [r for r in prio_refs if r not in self.dispatched and r not in self.prio_missed]
        if wanted:
            self._fetch_priority(wanted, hydrate_cur)

    def _promote_from_group(self, group: list[_Pending], prio_refs: Sequence[str]) -> None:
        prio_set = set(prio_refs)
        if not any(u.ref in prio_set for u in group):
            return
        by_ref = {u.ref: u for u in group}
        promoted: set[str] = set()
        for r in prio_refs:
            if r in by_ref:
                by_ref[r].priority = True
                self.prio_buffer.append(by_ref[r])
                promoted.add(r)
        group[:] = [u for u in group if u.ref not in promoted]

    def _fetch_priority(self, wanted: list[str], hydrate_cur: duckdb.DuckDBPyConnection | None) -> None:
        over, references = self.over, self.plan.references
        if isinstance(over, str):
            fetched = _read_inputs(self.core, self.source_rev, over, references, wanted)
        else:
            fetched = _read_selection_refs(over, self.source_rev, references, wanted)
        for ref in wanted:
            item = fetched.get(ref)
            if item is None:
                self.prio_missed.add(ref)
            else:
                self.dispatched.add(ref)
                self.prio_buffer.append(self._make_pending(ref, item[0], item[1], hydrate_cur, is_priority=True))

    def live_priority_refs(self) -> set[str]:
        return set(self.core.catalog.list_priority_units(self.into))

    def has_pending_priority(self) -> bool:
        return bool(self.prio_buffer) or any(
            r not in self.dispatched and r not in self.prio_missed
            for r in self.core.catalog.list_priority_units(self.into)
        )

    def run_one(self, units: list[_Pending]) -> _Outcome:
        if units[0].from_session:   # no call: the preview's result
            outcome = _Outcome()
            outcome.leaves.append((units, [units[0].cached], None))
            return outcome
        return _call_split(
            self.call, units, gate=self.args.gate, split=self.args.options.batch is not None and self.args.options.split_on_error,
            strict=self.args.options.strict, closed=self.closed
        )

    # -- settling ----------------------------------------------------------------------------------------------

    def _emit(self, *, committed: bool) -> None:
        result = self.result
        self.progress.emit(
            with_results=result.with_results,
            nothing_found=result.nothing_found,
            failed=result.failed,
            waiting=result.waiting,
            committed=committed,
        )

    def _settled(self, unit: _Pending) -> None:
        # Counted when the call settles, so units queued but never started (after a Stop) are not counted.
        result = self.result
        if unit.from_session:
            result.reused_from_preview += 1
            return
        result.processed += 1
        if unit.reason is not None:
            result.rerun[unit.reason] = result.rerun.get(unit.reason, 0) + 1

    def accept(self, unit: _Pending, raw: Any) -> None:
        out = self.out
        try:
            validated = validate_unit_results(
                self.core,
                unit,
                raw,
                allowed_refs_fn=self.allowed,
                coercers=self.coercers,
                output_names=out.names,
                cite_cols=out.cite_cols,
                doc_cols=self.plan.doc_cols,
                effective_default_cite=out.default_cite,
                effective_default_key=out.default_key,
                is_selection_target=self.is_selection_target,
            )
        except Exception as err:
            self.fail(unit, err)
            return
        completed, buf, result = validated.completed, self.buf, self.result
        buf.outputs.extend(completed)
        for d_col, d_items in validated.unit_docs.items():
            buf.pending_docs[d_col].extend(d_items)
        buf.pending[unit.ref] = unit.sig
        buf.pending_status[unit.ref] = self._done_entry(unit, completed)
        if validated.unit_allowed is not None:
            buf.allowed_by_unit[unit.ref] = validated.unit_allowed
        self._settled(unit)
        if unit.from_session:   # counted as reused, as a unit a saved run already holds is
            pass
        elif completed:
            result.with_results += 1
        else:
            result.nothing_found += 1
        flushed = self._flush_if_prioritized(unit)
        if not unit.from_session or (flushed and (result.with_results + result.nothing_found + result.failed) > 0):
            self._emit(committed=flushed)

    def fail(self, unit: _Pending, err: Exception) -> None:
        result = self.result
        self.buf.failed_status[unit.ref] = self._failed_entry(unit, err)
        self._settled(unit)
        result.failed += 1
        self._record_failure(unit, err)
        if self.args.options.strict:   # the failure is saved with what finished before it, and nothing after it runs
            self._stop_on_failure(unit, err)
        flushed = self._flush_if_prioritized(unit)
        self._emit(committed=flushed)

    def _record_failure(self, unit: _Pending, err: Exception) -> None:
        result = self.result
        err_text = f"{err.code}: {err.message}" if isinstance(err, LaceleafError) else f"{type(err).__name__}: {err}"
        if self.gk_cols:
            key_dict = {k: unit.row.get(k) for k, _ in self.gk_cols}
            fail_msg = f"{json.dumps(key_dict, default=str, ensure_ascii=False)}: {err_text}"
        else:
            fail_msg = err_text
        if len(result.failures) < _MAX_FAILURES:
            result.failures.append((unit.ref, fail_msg))
        if result.failures and fail_msg == result.failures[0][1]:
            result.first_reason_failed = (result.first_reason_failed or 0) + 1

    def _stop_on_failure(self, unit: _Pending, err: Exception) -> None:
        ref = unit.ref
        self.closed.set()
        self.strict_error = strict_error = _strict_error(ref, err)
        try:
            self._checked_flush()
        except Exception as flush_error:
            raise strict_error from flush_error
        if unit.priority or (ref in self.core.catalog.list_priority_units(self.into)):
            self.core.catalog.clear_priority_units(self.into, [ref])
        self._emit(committed=True)
        raise strict_error from err

    # -- the run -------------------------------------------------------------------------------------------------

    def execute(self) -> None:
        buf = self.buf
        settler = self.allowed.settler(
            self.accept, self.fail, self.result.notices, after_settle=self.after_settle
        )
        calls = _Calls(
            self.groups(),
            self.run_one,
            self.args.options.parallel,
            self.closed,
            live_priority_refs=self.live_priority_refs,
            has_pending_priority=self.has_pending_priority,
        )
        try:
            settler.run(calls)
        except BaseException as interrupted:
            if interrupted is self.strict_error:
                raise
            self.progress.draining = True
            # Finished calls are kept: settle them, then commit what was settled once.
            # Once a flush/commit fault occurred (`not flush_ok`), never settle or retry commits again;
            # `finally: calls.close()` still cancels unstarted futures and joins active workers cleanly.
            if self.flush_ok:
                with suppress(Exception):
                    settler.drain(calls)
            if self.flush_ok and (buf.pending or buf.failed_status or buf.pending_waiting):
                try:
                    self._checked_flush()
                except Exception as flush_error:
                    raise interrupted from flush_error
            raise
        finally:
            calls.close()
            self.result.stop_reason = settler.stop_reason
            _finish_usage(self.result, self.token_usage, self.args.max_cost)
        if self._needs_final_flush():
            self.flush(include_removed=True)
        self._emit(committed=True)
        if self.progress.stop_reason is not None:
            self.result.stop_reason = self.progress.stop_reason

    def _needs_final_flush(self) -> bool:
        buf = self.buf
        return bool(
            buf.pending
            or buf.failed_status
            or buf.pending_waiting
            or buf.pending_removed
            or (self.empty_source and self.args.rerun_reasons is None)
            or self.expected_target is None
            or not self.status_initialized
            or self._needs_meta_update(self.expected_target)
            or not (self.scopes_additions_written and self.scopes_tombstones_written)
        )


def run(
    core: Core,
    fn: Callable[..., Any] | Tool,
    *,
    over: str | SelectionLike,
    into: str,
    reference: SideInputs | None = None,
    columns: ColumnsSpec | None = None,
    settings: dict[str, Any] | None = None,
    flush_units: int | None = None,
    carry_columns: CarrySpec | None = None,
    meta_extra: Mapping[str, JsonValue] | None = None,
    options: RunOptions | None = None,
    strict: bool = True,
    recipe_sig: str | None = None,
    run_sig: str | None = None,
    using_sigs: Mapping[str, str] | None = None,
    source_sigs: Mapping[str, str] | None = None,
    rerun_reasons: Mapping[str, str] | None = None,
    session_hit: Callable[[str, str, dict[str, list[RowData]]], tuple[Any, Any, Any] | None] | None = None,
    invoke: Callable[[RowData, dict[str, list[RowData]]], Any] | None = None,
    invoke_batch: Callable[[list[RowData], list[dict[str, list[RowData]]]], Sequence[Any]] | None = None,
    batch: int | None = None,
    parallel: int = 1,
    rate_limit: float | None = None,
    split_on_error: bool | None = None,
    waiting_units: Sequence[str] | None = None,
    waiting_message: str | None = None,
    removed_refs: Sequence[str] | None = None,
    group_key_columns: Sequence[tuple[str, str]] | None = None,
    waiting_group_keys: Mapping[str, Mapping[str, Any]] | None = None,
    group_current_sql: str | None = None,
    using_layers: Sequence[str] | None = None,
    source_discriminator: bool = False,
    on_progress: Callable[[RunProgress], Any] | None = None,
    max_cost: float | None = None,
    scope_delta: ScopeDelta | None = None,
    _total_units: int | None = None,
    _reused_units: int = 0,
    _started_at: float | None = None,
    _worker_lock_held: bool = False,
) -> Summary:
    """Run a row tool over a pinned source or `Selection`. The caller can retry after a failure or interruption.

    With `batch`, each call gets up to that many units through `invoke_batch`, which gives one result per unit;
    with `parallel`, up to that many calls run at once. Results are checked and saved per unit, in selection order.
    """
    check_name(into, "output")
    _check_on_progress(on_progress)
    max_cost_dec = _check_max_cost(max_cost)
    started_at = monotonic() if _started_at is None else _started_at
    if flush_units is None:
        flush_units = FLUSH_UNITS
    if type(flush_units) is not int or flush_units < 1:
        raise LaceleafError("invalid_argument", "flush_units must be a positive integer")
    options = options or RunOptions(over=over, batch=batch, parallel=parallel, strict=strict,
                                    rate_limit=rate_limit, split_on_error=split_on_error)
    _check_call_args(options.batch, options.parallel, invoke_batch)
    plan = _ToolPlan.build(fn, columns, settings, reference, carry_columns)
    schema = _base_schema(plan)   # checked before the worker lock is taken
    layers = None if using_layers is None else tuple(str(u) for u in using_layers)
    eff_meta_extra: dict[str, JsonValue] | None = dict(meta_extra) if meta_extra else None
    if plan.tool.bindings is not None and (eff_meta_extra is None or "bindings" not in eff_meta_extra):
        eff_meta_extra = dict(eff_meta_extra or {})
        eff_meta_extra["bindings"] = plan.tool.bindings if plan.tool.bindings else None
    args = _RunArgs(
        over=over,
        into=into,
        flush_units=flush_units,
        recipe_sig=recipe_sig,
        run_sig=run_sig,
        using_sigs=using_sigs,
        source_sigs=source_sigs,
        rerun_reasons=rerun_reasons,
        session_hit=session_hit,
        invoke=invoke,
        invoke_batch=invoke_batch,
        options=options, gate=_rate_gate(options),
        waiting_units=waiting_units,
        waiting_message=waiting_message,
        removed_refs=removed_refs,
        group_key_columns=group_key_columns,
        waiting_group_keys=waiting_group_keys,
        group_current_sql=group_current_sql,
        using_layers=layers,
        source_discriminator=source_discriminator,
        on_progress=on_progress,
        max_cost=max_cost_dec,
        total_units=_total_units,
        reused_units=_reused_units,
        started_at=started_at,
        merged_meta=_merged_meta(
            eff_meta_extra,
            plan.carried,
            source_discriminator=source_discriminator,
            group_current_sql=group_current_sql,
            using_layers=layers,
        ),
        scope_delta=scope_delta,
        schema=schema,
    )
    result = Summary(into)
    is_selection = not isinstance(over, str)
    # Keep a Selection's revision handle alive for the entire run.
    _keep_handle = None if isinstance(over, str) else getattr(over, "handle", None)

    with (
        (nullcontext() if _worker_lock_held else core.catalog.worker_lock(layer=into)),
        _pinned_context(core, over) as source_rev,
        (core.catalog.read() if is_selection else nullcontext(source_rev)) as target_rev,
        _closing_journal(Journal(core.root, into)) as journal,
    ):
        result.notices = journal.open()
        _SavedRun(core, plan, args, source_rev=source_rev, target_rev=target_rev, journal=journal, result=result).execute()
    del _keep_handle
    return result


@dataclass(kw_only=True, slots=True)
class _PreviewRun:
    """One unsaved preview run: each settled unit goes to the caller's `on_accept` / `on_fail`, in selection order."""

    core: Core
    plan: _ToolPlan
    out: _Outputs
    coercers: Mapping[str, Callable[[object], Any]]
    source_rev: Any
    inputs: Any
    src_con: duckdb.DuckDBPyConnection | None
    result: Summary
    progress: _ProgressTracker
    closed: threading.Event
    token_usage: usage.Totals
    max_cost: Decimal | None
    allowed: _AllowedRefs
    call: Callable[[list[_Pending]], list[Any]]
    using_sigs: Mapping[str, str] | None
    source_discriminator: bool
    is_selection_target: bool
    options: RunOptions
    gate: _RateGate | None
    waiting: int
    on_accept: Callable[[_Pending, ValidatedUnit], None]
    on_fail: Callable[[_Pending, Exception], str | None]
    strict_error: LaceleafError | None = None

    def prepared(self) -> Iterator[_Pending]:
        for ref, (row, sides) in self.inputs:
            unit_using_sig = _using_sig_for(ref, sides, self.using_sigs)
            carried_vals = _resolve_carried_values(
                self.core,
                self.source_rev,
                self.src_con,
                ref,
                row,
                self.plan.carried,
                source_discriminator=self.source_discriminator,
            )
            unit_file, unit_page = _unit_location(ref, row, carried_vals)
            yield _Pending(ref, row, sides, "", unit_using_sig, carried_vals, unit_file, page=unit_page)

    def groups(self) -> Iterator[list[_Pending]]:
        group: list[_Pending] = []
        for unit in self.prepared():
            group.append(unit)
            if len(group) >= (self.options.batch or 1):
                yield group
                group = []
        if group:
            yield group

    def run_one(self, units: list[_Pending]) -> _Outcome:
        return _call_split(self.call, units, gate=self.gate, split=self.options.batch is not None and self.options.split_on_error,
                            strict=self.options.strict, closed=self.closed)

    def _emit(self) -> None:
        self.progress.emit(
            with_results=self.result.with_results,
            nothing_found=self.result.nothing_found,
            failed=self.result.failed,
            waiting=self.waiting,
            committed=False,
        )

    def fail(self, unit: _Pending, err: Exception) -> None:
        self.result.processed += 1
        self.result.failed += 1
        msg = self.on_fail(unit, err)
        if msg is not None and len(self.result.failures) < _MAX_FAILURES:
            self.result.failures.append((unit.ref, msg))
        if self.options.strict:
            self.closed.set()
            self.strict_error = _strict_error(unit.ref, err)
        self._emit()
        if self.strict_error is not None:
            raise self.strict_error from err

    def accept(self, unit: _Pending, raw: Any) -> None:
        out = self.out
        try:
            validated = validate_unit_results(
                self.core,
                unit,
                raw,
                allowed_refs_fn=self.allowed,
                coercers=self.coercers,
                output_names=out.names,
                cite_cols=out.cite_cols,
                doc_cols=self.plan.doc_cols,
                effective_default_cite=out.default_cite,
                effective_default_key=out.default_key,
                is_selection_target=self.is_selection_target,
            )
            self.on_accept(unit, validated)
        except Exception as err:
            self.fail(unit, err)
            return
        self.result.processed += 1
        if validated.records:
            self.result.with_results += 1
        else:
            self.result.nothing_found += 1
        self._emit()

    def execute(self) -> None:
        settler = self.allowed.settler(self.accept, self.fail, self.result.notices)
        calls = _Calls(self.groups(), self.run_one, self.options.parallel, self.closed)
        try:
            settler.run(calls)
        except BaseException as interrupted:
            if interrupted is self.strict_error:
                raise
            self.progress.draining = True
            with suppress(Exception):
                settler.drain(calls)
            raise
        finally:
            calls.close()
            self.result.stop_reason = settler.stop_reason
            _finish_usage(self.result, self.token_usage, self.max_cost)
        if not self.progress.emitted:
            self._emit()
        if self.progress.stop_reason is not None:
            self.result.stop_reason = self.progress.stop_reason


def run_preview(
    core: Core,
    fn: Callable[..., Any] | Tool,
    *,
    over: str | SelectionLike,
    reference: SideInputs | None = None,
    columns: ColumnsSpec | None = None,
    settings: dict[str, Any] | None = None,
    carry_columns: CarrySpec | None = None,
    options: RunOptions,
    using_sigs: Mapping[str, str] | None = None,
    invoke: Callable[[RowData, dict[str, list[RowData]]], Any] | None = None,
    invoke_batch: Callable[[list[RowData], list[dict[str, list[RowData]]]], Sequence[Any]] | None = None,
    is_selection_target: bool = False,
    source_discriminator: bool = False,
    on_accept: Callable[[_Pending, ValidatedUnit], None],
    on_fail: Callable[[_Pending, Exception], str | None],
    on_progress: Callable[[RunProgress], Any] | None = None,
    max_cost: float | None = None,
    _total_units: int | None = None,
    _reused_units: int = 0,
    _waiting_units: int = 0,
    _started_at: float | None = None,
) -> Summary:
    """Read-only execution loop for unsaved in-memory preview runs (zero disk/catalog writes).

    Streams inputs on a pinned revision, dispatches serial/parallel/batch calls via `_Calls` + `_call_split`,
    validates every unit's results through `validate_unit_results`, and hands each
    settled unit to `on_accept` / `on_fail` in deterministic selection order.
    """
    _check_on_progress(on_progress)
    max_cost_dec = _check_max_cost(max_cost)
    started_at = monotonic() if _started_at is None else _started_at
    _check_call_args(options.batch, options.parallel, invoke_batch)
    plan = _ToolPlan.build(fn, columns, settings, reference, carry_columns)
    out = plan.outputs(None)
    coercers = result_coercers(plan.tool.columns)
    result = Summary(PREVIEW_LAYER)
    _keep_handle = None if isinstance(over, str) else getattr(over, "handle", None)

    with _pinned_context(core, over) as source_rev:
        inputs = (
            _input_windows(core, source_rev, over, plan.references, FETCH_ROWS)
            if isinstance(over, str)
            else _selection_windows(over, source_rev, plan.references, FETCH_ROWS)
        )
        closed = threading.Event()
        token_usage = usage.Totals(max_cost=max_cost_dec, on_cost_limit=closed.set)
        progress = _ProgressTracker(
            on_progress,
            layer=None,
            total=_resolve_progress_total(
                core, source_rev, over, using_sigs, _total_units, enabled=on_progress is not None
            ),
            reused=_reused_units,
            started_at=started_at,
            notices=result.notices,
            closed=closed,
        )
        _PreviewRun(
            core=core,
            plan=plan,
            out=out,
            coercers=coercers,
            source_rev=source_rev,
            inputs=inputs,
            src_con=None if isinstance(over, str) else over.con,
            result=result,
            progress=progress,
            closed=closed,
            token_usage=token_usage,
            max_cost=max_cost_dec,
            allowed=_AllowedRefs(
                core,
                source_rev,
                plan.references,
                _CiteScope(tuple(out.cite_cols), tuple(plan.doc_cols), is_selection_target),
            ),
            call=_unit_caller(
                plan.tool,
                invoke=invoke,
                invoke_batch=invoke_batch,
                batch=options.batch,
                journal=None,
                token_usage=token_usage,
            ),
            using_sigs=using_sigs,
            source_discriminator=source_discriminator,
            is_selection_target=is_selection_target,
            options=options, gate=_rate_gate(options),
            waiting=_waiting_units,
            on_accept=on_accept,
            on_fail=on_fail,
        ).execute()
    del _keep_handle
    return result
