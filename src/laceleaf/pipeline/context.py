"""Runtime context, unit construction, reference row/evidence caching, results, and SessionCache.

Holds the read-only per-run execution context (`_RunContext`), bounded in-memory preview cache
(`SessionCache`), unit/selection builders (`_build_units_for_refs`, `_SelectionMembers`,
`_build_unit_callbacks`), result value objects (`Summary`, `Preview`), and tracked-global
mutation warnings shared across saved and unsaved runs.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime
import html
import json
import operator
import sys
import threading
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import FrameType, MappingProxyType
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow as pa

from ..citations import _citation_to_record, is_synthetic_unit_ref
from ..core.engine import duckdb_evidence_ref, duckdb_ref, public_kind
from ..core.spec import Tool
from ..errors import LaceleafError
from ..schema import POINT_ARROW_TYPE, POINT_DUCK_TYPE, duck_to_arrow, lit, q
from ..storage.handles import _relation
from ..storage.refs import page_ref, parse_chunk, parse_file_unit, parse_region
from ..storage.status_sql import stage_published_layer
from ..units import (
    _ROW_SYSTEM_FIELDS,
    Batch,
    Chunk,
    Citation,
    Clip,
    Document,
    File,
    Page,
    PluginUnit,
    Point,
    Region,
    Result,
    Row,
    Selection,
    Shape,
    Unit,
    display,
    schema_text_fields,
)
from ..units.display import DEFAULT_SHOW_LIMIT
from . import unit_build, usage
from .engine import _corrupt_file_error
from .inputs import _owner_of_ref
from .plan import RunSpec, members_sql, notice_lines, rerun_text
from .results import FETCH_ROWS, collect_results, group_by_unit

if TYPE_CHECKING:
    from ..bucket import Bucket

PREVIEW_LAYER = "(preview)"    # the layer name a preview's summary prints
DEFAULT_SESSION_CACHE_LIMIT: int = 256

type CacheKey = tuple[str, str, str, str, str, str]  # (unit_ref, made_by, tool_code, run_sig, using_sig, source_sig)


def failure_message(unit: Unit, message: str) -> str:
    if isinstance(unit, Selection) and unit.keys:
        return f"{json.dumps(dict(unit.keys), default=str, ensure_ascii=False)}: {message}"
    return message


def first_failure_line(
    failures: Sequence[tuple[str | None, str]], failed: int, where: str, same: int | None = None
) -> str:
    """`first failure: <reason> (N units; see <where>)` after a newline, or "" when nothing failed.

    `same` counts the failures with the first reason; without it they are counted in `failures`, which must then
    hold every failure.
    """
    if not failures:
        return ""
    reason = failures[0][1]
    if same is None:
        same = sum(1 for _, msg in failures if msg == reason)
    count = f"{same} unit{'s' if same != 1 else ''}" if same == failed else f"{same} of {failed} failed units"
    head = reason.strip().splitlines()[0] if reason.strip() else reason
    return f"\nfirst failure: {head} ({count}; see {where})"


@dataclass
class Summary:
    layer: str
    processed: int = 0
    with_results: int = 0
    nothing_found: int = 0
    failed: int = 0
    reused: int = 0
    waiting: int = 0
    rerun: dict[str, int] = field(default_factory=dict)   # of `processed`: units whose results were replaced, by why
    removed: int = 0   # units that left the selection
    dropped: int = 0   # units called but not saved, because their input changed before the run committed them
    failures: list[tuple[str | None, str]] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    reused_from_preview: int = 0
    usage: dict[str, dict[str, int | float]] = field(default_factory=dict)   # model -> tokens_in / tokens_out / cost, as reported
    cost: float | None = None   # sum of provider-reported costs across this run, or None when none reported
    cost_limit_reached: bool = False
    stop_reason: str | None = None
    first_reason_failed: int | None = None   # failures with the first failure's reason, counted past MAX_FAILURES

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable dict summarizing the completed run."""
        return {
            "layer": self.layer,
            "processed": self.processed,
            "with_results": self.with_results,
            "nothing_found": self.nothing_found,
            "failed": self.failed,
            "reused": self.reused,
            "waiting": self.waiting,
            "rerun": dict(self.rerun),
            "removed": self.removed,
            "dropped": self.dropped,
            "failures": [[ref, msg] for ref, msg in self.failures],
            "notices": list(self.notices),
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "reused_from_preview": self.reused_from_preview,
            "usage": {model: dict(counts) for model, counts in self.usage.items()},
            "cost": self.cost,
            "cost_limit_reached": self.cost_limit_reached,
        }

    @property
    def stopped(self) -> bool:
        return self.stop_reason is not None

    def raise_for_failures(self) -> None:
        """Raise `LaceleafError('run_failed', ...)` if any unit failed in this run."""
        if not self.failures:
            return
        first_ref, first_msg = self.failures[0]
        head = f"{first_ref}: {first_msg}" if first_ref is not None else first_msg
        more = f" (+{self.failed - 1} more)" if self.failed > 1 else ""
        raise LaceleafError("run_failed", f"{head}{more}")

    def __str__(self) -> str:
        where = ".failures" if self.layer == PREVIEW_LAYER else "b.errors()"
        usage_line = usage.text(self.usage)
        cost_line = f"cost: {usage.format_cost(self.cost)}" if self.cost is not None else ""
        return (
            self._head() + first_failure_line(self.failures, self.failed, where, self.first_reason_failed)
            + (f"\n{usage_line}" if usage_line else "")
            + (f"\n{cost_line}" if cost_line else "")
            + notice_lines(self.notices)
        )

    def _from_preview(self) -> str:
        return f" ({self.reused_from_preview} from preview)" if self.reused_from_preview else ""

    def _head(self) -> str:
        parts = [
            f"{self.processed} processed ({self.with_results} with results, {self.nothing_found} nothing found, "
            f"{self.failed} failed)",
            *rerun_text(self.rerun), f"{self.reused} reused{self._from_preview()}", f"{self.waiting} waiting",
        ]
        if self.removed:
            parts.append(f"{self.removed} removed (left the selection)")
        if self.dropped:
            parts.append(f"{self.dropped} dropped (input changed during the run)")
        return f"{self.layer}: {', '.join(parts)}"

    def _repr_html_(self) -> str:
        parts = [f"<div class='laceleaf-summary'><strong>{html.escape(self._head())}</strong>"]
        usage_line = usage.text(self.usage)
        if usage_line:
            parts.append(f"<div>{html.escape(usage_line)}</div>")
        if self.cost is not None:
            parts.append(f"<div>{html.escape(f'cost: {usage.format_cost(self.cost)}')}</div>")
        if self.notices:
            items = "".join(f"<li>{html.escape(n)}</li>" for n in self.notices)
            parts.append(f"<ul>{items}</ul>")
        if self.failures:
            items = "".join(
                f"<li>{html.escape(f'{ref}: {msg}' if ref is not None else msg)}</li>"
                for ref, msg in self.failures[:10]
            )
            parts.append(f"<ul>{items}</ul>")
        parts.append("</div>")
        return "".join(parts)


def _point_cols_from_arrow(schema: pa.Schema) -> tuple[frozenset[str], frozenset[str]]:
    pts: set[str] = set()
    pt_lists: set[str] = set()
    for fld in schema:
        t = fld.type
        if t == POINT_ARROW_TYPE:
            pts.add(fld.name)
        elif (
            pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t)
        ) and t.value_type == POINT_ARROW_TYPE:
            pt_lists.add(fld.name)
    return frozenset(pts), frozenset(pt_lists)


def _point_cols_from_duck_types(col_types: Mapping[str, str]) -> tuple[frozenset[str], frozenset[str]]:
    pts: set[str] = set()
    pt_lists: set[str] = set()
    point_list_duck = f"{POINT_DUCK_TYPE}[]"
    for col, dtype in col_types.items():
        if dtype == POINT_DUCK_TYPE:
            pts.add(col)
        elif dtype == point_list_duck:
            pt_lists.add(col)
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


def _hydrate_point_cell(
    col: str, val: Any, point_cols: frozenset[str], point_list_cols: frozenset[str]
) -> Any:
    if val is None:
        return None
    if col in point_cols:
        return _hydrate_point_scalar(val)
    if col in point_list_cols and isinstance(val, list):
        return [None if item is None else _hydrate_point_scalar(item) for item in val]
    return val


def _hydrate_records_points(
    rows: list[dict[str, Any]],
    point_cols: frozenset[str],
    point_list_cols: frozenset[str],
) -> list[dict[str, Any]]:
    if not rows or (not point_cols and not point_list_cols):
        return rows
    for rec in rows:
        for col in point_cols:
            if col in rec and rec[col] is not None:
                rec[col] = _hydrate_point_scalar(rec[col])
        for col in point_list_cols:
            val = rec.get(col)
            if isinstance(val, list):
                rec[col] = [None if item is None else _hydrate_point_scalar(item) for item in val]
    return rows


def _snapshot_value(value: Any) -> Any:
    if isinstance(value, (Citation, Document)) or value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    if type(value) is Result:
        copied = Result({k: _snapshot_value(v) for k, v in value.items()})
        copied.unit_ref = value.unit_ref
        return copied
    if isinstance(value, dict):
        return {k: _snapshot_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_snapshot_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_value(v) for v in value)
    return value


@dataclass(frozen=True, slots=True)
class _CachedUnit:
    cites: list[Citation]
    display_rows: list[dict[str, Any]]
    ran_at: datetime.datetime
    usage: Any = None   # what the preview's call reported for the unit, for the status row it is promoted to
    raw_rows: list[dict[str, Any]] = field(default_factory=list)


class SessionCache:
    """Bounded per-bucket in-memory cache of unsaved per-unit runs, pinned while their Preview stays live.

    All operations are O(1) amortized: pinned keys live in per-owner sets, and unpinned keys sit in a
    dedicated LRU OrderedDict so uncapped runs never scan pinned entries during eviction.
    """

    limit: int
    _entries: dict[CacheKey, _CachedUnit]
    _unpinned: OrderedDict[CacheKey, None]
    _pins: dict[int, set[CacheKey]]
    _pin_counts: dict[CacheKey, int]
    _next_token: int

    def __init__(self, limit: int = DEFAULT_SESSION_CACHE_LIMIT) -> None:
        self._lock = threading.RLock()
        self.limit = limit
        self._entries = {}
        self._unpinned = OrderedDict()
        self._pins = {}
        self._pin_counts = {}
        self._next_token = 1

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries

    def set_limit(self, limit: int) -> None:
        with self._lock:
            self.limit = limit
            self._evict()

    def get(self, key: CacheKey) -> _CachedUnit | None:
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None and key in self._unpinned:
                self._unpinned.move_to_end(key)
            return hit

    def put(self, key: CacheKey, entry: _CachedUnit, *, pin_token: int | None = None) -> None:
        with self._lock:
            self._entries[key] = entry
            if pin_token is not None:
                self.add_pin(pin_token, key)
            elif self._pin_counts.get(key, 0) == 0:
                self._unpinned[key] = None
                self._unpinned.move_to_end(key)
                self._evict()

    def begin_pin(self) -> int:
        with self._lock:
            token = self._next_token
            self._next_token += 1
            self._pins[token] = set()
            return token

    def add_pin(self, token: int, key: CacheKey) -> None:
        with self._lock:
            keys = self._pins.setdefault(token, set())
            if key not in keys:
                keys.add(key)
                self._pin_counts[key] = self._pin_counts.get(key, 0) + 1
                self._unpinned.pop(key, None)

    def bind_pin(self, token: int, owner: Any) -> None:
        with self._lock:
            if not self._pins.get(token):
                self._pins.pop(token, None)
                return
        weakref.finalize(owner, self._unpin, token)

    def release_pin(self, token: int) -> None:
        self._unpin(token)

    def _unpin(self, token: int) -> None:
        with self._lock:
            keys = self._pins.pop(token, None)
            if not keys:
                return
            for key in keys:
                rem = self._pin_counts.get(key, 0) - 1
                if rem <= 0:
                    self._pin_counts.pop(key, None)
                    if key in self._entries:
                        self._unpinned[key] = None
                        self._unpinned.move_to_end(key)
                else:
                    self._pin_counts[key] = rem
            self._evict()

    def _evict(self) -> None:
        with self._lock:
            while len(self._unpinned) > self.limit:
                key, _ = self._unpinned.popitem(last=False)
                self._entries.pop(key, None)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class Preview:
    """In-memory results from an unsaved `selection.run(tool)` call. Nothing is written to the bucket."""

    rows: list[dict[str, Any]]
    columns: list[tuple[str, str]]
    failures: list[tuple[str | None, str]] = field(default_factory=list)
    processed: int = 0
    reused: int = 0
    waiting: int = 0
    notices: list[str] = field(default_factory=list)
    with_results: int = 0
    nothing_found: int = 0
    usage: dict[str, dict[str, int | float]] = field(default_factory=dict)   # model -> tokens_in / tokens_out / cost, as reported
    cost: float | None = None
    cost_limit_reached: bool = False
    stop_reason: str | None = None
    failed_count: int | None = None
    # resolves the rows' citations at the run's revision for as long as this preview lives
    _reader: Any = field(default=None, repr=False, compare=False)

    @property
    def summary(self) -> Summary:
        """Unified `Summary` view matching `Relation.summary` from saved `.run(..., into=...)` calls."""
        return Summary(
            layer=PREVIEW_LAYER,
            processed=self.processed,
            with_results=self.with_results,
            nothing_found=self.nothing_found,
            failed=self.failed_count if self.failed_count is not None else len(self.failures),
            stop_reason=self.stop_reason,
            reused=self.reused,
            waiting=self.waiting,
            failures=list(self.failures),
            notices=list(self.notices),
            usage={model: dict(counts) for model, counts in self.usage.items()},
            cost=self.cost,
            cost_limit_reached=self.cost_limit_reached,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]

    def __str__(self) -> str:
        n_res = len(self.rows)
        res_word = "result" if n_res == 1 else "results"
        unit_word = "unit" if self.processed == 1 else "units"
        extras: list[str] = []
        failed = self.failed_count if self.failed_count is not None else len(self.failures)
        if failed:
            extras.append(f"{failed} failed")
        if self.waiting:
            extras.append(f"{self.waiting} waiting")
        tail = f", {', '.join(extras)}" if extras else ""
        line = f"preview: {n_res} {res_word}, not saved · {self.processed} {unit_word} processed, {self.reused} reused{tail}"
        usage_line = usage.text(self.usage)
        cost_line = f"cost: {usage.format_cost(self.cost)}" if self.cost is not None else ""
        return (
            line + first_failure_line(self.failures, failed, ".failures")
            + (f"\n{usage_line}" if usage_line else "")
            + (f"\n{cost_line}" if cost_line else "")
            + notice_lines(self.notices)
        )

    def show(self, *, limit: int = DEFAULT_SHOW_LIMIT, **kwargs: Any) -> Any:
        """Render these in-memory results via the registered renderer or built-in fallback."""
        return display.show_run_result(self, limit=limit, **kwargs)

    def _repr_html_(self) -> str:
        return display.as_display_view(self.show()).markup


def _cache_key(spec: RunSpec, unit_ref: str, using_sig: str, source_sig: str) -> CacheKey:
    return (unit_ref, spec.tool.name, spec.tool.code, spec.run_sig, using_sig, source_sig)


def _register_unsaved_cite(bucket: Bucket, citation: Citation) -> None:
    if not is_synthetic_unit_ref(citation.ref):
        bucket.core._unsaved_cites[citation.ref] = _citation_to_record(citation)


def _unsaved_home_desc(spec: RunSpec, ref: str) -> tuple[str, Any]:
    """Resolve `(home_name, descriptor_or_None)` for `ref` on `spec.source.rev` (fallback `spec.relations`)."""
    rels = spec.source.rev.relations if spec.source is not None else spec.relations
    prefix = ref.partition(":")[0]
    if prefix in rels:
        if prefix.startswith("_files__"):
            pub = prefix[len("_files__"):]
            if pub in rels and public_kind(rels[pub]) == "collection":
                return pub, rels[pub]
        return prefix, rels[prefix]
    for h in spec.homes:
        if h in rels and prefix in (h, f"_files__{h}"):
            return h, rels[h]
    return prefix, None


def _shape_excluded_text_fields(desc: Any) -> tuple[str, ...]:
    """Columns excluded from inferred `Row.cite()` text fields (never excludes other tables' keys on views)."""
    if desc is None:
        return ()
    if desc.policy == "view":
        return tuple(desc.cite_columns)
    return (
        *desc.cite_columns,
        *desc.keys,
        *(k for k, _ in (desc.meta.get("source_keys") or ())),
    )


_KEY_NEEDS_QUERY: object = object()


class _PinnedReader:
    """The bucket's core as seen at a run's pinned revision: what a citation made inside the run resolves its
    chain, page and highlights through, the way a citation from `b.read` resolves through the bucket's core.
    Reads take pooled cursors at that revision, so tool threads never share a connection."""

    __slots__ = ("_core", "_rev", "_done", "__weakref__")

    def __init__(self, core: Any, rev: Any) -> None:
        self._core, self._rev, self._done = core, rev, False

    @property
    def _closed(self) -> bool:
        return self._done or bool(self._core._closed)

    def _read_rev(self) -> contextlib.AbstractContextManager[Any]:
        return contextlib.nullcontext(self._rev)

    def __getattr__(self, name: str) -> Any:
        if name == "core":
            raise AttributeError(name)
        return getattr(self._core, name)


def _run_rev(spec: RunSpec) -> Any:
    """The revision a run reads its source at."""
    return spec.source.rev if spec.source is not None else (spec.pin.rev if spec.pin is not None else None)


def _resolve_preview_cites(core: Any, rev: Any, rows: Sequence[dict[str, Any]]) -> _PinnedReader | None:
    """Point this bucket's citations in a preview's `rows` (made in this run or reused from an earlier preview) at a
    reader at the run's revision `rev`, and return it for the preview to hold. The reader keeps a catalog pin on that
    revision while it lives, so `b.gc()` keeps the parts it reads; it is only made when some citation needs it.
    Citations read through a live bucket or from another bucket keep their own reader. Returns None, leaving the rows
    as they are, when no citation needs a reader or the bucket has moved past `rev` (the catalog can only pin its head)."""
    bucket_id = core.bucket_id

    def needs(c: Any) -> bool:
        if not isinstance(c, Citation) or c._bucket_id not in (None, bucket_id):
            return False
        live = c._bucket() if c._bucket is not None else None
        return live is None or isinstance(live, _PinnedReader)

    cells = [
        (row, key, value)
        for row in rows
        for key, value in row.items()
        if (any(needs(c) for c in value) if isinstance(value, list) else needs(value))
    ]
    if not cells:
        return None
    pin = core._read_rev()
    head = pin.__enter__()
    if head.revision != rev.revision:
        pin.__exit__(None, None, None)
        return None
    reader = _PinnedReader(core, head)
    weakref.finalize(reader, pin.__exit__, None, None, None)
    ref = weakref.ref(reader)
    for row, key, value in cells:
        if isinstance(value, list):
            row[key] = [dataclasses.replace(c, _bucket=ref) if needs(c) else c for c in value]
        else:
            row[key] = dataclasses.replace(value, _bucket=ref)
    return reader


@dataclass(frozen=True, slots=True)
class _RefRowCacheEntry:
    """Immutable per-run cached reference slice with O(1) `unit_ref` index."""

    shape: Shape
    refs: tuple[str, ...]
    values: tuple[tuple[Any, ...], ...]
    by_ref: dict[str, int]
    has_mutable: bool = True


_EMPTY_REF_ENTRY = _RefRowCacheEntry(
    shape=Shape("", [], ()),
    refs=(),
    values=(),
    by_ref={},
    has_mutable=False,
)


def _is_cacheable_key(val: Any) -> bool:
    """Return True if `val` can safely key a per-run keyed reference cache entry."""
    try:
        # Reject non-reflexive keys such as float/Decimal NaN or numpy NaT.
        if operator.ne(val, val):
            return False
        hash(val)
    except Exception:
        return False
    return True


def _schema_has_mutable(schema: pa.Schema) -> bool:
    return any(
        pa.types.is_nested(field.type)
        or pa.types.is_dictionary(field.type)
        or isinstance(field.type, pa.ExtensionType)
        for field in schema
        if field.name != "unit_ref"
    )


class _RunContext:
    """Thread-safe read-only runtime context attached to units during saved and unsaved runs.

    Reads references at the selection's revision, keyed by the unit's bound selection row (bound per thread
    for `parallel=`), reusing keyed side-input rows already batch-joined per window by `run.inputs`.
    """

    def __init__(self, bucket: Bucket, spec: RunSpec) -> None:
        self.bucket = bucket
        self.spec = spec
        shown = spec.signed_names
        self.using = [shown.get(u, u) for u in spec.using]
        self.using_layers = list(spec.using)
        self.reference_layers = list(spec.reference_names)
        self.selection = spec.selection
        self.input_names = tuple(spec.named_inputs().values())
        self._shown = {n: shown[n] for n in spec.reference_names if n in shown}
        self._physical = {v: k for k, v in self._shown.items()}
        self.reference_keys = dict(spec.reference_keys)
        self._lock = threading.Lock()
        # Unit builders for ordinary calls and streamed selection members share the pinned source connection.
        self._build_lock = threading.Lock()
        self._ref_cache_lock = threading.Lock()
        self._local = threading.local()
        self._cursors: list[duckdb.DuckDBPyConnection] = []
        self._ref_has_unit_ref: dict[str, bool] = {}
        self._ref_cols: dict[str, tuple[str, ...]] = {}
        self._ref_meta: dict[str, tuple[Shape, Callable[[Mapping[str, Any]], tuple[Any, ...]], bool]] = {}
        self._ref_row_cache: dict[Any, _RefRowCacheEntry] = {}
        self._ref_ev_cache: dict[str, dict[str, tuple[str, ...]]] = {}
        self._ref_ev_locks: dict[str, threading.Lock] = {}
        rev = _run_rev(spec)
        self.resolver = _PinnedReader(bucket.core, rev) if rev is not None else None
        self.using_schemas: list[pa.Schema] = []
        for u in spec.using:
            desc = spec.relations.get(u)
            if desc is not None:
                fields = [("unit_ref", pa.string()), *((c, duck_to_arrow(t)) for c, t in desc.schema)]
                self.using_schemas.append(pa.schema(fields))
            else:
                self.using_schemas.append(pa.schema([]))

    def _cursor(self) -> duckdb.DuckDBPyConnection:
        cur = getattr(self._local, "cursor", None)
        if cur is None:
            assert self.spec.pin is not None and self.spec.pin.con is not None
            with self._lock:
                cur = self.spec.pin.con.cursor()
                self._cursors.append(cur)
            self._local.cursor = cur
        return cur

    def bind(
        self,
        rows: Sequence[Mapping[str, Any]],
        sides: Sequence[Mapping[str, list[dict[str, Any]]]] | None = None,
    ) -> None:
        self._local.rows = {row["unit_ref"]: row for row in rows}
        self._local.sides = (
            {row["unit_ref"]: side for row, side in zip(rows, sides, strict=True)}
            if sides is not None
            else {}
        )
        self._local.side_entries = {}

    def close(self) -> None:
        if self.resolver is not None:
            self.resolver._done = True
        with self._lock:
            for cur in self._cursors:
                with contextlib.suppress(Exception):
                    cur.close()
            self._cursors.clear()
            self._ref_has_unit_ref.clear()
            self._ref_cols.clear()
            self._ref_meta.clear()
            self._ref_row_cache.clear()
            self._ref_ev_cache.clear()
            self._ref_ev_locks.clear()

    def note_cite(self, citation: Citation) -> None:
        # Unsaved citations are registered atomically on unit acceptance after validation passes.
        _ = citation

    def _physical_ref(self, name: str) -> str:
        phys = self._physical.get(name, name)
        if phys not in self.reference_layers:
            raise KeyError(name)
        return phys

    _FILE_UNIT_ATTRS: frozenset[str] = frozenset({
        "file", "page_count", "duration", "added_at", "error", "kind", "mime",
    })
    _UNIT_KEY_ATTRS: dict[type[Unit], dict[str, str]] = {
        File: {"unit_ref": "ref", **{a: a for a in _FILE_UNIT_ATTRS}},
        Page: {"file": "file", "page_count": "page_count"},
        Clip: {"file": "file", "duration": "file_duration"},
        PluginUnit: {"file": "file"},
        Region: {"file": "file", "page": "page", "x0": "x0", "y0": "y0", "x1": "x1", "y1": "y1"},
    }

    def _ref_key_in_memory(self, unit: Unit, left_col: str) -> Any:
        row = getattr(self._local, "rows", {}).get(unit.ref)
        if row is not None and left_col in row:
            return row[left_col]
        if isinstance(unit, Selection):
            return unit.keys.get(left_col)
        if isinstance(unit, Row):
            return unit.get(left_col, None)
        if isinstance(unit, Chunk):
            return unit.keys.get(left_col, _KEY_NEEDS_QUERY)
        if isinstance(unit, PluginUnit) and left_col in unit.data:
            return unit.data[left_col]
        attr = self._UNIT_KEY_ATTRS.get(type(unit), {}).get(left_col)
        return getattr(unit, attr) if attr is not None else _KEY_NEEDS_QUERY

    def _ref_key_from_store(self, unit: Unit, left_col: str) -> Any:
        rev = (
            self.spec.source.rev
            if self.spec.source is not None
            else (self.spec.pin.rev if self.spec.pin is not None else None)
        )
        if rev is None:
            return None
        home, owner_ref = _owner_of_ref(unit.ref, rev.relations)
        if home is None:
            return None
        desc = rev.relations.get(home)
        if desc is None or public_kind(desc) not in ("table", "layer", "collection"):
            return None
        with self.bucket.core._read_cursor(rev, targets=[home]) as cur:
            rows = cur.execute(
                f"SELECT {q(left_col)} FROM {duckdb_ref(home, desc)} WHERE unit_ref = ? LIMIT 1",
                [owner_ref],
            ).fetchall()
        return rows[0][0] if rows else None

    def _ref_key_value(self, unit: Unit, phys: str) -> Any:
        left_col = self.reference_keys[phys][0]
        val = self._ref_key_in_memory(unit, left_col)
        return self._ref_key_from_store(unit, left_col) if val is _KEY_NEEDS_QUERY else val

    def _ref_sql_for(self, unit: Unit | None, phys: str, *, key_order: bool = False) -> tuple[str, list[Any]]:
        desc = self.spec.relations.get(phys)
        base = duckdb_ref(phys, desc)
        sql: str
        params: list[Any]
        if unit is not None and phys in self.reference_keys:
            _, right_col = self.reference_keys[phys]
            val = self._ref_key_value(unit, phys)
            if val is None:
                return f"SELECT * FROM {base} WHERE false", []
            sql, params = f"SELECT * FROM {base} WHERE {q(right_col)} = ?", [val]
        else:
            sql, params = f"SELECT * FROM {base}", []
        if (key_order or self._shown.get(phys, phys) in self.input_names) and desc is not None and desc.keys:
            sql += " ORDER BY " + ", ".join(map(q, desc.keys))
        return sql, params

    @property
    def reference(self) -> Mapping[str, Any]:
        return self.reference_for(None)

    def reference_for(self, unit: Unit | None) -> Mapping[str, Any]:
        cur = self._cursor()
        out: dict[str, Any] = {}
        for phys in self.reference_layers:
            sql, params = self._ref_sql_for(unit, phys)
            rel = cur.sql(sql, params=params) if params else cur.sql(sql)
            out[self._shown.get(phys, phys)] = _relation(rel, self.bucket, rev_handle=self.spec.pin)
        return MappingProxyType(out)

    def _ref_columns(self, phys: str) -> tuple[str, ...]:
        cols = self._ref_cols.get(phys)
        if cols is None:
            desc = self.spec.relations.get(phys)
            cols = tuple(self._cursor().sql(f"SELECT * FROM {duckdb_ref(phys, desc)}").columns)
            self._ref_cols[phys] = cols
        return cols

    def _ensure_ref_has_unit_ref(self, phys: str, name: str) -> None:
        has_ref = self._ref_has_unit_ref.get(phys)
        if has_ref is None:
            with self._ref_cache_lock:
                has_ref = self._ref_has_unit_ref.get(phys)
                if has_ref is None:
                    desc = self.spec.relations.get(phys)
                    if desc is not None and desc.policy != "view":
                        has_ref = True
                    elif desc is not None and desc.meta.get("has_unit_ref") is not None:
                        has_ref = bool(desc.meta["has_unit_ref"])
                    else:
                        has_ref = "unit_ref" in self._ref_columns(phys)
                    self._ref_has_unit_ref[phys] = has_ref
        if not has_ref:
            raise LaceleafError("no_unit_ref", f"declared reference {name!r} has no unit_ref column")

    def _ref_shape(self, phys: str, schema: pa.Schema, cols: list[str]) -> tuple[Shape, bool]:
        desc = self.spec.relations.get(phys)
        cite_cols = tuple(desc.cite_columns) if desc is not None else ()
        exclude = _shape_excluded_text_fields(desc)
        text_fields = schema_text_fields(schema, cols, exclude=exclude)
        return Shape(phys, cols, cite_cols, text_fields=text_fields), _schema_has_mutable(schema)

    @staticmethod
    def _finalize_ref_entry(
        shape: Shape,
        has_mutable: bool,
        items: Iterable[tuple[Any, tuple[Any, ...]]],
    ) -> _RefRowCacheEntry:
        refs_list: list[str] = []
        values_list: list[tuple[Any, ...]] = []
        by_ref: dict[str, int] = {}
        for i, (raw_ref, vals) in enumerate(items):
            ref_str = str(raw_ref)
            refs_list.append(ref_str)
            values_list.append(vals)
            if raw_ref is not None:
                by_ref.setdefault(ref_str, i)
        if not refs_list:
            return _EMPTY_REF_ENTRY
        return _RefRowCacheEntry(
            shape=shape,
            refs=tuple(refs_list),
            values=tuple(values_list),
            by_ref=by_ref,
            has_mutable=has_mutable,
        )

    def _load_ref_entry(
        self,
        phys: str,
        name: str,
        *,
        val: Any = None,
        keyed: bool = False,
        key_order: bool = False,
    ) -> _RefRowCacheEntry:
        shown = self._shown.get(phys, phys)
        desc = self.spec.relations.get(phys)
        rel = self.reference[shown]
        if keyed:
            _, right_col = self.reference_keys[phys]
            rel = rel.filter(duckdb.ColumnExpression(right_col) == duckdb.ConstantExpression(val))
        if (key_order or (keyed and shown in self.input_names)) and desc is not None and desc.keys:
            rel = rel.order(", ".join(map(q, desc.keys)))
        tbl = rel.to_arrow_table()
        if "unit_ref" not in tbl.schema.names:
            raise LaceleafError("no_unit_ref", f"declared reference {name!r} has no unit_ref column")
        pt_cols, pt_list_cols = _point_cols_from_arrow(tbl.schema)
        py_cols = {c: tbl.column(c).to_pylist() for c in tbl.schema.names}
        for col in pt_cols:
            if col in py_cols:
                py_cols[col] = [None if v is None else _hydrate_point_scalar(v) for v in py_cols[col]]
        for col in pt_list_cols:
            if col in py_cols:
                py_cols[col] = [
                    None if v is None else [None if item is None else _hydrate_point_scalar(item) for item in v]
                    for v in py_cols[col]
                ]
        raw_refs = py_cols.pop("unit_ref")
        cols = list(py_cols)
        shape, has_mutable = self._ref_shape(phys, tbl.schema, cols)
        values: Iterable[tuple[Any, ...]] = zip(*py_cols.values(), strict=True) if cols else [()] * len(raw_refs)
        return self._finalize_ref_entry(shape, has_mutable, zip(raw_refs, values, strict=True))

    def _ref_shape_meta(
        self, phys: str, name: str
    ) -> tuple[Shape, Callable[[Mapping[str, Any]], tuple[Any, ...]], bool]:
        meta = self._ref_meta.get(phys)
        if meta is None:
            with self._ref_cache_lock:
                meta = self._ref_meta.get(phys)
                if meta is None:
                    desc = self.spec.relations.get(phys)
                    schema = self._cursor().sql(f"SELECT * FROM {duckdb_ref(phys, desc)} LIMIT 0").to_arrow_table().schema
                    if "unit_ref" not in schema.names:
                        self._ref_has_unit_ref[phys] = False
                        raise LaceleafError("no_unit_ref", f"declared reference {name!r} has no unit_ref column")
                    self._ref_has_unit_ref[phys] = True
                    cols = [c for c in schema.names if c != "unit_ref"]
                    pt_cols, pt_list_cols = _point_cols_from_arrow(schema)
                    shape, has_mutable = self._ref_shape(phys, schema, cols)
                    getter: Callable[[Mapping[str, Any]], tuple[Any, ...]]
                    if not cols:
                        def _empty(_r: Mapping[str, Any]) -> tuple[Any, ...]:
                            return ()
                        getter = _empty
                    elif pt_cols or pt_list_cols:
                        def _with_points(
                            r: Mapping[str, Any],
                            _cols: tuple[str, ...] = tuple(cols),
                            _pts: frozenset[str] = pt_cols,
                            _pt_lists: frozenset[str] = pt_list_cols,
                        ) -> tuple[Any, ...]:
                            return tuple(_hydrate_point_cell(c, r[c], _pts, _pt_lists) for c in _cols)
                        getter = _with_points
                    elif len(cols) == 1:
                        c0 = cols[0]
                        def _one(r: Mapping[str, Any]) -> tuple[Any, ...]:
                            return (r[c0],)
                        getter = _one
                    else:
                        getter = operator.itemgetter(*cols)
                    meta = (shape, getter, has_mutable)
                    self._ref_meta[phys] = meta
        return meta

    def _entry_from_side_rows(
        self,
        phys: str,
        name: str,
        side_rows: Sequence[Mapping[str, Any]],
        *,
        ordered: bool,
    ) -> _RefRowCacheEntry:
        if not side_rows:
            return _EMPTY_REF_ENTRY
        shape, getter, has_mutable = self._ref_shape_meta(phys, name)
        rows_iter: Sequence[Mapping[str, Any]] = side_rows
        if len(side_rows) > 1 and ordered:
            desc = self.spec.relations.get(phys)
            if desc is not None and desc.keys:
                keys = desc.keys
                rows_iter = sorted(
                    side_rows,
                    key=lambda r: tuple((True,) if r[k] is None else (False, r[k]) for k in keys),
                )
        refs_list: list[str] = []
        values_list: list[tuple[Any, ...]] = []
        by_ref: dict[str, int] = {}
        for i, r in enumerate(rows_iter):
            raw_ref = r["unit_ref"]
            ref_str = str(raw_ref)
            refs_list.append(ref_str)
            values_list.append(getter(r))
            if raw_ref is not None:
                by_ref.setdefault(ref_str, i)
        return _RefRowCacheEntry(
            shape=shape,
            refs=tuple(refs_list),
            values=tuple(values_list),
            by_ref=by_ref,
            has_mutable=has_mutable,
        )

    def _bound_side_entry(
        self,
        unit: Unit,
        phys: str,
        name: str,
        *,
        ordered: bool,
    ) -> _RefRowCacheEntry | None:
        """Reuse keyed reference rows already batch-joined per window by `run.inputs`, if bound."""
        unit_sides = getattr(self._local, "sides", None)
        if unit_sides is None or (bound := unit_sides.get(unit.ref)) is None or phys not in bound:
            return None
        side_rows = bound[phys]
        if not side_rows:
            return _EMPTY_REF_ENTRY
        side_entries: dict[tuple[str, str, bool], _RefRowCacheEntry] | None = getattr(
            self._local, "side_entries", None
        )
        s_key = (unit.ref, phys, ordered)
        if side_entries is not None and (hit := side_entries.get(s_key)) is not None:
            return hit
        cache_key: Any = None
        if len(side_rows) >= 16:
            val = self._ref_key_in_memory(unit, self.reference_keys[phys][0])
            if val is not _KEY_NEEDS_QUERY and val is not None and _is_cacheable_key(val):
                cache_key = (phys, type(val), val, True) if ordered else (phys, type(val), val)
                if (cached := self._ref_row_cache.get(cache_key)) is not None:
                    if side_entries is not None:
                        side_entries[s_key] = cached
                    return cached
        entry = self._entry_from_side_rows(phys, name, side_rows, ordered=ordered)
        if cache_key is not None and len(self._ref_row_cache) < 256:
            with self._ref_cache_lock:
                entry = self._ref_row_cache.setdefault(cache_key, entry)
        if side_entries is not None:
            side_entries[s_key] = entry
        return entry

    def _cached_ref_entry(
        self,
        unit: Unit,
        name: str,
        *,
        key_order: bool = False,
    ) -> _RefRowCacheEntry | None:
        phys = self._physical_ref(name)
        self._ensure_ref_has_unit_ref(phys, name)
        desc = self.spec.relations.get(phys)
        shown = self._shown.get(phys, phys)
        ordered = bool((key_order or shown in self.input_names) and desc is not None and desc.keys)
        if phys not in self.reference_keys:
            cache_key: Any = (phys, True) if ordered else phys
            entry = self._ref_row_cache.get(cache_key)
            if entry is None:
                with self._ref_cache_lock:
                    entry = self._ref_row_cache.get(cache_key)
                    if entry is None:
                        entry = self._load_ref_entry(phys, name, keyed=False, key_order=key_order)
                        self._ref_row_cache[cache_key] = entry
            return entry
        if (side_entry := self._bound_side_entry(unit, phys, name, ordered=ordered)) is not None:
            return side_entry
        # Fallback when called outside run_core (e.g., Relation.row() or Selection member rows).
        val = self._ref_key_value(unit, phys)
        if val is None:
            return None
        if not _is_cacheable_key(val):
            return self._load_ref_entry(phys, name, val=val, keyed=True, key_order=key_order)
        cache_key = (phys, type(val), val, True) if ordered else (phys, type(val), val)
        entry = self._ref_row_cache.get(cache_key)
        if entry is None:
            with self._ref_cache_lock:
                entry = self._ref_row_cache.get(cache_key)
                if entry is None:
                    entry = self._load_ref_entry(phys, name, val=val, keyed=True, key_order=key_order)
                    self._ref_row_cache[cache_key] = entry
        return entry

    def _materialize_row(self, entry: _RefRowCacheEntry, idx: int) -> Row:
        r = Row.__new__(Row)
        r.ref, r._run, r._using, r._prior, r._using_sig = entry.refs[idx], self, [], None, ""
        r._shape = entry.shape
        r._values = _snapshot_value(entry.values[idx]) if entry.has_mutable else entry.values[idx]
        return r

    def reference_rows(self, unit: Unit, name: str, *, key_order: bool = False) -> list[Row]:
        entry = self._cached_ref_entry(unit, name, key_order=key_order)
        if entry is None:
            return []
        return [self._materialize_row(entry, i) for i in range(len(entry.refs))]

    def reference_row(self, unit: Unit, name: str, unit_ref: str) -> Row:
        if not isinstance(unit_ref, str) or not unit_ref:
            raise LaceleafError("invalid_argument", "reference_row() requires a non-empty unit_ref string")
        entry = self._cached_ref_entry(unit, name)
        if entry is not None and (idx := entry.by_ref.get(unit_ref)) is not None:
            return self._materialize_row(entry, idx)
        raise LaceleafError("unknown_ref", f"{unit_ref!r} is not in declared reference {name!r} for this unit")

    def _cached_ref_evidence(self, phys: str) -> dict[str, tuple[str, ...]]:
        with self._lock:
            cached = self._ref_ev_cache.get(phys)
            if cached is not None:
                return cached
            key_lock = self._ref_ev_locks.setdefault(phys, threading.Lock())
        with key_lock:
            with self._lock:
                cached = self._ref_ev_cache.get(phys)
                if cached is not None:
                    return cached
            desc = self.spec.relations.get(phys)
            by_result: dict[str, list[str]] = {}
            if desc is not None:
                ev_layer = phys
                ev_desc = desc
                scope_filter = ""
                load = True
                if desc.policy == "view":
                    if "stage" not in desc.meta:
                        load = False
                    else:
                        made = stage_published_layer(self.spec.relations, phys)
                        made_desc = self.spec.relations.get(made) if made is not None else None
                        if made is None or made_desc is None or made_desc.policy == "view" or not made_desc.cite_columns:
                            load = False
                        else:
                            ev_layer = made
                            ev_desc = made_desc
                            scope_filter = f" AND result_ref IN (SELECT unit_ref FROM {duckdb_ref(phys, desc)})"
                elif not desc.cite_columns:
                    load = False
                if load:
                    cur = self._cursor()
                    rel = _relation(
                        cur.sql(
                            f"SELECT result_ref, cite FROM {duckdb_evidence_ref(ev_layer, ev_desc)} "
                            f"WHERE cite IS NOT NULL{scope_filter}"
                        ),
                        self.bucket,
                        rev_handle=self.spec.pin,
                    )
                    for r_ref, cite_ref in rel.fetchall():
                        if r_ref is not None and cite_ref is not None:
                            by_result.setdefault(str(r_ref), []).append(str(cite_ref))
            frozen = {k: tuple(v) for k, v in by_result.items()}
            with self._lock:
                self._ref_ev_cache[phys] = frozen
            return frozen

    def reference_evidence(self, name: str, result_ref: str) -> list[str]:
        phys = self._physical_ref(name)
        return list(self._cached_ref_evidence(phys).get(result_ref, ()))


def _unsaved_load_using_for_refs(
    con: duckdb.DuckDBPyConnection,
    spec: RunSpec,
    refs: Sequence[str],
) -> dict[str, list[list[dict[str, Any]]]]:
    if not spec.using or not refs:
        return {r: [] for r in refs}
    out: dict[str, list[list[dict[str, Any]]]] = {r: [[] for _ in spec.using] for r in refs}
    unique_refs = list(dict.fromkeys(refs))
    for i, layer in enumerate(spec.using):
        rel = con.sql(
            f"SELECT * FROM {duckdb_ref(layer)} WHERE input_unit_ref IN (SELECT unnest(?::VARCHAR[]))",
            params=[unique_refs],
        )
        tbl = rel.to_arrow_table()
        pt_cols, pt_list_cols = _point_cols_from_arrow(tbl.schema)
        for rec in _hydrate_records_points(tbl.to_pylist(), pt_cols, pt_list_cols):
            src = rec.get("input_unit_ref")
            if src is not None and str(src) in out:
                out[str(src)][i].append(rec)
    return out


def _load_source_rows_for_refs(
    spec: RunSpec, refs: Sequence[str]
) -> tuple[dict[str, dict[str, Any]], pa.Schema | None]:
    sel_rows: dict[str, dict[str, Any]] = {}
    if spec.source is None or not refs:
        return sel_rows, None
    unique_refs = list(dict.fromkeys(refs))
    with contextlib.closing(spec.source.con.cursor()) as src_cur:
        sel_tbl = src_cur.sql(
            f"SELECT * FROM ({spec.source.sql}) s WHERE s.unit_ref IN (SELECT unnest(?::VARCHAR[]))",
            params=[unique_refs],
        ).to_arrow_table()
    pt_cols, pt_list_cols = _point_cols_from_arrow(sel_tbl.schema)
    for rec in _hydrate_records_points(sel_tbl.to_pylist(), pt_cols, pt_list_cols):
        u = rec.get("unit_ref")
        if u is not None and str(u) not in sel_rows:
            sel_rows[str(u)] = rec
    return sel_rows, sel_tbl.schema


def _load_home_tables_for_refs(
    spec: RunSpec,
    con: duckdb.DuckDBPyConnection,
    refs: Sequence[str],
) -> dict[str, tuple[pa.Schema, dict[str, dict[str, Any]]]]:
    by_home_exact: dict[str, list[str]] = {}
    for ref in refs:
        if unit_build.is_unit_ref(ref):
            continue
        home, desc = _unsaved_home_desc(spec, ref)
        if desc is not None and desc.policy != "view":
            by_home_exact.setdefault(home, []).append(ref)

    table_tables: dict[str, tuple[pa.Schema, dict[str, dict[str, Any]]]] = {}
    cur_cm = (
        contextlib.closing(spec.source.con.cursor())
        if spec.source is not None
        else contextlib.nullcontext(con)
    )
    with cur_cm as src_cur:
        for home, urefs in by_home_exact.items():
            unique_urefs = list(dict.fromkeys(urefs))
            tbl = src_cur.sql(
                f"SELECT * FROM {duckdb_ref(home)} WHERE unit_ref IN (SELECT unnest(?::VARCHAR[]))",
                params=[unique_urefs],
            ).to_arrow_table()
            pt_cols, pt_list_cols = _point_cols_from_arrow(tbl.schema)
            recs = _hydrate_records_points(tbl.to_pylist(), pt_cols, pt_list_cols)
            table_tables[home] = (tbl.schema, {str(rec["unit_ref"]): rec for rec in recs})
    return table_tables


def _cached_row_shape(
    spec: RunSpec,
    shapes: dict[tuple[str, tuple[str, ...]], Shape],
    home: str,
    rec: Mapping[str, Any],
    schema: pa.Schema | None,
) -> Shape:
    cols = [c for c in rec if c != "unit_ref"]
    key = (home, tuple(cols))
    shape = shapes.get(key)
    if shape is not None:
        return shape
    desc = (spec.source.rev.relations if spec.source is not None else spec.relations).get(home) or spec.relations.get(home)
    cite_cols = tuple(desc.cite_columns) if desc is not None else ()
    exclude = _shape_excluded_text_fields(desc)
    if schema is not None:
        text_fields = schema_text_fields(schema, cols, exclude=exclude)
    else:
        skip = _ROW_SYSTEM_FIELDS | set(exclude)
        text_fields = tuple(c for c in cols if c not in skip and isinstance(rec.get(c), str))
    shape = Shape(home, cols, cite_cols, text_fields=text_fields)
    shapes[key] = shape
    return shape


def _make_row_unit_from_record(
    ref: str,
    ctx: _RunContext,
    using: list[list[dict[str, Any]]],
    using_sig: str,
    shape: Shape,
    rec: Mapping[str, Any],
) -> Row:
    unit = Row.__new__(Row)
    unit.ref, unit._run, unit._using, unit._prior, unit._using_sig = ref, ctx, using, None, using_sig
    unit._shape = shape
    unit._values = tuple(rec.get(c) for c in shape.names)
    return unit


def _build_units_for_refs(
    bucket: Bucket,
    spec: RunSpec,
    con: duckdb.DuckDBPyConnection,
    ctx: _RunContext,
    unit_items: Sequence[tuple[str, str]],
) -> list[Unit]:
    """Construct concrete `Unit` instances (`Row` or `unit_build.build_unit`) for `(ref, sig)`."""
    if not unit_items:
        return []
    refs = [u for u, _ in unit_items]
    sigs = {u: s for u, s in unit_items}
    using_map = _unsaved_load_using_for_refs(con, spec, refs)
    sel_rows, sel_schema = _load_source_rows_for_refs(spec, refs)
    table_tables = _load_home_tables_for_refs(spec, con, refs)
    shapes: dict[tuple[str, tuple[str, ...]], Shape] = {}

    units: list[Unit] = []
    for ref in refs:
        if unit_build.is_unit_ref(ref):
            with ctx._build_lock:
                member = unit_build.build_unit(
                    spec,
                    sel_rows.get(ref, {"unit_ref": ref}),
                    ctx,
                    using=using_map.get(ref, []),
                    using_sig=sigs[ref],
                )
            units.append(member)
            continue

        home, _ = _unsaved_home_desc(spec, ref)
        if home in table_tables and ref in table_tables[home][1]:
            tbl_schema, by_ref = table_tables[home]
            rec, schema = by_ref[ref], tbl_schema
        elif ref in sel_rows:
            rec, schema = sel_rows[ref], sel_schema
        else:
            raise LaceleafError("gone", f"unit {ref!r} is no longer current")
        shape = _cached_row_shape(spec, shapes, home, rec, schema)
        units.append(_make_row_unit_from_record(ref, ctx, using_map.get(ref, []), sigs[ref], shape, rec))
    return units


class _SelectionMembers:
    """Reusable member stream for one `Selection` call."""

    __slots__ = ("_bucket", "_spec", "_ctx", "_group_ref", "_selected")

    def __init__(self, bucket: Bucket, spec: RunSpec, ctx: _RunContext, group_ref: str) -> None:
        self._bucket = bucket
        self._spec = spec
        self._ctx = ctx
        self._group_ref = group_ref
        self._selected = members_sql(spec, group_ref)

    def units(self) -> Iterator[Unit]:
        cur = self._ctx._cursor()
        rows = cur.execute(f"SELECT unit_ref FROM ({self._selected}) ORDER BY _laceleaf_ord").fetchall()
        items = [(str(r[0]), "") for r in rows]
        for start in range(0, len(items), FETCH_ROWS):
            yield from _build_units_for_refs(self._bucket, self._spec, cur, self._ctx, items[start : start + FETCH_ROWS])

    def relation(self) -> Any:
        assert self._spec.source is not None
        cur = self._ctx._cursor()
        member_rows = cur.execute(f"SELECT unit_ref FROM ({self._selected}) ORDER BY _laceleaf_ord").fetchall()
        member_refs = [str(r[0]) for r in member_rows]
        if not member_refs:
            return _relation(
                self._spec.source.con.cursor().sql(f"SELECT * FROM ({self._spec.source.sql}) WHERE false"),
                self._bucket,
                rev_handle=self._spec.source.handle,
            )
        src_cur = self._spec.source.con.cursor()
        return _relation(
            src_cur.sql(
                f"SELECT * FROM ({self._spec.source.sql}) s WHERE s.unit_ref IN (SELECT unnest(?::VARCHAR[]))",
                params=[list(dict.fromkeys(member_refs))],
            ),
            self._bucket,
            rev_handle=self._spec.source.handle,
        )

    def using(self) -> dict[str, list[dict[str, Any]]]:
        cur = self._ctx._cursor()
        shown = self._spec.signed_names
        out: dict[str, list[dict[str, Any]]] = {}
        for layer in self._spec.using:
            rel = cur.sql(
                f"SELECT r.* FROM {duckdb_ref(layer)} r "
                f"SEMI JOIN ({self._selected}) m ON r.input_unit_ref = m.unit_ref"
            )
            tbl = rel.to_arrow_table()
            pt_cols, pt_list_cols = _point_cols_from_arrow(tbl.schema)
            out[shown.get(layer, layer)] = _hydrate_records_points(tbl.to_pylist(), pt_cols, pt_list_cols)
        return out


def _expand_selection_member_refs(spec: RunSpec, refs: list[str]) -> list[str]:
    has_region = False
    for u in list(refs):
        if (chunk := parse_chunk(u)) is not None:
            refs.append(chunk.parent_ref)
        elif (region := parse_region(u)) is not None:
            has_region = True
            if region.parent_ref.startswith("_files__"):
                refs.append(page_ref(region.parent_ref, region.page) if region.page is not None else region.parent_ref)
            else:
                refs.append(region.parent_ref)
        elif (parsed := parse_file_unit(u.partition(":")[0], u)) is not None and parsed.file_ref != u:
            refs.append(parsed.file_ref)
    if spec.source is not None and has_region:
        try:
            with contextlib.closing(spec.source.con.cursor()) as src_cur:
                src_cols = {
                    str(r[0]) for r in src_cur.execute(f"DESCRIBE SELECT * FROM ({spec.source.sql})").fetchall()
                }
                if "_target_ref" in src_cols:
                    unique_refs = list(dict.fromkeys(refs))
                    for (t_ref,) in src_cur.execute(
                        f"SELECT DISTINCT _target_ref FROM ({spec.source.sql}) "
                        f"WHERE unit_ref IN (SELECT unnest(?::VARCHAR[])) AND _target_ref IS NOT NULL",
                        [unique_refs],
                    ).fetchall():
                        if isinstance(t_ref, str) and t_ref:
                            refs.append(t_ref)
        except duckdb.Error:
            pass
    return refs


def _populate_selection_sides(
    spec: RunSpec,
    ctx: _RunContext,
    group_ref: str,
    sides: dict[str, list[dict[str, Any]]],
    members: _SelectionMembers | None = None,
) -> None:
    """Attach a selection group's member refs (with parent refs) and `using` rows to `sides` for citation provenance."""
    if "_members" in sides:
        return
    refs = _expand_selection_member_refs(
        spec,
        [str(u) for u, in ctx._cursor().execute(f"SELECT unit_ref FROM ({members_sql(spec, group_ref)})").fetchall()],
    )
    sides["_members"] = [{"unit_ref": u} for u in refs]
    sel_members = members if members is not None else _SelectionMembers(spec.bucket, spec, ctx, group_ref)
    for layer, rows in sel_members.using().items():
        sides[f"using:{layer}"] = rows


def _selection_unit(
    spec: RunSpec,
    ctx: _RunContext,
    values: Mapping[str, Any],
    sides: dict[str, list[dict[str, Any]]],
    using_sig: str,
) -> Selection:
    """The `Selection` one call of a selection tool takes, from its group's planner row. Its members, their
    parent files or units, and their `using` results join `sides`, so `run_core` accepts a citation of any of them."""
    sel = Selection.__new__(Selection)
    sel.ref = str(values["unit_ref"])
    sel._run, sel._using, sel._prior, sel._using_sig = ctx, [], None, using_sig
    key_vals = [values[c] for c in spec.group_by]
    sel.keys = MappingProxyType(dict(zip(spec.group_by, key_vals, strict=True)))
    sel.group_key = None if not key_vals else key_vals[0] if len(key_vals) == 1 else tuple(key_vals)
    sel._count = int(values["_laceleaf_n"])
    sel._members = _SelectionMembers(spec.bucket, spec, ctx, sel.ref)
    _populate_selection_sides(spec, ctx, sel.ref, sides, members=sel._members)
    return sel


def _make_unit[U: Unit](
    cls: type[U],
    ref: str,
    sig: str,
    prior: dict[str, Any] | None,
    using: list[list[dict[str, Any]]],
    unit_ctx: _RunContext,
) -> U:
    unit: U = cls.__new__(cls)
    unit.ref, unit._run, unit._using, unit._prior, unit._using_sig = ref, unit_ctx, using, prior, sig
    return unit


def _complete_row_values(
    ctx: _RunContext,
    owner: str,
    desc: Any,
    ref: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    if desc is None or desc.policy == "view" or not any(c not in values for c, _ in desc.schema):
        return values
    cur = ctx._cursor().execute(
        f"SELECT * FROM {duckdb_ref(owner, desc)} WHERE unit_ref = {lit(ref)}"
    )
    found_rows = cur.fetchall()
    if not found_rows:
        return values
    full = dict(zip([d[0] for d in cur.description], found_rows[0], strict=True))
    return {**full, **values}


def _row_shape_from_desc(
    shapes: dict[tuple[str, tuple[str, ...]], Shape],
    owner: str,
    desc: Any,
    cols: list[str],
) -> Shape:
    shape_key = (owner, tuple(cols))
    shape = shapes.get(shape_key)
    if shape is not None:
        return shape
    cite_cols = tuple(desc.cite_columns) if desc is not None else ()
    exclude = _shape_excluded_text_fields(desc)
    text_fields: tuple[str, ...] | None = None
    if desc is not None:
        desc_types = dict(desc.schema)
        if all(c in desc_types for c in cols):
            skip = _ROW_SYSTEM_FIELDS | set(exclude)
            text_fields = tuple(c for c in cols if c not in skip and desc_types[c].upper() == "VARCHAR")
    shape = Shape(owner, cols, cite_cols, text_fields=text_fields)
    shapes[shape_key] = shape
    return shape


def _source_point_columns(source: Any) -> tuple[frozenset[str], frozenset[str]]:
    with contextlib.suppress(duckdb.Error):
        with contextlib.closing(source.con.cursor()) as cur:
            described = cur.execute(f"DESCRIBE SELECT * FROM ({source.sql})").fetchall()
        return _point_cols_from_duck_types({str(r[0]): str(r[1]) for r in described})
    return frozenset(), frozenset()


def _hydrate_using_sides(
    spec: RunSpec,
    sides: dict[str, list[dict[str, Any]]],
    using_point_maps: Mapping[str, tuple[frozenset[str], frozenset[str]]],
) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    for layer in spec.using:
        raw_list = sides.get(f"using:{layer}", [])
        pts, pt_lists = using_point_maps.get(layer, (frozenset(), frozenset()))
        if raw_list and (pts or pt_lists):
            copied = [dict(rec) for rec in raw_list]
            out.append(_hydrate_records_points(copied, pts, pt_lists))
        else:
            out.append(raw_list)
    return out


def _build_unit_unlocked(
    spec: RunSpec,
    ctx: _RunContext,
    source: Any,
    using_sigs: Mapping[str, str],
    shapes: dict[tuple[str, tuple[str, ...]], Shape],
    values: dict[str, Any],
    sides: dict[str, list[dict[str, Any]]],
    *,
    source_points: tuple[frozenset[str], frozenset[str]] = (frozenset(), frozenset()),
    using_point_maps: Mapping[str, tuple[frozenset[str], frozenset[str]]] = {},
) -> Unit:
    ref = values["unit_ref"]
    using = _hydrate_using_sides(spec, sides, using_point_maps)
    if spec.selection:
        return _selection_unit(spec, ctx, values, sides, using_sigs.get(ref, ""))
    if unit_build.is_unit_ref(ref):
        return unit_build.build_unit(spec, values, ctx, using=using, using_sig=using_sigs.get(ref, ""))
    owner = ref.partition(":")[0]
    desc = source.rev.relations.get(owner)
    row_vals = _complete_row_values(ctx, owner, desc, ref, values)
    cols = [c for c in row_vals if c != "unit_ref"]
    shape = _row_shape_from_desc(shapes, owner, desc, cols)
    desc_pts, desc_pt_lists = _point_cols_from_duck_types(dict(desc.schema)) if desc is not None else (frozenset(), frozenset())
    pt_cols = desc_pts | source_points[0]
    pt_list_cols = desc_pt_lists | source_points[1]
    unit = _make_unit(Row, ref, using_sigs.get(ref, ""), None, using, ctx)
    unit._shape = shape
    if pt_cols or pt_list_cols:
        unit._values = tuple(_hydrate_point_cell(c, row_vals[c], pt_cols, pt_list_cols) for c in cols)
    else:
        unit._values = tuple(row_vals[c] for c in cols)
    return unit


def _build_unit_callbacks(
    spec: RunSpec,
    ctx: _RunContext,
    source: Any,
    using_sigs: Mapping[str, str],
) -> tuple[
    dict[str, str | tuple[str, str] | tuple[str, str, str] | None],
    Callable[[dict[str, Any], dict[str, list[dict[str, Any]]]], Any],
    Callable[[list[dict[str, Any]], list[dict[str, list[dict[str, Any]]]]], list[list[Any]]],
]:
    """Shared unit-builder and tool-invocation callbacks for both saved `run_core.run` and unsaved `run_core.run_preview`."""
    shapes: dict[tuple[str, tuple[str, ...]], Shape] = {}
    source_points = (frozenset(), frozenset()) if spec.selection else _source_point_columns(source)
    using_point_maps: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
    for layer in spec.using:
        u_desc = source.rev.relations.get(layer)
        if u_desc is not None:
            using_point_maps[layer] = _point_cols_from_duck_types(dict(u_desc.schema))
    side_inputs: dict[str, str | tuple[str, str] | tuple[str, str, str] | None] = {
        **{f"using:{layer}": (layer, "unit_ref", "input_unit_ref") for layer in spec.using},
        **{name: spec.reference_keys.get(name) for name in spec.reference_names},
    }

    def build(values: dict[str, Any], sides: dict[str, list[dict[str, Any]]]) -> Unit:
        with ctx._build_lock:
            unit = _build_unit_unlocked(
                spec,
                ctx,
                source,
                using_sigs,
                shapes,
                values,
                sides,
                source_points=source_points,
                using_point_maps=using_point_maps,
            )
        if (corrupt := _corrupt_file_error(unit)) is not None:   # the tool never sees a file it cannot read
            raise corrupt
        return unit

    def invoke(values: dict[str, Any], sides: dict[str, list[dict[str, Any]]]) -> Any:
        unit = build(values, sides)
        ctx.bind([values], [sides])
        try:
            inputs = {name: unit.reference_rows(name) for name in ctx.input_names}
            return collect_results(spec.tool.fn(unit, **spec.tool.settings, **inputs))
        finally:
            ctx.bind(())

    def invoke_batch(rows: list[dict[str, Any]], sides: list[dict[str, list[dict[str, Any]]]]) -> list[list[Any]]:
        """One `batch=` call: the tool gets a `Batch` and names each result's unit; run_core gets each unit's."""
        units = [build(values, unit_sides) for values, unit_sides in zip(rows, sides, strict=True)]
        ctx.bind(rows, sides)
        try:
            inputs = {name: [unit.reference_rows(name) for unit in units] for name in ctx.input_names}
            found = group_by_unit(units, collect_results(spec.tool.fn(Batch(units, ctx), **spec.tool.settings, **inputs)))
            return [[r if isinstance(r, Result) and hasattr(r, "failure_message") else {k: v for k, v in r.items() if k != "input_unit_ref"}
                     for r in found.get(u.ref, ())] for u in units]
        finally:
            ctx.bind(())

    return side_inputs, invoke, invoke_batch


class TrackedGlobalWarning(UserWarning):
    """Emitted when an unpinned tool mutates a module global tracked in its fingerprint."""


warnings.filterwarnings("always", category=TrackedGlobalWarning, append=True)


def _user_warning_stacklevel() -> int:
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None:
        mod = frame.f_globals.get("__name__", "")
        if mod != "laceleaf" and not mod.startswith("laceleaf.") and mod != "contextlib":
            return level
        frame = frame.f_back
        level += 1
    return 2


@contextlib.contextmanager
def _warn_on_tracked_global_mutation(tool: Tool) -> Iterator[None]:
    if tool.version is not None:
        yield
        return
    try:
        yield
    finally:
        changed = tool.changed_tracked_globals()
        if changed:
            warnings.filterwarnings("always", category=TrackedGlobalWarning, append=True)
            level = _user_warning_stacklevel()
            for name in changed:
                warnings.warn(
                    f"{tool.name} changed the tracked global {name!r}. "
                    "Its next refresh may rerun. If this is diagnostic state, move it outside the tool. "
                    "For a pure helper whose result depends only on its arguments, use functools.cache.",
                    TrackedGlobalWarning,
                    stacklevel=level,
                )


class _HeldReferences:
    """The run context of a unit `Relation.row` made: its declared reference rows, read once as a run reads them."""

    def __init__(self, bucket: Bucket, rows: dict[str, list[Row]]) -> None:
        self.bucket, self.rows = weakref.ref(bucket), rows
        for row in (r for held in rows.values() for r in held):
            row._run = self   # a citation made on a reference row is noted too

    def note_cite(self, citation: Citation) -> None:
        """Keep a citation made on this held unit or its reference rows readable until the bucket closes."""
        bucket = self.bucket()
        if bucket is not None:
            _register_unsaved_cite(bucket, citation)

    def reference_rows(self, unit: Unit, name: str) -> list[Row]:
        if name not in self.rows:
            raise LaceleafError("invalid_argument", f"{name!r} is not a declared reference of {unit.ref!r}")
        fresh = [copy.copy(row) for row in self.rows[name]]
        for held, row in zip(self.rows[name], fresh, strict=True):   # each lookup its own values, as in a run
            row._values = _snapshot_value(held._values)
        return fresh

    def reference_row(self, unit: Unit, name: str, unit_ref: str) -> Row:
        for row in self.reference_rows(unit, name):
            if row.ref == unit_ref:
                return row
        raise LaceleafError("unknown_ref", f"{unit_ref!r} is not in declared reference {name!r} for this unit")
