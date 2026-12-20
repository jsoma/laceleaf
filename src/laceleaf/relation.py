"""DuckDB Relation and Groups APIs, result materialization, and tool resolution."""
from __future__ import annotations

import contextlib
import copy
import datetime as dt
import decimal
import functools
import json
import math
import os
import re
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, overload

import duckdb
import pyarrow.parquet as pq

from . import citations
from . import offline as offline_mod
from .core import bind as core_bind
from .core.engine import Core, duckdb_evidence_ref, duckdb_ref, parse_relation_name, public_kind, refresh_order
from .core.spec import (
    BindingsSpec,
    ColumnsSpec,
    ConfiguredTool,
    InputHandle,
    ReferenceSpec,
    ToolTarget,
    merge_dep_names,
    merge_reference_spec,
    takes_selection,
    unwrap_tool_fn,
)
from .errors import LaceleafError, import_optional
from .pipeline import recipes
from .pipeline import refresh as refreshing
from .pipeline import run as runs
from .pipeline.calls import _guard_on_progress
from .pipeline.plan import Plan, check_group_by_columns
from .pipeline.run import Preview, RunProgress
from .schema import POINT_DUCK_TYPE, lit, q
from .search import fts, semantic
from .storage.catalog import Revision
from .storage.handles import _meta, _relation, _relation_bucket, _RevisionHandle
from .units import Citation, Point, Unit, display
from .units.display import DEFAULT_SHOW_LIMIT, CitationList

if TYPE_CHECKING:
    from .bucket import Bucket


# ---------------------------------------------------------------------------
# Revision pin + DuckDB connection handle tied to Relation consumers
# ---------------------------------------------------------------------------

_MAT_PER_REL_LIMIT = 16 * 1024 * 1024
_MAT_TOTAL_LIMIT = 64 * 1024 * 1024
_PART_BYTES_CACHE_MAX = 4096
_PART_BYTES_CACHE_LOCK = threading.Lock()
_PART_BYTES_CACHE: OrderedDict[tuple[str, int, int, int, int, int], int] = OrderedDict()


def _in_memory_table_bytes(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute(
        "SELECT coalesce(sum(memory_usage_bytes), 0) FROM duckdb_memory() WHERE tag = 'IN_MEMORY_TABLE'"
    ).fetchone()
    return int(row[0]) if row is not None and row[0] is not None else 0


def _part_uncompressed_bytes(path: os.PathLike[str] | str) -> int | None:
    abs_path = os.path.abspath(os.fspath(path))
    try:
        st = os.stat(abs_path)
    except OSError:
        return None
    key = (abs_path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    with _PART_BYTES_CACHE_LOCK:
        cached = _PART_BYTES_CACHE.get(key)
        if cached is not None:
            _PART_BYTES_CACHE.move_to_end(key)
            return cached
    try:
        md = pq.ParquetFile(abs_path).metadata
        if md is None:
            return None
        size = sum(int(md.row_group(idx).total_byte_size) for idx in range(md.num_row_groups))
    except Exception:
        return None
    with _PART_BYTES_CACHE_LOCK:
        _PART_BYTES_CACHE[key] = size
        _PART_BYTES_CACHE.move_to_end(key)
        while len(_PART_BYTES_CACHE) > _PART_BYTES_CACHE_MAX:
            _PART_BYTES_CACHE.popitem(last=False)
    return size


def _estimate_relation_bytes(core: Core, rev: Revision, name: str) -> int | None:
    desc = rev.relations[name]
    parts: list[str] = list(desc.parts)
    if not parts and public_kind(desc) == "collection":
        for dep in desc.dependencies:
            dep_desc = rev.relations.get(dep)
            if dep_desc is not None and dep_desc.parts:
                parts.extend(dep_desc.parts)
    if not parts:
        return None
    total = 0
    for rel_part in parts:
        part_bytes = _part_uncompressed_bytes(core.data_dir / rel_part)
        if part_bytes is None:
            return None
        total += part_bytes
    return total


def _existing_mat_names(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute(
        "SELECT table_name FROM duckdb_tables() "
        "WHERE NOT internal AND NOT temporary AND database_name = current_database() "
        "AND schema_name = '_laceleaf' AND ends_with(table_name, '$mat')"
    ).fetchall()
    return {str(name)[: -len("$mat")] for (name,) in rows}


def _materialize_pending(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection,
    pending: Sequence[str],
    already_mat: set[str],
    *,
    total_limit: int | None = None,
) -> int:
    limit = _MAT_TOTAL_LIMIT if total_limit is None else max(0, total_limit)
    schema_created = bool(already_mat)
    mem_used = _in_memory_table_bytes(con) if already_mat else 0
    if mem_used >= limit:
        return mem_used if already_mat else 0
    for name in pending:
        est = _estimate_relation_bytes(core, rev, name)
        if est is None or est > _MAT_PER_REL_LIMIT or (mem_used + est) > limit:
            continue
        desc = rev.relations[name]
        ref = duckdb_ref(name, desc)
        mat_ref = f"_laceleaf.{q(f'{name}$mat')}"
        try:
            if not schema_created:
                con.execute("CREATE SCHEMA IF NOT EXISTS _laceleaf")
                schema_created = True
                mem_used = _in_memory_table_bytes(con)
            if mem_used >= limit:
                break
            mem_before = mem_used
            con.execute(f"CREATE TABLE {mat_ref} AS SELECT * FROM {ref}")
            mem_after = _in_memory_table_bytes(con)
            if (mem_after - mem_before) > _MAT_PER_REL_LIMIT or mem_after > limit:
                con.execute(f"DROP TABLE IF EXISTS {mat_ref}")
                mem_used = _in_memory_table_bytes(con)
                continue
            con.execute(f"CREATE OR REPLACE VIEW {ref} AS SELECT * FROM {mat_ref}")
            already_mat.add(name)
            mem_used = mem_after
        except duckdb.Error:
            with contextlib.suppress(duckdb.Error):
                con.execute(f"DROP TABLE IF EXISTS {mat_ref}")
            with contextlib.suppress(duckdb.Error):
                mem_used = _in_memory_table_bytes(con) if already_mat else 0
    return mem_used if already_mat else 0


def _materialize_warm_conn(core: Core, rev: Revision, con: duckdb.DuckDBPyConnection) -> None:
    """Materialize small Parquet-backed public relations into `_laceleaf` within strict memory caps."""
    from .core import pool as core_pool

    try:
        targets = {
            name for name, desc in rev.relations.items()
            if public_kind(desc) in ("table", "layer", "collection")
        }
        reg_name = citations.CITATION_REGISTRY_NAME
        if (reg_desc := rev.relations.get(reg_name)) is not None and reg_desc.parts:
            targets.add(reg_name)
        tracked = core_pool.get_bound_mat_names(core, con)
        already_mat = _existing_mat_names(con) if tracked is None else tracked
        mem_used: int | None = None
        if targets:
            seen: set[str] = set()
            pending: list[str] = []
            for name in sorted(targets):
                for node in refresh_order(rev.relations, name):
                    if node in targets and node not in seen:
                        seen.add(node)
                        if node not in already_mat:
                            pending.append(node)
            if pending:
                total_limit = core_pool.available_mat_budget(core, con, per_conn_limit=_MAT_TOTAL_LIMIT)
                if total_limit > 0:
                    mem_used = _materialize_pending(
                        core, rev, con, pending, already_mat, total_limit=total_limit
                    )
        if mem_used is None:
            mem_used = _in_memory_table_bytes(con) if already_mat else 0
        core_pool.publish_warm_bind(core, con, already_mat, mat_bytes=mem_used)
    except BaseException:
        core_pool.discard_checked_out_bind(core, con)
        raise


def _columns(group_by: str | Sequence[str]) -> tuple[str, ...]:
    return (group_by,) if isinstance(group_by, str) else tuple(group_by)


class _UserCallbackError(BaseException):
    """Carries a caller-supplied callback exception through the runner unwrapped."""

    def __init__(self, exc: Exception) -> None:
        super().__init__(exc)
        self.exc = exc


def _wrap_user_progress(
    on_progress: Callable[[RunProgress], Any] | None,
) -> Callable[[RunProgress], Any] | None:
    return _guard_on_progress(on_progress)


_INTERNAL_SQL_NAME_RE: re.Pattern[str] = re.compile(
    r"_laceleaf_filter_src(?:_[0-9a-f]+)?|\b(?:_files__|_file_meta__|_probe__|_probe_in__|_status__|_scopes__)(?P<pub>[A-Za-z0-9_.\-]+)?"
)

_SQL_BIND_ERRORS: tuple[type[duckdb.Error], ...] = (
    duckdb.BinderException,
    duckdb.CatalogException,
    duckdb.ParserException,
    duckdb.SyntaxException,
)


def _scrub_duckdb_error(msg: str) -> str:
    """Replace internal DuckDB helper relation names (`_laceleaf_filter_src`, `_files__`, `_probe__`) in error text."""
    def _repl(match: re.Match[str]) -> str:
        if match.group(0).startswith("_laceleaf_filter_src"):
            return "<relation>"
        pub = match.group("pub")
        return pub if pub else "<internal>"

    return _INTERNAL_SQL_NAME_RE.sub(_repl, msg)


_PENDING_UNREGISTER_LOCK = threading.Lock()
_PENDING_UNREGISTER: weakref.WeakKeyDictionary[duckdb.DuckDBPyConnection, list[str]] = weakref.WeakKeyDictionary()


def _drain_pending_unregisters(cur: duckdb.DuckDBPyConnection) -> None:
    with _PENDING_UNREGISTER_LOCK:
        names = _PENDING_UNREGISTER.pop(cur, None)
    if not names:
        return
    for name in names:
        with contextlib.suppress(Exception):
            cur.unregister(name)


def _validate_filter_predicate(cur: duckdb.DuckDBPyConnection, expr: str) -> None:
    probe = cur.cursor()
    try:
        try:
            stmts = probe.extract_statements(f"SELECT 1 WHERE ({expr})")
        except duckdb.Error as exc:
            raise LaceleafError("invalid_sql", _scrub_duckdb_error(f"invalid filter expression: {exc}")) from None
        if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
            raise LaceleafError("invalid_sql", "filter() requires a single SQL predicate expression")
        ast = json.loads(probe.execute("SELECT json_serialize_sql(?)", [f"SELECT 1 WHERE ({expr})"]).fetchall()[0][0])
    finally:
        probe.close()
    if ast.get("error"):
        raise LaceleafError("invalid_sql", str(ast.get("error_message") or "invalid filter expression"))
    node = ast["statements"][0]["node"]
    if (
        node.get("type") != "SELECT_NODE"
        or node.get("where_clause") is None
        or node.get("modifiers")
        or node.get("group_expressions")
        or node.get("having")
        or node.get("qualify")
    ):
        raise LaceleafError("invalid_sql", "filter() requires a single SQL predicate expression")


def _unregister_filter_view(
    cur_ref: weakref.ReferenceType[duckdb.DuckDBPyConnection],
    tmp: str,
    owner_tid: int,
) -> None:
    cur = cur_ref()
    if cur is None:
        return
    if threading.get_ident() == owner_tid:
        with contextlib.suppress(Exception):
            cur.unregister(tmp)
        return
    with _PENDING_UNREGISTER_LOCK:
        pending = _PENDING_UNREGISTER.get(cur)
        if pending is None:
            _PENDING_UNREGISTER[cur] = [tmp]
        else:
            pending.append(tmp)


def _invalid_sql[**P, R](call: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(call)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return call(*args, **kwargs)
        except duckdb.Error as exc:
            raise LaceleafError("invalid_sql", _scrub_duckdb_error(f"{type(exc).__name__}: {exc}")) from exc
    return guarded


def _unwrap_progress_error[**P, R](call: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(call)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return call(*args, **kwargs)
        except _UserCallbackError as carrier:
            raise carrier.exc from (carrier.__cause__ or carrier.exc.__cause__)
    return guarded


def _clone_if_seen(citation: Citation, seen: set[str]) -> Citation:
    if citation.ref in seen:
        return citations.clone_citation(citation)
    seen.add(citation.ref)
    return citation


def _batch_read_citations_safe(bucket: Bucket, refs: Sequence[str]) -> dict[str, Citation]:
    unique = list(dict.fromkeys(refs))
    if not unique:
        return {}
    try:
        return citations.read_many(bucket.core, unique)
    except Exception:
        return {}


def _scoped_recipe_ref_error(ns: str, name: str) -> LaceleafError:
    return LaceleafError(
        "invalid_argument",
        f"recipe handle {recipes.target(ns, name)!r} is narrowed by project {recipes.public(ns)!r}'s files= scope",
    )


def _resolve_relation_dep(
    bucket: Bucket,
    rel: duckdb.DuckDBPyRelation,
    *,
    ns: str | None,
    is_ref_arg: bool,
) -> tuple[str, str]:
    col_name = _reference_handle_name(bucket, rel)
    with recipes.reading(bucket) as ctx:
        if _meta(rel).recipe is not None:
            home, local = recipes.parse_target(ctx, col_name)
            if ns is None or home != ns:
                raise LaceleafError("invalid_argument", f"pass recipe {col_name!r} to define() in its own project")
            if is_ref_arg and recipes.project_files(ctx, ns):
                raise _scoped_recipe_ref_error(ns, local)
            return local, "recipe"
        desc = ctx.relations.get(col_name)
        rel_kind = public_kind(desc) if desc is not None else None
        if rel_kind is None:
            raise LaceleafError("unknown_name", f"there is no public relation named {col_name!r}")
        return col_name, rel_kind


def _walk_dep_container(
    value: list[Any] | tuple[Any, ...] | dict[Any, Any],
    record_rel: Callable[[duckdb.DuckDBPyRelation], InputHandle],
) -> Any:
    if isinstance(value, list):
        return [_walk_dep_value(item, record_rel) for item in value]
    if isinstance(value, tuple):
        items = [_walk_dep_value(item, record_rel) for item in value]
        return type(value)._make(items) if hasattr(type(value), "_make") else tuple(items)  # keep a namedtuple
    return {k: _walk_dep_value(v, record_rel) for k, v in value.items()}


def _walk_dep_value(value: Any, record_rel: Callable[[duckdb.DuckDBPyRelation], InputHandle]) -> Any:
    if isinstance(value, duckdb.DuckDBPyRelation):
        return record_rel(value)
    bind_fn = getattr(value, "__laceleaf_bind_deps__", None)
    if callable(bind_fn):
        return bind_fn(lambda item: _walk_dep_value(item, record_rel))
    deps_fn = getattr(value, "__laceleaf_deps__", None)
    if callable(deps_fn):
        deps = deps_fn()
        items = (
            deps.values()
            if isinstance(deps, Mapping)
            else deps
            if isinstance(deps, Sequence) and not isinstance(deps, (str, bytes, bytearray))
            else ()
        )
        for item in items:
            _walk_dep_value(item, record_rel)
        return value
    if isinstance(value, (list, tuple, dict)):
        return _walk_dep_container(value, record_rel)
    return value


class _DepCollector:
    def __init__(self, bucket: Bucket, ref_args: set[str], ns: str | None) -> None:
        self.bucket = bucket
        self.ref_args = ref_args
        self.ns = ns
        self.auto_using: list[str] = []
        self.auto_ref: list[str] = []
        self.auto_recipe_refs: list[str] = []

    def record(self, kw_name: str, rel: duckdb.DuckDBPyRelation) -> InputHandle:
        is_ref_arg = kw_name in self.ref_args
        col_name, rel_kind = _resolve_relation_dep(self.bucket, rel, ns=self.ns, is_ref_arg=is_ref_arg)
        if is_ref_arg or rel_kind in ("table", "view", "collection"):
            if rel_kind == "recipe":
                self.auto_recipe_refs.append(col_name)
            self.auto_ref.append(col_name)
        else:
            self.auto_using.append(col_name)
        return InputHandle(col_name, rel_kind)

    def walk(self, kw_name: str, value: Any) -> Any:
        return _walk_dep_value(value, functools.partial(self.record, kw_name))


def _extract_relation_deps(
    bucket: Bucket,
    raw_fn: Callable[..., Any],
    settings: Mapping[str, Any] | None,
    *,
    ns: str | None = None,
) -> tuple[dict[str, Any] | None, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Validate passed Relation handles in tool kwargs, collect auto using=/reference=, and replace with InputHandle."""
    if settings is None:
        return None, (), (), ()
    declared: dict[str, Any] = getattr(raw_fn, "__laceleaf__", {}) or {}
    ref_args: set[str] = set(declared.get("reference_args") or ())
    collector = _DepCollector(bucket, ref_args, ns)
    cleaned = {k: collector.walk(k, v) for k, v in settings.items()}
    return (
        cleaned,
        tuple(dict.fromkeys(collector.auto_using)),
        tuple(dict.fromkeys(collector.auto_ref)),
        tuple(dict.fromkeys(collector.auto_recipe_refs)),
    )


def _reference_handle_name(bucket: Bucket, rel: duckdb.DuckDBPyRelation) -> str:
    if not isinstance(rel, Relation) or _relation_bucket(rel) is not bucket:
        raise LaceleafError("invalid_argument", "relation handle does not belong to this bucket")
    meta = _meta(rel)
    if meta.collection is not None:
        return meta.collection
    if meta.recipe is not None:
        return meta.recipe
    raise LaceleafError(
        "invalid_argument",
        "pass a whole bucket relation or recipe handle, not a filtered or projected selection, as reference=",
    )


def _coerce_reference_handles(bucket: Bucket, raw: ReferenceSpec) -> ReferenceSpec:
    if isinstance(raw, duckdb.DuckDBPyRelation):
        return _reference_handle_name(bucket, raw)
    if isinstance(raw, Mapping):
        return {
            (_reference_handle_name(bucket, k) if isinstance(k, duckdb.DuckDBPyRelation) else k): v
            for k, v in raw.items()
        }
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        return tuple(
            _reference_handle_name(bucket, item) if isinstance(item, duckdb.DuckDBPyRelation) else item
            for item in raw
        )
    return raw


def _resolve_tool(bucket: Bucket, fn: ToolTarget, **kwargs: Any) -> tuple[Callable[..., Any], Any]:
    """Resolve configured tool defaults and call-site overrides for both run and plan."""
    from .pipeline.plan import RunOptions

    configured = fn if isinstance(fn, ConfiguredTool) else None
    raw_fn = unwrap_tool_fn(configured.fn if configured else fn)
    settings = configured.settings if configured else None
    settings, auto_using, auto_ref, _ = _extract_relation_deps(bucket, raw_fn, settings)
    using = merge_dep_names(merge_dep_names(configured.using if configured else (), auto_using), kwargs.get("using") or ())
    reference = merge_reference_spec(
        merge_reference_spec(_coerce_reference_handles(bucket, configured.reference if configured else ()), auto_ref),
        _coerce_reference_handles(bucket, kwargs.get("reference") or ()),
    )
    columns = kwargs.get("columns")
    bindings = kwargs.get("bindings")
    batch = kwargs.get("batch")
    group_by = _columns(kwargs.get("group_by") or ())
    parallel = kwargs.get("parallel")
    if configured:
        columns = configured.columns if columns is None else columns
        bindings = configured.bindings if bindings is None else bindings
        batch = configured.batch if batch is None else batch
        parallel = configured.parallel if parallel is None else parallel
    extra_keys = {k: v for k, v in kwargs.items() if k in ("scope", "previous", "signed_names", "recipe") and v is not None}
    opts = RunOptions(
        over=kwargs.get("over"),
        into=kwargs.get("into"),
        columns=columns,
        bindings=bindings,
        using=using,
        reference=reference,
        batch=batch,
        selection=takes_selection(fn),
        parallel=1 if parallel is None else parallel,
        rate_limit=kwargs.get("rate_limit") if kwargs.get("rate_limit") is not None else (configured.rate_limit if configured else None),
        split_on_error=kwargs.get("split_on_error"),
        group_by=group_by,
        reuse=kwargs.get("reuse", True),
        strict=kwargs.get("strict", False),
        settings=settings,
        **extra_keys,
    )
    return raw_fn, opts


# ---------------------------------------------------------------------------
# Relation & Groups handles
# ---------------------------------------------------------------------------

_DUCKDB_GROUPED_CLS: type[Any] | None = None
try:
    from duckdb._relation import GroupedRelation as _DuckDBGroupedRelation

    _DUCKDB_GROUPED_CLS = _DuckDBGroupedRelation
except ImportError:  # pragma: no cover
    pass


class _GroupedRelation:
    def __init__(
        self,
        inner: Any,
        bucket: Bucket | None,
        rev_handle: _RevisionHandle | None = None,
        parent: Relation | None = None,
    ) -> None:
        self._inner = inner
        self._bucket = bucket
        self._rev_handle = rev_handle
        self._parent = parent

    def agg(self, *args: Any, **kwargs: Any) -> Relation:
        try:
            parents = (self._parent,) if self._parent is not None else ()
            return _relation(self._inner.agg(*args, **kwargs), self._bucket, rev_handle=self._rev_handle, parents=parents)
        except duckdb.Error as exc:
            raise LaceleafError("invalid_sql", _scrub_duckdb_error(str(exc))) from None

    def __getattr__(self, name: str) -> Any:
        val = getattr(self._inner, name)
        if not callable(val):
            return val

        @functools.wraps(val)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            res = val(*args, **kwargs)
            if isinstance(res, duckdb.DuckDBPyRelation) and not isinstance(res, Relation):
                parents = (self._parent,) if self._parent is not None else ()
                return _relation(res, self._bucket, rev_handle=self._rev_handle, parents=parents)
            return res

        return wrapped


_ROW_PRESERVING_METHODS: frozenset[str] = frozenset({"sort", "offset", "head", "sample", "unique"})
_EXEC_RELATION_METHODS: frozenset[str] = frozenset({
    "arrow",
    "create",
    "execute",
    "explain",
    "fetch_arrow_reader",
    "fetch_arrow_table",
    "fetch_record_batch",
    "fetchall",
    "fetchdf",
    "fetchmany",
    "fetchnumpy",
    "fetchone",
    "insert",
    "insert_into",
    "iter_rows",
    "materialize",
    "preview",
    "show",
    "tf",
    "to_arrow_reader",
    "to_arrow_table",
    "to_csv",
    "to_dicts",
    "to_parquet",
    "to_table",
    "torch",
    "update",
    "write_csv",
    "write_parquet",
})


def _inferred_row_cite_columns(
    cols: list[str],
    raw_rows: Sequence[Mapping[str, Any]],
    rev: Any,
) -> list[list[str]] | None:
    has_unit_ref = "unit_ref" in cols
    cite_ci_cols = [c for c in cols if c.lower() == "cite"]
    row_cite_cols: list[list[str]] = []
    any_cols = False
    for rec in raw_rows:
        rcols = cite_ci_cols
        if has_unit_ref:
            uref = rec.get("unit_ref")
            rname, sep, _ = uref.partition(":") if isinstance(uref, str) else ("", "", "")
            desc = rev.relations.get(rname) if sep else None
            if desc is not None and desc.policy in ("keyed", "derived"):
                rcols = [c for c in cols if c in desc.cite_columns]
        if rcols:
            any_cols = True
        row_cite_cols.append(rcols)
    return row_cite_cols if any_cols else None


def _unresolved_refs(value: Any) -> Any:
    if isinstance(value, str):
        return _GoneRef(value)
    if isinstance(value, list):
        return [_GoneRef(v) if isinstance(v, str) else v for v in value]
    return value


class _GoneRef(str):
    """A citation column's ref string that did not resolve to a Citation."""


_CITATION_KEYS: tuple[str, ...] = (
    "ref", "unit_ref", "found_in", "kind", "location", "quote", "attempted_quote", "grounding", "label", "status",
    "file", "page", "surface", "parent", "meta",
)


def _json_value(value: Any, citations: bool, highlights: bool, seen: dict[str, Any]) -> Any:
    """One row value as plain JSON for `Relation.to_records`. `seen` maps a ref to its dict within one call."""
    out = value
    if isinstance(value, _GoneRef):
        out = {**dict.fromkeys(_CITATION_KEYS), "ref": str(value), "status": "gone"} if citations else str(value)
        if citations and highlights:
            out["highlights"] = []
    elif isinstance(value, Citation):
        if not citations:
            out = str(value)
        else:
            out = seen.get(value.ref)
            if out is None:
                out = seen[value.ref] = value.to_dict(highlights=highlights)
    elif isinstance(value, Point):
        out = value.to_dict()
    elif isinstance(value, Mapping):
        out = {str(k): _json_value(v, citations, highlights, seen) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        out = [_json_value(v, citations, highlights, seen) for v in value]
    elif isinstance(value, (dt.datetime, dt.date, dt.time)):
        out = value.isoformat()
    elif isinstance(value, dt.timedelta):
        out = value.total_seconds()
    elif isinstance(value, (decimal.Decimal, uuid.UUID)):
        out = str(value)
    elif isinstance(value, (bytes, bytearray, memoryview)) or (isinstance(value, float) and not math.isfinite(value)):
        out = None
    return out


def _collect_unique_cite_refs(
    raw_rows: Sequence[Mapping[str, Any]],
    row_cite_cols: Sequence[Sequence[str]],
) -> list[str]:
    unique_refs: list[str] = []
    seen_refs: set[str] = set()
    for rec, rcols in zip(raw_rows, row_cite_cols, strict=True):
        for col in rcols:
            val = rec.get(col)
            items = val if isinstance(val, list) else (val,)
            for item in items:
                if isinstance(item, str) and item not in seen_refs:
                    seen_refs.add(item)
                    unique_refs.append(item)
    return unique_refs


def _hydrate_point_scalar(val: Any) -> Any:
    if isinstance(val, Point):
        return val
    if isinstance(val, Mapping) and len(val) == 2 and "lat" in val and "lon" in val:
        try:
            return Point(val["lat"], val["lon"])
        except LaceleafError:
            return val
    return val


def _hydrate_point_columns(
    raw_rows: Sequence[dict[str, Any]],
    cols: Sequence[str],
    col_types: Sequence[str],
) -> None:
    point_list_type = f"{POINT_DUCK_TYPE}[]"
    scalar_cols = [c for c, t in zip(cols, col_types, strict=True) if t == POINT_DUCK_TYPE]
    list_cols = [c for c, t in zip(cols, col_types, strict=True) if t == point_list_type]
    if not scalar_cols and not list_cols:
        return
    for rec in raw_rows:
        for col in scalar_cols:
            val = rec.get(col)
            if val is not None:
                rec[col] = _hydrate_point_scalar(val)
        for col in list_cols:
            val = rec.get(col)
            if isinstance(val, list):
                rec[col] = [None if item is None else _hydrate_point_scalar(item) for item in val]


def _apply_resolved_citations(
    raw_rows: Sequence[dict[str, Any]],
    row_cite_cols: Sequence[Sequence[str]],
    cache: Mapping[str, Citation],
) -> None:
    seen: set[str] = set()
    for rec, rcols in zip(raw_rows, row_cite_cols, strict=True):
        for col in rcols:
            val = rec.get(col)
            if val is None:
                continue
            if isinstance(val, list):
                rec[col] = [
                    _clone_if_seen(cache[item], seen) if isinstance(item, str) and item in cache else item
                    for item in val
                ]
            elif isinstance(val, str) and val in cache:
                rec[col] = _clone_if_seen(cache[val], seen)


def _ensure_relation_materialized(rel: Relation) -> None:
    bucket = _relation_bucket(rel)
    if bucket is None:
        return
    rev_handle = _meta(rel).rev_handle
    if rev_handle is not None:
        bucket._ensure_handle_materialized(rev_handle)


def _wrap_relation_method(rel: Relation, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(method)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if name in _EXEC_RELATION_METHODS:
            _ensure_relation_materialized(rel)
        res = method(*args, **kwargs)
        if isinstance(res, duckdb.DuckDBPyRelation) and not isinstance(res, Relation):
            m = _meta(rel)
            preserve = name in _ROW_PRESERVING_METHODS
            extra = tuple(a for a in args if isinstance(a, Relation))
            return _relation(
                res,
                _relation_bucket(rel),
                evidence=m.evidence if preserve else False,
                cite_layer=m.cite_layer if preserve else None,
                rev_handle=m.rev_handle,
                parents=(rel, *extra),
            )
        if _DUCKDB_GROUPED_CLS is not None and isinstance(res, _DUCKDB_GROUPED_CLS):
            return _GroupedRelation(res, _relation_bucket(rel), _meta(rel).rev_handle, parent=rel)
        return res

    return wrapped


_RELATION_ATTR_ALIASES: dict[str, str] = {
    "where": "filter()",
    "select": "project()",
    "sort_values": "order()",
    "order_by": "order()",
    "group_by": "per() (Laceleaf Groups) or groupby()",
    "to_pandas": "df()",
    "to_dict": "rows() or to_records()",
    "to_dicts": "rows() or to_records()",
    "to_list": "rows() or to_records()",
    "to_polars": "pl()",
    "take": "limit()",
    "top": "limit()",
    "head": "limit()",
}


def _index_text(key: int | slice) -> str:
    if isinstance(key, int):
        return str(key)
    parts = ["" if v is None else str(v) for v in (key.start, key.stop, key.step)]
    return ":".join(parts if key.step is not None else parts[:2])


class Relation(duckdb.DuckDBPyRelation):
    """A DuckDB relation carrying bucket provenance, citation resolution, and lane delegators."""

    __slots__ = ()

    def __getattribute__(self, name: str) -> Any:
        if name == "shape":
            _ensure_relation_materialized(self)
        val = super().__getattribute__(name)
        if name.startswith("_") or name in _RELATION_OWN_ATTRS or not callable(val):
            return val
        return _wrap_relation_method(self, name, val)

    def __getattr__(self, name: str) -> Any:
        try:
            res = duckdb.DuckDBPyRelation.__getattr__(self, name)
        except AttributeError:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(f"Relation has no attribute {name!r}") from None
            try:
                cols = list(self.columns)
            except Exception:
                cols = []
            hint = _RELATION_ATTR_ALIASES.get(name)
            if hint is not None:
                raise AttributeError(
                    f"Relation has no attribute or column {name!r}; use .{hint} instead. "
                    f"Available columns: {cols}"
                ) from None
            raise AttributeError(
                f"Relation has no attribute or column {name!r}. Available columns: {cols}"
            ) from None
        if isinstance(res, duckdb.DuckDBPyRelation) and not isinstance(res, Relation):
            return _relation(res, _relation_bucket(self), rev_handle=_meta(self).rev_handle, parents=(self,))
        return res

    def __dir__(self) -> list[str]:
        """Laceleaf's own methods and properties plus `columns`; the DuckDB methods still work, they are just not listed."""
        own = {n for n, v in vars(Relation).items() if not n.startswith("_")}
        return sorted(own | {"columns", "types", "shape"})

    def __getitem__(self, name: Any) -> Relation:
        if isinstance(name, (int, slice)) and not isinstance(name, bool):
            raise LaceleafError(
                "invalid_argument",
                f"a relation is indexed by column name, not by {type(name).__name__}; "
                f"for rows use r.rows()[{_index_text(name)}] (rows() returns dicts), or r.limit(5).rows()",
            )
        res = duckdb.DuckDBPyRelation.__getitem__(self, name)
        return _relation(res, _relation_bucket(self), rev_handle=_meta(self).rev_handle, parents=(self,))

    @property
    def name(self) -> str | None:
        """Name of the underlying relation or recipe, or None for ad-hoc queries."""
        m = _meta(self)
        return m.collection or m.recipe

    @property
    def key_columns(self) -> tuple[str, ...]:
        """Tuple of key column names for a catalog-backed keyed relation, or `()` otherwise."""
        col = _meta(self).collection
        if col is None:
            return ()
        bucket = _relation_bucket(self)
        if bucket is None or getattr(bucket, "_closed", False):
            return ()
        held = _meta(self).rev_handle
        if held is not None and held._state[0] is not None:
            desc = held.rev.relations.get(col)
            return desc.keys if desc is not None else ()
        with bucket.core._read_rev() as rev:
            desc = rev.relations.get(col)
            return desc.keys if desc is not None else ()

    @property
    def cite_columns(self) -> tuple[str, ...]:
        """Citation columns visible in this projection at its source revision."""
        bucket = self._bucket()
        held = _meta(self).rev_handle
        if held is not None and held._state[0] is not None:
            return tuple(self._cite_columns_in(bucket, self.columns, held.rev))
        with bucket.core._read_rev() as rev:
            return tuple(self._cite_columns_in(bucket, self.columns, rev))

    @property
    def bindings(self) -> dict[str, Any]:
        """Deep copy of table/view/layer bindings metadata at this Relation's pinned revision, or `{}`."""
        col = _meta(self).collection
        if col is None:
            return {}
        bucket = _relation_bucket(self)
        if bucket is None or getattr(bucket, "_closed", False):
            return {}
        held = _meta(self).rev_handle
        if held is not None and held._state[0] is not None:
            desc = held.rev.relations.get(col)
        else:
            with bucket.core._read_rev() as rev:
                desc = rev.relations.get(col)
        if desc is None:
            return {}
        raw = desc.meta.get("bindings")
        return copy.deepcopy(raw) if isinstance(raw, dict) else {}

    @property
    def summary(self) -> Any:
        """Write or run summary attached to this Relation when produced by a write/run call, else None."""
        return _meta(self).summary

    def __repr__(self) -> str:
        try:
            name = self.name or "<query>"
        except Exception:
            name = "<query>"
        bucket = _relation_bucket(self)
        if bucket is not None and getattr(bucket, "_closed", False):
            return f"Relation({name!r}, closed)"
        try:
            cols = list(self.columns)
        except Exception:
            return f"Relation({name!r}, closed)"
        cap = 12
        if len(cols) > cap:
            shown = ", ".join(repr(c) for c in cols[:cap])
            return f"Relation({name!r}, columns=[{shown}, ... +{len(cols) - cap} more])"
        return f"Relation({name!r}, columns={cols!r})"

    def _bucket(self) -> Bucket:
        b = _relation_bucket(self)
        if b is None:
            raise LaceleafError("closed", "this Relation's bucket is no longer available")
        return b

    _require_bucket = _bucket

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Execute this relation and return all rows as a list of tuples."""
        _ensure_relation_materialized(self)
        try:
            return super().fetchall()
        except _SQL_BIND_ERRORS as exc:
            raise LaceleafError("invalid_sql", _scrub_duckdb_error(f"{type(exc).__name__}: {exc}")) from exc

    def fetchone(self) -> tuple[Any, ...] | None:
        """Execute this relation and return its first row tuple, or None if empty."""
        rows = self.limit(1).fetchall()
        return rows[0] if rows else None

    def _wrap(
        self,
        rel: duckdb.DuckDBPyRelation,
        *,
        keep_cite_layer: bool = True,
        extra_parents: tuple[Relation, ...] = (),
    ) -> Relation:
        m = _meta(self)
        return _relation(
            rel,
            _relation_bucket(self),
            evidence=m.evidence if keep_cite_layer else False,
            cite_layer=m.cite_layer if keep_cite_layer else None,
            rev_handle=m.rev_handle,
            parents=(self, *extra_parents),
        )

    def _input(self, other: object) -> duckdb.DuckDBPyRelation:
        if isinstance(other, duckdb.DuckDBPyRelation):
            return fts.materialize_if_lazy(other)
        raise LaceleafError("invalid_argument", f"expected a Relation, got {type(other).__name__}")

    @_invalid_sql
    def filter(self, expr: Any, *args: Any, params: Any = None, **kwargs: Any) -> Relation:
        """Filter rows with a SQL WHERE predicate (optionally parameterized via `params=`)."""
        if params is None:
            return self._wrap(super().filter(expr, *args, **kwargs))
        if not isinstance(expr, str) or args or kwargs:
            raise LaceleafError("invalid_argument", "filter() with params= takes a single SQL predicate string")
        if isinstance(params, (str, bytes, bytearray)) or not isinstance(params, (Sequence, Mapping)):
            raise LaceleafError("invalid_argument", "params must be a sequence or mapping, not a string or bytes")
        m = _meta(self)
        cur = getattr(self, "_con", None)
        if cur is None and m.rev_handle is not None:
            cur = m.rev_handle.cursor(None)
        if cur is None:
            cur = self._bucket()._cursor_with_handle()[0]
        _validate_filter_predicate(cur, expr)
        _drain_pending_unregisters(cur)
        bound_params = list(params) if isinstance(params, Sequence) else params
        tmp = f"_laceleaf_filter_src_{uuid.uuid4().hex}"
        registered = False
        try:
            cur.register(tmp, self)
            registered = True
            rel = cur.sql(f"SELECT * FROM {tmp} WHERE ({expr})", params=bound_params)
            out = self._wrap(rel)
        except duckdb.Error as exc:
            if registered:
                with contextlib.suppress(Exception):
                    cur.unregister(tmp)
            raise LaceleafError("invalid_sql", _scrub_duckdb_error(str(exc))) from None
        except BaseException:
            if registered:
                with contextlib.suppress(Exception):
                    cur.unregister(tmp)
            raise
        weakref.finalize(out, _unregister_filter_view, weakref.ref(cur), tmp, threading.get_ident())
        return out

    def for_inputs(self, inputs: Relation) -> Relation:
        """Select result rows whose input_unit_ref occurs in the supplied input relation.

        Read just one batch: `layer = batch.run(tool, into="x"); layer.for_inputs(batch).rows()`.
        """
        bucket = self._bucket()
        if not isinstance(inputs, Relation) or "unit_ref" not in inputs.columns:
            raise LaceleafError("invalid_argument", "for_inputs() requires an input Relation with a unit_ref column")
        if inputs._bucket().core.root.resolve() != bucket.core.root.resolve():
            raise LaceleafError("invalid_argument", "for_inputs() requires inputs from the same bucket")
        if "input_unit_ref" not in self.columns:
            raise LaceleafError("invalid_argument", "for_inputs() requires result rows with an input_unit_ref column")
        refs = [ref for (ref,) in inputs.project("unit_ref").distinct().fetchall()]
        return self.filter("input_unit_ref IN (SELECT unnest(?::VARCHAR[]))", params=[refs])

    def limit(self, *args: Any, **kwargs: Any) -> Relation:
        """Return at most the specified number of rows."""
        return self._wrap(super().limit(*args, **kwargs))

    @_invalid_sql
    def order(self, *args: Any, **kwargs: Any) -> Relation:
        """Sort rows by a SQL ORDER BY expression."""
        return self._wrap(super().order(*args, **kwargs))

    @_invalid_sql
    def project(self, *args: Any, **kwargs: Any) -> Relation:
        """Select or compute columns using SQL projection expressions."""
        return self._wrap(super().project(*args, **kwargs))

    @_invalid_sql
    def distinct(self, *args: Any, **kwargs: Any) -> Relation:
        """Return distinct rows from this relation."""
        return self._wrap(super().distinct(*args, **kwargs))

    @_invalid_sql
    def join(self, other: duckdb.DuckDBPyRelation, *args: Any, **kwargs: Any) -> Relation:
        """Join this relation with another Relation."""
        extra = (other,) if isinstance(other, Relation) else ()
        return self._wrap(super().join(self._input(other), *args, **kwargs), keep_cite_layer=False, extra_parents=extra)

    @_invalid_sql
    def union(self, other: duckdb.DuckDBPyRelation) -> Relation:
        """Return the SQL UNION of this relation and another Relation."""
        extra = (other,) if isinstance(other, Relation) else ()
        return self._wrap(super().union(self._input(other)), keep_cite_layer=False, extra_parents=extra)

    @_invalid_sql
    def intersect(self, other: duckdb.DuckDBPyRelation) -> Relation:
        """Return the SQL INTERSECT of this relation and another Relation."""
        extra = (other,) if isinstance(other, Relation) else ()
        return self._wrap(super().intersect(self._input(other)), keep_cite_layer=False, extra_parents=extra)

    @_invalid_sql
    def except_(self, other: duckdb.DuckDBPyRelation) -> Relation:
        """Return rows present in this relation and not in another Relation."""
        extra = (other,) if isinstance(other, Relation) else ()
        return self._wrap(super().except_(self._input(other)), keep_cite_layer=False, extra_parents=extra)

    @_invalid_sql
    def aggregate(self, *args: Any, **kwargs: Any) -> Relation:
        """Compute SQL aggregate expressions over this relation."""
        return self._wrap(super().aggregate(*args, **kwargs), keep_cite_layer=False)

    @_invalid_sql
    def groupby(self, *args: Any, **kwargs: Any) -> _GroupedRelation:
        """Group rows for SQL aggregation (alias for DuckDB's `group_by()`)."""
        fn = getattr(duckdb.DuckDBPyRelation, "groupby", duckdb.DuckDBPyRelation.group_by)
        return _GroupedRelation(fn(self, *args, **kwargs), _relation_bucket(self), _meta(self).rev_handle, parent=self)

    def _to_dataframe(self, method: str, package: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        _ensure_relation_materialized(self)
        try:
            return getattr(duckdb.DuckDBPyRelation, method)(self, *args, **kwargs)
        except (duckdb.InvalidInputException, ModuleNotFoundError) as exc:
            if isinstance(exc, ModuleNotFoundError):
                names_package = exc.name == package
            else:
                names_package = str(exc) == (
                    f"Invalid Input Error: '{package}' is required for this operation but it was not installed"
                )
            if names_package:
                import_optional(
                    package,
                    f".{method}() needs {package}. Install it with python -m pip install {package}, "
                    "or use .rows() for Python dictionaries.",
                )
            raise

    def df(self, *args: Any, **kwargs: Any) -> Any:
        """Materialize this relation as a pandas DataFrame."""
        return self._to_dataframe("df", "pandas", args, kwargs)

    def fetchdf(self, *args: Any, **kwargs: Any) -> Any:
        """Materialize this relation as a pandas DataFrame."""
        return self._to_dataframe("fetchdf", "pandas", args, kwargs)

    def to_df(self, *args: Any, **kwargs: Any) -> Any:
        """Materialize this relation as a pandas DataFrame."""
        return self._to_dataframe("to_df", "pandas", args, kwargs)

    def pl(self, *args: Any, **kwargs: Any) -> Any:
        """Materialize this relation as a polars DataFrame."""
        return self._to_dataframe("pl", "polars", args, kwargs)

    @_invalid_sql
    def count(self, column: str | None = None, *args: Any, **kwargs: Any) -> Any:
        """Return the row count as an `int` when called with no arguments, or a DuckDB count `Relation`."""
        if column is None and not args and not kwargs:
            return len(self)
        res = super().count(*args, **kwargs) if column is None else super().count(column, *args, **kwargs)
        return self._wrap(res, keep_cite_layer=False)

    def __len__(self) -> int:
        row = self._wrap(super().count("*"), keep_cite_layer=False).fetchone()
        return int(row[0]) if row is not None else 0

    def _cite_columns_in(self, bucket: Bucket, cols: Sequence[str], rev: Any) -> list[str]:
        m = _meta(self)
        col_set = set(cols)
        found: set[str] = set()
        if m.evidence and "cite" in col_set:
            found.add("cite")
        owner = m.collection or m.cite_layer
        if owner is not None and owner in rev.relations:
            desc = rev.relations[owner]
            if desc.policy == "view":
                if desc.meta.get("uses_citations") and "cite" in col_set:
                    found.add("cite")
                for anc in refresh_order(rev.relations, owner):
                    found.update(c for c in rev.relations[anc].cite_columns if c in col_set)
            else:
                found.update(c for c in desc.cite_columns if c in col_set)
        return [c for c in cols if c in found]

    def _row_cite_columns(
        self,
        bucket: Bucket,
        cols: list[str],
        raw_rows: Sequence[Mapping[str, Any]],
        rev: Any,
    ) -> list[list[str]] | None:
        m = _meta(self)
        if m.evidence or (m.collection or m.cite_layer) is not None:
            shared_cols = self._cite_columns_in(bucket, cols, rev)
            return [shared_cols] * len(raw_rows) if shared_cols else None
        return _inferred_row_cite_columns(cols, raw_rows, rev)

    @_invalid_sql
    def rows(self, *, resolve_citations: bool = True) -> list[dict[str, Any]]:
        """Materialize rows as dicts, optionally resolving declared citation columns into `Citation` objects.
        Use ORDER BY for a stable row order, including page order within a document.

        On `b[name]`, the `cite` column and declared `laceleaf.Citation` columns become `Citation`s; on `b.sql(...)`
        only a column named `cite` does. `resolve_citations=False` keeps ref strings. `.fetchall()` gives tuples.
        Returns live Python objects (including `Citation` instances, which are not dicts); use `.to_records()`
        for JSON responses.
        """
        if type(resolve_citations) is not bool:
            raise LaceleafError("invalid_argument", "resolve_citations must be a bool")
        return self._rows_and_cite_columns(resolve_citations)[0]

    def _rows_and_cite_columns(self, resolve_citations: bool) -> tuple[list[dict[str, Any]], list[list[str]] | None]:
        """`rows()` plus, per row, the names of its citation columns (None when there are none)."""
        cols = list(self.columns)
        col_types = [str(t) for t in self.types]
        raw_rows = [dict(zip(cols, row, strict=True)) for row in self.fetchall()]
        if raw_rows:
            _hydrate_point_columns(raw_rows, cols, col_types)
        if not resolve_citations or not raw_rows:
            return raw_rows, None
        bucket = _relation_bucket(self)
        if bucket is None:
            return raw_rows, None
        m = _meta(self)
        owner = m.collection or m.cite_layer
        held = m.rev_handle
        pinned_ok = held is not None and held._state[0] is not None and held.con is not None
        rev_ctx = contextlib.nullcontext(held.rev) if pinned_ok else bucket.core._read_rev()
        with rev_ctx as rev:
            row_cite_cols = self._row_cite_columns(bucket, cols, raw_rows, rev)
            if row_cite_cols is None:
                return raw_rows, None
            unique_refs = _collect_unique_cite_refs(raw_rows, row_cite_cols)
            cache = (
                citations.read_many(
                    bucket.core,
                    unique_refs,
                    ignore_errors=True,
                    allow_attached_views=(not m.evidence and owner is None),
                    rev=rev,
                    con=held.con if pinned_ok else None,
                )
                if unique_refs
                else {}
            )
        if cache:
            _apply_resolved_citations(raw_rows, row_cite_cols, cache)
        return raw_rows, row_cite_cols

    @_invalid_sql
    def to_records(self, *, citations: bool = True, highlights: bool = False) -> list[dict[str, Any]]:
        """Rows as plain JSON values for a web page: each citation becomes `Citation.to_dict()` (or its ref string
        with `citations=False`), dates and times become ISO strings, decimals become strings, bytes and non-finite
        floats become None.

        A layer's `cite` column holds a list of citations, so it becomes a list of dicts, one per citation; a
        column declared as a single `laceleaf.Citation` becomes one dict. With `highlights=True` each dict also has
        `highlights`, a list of `{x0, y0, x1, y1}` boxes (0 to 1, top-left origin) on the dict's `page`:

            rec = b["page_text"].to_records(highlights=True)[0]
            rec["cite"]  # [{"ref": "_files__files:1p1.0#0-369", "file": "report.pdf", "page": 1,
                         #   "quote": "PORT OF WESTHAVEN ...", ...,
                         #   "highlights": [{"x0": 0.21, "y0": 0.13, "x1": 0.33, "y1": 0.14}, ...]}]

        Highlight boxes are left out by default: they cost a PDF read per citation, so a table lists citations and
        a viewer asks for one citation's boxes (`b.read(ref).to_dict()`) when it opens it. A citation whose ref no
        longer resolves is `{"ref": ..., "status": "gone"}` with the other keys None. Each distinct citation is
        converted once per call, so rows citing the same ref share one dict."""
        if type(citations) is not bool or type(highlights) is not bool:
            raise LaceleafError("invalid_argument", "citations and highlights must be bools")
        rows, row_cite_cols = self._rows_and_cite_columns(citations)
        seen: dict[str, Any] = {}
        out: list[dict[str, Any]] = []
        for i, row in enumerate(rows):
            # a row has a handful of citation columns; a list lookup beats building a set per row
            cite_cols = row_cite_cols[i] if row_cite_cols is not None else ()
            rec: dict[str, Any] = {}
            for k, v in row.items():
                if k in cite_cols:
                    # a ref that no longer resolves (its layer was dropped) still gets the citation shape
                    v = _unresolved_refs(v)
                rec[k] = _json_value(v, citations, highlights, seen)
            out.append(rec)
        return out

    @property
    def evidence(self) -> Relation:
        """Return `<layer>_evidence`: `result_ref, label, cite`, one row per citation a result carries.

        `label` is the field name on `extract` layers. Sources of one field:
        `b["contracts"].filter("unit_ref = ?", params=[ref]).evidence.filter("label = 'amount'").rows()`.
        """
        bucket = self._bucket()
        m = _meta(self)
        owner = m.collection or m.cite_layer
        if owner is not None:
            with bucket.core._read_rev() as rev:
                desc = rev.relations.get(owner)
                has_ev = desc is not None and desc.policy != "view" and bool(desc.cite_columns)
            if has_ev:
                cur, handle = bucket._cursor_with_handle()
                if m.collection is not None:
                    return _relation(
                        cur.sql(f"SELECT * FROM {duckdb_evidence_ref(m.collection, desc)}"),
                        bucket,
                        evidence=True,
                        rev_handle=handle,
                    )
                if "unit_ref" in self.columns:
                    sub_tbl = self.project("unit_ref").to_arrow_table()
                    sub_name = f"_laceleaf_ev_sub_{uuid.uuid4().hex}"
                    cur.register(sub_name, sub_tbl)
                    sql = (
                        f"SELECT e.result_ref, e.label, e.cite FROM {duckdb_evidence_ref(owner, desc)} e "
                        f"WHERE e.result_ref IN (SELECT unit_ref FROM {sub_name})"
                    )
                    return _relation(cur.sql(sql), bucket, evidence=True, rev_handle=handle)
        raise LaceleafError("invalid_argument", "this Relation has no associated evidence view")

    @_invalid_sql
    def citations(self, *, limit: int | None = None) -> CitationList:
        """Resolve and return citations referenced by rows in this relation (none for rows without `cite`)."""
        bucket = self._bucket()
        m = _meta(self)
        if m.collection is not None:
            return CitationList(bucket.core.citations(m.collection, limit=limit))
        if limit is not None and (type(limit) is not int or limit < 0):
            raise LaceleafError("invalid_argument", f"limit must be a non-negative integer or None, not {limit!r}")
        if limit == 0:
            return CitationList([])
        cols = list(self.columns)
        with bucket.core._read_rev() as rev:
            cite_cols = self._cite_columns_in(bucket, cols, rev)
            batch_size = max(1, min(limit * 4, 256)) if limit is not None else 8192
            reader = self.to_arrow_reader(batch_size)
            refs: list[str] = []
            try:
                if cite_cols:
                    citations._drain_cite_cols(reader, cite_cols, refs, limit)
                elif "unit_ref" in cols:
                    con = core_bind.bind_connection(bucket.core, rev)
                    try:
                        citations._drain_unit_refs(con, rev, reader, refs, limit)
                    finally:
                        con.close()
                else:
                    # Fallback for arbitrary SQL projections without unit_ref: match citation ref columns.
                    all_cite_col_names = {
                        c for d in rev.relations.values() for c in d.cite_columns
                    } | {"cite"}
                    cand = [c for c in cols if c in all_cite_col_names]
                    if cand:
                        citations._drain_cite_cols(reader, cand, refs, limit)
            finally:
                reader.close()
        cache = citations.read_many(bucket.core, refs) if refs else {}
        seen: set[str] = set()
        return CitationList([_clone_if_seen(cache[r_str], seen) for r_str in refs])

    # ---- Run and recipe calls -----------------------------------------------------------

    @overload
    def run(self, fn: ToolTarget, into: str, *, columns: ColumnsSpec | None = None, bindings: BindingsSpec | None = None,
            using: str | Sequence[str] = (),
            reference: ReferenceSpec = (), batch: int | None = None, parallel: int | None = None,
            group_by: str | Sequence[str] = (), reuse: bool = True, strict: bool = False,
            on_progress: Callable[[RunProgress], Any] | None = None, max_cost: float | None = None,
            rate_limit: float | None = None, split_on_error: bool | None = None, priority: bool = False) -> Relation: ...

    @overload
    def run(self, fn: ToolTarget, into: None = None, *, columns: ColumnsSpec | None = None, bindings: BindingsSpec | None = None,
            using: str | Sequence[str] = (),
            reference: ReferenceSpec = (), batch: int | None = None, parallel: int | None = None,
            group_by: str | Sequence[str] = (), reuse: bool = True, strict: bool = False,
            on_progress: Callable[[RunProgress], Any] | None = None, max_cost: float | None = None,
            rate_limit: float | None = None, split_on_error: bool | None = None, priority: bool = False) -> Preview: ...

    def run(self, fn: ToolTarget, into: str | None = None, *, columns: ColumnsSpec | None = None,
            bindings: BindingsSpec | None = None,
            using: str | Sequence[str] = (), reference: ReferenceSpec = (), batch: int | None = None,
            parallel: int | None = None, group_by: str | Sequence[str] = (), reuse: bool = True,
            strict: bool = False, on_progress: Callable[[RunProgress], Any] | None = None,
            max_cost: float | None = None, rate_limit: float | None = None, split_on_error: bool | None = None, priority: bool = False) -> Relation | Preview:
        """Run a tool over this relation, saving into a layer or returning an unsaved Preview."""
        return self._bucket().run(
            fn, over=self, into=into, columns=columns, bindings=bindings, using=using, reference=reference,
            batch=batch, parallel=parallel, group_by=group_by, reuse=reuse, strict=strict,
            on_progress=on_progress, max_cost=max_cost, priority=priority, rate_limit=rate_limit, split_on_error=split_on_error,
        )

    def plan(self, fn: ToolTarget | None = None, into: str | None = None, *, columns: ColumnsSpec | None = None,
             bindings: BindingsSpec | None = None,
             using: str | Sequence[str] = (), reference: ReferenceSpec = (), batch: int | None = None,
             parallel: int | None = None, group_by: str | Sequence[str] = (), reuse: bool = True) -> Plan | refreshing.RefreshPlan:
        """Preview what a tool run (or this recipe's next refresh) will process or reuse."""
        if fn is None:
            target = _meta(self).recipe
            if target is None:
                raise LaceleafError("no_recipe", "this Relation has no recipe to plan; pass a tool")
            return self._bucket().plan(target, reuse=reuse)
        return self._bucket().plan(
            fn, over=self, into=into, columns=columns, bindings=bindings, using=using, reference=reference,
            batch=batch, parallel=parallel, group_by=group_by, reuse=reuse,
        )

    def refresh(
        self, *, strict: bool = False, reuse: bool = True, on_progress: Callable[[RunProgress], Any] | None = None
    ) -> Relation:
        """Refresh this recipe relation and its upstream recipe dependencies."""
        target = _meta(self).recipe
        if target is None:
            raise LaceleafError("no_recipe", "this Relation has no recipe to refresh")
        return self._bucket().refresh(target, strict=strict, reuse=reuse, on_progress=on_progress)[target]

    def row(self, unit_ref: str, *, reference: ReferenceSpec = ()) -> Unit:
        """Fetch a single input Unit handle by `unit_ref` from this relation.

        `b["files"].row(ref)` is a `File` (`.page(n)` for a page); `b["records"].row(ref).cite(...)` cites a row.
        """
        if not isinstance(unit_ref, str) or not unit_ref:
            raise LaceleafError("invalid_argument", "unit_ref must be a non-empty string")
        if not any(c.lower() == "unit_ref" for c in self.columns):
            raise LaceleafError("no_unit_ref", "row() needs a relation with a unit_ref column")
        bucket = self._bucket()
        collection = _meta(self).collection
        project = parse_relation_name(collection)[0] if collection else None
        over = self.filter(f"unit_ref = {lit(unit_ref)}")
        unit = runs.row_unit(bucket, over, _coerce_reference_handles(bucket, reference), project=project)
        if unit is None:
            raise LaceleafError("unknown_ref", f"{unit_ref!r} is not a current row of this relation")
        return unit

    def per(self, *columns: str) -> Groups:
        """Group this relation by one or more columns into a `Groups` handle for grouped tool runs."""
        if not columns:
            raise LaceleafError("invalid_argument", "per() requires at least one column name")
        check_group_by_columns(columns)
        available = list(self.columns)
        available_set = set(available)
        missing = [c for c in columns if c not in available_set]
        if missing:
            raise LaceleafError(
                "invalid_argument",
                f"column(s) {', '.join(repr(c) for c in missing)} not in relation; available columns: {available}",
            )
        return Groups(self, columns)

    def regions(self, *, box: Any = None, files: str | None = None) -> Relation:
        """Build a Regions relation over cropped bounding boxes derived from this relation."""
        return self._bucket().regions(self, box=box, files=files)

    def clips(self, seconds: float | None = None, *, files: str | None = None) -> Relation:
        """Build clips of this relation's files, or one per row with `t0, t1` columns."""
        return self._bucket().clips(self, seconds, files=files)

    # ---- File and splitter calls -----------------------------------------------------------

    def show(self, *, limit: int = DEFAULT_SHOW_LIMIT, **kwargs: Any) -> Any:
        """Render a preview of this relation for terminal or notebook display."""
        return display.show_relation(self, limit=limit, **kwargs)

    def _repr_html_(self) -> str:
        return display.as_display_view(self.show()).markup

    # ---- Search calls -----------------------------------------------------------

    def search(
        self, query: str, *, column: str | None = None, columns: str | Sequence[str] | None = None,
        limit: int | None = None, stemmer: str = "porter", stopwords: str = "english",
        strip_accents: bool = True, lower: bool = True, conjunctive: bool = True,
        fields: str | Sequence[str] | None = None, score_column: str = "score",
        snippets: bool = False, snippet_chars: int = 200, highlights: bool = False,
        surface: bool = False, where: str | None = None,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
        files: str | Sequence[str] | Relation | None = None,
    ) -> Relation:
        """Run BM25 full-text search over text columns in this relation.

            laceleaf_tools.read_pages(b, "files")      # makes b["page_text"]
            hits = b["page_text"].search('"water main"', snippets=True, highlights=True).rows()
            # hits[0]: {"file": "minutes.pdf", "page": 2, "snippet": "The council approved the water main repair",
            #   "highlights": [{"x0": 0.34, "y0": 0.08, "x1": 0.44, "y1": 0.09, "page": 2}],
            #   "unit_ref": "page_text_embedded:2.0", "score": 1.18, "text": ..., "match_spans": [...], ...}
            png = b.render_page(hits[0]["unit_ref"], page=hits[0]["page"])   # serve it at any URL
            # browser: viewer.src = <that URL>; viewer.highlights = hits[0]["highlights"]   (<laceleaf-page-viewer>; help(laceleaf.ui))

        Every bare word must match; write `a OR b` to match either, or pass `conjunctive=False` to OR them all.
        `stemmer` and `stopwords` apply only to the language they name (English by default); unspaced scripts such
        as Chinese, Japanese and Thai match without any settings, `search("浚渫")` included.
        `highlights=True` adds a `highlights` column: for each hit, a list of `{x0, y0, x1, y1, page}` boxes
        (normalized, origin top-left) covering every match in the row's text on its PDF page or image, the same
        boxes `Citation.to_dict()["highlights"]` gives for a citation of that match. A phrase match is one
        occurrence. Rows with no page geometry, such as plain table rows, get an empty list.
        `surface=True` adds a top-level nullable `surface` struct (`{"unit_ref", "page"}`) for rendering the hit's
        page or image. `where=` (with optional `params=`) and `files=` pre-filter hits before `limit` and before
        snippet/highlight computation while reusing the persisted index.
        """
        return fts.search_relation(
            self._bucket(), self, query, column=column, columns=columns, limit=limit,
            stemmer=stemmer, stopwords=stopwords, strip_accents=strip_accents, lower=lower,
            conjunctive=conjunctive, fields=fields, score_column=score_column,
            snippets=snippets, snippet_chars=snippet_chars, highlights=highlights,
            surface=surface, where=where, params=params, files=files,
        )

    def similar(
        self, query: Any = None, *, positive: Sequence[Any] | None = None, negative: Sequence[Any] | None = None,
        keywords: str | bool | None = None, limit: int | None = None, column: str = "text",
        vector_column: str | None = None, score_column: str = "score", k: int = 60, embedder: Any = None,
    ) -> Relation:
        """Rank rows in this relation by semantic vector similarity (or hybrid vector + keyword search).

        Runs over a layer made by `laceleaf_tools.embed`; the query is embedded with the layer's stored settings
        (`embedder=` overrides). `positive=`/`negative=` steer toward and away from examples. `keywords=True` (or
        other words) fuses BM25 and vector ranks with Reciprocal Rank Fusion (`k=60`).
        """
        bucket = self._bucket()
        with offline_mod.offline_scope(bucket.offline, models_dir=bucket.models_dir):
            return semantic.similar(
                self, query, positive=positive, negative=negative, keywords=keywords, limit=limit,
                column=column, vector_column=vector_column, score_column=score_column, k=k, embedder=embedder,
            )

    def similar_each(
        self, examples: Sequence[Any] | Mapping[Any, Any] | duckdb.DuckDBPyRelation, *, limit: int = 5,
        vector_column: str | None = None, examples_vector_column: str | None = None,
        score_column: str = "score", query_id_column: str = "query_id", embedder: Any = None,
    ) -> Relation:
        """Find the top similar rows in this relation for each query example, keyed by `query_id`."""
        bucket = self._bucket()
        with offline_mod.offline_scope(bucket.offline, models_dir=bucket.models_dir):
            return semantic.similar_each(
                self, examples, limit=limit, vector_column=vector_column,
                examples_vector_column=examples_vector_column, score_column=score_column,
                query_id_column=query_id_column, embedder=embedder,
            )


_RELATION_OWN_ATTRS: frozenset[str] = frozenset(Relation.__dict__)


class Groups:
    """A relation grouped by one or more columns, ready for `run()` or `plan()`."""

    def __init__(self, relation: Relation, columns: tuple[str, ...]) -> None:
        self._relation = relation
        self._columns = columns

    @property
    def columns(self) -> tuple[str, ...]:
        """Tuple of column names defining each group."""
        return self._columns

    def __repr__(self) -> str:
        return f"Groups({self._relation.name or '<query>'!r}, columns={self._columns!r})"

    def _live_over(self) -> str | Relation:
        meta = _meta(self._relation)
        if meta.collection is not None:
            return meta.collection
        try:
            sql = self._relation.sql_query()
        except duckdb.Error:
            return self._relation
        if "__duckdb_source_" in sql or "_laceleaf_filter_src" in sql or "_laceleaf_ev_sub_" in sql:
            return self._relation
        bucket = self._relation._bucket()
        try:
            base_cur, _handle = bucket._cursor_with_handle()
            with contextlib.closing(base_cur.cursor()) as cur:
                cur.sql(f"SELECT * FROM ({sql}) LIMIT 0")
        except duckdb.Error:
            return self._relation
        return sql

    def plan(self, fn: ToolTarget, into: str | None = None, *, columns: ColumnsSpec | None = None,
             bindings: BindingsSpec | None = None,
             using: str | Sequence[str] = (), reference: ReferenceSpec = (), parallel: int | None = None,
             reuse: bool = True) -> Plan:
        """Preview a grouped tool run over these groups."""
        return self._relation._bucket().plan(
            fn, over=self._live_over(), into=into, columns=columns, bindings=bindings, using=using,
            reference=reference, parallel=parallel, group_by=self._columns, reuse=reuse,
        )

    def run(self, fn: ToolTarget, into: str | None = None, *, columns: ColumnsSpec | None = None,
            bindings: BindingsSpec | None = None,
            using: str | Sequence[str] = (), reference: ReferenceSpec = (), parallel: int | None = None,
            reuse: bool = True, strict: bool = False,
            on_progress: Callable[[RunProgress], Any] | None = None,
            max_cost: float | None = None, rate_limit: float | None = None, split_on_error: bool | None = None, priority: bool = False) -> Relation | Preview:
        """Run a selection tool once per group, saving into a layer or returning an unsaved Preview."""
        return self._relation._bucket().run(
            fn, over=self._live_over(), into=into, columns=columns, bindings=bindings, using=using, reference=reference,
            parallel=parallel, group_by=self._columns, reuse=reuse, strict=strict, on_progress=on_progress,
            max_cost=max_cost, priority=priority, rate_limit=rate_limit, split_on_error=split_on_error,
        )
