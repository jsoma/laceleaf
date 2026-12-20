"""Revision-pinned connections and metadata for DuckDB relations returned by Laceleaf."""
from __future__ import annotations

import contextlib
import dataclasses
import threading
import weakref
from typing import TYPE_CHECKING, Any, cast

import duckdb

from ..errors import LaceleafError
from ..schema import lit
from .graph import project_search_chain

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..bucket import Bucket
    from ..relation import Relation
    from .catalog import Revision


def _close_bound_conn(state: list[Any]) -> None:
    cursors, lock = state[1], state[2]
    with lock:
        con = state[0]
        release = state[3]
        state[0] = None
        state[3] = None
        to_close = list(cursors.values())
        cursors.clear()
    for cur in to_close:
        with contextlib.suppress(Exception):
            cur.close()
    if con is not None:
        with contextlib.suppress(Exception):
            if release is not None:
                release(con)
            else:
                con.close()


class _BoundConn:
    """Owns one bound DuckDB connection and per-thread cursors for a revision, independent of reader pins. On close,
    `release` (if given) takes the connection back for reuse; otherwise it is closed."""

    __slots__ = (
        "revision",
        "snapshot_id",
        "con",
        "_cursors",
        "_lock",
        "_state",
        "_finalizer",
        "refcount",
        "displaced",
        "__weakref__",
    )

    def __init__(
        self, revision: int, snapshot_id: str | None, con: duckdb.DuckDBPyConnection,
        release: Callable[[duckdb.DuckDBPyConnection], None] | None = None,
    ) -> None:
        self.revision = revision
        self.snapshot_id = snapshot_id
        self.con: duckdb.DuckDBPyConnection | None = con
        self._cursors: dict[tuple[int, str | None], duckdb.DuckDBPyConnection] = {}
        self._lock = threading.Lock()
        self._state: list[Any] = [con, self._cursors, self._lock, release]
        self._finalizer = weakref.finalize(self, _close_bound_conn, self._state)
        self.refcount = 0
        self.displaced = False

    def cursor(self, project: str | None = None) -> duckdb.DuckDBPyConnection:
        key = (threading.get_ident(), project)
        with self._lock:
            con = self.con
            if con is None or self._state[0] is None:
                raise LaceleafError("closed", "bucket is closed")
            cur = self._cursors.get(key)
            if cur is None:
                cur = con.cursor()
                cur.execute(f"SET search_path = {lit(','.join(project_search_chain(project)))}")
                self._cursors[key] = cur
            return cur

    def new_cursor(self, project: str | None = None) -> duckdb.DuckDBPyConnection:
        with self._lock:
            con = self.con
            if con is None or self._state[0] is None:
                raise LaceleafError("closed", "bucket is closed")
            cur = con.cursor()
            cur.execute(f"SET search_path = {lit(','.join(project_search_chain(project)))}")
            return cur

    def close(self) -> None:
        with self._lock:
            self.con = None
        self._finalizer()


def _close_rev_handle(state: list[Any]) -> None:
    pin_ctx, bound, bucket_lock = state[0], state[1], state[2]
    state[0] = None
    state[1] = None
    if pin_ctx is not None:
        with contextlib.suppress(Exception):
            pin_ctx.__exit__(None, None, None)
    if bound is not None:
        if bucket_lock is not None:
            should_close = False
            with bucket_lock:
                bound.refcount = max(0, bound.refcount - 1)
                if bound.refcount == 0 and bound.displaced:
                    should_close = True
            if should_close:
                bound.close()
        else:
            bound.close()


class _RevisionHandle:
    """Owns one catalog reader pin and references a shared `_BoundConn`; releases pin when unreferenced or closed."""

    __slots__ = ("rev", "_bound", "_state", "_finalizer", "__weakref__")

    def __init__(
        self,
        rev: Revision,
        pin_ctx: Any,
        bound_or_con: _BoundConn | duckdb.DuckDBPyConnection,
        bucket_lock: threading.RLock | None = None,
        release: Callable[[duckdb.DuckDBPyConnection], None] | None = None,
    ) -> None:
        self.rev = rev
        if isinstance(bound_or_con, _BoundConn):
            bound = bound_or_con
            bound.refcount += 1
        else:
            bound = _BoundConn(rev.revision, None, bound_or_con, release)
            bound.refcount = 1
            bucket_lock = None
        self._bound: _BoundConn | None = bound
        self._state: list[Any] = [pin_ctx, bound, bucket_lock]
        self._finalizer = weakref.finalize(self, _close_rev_handle, self._state)

    @property
    def con(self) -> duckdb.DuckDBPyConnection | None:
        bound = self._bound
        if bound is None or self._state[1] is None:
            return None
        return bound.con

    @property
    def revision(self) -> int:
        return self.rev.revision

    def cursor(self, project: str | None = None) -> duckdb.DuckDBPyConnection:
        bound = self._bound
        if bound is None or self._state[1] is None:
            raise LaceleafError("closed", "bucket is closed")
        return bound.cursor(project)

    def new_cursor(self, project: str | None = None) -> duckdb.DuckDBPyConnection:
        bound = self._bound
        if bound is None or self._state[1] is None:
            raise LaceleafError("closed", "bucket is closed")
        return bound.new_cursor(project)

    def close(self) -> None:
        self._finalizer()
        self._bound = None


# ---------------------------------------------------------------------------
# Relation metadata & helper registry (consumed by Lanes A / B / C)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(slots=True)
class _RelationMeta:
    """What laceleaf knows about a Relation it handed out."""

    bucket: weakref.ReferenceType[Bucket] | None = None
    collection: str | None = None
    summary: Any = None
    evidence: bool = False
    recipe: str | None = None
    cite_layer: str | None = None
    split: dict[str, Any] | None = None
    rev_handle: _RevisionHandle | None = None
    parents: tuple[Relation, ...] = ()


_RELATION_META: weakref.WeakKeyDictionary[Relation, _RelationMeta] = weakref.WeakKeyDictionary()


def _meta(rel: Relation) -> _RelationMeta:
    return _RELATION_META.get(rel) or _RelationMeta()


def _set_meta(rel: Relation) -> _RelationMeta:
    meta = _RELATION_META.get(rel)
    if meta is None:
        meta = _RELATION_META[rel] = _RelationMeta()
    return meta


def _declare(rel: Relation, name: str | Relation, split: dict[str, Any]) -> Relation:
    source = name if isinstance(name, str) else _meta(name).collection
    if source is not None:
        _set_meta(rel).split = {**split, "source": source}
    return rel


def _relation_bucket(rel: Relation) -> Bucket | None:
    ref = _meta(rel).bucket
    return ref() if ref is not None else None


def _is_evidence_relation(rel: Relation) -> bool:
    return _meta(rel).evidence


def _relation(
    rel: duckdb.DuckDBPyRelation,
    bucket: Bucket | None = None,
    *,
    collection: str | None = None,
    evidence: bool = False,
    summary: Any = None,
    cite_layer: str | None = None,
    rev_handle: _RevisionHandle | None = None,
    parents: tuple[Relation, ...] = (),
) -> Relation:
    from ..relation import Relation

    rel.__class__ = Relation
    typed = cast(Relation, rel)
    if bucket is not None:
        _set_meta(typed).bucket = weakref.ref(bucket)
    if collection is not None:
        _set_meta(typed).collection = collection
        if cite_layer is None and not evidence:
            cite_layer = collection
    if evidence:
        _set_meta(typed).evidence = True
    if summary is not None:
        _set_meta(typed).summary = summary
    if cite_layer is not None and not evidence:
        _set_meta(typed).cite_layer = cite_layer
    if rev_handle is not None:
        _set_meta(typed).rev_handle = rev_handle
    if parents:
        _set_meta(typed).parents = parents
    return typed
