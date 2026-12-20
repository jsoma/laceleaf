"""Bound-connection pool, warm-bind sharing/borrowing, scratch cleanup, and connection teardown."""
from __future__ import annotations

import threading
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import duckdb

from .. import offline as offline_mod
from ..citations import sql as citations_sql
from ..schema import lit, q
from ..storage.catalog import Revision
from ..storage.graph import duckdb_evidence_ref, duckdb_ref, project_search_chain
from . import bind as core_bind
from .bind import _binding_closure, _BoundState, _citation_views_sig, _required_schemas, sync_connection
from .dep_cache import _DEP_AUX_BY_BOX
from .scan import _close_all_quietly, _close_quietly, _has_attach_errors, _read_att_key, _snapshot_rev

if TYPE_CHECKING:
    from .engine import Core


@dataclass(slots=True)
class _IdleBind:
    """A full-catalog connection that no handle holds, kept so the next one syncs it instead of binding anew."""

    con: duckdb.DuckDBPyConnection
    state: _BoundState   # what `con` has bound, and at which relations
    att_key: tuple[Any, ...]
    epoch: int   # `core._idle_epoch` at checkout: a drain since then (restore, reclaim, close) refuses it back
    rev: int = -1   # committed catalog revision for `state.rels`, or -1 if uncommitted/unknown
    lock: threading.Lock = field(default_factory=threading.Lock)   # leaf lock for ownership/borrower state; never nests _read_lock
    materialized: bool = False   # published after `_materialize_warm_conn`, safe to lend cursors at the same revision
    borrowers: int = 0           # active borrowed cursors on `con`
    mutating_borrower: bool = False   # at most one `checkout_bound` borrower creates scratch tables on `con`
    owner_released: bool = False   # owner called `_checkin_bound` while `borrowers > 0`
    poisoned: bool = False         # borrower cleanup failed or contended release; close `con` instead of pooling
    closed: bool = False           # `con` has been closed (or claimed for immediate close)
    mat_bytes: int = 0             # measured `IN_MEMORY_TABLE` bytes for tracked `$mat` tables on `con`
    mat_measured_names: frozenset[str] = field(default_factory=frozenset)  # `mat_names` snapshot matching `mat_bytes`
    offline: bool = False          # whether `con` was bound with offline DuckDB external-access lockdown


def _effective_offline(core: Core, offline: bool | None = None) -> bool:
    return bool(offline) or bool(getattr(core, "offline", False)) or offline_mod.is_offline()


_IDLE_BINDS_MAX = 2
_BUCKET_MAT_TOTAL_LIMIT = 64 * 1024 * 1024


def _in_memory_table_bytes(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute(
        "SELECT coalesce(sum(memory_usage_bytes), 0) FROM duckdb_memory() WHERE tag = 'IN_MEMORY_TABLE'"
    ).fetchone()
    return int(row[0]) if row is not None and row[0] is not None else 0


@dataclass(slots=True, weakref_slot=True)
class _BindRegistry:
    """Per-Core registry of checked-out warm connections, published shared bind, and deferred contended releases."""

    checked_out: dict[int, _IdleBind] = field(default_factory=dict)
    pending_releases: deque[_IdleBind] = field(default_factory=deque)
    shared_warm: _IdleBind | None = None


_BIND_REG_BY_IDLE: dict[int, weakref.ref[_BindRegistry]] = {}


def _drop_bind_reg(idle_id: int, _ref: object) -> None:
    _BIND_REG_BY_IDLE.pop(idle_id, None)


def _bind_registry(core: Core) -> _BindRegistry:
    reg: _BindRegistry | None = core.__dict__.get("_bind_registry")
    if reg is None:
        reg = _BindRegistry()
        core.__dict__["_bind_registry"] = reg
        core.__dict__["_checked_out_binds"] = reg.checked_out
        core.__dict__["_pending_bind_releases"] = reg.pending_releases
        idle_id = id(core._idle_binds)
        _BIND_REG_BY_IDLE[idle_id] = weakref.ref(reg, partial(_drop_bind_reg, idle_id))
    return reg


def _close_entry_once(entry: _IdleBind) -> None:
    with entry.lock:
        if entry.closed:
            return
        entry.closed = True
    _close_quietly(entry.con)


def _drain_pending_releases_locked(reg: _BindRegistry) -> list[duckdb.DuckDBPyConnection]:
    """Drain deferred bind releases while `read_lock` is held. Caller closes returned connections outside the lock."""
    to_close: list[duckdb.DuckDBPyConnection] = []
    while True:
        try:
            entry = reg.pending_releases.popleft()
        except IndexError:
            break
        with entry.lock:
            entry.materialized = False
            owner_released = entry.owner_released
            if owner_released and entry.borrowers == 0 and not entry.closed:
                entry.closed = True
                to_close.append(entry.con)
        if owner_released and reg.checked_out.get(id(entry.con)) is entry:
            del reg.checked_out[id(entry.con)]
        if reg.shared_warm is entry:
            reg.shared_warm = None
    return to_close


def get_bound_mat_names(core: Core, con: duckdb.DuckDBPyConnection) -> set[str] | None:
    """Return the tracked materialized relation names for a checked-out connection, or None if untracked."""
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    result: set[str] | None = None
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        entry = reg.checked_out.get(id(con))
        if entry is not None:
            result = set(entry.state.mat_names)
    _close_all_quietly(drained_cons)
    return result


def available_mat_budget(
    core: Core, con: duckdb.DuckDBPyConnection, *, per_conn_limit: int,
) -> int:
    """Return remaining `$mat` byte budget for `con` under `per_conn_limit` and `_BUCKET_MAT_TOTAL_LIMIT`.
    Counts other active checked-out `$mat` entries (which cannot be evicted); idle entries are excluded because
    `publish_warm_bind` evicts idle `$mat` binds when needed."""
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    other_active_bytes = 0
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        seen: set[int] = set()
        for entry in reg.checked_out.values():
            eid = id(entry)
            if eid in seen or entry.con is con:
                continue
            seen.add(eid)
            if entry.mat_bytes > 0:
                other_active_bytes += entry.mat_bytes
        if (
            (shared := reg.shared_warm) is not None
            and id(shared) not in seen
            and shared.con is not con
            and shared.mat_bytes > 0
        ):
            other_active_bytes += shared.mat_bytes
    _close_all_quietly(drained_cons)
    bucket_remaining = max(0, max(0, _BUCKET_MAT_TOTAL_LIMIT) - other_active_bytes)
    return max(0, min(per_conn_limit, bucket_remaining))


def _retained_mat_bytes_locked(core: Core, reg: _BindRegistry) -> int:
    """Total tracked `$mat` bytes across idle and active checked-out binds. Caller holds `core._read_lock`."""
    seen: set[int] = set()
    total = 0
    for entry in core._idle_binds:
        eid = id(entry)
        if eid not in seen:
            seen.add(eid)
            total += entry.mat_bytes
    for entry in reg.checked_out.values():
        eid = id(entry)
        if eid not in seen:
            seen.add(eid)
            total += entry.mat_bytes
    if (shared := reg.shared_warm) is not None and id(shared) not in seen:
        total += shared.mat_bytes
    return total


def _evict_idle_mat_over_budget_locked(core: Core, reg: _BindRegistry) -> list[duckdb.DuckDBPyConnection]:
    """Evict oldest idle `$mat`-holding binds while bucket `$mat` bytes exceed `_BUCKET_MAT_TOTAL_LIMIT`.
    Caller holds `core._read_lock` and must close returned connections outside the lock."""
    evicted_cons: list[duckdb.DuckDBPyConnection] = []
    limit = max(0, _BUCKET_MAT_TOTAL_LIMIT)
    total = _retained_mat_bytes_locked(core, reg)
    while total > limit:
        idx = next((i for i, e in enumerate(core._idle_binds) if e.mat_bytes > 0), -1)
        if idx == -1:
            break
        evicted = core._idle_binds.pop(idx)
        total -= evicted.mat_bytes
        evicted.mat_bytes = 0
        evicted.mat_measured_names = frozenset()
        with evicted.lock:
            if not evicted.closed:
                evicted.closed = True
                evicted_cons.append(evicted.con)
    return evicted_cons


def publish_warm_bind(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    mat_names: AbstractSet[str],
    *,
    mat_bytes: int | None = None,
) -> None:
    """Record materialized relations on a checked-out warm connection and publish it for same-revision borrows."""
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    evicted_cons: list[duckdb.DuckDBPyConnection] = []
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        entry = reg.checked_out.get(id(con))
        if entry is not None:
            entry.state.mat_names = set(mat_names)
            if not entry.state.mat_names:
                entry.mat_bytes = 0
                entry.mat_measured_names = frozenset()
            elif mat_bytes is not None:
                entry.mat_bytes = max(0, int(mat_bytes))
                entry.mat_measured_names = frozenset(entry.state.mat_names)
            with entry.lock:
                if (
                    not core._closed
                    and not entry.owner_released
                    and not entry.poisoned
                    and not entry.closed
                    and entry.epoch == core._idle_epoch[0]
                ):
                    entry.materialized = True
                    reg.shared_warm = entry
            evicted_cons = _evict_idle_mat_over_budget_locked(core, reg)
    _close_all_quietly(drained_cons)
    _close_all_quietly(evicted_cons)


def discard_checked_out_bind(core: Core, con: duckdb.DuckDBPyConnection) -> None:
    """Forget a checked-out connection whose initialization failed before it was wrapped in a handle."""
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        entry = reg.checked_out.pop(id(con), None)
        if entry is not None:
            with entry.lock:
                entry.materialized = False
                entry.poisoned = True
            if reg.shared_warm is entry:
                reg.shared_warm = None
    _close_all_quietly(drained_cons)


def _drain_idle_binds(idle: list[_IdleBind], read_lock: threading.Lock, epoch: list[int]) -> None:
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    with read_lock:
        drained, idle[:] = list(idle), []
        epoch[0] += 1
        reg_ref = _BIND_REG_BY_IDLE.get(id(idle))
        if reg_ref is not None and (reg := reg_ref()) is not None:
            drained_cons = _drain_pending_releases_locked(reg)
            for key, entry in list(reg.checked_out.items()):
                with entry.lock:
                    owner_released = entry.owner_released
                    if owner_released and entry.borrowers == 0 and not entry.closed:
                        entry.closed = True
                        drained_cons.append(entry.con)
                if owner_released and reg.checked_out.get(key) is entry:
                    del reg.checked_out[key]
            if (shared := reg.shared_warm) is not None:
                with shared.lock:
                    shared.materialized = False
                reg.shared_warm = None
    for entry in drained:
        _close_entry_once(entry)
    _close_all_quietly(drained_cons)


def _close_idle_read_conn(
    read_lock: threading.Lock, idle: list[_IdleBind], epoch: list[int],
) -> None:
    _drain_idle_binds(idle, read_lock, epoch)


def _close_core_conns(
    dep_box: list[Any], dep_lock: threading.RLock, read_lock: threading.Lock,
    idle: list[_IdleBind], epoch: list[int],
) -> None:
    with dep_lock:
        dep_con, dep_box[0] = dep_box[0], None
        aux_ref = _DEP_AUX_BY_BOX.get(id(dep_box))
        if aux_ref is not None and (aux := aux_ref()) is not None:
            aux.reset_conn()
            aux.by_sql.clear()
    _close_quietly(dep_con)
    _drain_idle_binds(idle, read_lock, epoch)


def _entry_matches_rev(
    entry: _IdleBind,
    snap: Revision,
    needed: AbstractSet[str],
    need_citations: bool,
    req_schemas: AbstractSet[str] | None = None,
) -> bool:
    return (
        entry.state.rels == snap.relations
        and needed <= entry.state.bound_names
        and (not need_citations or entry.state.citations_bound)
        and not (needed & entry.state.unchecked)
        and (req_schemas is None or req_schemas <= entry.state.schemas)
    )


def _bound_overlap(entry: _IdleBind, snap: Revision, *, weight_mat: bool) -> int:
    rels = entry.state.rels
    mat_names = entry.state.mat_names
    return sum(
        (2 if (weight_mat and k in mat_names) else 1)
        for k in entry.state.bound_names
        if (prev := rels.get(k)) is not None and snap.relations.get(k) == prev
    )


def _pick_idle_or_shared(
    core: Core,
    snap: Revision,
    att_key: tuple[Any, ...],
    needed: AbstractSet[str],
    need_citations: bool,
    req_schemas: AbstractSet[str] | None = None,
    *,
    offline: bool = False,
) -> tuple[int, _IdleBind | None, _IdleBind | None]:
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    try:
        with core._read_lock:
            reg = _bind_registry(core)
            drained_cons = _drain_pending_releases_locked(reg)
            epoch = core._idle_epoch[0]
            best_idx = -1
            best_overlap = -1
            for i in range(len(core._idle_binds) - 1, -1, -1):
                cand = core._idle_binds[i]
                if cand.att_key != att_key or cand.offline != offline:
                    continue
                if _entry_matches_rev(cand, snap, needed, need_citations, req_schemas):
                    return epoch, core._idle_binds.pop(i), None
                overlap = _bound_overlap(cand, snap, weight_mat=True)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_idx = i
            shared = reg.shared_warm
            if (
                shared is not None
                and shared.att_key == att_key
                and shared.offline == offline
                and shared.epoch == epoch
                and _entry_matches_rev(shared, snap, needed, need_citations, req_schemas)
            ):
                with shared.lock:
                    if (
                        shared.materialized
                        and not shared.owner_released
                        and not shared.poisoned
                        and not shared.closed
                        and shared.borrowers == 0
                        and not shared.mutating_borrower
                    ):
                        shared.borrowers += 1
                        shared.mutating_borrower = True
                        return epoch, None, shared
                    if shared.owner_released or shared.poisoned or shared.closed:
                        reg.shared_warm = None
            if best_idx != -1:
                return epoch, core._idle_binds.pop(best_idx), None
            return epoch, None, None
    finally:
        _close_all_quietly(drained_cons)


def _try_borrow_shared_readonly_locked(
    reg: _BindRegistry,
    snap: Revision,
    att_key: tuple[Any, ...],
    epoch: int,
    needed: AbstractSet[str],
    need_citations: bool,
    req_schemas: AbstractSet[str],
    *,
    offline: bool = False,
) -> _IdleBind | None:
    """Attempt a concurrent read-only borrow of `reg.shared_warm`. Caller holds `core._read_lock`."""
    shared = reg.shared_warm
    if (
        shared is None
        or shared.att_key != att_key
        or shared.offline != offline
        or shared.epoch != epoch
        or not _entry_matches_rev(shared, snap, needed, need_citations, req_schemas)
    ):
        return None
    with shared.lock:
        if (
            shared.materialized
            and not shared.owner_released
            and not shared.poisoned
            and not shared.closed
            and not shared.mutating_borrower
        ):
            shared.borrowers += 1
            return shared
        if shared.owner_released or shared.poisoned or shared.closed:
            reg.shared_warm = None
    return None


def _pick_idle_for_read_cursor_locked(
    idle: list[_IdleBind],
    snap: Revision,
    att_key: tuple[Any, ...],
    needed: AbstractSet[str],
    need_citations: bool,
    req_schemas: AbstractSet[str],
    *,
    uncommitted: bool,
    offline: bool = False,
) -> tuple[_IdleBind | None, bool]:
    """Select an idle bind for `checkout_read_cursor`. Caller holds `core._read_lock`."""
    exact_rels_idx = -1
    best_idx = -1
    best_overlap = -1
    for i in range(len(idle) - 1, -1, -1):
        cand = idle[i]
        if cand.att_key != att_key or cand.offline != offline:
            continue
        if _entry_matches_rev(cand, snap, needed, need_citations, req_schemas):
            return idle.pop(i), True
        if cand.state.rels == snap.relations:
            if exact_rels_idx == -1:
                exact_rels_idx = i
            continue
        if cand.state.mat_names and (uncommitted or (cand.rev >= 0 and cand.rev == snap.revision)):
            continue
        overlap = _bound_overlap(cand, snap, weight_mat=not uncommitted)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = i

    chosen = exact_rels_idx if exact_rels_idx != -1 else best_idx
    return (idle.pop(chosen), False) if chosen != -1 else (None, False)


def _pick_read_cursor_entry(
    core: Core,
    snap: Revision,
    att_key: tuple[Any, ...],
    needed: AbstractSet[str],
    need_citations: bool,
    req_schemas: AbstractSet[str],
    *,
    uncommitted: bool,
    offline: bool = False,
) -> tuple[int, _IdleBind | None, _IdleBind | None, bool]:
    """Select `shared_warm` (concurrent read-only borrow) or an idle bind for `checkout_read_cursor`."""
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    try:
        with core._read_lock:
            reg = _bind_registry(core)
            drained_cons = _drain_pending_releases_locked(reg)
            epoch = core._idle_epoch[0]
            if core._closed:
                return epoch, None, None, False
            shared = _try_borrow_shared_readonly_locked(
                reg, snap, att_key, epoch, needed, need_citations, req_schemas, offline=offline,
            )
            if shared is not None:
                return epoch, None, shared, True
            idle_entry, exact = _pick_idle_for_read_cursor_locked(
                core._idle_binds,
                snap,
                att_key,
                needed,
                need_citations,
                req_schemas,
                uncommitted=uncommitted,
                offline=offline,
            )
            return epoch, idle_entry, None, exact
    finally:
        _close_all_quietly(drained_cons)


def _once_release(
    release: Callable[[duckdb.DuckDBPyConnection], None],
) -> Callable[[duckdb.DuckDBPyConnection], None]:
    """Wrap a pool release callback so each checkout or borrow can release its ownership at most once."""
    lock = threading.Lock()
    done = False

    def _release_once(con: duckdb.DuckDBPyConnection) -> None:
        nonlocal done
        with lock:
            if done:
                return
            done = True
        release(con)

    return _release_once


def _borrow_cursor(
    core: Core, shared: _IdleBind, *, mutating: bool,
) -> tuple[duckdb.DuckDBPyConnection, Callable[[duckdb.DuckDBPyConnection], None]] | None:
    """A cursor on `shared` and its release function, or None (after undoing the borrow) if the connection is unusable."""
    try:
        cur = shared.con.cursor()
    except Exception:
        drained_cons: list[duckdb.DuckDBPyConnection] = []
        close_shared = False
        with core._read_lock:
            reg = _bind_registry(core)
            drained_cons = _drain_pending_releases_locked(reg)
            with shared.lock:
                if mutating:
                    shared.mutating_borrower = False
                shared.borrowers = max(0, shared.borrowers - 1)
                shared.poisoned = True
                shared.materialized = False
                owner_released = shared.owner_released
                if owner_released and shared.borrowers == 0 and not shared.closed:
                    shared.closed = True
                    close_shared = True
            if reg.shared_warm is shared:
                reg.shared_warm = None
            if owner_released and reg.checked_out.get(id(shared.con)) is shared:
                del reg.checked_out[id(shared.con)]
        _close_all_quietly(drained_cons)
        if close_shared:
            _close_quietly(shared.con)
        return None
    release = _release_borrowed_bound if mutating else _release_readonly_borrow
    return cur, _once_release(partial(release, core, shared))


def checkout_bound(
    core: Core, rev: Revision, *, offline: bool | None = None,
) -> tuple[duckdb.DuckDBPyConnection, Callable[[duckdb.DuckDBPyConnection], None] | None]:
    """A connection with the whole catalog bound at `rev`, and the function that hands it back when its holder is
    done (None: close it). An idle connection is synced to `rev`, rebinding only the views whose relations changed;
    binding a nested view makes DuckDB bind every view under it, so a cold bind costs far more than a sync."""
    eff_offline = _effective_offline(core, offline)
    snap = _snapshot_rev(rev)
    att_key = None if core._closed else _read_att_key(core, snap.relations)
    if att_key is None:
        with offline_mod.offline_scope(eff_offline):
            return core_bind.bind_connection(core, snap), None
    closure = _binding_closure(snap, None)
    needed, need_citations, deferred = closure
    epoch, entry, borrowed = _pick_idle_or_shared(
        core, snap, att_key, needed, need_citations, offline=eff_offline,
    )
    if borrowed is not None and (lent := _borrow_cursor(core, borrowed, mutating=True)) is not None:
        return lent
    if entry is not None:
        try:
            sync_connection(core, entry.con, snap, entry.state, closure=closure)
        except duckdb.Error:
            _close_entry_once(entry)
            entry = None
        else:
            if _has_attach_errors(core):
                _close_entry_once(entry)
                with offline_mod.offline_scope(eff_offline):
                    return core_bind.bind_connection(core, snap), None
            entry.rev = snap.revision
            if not entry.state.mat_names:
                entry.mat_bytes = 0
                entry.mat_measured_names = frozenset()
    if entry is None:
        view_sql: dict[str, str] = {}
        with offline_mod.offline_scope(eff_offline):
            con = core_bind.bind_connection(core, snap, view_sql=view_sql)
        if _has_attach_errors(core):   # bound with offline views: never reuse it
            return con, None
        cite_sig = _citation_views_sig(snap, deferred, needed) if need_citations else None
        state = _BoundState(
            dict(snap.relations), set(needed), _required_schemas(core, snap, needed, None, True), need_citations, view_sql,
            citations_sig=cite_sig,
        )
        entry = _IdleBind(con, state, att_key, epoch, rev=snap.revision, offline=eff_offline)
    else:
        with entry.lock:
            entry.epoch = epoch
            entry.materialized = False
            entry.owner_released = False
            entry.poisoned = False
            entry.borrowers = 0
            entry.mutating_borrower = False
            entry.closed = False
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        reg.checked_out[id(entry.con)] = entry
    _close_all_quietly(drained_cons)
    return entry.con, _once_release(partial(_checkin_bound, core, entry))


def _bind_fresh_scoped(
    core: Core,
    snap: Revision,
    target_tuple: tuple[str, ...] | None,
    closure: tuple[set[str], bool, set[str]],
    project: str | None,
    *,
    offline: bool = False,
) -> tuple[duckdb.DuckDBPyConnection, _BoundState]:
    needed, need_citations, deferred = closure
    view_sql: dict[str, str] = {}
    with offline_mod.offline_scope(offline):
        fresh = core_bind.bind_connection(core, snap, project=project, targets=target_tuple, closure=closure, view_sql=view_sql)
    if project is not None:
        fresh.execute("SET search_path = 'main'")
    cite_sig = _citation_views_sig(snap, deferred, needed) if need_citations else None
    fresh_state = _BoundState(
        dict(snap.relations),
        set(needed),
        _required_schemas(core, snap, needed, project, target_tuple is None),
        need_citations,
        view_sql,
        citations_sig=cite_sig,
    )
    return fresh, fresh_state


def _make_ensure_bound(
    core: Core,
    snap: Revision,
    project: str | None,
    bound_con: duckdb.DuckDBPyConnection,
    bound_state: _BoundState,
    idle_entry: _IdleBind | None,
) -> Callable[[Iterable[str]], None]:
    def _ensure(extra_targets: Iterable[str]) -> None:
        missing = [t for t in dict.fromkeys(extra_targets) if t in snap.relations and t not in bound_state.bound_names]
        if not missing:
            return
        sync_connection(core, bound_con, snap, bound_state, project=project, targets=missing)
        if idle_entry is not None and _has_attach_errors(core):
            with idle_entry.lock:
                idle_entry.poisoned = True
                idle_entry.epoch = -1

    return _ensure


def checkout_scoped_bound(
    core: Core,
    rev: Revision,
    *,
    targets: Iterable[str] | None = None,
    project: str | None = None,
    offline: bool | None = None,
) -> tuple[
    duckdb.DuckDBPyConnection,
    Callable[[duckdb.DuckDBPyConnection], None] | None,
    Callable[[Iterable[str]], None] | None,
]:
    """Checkout a bound connection synced to `targets` (or full catalog when `targets is None`), borrowing `shared_warm` when matched."""
    eff_offline = _effective_offline(core, offline)
    if targets is None:
        con, release = checkout_bound(core, rev, offline=eff_offline)
        return con, release, None
    target_tuple = tuple(dict.fromkeys(targets))
    snap = _snapshot_rev(rev)
    att_key = None if core._closed else _read_att_key(core, snap.relations)
    closure = _binding_closure(snap, target_tuple)
    needed, need_citations, _ = closure
    if att_key is None:
        con, state = _bind_fresh_scoped(core, snap, target_tuple, closure, project, offline=eff_offline)
        return con, None, _make_ensure_bound(core, snap, project, con, state, None)

    req_schemas = _required_schemas(core, snap, needed, project, False)
    epoch, entry, borrowed = _pick_idle_or_shared(
        core, snap, att_key, needed, need_citations, req_schemas, offline=eff_offline,
    )
    if borrowed is not None and (lent := _borrow_cursor(core, borrowed, mutating=True)) is not None:
        return lent[0], lent[1], None
    if entry is not None:
        try:
            sync_connection(core, entry.con, snap, entry.state, project=project, targets=target_tuple, closure=closure)
        except duckdb.Error:
            _close_entry_once(entry)
            entry = None
        else:
            if _has_attach_errors(core):
                _close_entry_once(entry)
                con, state = _bind_fresh_scoped(core, snap, target_tuple, closure, project, offline=eff_offline)
                return con, None, _make_ensure_bound(core, snap, project, con, state, None)
            entry.rev = snap.revision
            if not entry.state.mat_names:
                entry.mat_bytes = 0
                entry.mat_measured_names = frozenset()
    if entry is None:
        con, state = _bind_fresh_scoped(core, snap, target_tuple, closure, project, offline=eff_offline)
        if _has_attach_errors(core):
            return con, None, _make_ensure_bound(core, snap, project, con, state, None)
        entry = _IdleBind(con, state, att_key, epoch, rev=snap.revision, offline=eff_offline)
    else:
        with entry.lock:
            entry.epoch = epoch
            entry.materialized = False
            entry.owner_released = False
            entry.poisoned = False
            entry.borrowers = 0
            entry.mutating_borrower = False
            entry.closed = False
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        reg.checked_out[id(entry.con)] = entry
    _close_all_quietly(drained_cons)
    return entry.con, _once_release(partial(_checkin_bound, core, entry)), _make_ensure_bound(core, snap, project, entry.con, entry.state, entry)


def _drop_checked_out_and_close(core: Core, entry: _IdleBind) -> None:
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        if reg.checked_out.get(id(entry.con)) is entry:
            del reg.checked_out[id(entry.con)]
    _close_all_quietly(drained_cons)
    _close_entry_once(entry)


def _requeue_read_cursor_locked(
    core: Core,
    reg: _BindRegistry,
    entry: _IdleBind,
    mat_bytes: int,
    mat_measured_names: frozenset[str],
    *,
    uncommitted: bool,
) -> list[duckdb.DuckDBPyConnection]:
    """Requeue a read-cursor entry without evicting committed `$mat` idle binds for an uncommitted tx."""
    if not (uncommitted and not entry.state.mat_names and len(core._idle_binds) >= _IDLE_BINDS_MAX):
        return _requeue_idle_bind_locked(core, reg, entry, mat_bytes, mat_measured_names)
    evicted_cons: list[duckdb.DuckDBPyConnection] = []
    unmat_idx = next((i for i, e in enumerate(core._idle_binds) if not e.state.mat_names), -1)
    if unmat_idx == -1:
        with entry.lock:
            if not entry.closed:
                entry.closed = True
                evicted_cons.append(entry.con)
        return evicted_cons
    evicted = core._idle_binds.pop(unmat_idx)
    evicted.mat_bytes = 0
    evicted.mat_measured_names = frozenset()
    with evicted.lock:
        if not evicted.closed:
            evicted.closed = True
            evicted_cons.append(evicted.con)
    evicted_cons.extend(_requeue_idle_bind_locked(core, reg, entry, mat_bytes, mat_measured_names))
    return evicted_cons


def _checkin_read_cursor_entry(core: Core, entry: _IdleBind, *, uncommitted: bool) -> None:
    """Return an exclusively checked-out read-cursor entry to `_idle_binds` (no scratch cleanup needed)."""
    with entry.lock:
        if entry.closed:
            return
        abandon = entry.poisoned or core._closed or entry.epoch != core._idle_epoch[0] or _has_attach_errors(core)
    if abandon:
        _drop_checked_out_and_close(core, entry)
        return
    try:
        mat_bytes, mat_measured_names = _measure_checkin_mat_bytes(entry, dropped_mat=False)
    except Exception:
        _drop_checked_out_and_close(core, entry)
        return

    drained_cons: list[duckdb.DuckDBPyConnection] = []
    evicted_cons: list[duckdb.DuckDBPyConnection] = []
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        if reg.checked_out.get(id(entry.con)) is entry:
            del reg.checked_out[id(entry.con)]
        requeue = False
        with entry.lock:
            if not entry.closed:
                if core._closed or entry.poisoned or entry.epoch != core._idle_epoch[0] or _has_attach_errors(core):
                    entry.closed = True
                    evicted_cons.append(entry.con)
                else:
                    entry.materialized = False
                    entry.owner_released = False
                    requeue = True
        if requeue:
            evicted_cons.extend(
                _requeue_read_cursor_locked(core, reg, entry, mat_bytes, mat_measured_names, uncommitted=uncommitted)
            )
    _close_all_quietly(drained_cons)
    _close_all_quietly(evicted_cons)


def _register_checked_out(core: Core, entry: _IdleBind) -> None:
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    with core._read_lock:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        reg.checked_out[id(entry.con)] = entry
    _close_all_quietly(drained_cons)


@dataclass(slots=True)
class _ReadSpec:
    snap: Revision
    att_key: tuple[Any, ...]
    target_tuple: tuple[str, ...] | None
    closure: tuple[set[str], bool, set[str]]
    project: str | None
    uncommitted: bool
    offline: bool


def _prepare_read_cursor_entry(
    core: Core,
    spec: _ReadSpec,
    epoch: int,
    entry: _IdleBind | None,
    *,
    exact_match: bool,
) -> tuple[_IdleBind | None, duckdb.DuckDBPyConnection | None]:
    """Sync or freshly bind an entry for `checkout_read_cursor`; returns `(entry, None)` or `(None, standalone)`."""
    if entry is not None and not exact_match:
        try:
            sync_connection(
                core, entry.con, spec.snap, entry.state,
                project=spec.project, targets=spec.target_tuple, closure=spec.closure,
            )
        except Exception as exc:
            _close_entry_once(entry)
            if not isinstance(exc, duckdb.Error):
                raise
            entry = None
        else:
            if _has_attach_errors(core):
                _close_entry_once(entry)
                with offline_mod.offline_scope(spec.offline):
                    return None, core_bind.bind_connection(
                        core, spec.snap, project=spec.project, targets=spec.target_tuple, closure=spec.closure
                    )
            entry.rev = -1 if spec.uncommitted else spec.snap.revision
            if not entry.state.mat_names:
                entry.mat_bytes = 0
                entry.mat_measured_names = frozenset()
    elif entry is not None and not spec.uncommitted and entry.rev < 0:
        entry.rev = spec.snap.revision

    if entry is None:
        con, state = _bind_fresh_scoped(
            core, spec.snap, spec.target_tuple, spec.closure, spec.project, offline=spec.offline,
        )
        if _has_attach_errors(core):
            if spec.project is not None:
                con.execute(f"SET search_path = {lit(','.join(project_search_chain(spec.project)))}")
            return None, con
        return _IdleBind(
            con, state, spec.att_key, epoch, rev=-1 if spec.uncommitted else spec.snap.revision, offline=spec.offline,
        ), None

    with entry.lock:
        entry.epoch = epoch
        entry.materialized = False
        entry.owner_released = False
        entry.poisoned = False
        entry.borrowers = 0
        entry.mutating_borrower = False
        entry.closed = False
    return entry, None


def _set_project_search_path(con: duckdb.DuckDBPyConnection, project: str | None) -> None:
    if project is not None:
        con.execute(f"SET search_path = {lit(','.join(project_search_chain(project)))}")


def _bind_standalone_read(
    core: Core,
    snap: Revision,
    *,
    project: str | None,
    targets: tuple[str, ...] | None,
    offline: bool,
) -> duckdb.DuckDBPyConnection:
    with offline_mod.offline_scope(offline):
        return core_bind.bind_connection(core, snap, project=project, targets=targets)


@contextmanager
def checkout_read_cursor(
    core: Core,
    rev: Revision,
    *,
    project: str | None = None,
    targets: Iterable[str] | None = None,
    offline: bool | None = None,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Checkout a read-only cursor at `rev`, borrowing `shared_warm` concurrently when matched or reusing `_idle_binds`."""
    eff_offline = _effective_offline(core, offline)
    snap = _snapshot_rev(rev)
    uncommitted = bool(getattr(snap, "uncommitted", False))
    target_tuple = tuple(dict.fromkeys(targets)) if targets is not None else None
    att_key = None if core._closed else _read_att_key(core, snap.relations)
    if att_key is None:
        standalone = _bind_standalone_read(core, snap, project=project, targets=target_tuple, offline=eff_offline)
        try:
            yield standalone
        finally:
            _close_quietly(standalone)
        return

    closure = _binding_closure(snap, target_tuple)
    needed, need_citations, _ = closure
    req_schemas = _required_schemas(core, snap, needed, project, target_tuple is None)
    epoch, entry, borrowed, exact_match = _pick_read_cursor_entry(
        core, snap, att_key, needed, need_citations, req_schemas, uncommitted=uncommitted, offline=eff_offline,
    )
    if borrowed is not None and (lent := _borrow_cursor(core, borrowed, mutating=False)) is not None:
        cur, release = lent
        try:
            _set_project_search_path(cur, project)
            yield cur
        finally:
            release(cur)
        return

    spec = _ReadSpec(snap, att_key, target_tuple, closure, project, uncommitted, eff_offline)
    entry, standalone_con = _prepare_read_cursor_entry(core, spec, epoch, entry, exact_match=exact_match)
    if standalone_con is not None:
        try:
            yield standalone_con
        finally:
            _close_quietly(standalone_con)
        return
    assert entry is not None

    _register_checked_out(core, entry)
    cur_con: duckdb.DuckDBPyConnection | None = None
    try:
        try:
            cur_con = entry.con.cursor()
        except Exception:
            with entry.lock:
                entry.poisoned = True
            raise
        _set_project_search_path(cur_con, project)
        yield cur_con
    finally:
        _close_quietly(cur_con)
        _checkin_read_cursor_entry(core, entry, uncommitted=uncommitted)


def _cleanup_scratch(con: duckdb.DuckDBPyConnection, entry: _IdleBind, *, reset_search_path: bool) -> bool:
    """Drop temporary views/tables and non-`$mat` scratch tables while preserving tracked `$mat` tables.
    Returns True if any `_laceleaf.*$mat` table was dropped."""
    dropped_mat = False
    for (name,) in con.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal AND temporary").fetchall():
        con.unregister(name)
    for schema, table, temporary in con.execute(
        "SELECT schema_name, table_name, temporary FROM duckdb_tables() "
        "WHERE NOT internal AND (temporary OR database_name = current_database())"
    ).fetchall():
        if temporary:
            con.execute(f"DROP TABLE IF EXISTS temp.{q(schema)}.{q(table)}")
            continue
        if (
            schema == "_laceleaf"
            and table.endswith("$mat")
            and (rel_name := table[: -len("$mat")]) in entry.state.mat_names
            and rel_name in entry.state.bound_names
        ):
            continue
        con.execute(f"DROP TABLE IF EXISTS {q(schema)}.{q(table)}")
        if schema == "_laceleaf" and table.endswith("$mat"):
            dropped_mat = True
            rel_name = table[: -len("$mat")]
            entry.state.mat_names.discard(rel_name)
            if rel_name in entry.state.rels:
                desc = entry.state.rels[rel_name]   # unbound with its companion, as a changed relation is
                if not citations_sql.is_internal_name(rel_name) and desc.policy != "view" and desc.cite_columns:
                    con.execute(f"DROP VIEW IF EXISTS {duckdb_evidence_ref(rel_name, desc)}")
                    entry.state.view_sql.pop(citations_sql.evidence_view_key(rel_name), None)
                con.execute(f"DROP VIEW IF EXISTS {duckdb_ref(rel_name, desc)}")
                entry.state.bound_names.discard(rel_name)
    if reset_search_path:
        con.execute("SET search_path = 'main'")
    return dropped_mat


def _measure_checkin_mat_bytes(entry: _IdleBind, *, dropped_mat: bool) -> tuple[int, frozenset[str]]:
    """Return `(mat_bytes, mat_measured_names)` for `entry` outside `_read_lock`, avoiding steady-state queries."""
    cur_mat_names = frozenset(entry.state.mat_names)
    if not cur_mat_names:
        return 0, frozenset()
    if dropped_mat or entry.mat_bytes == 0 or cur_mat_names != entry.mat_measured_names:
        return max(0, _in_memory_table_bytes(entry.con)), cur_mat_names
    return entry.mat_bytes, entry.mat_measured_names


def _requeue_idle_bind_locked(
    core: Core, reg: _BindRegistry, entry: _IdleBind, mat_bytes: int, mat_measured_names: frozenset[str],
) -> list[duckdb.DuckDBPyConnection]:
    """Append `entry` to `core._idle_binds`, enforce `_IDLE_BINDS_MAX` and `_BUCKET_MAT_TOTAL_LIMIT`,
    and return evicted connections to close outside `core._read_lock`."""
    evicted_cons: list[duckdb.DuckDBPyConnection] = []
    entry.mat_bytes = mat_bytes
    entry.mat_measured_names = mat_measured_names
    core._idle_binds.append(entry)
    if len(core._idle_binds) > _IDLE_BINDS_MAX:
        oldest = core._idle_binds.pop(0)
        oldest.mat_bytes = 0
        oldest.mat_measured_names = frozenset()
        with oldest.lock:
            if not oldest.closed:
                oldest.closed = True
                evicted_cons.append(oldest.con)
    evicted_cons.extend(_evict_idle_mat_over_budget_locked(core, reg))
    return evicted_cons


def _finish_checkin_bound(core: Core, entry: _IdleBind) -> None:
    """Clean scratch state and return an unowned, unborrowed connection to the idle list (or close it)."""
    with entry.lock:
        if entry.closed:
            return
        abandon = entry.poisoned or core._closed or entry.epoch != core._idle_epoch[0]
        if abandon:
            entry.closed = True
    if abandon:
        _close_quietly(entry.con)
        return
    try:
        dropped_mat = _cleanup_scratch(entry.con, entry, reset_search_path=True)
        mat_bytes, mat_measured_names = _measure_checkin_mat_bytes(entry, dropped_mat=dropped_mat)
    except Exception:
        _close_entry_once(entry)
        return
    # This can run from a handle's finalizer, possibly while this thread holds the lock: never wait for it.
    if not core._read_lock.acquire(blocking=False):
        _close_entry_once(entry)
        return
    evicted_cons: list[duckdb.DuckDBPyConnection] = []
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    try:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        requeue = False
        with entry.lock:
            if not entry.closed:
                if core._closed or entry.poisoned or entry.epoch != core._idle_epoch[0]:
                    entry.closed = True
                    evicted_cons.append(entry.con)
                else:
                    entry.materialized = False
                    entry.owner_released = False
                    requeue = True
        if requeue:
            evicted_cons.extend(_requeue_idle_bind_locked(core, reg, entry, mat_bytes, mat_measured_names))
    finally:
        core._read_lock.release()
    _close_all_quietly(drained_cons)
    _close_all_quietly(evicted_cons)


def _release_borrower_state(
    entry: _IdleBind, *, cleanup_failed: bool, contended: bool, mutating: bool = True,
) -> tuple[bool, bool, bool]:
    """Decrement a borrower on `entry` under `entry.lock`; return `(owner_released, close_con, finish_owner)`."""
    with entry.lock:
        if cleanup_failed:
            entry.poisoned = True
            entry.materialized = False
        if mutating:
            entry.mutating_borrower = False
        entry.borrowers = max(0, entry.borrowers - 1)
        owner_released = entry.owner_released
        if not (owner_released and entry.borrowers == 0 and not entry.closed):
            return owner_released, False, False
        if contended or entry.poisoned:
            entry.closed = True
            return owner_released, True, False
        return owner_released, False, True


def _release_readonly_borrow(core: Core, entry: _IdleBind, cur: duckdb.DuckDBPyConnection) -> None:
    """Release a read-only cursor borrowed from a published warm connection (no scratch cleanup needed)."""
    _close_quietly(cur)
    if not core._read_lock.acquire(blocking=False):
        owner_released, close_con, _ = _release_borrower_state(
            entry, cleanup_failed=False, contended=True, mutating=False
        )
        if owner_released:
            _bind_registry(core).pending_releases.append(entry)
        if close_con:
            _close_quietly(entry.con)
        return
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    try:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        owner_released, close_con, finish_owner = _release_borrower_state(
            entry, cleanup_failed=False, contended=False, mutating=False
        )
        if owner_released and reg.shared_warm is entry:
            reg.shared_warm = None
        if owner_released and reg.checked_out.get(id(entry.con)) is entry:
            del reg.checked_out[id(entry.con)]
    finally:
        core._read_lock.release()
    _close_all_quietly(drained_cons)
    if close_con:
        _close_quietly(entry.con)
    elif finish_owner:
        _finish_checkin_bound(core, entry)


def _release_borrowed_bound(core: Core, entry: _IdleBind, cur: duckdb.DuckDBPyConnection) -> None:
    """Release a cursor borrowed from a published warm connection, cleaning any scratch tables it wrote."""
    cleanup_failed = False
    dropped_mat = False
    try:
        dropped_mat = _cleanup_scratch(cur, entry, reset_search_path=False)
    except Exception:
        cleanup_failed = True
    finally:
        _close_quietly(cur)
    if not core._read_lock.acquire(blocking=False):
        owner_released, close_con, _ = _release_borrower_state(entry, cleanup_failed=cleanup_failed, contended=True)
        if cleanup_failed or owner_released:
            _bind_registry(core).pending_releases.append(entry)
        if close_con:
            _close_quietly(entry.con)
        return
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    try:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        if dropped_mat:
            entry.mat_measured_names = frozenset()
        owner_released, close_con, finish_owner = _release_borrower_state(
            entry, cleanup_failed=cleanup_failed, contended=False
        )
        if (cleanup_failed or owner_released) and reg.shared_warm is entry:
            reg.shared_warm = None
        if owner_released and reg.checked_out.get(id(entry.con)) is entry:
            del reg.checked_out[id(entry.con)]
    finally:
        core._read_lock.release()
    _close_all_quietly(drained_cons)
    if close_con:
        _close_quietly(entry.con)
    elif finish_owner:
        _finish_checkin_bound(core, entry)


def _checkin_bound(core: Core, entry: _IdleBind, con: duckdb.DuckDBPyConnection) -> None:
    """Return a released connection to the idle list, dropping scratch tables while preserving unchanged `$mat`
    copies so later checkouts and revision syncs reuse them instead of re-scanning Parquet."""
    # This can run from a handle's finalizer, possibly while this thread holds the lock: never wait for it.
    if not core._read_lock.acquire(blocking=False):
        should_close = False
        with entry.lock:
            entry.materialized = False
            entry.poisoned = True
            entry.owner_released = True
            if entry.borrowers == 0 and not entry.closed:
                entry.closed = True
                should_close = True
        _bind_registry(core).pending_releases.append(entry)
        if should_close:
            _close_quietly(con)
        return
    drained_cons: list[duckdb.DuckDBPyConnection] = []
    has_borrowers = False
    already_closed = False
    try:
        reg = _bind_registry(core)
        drained_cons = _drain_pending_releases_locked(reg)
        if reg.checked_out.get(id(con)) is entry:
            del reg.checked_out[id(con)]
        if reg.shared_warm is entry:
            reg.shared_warm = None
        with entry.lock:
            entry.materialized = False
            entry.owner_released = True
            has_borrowers = entry.borrowers > 0
            already_closed = entry.closed
    finally:
        core._read_lock.release()
    _close_all_quietly(drained_cons)
    if has_borrowers or already_closed:
        return
    _finish_checkin_bound(core, entry)
