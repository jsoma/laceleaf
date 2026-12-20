"""Laceleaf core: unified relation model, write policies, dependency graph, and static export.

All catalog persistence, reader pins, write serialization, and monotonic ID allocation delegate to
`laceleaf.storage.catalog.Catalog`. Row data lives in immutable Parquet parts under `<root>/data/`.
"""
from __future__ import annotations

import os
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext, suppress
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from typing import Any, Literal

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .. import citations as _citations
from .. import duck
from .. import offline as offline_mod
from ..citations import (
    ATTACHED_PREFIX,
    PROTECTED_NAMES,
    check_evidence_name_collisions,
    coerce_citations_to_refs,
    is_internal_name,
    prepare_and_register_citations,
    prepare_cite_extra_schema,
)
from ..errors import LaceleafError
from ..media.blobs import _fsync_dir
from ..schema import check_name, lit, prune_bindings, q
from ..storage.catalog import Catalog, JsonValue, RelationDescriptor, Revision, Transaction
from ..storage.graph import (
    _PUBLIC_KINDS,
    _attachments_registry,
    _check_case_collision,
    _check_dependencies_and_acyclic,
    _validate_view_cite_columns,
    resync_view_schema,
)
from ..storage.graph import EVIDENCE_SUFFIX as EVIDENCE_SUFFIX
from ..storage.graph import PROJECTS_REGISTRY_NAME as PROJECTS_REGISTRY_NAME
from ..storage.graph import DerivedSummary as DerivedSummary
from ..storage.graph import InputPin as InputPin
from ..storage.graph import ReclaimSummary as ReclaimSummary
from ..storage.graph import WriteSummary as WriteSummary
from ..storage.graph import _input_identity as _input_identity
from ..storage.graph import _transitive_identity as _transitive_identity
from ..storage.graph import check_drop as check_drop
from ..storage.graph import dependents as dependents
from ..storage.graph import duckdb_evidence_ref as duckdb_evidence_ref
from ..storage.graph import duckdb_ref as duckdb_ref
from ..storage.graph import duckdb_schema as duckdb_schema
from ..storage.graph import evidence_name as evidence_name
from ..storage.graph import evidence_owner as evidence_owner
from ..storage.graph import export_static_manifest as export_static_manifest
from ..storage.graph import is_internal_descriptor as is_internal_descriptor
from ..storage.graph import parse_relation_name as parse_relation_name
from ..storage.graph import pin_inputs as pin_inputs
from ..storage.graph import project_from_schema as project_from_schema
from ..storage.graph import project_search_chain as project_search_chain
from ..storage.graph import public_kind as public_kind
from ..storage.graph import refresh_order as refresh_order
from ..storage.graph import relation_duckdb_parts as relation_duckdb_parts
from ..storage.graph import resolve_name as resolve_name
from ..storage.graph import split_relation_name as split_relation_name
from ..storage.graph import stale_targets as stale_targets
from ..storage.graph import validate_project_name as validate_project_name
from ..storage.row_types import _ROW_DELETED as _ROW_DELETED
from ..storage.row_types import _ROW_HASH as _ROW_HASH
from ..storage.row_types import _ROW_SEQ as _ROW_SEQ
from ..storage.row_types import MAX_PARTS as MAX_PARTS
from ..storage.row_types import RawArrowValue as RawArrowValue
from ..storage.row_types import _entity_prefix, _hashable_key, _is_null_duck_type, _normalize_key, _resolve_schema
from ..storage.row_types import _row_hash as _row_hash
from ..storage.row_types import _rows_to_arrow as _rows_to_arrow
from ..storage.row_types import _validate_single_select as _validate_single_select
from ..storage.row_types import arrow_to_row_list as arrow_to_row_list
from .bind import read_cursor, rebind_shadowed_views, refresh_dependent_view_schemas, sync_stage_status_fallbacks
from .dep_cache import extract_sql_dependencies, new_dep_con
from .derived_write import (
    LiveSources,
    cleared_sources,
    derived_dependencies,
    derived_meta,
    derived_out_rows,
    missing_input_stale_count,
    pin_changes,
    read_live_sources,
    split_stale_rows,
)
from .keyed_write import (
    RowRef,
    assign_sequence,
    build_parts,
    canonicalize_raw_rows,
    check_declared_sequence_type,
    check_existing,
    check_keyed_args,
    count_rows,
    keyed_meta,
    merge_partial_rows,
    merged_cite_columns,
    plan_keys,
    resolve_keyed_schema,
    split_keyless_unit_refs,
    strip_untouched_unit_ref,
)
from .pool import _close_core_conns, _close_idle_read_conn, _IdleBind
from .reclaim import reclaim_storage
from .scan import _CoreStoreView, _NoOpWrite, _RevSnapshot, dedup_keyed_sql

_UNSET: Any = object()


def _scan_prior_keyed_part(
    part_path: Path,
    entities: AbstractSet[str],
    best_seq: dict[str, int],
    best_rows: dict[str, list[tuple[Any, str]]],
) -> None:
    pf = pq.ParquetFile(part_path)
    avail = set(pf.schema_arrow.names)
    if not {"input_unit_ref", "unit_ref", _ROW_SEQ} <= avail:
        return
    read_cols = [c for c in ("input_unit_ref", "key", "unit_ref", _ROW_SEQ, _ROW_DELETED) if c in avail]
    tbl = pf.read(columns=read_cols)
    n = tbl.num_rows
    if n == 0:
        return
    srcs = tbl["input_unit_ref"].to_pylist()
    urefs = tbl["unit_ref"].to_pylist()
    seqs = tbl[_ROW_SEQ].to_pylist()
    keys = tbl["key"].to_pylist() if "key" in avail else [None] * n
    dels = tbl[_ROW_DELETED].to_pylist() if _ROW_DELETED in avail else [False] * n
    for src, key_val, uref, seq, deleted in zip(srcs, keys, urefs, seqs, dels, strict=True):
        if src is None or seq is None:
            continue
        ent = _entity_prefix(str(src))
        if ent not in entities:
            continue
        seq_i = int(seq)
        prev_seq = best_seq.get(ent)
        if prev_seq is None or seq_i > prev_seq:
            best_seq[ent] = seq_i
            best_rows[ent] = []
        elif seq_i < prev_seq:
            continue
        if not deleted and key_val is not None and uref is not None:
            best_rows[ent].append((key_val, str(uref)))


def _index_prior_keyed_slots(best_rows: Mapping[str, list[tuple[Any, str]]]) -> dict[tuple[str, Any, int], str]:
    slots: dict[tuple[str, Any], int] = {}
    prior: dict[tuple[str, Any, int], str] = {}
    for ent, rows in best_rows.items():
        for key_val, uref in rows:
            hk = _hashable_key(key_val)
            if hk is None:
                continue
            slot = slots.get((ent, hk), 0)
            slots[(ent, hk)] = slot + 1
            prior[(ent, hk, slot)] = uref
    return prior


def _delete_conflicts(
    expected_unit_refs: Mapping[Any, str | None],
    current_map: Mapping[tuple[Any, ...], tuple[str, str]],
    key_set: AbstractSet[tuple[Any, ...]],
    n_keys: int,
) -> tuple[Any, ...]:
    conflicts: list[Any] = []
    for raw_k, exp in expected_unit_refs.items():
        kt = _normalize_key(raw_k, n_keys)
        cur = current_map.get(kt)
        if exp is None:
            mismatch = cur is not None
        elif cur is None:
            mismatch = kt not in key_set
        else:
            mismatch = cur[0] != exp
        if mismatch:
            conflicts.append(kt[0] if n_keys == 1 else kt)
    return tuple(dict.fromkeys(conflicts))


def _normalize_cite_columns(cite_columns: Sequence[str]) -> tuple[str, ...]:
    if (
        isinstance(cite_columns, (str, bytes))
        or not isinstance(cite_columns, Sequence)
        or not all(isinstance(c, str) for c in cite_columns)
    ):
        raise LaceleafError("invalid_argument", "cite_columns must be a sequence of column names")
    return tuple(dict.fromkeys(cite_columns))


def _view_matches(
    existing: RelationDescriptor,
    view_schema: tuple[tuple[str, str], ...],
    deps: tuple[str, ...],
    cites: tuple[str, ...],
    view_meta: Mapping[str, JsonValue],
) -> bool:
    return (
        view_schema == existing.schema
        and deps == existing.dependencies
        and cites == existing.cite_columns
        and view_meta == existing.meta
    )



def _split_unit_refs(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    existing: RelationDescriptor | None,
    *,
    policy: str,
    key_tuple: tuple[str, ...],
    current_map: Mapping[tuple[Any, ...], tuple[str, str]],
    sequence: str | None,
    extra_schema: Mapping[str, str] | None,
) -> tuple[Sequence[Mapping[str, Any]], list[tuple[Any, ...]] | None, Mapping[str, str] | None]:
    """Take laceleaf-managed `unit_ref`s out of incoming rows; a keyless table's rows are all new."""
    row_ids = None
    if policy == "keyed" and not key_tuple:
        rows, row_ids = split_keyless_unit_refs(rows)
    if existing is None or policy != "keyed":
        return rows, row_ids, extra_schema
    if key_tuple:
        rows = strip_untouched_unit_ref(name, rows, key_tuple=key_tuple, current_map=current_map, sequence=sequence)
    if extra_schema is not None and "unit_ref" in extra_schema:
        extra_schema = {k: v for k, v in extra_schema.items() if k != "unit_ref"}
    return rows, row_ids, extra_schema


class _TablePlan:
    """Plan one plain table against pinned parts without reserving any IDs yet."""

    def __init__(self, catalog: Catalog, rev: Revision, name: str):
        self.catalog = catalog
        self.name = name
        self.revision = rev.revision
        self.relations = dict(rev.relations)
        self.previous = rev.relations.get(name)
        self.ids: dict[str, range] = {}

    def set_relation(self, descriptor: RelationDescriptor) -> None:
        assert descriptor.name == self.name
        self.relations[self.name] = descriptor

    def allocate_ids(self, counter: str, count: int) -> range:
        if counter not in self.ids:
            start = self.catalog.counter_top(counter) + 1
            self.ids[counter] = range(start, start)
        prior = self.ids[counter]
        self.ids[counter] = range(prior.start, prior.stop + count)
        return range(prior.stop, prior.stop + count)

    def confirm(self, tx: Transaction) -> None:
        # Another table can commit while we stream. Check just our inputs,
        # including counters (which survive a drop or snapshot restore).
        if tx.relations.get(self.name) != self.previous or any(
            tx.allocate_ids(k, len(ids)) != ids for k, ids in self.ids.items()
        ):
            raise LaceleafError("bucket_busy", f"{self.name!r} changed during import; retry the write")
        _check_case_collision(tx.relations, self.name)
        check_evidence_name_collisions(tx.relations, self.name, has_cite_cols=False)
        tx.set_relation(self.relations[self.name])


class Core:
    """Unified relation engine implementing files, keyed, derived, and view policies over `Catalog`."""

    def __init__(
        self,
        catalog: Catalog,
        root: Path,
        *,
        snapshot: str | None = None,
        snapshot_id: str | None = None,
        scratch_dir: Path | None = None,
        offline: bool = False,
    ) -> None:
        self.catalog = catalog
        self.root = Path(root)
        self._snapshot = snapshot
        self._snapshot_id = snapshot_id
        self.scratch_dir = Path(scratch_dir) if scratch_dir is not None else None
        self.offline: bool = bool(offline)
        self._dep_offline: bool = False
        self.data_dir = self.root / "data"
        self.stage_dir = (self.scratch_dir / "stage") if self.scratch_dir is not None else (self.root / "stage")
        self._unsaved_cites: dict[str, dict[str, Any]] = {}
        self._attached_carried: dict[str, set[str]] = {}
        self._attached_resolvers: dict[str, Callable[[str], Any]] = {}
        self._active_tx_saved: dict[int, set[str]] = {}
        self._bucket_id_cache: tuple[str, int] | None = None
        self._closed: bool = False
        self._dep_lock, self._dep_box, self._dep_stubs, self._dep_schemas = threading.RLock(), [None], {}, set()
        self._dep_cache: OrderedDict[tuple[str, str | None], tuple[Any, ...]] = OrderedDict()
        self._read_lock = threading.Lock()
        self._idle_binds: list[_IdleBind] = []
        self._idle_epoch: list[int] = [0]
        self._conn_finalizer = weakref.finalize(
            self, _close_core_conns, self._dep_box, self._dep_lock, self._read_lock, self._idle_binds,
            self._idle_epoch,
        )
        self.store = _CoreStoreView(self)

    def close(self) -> None:
        with self._dep_lock:
            self._closed = True
            self._dep_stubs.clear()
            self._dep_schemas.clear()
            self._dep_cache.clear()
        _close_core_conns(self._dep_box, self._dep_lock, self._read_lock, self._idle_binds, self._idle_epoch)
        close_catalog = getattr(self.catalog, "close", None)
        if close_catalog is not None:
            close_catalog()

    def _read_rev(self):
        if self._snapshot is None and self._snapshot_id is None:
            return self.catalog.read()
        return self.catalog.read(snapshot=self._snapshot, expected_id=self._snapshot_id)

    @property
    def bucket_id(self) -> tuple[str, int]:
        if self._bucket_id_cache is None:
            if not self.root.exists():
                self.root.mkdir(parents=True, exist_ok=True)
            resolved = self.root.resolve()
            self._bucket_id_cache = (str(resolved), resolved.stat().st_ino)
        return self._bucket_id_cache

    def _evict_unsaved(self, refs: Iterable[str]) -> None:
        for ref in refs:
            self._unsaved_cites.pop(ref, None)

    @contextmanager
    def transaction(self):
        """Open a write transaction and evict committed unsaved citations only after successful commit."""
        saved: set[str] = set()
        with self.catalog.write() as tx:
            self._active_tx_saved[id(tx)] = saved
            try:
                yield tx
            finally:
                self._active_tx_saved.pop(id(tx), None)
        self._evict_unsaved(saved)

    def public_relation_names(self, rev: Revision | None = None) -> list[str]:
        if rev is not None:
            return sorted(name for name, desc in rev.relations.items() if public_kind(desc) is not None)
        with self._read_rev() as r:
            return sorted(name for name, desc in r.relations.items() if public_kind(desc) is not None)

    def public_names(self, kind: str | None = None, *, rev: Revision | None = None) -> dict[str, str]:
        """Return `{name: kind}` for every public relation (`table`, `collection`, `layer`, `view`)."""
        if kind is not None and kind not in _PUBLIC_KINDS:
            raise LaceleafError("invalid_argument", f"kind must be one of {sorted(_PUBLIC_KINDS)} or None, not {kind!r}")
        if rev is None:
            with self._read_rev() as r:
                return self.public_names(kind, rev=r)
        out: dict[str, str] = {}
        for name, desc in sorted(rev.relations.items()):
            k = public_kind(desc)
            if k is not None and (kind is None or k == kind):
                out[name] = k
        return out

    def registered_projects(self, rev: Revision) -> dict[str, dict[str, Any]]:
        desc = rev.relations.get(PROJECTS_REGISTRY_NAME)
        if desc is None:
            return {}
        raw = desc.meta.get("projects")
        if not isinstance(raw, dict):
            return {}
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}

    def projects(self, rev: Revision | None = None) -> dict[str, dict[str, Any]]:
        if rev is not None:
            return self.registered_projects(rev)
        with self._read_rev() as r:
            return self.registered_projects(r)

    @staticmethod
    def resolve_project_path(name: str, *, parent: str | None = None) -> tuple[str, str | None]:
        """Validate and return `(full_project_path, parent_path)` without taking a write lock."""
        if parent is not None:
            validate_project_name(parent)
            check_name(name, "project name")
            if "__" in name:
                raise LaceleafError("invalid_argument", f"project name {name!r} cannot contain '__'")
            full = f"{parent}.{name}"
            validate_project_name(full)
        else:
            full = validate_project_name(name)
            parent = full.rpartition(".")[0] if "." in full else None
        return full, parent

    def ensure_project(self, name: str, *, parent: str | None = None) -> str:
        """Create or open a dot-qualified project namespace in the catalog and return its canonical path."""
        full, parent = self.resolve_project_path(name, parent=parent)

        try:
            with self.catalog.write() as tx:
                projs = self.registered_projects(tx)
                if parent is not None and parent not in projs:
                    raise LaceleafError("unknown_name", f"parent project {parent!r} does not exist")
                if full in projs:
                    if projs[full].get("parent") != parent:
                        raise LaceleafError(
                            "name_collision",
                            f"project {full!r} already exists with parent {projs[full].get('parent')!r}",
                        )
                    raise _NoOpWrite(WriteSummary())
                for existing_proj in projs:
                    if existing_proj.lower() == full.lower():
                        raise LaceleafError(
                            "name_collision",
                            f"project {full!r} collides case-insensitively with {existing_proj!r}",
                        )
                att_desc = tx.relations.get("_laceleaf_attachments")
                if att_desc is not None and isinstance(att_desc.meta.get("attachments"), dict):
                    top = full.split(".", 1)[0].lower()
                    for alias in att_desc.meta["attachments"]:
                        if str(alias).lower() == top:
                            raise LaceleafError("name_collision", f"project {full!r} collides with attached alias {alias!r}")
                projs[full] = {"parent": parent}
                tx.set_relation(
                    RelationDescriptor(
                        name=PROJECTS_REGISTRY_NAME,
                        schema=(),
                        policy="keyed",
                        parts=(),
                        keys=(),
                        meta={"internal": True, "projects": projs},
                    )
                )
        except _NoOpWrite:
            pass
        return full

    def register_attached_edition(
        self,
        edition_id: str,
        *,
        carried_refs: Iterable[str],
        resolver: Callable[[str], Any] | None = None,
    ) -> None:
        if not edition_id or "/" in edition_id:
            raise LaceleafError("invalid_argument", f"invalid edition_id {edition_id!r}")
        prefix = f"{ATTACHED_PREFIX}{edition_id}/"
        bucket_set = self._attached_carried.setdefault(edition_id, set())
        for ref in carried_refs:
            if not isinstance(ref, str) or not ref.startswith(prefix):
                raise LaceleafError("invalid_argument", f"attached ref {ref!r} must start with {prefix!r}")
            bucket_set.add(ref)
        if resolver is not None:
            self._attached_resolvers[edition_id] = resolver

    def cite(self, unit_ref: str, quote: str | None = None, **kwargs: Any) -> Any:
        return _citations.cite(self, unit_ref, quote, **kwargs)

    def read(self, ref: Any) -> Any:
        return _citations.read(self, ref)

    def citations(self, target: str, *, limit: int | None = None, params: Sequence[Any] | None = None) -> list[Any]:
        return _citations.stream_citations(self, target, limit=limit, params=params)

    @contextmanager
    def _table_writer(self, name: str, *, batch: bool, bulk: bool, cites: bool, keyed: bool):
        """Stage bulk imports before taking the writer lock. Citation registry
        changes and key adoption still require the original joint transaction."""
        with ExitStack() as stack:
            if bulk and not cites:
                rev = stack.enter_context(self.catalog.read())
                old = rev.relations.get(name)
                if old is None or (
                    not old.cite_columns and bool(old.keys) == keyed and (not keyed or len(old.parts) < MAX_PARTS)
                ):
                    plan = _TablePlan(self.catalog, rev, name)
                    live = None

                    def begin() -> None:
                        nonlocal live
                        live = stack.enter_context(self.catalog.write())
                        plan.confirm(live)

                    with self._part_writer(name, before_promote=begin) as append:
                        yield plan, append
                    if live is None and plan.relations.get(name) is not old:
                        begin()  # Empty replacement with no Parquet part.
                    if live is not None:
                        self._finish_import(live, name, old)
                    return
            if not batch:
                yield None, None
                return
            tx = stack.enter_context(self.transaction())
            previous = tx.relations.get(name)
            with self._part_writer(name) as append:
                yield tx, append
            self._finish_import(tx, name, previous)

    def _finish_import(self, tx: Transaction, name: str, previous: RelationDescriptor | None) -> None:
        current = tx.relations[name]
        if len(current.parts) > MAX_PARTS:
            parts = self._append_run_part(name, current.parts[:-1], current.parts[-1])
            tx.set_relation(replace(current, parts=parts))
        self._refresh_table_views(tx, name, previous)

    def _refresh_table_views(self, tx: Transaction, name: str, previous: RelationDescriptor | None) -> None:
        current = tx.relations[name]
        if previous is None:
            rebind_shadowed_views(self, tx, name)
        elif previous.schema != current.schema or previous.cite_columns != current.cite_columns:
            refresh_dependent_view_schemas(self, tx, name)

    @contextmanager
    def _part_writer(self, rel_name: str, *, before_promote: Callable[[], None] | None = None) -> Iterator[Callable[[pa.Table], str]]:
        """Stream row groups to one immutable part. Publish before committing the catalog."""
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        staged = self.stage_dir / f"stage-{uuid.uuid4().hex}.parquet"
        rel_path = f"{rel_name}/part-{uuid.uuid4().hex}.parquet"
        writer = None

        def append(table: pa.Table) -> str:
            nonlocal writer
            if writer is None:
                writer = pq.ParquetWriter(staged, table.schema)
            writer.write_table(table)
            return rel_path

        try:
            try:
                yield append
            finally:
                if writer is not None:
                    writer.close()
            if writer is None:
                return
            with staged.open("rb") as fh:
                os.fsync(fh.fileno())
            if before_promote is not None:
                before_promote()
            rel_dir = self.data_dir / rel_name
            rel_dir.mkdir(parents=True, exist_ok=True)
            os.replace(staged, self.data_dir / rel_path)
            _fsync_dir(rel_dir)
        finally:
            staged.unlink(missing_ok=True)

    def _stage_and_promote(self, rel_name: str, table: pa.Table) -> str:
        with self._part_writer(rel_name) as append:
            return append(table)

    def _read_cursor(
        self,
        rev: Revision,
        *,
        project: str | None = None,
        targets: Iterable[str] | None = None,
    ) -> AbstractContextManager[duckdb.DuckDBPyConnection]:
        return read_cursor(self, rev, project=project, targets=targets)

    def query_rows(self, sql: str, *, rev: Revision | None = None, project: str | None = None) -> list[dict[str, Any]]:
        if rev is not None:
            with self._read_cursor(rev, project=project) as con:
                try:
                    stmts = con.extract_statements(sql)
                except duckdb.Error as exc:
                    raise LaceleafError("invalid_sql", str(exc)) from None
                if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
                    raise LaceleafError("read_only", "query_rows() only accepts a single SELECT statement")
                cur = con.execute(sql)
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]
        with self._read_rev() as pinned:
            return self.query_rows(sql, rev=pinned, project=project)

    def _offline_allowed_dirs(self) -> tuple[Path, ...]:
        from ..sources import remote as _remote

        dirs: list[Path] = [self.root, self.data_dir, _remote.cache_root()]
        if self.scratch_dir is not None:
            dirs.append(self.scratch_dir)
        return tuple(dirs)

    def _dependency_connection(self) -> duckdb.DuckDBPyConnection:
        """The private DuckDB database for this bucket. Caller holds _dep_lock."""
        eff_offline = self.offline or offline_mod.is_offline()
        con = self._dep_box[0]
        if con is not None and eff_offline and not self._dep_offline:
            self._dep_box[0] = None
            with suppress(Exception):
                con.close()
            con = None
        if con is None:
            con = self._dep_box[0] = new_dep_con(
                self.root / "blobs",
                offline=eff_offline,
                allowed_directories=self._offline_allowed_dirs() if eff_offline else (),
            )
            self._dep_offline = eff_offline
            self._dep_stubs.clear()
            self._dep_schemas = {"main", "_laceleaf"}
        return con

    @contextmanager
    def _parquet_cursor(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """Stateless Parquet queries use an independent cursor on the bucket's private database."""
        eff_offline = self.offline or offline_mod.is_offline()
        with self._dep_lock:
            if not self._closed:
                with self._dependency_connection().cursor() as cur:
                    yield cur
                return
        with duck.connect(":memory:", offline=eff_offline) as con:
            if eff_offline:
                duck.lock_external_access(con, allowed_directories=self._offline_allowed_dirs())
            yield con

    def _current_key_state(self, desc: RelationDescriptor) -> dict[tuple[Any, ...], tuple[str, str]]:
        if not desc.parts:
            return {}
        with self._parquet_cursor() as con:
            if not desc.keys:
                sql = f"SELECT unit_ref, {_ROW_HASH} FROM {dedup_keyed_sql(self.data_dir, desc.parts, ())}"
                return {(RowRef(unit_ref=str(ref)),): (str(ref), str(h)) for ref, h in con.execute(sql).fetchall()}
            key_sql = ", ".join(q(k) for k in desc.keys)
            sql = f"SELECT {key_sql}, unit_ref, {_ROW_HASH} FROM {dedup_keyed_sql(self.data_dir, desc.parts, desc.keys)}"
            rows = arrow_to_row_list(con.sql(sql).to_arrow_table(), col_types=dict(desc.schema))
            return {
                tuple(r[k] for k in desc.keys): (str(r["unit_ref"]), str(r[_ROW_HASH]))
                for r in rows
            }

    def _current_rows_for_keys(
        self,
        desc: RelationDescriptor,
        keys_to_fetch: Sequence[tuple[Any, ...]],
        *, columns: Sequence[str] | None = None,
    ) -> dict[tuple[Any, ...], dict[str, Any]]:
        if not desc.parts or not keys_to_fetch:
            return {}
        schema_dict = dict(desc.schema)
        key_specs = [(k, schema_dict[k]) for k in desc.keys]
        key_rows = [{k: kt[i] for i, k in enumerate(desc.keys)} for kt in keys_to_fetch]
        key_tbl = _rows_to_arrow(desc.name, key_rows, key_specs)
        user_cols = columns or list(schema_dict)
        select_sql = ", ".join(f"_src.{q(c)}" for c in user_cols)
        join_cond = " AND ".join(f"_src.{q(k)} IS NOT DISTINCT FROM _k.{q(k)}" for k in desc.keys)
        sql = (
            f"SELECT {select_sql} "
            f"FROM {dedup_keyed_sql(self.data_dir, desc.parts, desc.keys)} _src "
            f"SEMI JOIN _laceleaf_partial_keys _k ON {join_cond}"
        )
        with self._parquet_cursor() as con:
            con.register("_laceleaf_partial_keys", key_tbl)
            try:
                rows = arrow_to_row_list(con.sql(sql).to_arrow_table(), col_types=schema_dict)
            finally:
                con.unregister("_laceleaf_partial_keys")
        return {tuple(r[k] for k in desc.keys): r for r in rows}

    def _current_files_sha(self, desc: RelationDescriptor) -> dict[tuple[Any, ...], str | None]:
        if not desc.parts or not any(c == "sha256" for c, _ in desc.schema):
            return {}
        with self._parquet_cursor() as con:
            key_sql = ", ".join(q(k) for k in desc.keys)
            sql = f'SELECT {key_sql}, "sha256" FROM {dedup_keyed_sql(self.data_dir, desc.parts, desc.keys)}'
            n_keys = len(desc.keys)
            return {
                tuple(r[:n_keys]): (None if r[n_keys] is None else str(r[n_keys]))
                for r in con.execute(sql).fetchall()
            }

    def _prior_keyed_refs(
        self,
        desc: RelationDescriptor,
        entities: AbstractSet[str],
    ) -> dict[tuple[str, Any, int], str]:
        """Map `(source_entity, key, slot)` to the latest live `unit_ref` in exact Parquet emission order."""
        if not desc.parts or not entities or not any(c == "key" for c, _ in desc.schema):
            return {}
        best_seq: dict[str, int] = {}
        best_rows: dict[str, list[tuple[Any, str]]] = {}
        for part_name in desc.parts:
            _scan_prior_keyed_part(self.data_dir / part_name, entities, best_seq, best_rows)
        return _index_prior_keyed_slots(best_rows)

    def _append_run_part(
        self, name: str, parts: tuple[str, ...], new_part: str, *, latest_by: str | None = None,
    ) -> tuple[str, ...]:
        """Pack adjacent, similarly sized flushes without rewriting the large prefix on every merge."""
        parts = (*parts, new_part)
        if len(parts) <= MAX_PARTS:
            return parts
        unpublished = {new_part}
        try:
            packed = self._pack_run_parts(name, parts, latest_by, unpublished)
            unpublished.difference_update(packed)
            return packed
        finally:
            for part in unpublished:
                self._discard_unpublished(part)

    def _pack_run_parts(
        self, name: str, parts: tuple[str, ...], latest_by: str | None, unpublished: set[str],
    ) -> tuple[str, ...]:
        sizes = [pq.read_metadata(self.data_dir / part).num_rows for part in parts]
        while len(parts) > MAX_PARTS:
            runs = groupby(range(len(parts)), key=lambda i: sizes[i].bit_length())
            group = max((list(indices) for _, indices in runs), key=len)
            if len(group) == 1:
                start = min(range(len(parts) - 1), key=lambda i: sizes[i] + sizes[i + 1])
                end = start + 2
            else:
                start, end = group[0], group[-1] + 1
                # Single-part scans skip version filtering. Keep at least two parts
                # because the packed rows retain their original versions and tombstones.
                if end - start == len(parts):
                    end -= 1
            paths = [str(self.data_dir / part) for part in parts[start:end]]
            with self._parquet_cursor() as con:
                rows = con.read_parquet(paths, union_by_name=True)
                if latest_by is not None:
                    rows = rows.query(
                        "batch",
                        f"SELECT * FROM batch QUALIFY row_number() OVER "
                        f"(PARTITION BY {q(latest_by)} ORDER BY {_ROW_SEQ} DESC) = 1",
                    )
                merged, count = self._stream_part(name, rows)
                unpublished.add(merged)
            parts = (*parts[:start], merged, *parts[end:])
            sizes[start:end] = [count]
        return parts

    def _discard_unpublished(self, part: str) -> None:
        # A fresh flush folded into a larger part before publication has no
        # retired descriptor. Only the writer has seen its unique path.
        with suppress(OSError):
            (self.data_dir / part).unlink(missing_ok=True)

    def _stream_part(self, name: str, rows: duckdb.DuckDBPyRelation) -> tuple[str, int]:
        count = 0
        with self._part_writer(name) as append, rows.to_arrow_reader(1024) as reader:
            for batch in reader:
                part = append(pa.Table.from_batches([batch]))
                count += batch.num_rows
            if not count:
                part = append(pa.Table.from_batches([], schema=reader.schema))
        return part, count

    def _compact_keyed_parts(
        self,
        name: str,
        schema: tuple[tuple[str, str], ...],
        keys: tuple[str, ...],
        parts: tuple[str, ...],
        part_seq: int,
    ) -> tuple[str, ...]:
        with self._parquet_cursor() as con:
            dedup_sql = dedup_keyed_sql(self.data_dir, parts, keys)
            cur_rel = con.sql(f"SELECT * FROM {dedup_sql} LIMIT 0")
            cur_types = {str(c): str(dt) for c, dt in zip(cur_rel.columns, cur_rel.types, strict=True)}
            cols = ", ".join(
                [
                    q("unit_ref"),
                    *(
                        f"CAST({q(c)} AS {t}) AS {q(c)}"
                        if _is_null_duck_type(cur_types.get(c, "")) and not _is_null_duck_type(t)
                        else q(c)
                        for c, t in schema
                    ),
                    q(_ROW_HASH),
                ]
            )
            rows = con.sql(
                f"SELECT {cols}, {part_seq}::BIGINT AS {_ROW_SEQ}, FALSE AS {_ROW_DELETED} "
                f"FROM {dedup_sql}"
            )
            part, count = self._stream_part(name, rows)
        if not count:
            self._discard_unpublished(part)
            return ()
        return (part,)

    def _apply_partial_merge(
        self,
        existing: RelationDescriptor | None,
        norm_rows: list[dict[str, Any]],
        *,
        key_tuple: tuple[str, ...],
        schema: tuple[tuple[str, str], ...],
        current_map: Mapping[tuple[Any, ...], tuple[str, str]],
        partial: bool,
    ) -> tuple[list[dict[str, Any]], frozenset[tuple[Any, ...]]]:
        if not (partial and existing is not None and norm_rows):
            return norm_rows, frozenset()
        existing_incoming_keys = list(
            dict.fromkeys(kt for r in norm_rows if (kt := tuple(r.get(k) for k in key_tuple)) in current_map)
        )
        stored_by_key = self._current_rows_for_keys(existing, existing_incoming_keys)
        return merge_partial_rows(norm_rows, stored_by_key, key_tuple=key_tuple, user_cols=[c for c, _ in schema])

    def _adopt_key(self, tx: Transaction, existing: RelationDescriptor, key_tuple: tuple[str, ...]) -> RelationDescriptor:
        """Key a keyless table in place: its rows and their `unit_ref`s stay, provided the key is unique and non-NULL."""
        name = existing.name
        cols = [c for c, _ in existing.schema]
        if missing := [k for k in key_tuple if k not in cols]:
            raise LaceleafError("invalid_argument", f"table {name!r} has no column {missing[0]!r}; its columns are {cols}")
        if existing.parts:
            src = dedup_keyed_sql(self.data_dir, existing.parts, ())
            key_sql = ", ".join(q(k) for k in key_tuple)
            with self._parquet_cursor() as con:
                (null_rows,) = con.execute(
                    f"SELECT count(*) FROM {src} WHERE " + " OR ".join(f"{q(k)} IS NULL" for k in key_tuple)
                ).fetchall()[0]
                dups = con.execute(
                    f"SELECT {key_sql}, count(*) FROM {src} GROUP BY {key_sql} HAVING count(*) > 1 ORDER BY count(*) DESC LIMIT 5"
                ).fetchall()
            if null_rows:
                raise LaceleafError(
                    "invalid_argument",
                    f"cannot key table {name!r} by {list(key_tuple)}: {null_rows} existing row(s) have an empty (NULL) "
                    "key value",
                )
            if dups:
                shown = ", ".join(f"{(d[0] if len(key_tuple) == 1 else tuple(d[:-1]))!r} ({d[-1]} rows)" for d in dups)
                raise LaceleafError(
                    "invalid_argument",
                    f"cannot key table {name!r} by {list(key_tuple)}: existing rows repeat key values, e.g. {shown}",
                )
        parts = existing.parts
        if len(parts) > 1:
            part_seq = next(iter(tx.allocate_ids(f"part_seq:{name}", 1)))
            parts = self._compact_keyed_parts(name, existing.schema, (), parts, part_seq)
        return replace(existing, keys=key_tuple, parts=parts)

    def _write_keyed_like(
        self,
        name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        policy: Literal["keyed", "files"],
        keys: Sequence[str],
        mode: str = "append",
        cite_columns: Sequence[str] = (),
        extra_schema: Mapping[str, str] | None = None,
        expected_unit_refs: Mapping[Any, str | None] | None = None,
        expected_descriptor: RelationDescriptor | None = _UNSET,
        sequence: str | None = None,
        max_parts: int = MAX_PARTS,
        meta_extra: Mapping[str, JsonValue] | None = None,
        rekey: Mapping[Any, Any] | None = None,
        delete_keys: Sequence[Any] | None = None,
        partial: bool = False,
        _transaction: Transaction | None = None,
        _append_part: Callable[[pa.Table], str] | None = None,
        _bump_rev: bool = True,
        _on_tx: Callable[[Transaction], bool] | None = None,
    ) -> WriteSummary:
        parse_relation_name(name)
        key_tuple = tuple(keys)
        check_keyed_args(
            name, rows, mode=mode, key_tuple=key_tuple, sequence=sequence, cite_columns=cite_columns, partial=partial
        )
        saved_refs: set[str] = set()
        try:
            with (self.catalog.write() if _transaction is None else nullcontext(_transaction)) as tx:
                _check_case_collision(tx.relations, name)
                existing = tx.relations.get(name)
                if expected_descriptor is not _UNSET and existing != expected_descriptor:
                    cur_count = (
                        len(self._current_key_state(existing))
                        if (existing is not None and existing.policy in ("keyed", "files") and existing.keys)
                        else 0
                    )
                    raise _NoOpWrite(WriteSummary(unchanged=cur_count, conflicts=(name,)))
                key_adopted = existing is not None and policy == "keyed" and not existing.keys and bool(key_tuple)
                if key_adopted and existing is not None:
                    existing = self._adopt_key(tx, existing, key_tuple)
                check_existing(name, existing, policy=policy, key_tuple=key_tuple, partial=partial)
                # Normal upserts only compare incoming keys. Replace, sequence
                # allocation and operations with global conflict counts need all keys.
                current_map = {}
                current_shas = {}
                if existing is not None and key_tuple and mode == "append" and not (
                    sequence or rekey or delete_keys or expected_unit_refs
                ):
                    columns = [*key_tuple, "unit_ref", _ROW_HASH]
                    if policy == "files" and "sha256" in dict(existing.schema):
                        columns.append("sha256")
                    matched = self._current_rows_for_keys(
                        existing, [tuple(r.get(k) for k in key_tuple) for r in rows], columns=columns
                    )
                    current_map = {k: (r["unit_ref"], r[_ROW_HASH]) for k, r in matched.items()}
                    if policy == "files":
                        current_shas = {k: r.get("sha256") for k, r in matched.items()}
                elif existing is not None and (key_tuple or mode != "append" or expected_unit_refs or delete_keys):
                    current_map = self._current_key_state(existing)
                    if policy == "files":
                        current_shas = self._current_files_sha(existing)
                rows, row_ids, eff_extra_schema = _split_unit_refs(
                    name, rows, existing, policy=policy, key_tuple=key_tuple, current_map=current_map,
                    sequence=sequence, extra_schema=extra_schema,
                )
                allow_new_cols = policy == "keyed" and mode == "replace"
                cites = merged_cite_columns(existing, cite_columns, allow_new_cols=allow_new_cols)
                check_evidence_name_collisions(tx.relations, name, has_cite_cols=bool(cites))
                merged_extra = prepare_cite_extra_schema(rows, cites, existing, eff_extra_schema)
                check_declared_sequence_type(sequence, merged_extra)
                norm_rows, saved_refs = prepare_and_register_citations(
                    self,
                    tx,
                    rows,
                    relation_name=name,
                    cite_columns=cite_columns,
                    existing=existing,
                    allow_new_columns=allow_new_cols,
                )
                schema = resolve_keyed_schema(
                    name,
                    norm_rows,
                    existing,
                    merged_extra=merged_extra,
                    sequence=sequence,
                    cites=cites,
                    key_tuple=key_tuple,
                    allow_new_cols=allow_new_cols,
                    partial=partial,
                )
                norm_rows = canonicalize_raw_rows(norm_rows, schema)
                has_sha_col = policy == "files" and any(c == "sha256" for c, _ in schema)
                norm_rows, assigned_ids = assign_sequence(tx, name, sequence, key_tuple, norm_rows, current_map)
                norm_rows, partial_unchanged = self._apply_partial_merge(
                    existing, norm_rows, key_tuple=key_tuple, schema=schema, current_map=current_map, partial=partial
                )
                plan = plan_keys(
                    name=name,
                    policy=policy,
                    mode=mode,
                    key_tuple=key_tuple,
                    user_cols=[c for c, _ in schema],
                    norm_rows=norm_rows,
                    current_map=current_map,
                    current_shas=current_shas,
                    has_sha_col=has_sha_col,
                    expected_unit_refs=expected_unit_refs,
                    rekey=rekey,
                    delete_keys=delete_keys,
                    assigned_ids=assigned_ids,
                    unchanged_keys=partial_unchanged,
                    row_ids=row_ids,
                )
                counts = count_rows(plan)
                counts.needs_rev_bump &= _bump_rev
                new_meta = keyed_meta(existing, meta_extra=meta_extra, cites=cites, saved_refs=saved_refs, mode=mode)
                meta_changed = existing is not None and new_meta != existing.meta
                schema_changed = existing is not None and schema != existing.schema
                cites_changed = existing is not None and cites != existing.cite_columns
                has_row_mutations = bool(counts.added or counts.changed or counts.removed or plan.tombstone_keys)
                if existing is not None and not (
                    has_row_mutations or meta_changed or schema_changed or cites_changed or key_adopted
                ):
                    if _on_tx is None or not _on_tx(tx):
                        raise _NoOpWrite(WriteSummary(unchanged=counts.unchanged, assigned_ids=assigned_ids))
                    summary = WriteSummary(unchanged=counts.unchanged, assigned_ids=assigned_ids)
                else:
                    new_parts = build_parts(
                        self,
                        tx,
                        plan,
                        counts,
                        existing=existing,
                        schema=schema,
                        has_row_mutations=has_row_mutations,
                        schema_changed=schema_changed,
                        max_parts=max_parts,
                        append_part=_append_part,
                    )
                    tx.set_relation(
                        RelationDescriptor(
                            name=name,
                            schema=schema,
                            policy=policy,
                            parts=new_parts,
                            dependencies=existing.dependencies if existing is not None else (),
                            keys=key_tuple,
                            cite_columns=cites,
                            meta=new_meta,
                        )
                    )
                    if _append_part is None:
                        self._refresh_table_views(tx, name, existing)
                    if _on_tx is not None:
                        _on_tx(tx)
                    summary = WriteSummary(
                        added=counts.added,
                        changed=counts.changed,
                        unchanged=counts.unchanged,
                        removed=counts.removed,
                        assigned_ids=assigned_ids,
                    )
        except _NoOpWrite as noop:
            return noop.summary
        if _transaction is None:
            self._evict_unsaved(saved_refs)
        elif (bucket := self._active_tx_saved.get(id(_transaction))) is not None:
            bucket.update(saved_refs)
        return summary

    def write_keyed(
        self,
        name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        keys: Sequence[str],
        mode: str = "append",
        cite_columns: Sequence[str] = (),
        extra_schema: Mapping[str, str] | None = None,
        expected_unit_refs: Mapping[Any, str | None] | None = None,
        sequence: str | None = None,
        max_parts: int = MAX_PARTS,
        delete_keys: Sequence[Any] | None = None,
        meta_extra: Mapping[str, JsonValue] | None = None,
        partial: bool = False,
        _transaction: Transaction | None = None,
        _append_part: Callable[[pa.Table], str] | None = None,
        _bump_rev: bool = True,
    ) -> WriteSummary:
        """Upsert keyed rows; `delete_keys` removes keys; `partial=True` merges into existing rows; `_transaction` joins a caller's `transaction()`."""
        return self._write_keyed_like(
            name,
            rows,
            policy="keyed",
            keys=keys,
            mode=mode,
            cite_columns=cite_columns,
            extra_schema=extra_schema,
            expected_unit_refs=expected_unit_refs,
            sequence=sequence,
            max_parts=max_parts,
            delete_keys=delete_keys,
            meta_extra=meta_extra,
            partial=partial,
            _transaction=_transaction,
            _append_part=_append_part,
            _bump_rev=_bump_rev,
        )

    def write_files(
        self,
        name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        mode: str = "append",
        max_parts: int = MAX_PARTS,
        rekey: Mapping[Any, Any] | None = None,
        delete_keys: Sequence[Any] | None = None,
        expected_unit_refs: Mapping[Any, str | None] | None = None,
        expected_descriptor: RelationDescriptor | None = _UNSET,
        meta_extra: Mapping[str, JsonValue] | None = None,
        _transaction: Transaction | None = None,
        _on_tx: Callable[[Transaction], bool] | None = None,
    ) -> WriteSummary:
        """Register raw file entries (`file`, `sha256`, `blob`, `scope`); probe details live in a separate derived layer.

        `meta_extra` performs shallow top-level key replacement (`dict.update`) inside the write transaction;
        callers storing independent entries (such as per-scope metadata) should use distinct top-level keys.
        `expected_descriptor` (a scan-time `RelationDescriptor` or `None` for expected-absent) and
        `expected_unit_refs` run an all-or-nothing batch preflight inside the write transaction: any failed
        precondition returns `WriteSummary.conflicts` with zero mutations to rows, tombstones, metadata, or
        `head_revision()`.
        """
        return self._write_keyed_like(
            name,
            rows,
            policy="files",
            keys=("file",),
            mode=mode,
            extra_schema={"file": "VARCHAR", "sha256": "VARCHAR", "blob": "VARCHAR", "scope": "VARCHAR"},
            expected_unit_refs=expected_unit_refs,
            expected_descriptor=expected_descriptor,
            max_parts=max_parts,
            rekey=rekey,
            delete_keys=delete_keys,
            meta_extra=meta_extra,
            _transaction=_transaction,
            _on_tx=_on_tx,
        )

    def _check_expected_descriptor(
        self,
        name: str,
        existing: RelationDescriptor | None,
        expected_descriptor: RelationDescriptor | None,
    ) -> None:
        if expected_descriptor is _UNSET or existing == expected_descriptor:
            return
        cur_count = (
            len(self._current_key_state(existing))
            if (existing is not None and existing.policy in ("keyed", "files") and existing.keys)
            else 0
        )
        raise _NoOpWrite(WriteSummary(unchanged=cur_count, conflicts=(name,)))

    def delete_rows(
        self,
        name: str,
        *,
        keys: Sequence[Any],
        expected_unit_refs: Mapping[Any, str | None] | None = None,
        expected_descriptor: RelationDescriptor | None = _UNSET,
        max_parts: int = MAX_PARTS,
        _transaction: Transaction | None = None,
    ) -> WriteSummary:
        try:
            with (self.catalog.write() if _transaction is None else nullcontext(_transaction)) as tx:
                existing = tx.relations.get(name)
                self._check_expected_descriptor(name, existing, expected_descriptor)
                if existing is None:
                    raise LaceleafError("unknown_name", f"relation {name!r} does not exist")
                if existing.policy not in ("keyed", "files"):
                    raise LaceleafError("policy_violation", f"cannot delete rows from {existing.policy!r} relation {name!r}")
                current_map = self._current_key_state(existing)
                n_keys = len(existing.keys)
                key_set = {_normalize_key(raw_k, n_keys) for raw_k in keys}
                if expected_unit_refs:
                    conflicts = _delete_conflicts(expected_unit_refs, current_map, key_set, n_keys)
                    if conflicts:
                        raise _NoOpWrite(WriteSummary(unchanged=len(current_map), conflicts=conflicts))
                targets = list(
                    dict.fromkeys(_normalize_key(k, n_keys) for k in keys if _normalize_key(k, n_keys) in current_map)
                )
                if not targets:
                    raise _NoOpWrite(WriteSummary(unchanged=len(current_map)))

                part_seq = next(iter(tx.allocate_ids(f"part_seq:{name}", 1)))
                user_cols = [c for c, _ in existing.schema]
                tombstones = [
                    {
                        "unit_ref": current_map[kt][0],
                        **{c: (kt[existing.keys.index(c)] if c in existing.keys else None) for c in user_cols},
                        _ROW_HASH: current_map[kt][1],
                        _ROW_SEQ: part_seq,
                        _ROW_DELETED: True,
                    }
                    for kt in targets
                ]
                full_specs = [
                    ("unit_ref", "VARCHAR"),
                    *existing.schema,
                    (_ROW_HASH, "VARCHAR"),
                    (_ROW_SEQ, "BIGINT"),
                    (_ROW_DELETED, "BOOLEAN"),
                ]
                promoted = self._stage_and_promote(name, _rows_to_arrow(name, tombstones, full_specs))
                new_parts: tuple[str, ...] = (*existing.parts, promoted)
                if len(new_parts) > max_parts:
                    new_parts = self._compact_keyed_parts(name, existing.schema, existing.keys, new_parts, part_seq)
                    self._discard_unpublished(promoted)
                tx.set_relation(
                    RelationDescriptor(
                        name=existing.name,
                        schema=existing.schema,
                        policy=existing.policy,
                        parts=new_parts,
                        dependencies=existing.dependencies,
                        keys=existing.keys,
                        cite_columns=existing.cite_columns,
                        meta=dict(existing.meta),
                    )
                )
                return WriteSummary(removed=len(tombstones), unchanged=len(current_map) - len(tombstones))
        except _NoOpWrite as noop:
            return noop.summary

    def publish_derived(
        self,
        name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        pin: InputPin,
        _transaction: Transaction | None = None,
        _run_signatures: Mapping[str, str] | None = None,
        completed_source_refs: Sequence[str] | None = None,
        cite_columns: Sequence[str] = (),
        extra_schema: Mapping[str, str] | None = None,
        allowed_forwarded_refs: Mapping[str, AbstractSet[str]] | AbstractSet[str] | None = None,
        meta_extra: Mapping[str, JsonValue] | None = None,
        allow_new_columns: bool = False,
    ) -> DerivedSummary:
        """Publish computed derived rows after equality-checking pinned view/reference identities and live source refs."""
        parse_relation_name(name)
        saved_refs: set[str] = set()
        with (self.catalog.write() if _transaction is None else nullcontext(_transaction)) as tx:
            rels = tx.relations
            _check_case_collision(rels, name)
            existing = rels.get(name)
            if existing is not None and existing.policy != "derived":
                raise LaceleafError("policy_violation", f"{name!r} has policy {existing.policy!r}, not 'derived'")
            cites = existing.cite_columns if existing is not None else tuple(dict.fromkeys(cite_columns))
            check_evidence_name_collisions(rels, name, has_cite_cols=bool(cites))
            merged_extra = prepare_cite_extra_schema(rows, cites, existing, extra_schema)

            all_inputs = tuple(dict.fromkeys((*pin.sources, *pin.references)))
            current_identities = {dep: _input_identity(rels, dep, core=self) for dep in all_inputs}
            if any(src not in rels for src in pin.sources) or any(current_identities[dep] is None for dep in all_inputs):
                return DerivedSummary(published=0, stale=missing_input_stale_count(rows, completed_source_refs))
            deps = derived_dependencies(rels, name, all_inputs, meta_extra)
            # Exact equality check on pinned driving views and named references (handles restore, view edits, joins).
            inputs_changed, sources_changed = pin_changes(self, rels, pin, current_identities)
            selection_layer = bool((existing.meta if existing is not None else {}).get("selection")
                                   or (meta_extra or {}).get("selection"))
            live = LiveSources(run_signatures=_run_signatures, accept_group_calls=selection_layer and not sources_changed)
            if not inputs_changed:
                requested = {str(r["input_unit_ref"]) for r in rows if r.get("input_unit_ref") is not None}
                requested.update(completed_source_refs or ())
                read_live_sources(self, tx, rels, pin, live, requested)
            valid_rows, emitted_sources, stale_count = split_stale_rows(
                rows, inputs_changed=inputs_changed, sources_changed=sources_changed, live=live
            )

            # Register citations ONLY for live accepted rows so stale units never abort live units or leak rows.
            valid_rows, saved_refs = prepare_and_register_citations(
                self,
                tx,
                valid_rows,
                relation_name=name,
                cite_columns=cite_columns,
                existing=existing,
                allowed_forwarded_refs=allowed_forwarded_refs,
            )
            schema_rows = valid_rows if valid_rows else coerce_citations_to_refs(rows, cites)
            schema = _resolve_schema(
                name,
                schema_rows,
                existing,
                leading_cols=tuple(merged_extra) if merged_extra else (),
                extra_schema=merged_extra,
                omittable_cols=cites,
                allow_new_columns=allow_new_columns,
            )
            cleared, stale_completed = cleared_sources(
                name,
                rows,
                completed_source_refs=completed_source_refs,
                existing=existing,
                run_signatures=_run_signatures,
                has_src_col=any(c == "input_unit_ref" for c, _ in schema),
                inputs_changed=inputs_changed,
                emitted_sources=emitted_sources,
                live=live,
            )
            stale_count += stale_completed

            parts: tuple[str, ...] = existing.parts if existing is not None else ()
            if valid_rows or cleared:
                part_seq = next(iter(tx.allocate_ids(f"part_seq:{name}", 1)))
                out_rows = derived_out_rows(self, tx, name, existing, [c for c, _ in schema], valid_rows, cleared, part_seq)
                specs = [("unit_ref", "VARCHAR"), *schema, (_ROW_SEQ, "BIGINT"), (_ROW_DELETED, "BOOLEAN")]
                promoted = self._stage_and_promote(name, _rows_to_arrow(name, out_rows, specs))
                parts = self._append_run_part(name, parts, promoted)

            if (existing is None and schema) or valid_rows or cleared:
                meta = derived_meta(
                    existing,
                    pin,
                    stale_count=stale_count,
                    filled=bool(valid_rows),
                    meta_extra=meta_extra,
                    cites=cites,
                    saved_refs=saved_refs,
                )
                tx.set_relation(
                    RelationDescriptor(
                        name=name,
                        schema=schema,
                        policy="derived",
                        parts=parts,
                        dependencies=deps,
                        cite_columns=cites,
                        meta=meta,
                    )
                )
                if existing is None:
                    rebind_shadowed_views(self, tx, name)
                elif schema != existing.schema:
                    refresh_dependent_view_schemas(self, tx, name)
            summary = DerivedSummary(published=len(valid_rows), stale=stale_count)
        if saved_refs and summary.published > 0:
            if _transaction is None:
                self._evict_unsaved(saved_refs)
            elif (bucket := self._active_tx_saved.get(id(_transaction))) is not None:
                bucket.update(saved_refs)
        return summary

    def write_accepted_derived_tx(
        self,
        tx: Transaction,
        name: str,
        old_to_new: Mapping[str, str],
        *,
        accepted_sources: Mapping[str, JsonValue] | None = None,
    ) -> RelationDescriptor:
        """Carry forward derived result rows for accepted units inside `tx`, preserving `unit_ref` and citations."""
        desc = tx.relations[name]
        parts = desc.parts
        if parts and old_to_new and any(c == "input_unit_ref" for c, _ in desc.schema):
            part_seq = next(iter(tx.allocate_ids(f"part_seq:{name}", 1)))
            paths = ", ".join(lit(self.data_dir / p) for p in parts)
            map_rows = ", ".join(f"({lit(old)}, {lit(new)})" for old, new in old_to_new.items())
            sql = (
                f"WITH _map(old_ref, new_ref) AS (VALUES {map_rows}), "
                f"_latest AS ("
                f"SELECT * FROM read_parquet([{paths}], union_by_name = true) "
                f"QUALIFY {_ROW_SEQ} = max({_ROW_SEQ}) OVER (PARTITION BY input_unit_ref)"
                f") "
                f"SELECT _latest.* REPLACE ("
                f"_map.new_ref AS input_unit_ref, "
                f"CAST({part_seq} AS BIGINT) AS {_ROW_SEQ}, "
                f"FALSE AS {_ROW_DELETED}"
                f") "
                f"FROM _latest JOIN _map ON _latest.input_unit_ref = _map.old_ref "
                f"WHERE NOT _latest.{_ROW_DELETED}"
            )
            with self._parquet_cursor() as con:
                tbl = con.sql(sql).to_arrow_table()
            if tbl.num_rows > 0:
                promoted = self._stage_and_promote(name, tbl)
                parts = self._append_run_part(name, parts, promoted)
        meta: dict[str, JsonValue] = dict(desc.meta)
        if accepted_sources:
            meta["accepted_sources"] = dict(accepted_sources)
        else:
            meta.pop("accepted_sources", None)
        updated = replace(desc, parts=parts, meta=meta)
        tx.set_relation(updated)
        return updated

    def _prepare_view_update(
        self,
        snap: _RevSnapshot,
        name: str,
        sql: str,
        *,
        view_proj: str | None,
        dependencies: Sequence[str] | None,
        cites: tuple[str, ...],
        meta_extra: Mapping[str, JsonValue] | None,
    ) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...], dict[str, JsonValue]]:
        rels = snap.relations
        existing = rels.get(name)
        clean_sql, bound_sql, extracted_deps, has_unit_ref, view_schema, uses_citations = (
            extract_sql_dependencies(self, snap, sql, project=view_proj)
        )
        _validate_view_cite_columns(name, cites, view_schema)
        raw_deps = tuple(dict.fromkeys((*extracted_deps, *(dependencies or ()))))
        deps = _check_dependencies_and_acyclic(rels, name, raw_deps)
        view_meta: dict[str, JsonValue] = dict(existing.meta) if existing is not None else {}
        view_meta.update({"sql": clean_sql, "bound_sql": bound_sql, "has_unit_ref": has_unit_ref})
        if uses_citations:
            view_meta["uses_citations"] = True
        else:
            view_meta.pop("uses_citations", None)
        if meta_extra:
            for k, v in meta_extra.items():
                if k == "bindings" and (v is None or v == {}):
                    view_meta.pop("bindings", None)
                else:
                    view_meta[k] = v
        if (meta_extra is None or "bindings" not in meta_extra) and isinstance(view_meta.get("bindings"), dict):
            pruned = prune_bindings(view_meta["bindings"], [c for c, _ in view_schema])
            if pruned:
                view_meta["bindings"] = pruned
            else:
                view_meta.pop("bindings", None)
        return view_schema, deps, view_meta

    def _validate_saved_view(
        self,
        tx: Transaction,
        name: str,
        existing: RelationDescriptor | None,
        view_schema: tuple[tuple[str, str], ...],
        view_meta: Mapping[str, JsonValue],
        *,
        in_tx: bool,
    ) -> None:
        is_generated = bool(view_meta.get("stage") or view_meta.get("internal") or view_meta.get("public_kind"))
        if existing is None:
            rebind_shadowed_views(self, tx, name)
            sync_stage_status_fallbacks(self, tx, name)
            if in_tx and is_generated:
                return
            try:
                with self._read_cursor(_RevSnapshot(tx.revision, tx.relations, uncommitted=True), targets=[name]):
                    pass
            except duckdb.Error as exc:
                raise LaceleafError("invalid_sql", f"view {name!r} failed to bind: {exc}") from None
            return

        sync_stage_status_fallbacks(self, tx, name)
        relations = tx.relations
        dep_views = [d for d in stale_targets(relations, [name]) if d in relations and relations[d].policy == "view"]
        skip_dep_check = (
            in_tx
            and is_generated
            and view_schema == existing.schema
            and _attachments_registry(relations) is None
        )
        if skip_dep_check or not (dep_views or not in_tx or not is_generated):
            return
        try:
            with self._read_cursor(
                _RevSnapshot(tx.revision, relations, uncommitted=True), targets=[name, *dep_views]
            ) as con:
                # Views that read this one keep their recorded output schema in step with it.
                for dep in dep_views:
                    resync_view_schema(con, tx, dep, relations[dep])
        except duckdb.Error as exc:
            msg = (
                f"redefining view {name!r} breaks a dependent view: {exc}"
                if dep_views
                else f"view {name!r} failed to bind: {exc}"
            )
            raise LaceleafError("invalid_sql", msg) from None

    def save_view(
        self,
        name: str,
        sql: str,
        *,
        dependencies: Sequence[str] | None = None,
        cite_columns: Sequence[str] = (),
        _transaction: Transaction | None = None,
        meta_extra: Mapping[str, JsonValue] | None = None,
    ) -> None:
        cites = _normalize_cite_columns(cite_columns)
        view_proj, _ = parse_relation_name(name)
        if _transaction is None:
            with self.catalog.read() as rev:
                existing_ro = rev.relations.get(name)
                if existing_ro is not None and existing_ro.policy == "view":
                    view_schema, deps, view_meta = self._prepare_view_update(
                        _RevSnapshot(rev.revision, rev.relations),
                        name,
                        sql,
                        view_proj=view_proj,
                        dependencies=dependencies,
                        cites=cites,
                        meta_extra=meta_extra,
                    )
                    if _view_matches(existing_ro, view_schema, deps, cites, view_meta):
                        return
        try:
            with (self.catalog.write() if _transaction is None else nullcontext(_transaction)) as tx:
                rels = tx.relations
                _check_case_collision(rels, name)
                check_evidence_name_collisions(rels, name, has_cite_cols=False)
                existing = rels.get(name)
                if existing is not None and existing.policy != "view":
                    raise LaceleafError("name_collision", f"{name!r} already exists as {existing.policy!r}")
                view_schema, deps, view_meta = self._prepare_view_update(
                    _RevSnapshot(tx.revision, rels),
                    name,
                    sql,
                    view_proj=view_proj,
                    dependencies=dependencies,
                    cites=cites,
                    meta_extra=meta_extra,
                )
                if existing is not None and _view_matches(existing, view_schema, deps, cites, view_meta):
                    if _transaction is None:
                        raise _NoOpWrite(WriteSummary())
                    return
                tx.set_relation(
                    RelationDescriptor(
                        name=name,
                        schema=view_schema,
                        policy="view",
                        parts=(),
                        dependencies=deps,
                        cite_columns=cites,
                        meta=view_meta,
                    )
                )
                self._validate_saved_view(tx, name, existing, view_schema, view_meta, in_tx=_transaction is not None)
        except _NoOpWrite:
            return

    def drop(self, name: str) -> None:
        if name.lower() in PROTECTED_NAMES or is_internal_name(name):
            raise LaceleafError("invalid_argument", f"cannot drop protected system relation {name!r}")
        with self.catalog.write() as tx:
            if name in tx.relations and tx.relations[name].meta.get("made_for"):
                owner = tx.relations[name].meta["made_for"]
                raise LaceleafError(
                    "invalid_argument",
                    f"cannot drop made document collection {name!r} directly; drop {owner!r} instead",
                )
            desc = tx.relations.get(name)
            companion_drops: list[str] = []
            if desc is not None and desc.policy == "derived":
                status_cands = [
                    rel_name
                    for rel_name in (f"{name}_status", f"_status__{name}")
                    if (rel := tx.relations.get(rel_name)) is not None and rel.meta.get("status_for") == name
                ]
                scopes_cands = [
                    rel_name
                    for rel_name in (f"_scopes__{name}",)
                    if (rel := tx.relations.get(rel_name)) is not None and rel.meta.get("scopes_for") == name
                ]
                made_views = sorted(
                    rel_name
                    for rel_name, rel in tx.relations.items()
                    if rel.policy == "view" and name in (rel.meta.get("made_for"), rel.meta.get("reviews_for"))
                )
                made_backings = sorted(
                    rel_name
                    for rel_name, rel in tx.relations.items()
                    if rel.meta.get("made_for") == name and rel.policy != "view"
                )
                candidates = [*status_cands, *scopes_cands, *made_views, *made_backings]
                cand_set = set(candidates)
                external_deps = sorted(
                    {
                        dep
                        for rel_name in (*candidates, name)
                        for dep in dependents(tx.relations, rel_name)
                        if dep not in cand_set and dep != name
                    }
                )
                if external_deps:
                    raise LaceleafError(
                        "has_dependents",
                        f"cannot drop {name!r} because other relations depend on it: {', '.join(external_deps)}",
                    )
                companion_drops = candidates
            elif desc is not None and desc.policy == "files" and name.startswith("_files__"):
                check_drop(tx.relations, name)
                col_name = name[len("_files__"):]
                meta_rel = f"_file_meta__{col_name}"
                if (meta_desc := tx.relations.get(meta_rel)) is not None and meta_desc.meta.get("file_meta_for") == col_name:
                    companion_drops = [meta_rel]
            else:
                check_drop(tx.relations, name)
            for rel_name in companion_drops:
                tx.drop_relation(rel_name)
            tx.drop_relation(name)
            rebind_shadowed_views(self, tx, name)
        journal_dir = self.root / "journal"
        if journal_dir.is_dir():
            for dropped in (name, *companion_drops):
                (journal_dir / f"{dropped}.log").unlink(missing_ok=True)

    def snapshot(self, name: str) -> None:
        with self.catalog.write() as tx:
            tx.snapshot(name)

    def snapshots(self) -> list[dict[str, Any]]:
        """`{"name", "created", "revision"}` for every snapshot, oldest first (`created` is an ISO-8601 string)."""
        return [
            {"name": s.name, "created": s.created.isoformat(), "revision": s.revision}
            for s in self.catalog.list_snapshots()
        ]

    def restore(self, name: str) -> None:
        with self.catalog.write() as tx:
            tx.restore(name)
        _close_idle_read_conn(self._read_lock, self._idle_binds, self._idle_epoch)

    def drop_snapshot(self, name: str) -> None:
        with self.catalog.write() as tx:
            tx.drop_snapshot(name)

    def reclaim(self) -> ReclaimSummary:
        """Reclaim unreferenced Parquet parts, blobs, and page-cache images under catalog pin coordination."""
        return reclaim_storage(self)
