"""The bucket: thin public shell (`Bucket`, `Relation`, `Groups`, `open`) over `SQLiteCatalog` and `Core`.

Core storage, transactions, snapshots, citations, dependency tracking, and project schemas live in `laceleaf.core.engine`
and `laceleaf.storage.sqlite`. Subsystem workflows delegate cleanly to their owning modules (`run`, `refresh`,
`recipes`, `files`, `splitters`, `display`, `fts`, `semantic`, `remote`, `attach`).
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import difflib
import hashlib
import json
import math
import numbers
import shutil
import sys
import tempfile
import threading
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, overload

import duckdb

from . import citations
from . import log as _log  # noqa: F401  # installs default stderr fallback on the "laceleaf" logger
from . import offline as offline_mod
from . import schema as schema_mod
from .core.engine import (
    Core,
    ReclaimSummary,
    WriteSummary,
    duckdb_evidence_ref,
    duckdb_ref,
    duckdb_schema,
    evidence_name,
    evidence_owner,
    parse_relation_name,
    project_from_schema,
    project_search_chain,
    public_kind,
    relation_duckdb_parts,
)
from .core.pool import checkout_bound, discard_checked_out_bind
from .core.scan import _NoOpWrite
from .core.spec import (
    BindingsSpec,
    ColumnsSpec,
    ConfiguredTool,
    ReferenceSpec,
    ToolTarget,
    merge_dep_names,
    merge_reference_spec,
    unwrap_tool_fn,
)
from .errors import LaceleafError
from .media import peaks as _peaks
from .media.blobs import IMAGE_SUFFIXES, render_oriented_image_png, render_pdf_page_png
from .pipeline import recipes
from .pipeline import refresh as refreshing
from .pipeline import reviews as reviews_mod
from .pipeline import run as runs
from .pipeline.calls import _check_max_cost, _check_on_progress
from .pipeline.plan import OverInput, Plan
from .pipeline.project import Project
from .pipeline.run import AcceptSummary, Preview, RunProgress, SessionCache
from .relation import Groups as Groups
from .relation import Relation as Relation
from .relation import (
    _coerce_reference_handles,
    _columns,
    _extract_relation_deps,
    _invalid_sql,
    _materialize_warm_conn,
    _resolve_tool,
    _scrub_duckdb_error,
    _unwrap_progress_error,
    _wrap_user_progress,
)
from .search import fts
from .sources import attach, remote, splitters
from .sources import files as file_sources
from .sources.files import AddSummary, FilePathsInput
from .sources.tables import (
    ColumnTypesSpec,
    TableRowsInput,
    _batch_size,
    _coerce_table_input,
    _coerce_value,
    _existing_point_py_types,
    _infer_citation_types,
    _infer_point_types,
    _parse_types_spec,
    _same_column_type,
    _validate_inferred_point_rows,
    check_storable,
)
from .storage.handles import _BoundConn, _relation, _relation_bucket, _RevisionHandle, _set_meta
from .storage.row_types import _check_user_columns
from .storage.sqlite import SQLiteCatalog
from .units import Citation

# ---------------------------------------------------------------------------
# Public `open()` and `Bucket` shell
# ---------------------------------------------------------------------------

def open(  # noqa: PLR0913
    path: str | Path,
    create: bool = False,
    *,
    lock_timeout: float = 0.0,
    snapshot: str | None = None,
    edition: str | None = None,
    cache: str | Path | None = None,
    originals: str = "lazy",
    endpoint_url: str | None = None,
    offline: bool | None = None,
    models_dir: offline_mod.ModelsDirInput = None,
) -> Bucket:
    """Open a bucket: a directory that holds files, what laceleaf read from them, and your results.

        import laceleaf, laceleaf_tools
        b = laceleaf.open("project.bucket", create=True)
        b.add_files("files", "docs/*.pdf")      # or b.sync_folder("files", "docs") for a folder that changes
        laceleaf_tools.read_pages(b, "files")      # page text, OCR for scans -> b["page_text"]
        hits = b["page_text"].search('"water main"', snippets=True, highlights=True).rows()
        png = b.render_page(hits[0]["unit_ref"], page=hits[0]["page"])   # Path to a PNG of the page

        # web app: from laceleaf import ui; first line of do_GET: if ui.handle_http(self, b): return
        # HTML: <link rel="stylesheet" href="/laceleaf/ui/laceleaf-ui.css">   (handle_http serves /laceleaf/ui/*)
        #       <script type="module" src="/laceleaf/ui/index.js"></script>
        #       <laceleaf-page-viewer id="viewer"></laceleaf-page-viewer>
        # JS:   viewer.show(hit)   // a .to_records() hit sent as JSON (keep its "cite" and "highlights"), or a citation
        # own image route (/api/page-image serving the render_page PNG): viewer.src = url; viewer.highlights = boxes

        # more steps, one line each (help(laceleaf) has them all; help(laceleaf.ui) lists the web components):
        b.run(laceleaf_tools.html_text, over="files", into="web_text")      # .html pages, legacy charsets decoded
        b.run(laceleaf_tools.extract(schema=Record, model="anthropic/claude-haiku-5-5"),
              over=b["page_text"], into="records")                       # a model fills a pydantic Record, cited
        laceleaf_tools.ocr(b, "files", engine="rapidocr:auto")   # scans + garbled stored text, in each file's script
        b.run(laceleaf_tools.transcribe_audio, over="files", into="transcripts")   # audio/video -> timed segments

    Parameters:
        path: Local bucket directory path or published remote URL (`s3://`, `https://`, `file://`).
        create: Create a new local bucket if none exists at `path`.
        lock_timeout: Seconds to wait for the bucket write lock before raising `locked`.
        snapshot: Open a named local snapshot read-only.
        edition: Open a specific published edition from a remote URL read-only.
        cache: Local cache directory for pulled remote buckets.
        originals: Remote original-file fetch mode (`'lazy'`, `'all'`, or `'none'`).
        endpoint_url: Optional custom S3-compatible endpoint URL.
        offline: Run in offline/air-gapped mode (defaults to `LACELEAF_OFFLINE`).
        models_dir: Directory of prefetched local models (overrides `LACELEAF_MODELS_DIR`).
    """
    eff_offline = offline_mod.validate_offline_flag(offline)
    eff_models_dir = offline_mod.validate_models_dir(models_dir)
    if not remote.is_url(path):
        if edition is not None:
            raise LaceleafError("invalid_argument", "edition= selects a published bucket")
        return Bucket(
            path,
            create,
            lock_timeout=lock_timeout,
            snapshot=snapshot,
            offline=eff_offline,
            models_dir=eff_models_dir,
        )
    if create:
        raise LaceleafError("invalid_argument", "a published bucket opens read-only")
    if snapshot is not None:
        raise LaceleafError("invalid_argument", "use edition= to open a published edition")
    with offline_mod.offline_scope(eff_offline, models_dir=eff_models_dir):
        pulled = remote.pull(str(path), cache, originals, endpoint_url, edition)
    bucket = Bucket(
        pulled.root,
        snapshot=pulled.manifest_id,
        remote=pulled,
        offline=eff_offline,
        models_dir=eff_models_dir,
    )
    bucket.pulled = pulled.summary
    return bucket


def _validate_lock_timeout(lock_timeout: float) -> float:
    if (
        isinstance(lock_timeout, bool)
        or not isinstance(lock_timeout, numbers.Real)
        or not math.isfinite(float(lock_timeout))
        or float(lock_timeout) < 0.0
    ):
        raise LaceleafError("invalid_argument", f"lock_timeout must be a non-negative finite number, not {lock_timeout!r}")
    return float(lock_timeout)


def _unknown_name_hint(target: str, available: Sequence[str], *, label: str, cap: int = 20) -> str:
    sorted_avail = sorted(dict.fromkeys(available))
    parts: list[str] = []
    if sorted_avail:
        matches = difflib.get_close_matches(target, sorted_avail, n=1, cutoff=0.6)
        if matches:
            parts.append(f"did you mean {matches[0]!r}?")
        shown = sorted_avail[:cap]
        extra = f" (+{len(sorted_avail) - cap} more)" if len(sorted_avail) > cap else ""
        parts.append(f"available {label}: {', '.join(shown)}{extra}")
    else:
        parts.append(f"no {label} exist in this bucket yet")
    return "; ".join(parts)


def _making_call_hint(name: str, kinds: Mapping[str, str]) -> str:
    """The call that creates a missing text layer, with the bucket's own collection name."""
    collections = sorted(n for n, k in kinds.items() if k == "collection")
    files = collections[0] if collections else "files"
    if name == "page_text" or name.startswith("page_text_"):
        first = "" if collections else "b.add_files('files', 'docs/*.pdf'), then "
        return f"; {first}laceleaf_tools.read_pages(b, {files!r}) creates it"
    if name.endswith("_text"):
        first = "" if collections else "b.add_files('files', 'docs/*'), then "
        return (
            f"; {first}b.run(laceleaf_tools.html_text, over={files!r}, into={name!r}) creates it from .html files, "
            f"b.run(laceleaf_tools.plain_text, over={files!r}, into={name!r}) from .txt files"
        )
    return ""


def _open_catalog(
    root: Path,
    *,
    create: bool,
    lock_timeout: float,
    snapshot: str | None,
    remote: Any,
) -> tuple[SQLiteCatalog, str | None, Path | None]:
    db_file = root / "catalog.sqlite3"
    if snapshot is not None:
        if create:
            raise LaceleafError("invalid_argument", "cannot pass create=True when opening a snapshot")
        if not db_file.is_file():
            raise LaceleafError("bucket_not_found", f"no laceleaf bucket at {root}")
        catalog = SQLiteCatalog(root, read_only=True, lock_timeout=lock_timeout)
        snaps = catalog.list_snapshots()
        match = next((s for s in snaps if s.name == snapshot), None)
        if match is None:
            hint = _unknown_name_hint(snapshot, [s.name for s in snaps], label="snapshots")
            raise LaceleafError("unknown_name", f"there is no snapshot named {snapshot!r} in this bucket ({hint})")
        scratch_dir = Path(tempfile.mkdtemp(prefix="laceleaf-snapshot-")) if remote is None else None
        return catalog, match.id, scratch_dir
    if root.is_file():
        raise LaceleafError(
            "bucket_not_found",
            f"laceleaf.open opens a bucket directory, not a document. To read {root.name}: "
            f"b = laceleaf.open('project.bucket', create=True); b.add_files('files', {str(root)!r}); "
            "laceleaf_tools.read_pages(b, 'files'); "
            "hits = b['page_text'].search(query, snippets=True, highlights=True).rows() (see help(laceleaf.open))",
        )
    if not db_file.is_file() and not create:
        raise LaceleafError(
            "bucket_not_found",
            f"no laceleaf bucket at {root} (pass create=True to create a new bucket: "
            f"b = laceleaf.open({str(root)!r}, create=True), then b.add_files('files', 'docs/*.pdf'), "
            "laceleaf_tools.read_pages(b, 'files'), "
            "and b['page_text'].search(query, snippets=True, highlights=True); see help(laceleaf.open))",
        )
    return SQLiteCatalog(root, read_only=False, lock_timeout=lock_timeout), None, None


def _normalize_key_cols(key: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(key, str):
        return (key,)
    if isinstance(key, Sequence) and not isinstance(key, (bytes, bytearray)) and all(isinstance(k, str) for k in key):
        return tuple(key)
    raise LaceleafError("invalid_argument", f"key must be a column name or sequence of column names, not {key!r}")


def _check_unknown_typed_columns(
    duck_types: Mapping[str, str],
    row_dicts: Sequence[Mapping[str, Any]],
    inferred: Mapping[str, str],
    allowed_missing: set[str],
) -> None:
    if not duck_types:
        return
    input_cols: set[str] = set(inferred)
    for rec in row_dicts:
        input_cols.update(rec)
    if not input_cols:
        return
    unknown_typed = [c for c in duck_types if c not in input_cols and c not in allowed_missing]
    if unknown_typed:
        raise LaceleafError("invalid_argument", f"types= names column(s) not in input: {unknown_typed}")


def _check_existing_schema_compat(
    name: str,
    existing_schema: Mapping[str, str],
    duck_types: Mapping[str, str],
    inferred: Mapping[str, str],
    *,
    infer_types: bool,
) -> None:
    for col, decl in duck_types.items():
        if col in existing_schema and not _same_column_type(existing_schema[col], decl):
            raise LaceleafError(
                "type_mismatch",
                f"column {col!r} of {name!r} has type {existing_schema[col]}, cannot declare {decl}",
            )
    if infer_types:
        return
    for col, inf in inferred.items():
        if col in existing_schema and col not in duck_types and not _same_column_type(existing_schema[col], inf):
            raise LaceleafError(
                "type_mismatch",
                f"column {col!r} of {name!r} has type {existing_schema[col]}, got {inf} with infer_types=False",
            )


def _visible_relation_names(rev: Any, project: str | None) -> set[str]:
    chain_set = set(project_search_chain(project))
    visible_lower: set[str] = {"citations"}
    for rname, rdesc in rev.relations.items():
        if rname.startswith("_laceleaf"):
            continue
        rproj, rlocal = relation_duckdb_parts(rname, rdesc)
        if duckdb_schema(rproj) not in chain_set:
            continue
        if public_kind(rdesc) is not None or "stage" in rdesc.meta or rdesc.meta.get("status_for"):
            visible_lower.add(rlocal.lower())
            if rdesc.policy != "view" and rdesc.cite_columns:
                visible_lower.add(evidence_name(rlocal).lower())
    return visible_lower


def _warn_all_failed(summary: runs.Summary, target: str) -> None:
    if not summary.failed or summary.failed != summary.processed:
        return
    details = f" {summary.stop_reason}" if summary.stop_reason else ""
    if summary.failures:
        ref, msg = summary.failures[0]
        head = msg.strip().splitlines()[0] if msg.strip() else msg
        details += f" First failure ({ref}): {head}." if ref is not None else f" First failure: {head}."
    warnings.warn(
        f"All {summary.failed} attempted unit(s) failed in {target}.{details} "
        "Pass strict=True or call res.summary.raise_for_failures() to raise on failures.",
        UserWarning,
        stacklevel=4,
    )


class Bucket:
    """A bucket directory returned by `laceleaf.open`.

    Index saved layers and tables with `b[name]` (a `Relation`) and list them with `b.names()`.
    Core methods: `sync_folder`/`add_files`, `run`, `search`, `cite`, `render_page`, and `add_table`.
    Drift & status: `status()` (`out_of_date` rows after `sync_folder`), `plan()`, `refresh()` (for `define()` recipes), `accept_changes(layer)`.
    Snapshots: `snapshot(name)`, `snapshots()`, `restore(name)`, `drop_snapshot(name)`, `laceleaf.open(path, snapshot=name)` (read-only view for diffing layers or rendering old pages).
    See `help(laceleaf)` and `AGENTS.md` for the full pipeline and web app wiring.
    """

    path: Path
    catalog: SQLiteCatalog
    core: Core
    pulled: dict[str, Any] | None = None

    def __init__(
        self,
        path: str | Path,
        create: bool = False,
        *,
        lock_timeout: float = 0.0,
        snapshot: str | None = None,
        remote: Any = None,
        offline: bool | None = None,
        models_dir: offline_mod.ModelsDirInput = None,
    ) -> None:
        eff_lock_timeout = _validate_lock_timeout(lock_timeout)
        eff_offline = offline_mod.validate_offline_flag(offline)
        root = Path(path).resolve()
        eff_models_dir = offline_mod.validate_models_dir(models_dir)
        self.catalog, self._snapshot_id, scratch_dir = _open_catalog(
            root, create=create, lock_timeout=eff_lock_timeout, snapshot=snapshot, remote=remote
        )
        self._snapshot: str | None = snapshot
        self._read_only = snapshot is not None
        self.offline: bool = eff_offline
        self.models_dir: offline_mod.ModelsDirConfig | None = eff_models_dir
        self.path = root
        self._scratch_dir = scratch_dir
        self._scratch_finalizer: weakref.finalize | None = None
        self.core = Core(
            self.catalog,
            root,
            snapshot=self._snapshot,
            snapshot_id=self._snapshot_id,
            scratch_dir=scratch_dir,
            offline=eff_offline,
        )
        self.store = self.core.store
        self._lock_timeout = eff_lock_timeout
        self._remote = remote
        self._closed = False
        self._handle_lock = threading.RLock()
        self._file_rows_lock = threading.Lock()
        self._file_rows: OrderedDict[tuple[int, str], tuple[dict[str, Any], int | None]] = OrderedDict()
        self._tls = threading.local()
        self._warm_conn: _BoundConn | None = None
        self._pending_mat_conns: weakref.WeakSet[_BoundConn] = weakref.WeakSet()
        self._active_handle: weakref.ReferenceType[_RevisionHandle] | None = None
        self._live_handles: weakref.WeakSet[_RevisionHandle] = weakref.WeakSet()
        self._last_queries_handle: _RevisionHandle | None = None
        self._session_cache = SessionCache()
        self._recipe_tools: dict[str, ToolTarget] = {}
        if scratch_dir is not None:
            self._init_snapshot_scratch(root, scratch_dir)

    def _init_snapshot_scratch(self, root: Path, scratch_dir: Path) -> None:
        try:
            assert self._snapshot is not None
            self.catalog.validate_snapshot(self._snapshot, expected_id=self._snapshot_id)
            if (root / "reader.lock").exists():
                handle = self._acquire_handle()
                handle.close()
        except BaseException:
            self._release_cached_handles(drop_warm_conn=True)
            shutil.rmtree(scratch_dir, ignore_errors=True)
            raise
        self._scratch_finalizer = weakref.finalize(self, shutil.rmtree, scratch_dir, True)

    def writable(self) -> None:
        """Raise `closed` or `read_only` if this bucket handle cannot be modified."""
        if self._closed:
            raise LaceleafError("closed", "bucket is closed")
        if self._read_only:
            raise LaceleafError("read_only", "cannot modify a read-only bucket")

    @contextlib.contextmanager
    def _defer_warm_mat(self) -> Iterator[None]:
        prev = getattr(self._tls, "defer_mat", False)
        self._tls.defer_mat = True
        try:
            yield
        finally:
            self._tls.defer_mat = prev

    def _release_cached_handles(self, *, drop_warm_conn: bool = False) -> None:
        warm_to_close: _BoundConn | None = None
        with self._handle_lock:
            self._last_queries_handle = None
            self._active_handle = None
            if drop_warm_conn:
                self._pending_mat_conns.clear()
                if self._warm_conn is not None:
                    warm = self._warm_conn
                    self._warm_conn = None
                    warm.displaced = True
                    if warm.refcount == 0:
                        warm_to_close = warm
        if warm_to_close is not None:
            warm_to_close.close()

    def _materialize_bound_locked(self, rev: Any, bound: _BoundConn, *, promote: bool = False) -> None:
        if bound not in self._pending_mat_conns:
            return
        con = bound.con
        if con is None or bound._state[0] is None:
            self._pending_mat_conns.discard(bound)
            return
        try:
            _materialize_warm_conn(self.core, rev, con)
        except BaseException:
            self._pending_mat_conns.discard(bound)
            if self._warm_conn is bound:
                self._warm_conn = None
            bound.displaced = True
            cached = self._active_handle() if self._active_handle is not None else None
            if cached is not None and cached._bound is bound:
                self._active_handle = None
            discard_checked_out_bind(self.core, con)
            if bound.refcount == 0:
                bound.close()
            raise
        self._pending_mat_conns.discard(bound)
        if promote:
            old_warm = self._warm_conn
            if old_warm is not None and old_warm is not bound:
                self._pending_mat_conns.discard(old_warm)
                old_warm.displaced = True
                if old_warm.refcount == 0:
                    old_warm.close()
            bound.displaced = False
            self._warm_conn = bound

    def _ensure_handle_materialized(self, handle: _RevisionHandle | None) -> None:
        if handle is None or not self._pending_mat_conns:
            return
        bound = handle._bound
        if bound is None or bound not in self._pending_mat_conns:
            return
        with self._handle_lock:
            if self._closed or bound not in self._pending_mat_conns:
                return
            if self._snapshot is None:
                is_current = self.catalog.head_revision() == handle.revision
            else:
                match = next((s for s in self.catalog.list_snapshots() if s.name == self._snapshot), None)
                is_current = match is not None and match.id == self._snapshot_id
            if not is_current or (self._warm_conn is not None and self._warm_conn is not bound):
                self._pending_mat_conns.discard(bound)
                return
            self._materialize_bound_locked(handle.rev, bound, promote=True)
            self._active_handle = weakref.ref(handle)

    def _checkout_warm_conn_locked(self, rev: Any, *, materialize: bool = True) -> _BoundConn:
        warm = self._warm_conn
        if (
            warm is not None
            and warm.con is not None
            and warm.revision == rev.revision
            and warm.snapshot_id == self._snapshot_id
        ):
            if materialize and warm in self._pending_mat_conns:
                self._materialize_bound_locked(rev, warm, promote=True)
            return warm
        if warm is not None:
            self._warm_conn = None
            self._pending_mat_conns.discard(warm)
            warm.displaced = True
            if warm.refcount == 0:
                warm.close()
        con, release = checkout_bound(self.core, rev)
        if materialize:
            try:
                _materialize_warm_conn(self.core, rev, con)
            except BaseException:
                discard_checked_out_bind(self.core, con)
                if release is not None:
                    release(con)
                else:
                    con.close()
                raise
            bound = _BoundConn(rev.revision, self._snapshot_id, con, release)
            self._warm_conn = bound
            return bound
        bound = _BoundConn(rev.revision, self._snapshot_id, con, release)
        bound.displaced = True
        self._pending_mat_conns.add(bound)
        return bound

    def _acquire_handle(self, *, materialize: bool | None = None) -> _RevisionHandle:
        if materialize is None:
            materialize = not getattr(self._tls, "defer_mat", False)
        with self._handle_lock:
            if self._closed:
                raise LaceleafError("closed", "bucket is closed")
            cached = self._active_handle() if self._active_handle is not None else None
            if cached is not None and cached._state[1] is not None:
                if self._snapshot is None:
                    if self.catalog.head_revision() == cached.revision:
                        if materialize and cached._bound is not None and cached._bound in self._pending_mat_conns:
                            self._materialize_bound_locked(cached.rev, cached._bound, promote=True)
                        return cached
                else:
                    match = next((s for s in self.catalog.list_snapshots() if s.name == self._snapshot), None)
                    if match is not None and match.id == self._snapshot_id:
                        if materialize and cached._bound is not None and cached._bound in self._pending_mat_conns:
                            self._materialize_bound_locked(cached.rev, cached._bound, promote=True)
                        return cached
            cached = None
            self._active_handle = None
            pin_ctx = self.core._read_rev()
            rev = pin_ctx.__enter__()
            try:
                bound = self._checkout_warm_conn_locked(rev, materialize=materialize)
                handle = _RevisionHandle(rev, pin_ctx, bound, self._handle_lock)
            except BaseException:
                pin_ctx.__exit__(*sys.exc_info())
                raise
            self._live_handles.add(handle)
            self._active_handle = weakref.ref(handle)
        return handle

    def _cursor_with_handle(
        self, *, project: str | None = None, materialize: bool | None = None,
    ) -> tuple[duckdb.DuckDBPyConnection, _RevisionHandle]:
        handle = self._acquire_handle(materialize=materialize)
        return handle.cursor(project), handle

    def _cursor(self, *, project: str | None = None) -> duckdb.DuckDBPyConnection:
        cur, handle = self._cursor_with_handle(project=project)
        with self._handle_lock:
            if not self._closed:
                self._last_queries_handle = handle
        return cur

    @property
    def _queries(self) -> duckdb.DuckDBPyConnection:
        return self._cursor()

    @property
    def _session_cache_limit(self) -> int:
        return self._session_cache.limit

    @_session_cache_limit.setter
    def _session_cache_limit(self, value: int) -> None:
        if type(value) is not int or value < 0:
            raise LaceleafError("invalid_argument", "session cache limit must be a non-negative integer")
        self._session_cache.set_limit(value)

    @property
    def _unsaved_cites(self) -> dict[str, dict[str, Any]]:
        return self.core._unsaved_cites

    @property
    def revision(self) -> int:
        """The revision visible to this bucket, including a pinned snapshot."""
        if self._snapshot is None and self._snapshot_id is None:
            return self.catalog.head_revision()
        with self.core._read_rev() as rev:
            return rev.revision

    def footer_null_counts(
        self, name: str, columns: Sequence[str], expected_rows: int, expected_rev: int | None,
    ) -> dict[str, int]:
        """Exact null counts from Parquet metadata for a relation with a known live row count.

        Pass the row count and revision from the same read. A missing key means unknown, including
        when versions overlap, a revision changed or a footer lacks statistics. No data pages are read.
        """
        from .core.scan import footer_null_counts

        with self.core._read_rev() as rev:
            revision = rev.revision
            if expected_rev is not None and revision != expected_rev:
                return {}
            desc = rev.relations.get(name)
            if desc is None:
                return {}
            try:
                counts = footer_null_counts(self.core.data_dir, desc, columns, expected_rows)
            except (OSError, ValueError):
                return {}
        return counts if self.revision == revision else {}

    def close(self) -> None:
        """Release open DuckDB handles, catalog connections, and snapshot scratch directories."""
        with self._handle_lock:
            if self._closed:
                return
            self._closed = True
            self.core._closed = True
            self.core._unsaved_cites.clear()
            self._active_handle = None
            self._last_queries_handle = None
            live = list(self._live_handles)
            warm = self._warm_conn
            self._warm_conn = None
            self._pending_mat_conns.clear()
            if warm is not None:
                warm.displaced = True
        for handle in live:
            handle.close()
        if warm is not None:
            warm.close()
        self.core.close()
        attach._state(self.core).close()
        self._recipe_tools.clear()
        if self._scratch_finalizer is not None:
            self._scratch_finalizer()
            self._scratch_finalizer = None

    def __enter__(self) -> Bucket:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        path_str = str(getattr(self, "path", "<unknown>"))
        if getattr(self, "_closed", True):
            return f"Bucket({path_str!r}, closed)"
        try:
            with self.core._read_rev() as rev:
                all_names = list(self.core.public_names(rev=rev))
        except Exception:
            return f"Bucket({path_str!r}, closed)"
        cap = 12
        if len(all_names) > cap:
            shown = ", ".join(repr(n) for n in all_names[:cap])
            return f"Bucket({path_str!r}, names=[{shown}, ... +{len(all_names) - cap} more])"
        return f"Bucket({path_str!r}, names={all_names!r})"

    # ---- snapshots & GC --------------------------------------------------------------

    def snapshot(self, name: str) -> None:
        """Save the bucket as it stands now under `name` (letters, digits, `.`, `_`, `-`); no data is copied.

        Taking the same name again does nothing if the bucket is unchanged and is refused if it changed. Open a
        read-only view with `laceleaf.open(path, snapshot=name)` to diff layers via `.to_records()` or call
        `render_page()` on removed/amended files (writes there raise `read_only`). List with `snapshots()`, roll
        back with `restore(name)`, or remove with `drop_snapshot(name)`.
        """
        self.writable()
        self.core.snapshot(name)

    def snapshots(self) -> list[dict[str, Any]]:
        """List saved snapshots as JSON-ready `{"name", "created", "revision"}` dicts, oldest first.

        Create with `snapshot(name)`, roll back with `restore(name)`, remove with `drop_snapshot(name)`, or inspect
        read-only via `laceleaf.open(path, snapshot=name)` (diff layers via `.to_records()` or call `render_page()` on
        removed/amended files).
        """
        if self._closed:
            raise LaceleafError("closed", "bucket is closed")
        return self.core.snapshots()

    def restore(self, name: str) -> None:
        """Make snapshot `name` current again as a new commit, so restoring a later snapshot undoes it.

        Rows and files added afterwards get `unit_ref`s never handed out before, so a citation never points at
        different content. Results computed since the snapshot survive only while another snapshot names them.
        See `snapshot(name)`, `snapshots()`, `drop_snapshot(name)`, and `laceleaf.open(path, snapshot=name)`
        (read-only view to diff layers via `.to_records()` or call `render_page()` on removed/amended files without
        rolling back).
        """
        self.writable()
        self.core.restore(name)
        self._release_cached_handles(drop_warm_conn=True)

    def drop_snapshot(self, name: str) -> None:
        """Delete a named snapshot. Unpinned Parquet parts it alone held are retired automatically."""
        self.writable()
        self.core.drop_snapshot(name)

    def gc(self) -> ReclaimSummary:
        """Reclaim unreferenced Parquet parts, blobs, and cached page/peak files.

        Writes already reclaim superseded parts and retry reader-pinned parts on the next publish.
        Use this full sweep for orphaned files, blobs and caches.
        Snapshots and open readers keep what they need. `copy=False` links are removed, never their originals.
        """
        self.writable()
        self._release_cached_handles(drop_warm_conn=True)
        return self.core.reclaim()

    def is_busy(self, layer: str | None = None) -> bool:
        """Return True if a worker currently holds the bucket lock or the given layer's lock."""
        if self._closed:
            raise LaceleafError("closed", "bucket is closed")
        if self._remote is not None:
            return False
        return self.catalog.is_busy(layer=layer)

    # ---- core tables, views, queries, projects, citations ----------------------------

    def add_table(
        self,
        name: str,
        rows: TableRowsInput,
        *,
        key: str | Sequence[str] | None = None,
        mode: str = "append",
        types: ColumnTypesSpec | None = None,
        infer_types: bool = True,
        sequence: str | None = None,
        encoding: str | None = None,
        partial: bool = False,
        bindings: Mapping[str, Any] | None = None,
    ) -> Relation:
        """Ingest rows (from Python dicts, CSV, Parquet, JSONL, Arrow, or DataFrames) into a table.

        `key=` optionally names the key column(s); it may be omitted when updating an existing table. Without a key
        the table is keyless (`Relation.key_columns == ()`): `mode="append"` adds the rows, `mode="replace"`
        replaces all rows, each row gets its own `unit_ref`, and there is no upsert, `partial=True`, or
        `delete_rows`. Passing `key=` for an existing keyless table keys it in place (its rows must be unique and
        non-NULL on those columns; they keep their `unit_ref`s) and then writes as below. On a keyed table,
        `mode="append"` (the default) upserts by key: new keys are added and existing keys updated. `partial=True` (with
        `mode="append"` on an existing keyed table) merges provided columns into existing rows, preserving omitted
        columns and defaulting omitted columns to None for newly inserted keys. `mode="replace"` treats `rows` as
        the whole table and removes absent keys. There is no `mode="upsert"`. `sequence="id"` has laceleaf number a
        key column for new rows (append only; a row that sets it is refused), so several processes can append
        without choosing IDs. A non-UTF-8 CSV is read in its detected encoding when that is clearly non-Western;
        name others with `encoding="cp1252"`. A new table's columns holding `laceleaf.Citation` values become
        citation columns; `types=` declares one up front (an empty table, or a first batch with only None).
        `b.delete_rows(name, keys)` removes rows.
        """
        self.writable()
        if type(partial) is not bool:
            raise LaceleafError("invalid_argument", f"partial must be a bool, not {partial!r}")
        norm_bindings = schema_mod.normalize_bindings(bindings) if bindings is not None else None
        duck_types, cite_cols, py_types = _parse_types_spec(types)
        if duck_types:
            _check_user_columns(list(duck_types))
        existing_desc = None
        existing_schema: dict[str, str] | None = None
        with self.core._read_rev() as rev:
            existing_desc = rev.relations.get(name)
            if existing_desc is not None:
                existing_schema = dict(existing_desc.schema)
        if existing_desc is not None and existing_desc.policy != "keyed":
            raise LaceleafError("policy_violation", f"{name!r} has policy {existing_desc.policy!r}, not 'keyed'")
        if key is None:
            key_cols = existing_desc.keys if existing_desc is not None else ()
        else:
            key_cols = _normalize_key_cols(key)
        # Keyed inputs must be checked for duplicate keys across the entire input.
        is_seq_rows = isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray))
        batch = not key_cols and (isinstance(rows, (str, Path)) or not isinstance(rows, Sequence))
        eff_py_types = {**_existing_point_py_types(existing_schema, py_types), **py_types} if is_seq_rows else dict(py_types)
        batches = _coerce_table_input(
            rows, batch=batch, infer_types=infer_types, py_types=eff_py_types,
            existing_schema=existing_schema, encoding=encoding,
        )
        with offline_mod.offline_scope(self.offline), contextlib.closing(batches):
            row_dicts, inferred = next(batches)
            if inferred:
                _validate_inferred_point_rows(row_dicts, inferred)
            if existing_desc is None and not inferred and (cite_types := _infer_citation_types(row_dicts, py_types)):
                extra_duck, extra_cites, _ = _parse_types_spec(cite_types)
                if extra_duck:
                    _check_user_columns(list(extra_duck))
                duck_types = {**duck_types, **extra_duck}
                cite_cols = [*cite_cols, *extra_cites]
            if not inferred and (point_types := _infer_point_types(row_dicts, eff_py_types)):
                extra_duck, _, extra_py = _parse_types_spec(point_types)
                if extra_duck:
                    _check_user_columns(list(extra_duck))
                duck_types = {**duck_types, **extra_duck}
                row_dicts = [
                    {k: (_coerce_value(k, v, extra_py[k]) if k in extra_py else v) for k, v in rec.items()}
                    for rec in row_dicts
                ]
            # Validate explicit types= against input columns (when present) and against existing table schema.
            allowed_missing = ({sequence} if sequence is not None else set()) | set(cite_cols)
            _check_unknown_typed_columns(duck_types, row_dicts, inferred, allowed_missing)
            if existing_schema is not None:
                _check_existing_schema_compat(name, existing_schema, duck_types, inferred, infer_types=infer_types)
            if ((existing_desc is not None and existing_desc.policy == "keyed") or not key_cols) and "unit_ref" in inferred:
                inferred = {c: t for c, t in inferred.items() if c != "unit_ref"}
            merged_schema = {**inferred, **duck_types} if (inferred or duck_types) else None
            if merged_schema:
                check_storable(name, merged_schema)
            if key_cols:
                key_type_map = {**(existing_schema or {}), **(merged_schema or {})}
                for k in key_cols:
                    kt = key_type_map.get(k)
                    if kt is not None and kt in (schema_mod.POINT_DUCK_TYPE, f"{schema_mod.POINT_DUCK_TYPE}[]"):
                        raise LaceleafError(
                            "invalid_argument",
                            f"column {k!r} has type {kt} and cannot be used as a table key",
                        )
            meta_extra: dict[str, Any] | None = None
            if norm_bindings is not None:
                target_cols: set[str] = {"unit_ref"}
                if existing_schema:
                    target_cols.update(existing_schema)
                target_cols.update(inferred)
                target_cols.update(duck_types)
                for rec in row_dicts:
                    target_cols.update(rec)
                if sequence is not None:
                    target_cols.add(sequence)
                norm_bindings = schema_mod.normalize_bindings(norm_bindings, columns=target_cols)
                meta_extra = {"bindings": norm_bindings if norm_bindings else None}
            with self.core._table_writer(
                name, batch=batch, bulk=bool(row_dicts) and (batch or len(row_dicts) >= _batch_size(len(row_dicts[0]))),
                cites=bool(cite_cols), keyed=bool(key_cols),
            ) as (tx, append_part):
                summary = self.core.write_keyed(
                    name,
                    row_dicts,
                    keys=key_cols,
                    mode=mode,
                    cite_columns=cite_cols,
                    extra_schema=merged_schema,
                    sequence=sequence,
                    meta_extra=meta_extra,
                    partial=partial,
                    _transaction=tx, _append_part=append_part,
                )
                for chunk, _ in batches:
                    if inferred:
                        _validate_inferred_point_rows(chunk, inferred)
                    # Replace once, then append within the same revision.
                    more = self.core.write_keyed(
                        name, chunk, keys=(), mode="append", cite_columns=cite_cols,
                        extra_schema=merged_schema, _transaction=tx, _append_part=append_part,
                    )
                    summary = dataclasses.replace(summary, added=summary.added + more.added)
        proj, _ = parse_relation_name(name)
        cur, handle = self._cursor_with_handle(project=proj, materialize=False)
        return _relation(
            cur.sql(f"SELECT * FROM {duckdb_ref(name)}"),
            self,
            collection=name,
            summary=summary,
            rev_handle=handle,
        )

    def delete_rows(self, name: str, keys: Any) -> WriteSummary:
        """Delete rows matching the given key value(s) from a keyed table."""
        self.writable()
        with self.core.catalog.read() as rev:
            desc = rev.relations.get(name)
            if desc is None:
                raise LaceleafError("unknown_name", f"there is no relation named {name!r} in this bucket")
            if desc.policy == "keyed" and not desc.keys:
                raise LaceleafError(
                    "invalid_argument",
                    f"table {name!r} has no key, so there is nothing to delete rows by; key it with "
                    f"b.add_table({name!r}, rows, key=...), or rewrite it with add_table(..., mode='replace')",
                )
            n_keys = len(desc.keys)
        if n_keys == 1:
            key_list = list(keys) if isinstance(keys, (list, tuple, set)) else [keys]
        elif isinstance(keys, tuple) and len(keys) == n_keys and not any(isinstance(x, (tuple, list)) for x in keys):
            key_list = [keys]
        elif isinstance(keys, (list, tuple)):
            key_list = list(keys)
        else:
            raise LaceleafError("invalid_argument", f"composite key requires {n_keys}-tuples")
        summary = self.core.delete_rows(name, keys=key_list)
        self._release_cached_handles(drop_warm_conn=True)
        return summary

    def bindings(self, name: str) -> dict[str, Any]:
        """Return a deep copy of table/view/layer metadata bindings for `name`, or `{}` if unset."""
        if self._closed:
            raise LaceleafError("closed", "bucket is closed")
        with self.core._read_rev() as rev:
            desc = rev.relations.get(name)
            if desc is None or public_kind(desc) is None:
                raise LaceleafError("unknown_name", f"there is no relation named {name!r} in this bucket")
            raw = desc.meta.get("bindings")
            return copy.deepcopy(raw) if isinstance(raw, dict) else {}

    def set_bindings(self, name: str, bindings: Mapping[str, Any] | None) -> dict[str, Any]:
        """Set or clear (`None` or `{}`) metadata bindings on a public relation."""
        self.writable()
        normalized = schema_mod.normalize_bindings(bindings)
        try:
            with self.core.catalog.write() as tx:
                desc = tx.relations.get(name)
                if desc is None or public_kind(desc) is None:
                    raise LaceleafError("unknown_name", f"there is no relation named {name!r} in this bucket")
                cols = {c for c, _ in desc.schema}
                if desc.policy != "view":
                    cols.add("unit_ref")
                normalized = schema_mod.normalize_bindings(normalized, columns=cols)
                new_meta = dict(desc.meta)
                if normalized:
                    new_meta["bindings"] = normalized
                else:
                    new_meta.pop("bindings", None)
                if new_meta == desc.meta:
                    raise _NoOpWrite(WriteSummary())
                tx.set_relation(dataclasses.replace(desc, meta=new_meta))
        except _NoOpWrite:
            pass
        return copy.deepcopy(normalized)

    def save_view(
        self,
        name: str,
        sql: str,
        *,
        cite_columns: Sequence[str] = (),
        bindings: Mapping[str, Any] | None = None,
    ) -> Relation:
        """Save or replace a named read-only SQL SELECT view."""
        self.writable()
        norm_bindings = schema_mod.normalize_bindings(bindings) if bindings is not None else None
        try:
            if norm_bindings is None:
                self.core.save_view(name, sql, cite_columns=cite_columns)
            else:
                try:
                    with self.core.catalog.write() as tx:
                        existing_before = tx.relations.get(name)
                        self.core.save_view(name, sql, cite_columns=cite_columns, _transaction=tx)
                        desc = tx.relations[name]
                        norm_bindings = schema_mod.normalize_bindings(
                            norm_bindings, columns=[c for c, _ in desc.schema]
                        )
                        new_meta = dict(desc.meta)
                        if norm_bindings:
                            new_meta["bindings"] = norm_bindings
                        else:
                            new_meta.pop("bindings", None)
                        if new_meta != desc.meta:
                            desc = dataclasses.replace(desc, meta=new_meta)
                            tx.set_relation(desc)
                        if existing_before is not None and desc == existing_before:
                            raise _NoOpWrite(WriteSummary())
                except _NoOpWrite:
                    pass
        except LaceleafError as exc:
            if exc.code == "cycle":
                raise LaceleafError("invalid_argument", str(exc)) from None
            raise
        return self[name]

    def drop_view(self, name: str) -> None:
        """Drop a saved SQL view by name."""
        self.writable()
        with self.core.catalog.read() as rev:
            desc = rev.relations.get(name)
            if desc is None or public_kind(desc) is None:
                raise LaceleafError("unknown_name", f"there is no view named {name!r} in this bucket")
            if public_kind(desc) != "view":
                raise LaceleafError("invalid_argument", f"{name!r} is a {public_kind(desc)}, not a view")
        self.core.drop(name)
        self._release_cached_handles(drop_warm_conn=True)

    def drop(self, name: str) -> None:
        """Drop a table, file collection, derived layer, view, or recipe (`"alice.housing.names"`) by name.

        Refused while other layers or saved views depend on it; the error lists them in drop order. A dropped
        name never reissues its old `unit_ref`s. `drop_files(collection, paths)` removes single files.
        """
        self.writable()
        if recipes.drop(self, name):
            self._release_cached_handles(drop_warm_conn=True)
            return
        with self.core.catalog.read() as rev:
            desc = rev.relations.get(name)
            if desc is None or public_kind(desc) is None:
                raise LaceleafError("unknown_name", f"there is no relation named {name!r} in this bucket")
            kind = public_kind(desc)
        if kind == "collection":
            file_sources.drop_collection(self.core, name)
        else:
            self.core.drop(name)
        self._release_cached_handles(drop_warm_conn=True)
        with contextlib.suppress(Exception):
            fts.prune_relation_indexes(self, name)

    def names(self, kind: str | None = None) -> dict[str, str]:
        """Return `{name: kind}` for all public relations and recipes; kind is table, collection, layer or view.

        Read any listed name with `b[name]`; quote dotted names in SQL: `SELECT * FROM "alice.housing.parts"`.
        """
        if self._closed:
            raise LaceleafError("closed", "bucket is closed")
        with self.core._read_rev() as rev:
            return self.core.public_names(kind, rev=rev)

    @_invalid_sql
    def __getitem__(self, name: str) -> Relation:
        if self._closed:
            raise LaceleafError("closed", "bucket is closed")
        with self.core._read_rev() as rev:
            desc = rev.relations.get(name)
            if desc is not None and (public_kind(desc) is not None or "stage" in desc.meta):
                cur, handle = self._cursor_with_handle()
                rel = _relation(
                    cur.sql(f"SELECT * FROM {duckdb_ref(name, desc)}"), self, collection=name, rev_handle=handle
                )
                if public_kind(desc) is not None and "stage" in desc.meta:
                    _set_meta(rel).recipe = name
                return rel
            if (owner := evidence_owner(name)) is not None:
                desc = rev.relations.get(owner)
                if desc is not None and desc.policy != "view" and public_kind(desc) is not None and desc.cite_columns:
                    cur, handle = self._cursor_with_handle()
                    return _relation(
                        cur.sql(f"SELECT * FROM {duckdb_evidence_ref(owner, desc)}"),
                        self,
                        evidence=True,
                        rev_handle=handle,
                    )
            if (
                desc is not None
                and name.endswith("_status")
                and desc.policy == "view"
                and (desc.meta.get("status_for") or "stage" in desc.meta)
            ):
                cur, handle = self._cursor_with_handle()
                return _relation(
                    cur.sql(f"SELECT * FROM {duckdb_ref(name, desc)}"),
                    self,
                    rev_handle=handle,
                )
            kinds = self.core.public_names(rev=rev)
        hint = _unknown_name_hint(name, list(kinds), label="relations")
        make = _making_call_hint(name, kinds)
        raise LaceleafError("unknown_name", f"there is no relation named {name!r} in this bucket ({hint}){make}")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or getattr(self, "_closed", True):
            raise AttributeError(f"'Bucket' object has no attribute {name!r}")
        try:
            with self.core._read_rev() as rev:
                avail = list(self.core.public_names(rev=rev))
                desc = rev.relations.get(name)
                owner = evidence_owner(name)
                owner_desc = rev.relations.get(owner) if owner is not None else None
                exists = (
                    (desc is not None and (public_kind(desc) is not None or "stage" in desc.meta))
                    or (
                        desc is not None
                        and name.endswith("_status")
                        and desc.policy == "view"
                        and bool(desc.meta.get("status_for") or "stage" in desc.meta)
                    )
                    or (
                        owner_desc is not None
                        and owner_desc.policy != "view"
                        and public_kind(owner_desc) is not None
                        and bool(owner_desc.cite_columns)
                    )
                )
        except Exception:
            raise AttributeError(f"'Bucket' object has no attribute {name!r}") from None
        if exists:
            names_text = ", ".join(repr(n) for n in avail[:20])
            suffix = f" (saved names: {names_text})" if names_text else ""
            raise AttributeError(
                f"'Bucket' object has no attribute {name!r}; did you mean b[{name!r}]?{suffix}"
            )
        hint = _unknown_name_hint(name, avail, label="saved names")
        raise AttributeError(
            f"'Bucket' object has no attribute {name!r}. "
            f"Access saved collections, layers, and views with b[name]. "
            f"List all saved names with b.names() ({hint})."
        )

    def _validate_select_tables(
        self,
        tables: Mapping[str, Relation],
        rev: Any,
        project: str | None,
    ) -> list[tuple[str, duckdb.DuckDBPyRelation]]:
        visible_lower = _visible_relation_names(rev, project)
        seen_aliases: set[str] = set()
        validated_tables: list[tuple[str, duckdb.DuckDBPyRelation]] = []
        for alias, rel in tables.items():
            if not isinstance(alias, str) or not alias:
                raise LaceleafError("invalid_argument", f"tables key must be a non-empty string, not {alias!r}")
            alias_key = alias.lower()
            if alias_key in seen_aliases:
                raise LaceleafError("name_collision", f"duplicate tables= alias {alias!r}")
            if alias_key in visible_lower:
                raise LaceleafError("name_collision", f"tables= alias {alias!r} collides with an existing relation")
            seen_aliases.add(alias_key)
            if not isinstance(rel, duckdb.DuckDBPyRelation):
                raise LaceleafError("invalid_argument", f"tables[{alias!r}] must be a Relation")
            rel_bucket = _relation_bucket(rel)
            if rel_bucket is None or rel_bucket.path != self.path:
                raise LaceleafError("invalid_argument", f"tables[{alias!r}] must come from this bucket")
            validated_tables.append((alias, rel))
        return validated_tables

    @staticmethod
    def _parse_single_select(cur: duckdb.DuckDBPyConnection, query: str) -> str:
        try:
            stmts = cur.extract_statements(query)
        except duckdb.Error as exc:
            raise LaceleafError("invalid_sql", _scrub_duckdb_error(str(exc))) from None
        if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
            raise LaceleafError("read_only", "sql() only accepts a single SELECT statement")
        return stmts[0].query.rstrip().rstrip(";").rstrip()

    def _run_select(
        self,
        query: str,
        params: Sequence[Any] | Mapping[str, Any] | None,
        tables: Mapping[str, Relation] | None,
        *,
        project: str | None = None,
    ) -> Relation:
        if tables is not None and not isinstance(tables, Mapping):
            raise LaceleafError("invalid_argument", "tables must be a mapping of alias to Relation")
        if params is not None and (isinstance(params, (str, bytes, bytearray)) or not isinstance(params, (Sequence, Mapping))):
            raise LaceleafError("invalid_argument", "params must be a sequence or mapping, not a string or bytes")
        handle = self._acquire_handle()
        if tables:
            validated_tables = self._validate_select_tables(tables, handle.rev, project)
            cur = handle.new_cursor(project)
        else:
            validated_tables = []
            cur = handle.cursor(project)
        clean_sql = self._parse_single_select(cur, query)
        for alias, rel in validated_tables:
            # Register via Arrow table so cross-connection / snapshot Relations always work.
            cur.register(alias, rel.to_arrow_table())
        try:
            with offline_mod.offline_scope(self.offline):
                rel = cur.sql(clean_sql, params=list(params) if isinstance(params, Sequence) else params) if params is not None else cur.sql(clean_sql)
        except duckdb.Error as exc:
            handle = None  # type: ignore[assignment]
            cur = None  # type: ignore[assignment]
            try:
                attach.explain(self.core, clean_sql)
            except LaceleafError:
                raise
            except Exception:
                pass
            raise LaceleafError("invalid_sql", _scrub_duckdb_error(str(exc))) from None
        return _relation(rel, self, rev_handle=handle)

    @_invalid_sql
    def sql(
        self,
        query: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
        tables: Mapping[str, Relation] | None = None,
    ) -> Relation:
        """Run one read-only DuckDB SELECT over tables, layers, collections, saved views and `citations`.

        `params=` binds `?` or `$name` values; `tables={"a": rel}` names other Relations for this query only.
        Macros `file_ref(ref)`, `page_of(ref)`, `cite_page(ref)`, `chunk_parent(ref)`, `region_parent(ref)` take a
        ref or a one-element `cite` list (write `cite_page(cite[1])` for longer lists). `.rows()` on the result
        resolves only a column named `cite` to `Citation`s; open other refs with `b.read(ref)`.
        """
        return self._run_select(query, params, tables, project=None)

    @_invalid_sql
    def _project_sql(
        self,
        schema: str,
        query: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
        tables: Mapping[str, Relation] | None = None,
    ) -> Relation:
        return self._run_select(query, params, tables, project=project_from_schema(schema))

    def project(self, name: str, *, parent: str | Project | None = None, files: Any = recipes.UNCHANGED) -> Project:
        """Open or create a project: a named scope whose recipes run over a subset of files.

        `files="SELECT file FROM files WHERE file LIKE 'housing/%'"` sets that subset; omitted, the project opens
        unchanged; `files=None` clears it. Names are dotted paths (`alice.housing`); `proj.define(...)` declares a
        recipe there, read as `proj["names"]` or `b["alice.housing.names"]`.
        """
        if self._closed:
            raise LaceleafError("closed", "bucket is closed")
        parent_name = parent.name if isinstance(parent, Project) else parent
        return Project(self, recipes.open_project(self, name, parent_name, files))

    def cite(self, unit_ref: str, quote: str | None = None, **kwargs: Any) -> Citation:
        """Mint a grounded `Citation` pointing into a current file, page, or table row.

        Cite a quote on a search hit, then read its page boxes:
        `b.cite(hit["unit_ref"], quote="water main").to_dict()["highlights"]`.
        A quote on a row cites its `text` column unless `field=` names another. A quote on a PDF page ref
        (`hit["input_unit_ref"]`) that the page's own text layer lacks is cited through the page's OCR text row,
        so the returned citation's `unit_ref` is that row's.
        """
        if self._closed or self.core._closed:
            raise LaceleafError("closed", "bucket is closed")
        with offline_mod.offline_scope(self.offline):
            cur, handle = self._cursor_with_handle()
            return citations.cite(self.core, unit_ref, quote, rev=handle.rev, con=cur, **kwargs)

    def read(self, ref: str | Citation | list[str] | list[Citation]) -> Citation:
        """Resolve a citation reference string (or `Citation`) back to its current source.

        Takes a ref, a `Citation`, or a one-element `cite` list. Raises `gone` when its source was replaced.
        `citation.highlights()` gives the boxes to draw on `citation.page_image()`.
        """
        if self._closed or self.core._closed:
            raise LaceleafError("closed", "bucket is closed")
        with offline_mod.offline_scope(self.offline):
            cur, handle = self._cursor_with_handle()
            return citations.read(self.core, ref, rev=handle.rev, con=cur)

    # ---- Run, recipe and refresh calls --------------------------

    @overload
    def run(self, fn: ToolTarget, *, over: OverInput, into: str, columns: ColumnsSpec | None = None,
            bindings: BindingsSpec | None = None,
            using: str | Sequence[str] = (), reference: ReferenceSpec = (), batch: int | None = None,
            parallel: int | None = None, group_by: str | Sequence[str] = (), reuse: bool = True,
            strict: bool = False, on_progress: Callable[[RunProgress], Any] | None = None,
            max_cost: float | None = None, rate_limit: float | None = None, split_on_error: bool | None = None, priority: bool = False) -> Relation: ...

    @overload
    def run(self, fn: ToolTarget, *, over: OverInput, into: None = None, columns: ColumnsSpec | None = None,
            bindings: BindingsSpec | None = None,
            using: str | Sequence[str] = (), reference: ReferenceSpec = (), batch: int | None = None,
            parallel: int | None = None, group_by: str | Sequence[str] = (), reuse: bool = True,
            strict: bool = False, on_progress: Callable[[RunProgress], Any] | None = None,
            max_cost: float | None = None, rate_limit: float | None = None, split_on_error: bool | None = None, priority: bool = False) -> Preview: ...

    @_unwrap_progress_error
    def run(
        self, fn: ToolTarget, *, over: OverInput, into: str | None = None, columns: ColumnsSpec | None = None,
        bindings: BindingsSpec | None = None,
        using: str | Sequence[str] = (), reference: ReferenceSpec = (), batch: int | None = None,
        parallel: int | None = None, group_by: str | Sequence[str] = (), reuse: bool = True,
        strict: bool = False, on_progress: Callable[[RunProgress], Any] | None = None,
        max_cost: float | None = None, priority: bool = False,
        rate_limit: float | None = None, split_on_error: bool | None = None,
    ) -> Relation | Preview:
        """Run a tool over input units, saving into a layer (`into=`) or returning an unsaved `Preview`.

        `over`: a table, collection, layer or view name, a `Relation`, or a splitter such as `b.pages("files")`.
        `using`: layers joined to each unit (`unit.using["page_text"]`). `reference`: tables or layers every call
        can read (`unit.reference["aliases"]`, `unit.reference_rows(name)`), whole or keyed by columns.
        `batch=N` calls the tool with `laceleaf.Batch` lists; `parallel=N` runs N calls on threads; `group_by` calls a
        selection tool once per group; `strict=True` raises on the first failure; `max_cost=` stops scheduling
        once provider-reported charges reach it. `on_progress` gets a `laceleaf.RunProgress` on the calling thread.
        `rate_limit=` spaces call starts across this run's threads in calls per second. Failed batches split
        by default except for TimeoutError and ConnectionError. Initial calls retry those twice, with waits
        capped at 60 seconds. Two consecutive calls exhausting transport retries stop the run. Override splitting with
        `split_on_error=True` or `False`. Return `unit.failure(message)`
        inside a batch to mark one item for retry on the next run without replaying its neighbors.
        Reruns process only what changed and say why (`rerun (tool changed)`, `settings changed`, `input changed`,
        `reference changed`, ...). Failed units are listed by `b.errors()`; finished units are committed every
        2 s, so another process can watch `<layer>_status`. One saved run holds the bucket's worker lock at a
        time: another waits `lock_timeout` (from `laceleaf.open`), then raises `bucket_busy`. Table edits from other
        processes commit at once; a result whose input row changed during the run is dropped and rerun later.
        """
        if into is not None:
            self.writable()
        _check_on_progress(on_progress)
        _check_max_cost(max_cost)
        if type(priority) is not bool:
            raise LaceleafError("invalid_argument", "priority must be boolean")
        progress_cb = _wrap_user_progress(on_progress)
        raw_fn, opts = _resolve_tool(
            self, fn, over=over, into=into, columns=columns, bindings=bindings, using=using, reference=reference,
            batch=batch, parallel=parallel, group_by=_columns(group_by), reuse=reuse, strict=strict,
            rate_limit=rate_limit, split_on_error=split_on_error,
        )
        if into is None:
            with offline_mod.offline_scope(self.offline, models_dir=self.models_dir):
                preview = runs.run_unsaved(self, raw_fn, opts, on_progress=progress_cb, max_cost=max_cost)
            if not strict:
                _warn_all_failed(preview.summary, "preview")
            return preview
        with offline_mod.offline_scope(self.offline, models_dir=self.models_dir):
            summary = runs.run(self, raw_fn, opts, on_progress=progress_cb, max_cost=max_cost, priority=priority)
        if not strict:
            _warn_all_failed(summary, repr(into))
        cur, handle = self._cursor_with_handle(materialize=False)
        return _relation(cur.sql(f"SELECT * FROM {duckdb_ref(into)}"), self, collection=into, summary=summary, rev_handle=handle)

    def plan(
        self, *targets: Any, over: OverInput | None = None, into: str | None = None,
        columns: ColumnsSpec | None = None, bindings: BindingsSpec | None = None,
        using: str | Sequence[str] = (), reference: ReferenceSpec = (),
        batch: int | None = None, parallel: int | None = None, group_by: str | Sequence[str] = (),
        reuse: bool = True,
    ) -> Plan | refreshing.RefreshPlan:
        """Preview what a tool run or recipe refresh will process, reuse, or rerun without executing.

        `b.plan(tool, over=..., into=...)` takes `run()`'s arguments; `b.plan("names")` plans recipes and what
        they read. It calls no tool and writes nothing.
        """
        with offline_mod.offline_scope(self.offline, models_dir=self.models_dir):
            if over is None and all(isinstance(t, str) for t in targets):
                return refreshing.plan(self, targets, reuse=reuse)
            if len(targets) != 1 or isinstance(targets[0], str) or over is None:
                raise LaceleafError("invalid_argument", "plan() takes target names, or one tool with over=")
            raw_fn, opts = _resolve_tool(
                self, targets[0], over=over, into=into, columns=columns, bindings=bindings, using=using, reference=reference,
                batch=batch, parallel=parallel, group_by=_columns(group_by), reuse=reuse,
            )
            return runs.plan(self, raw_fn, opts)

    def define(self, name: str, tool: ToolTarget, *, over: str | Relation, where: str | None = None,
               using: str | Sequence[str] = (), reference: ReferenceSpec = (), batch: int | None = None,
               parallel: int | None = None, group_by: str | Sequence[str] | None = None) -> str:
        """Declare recipe `name`: run `tool` over `over` on each `refresh()`. Nothing runs until then.

        `over` is a name, an unmodified `b.pages()`/`clips()`/`frames()`/`chunks()`, or a SELECT; filter with
        `where="page = 1"`. `reference=` and `using=` take the forms `run()` takes. The last declaration wins; a
        changed one is computed into a new layer on the next refresh. Read it with `b[name]`; inspect it with
        `b.recipe(name)`. An ungrouped selection tool is refused here; run it with `run()` or pass `group_by=`.
        """
        return self._define(
            recipes.ROOT, name, tool, over=over, where=where, using=using, reference=reference,
            batch=batch, parallel=parallel, group_by=group_by,
        )

    def _define(self, schema: str, name: str, tool: ToolTarget, **kwargs: Any) -> str:
        self.writable()
        refs = _coerce_reference_handles(self, kwargs.get("reference") or ())
        if isinstance(tool, ConfiguredTool):
            settings, using, side, recipe_refs = _extract_relation_deps(self, unwrap_tool_fn(tool.fn), tool.settings, ns=schema)
            tool = dataclasses.replace(tool, settings=settings, recipe_ref_handles=recipe_refs)
            kwargs["using"] = merge_dep_names(using, kwargs.get("using") or ())
            refs = merge_reference_spec(side, refs)
        kwargs["reference"] = refs
        return recipes.define(self, schema, name, tool, **kwargs)

    def recipe(self, name: str) -> dict[str, Any]:
        """Inspect the stored recipe definition and dependencies for `name`."""
        return recipes.inspect(self, name)

    @_unwrap_progress_error
    def refresh(
        self,
        *targets: str,
        strict: bool = False,
        reuse: bool = True,
        on_progress: Callable[[RunProgress], Any] | None = None,
    ) -> dict[str, Relation]:
        """Execute out-of-date `b.define()` recipe stages (all recipes if no targets are given) in dependency order.

        Only layers declared with `b.define()` are refreshed here; ad-hoc `b.run()` layers refresh by re-calling the
        tool (`laceleaf_tools.read_pages(b, ...)` or `b.run(..., reuse=True)`). Check drift with `b.status()` or accept
        source changes without re-running via `b.accept_changes(layer)`. Returns `{full name: Relation}`, each with its
        run summary as `.summary`. `strict=True` raises at the first failed unit, or after a recipe that leaves units
        waiting; what finished is saved.
        """
        self.writable()
        _check_on_progress(on_progress)
        with offline_mod.offline_scope(self.offline, models_dir=self.models_dir):
            return refreshing.refresh(
                self, targets, strict=strict, reuse=reuse, on_progress=_wrap_user_progress(on_progress)
            )

    def accept_changes(
        self,
        layer: str,
        *,
        files: str | Sequence[str] | None = None,
        units: str | Sequence[str] | None = None,
        reason: str | None = None,
    ) -> AcceptSummary:
        """Accept source-version bumps for a single derived layer (or recipe stage) without re-running tools.

        Keeps each result's `unit_ref` and citations against the retained source bytes; a later edit to the same
        source marks it `out_of_date` again. Returns an `AcceptSummary`.
        """
        self.writable()
        return runs.accept_changes(self, layer, files=files, units=units, reason=reason)

    def status(self) -> Relation:
        """`(layer, unit_ref, state, message, code, ran_at, group_keys)` for every file, layer unit and recipe.

        States are `done`, `nothing_found`, `failed`, `waiting` and `out_of_date`. Edits from `sync_folder()`
        surface as `state='out_of_date'` until refreshed (`refresh()` / re-run) or accepted (`accept_changes(layer)`);
        `group_keys` holds JSON `{"file": ...}` for `group_by="file"` layers. Use `.to_records()` for JSON
        (converts `ran_at` to an ISO-8601 string), `.rows()` or `.fetchall()` in Python, or filter drift rows with
        `b.status().filter("state = 'out_of_date'").to_records()`.
        Indexing `b.status()` raises `invalid_argument`.
        """
        cur, handle = self._cursor_with_handle()
        return _relation(cur.sql(refreshing.status_sql(self)), self, rev_handle=handle)

    def errors(self) -> Relation:
        """Failed attempts across all layers and recipes, with `status()`'s columns plus `file`.

        `file` names the file a failed file or page came from (None for a failed table row). Includes retries
        that kept earlier results. Read with `.rows()` or `.fetchall()` (`b.errors()[0]` raises
        `invalid_argument`), or filter: `b.errors().filter("layer = 'totals'")`.
        """
        sql = refreshing.status_sql(self, errors_only=True)
        collections = [name for name, kind in self.names().items() if kind == "collection"]
        if collections:
            union = " UNION ALL ".join(f"SELECT unit_ref, file FROM {schema_mod.q(c)}" for c in collections)
            sql = f"SELECT s.*, c.file FROM ({sql}) s LEFT JOIN ({union}) c ON c.unit_ref = file_ref(s.unit_ref)"
        else:
            sql = f"SELECT s.*, NULL::VARCHAR AS file FROM ({sql}) s"
        cur, handle = self._cursor_with_handle()
        return _relation(cur.sql(sql), self, rev_handle=handle)

    # ---- Reviews -------------------------------------------------------

    def review(
        self,
        layer: str,
        target: str,
        verdict: str,
        *,
        aspect: str = "",
        note: str = "",
        reviewer: str = "",
        sample: str | None = None,
    ) -> int:
        """Record one verdict on a result of `layer` and return its `review_id`.

        `target` is a row of the layer (`"people:3.0"`: judge that output) or an input unit (`"pages:12.0"`: judge
        everything the tool made for it, which is the way to review a unit where nothing was found). `verdict` is
        `correct`, `incorrect`, `uncertain` or `cleared` (withdraws this reviewer's earlier verdict on the same target
        and aspect). `aspect` is `""` for the whole result, a column (`"amount"`) or any named check (`"quote supports
        claim"`). `reviewer` is whatever name the caller passes; laceleaf never fills it in. Reviews are appended to
        the `reviews` table and never overwritten; the `<layer>_reviews` view shows the latest verdict per (unit,
        item, aspect, reviewer), whether it still applies after reruns (`match`: current, carried, needs_recheck,
        gone) and `outcome` (`disputed` when reviewers disagree on correct vs incorrect). Dropping the layer drops the
        view; the `reviews` rows stay.
        """
        self.writable()
        return reviews_mod.review(
            self, layer, target, verdict, aspect=aspect, note=note, reviewer=reviewer, sample=sample
        )

    def review_sample(self, layer: str, n: int, *, seed: int | None = None, name: str | None = None) -> str:
        """Draw `n` random results of `layer` to review and return the sample's name.

        The drawn units are in `review_samples` (with how many results of their state the layer had); pass
        `sample=` that name to `review()` so `scorecard()` reports the sample's size, not only what was flagged.
        """
        self.writable()
        return reviews_mod.sample(self, layer, n, seed=seed, name=name)

    def export_reviews(self, layer: str | None = None, *, reviewer: str | None = None) -> dict[str, Any]:
        """Return each reviewer's latest verdicts as a `laceleaf-patch@2` dict for `apply_patch()` elsewhere.

        `layer` and `reviewer` narrow the export. `json.dump` the result to share it as a file; `laceleaf-client.js`
        writes the same format from a published page.
        """
        return reviews_mod.export_patch(self, layer, reviewer)

    def apply_patch(self, patch: Mapping[str, Any] | str | Path, *, dry_run: bool = False) -> dict[str, Any]:
        """Apply a `laceleaf-patch@2` dict or JSON file: its table edits, then its verdicts under each `reviewer`.

        Returns `{"applied", "skipped", "unmatched", "conflicts"}`. An edited key is written only while its row is
        still the one the editor saw; otherwise it is listed in `conflicts` with the current and proposed rows. A unit
        review whose results have changed since it was made is recorded as `needs_recheck`. Edits and verdicts this bucket already
        holds are skipped; an edit to a table this bucket lacks creates it, as a live save would, and review targets
        it does not have are listed in `unmatched` with the reason.
        Disagreements between reviewers show as `outcome = 'disputed'` in `<layer>_reviews`. `dry_run=True` reports
        the same counts without writing.
        """
        self.writable()
        if isinstance(patch, (str, Path)):
            try:
                patch = json.loads(Path(patch).read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise LaceleafError("invalid_argument", f"cannot read the patch {str(patch)!r}: {e}") from e
        return reviews_mod.apply_patch(self, patch, dry_run=dry_run)  # type: ignore[arg-type]

    def scorecard(self, layer: str) -> Relation:
        """Review counts for `layer` per tool version (`tool`, `fn`, `run_sig`), unit state and sample.

        Units where something was found (`done`) and where nothing was (`nothing_found`) are counted apart, since
        they measure different errors. Rows with `sample` NULL are ad-hoc reviews: counts only, not a rate.
        A sample row adds `drawn` and `population`. Reviews whose result changed count under the version they
        judged, as `needs_recheck`.
        """
        return reviews_mod.scorecard(self, layer)

    def check_reviews(
        self, layer: str, fn: ToolTarget, *, over: str | Relation, sample: str | None = None, **run_options: Any
    ) -> list[dict[str, Any]]:
        """Run `fn` unsaved over only the reviewed units of `layer` and report, per review, whether its result is
        `same` or `changed`.

        `changed` also covers an item that can no longer be told apart from its neighbours (two identical
        unkeyed rows), so it errs toward a recheck. Use it before rerunning a whole layer with a changed tool:
        `over` is the layer's input (a name or
        Relation), `sample=` limits the run to one review sample. Saving the full run afterwards with
        `b.run(fn, over=..., into=layer)` in the same session reuses these results instead of calling again.
        """
        if "into" in run_options:
            raise LaceleafError("invalid_argument", "check_reviews never saves; drop into= (save with b.run afterwards)")
        units = reviews_mod.reviewed_units(self, layer, sample)
        if not units:
            return []
        if any(u.startswith("_group:") for u in units):
            raise LaceleafError("invalid_argument", f"check_reviews does not support group_by layers like {layer!r} yet")
        rel = self[over] if isinstance(over, str) else over
        rel = rel.filter("unit_ref IN (SELECT unnest(?::VARCHAR[]))", params=[units])
        missing = sorted(set(units) - {str(r[0]) for r in rel.project("unit_ref").fetchall()})
        if missing:
            raise LaceleafError(
                "invalid_argument",
                f"over= does not contain {len(missing)} reviewed unit(s) of {layer!r}, e.g. {missing[0]!r}; pass the layer's input",
            )
        preview = self.run(fn, over=rel, **run_options)
        assert isinstance(preview, Preview)
        if preview.failures or preview.waiting:
            ref, message = preview.failures[0] if preview.failures else (None, f"{preview.waiting} unit(s) still waiting")
            raise LaceleafError("tool_error", f"the check run did not finish every reviewed unit ({ref}: {message}); nothing was compared")
        return reviews_mod.check(self, layer, preview, units)

    def _project_status(self, schema: str) -> Relation:
        cur, handle = self._cursor_with_handle(project=project_from_schema(schema))
        return _relation(cur.sql(refreshing.status_sql(self, schema=schema)), self, rev_handle=handle)

    # ---- File and splitter calls ------------------------------------

    def add_files(
        self, name: str, paths: FilePathsInput, root: str | Path | None = None, *, reprobe: bool = False,
        copy: bool = True,
    ) -> Relation:
        """Add local files to a collection. For a folder that changes or moves, use `sync_folder`.

        `paths` is a path, a glob (`"docs/*.pdf"`), a directory, a list of them, or `{logical_path: path}`.
        Logical paths are relative to `root=` (or the files' common folder); a name that collides with a file from
        another source is refused unless a mapping or `root=` settles it. A file whose bytes are unchanged is
        skipped. `copy=False` keeps originals where they are and links to them; moving or changing one raises
        `gone` when its bytes are read. `reprobe=True` reads file details again (after installing PyAV, say).
        """
        self.writable()
        with self._defer_warm_mat():
            return file_sources.bucket_add_files(self, name, paths, root=root, reprobe=reprobe, copy=copy)

    def sync_folder(
        self, name: str, directory: str | Path, *, prefix: str | None = None,
        suffixes: str | Sequence[str] | None = None, reprobe: bool = False, copy: bool = True,
    ) -> Relation:
        """Mirror a local directory into a file collection, adding, updating, and pruning removed files.

        Then rerun `read_pages`, which reads only new and changed pages:
        `b.sync_folder("files", folder); laceleaf_tools.read_pages(b, "files")`.
        Syncing changed, added, or removed files without re-running downstream tools leaves affected file/page and grouped
        layers marked `out_of_date` in `b.status()` (folder drift; see `refresh()` and `accept_changes(layer)`).
        A collection mirrors one folder and does not mix with `add_files()`; sync two folders into two collections.
        A file moved within the folder keeps its `unit_ref`. `prefix="city/2024"` stores files under that path.
        `suffixes` keeps only files with those extensions: "pdf", ".pdf", "PDF", "wav,mp3" or a list of them. Syncing the
        collection to a different folder later re-points the mirror to it; unchanged files are kept as they are.
        """
        self.writable()
        with self._defer_warm_mat(), offline_mod.offline_scope(self.offline, models_dir=self.models_dir):
            return file_sources.bucket_sync_folder(
                self, name, directory, prefix=prefix, suffixes=suffixes, reprobe=reprobe, copy=copy
            )

    def drop_files(self, name: str, logical_paths: str | Sequence[str]) -> AddSummary:
        """Remove files from a collection by logical path."""
        self.writable()
        summary = file_sources.bucket_drop_files(self, name, logical_paths)
        self._release_cached_handles(drop_warm_conn=True)
        return summary

    def format_views(self, collection: str = "files") -> dict[str, Relation]:
        """Save the views `pdfs`, `images`, `audio`, `video` and `text` over one collection."""
        return file_sources.bucket_format_views(self, collection)

    def file_path(self, ref_or_collection: str, file: str | None = None) -> Path:
        """Return the local read-only blob path for a file/page `unit_ref` or `(collection, logical_path)`.

        Raises `gone` for a `copy=False` file whose original moved or changed.
        """
        with offline_mod.offline_scope(self.offline):
            return file_sources.bucket_file_path(self, ref_or_collection, file)

    def render_page(self, ref: str | Citation, dpi: int = 150, *, page: int | None = None) -> Path:
        """Render one PDF page to a cached PNG and return its path.

            png = b.render_page(hit["unit_ref"], page=hit["page"])   # Path(".../cache/pages/....png")
            body = png.read_bytes()   # serve it at any URL, such as your own /api/page-image route
            # browser: viewer.src = <that URL>; viewer.highlights = hit["highlights"]   (<laceleaf-page-viewer>; help(laceleaf.ui))

        `ref` is a page unit_ref (`files:1p2.0`, a `page_text` row's `input_unit_ref`, or a search hit's
        `unit_ref` with `page=`) or a file unit_ref with `page=`. A `Citation` works too (its own page); for the page
        a citation's boxes are drawn on, use `cite.page_image()` and `cite.highlights()`. PNGs are cached under `<bucket>/cache/pages/`.
        """
        with offline_mod.offline_scope(self.offline):
            return file_sources.bucket_render_page(self, ref, dpi=dpi, page=page)

    def _snapshot_cache_root(self) -> Path | None:
        if self._snapshot is None or self._remote is not None:
            return None
        scratch = getattr(self.core, "scratch_dir", None)
        if scratch is not None:
            return scratch
        digest = hashlib.sha256(str(self.core.root).encode()).hexdigest()[:16]
        return Path(tempfile.gettempdir()) / f"laceleaf-snapshot-{digest}"

    @staticmethod
    def _validate_render_surface_args(
        unit_ref: str | Citation, dpi: int, page: int | None
    ) -> tuple[str, int | None]:
        ref_str, cit_page = file_sources._extract_render_ref(unit_ref)
        if type(dpi) is not int or not (1 <= dpi <= 600):
            raise LaceleafError("invalid_argument", f"dpi must be an integer between 1 and 600, not {dpi!r}")
        if page is not None and (type(page) is not int or page < 1):
            raise LaceleafError("invalid_argument", f"page must be a positive integer, not {page!r}")
        return ref_str, cit_page

    def render_surface(self, unit_ref: str | Citation, *, dpi: int = 150, page: int | None = None) -> Path:
        """Render a PDF page or EXIF-oriented standalone image surface to a cached file path.

            png = b.render_surface(cite_dict["surface"]["unit_ref"], page=cite_dict["surface"]["page"])
            # browser (<laceleaf-page-viewer id="viewer"></laceleaf-page-viewer>):
            #   viewer.show(cite_dict)      // or by hand, with a URL (ui.page_url(...) or /api/page-image?...), not the Path:
            #   viewer.src = url; viewer.highlights = cite_dict["highlights"]

        Takes `Citation.to_dict()["surface"]["unit_ref"]` (with its `page`) for a citation's page or image.
        To show the page with these boxes in a browser, use `<laceleaf-page-viewer>` (`help(laceleaf.ui)`).
        """
        ref_str, cit_page = self._validate_render_surface_args(unit_ref, dpi, page)
        with offline_mod.offline_scope(self.offline, models_dir=self.models_dir):
            row, ref_page = file_sources._unit_row(self, ref_str)
            if page is None and ref_page is None and cit_page is not None:
                page = cit_page
            if row is None or not row.get("blob"):
                raise file_sources._gone(ref_str)
            if row.get("error"):
                raise LaceleafError("invalid_argument", f"{ref_str!r} could not be rendered: {row['error']}")
            blob_name = str(row["blob"])
            snapshot_scratch = self._snapshot_cache_root()
            if row.get("kind") == "image" or Path(blob_name).suffix.lower() in IMAGE_SUFFIXES:
                if ref_page is not None or page is not None:
                    raise LaceleafError("invalid_argument", f"{ref_str!r} is an image file and does not take page=")
                blob = file_sources._blob_path(self, blob_name)
                return render_oriented_image_png(self.core.root, str(blob), cache=snapshot_scratch)
            return self._render_pdf_surface(ref_str, row, ref_page, dpi=dpi, page=page, scratch=snapshot_scratch)

    def _render_pdf_surface(
        self,
        unit_ref: str,
        row: Mapping[str, Any],
        ref_page: int | None,
        *,
        dpi: int,
        page: int | None,
        scratch: Path | None,
    ) -> Path:
        if row.get("page_count") is None:
            raise LaceleafError("invalid_argument", f"{unit_ref!r} is not a renderable PDF or image surface")
        file_sources.check_ref_page(unit_ref, ref_page, page)
        number = ref_page if ref_page is not None else page
        if number is None:
            raise LaceleafError("invalid_argument", f"page= is required when rendering file ref {unit_ref!r}")
        if not (1 <= number <= int(row["page_count"])):
            raise LaceleafError("invalid_argument", f"{unit_ref!r} has no page {number}")
        blob = file_sources._blob_path(self, str(row["blob"]))
        return render_pdf_page_png(
            self.core.root, str(blob), number, dpi, sha=row.get("sha256"), cache=scratch
        )

    def _ensure_peaks_cache(self, unit_ref: str | Citation) -> tuple[Path, _peaks.PeaksHeader]:
        ref_str, _ = file_sources._extract_render_ref(unit_ref)
        with offline_mod.offline_scope(self.offline, models_dir=self.models_dir):
            row, _ = file_sources._unit_row(self, ref_str)
            if row is None or not row.get("blob"):
                raise file_sources._gone(ref_str)
            blob = file_sources._blob_path(self, str(row["blob"]))
            raw_dur = row.get("duration")
            fallback_dur = float(raw_dur) if isinstance(raw_dur, (int, float)) and raw_dur > 0 else None
            return _peaks.ensure_peaks_cache(
                self.core.root,
                blob,
                sha=row.get("sha256"),
                cache=self._snapshot_cache_root(),
                label=ref_str,
                fallback_duration=fallback_dur,
            )

    def render_peaks(
        self,
        unit_ref: str | Citation,
        *,
        bins: int | None = None,
        per_second: float = _peaks.DEFAULT_PEAKS_PER_SECOND,
    ) -> dict[str, Any]:
        """Compute and return waveform peaks (`{"duration", "bins", "peaks"}`), cached under `<bucket>/cache/peaks/`.

            peaks = b.render_peaks(row["unit_ref"])
            # browser: fetch(ui.peaks_url(row["unit_ref"]))
        """
        ref_str, _ = file_sources._extract_render_ref(unit_ref)
        bins, per_second = _peaks.validate_peak_options(bins, per_second)
        dest, header = self._ensure_peaks_cache(ref_str)
        target_bins = _peaks.resolve_target_bins(header.duration, bins=bins, per_second=per_second)
        payload = _peaks.read_peaks_from_cache(dest, header, target_bins)
        if payload is None:
            dest, header = self._ensure_peaks_cache(ref_str)
            target_bins = _peaks.resolve_target_bins(header.duration, bins=bins, per_second=per_second)
            payload = _peaks.read_peaks_from_cache(dest, header, target_bins)
        if payload is None:
            raise LaceleafError("unreadable_media", f"{ref_str!r}: could not read cached waveform peaks")
        return payload

    def pages(self, name: str | Relation) -> Relation:
        """Expand PDF files in a collection or relation into one row per page: `unit_ref, file, page, page_count`.

        These rows have no text. For page text, `laceleaf_tools.read_pages(b, "files")` fills `b["page_text"]`.
        """
        return splitters.pages(self, name)

    def clips(self, name: str | Relation, seconds: float | None = None, *, files: str | None = None) -> Relation:
        """Clip audio/video files into `[t0, t1)` time ranges (seconds) that tools run over and cite.

        Pass `seconds=` to split files in a collection or relation into clips of that length, or a table or layer
        with `t0, t1` columns and a `file` (or file `input_unit_ref`) so each row defines its clip and keeps its
        columns; `files=` picks the collection. `clip.cite(...)` cites the time range on the file.
        """
        return splitters.clips(self, name, seconds=seconds, files=files)

    def frames(self, name: str | Relation, *, every: float | None = None, fps: float | None = None) -> Relation:
        """Sample video files every `every` seconds or at `fps`; run `laceleaf_tools.video_frames` over the samples."""
        return splitters.frames(self, name, every=every, fps=fps)

    def chunks(self, name: str | Relation, *, chars: int = 1000, overlap: int = 0, field: str = "text",
               where: str | None = None) -> Relation:
        """Split the text in `field` into code-point windows of `chars` characters with span provenance.

        `name` is a stored table, layer, file collection (its text files) or recipe, or that whole `Relation`;
        filter with `where="id IN (SELECT id FROM picks)"`. PDF pages have no stored text: chunk `"page_text"`.
        `rel.run(laceleaf.text_chunks, into="chunks")` stores each chunk with `char_start`, `char_end` and `cite`.
        """
        return splitters.chunks(self, name, chars=chars, overlap=overlap, field=field, where=where)

    def parts(self, name: str | Relation, kind: str) -> Relation:
        """Expand a collection or relation using a registered plugin unit adapter."""
        return splitters.units(self, name, kind)

    def regions(
        self,
        source: str | Relation,
        *,
        box: Any = None,
        files: str | None = None,
    ) -> Relation:
        """Build a Regions relation over cropped bounding boxes on PDF pages or images.

        Pass a fixed `box=(x0, y0, x1, y1)` (fractions, top-left origin) over files or `b.pages(...)`, or a table or
        layer with `x0, y0, x1, y1` or a `box`/`bbox` column so each row defines its region. `region.image()`,
        `region.text()` and `region.cite(...)` work in crop coordinates and cite back onto the page.
        """
        return splitters.regions(self, source, box=box, files=files)

    # ---- Search, remote and attach calls -----------------------------------

    def search(
        self, relation: str | Relation | Sequence[str | Relation], query: str, *, column: str | None = None,
        columns: str | Sequence[str] | None = None, limit: int | None = None, stemmer: str = "porter",
        stopwords: str = "english", strip_accents: bool = True, lower: bool = True, conjunctive: bool = True,
        fields: str | Sequence[str] | None = None, score_column: str = "score", snippets: bool = False,
        snippet_chars: int = 200, highlights: bool = False, surface: bool = False,
        where: str | None = None, params: Sequence[Any] | Mapping[str, Any] | None = None,
        files: str | Sequence[str] | Relation | None = None,
    ) -> Relation:
        """Run BM25 full-text search across one or more relations in this bucket.

        For one relation, `b["page_text"].search(query, snippets=True, highlights=True)` is the usual call; it
        also returns page boxes for every match. `stemmer` and `stopwords` apply only to the language they name
        (English by default); unspaced scripts such as Chinese, Japanese and Thai match without any settings.
        Every bare word must match; write `a OR b` to match either, or pass `conjunctive=False` to OR them all.
        For several relations, `b.search(["page_text", "notes"], query, snippets=True, highlights=True)` returns
        `found_in` (the relation of the hit), `unit_ref`, `file`, `page`, `t0`, `t1`, `text`, `cite`, `score`, then
        the snippet and highlight columns; `file`, `page`, `t0` and `t1` are NULL for a relation that has none.
        `highlights=True` boxes are `{x0, y0, x1, y1, page}` fractions, origin top-left. `surface=True` adds a
        top-level nullable `surface` struct (`{"unit_ref", "page"}`). `where=` (with optional `params=`) and
        `files=` pre-filter hits before `limit` while reusing the persisted index.
        To show the page with these boxes in a browser, use <laceleaf-page-viewer> (help(laceleaf.ui)).
        """
        with offline_mod.offline_scope(self.offline, models_dir=self.models_dir):
            if isinstance(relation, Sequence) and not isinstance(relation, (str, duckdb.DuckDBPyRelation)):
                return fts.search_relations(
                    self, relation, query, column=column, columns=columns, limit=limit, stemmer=stemmer,
                    stopwords=stopwords, strip_accents=strip_accents, lower=lower, conjunctive=conjunctive,
                    fields=fields, score_column=score_column, snippets=snippets, snippet_chars=snippet_chars,
                    highlights=highlights, surface=surface, where=where, params=params, files=files,
                )
            return fts.search_relation(
                self, relation, query, column=column, columns=columns, limit=limit, stemmer=stemmer,
                stopwords=stopwords, strip_accents=strip_accents, lower=lower, conjunctive=conjunctive,
                fields=fields, score_column=score_column, snippets=snippets, snippet_chars=snippet_chars,
                highlights=highlights, surface=surface, where=where, params=params, files=files,
            )

    def publish(self, url: str, *, endpoint_url: str | None = None, retain: bool = False) -> dict[str, Any]:
        """Publish an immutable edition of this bucket to `s3://bucket/prefix` or `file:///shared/desk`.

        Uploads only files not already at the prefix, then the manifest, then a `latest` pointer; a publish that
        stops partway leaves readers on the previous edition. Returns `{"revision", "edition", "sent", "skipped",
        "bytes", "seconds"}`. Readers open it with `laceleaf.open(url)` (read-only) or `laceleaf.open(url, edition=...)`.
        `retain=True` also copies the files that attached citations point into. `s3://` needs the `s3` extra and
        reads AWS credentials from the environment; `AWS_ENDPOINT_URL_S3` or `endpoint_url=` selects another store.
        """
        with offline_mod.offline_scope(self.offline):
            return remote.publish(self, url, endpoint_url, retain)

    def attach(self, alias: str, url: str, *, endpoint_url: str | None = None) -> dict[str, Any]:
        """Attach a published bucket's current edition as read-only views `<alias>.<name>`.

        The edition is pinned until you attach the same alias again. `reference={"docs.vendors": "vendor"}` reads
        it per unit; moving the pin reruns only units whose rows changed. Raises `unreachable` when the upstream
        cannot be read (the pin stays) and `name_collision` when the alias names a relation or project.
        """
        self.writable()
        with offline_mod.offline_scope(self.offline):
            return attach.attach(self, alias, url, endpoint_url)

    def origin(self, ref: str | Citation | list[str] | list[Citation]) -> dict[str, Any]:
        """Return `{"cite", "from"}`: the URL the cited file's bytes came from, or None when no copy is reachable."""
        with offline_mod.offline_scope(self.offline):
            return attach.evidence(self, citations.one_ref(ref, "origin"))
