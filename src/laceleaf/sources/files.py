"""File collections: content-addressed blobs, a raw `files` relation, and a private probe layer.

A collection `c` is three relations plus the public projection:

- `_files__c` (policy `files`): one row per logical path with `file`, `sha256`, `blob`, `scope` and the
  path's first arrival time `added_at`. A collection is either manual (`add_files`, recording default `root`
  and per-file source paths) or synced to a single folder (`sync_folder`, recording `sync_root` and
  `sync_prefix`).
- `_probe_in__c` (view): the distinct `(sha256, lower_suffix)` keys of `_files__c`, exposed as `unit_ref`,
  so the probe layer is driven by bytes plus filename extension rather than by full paths.
- `_probe__c` (derived): one current row per `sha256:lower_suffix` (`input_unit_ref`) holding the media
  details, the `probe_version` and the `decoder_capability` that computed them.
- `c` (view): `_files__c` joined to its probe row, with the public `files` columns in their documented order.

A probe row whose version or decoder capability differs from the running process is stale. Adding or syncing
a file again recomputes its stale probe row, and `refresh_probes` recomputes every stale row of a collection;
neither touches the file's unit_ref.
"""
from __future__ import annotations

import contextlib
import datetime
import fcntl
import glob
import hashlib
import logging
import math
import mimetypes
import os
import re
import stat
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.engine import Core, check_drop, duckdb_ref, parse_relation_name, pin_inputs, public_kind
from ..errors import LaceleafError
from ..media import blobs
from ..media.blobs import render_pdf_page_png
from ..media.formats import MediaProbe, _import_av_or_none, inspect_file
from ..pdfs.words import extract_page_embedded_words
from ..schema import check_name, lit, q
from ..storage.catalog import RelationDescriptor, Revision, Transaction
from ..storage.graph import WriteSummary
from ..storage.handles import _relation
from ..storage.refs import FILE_SUFFIX_SQL, page_ref, parse_chunk, parse_file_unit, parse_region
from ..storage.shards import object_path
from ..units import Citation

if TYPE_CHECKING:
    import duckdb

    from ..bucket import Bucket
    from ..relation import Relation

PROBE_VERSION = 2
SYNC_ATTEMPTS = 3
FilePathsInput = str | Path | Sequence[str | Path] | Mapping[str, str | Path]
FilePaths = FilePathsInput


@dataclass
class AddSummary:
    added: int = 0
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    notices: list[str] = field(default_factory=list)
    assigned_ids: range | None = None   # the numbers add_table(sequence=) gave the incoming rows

    def __str__(self) -> str:
        return f"{self.added} added, {self.changed} changed, {self.unchanged} unchanged, {self.removed} removed"


FilesSummary = AddSummary


def _named_kind(name: str) -> str | None:
    """Kind suggested by filename extension, used for mismatch notices."""
    guess, _ = mimetypes.guess_type(name, strict=False)
    if guess is None:
        return None
    if guess == "application/pdf":
        return "pdf"
    major = guess.partition("/")[0]
    return major if major in ("image", "audio", "video", "text") else None


def _logical(key: object) -> str:
    """A logical path as given in a dict: relative, forward slashes, no `.` or `..`. Repeated slashes are one."""
    if (
        not isinstance(key, str)
        or not key
        or key.startswith("/")
        or key.endswith("/")
        or "\\" in key
        or any(part in (".", "..") for part in key.split("/"))
    ):
        raise LaceleafError(
            "invalid_argument",
            f"{key!r} is not a logical path: a non-empty relative path with forward slashes, "
            f"no leading or trailing slash, no '.' or '..' and no backslash",
        )
    return "/".join(part for part in key.split("/") if part)


def _inside(path: Path, root: str) -> str | None:
    """`path` relative to `root` with forward slashes, or None if it is not inside it."""
    rel = Path(os.path.relpath(path, root)).as_posix()
    return None if rel in (".", "..") or rel.startswith("../") or os.path.isabs(rel) else rel


def _known_logical(path: str, have: Mapping[str, str]) -> str | None:
    """The stored name `path` means as a logical path, or None."""
    try:
        logical = _logical(path)
    except LaceleafError:
        return None
    return logical if logical in have else None


def _scan_directory(directory: Path, *, exclude: Path | None = None) -> list[tuple[str, Path]]:
    """Walk `directory` recursively and return sorted `(relative_posix, path)` pairs.

    Fails closed on any unreadable directory, unreadable file/symlink (`EACCES`), or broken symlink (`ENOENT`),
    and prunes `exclude` (e.g. a bucket store nested inside the watched folder).
    """
    resolved_dir = directory.resolve()
    excluded = exclude.resolve() if exclude is not None else None
    if excluded is not None and (resolved_dir == excluded or resolved_dir.is_relative_to(excluded)):
        raise LaceleafError(
            "invalid_argument",
            f"cannot ingest directory {directory}: it overlaps the bucket store at {excluded}",
        )

    def _on_error(exc: OSError) -> None:
        raise exc

    found: list[tuple[str, Path]] = []
    try:
        os.listdir(resolved_dir)
        for dirpath, dirnames, filenames in os.walk(resolved_dir, onerror=_on_error):
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                sub = Path(dirpath) / dname
                if excluded is not None and sub.resolve().is_relative_to(excluded):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                st = os.stat(full)
                if not stat.S_ISREG(st.st_mode):
                    continue
                resolved_file = full.resolve()
                if excluded is not None and resolved_file.is_relative_to(excluded):
                    continue
                rel = Path(os.path.relpath(full, resolved_dir)).as_posix()
                found.append((rel, full))
    except OSError as e:
        raise LaceleafError("invalid_argument", f"could not read directory {directory}: {e}") from None
    return sorted(found, key=lambda item: item[0])


def _expand_single_path(
    path: str | Path,
    *,
    exclude: Path | None,
) -> tuple[list[Path], tuple[str, list[str]] | None]:
    """Expand a single str/Path (glob, directory, or file) to candidate source paths."""
    if glob.has_magic(str(path)) and not Path(path).is_file():
        pattern = str(path)
        matched = sorted(Path(p) for p in glob.glob(pattern, recursive=True) if Path(p).is_file())
        if not matched:
            raise LaceleafError("invalid_argument", f"no files matched pattern {pattern!r}")
        return matched, None
    single = Path(path)
    try:
        st = single.stat()
    except OSError as e:
        raise LaceleafError("invalid_argument", f"not a readable file or directory: {single} ({e})") from None
    if single.is_dir():
        scanned = _scan_directory(single, exclude=exclude)
        return [p for _, p in scanned], (str(single.resolve()), [rel for rel, _ in scanned])
    if single.is_file():
        return [single], None
    raise LaceleafError("invalid_argument", f"not a file or directory: {single} (mode {oct(st.st_mode)})")


def _validate_root(root: str | Path | None, *, named: bool) -> str | None:
    if root is None:
        return None
    if named:
        raise LaceleafError("invalid_argument", "root= cannot be given with a dict: its keys are the logical paths")
    if not isinstance(root, (str, Path)) or not Path(root).is_dir():
        raise LaceleafError("invalid_argument", f"root={root!r} is not a directory")
    return str(Path(root).resolve())


def _validate_logical_keys(paths: Mapping[object, Any]) -> list[str]:
    logical = [_logical(key) for key in paths]
    if len(set(logical)) < len(logical):
        raise LaceleafError("invalid_argument", "two keys name the same logical path")
    return logical


def _validate_file_inputs(
    paths: FilePathsInput,
    root: str | Path | None,
    *,
    exclude: Path | None = None,
) -> tuple[bool, list[Path], str | None, list[str] | None]:
    named = isinstance(paths, dict)
    raw_sources: object
    if isinstance(paths, (str, Path)):
        expanded, dir_info = _expand_single_path(paths, exclude=exclude)
        if dir_info is not None and root is None:
            # Preserve relative logical paths from directory walk even across external file symlinks.
            dir_root, dir_logical = dir_info
            return True, expanded, dir_root, dir_logical
        raw_sources = expanded
    elif isinstance(paths, dict):
        raw_sources = list(paths.values())
    else:
        raw_sources = paths
    if (
        not isinstance(raw_sources, Sequence)
        or isinstance(raw_sources, (str, bytes, bytearray))
        or not all(isinstance(p, (str, Path)) for p in raw_sources)
    ):
        raise LaceleafError(
            "invalid_argument",
            "paths must be a directory, a file, a sequence of str or Path, or a dict of logical path to str or Path",
        )
    resolved_root = _validate_root(root, named=named)
    sources = [Path(p).resolve() for p in raw_sources]
    missing = [str(p) for p in sources if not p.is_file()]
    if missing:
        raise LaceleafError("invalid_argument", f"not a file: {', '.join(missing[:5])}")
    logical = _validate_logical_keys(paths) if isinstance(paths, dict) else None
    return named, sources, resolved_root, logical


def _common_parent(sources: Sequence[Path]) -> str | None:
    if not sources:
        return None
    try:
        return os.path.commonpath([str(p.parent) for p in sources])
    except ValueError:
        return None


def _unambiguous_recorded_logical(path: Path, known_by_source: Mapping[str, set[str]]) -> str | None:
    matches: set[str] = set()
    for candidate in _path_candidates(path):
        matches.update(known_by_source.get(candidate, ()))
    return next(iter(matches)) if len(matches) == 1 else None


def _infer_logical_paths(
    sources: Sequence[Path],
    default_root: str | None,
    known_by_source: Mapping[str, set[str]] | None = None,
) -> tuple[list[str], str | None]:
    reused: list[str | None] = [
        _unambiguous_recorded_logical(p, known_by_source) if known_by_source else None
        for p in sources
    ]
    if default_root is None:
        unresolved = [p for p, lp in zip(sources, reused, strict=True) if lp is None]
        if not unresolved:
            return [lp for lp in reused if lp is not None], None
        inferred_root = _common_parent(unresolved)
        logical: list[str] = []
        for p, lp in zip(sources, reused, strict=True):
            if lp is not None:
                logical.append(lp)
            elif inferred_root is not None:
                rel = _inside(p, inferred_root)
                assert rel is not None
                logical.append(rel)
            else:
                logical.append(p.name)
        return logical, inferred_root
    inside_rels = [
        None if lp is not None else _inside(p, default_root)
        for p, lp in zip(sources, reused, strict=True)
    ]
    outside_paths = [
        p
        for p, lp, rel in zip(sources, reused, inside_rels, strict=True)
        if lp is None and rel is None
    ]
    fallback_root = _common_parent(outside_paths) if outside_paths else None
    logical = []
    for p, lp, rel in zip(sources, reused, inside_rels, strict=True):
        if lp is not None:
            logical.append(lp)
        elif rel is not None:
            logical.append(rel)
        elif fallback_root is not None:
            fb_rel = _inside(p, fallback_root)
            assert fb_rel is not None
            logical.append(fb_rel)
        else:
            logical.append(p.name)
    return logical, None


def _resolve_logical_pairs(
    name: str,
    entry: Mapping[str, Any] | None,
    named: bool,
    sources: list[Path],
    root: str | None,
    logical: list[str] | None,
    known_by_source: Mapping[str, set[str]] | None = None,
) -> tuple[list[tuple[str, Path]], str | None, bool]:
    default_root: str | None = entry.get("root") if entry else None
    if not named:
        if root is not None:
            resolved = [_inside(p, root) for p in sources]
            outside = [str(p) for p, rel in zip(sources, resolved, strict=True) if rel is None]
            if outside:
                raise LaceleafError(
                    "invalid_argument",
                    f"not inside {root}, the root= given: {', '.join(outside[:5])}. Nothing was added.",
                )
            logical = [rel for rel in resolved if rel is not None]
        else:
            logical, root = _infer_logical_paths(sources, default_root, known_by_source)
        if len(set(logical)) < len(logical):
            raise LaceleafError("invalid_argument", "two of the paths name the same logical path. Nothing was added.")
    assert logical is not None
    established = default_root is None and root is not None
    return list(zip(logical, sources, strict=True)), root, established


def _check_copy(copy: object) -> None:
    if not isinstance(copy, bool):
        raise LaceleafError("invalid_argument", "copy must be True or False")


def _check_reprobe(reprobe: object) -> None:
    if not isinstance(reprobe, bool):
        raise LaceleafError("invalid_argument", f"reprobe must be True or False, not {reprobe!r}")


def _normalize_scope_arg(prefix: object) -> str:
    if prefix is None:
        return ""
    if not isinstance(prefix, str):
        raise LaceleafError("invalid_argument", f"prefix must be a str, not {type(prefix).__name__}")
    return _logical(prefix) if prefix else ""

_PROBE_TYPES: dict[str, str] = {
    "input_unit_ref": "VARCHAR",
    "probe_version": "BIGINT",
    "decoder_capability": "VARCHAR",
    "bytes": "BIGINT",
    "kind": "VARCHAR",
    "mime": "VARCHAR",
    "page_count": "BIGINT",
    "duration": "DOUBLE",
    "width": "BIGINT",
    "height": "BIGINT",
    "has_audio": "BOOLEAN",
    "has_video": "BOOLEAN",
    "error": "VARCHAR",
    "code": "VARCHAR",
}
_PROBE_FIELDS = ("kind", "mime", "page_count", "duration", "width", "height", "has_audio", "has_video", "error")
_PYAV_HINT = (
    "could not be read as {kind} without PyAV. Install it with python -m pip install av, "
    "then add the file again to refresh its media details."
)
_FILE_META_SCHEMA: tuple[tuple[str, str], ...] = (
    ("path", "VARCHAR"),
    ("manual_source", "VARCHAR"),
    ("stat_size", "BIGINT"),
    ("stat_mtime_ns", "VARCHAR"),
    ("stat_ino", "VARCHAR"),
)
_FILE_META_TYPES: dict[str, str] = dict(_FILE_META_SCHEMA)
_FORMAT_VIEWS = {"pdfs": "pdf", "images": "image", "audio": "audio", "video": "video", "text": "text"}


def files_relation(collection: str) -> str:
    return f"_files__{collection}"


def file_meta_relation(collection: str) -> str:
    return f"_file_meta__{collection}"


def probe_relation(collection: str) -> str:
    return f"_probe__{collection}"


def _probe_input(collection: str) -> str:
    return f"_probe_in__{collection}"


_SUFFIX_SQL = "lower(regexp_extract(split_part(file, '/', -1), '(?s)^.+(\\.[^.]+)$', 1))"


def _probe_key(sha: str, logical: str) -> str:
    return f"{sha}:{Path(logical).suffix.lower()}"


def _projection_sql(collection: str) -> str:
    return (
        "SELECT f.unit_ref, f.file, p.page_count, p.duration, f.sha256, p.bytes, f.blob, "
        "CAST(f.added_at AS TIMESTAMPTZ) AS added_at, p.error, p.kind, p.mime, p.width, p.height, "
        "p.has_audio, p.has_video, f.scope, p.code "
        f"FROM {q(files_relation(collection))} AS f "
        f"LEFT JOIN {q(probe_relation(collection))} AS p "
        f"ON p.input_unit_ref = f.sha256 || ':' || {FILE_SUFFIX_SQL}"
    )


def decoder_capability() -> str:
    """What this process can decode: `pyav:absent`, or `pyav:<version>`."""
    av = _import_av_or_none()
    return "pyav:absent" if av is None else f"pyav:{av.__version__}"


@dataclass
class RefreshSummary:
    refreshed: int = 0
    stale: int = 0
    notices: list[str] = field(default_factory=list)


@dataclass
class _State:
    """One revision's view of a collection: rows, probe rows, per-file metadata, and descriptor meta."""

    rows: dict[str, dict[str, Any]]
    probes: dict[str, dict[str, Any]]
    meta: dict[str, Any]
    desc: RelationDescriptor
    stat_cache: dict[str, list[int]] = field(default_factory=dict)
    manual_sources: dict[str, str] = field(default_factory=dict)
    file_meta_desc: RelationDescriptor | None = None

    @property
    def sync_root(self) -> str | None:
        val = self.meta.get("sync_root")
        return val if isinstance(val, str) and val else None

    @property
    def sync_prefix(self) -> str:
        val = self.meta.get("sync_prefix")
        return val if isinstance(val, str) else ""

    def current(self, key: str, capability: str) -> bool:
        p = self.probes.get(key)
        return p is not None and p["probe_version"] == PROBE_VERSION and p["decoder_capability"] == capability


def _unpack_file_meta(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, list[int]], dict[str, str]]:
    stat_cache: dict[str, list[int]] = {}
    manual_sources: dict[str, str] = {}
    for r in rows:
        lp = r.get("path")
        if not isinstance(lp, str) or not lp:
            continue
        ms = r.get("manual_source")
        if isinstance(ms, str) and ms:
            manual_sources[lp] = ms
        size, mtime_ns, ino = r.get("stat_size"), r.get("stat_mtime_ns"), r.get("stat_ino")
        if size is not None and mtime_ns is not None and ino is not None:
            stat_cache[lp] = [int(size), int(mtime_ns), int(ino)]
    return stat_cache, manual_sources


def _file_meta_delta(
    existing_stat_cache: Mapping[str, list[int]],
    existing_manual_sources: Mapping[str, str],
    next_stat_cache: Mapping[str, list[int]],
    next_manual_sources: Mapping[str, str],
) -> tuple[list[dict[str, Any]], list[str]]:
    upserts: list[dict[str, Any]] = []
    deletes: list[str] = []
    all_paths = sorted(
        existing_stat_cache.keys()
        | existing_manual_sources.keys()
        | next_stat_cache.keys()
        | next_manual_sources.keys()
    )
    for lp in all_paths:
        old_sc = existing_stat_cache.get(lp)
        new_sc = next_stat_cache.get(lp)
        old_ms = existing_manual_sources.get(lp)
        new_ms = next_manual_sources.get(lp)
        if old_sc == new_sc and old_ms == new_ms:
            continue
        if new_sc is None and new_ms is None:
            deletes.append(lp)
        else:
            upserts.append({
                "path": lp,
                "manual_source": new_ms,
                "stat_size": new_sc[0] if new_sc is not None else None,
                "stat_mtime_ns": str(new_sc[1]) if new_sc is not None else None,
                "stat_ino": str(new_sc[2]) if new_sc is not None else None,
            })
    return upserts, deletes


def _write_file_meta(
    core: Core,
    tx: Transaction,
    collection: str,
    upserts: Sequence[Mapping[str, Any]],
    deletes: Sequence[str],
) -> None:
    if not upserts and not deletes:
        return
    meta_rel = file_meta_relation(collection)
    existing = tx.relations.get(meta_rel)
    if not upserts:
        if existing is not None:
            core.delete_rows(meta_rel, keys=deletes, _transaction=tx)
        return
    core.write_keyed(
        meta_rel,
        upserts,
        keys=("path",),
        extra_schema=_FILE_META_TYPES,
        delete_keys=deletes or None,
        meta_extra={"internal": True, "file_meta_for": collection},
        _transaction=tx,
        _bump_rev=False,
    )


class _WriteConflict(Exception):
    def __init__(self, conflicts: tuple[str, ...]) -> None:
        super().__init__()
        self.conflicts = conflicts


def _probe(path: Path, name: str) -> MediaProbe:
    probe = inspect_file(path, name)
    if probe.error is not None and "without PyAV" in probe.error:
        probe = replace(probe, error=_PYAV_HINT.format(kind=probe.kind))
    return probe


def _probe_row(key: str, size: int, probe: MediaProbe, capability: str) -> dict[str, Any]:
    return {
        "input_unit_ref": key,
        "probe_version": PROBE_VERSION,
        "decoder_capability": capability,
        "bytes": size,
        "code": ("empty_file" if size == 0 else "corrupt_file") if probe.error else None,
        **{f: getattr(probe, f) for f in _PROBE_FIELDS},
    }


def _finalize_staged_blob(core: Core, staged: Path, logical: str, sha: str, dirty_dirs: set[Path]) -> tuple[str, int, MediaProbe]:
    """Probe already-staged bytes for `sha` and place them under `<root>/blobs/`."""
    blobs_dir = core.root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    try:
        probe = _probe(staged, logical)
        size = staged.stat().st_size
        dest = object_path(blobs_dir, sha + probe.suffix(logical))
        blob = dest.relative_to(blobs_dir).as_posix()
        if blobs.reusable_blob(dest, staged):
            blobs.share_link(staged, dest)
            staged.unlink(missing_ok=True)
            with dest.open("rb") as fh:
                os.fsync(fh.fileno())
        else:
            with staged.open("rb") as fh:
                os.fsync(fh.fileno())
            dest.parent.mkdir(parents=True, exist_ok=True)
            blobs.record_link_stat(staged, dest)
            os.replace(staged, dest)
        dirty_dirs.add(dest.parent)
        return blob, size, probe
    finally:
        staged.unlink(missing_ok=True)


_RAW_SCHEMA: tuple[tuple[str, str], ...] = (
    ("file", "VARCHAR"), ("sha256", "VARCHAR"), ("blob", "VARCHAR"), ("scope", "VARCHAR"), ("added_at", "VARCHAR"),
)
_RAW_COLUMNS = tuple(c for c, _ in _RAW_SCHEMA)


def _input_sql(collection: str) -> str:
    return f"SELECT DISTINCT sha256 || ':' || {_SUFFIX_SQL} AS unit_ref FROM {q(files_relation(collection))}"


def _check_names(relations: Mapping[str, RelationDescriptor], collection: str) -> bool:
    """True if the collection exists with all its relations intact; False if none of its names is taken."""
    expected = {
        collection: ("view", _projection_sql(collection)),
        files_relation(collection): ("files", None),
        _probe_input(collection): ("view", _input_sql(collection)),
        probe_relation(collection): ("derived", None),
    }
    meta_rel = file_meta_relation(collection)
    by_lower = {n.lower(): n for n in relations}
    if files_relation(collection) not in relations:
        taken = [by_lower[n.lower()] for n in (*expected, meta_rel) if n.lower() in by_lower]
        if taken:
            raise LaceleafError(
                "name_collision",
                f"cannot create file collection {collection!r}: {', '.join(map(repr, taken))} already exist",
            )
        return False
    for name, (policy, sql) in expected.items():
        desc = relations.get(name)
        if desc is None or desc.policy != policy or (sql is not None and desc.meta.get("sql") != sql):
            raise LaceleafError("name_collision", f"{name!r} is not part of file collection {collection!r}")
    existing_meta_name = by_lower.get(meta_rel.lower())
    if existing_meta_name is not None:
        meta_desc = relations[existing_meta_name]
        if (
            existing_meta_name != meta_rel
            or meta_desc.policy != "keyed"
            or meta_desc.keys != ("path",)
            or meta_desc.meta.get("file_meta_for") != collection
        ):
            raise LaceleafError("name_collision", f"{existing_meta_name!r} is not part of file collection {collection!r}")
    return True


def _reserved_descriptor(collection: str, *, manual: bool = False) -> RelationDescriptor:
    return RelationDescriptor(
        name=files_relation(collection),
        schema=_RAW_SCHEMA + ((("source_path", "VARCHAR"),) if manual else ()),
        policy="files",
        parts=(),
        keys=("file",),
        meta={"internal": True},
    )


def _reserve(core: Core, collection: str, *, manual: bool = False) -> None:
    """Check all four names and create any missing collection in one catalog transaction."""
    with core.catalog.read() as rev:
        if _check_names(rev.relations, collection):
            return
    with core.catalog.write() as tx:
        if _check_names(tx.relations, collection):
            return
        tx.set_relation(_reserved_descriptor(collection, manual=manual))
        core.save_view(_probe_input(collection), _input_sql(collection), _transaction=tx, meta_extra={"internal": True})
        pin = pin_inputs(tx, sources=[_probe_input(collection)])
        core.publish_derived(
            probe_relation(collection),
            [],
            pin=pin,
            completed_source_refs=[],
            extra_schema=_PROBE_TYPES,
            _transaction=tx,
            meta_extra={"internal": True},
        )
        core.save_view(collection, _projection_sql(collection), _transaction=tx, meta_extra={"public_kind": "collection"})


def drop_collection(core: Core, collection: str) -> None:
    """Drop a file collection and its internal companion descriptors atomically."""
    with core.catalog.write() as tx:
        desc = tx.relations.get(collection)
        if desc is not None and desc.meta.get("made_for"):
            owner = desc.meta["made_for"]
            raise LaceleafError(
                "invalid_argument",
                f"cannot drop made document collection {collection!r} directly; drop {owner!r} instead",
            )
        check_drop(tx.relations, collection)
        for name in (
            collection,
            probe_relation(collection),
            _probe_input(collection),
            file_meta_relation(collection),
            files_relation(collection),
        ):
            if name in tx.relations:
                tx.drop_relation(name)


def _fetch_rows(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    cur = con.execute(sql) if params is None else con.execute(sql, params)
    cols = [d[0] for d in (cur.description or ())]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def _query_scoped_rows(
    core: Core,
    rev: Revision,
    sql: str,
    targets: Sequence[str] | None,
    *,
    params: Sequence[Any] | None = None,
    project: str | None = None,
) -> list[dict[str, Any]]:
    with core._read_cursor(rev, project=project, targets=targets) as con:
        return _fetch_rows(con, sql, params)


def _state(core: Core, collection: str) -> _State | None:
    """The collection at the handle's revision: the head, or the snapshot a snapshot handle is pinned to."""
    with core._read_rev() as rev:
        if not _check_names(rev.relations, collection):
            return None
        files_rel = files_relation(collection)
        probe_rel = probe_relation(collection)
        meta_rel = file_meta_relation(collection)
        desc = rev.relations[files_rel]
        file_meta_desc = rev.relations.get(meta_rel)
        cols = ", ".join(("unit_ref", *_RAW_COLUMNS))
        targets = [files_rel, probe_rel]
        if file_meta_desc is not None:
            targets.append(meta_rel)
        with core._read_cursor(rev, targets=targets) as con:
            rows = _fetch_rows(con, f"SELECT {cols} FROM {q(files_rel)}")
            probes = _fetch_rows(con, f"SELECT * FROM {q(probe_rel)}")
            meta_rows = (
                _fetch_rows(con, f"SELECT path, manual_source, stat_size, stat_mtime_ns, stat_ino FROM {q(meta_rel)}")
                if file_meta_desc is not None
                else []
            )
    stat_cache, manual_sources = _unpack_file_meta(meta_rows)
    return _State(
        {r["file"]: r for r in rows},
        {p["input_unit_ref"]: p for p in probes},
        dict(desc.meta),
        desc,
        stat_cache=stat_cache,
        manual_sources=manual_sources,
        file_meta_desc=file_meta_desc,
    )


def _require(core: Core, collection: str) -> _State:
    if not isinstance(collection, str) or not collection:
        raise LaceleafError("invalid_argument", "collection must be a non-empty string")
    state = _state(core, collection)
    if state is None:
        raise LaceleafError("unknown_name", f"there is no file collection named {collection!r} in this bucket")
    return state


def _stat_sig(path: Path) -> list[int]:
    try:
        st = os.stat(path)
    except OSError as exc:
        raise LaceleafError("invalid_argument", f"could not read {path}: {exc.strerror or exc}. Nothing was added.") from None
    return [st.st_size, st.st_mtime_ns, st.st_ino]


def _hash_and_copy(
    path: Path, old: Mapping[str, Any] | None, old_bytes: int | None, size: int, blobs_dir: Path,
    alloc_stage: Callable[[], Path],
) -> tuple[str, Path | None]:
    """Hash `path` while staging a copy of it; no staged copy when its bytes match `old`."""
    if old is None or (old_bytes is not None and size != old_bytes):
        staged = alloc_stage()
        try:
            sha = blobs.copy_and_hash(path, staged)
        except OSError:
            staged.unlink(missing_ok=True)
            raise
        if old is not None and sha == old["sha256"]:
            staged.unlink(missing_ok=True)
            return sha, None
        return sha, staged
    old_blob = (blobs_dir / old["blob"]) if old.get("blob") else None
    changed = blobs.stage_if_changed(path, alloc_stage, old["sha256"], old_blob=old_blob)
    return changed if changed is not None else (old["sha256"], None)


def _hash_and_link(
    path: Path, old: Mapping[str, Any] | None, alloc_stage: Callable[[], Path]
) -> tuple[str, Path | None]:
    """Hash `path` in place and stage a link to it, for `copy=False`; no link when its bytes match `old`."""
    sha = blobs.sha256_file(path)
    if old is not None and sha == old["sha256"]:
        return sha, None
    staged = alloc_stage()
    os.symlink(path.resolve(), staged)
    return sha, staged


def _hash_and_stage(
    path: Path,
    logical: str,
    old: Mapping[str, Any] | None,
    old_bytes: int | None,
    blobs_dir: Path,
    alloc_stage: Callable[[], Path],
    *,
    existing_stat: list[int] | None,
    copy: bool = True,
) -> tuple[str, Path | None, list[int]]:
    """Read and hash `path` at most once, staging bytes only when they differ from `old`.

    With `copy=False` the staged entry is a link to `path` itself, so its bytes are never copied."""
    sig_before = _stat_sig(path)
    if old is not None and existing_stat == sig_before:
        return old["sha256"], None, sig_before

    staged: Path | None = None
    try:
        if copy:
            sha, staged = _hash_and_copy(path, old, old_bytes, sig_before[0], blobs_dir, alloc_stage)
        else:
            sha, staged = _hash_and_link(path, old, alloc_stage)
    except OSError as exc:
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise LaceleafError("invalid_argument", f"could not read {path}: {exc.strerror or exc}. Nothing was added.") from None

    try:
        st_after = os.stat(path)
    except OSError:
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise LaceleafError("conflict", f"{logical}: the file changed while it was being added; add it again") from None
    sig_after = [st_after.st_size, st_after.st_mtime_ns, st_after.st_ino]
    if sig_after != sig_before or (staged is not None and staged.stat().st_size != sig_before[0]):
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise LaceleafError("conflict", f"{logical}: the file changed while it was being added; add it again")

    return sha, staged, sig_before


def _publish_probes(core: Core, collection: str, rows: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """Publish one probe row per probe key, scoped to exactly those keys so no other probe row is cleared."""
    with core.catalog.read() as rev:
        pin = pin_inputs(rev, sources=[_probe_input(collection)])
    out = core.publish_derived(
        probe_relation(collection),
        rows,
        pin=pin,
        completed_source_refs=[r["input_unit_ref"] for r in rows],
        extra_schema=_PROBE_TYPES,
    )
    return out.published, out.stale


def _stale_notice(stale: int) -> str:
    return f"media details for {stale} file(s) were not saved because the collection changed; add them again"


def _reprobe(
    core: Core, state: _State, items: Mapping[str, str], capability: str, notices: list[str]
) -> list[dict[str, Any]]:
    """Probe rows for `items` (probe_key -> logical path) read again from their blobs, with a notice when they differ."""
    blob_by_key = {_probe_key(r["sha256"], r["file"]): r["blob"] for r in state.rows.values()}
    blob_by_sha = {r["sha256"]: r["blob"] for r in state.rows.values()}
    out: list[dict[str, Any]] = []
    for key, lp in sorted(items.items(), key=lambda kv: kv[1]):
        blob_name = blob_by_key.get(key) or blob_by_sha[key.partition(":")[0]]
        blob_path = Path(blobs.ensure(str(core.root / "blobs" / blob_name)))
        probe = _probe(blob_path, lp)
        row = _probe_row(key, blob_path.stat().st_size, probe, capability)
        out.append(row)
        old = state.probes.get(key)
        if old is None or any(old[f] != row[f] for f in _PROBE_FIELDS):
            notices.append(f"{lp}: {probe.error}" if probe.error is not None else f"{lp}: read again; its media details were updated")
    return out


def refresh_probes(core: Core, collection: str, files: Sequence[str] | None = None) -> RefreshSummary:
    """Recompute probe rows that are missing or were made by another probe version or decoder capability.

    `files` limits the refresh to those logical paths; by default every file of the collection is checked.
    """
    state = _state(core, collection)
    if state is None:
        raise LaceleafError("unknown_name", f"file collection {collection!r} does not exist")
    capability = decoder_capability()
    wanted = state.rows if files is None else {lp: state.rows[lp] for lp in files if lp in state.rows}
    items: dict[str, str] = {}
    for lp in sorted(wanted):
        key = _probe_key(wanted[lp]["sha256"], lp)
        if not state.current(key, capability):
            items.setdefault(key, lp)
    summary = RefreshSummary()
    if not items:
        return summary
    rows = _reprobe(core, state, items, capability, summary.notices)
    summary.refreshed, summary.stale = _publish_probes(core, collection, rows)
    if summary.stale:
        summary.notices.append(_stale_notice(summary.stale))
    return summary


def _check_manual_target(collection: str, state: _State | None) -> None:
    """Refuse manual `add_files()` on a collection owned by `sync_folder()`."""
    if state is not None and state.sync_root is not None:
        raise LaceleafError(
            "invalid_argument",
            f"cannot manually add files to synced collection {collection!r} (mirrors {state.sync_root!r}); "
            f"use a separate collection for manual files. Nothing was added.",
        )


def _check_sync_target(collection: str, state: _State | None, path_prefix: str, directory: str) -> None:
    """Enforce one prefix per synced collection and no mixing with manual `add_files()`. A new folder re-points
    the mirror (see `sync_folder`)."""
    if state is None:
        return
    existing_root = state.sync_root
    if existing_root is None:
        if state.rows or state.meta.get("manual") or state.meta.get("root") is not None or state.meta.get("made_for"):
            raise LaceleafError(
                "invalid_argument",
                f"collection {collection!r} has manually added files and cannot be synced from a folder; "
                f"use a separate collection per folder. Nothing was synced.",
            )
        return
    if state.sync_prefix != path_prefix:
        raise LaceleafError(
            "invalid_argument",
            f"collection {collection!r} already mirrors {existing_root!r} under prefix {state.sync_prefix!r}, "
            f"not {path_prefix!r}; use a separate collection per folder. Nothing was synced.",
        )


def _path_candidates(p: Path) -> set[str]:
    candidates = {str(p)}
    with contextlib.suppress(OSError):
        candidates.add(str(p.resolve()))
    return candidates


def _existing_source_info(state: _State, lp: str) -> tuple[set[str], str]:
    """Return `(matching_source_paths, human_description)` for an existing logical path `lp`."""
    recorded = state.rows[lp].get("source_path") or state.manual_sources.get(lp)
    if isinstance(recorded, str) and recorded:
        return {recorded}, repr(recorded)
    default_root = state.meta.get("root")
    if isinstance(default_root, str) and default_root:
        p = Path(default_root) / Path(*lp.split("/"))
        return _path_candidates(p), repr(str(p))
    return set(), "an existing entry"


def _known_logical_by_source(state: _State | None) -> dict[str, set[str]]:
    """Map physical source paths to live logical paths in `state` that originated from them."""
    if state is None:
        return {}
    by_source: dict[str, set[str]] = {}
    for lp in state.rows:
        candidates, _ = _existing_source_info(state, lp)
        for src in candidates:
            by_source.setdefault(src, set()).add(lp)
    return by_source


def _record_manual_sources(
    state: _State | None,
    known: Mapping[str, dict[str, Any]],
    pairs: Sequence[tuple[str, Path]],
) -> dict[str, str]:
    next_sources = dict(state.manual_sources) if state is not None else {}
    for lp, path in pairs:
        resolved_src = str(path.resolve())
        if state is None or lp not in known:
            next_sources[lp] = resolved_src
        elif next_sources.get(lp) != resolved_src:
            existing_candidates, _ = _existing_source_info(state, lp)
            if resolved_src not in existing_candidates:
                next_sources[lp] = resolved_src
    return next_sources


def _check_add_collisions(collection: str, state: _State | None, pairs: Sequence[tuple[str, Path]]) -> None:
    """Refuse implicit `add_files()` entries that collide with an existing logical path from another source."""
    if state is None:
        return
    for lp, path in pairs:
        if lp not in state.rows:
            continue
        incoming_resolved = str(path.resolve())
        incoming_candidates = {str(path), incoming_resolved}
        existing_candidates, existing_desc = _existing_source_info(state, lp)
        if not (incoming_candidates & existing_candidates):
            raise LaceleafError(
                "invalid_argument",
                f"logical path {lp!r} in {collection!r} already exists from {existing_desc}, not {incoming_resolved!r}. "
                f"Pass a dict of {{logical_path: path}} or root= to disambiguate or replace it. For a folder that "
                f"changes or moves, mirror it with b.sync_folder('<new collection>', folder) instead of add_files. "
                f"Nothing was added.",
            )


def _ingest_meta(
    state: _State | None,
    known: Mapping[str, dict[str, Any]],
    pairs: Sequence[tuple[str, Path]],
    sync: tuple[str, str] | None,
    meta: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], str | None, dict[str, str]]:
    """The descriptor meta an ingest sets, the sync path prefix (None for a manual add), and next manual sources."""
    meta_update = dict(meta or {})
    next_manual_sources = dict(state.manual_sources) if state is not None else {}
    if sync is None:
        if state is not None and "source_path" not in dict(state.desc.schema):
            next_manual_sources = _record_manual_sources(state, known, pairs)
        if pairs and (state is None or not state.meta.get("manual")):
            meta_update["manual"] = True
        return meta_update, None, next_manual_sources
    sync_prefix, directory = sync
    if state is None or state.sync_root != directory:
        meta_update["sync_root"] = directory
    if state is None or state.meta.get("sync_prefix") != sync_prefix:
        meta_update["sync_prefix"] = sync_prefix
    return meta_update, sync_prefix, next_manual_sources


def _match_moves(
    known: Mapping[str, dict[str, Any]],
    sources: Sequence[str],
    dests: Sequence[str],
    sha_of: Mapping[str, str],
    renames: dict[str, str],
) -> None:
    """Add to `renames` each sha256 that departs exactly one of `sources` and arrives at exactly one of `dests`."""
    departing: dict[str, list[str]] = {}
    arriving: dict[str, list[str]] = {}
    for lp in sources:
        if lp not in renames:
            departing.setdefault(known[lp]["sha256"], []).append(lp)
    for lp in dests:
        if lp not in renames.values():
            arriving.setdefault(sha_of[lp], []).append(lp)
    for sha, srcs in departing.items():
        dsts = arriving.get(sha, [])
        if len(srcs) == 1 and len(dsts) == 1 and srcs[0] != dsts[0]:
            renames[srcs[0]] = dsts[0]


# (logical path, source file, sha256, the row it replaces, scope, staged bytes)
_StagedFile = tuple[str, Path, str, dict[str, Any] | None, str | None, Path]


@dataclass
class _Ingest:
    """One `_ingest` call: what each incoming path becomes, then the blobs, rows and probe rows it writes."""

    core: Core
    collection: str
    state: _State | None
    copy: bool
    sync_prefix: str | None
    capability: str
    summary: AddSummary = field(default_factory=AddSummary)
    pending: list[_StagedFile] = field(default_factory=list)   # new or changed bytes, staged
    rewrite: dict[str, dict[str, Any]] = field(default_factory=dict)   # rows to write, by logical path
    unchanged: dict[str, str] = field(default_factory=dict)   # probe key -> path, for kept bytes whose probe is stale
    observed_stats: dict[str, list[int]] = field(default_factory=dict)
    dirty_dirs: set[Path] = field(default_factory=set)
    staged_paths: list[Path] = field(default_factory=list)
    renames: dict[str, str] = field(default_factory=dict)
    renamed_rekey: list[tuple[str, str, Path]] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    probes: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def known(self) -> dict[str, dict[str, Any]]:
        return self.state.rows if self.state is not None else {}

    @property
    def blobs_dir(self) -> Path:
        return self.core.root / "blobs"

    def alloc_stage(self) -> Path:
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        staged = self.blobs_dir / f".stage-{uuid.uuid4().hex}"
        self.staged_paths.append(staged)
        return staged

    def _note_stale_probe(self, pkey: str, lp: str) -> None:
        if self.state is not None and not self.state.current(pkey, self.capability):
            self.unchanged.setdefault(pkey, lp)

    def _old_bytes(self, lp: str, old: Mapping[str, Any] | None) -> int | None:
        if old is None or self.state is None:
            return None
        old_probe = self.state.probes.get(_probe_key(old["sha256"], lp))
        if old_probe is not None and old_probe.get("bytes") is not None:
            return int(old_probe["bytes"])
        return None

    def stage(self, pairs: Sequence[tuple[str, Path]], stat_cache: Mapping[str, list[int]] | None) -> None:
        """Hash each pair, staging bytes that differ from its row; `stat_cache` (a sync's) skips unchanged files."""
        for lp, path in pairs:
            old = self.known.get(lp)
            sha, staged, sig = _hash_and_stage(
                path,
                lp,
                old,
                self._old_bytes(lp, old),
                self.blobs_dir,
                self.alloc_stage,
                existing_stat=stat_cache.get(lp) if stat_cache is not None else None,
                copy=self.copy,
            )
            if stat_cache is not None:
                self.observed_stats[lp] = sig
            if old is not None and old["sha256"] == sha:
                if old.get("blob"):
                    # The row needs no new version, but its stored bytes must still suit `copy`.
                    blobs.repair_backing(self.blobs_dir / str(old["blob"]), path, copy=self.copy)
                if "source_path" in old and old["source_path"] != str(path.resolve()):
                    self.rewrite[lp] = {**{c: old[c] for c in _RAW_COLUMNS}, "source_path": str(path.resolve())}
                self.summary.unchanged += 1
                self._note_stale_probe(_probe_key(sha, lp), lp)
                continue
            assert staged is not None
            self.pending.append((lp, path, sha, old, self.sync_prefix, staged))

    def find_renames(self, removed: Sequence[str]) -> None:
        """In a sync, identity follows bytes. First the move rule: a sha256 at exactly one removed path and exactly
        one new path is a rekey. Then, over what is left, a sha256 that departs exactly one removed or overwritten
        path and arrives at exactly one new or overwritten path is a rekey. Anything ambiguous is a remove plus an add."""
        new_paths = [lp for lp, _, _, old, _, _ in self.pending if old is None]
        changed = [lp for lp, _, _, old, _, _ in self.pending if old is not None]
        sha_of = {lp: sha for lp, _, sha, _, _, _ in self.pending}
        _match_moves(self.known, removed, new_paths, sha_of, self.renames)
        _match_moves(self.known, [*removed, *changed], [*new_paths, *changed], sha_of, self.renames)

    def apply_renames(self, removed: Sequence[str]) -> None:
        pending_staged = {lp: staged for lp, _, _, _, _, staged in self.pending}
        source_of = {lp: path for lp, path, _, _, _, _ in self.pending}
        for src, dst in self.renames.items():
            self._rename(src, dst, source_of[dst], pending_staged[dst])
        self.pending = [item for item in self.pending if item[0] not in self.rewrite]
        self.removed = [lp for lp in removed if lp not in self.renames]
        self.summary.removed = len(self.removed)

    def _rename(self, src: str, dst: str, source: Path, staged: Path) -> None:
        old = self.known[src]
        if old.get("blob"):
            # Same bytes at a new path: a `copy=False` link must now point at the file where it is.
            blobs.repair_backing(self.blobs_dir / str(old["blob"]), source, copy=self.copy)
        self.rewrite[dst] = {**{c: old[c] for c in _RAW_COLUMNS}, "file": dst, "scope": self.sync_prefix}
        if dst in self.known:
            self.summary.changed += 1
        else:
            self.summary.unchanged += 1
        sha = old["sha256"]
        new_pkey = _probe_key(sha, dst)
        if new_pkey != _probe_key(sha, src):
            self.renamed_rekey.append((dst, sha, staged))
        else:
            staged.unlink(missing_ok=True)
            self._note_stale_probe(new_pkey, dst)

    def count_pending(self) -> None:
        """Count adds and changes, with a notice for bytes another path keeps holding."""
        known, renames = self.known, self.renames
        # Where each sha256 sits once this call is done: overwritten and removed paths no longer hold their bytes.
        gone = set(self.removed) | set(renames.values()) | {lp for lp, _, _, old, _, _ in self.pending if old is not None}
        path_by_sha: dict[str, str] = {}
        for lp in sorted(known):
            if lp in renames or lp not in gone:
                path_by_sha.setdefault(known[lp]["sha256"], renames.get(lp, lp))
        for lp, _, sha, old, _, _ in self.pending:
            twin = path_by_sha.setdefault(sha, lp)
            if twin != lp:
                self.summary.notices.append(f"{lp}: same bytes as {twin} in {self.collection!r}; both are kept")
            if old is None:
                self.summary.added += 1
            else:
                self.summary.changed += 1

    def next_stat_cache(
        self, existing: Mapping[str, list[int]], removed_all: Sequence[str], *, sync: bool
    ) -> dict[str, list[int]]:
        next_cache = dict(existing)
        for lp in removed_all:
            next_cache.pop(lp, None)
        if sync:
            next_cache.update(self.observed_stats)
        else:
            for lp, _, _, _, _, _ in self.pending:
                next_cache.pop(lp, None)
        return next_cache

    def _install_blob(self, blob_by_key: dict[str, str], lp: str, sha: str, staged: Path) -> str:
        """Place `staged` as the blob of `lp`'s probe key, and probe it unless its probe row is current."""
        pkey = _probe_key(sha, lp)
        current = self.state is not None and self.state.current(pkey, self.capability)
        if pkey not in blob_by_key:
            blob_by_key[pkey], size, probe = _finalize_staged_blob(self.core, staged, lp, sha, self.dirty_dirs)
            if not current and pkey not in self.probes:
                self.probes[pkey] = _probe_row(pkey, size, probe, self.capability)
        else:
            blobs.install_staged(staged, self.blobs_dir / blob_by_key[pkey])
            if not current and pkey not in self.probes:
                blob_path = self.blobs_dir / blob_by_key[pkey]
                self.probes[pkey] = _probe_row(pkey, blob_path.stat().st_size, _probe(blob_path, lp), self.capability)
        return pkey

    def _kind_notice(self, lp: str, pkey: str) -> None:
        facts = self.probes.get(pkey) or (self.state.probes[pkey] if self.state is not None else {})
        named = _named_kind(lp)
        if facts.get("error") is not None:
            self.summary.notices.append(f"{lp}: {facts['error']}")
        elif named is not None and facts.get("kind") not in (None, named):
            self.summary.notices.append(f"{lp}: named like {named} but its bytes are {facts['mime']} ({facts['kind']})")

    def write(
        self,
        meta_update: dict[str, Any],
        expected_desc: RelationDescriptor,
        *,
        expected_file_meta_desc: RelationDescriptor | None = None,
        file_meta_upserts: Sequence[Mapping[str, Any]] = (),
        file_meta_deletes: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Install the staged blobs and write the rows, under the blob GC gate; return the conflicts."""
        blob_by_key = {_probe_key(r["sha256"], r["file"]): r["blob"] for r in self.known.values()}
        now = datetime.datetime.now(datetime.UTC).isoformat()
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        with (self.core.root / "blobs.lock").open("a+b") as gc_gate:
            fcntl.flock(gc_gate, fcntl.LOCK_SH)
            for dst, sha, staged in self.renamed_rekey:
                pkey = self._install_blob(blob_by_key, dst, sha, staged)
                self.rewrite[dst]["blob"] = blob_by_key[pkey]
            for lp, path, sha, old, new_scope, staged in self.pending:
                pkey = self._install_blob(blob_by_key, lp, sha, staged)
                self._kind_notice(lp, pkey)
                added_at = old["added_at"] if old is not None else now
                self.rewrite[lp] = {
                    "file": lp, "sha256": sha, "blob": blob_by_key[pkey], "scope": new_scope, "added_at": added_at
                }
                if "source_path" in dict(expected_desc.schema):
                    self.rewrite[lp]["source_path"] = str(path.resolve())
            blobs.sync_blob_dirs(self.blobs_dir, self.dirty_dirs)
            has_files_write = bool(self.rewrite or self.removed or meta_update)
            has_file_meta_write = bool(file_meta_upserts or file_meta_deletes)
            if not (has_files_write or has_file_meta_write):
                return ()
            files_rel = files_relation(self.collection)
            meta_rel = file_meta_relation(self.collection)

            def _commit_file_meta(tx: Transaction) -> bool:
                if tx.relations.get(meta_rel) != expected_file_meta_desc:
                    raise _WriteConflict((files_rel,))
                if not has_file_meta_write:
                    return False
                _write_file_meta(self.core, tx, self.collection, file_meta_upserts, file_meta_deletes)
                return tx.relations.get(meta_rel) != expected_file_meta_desc

            try:
                res = self.core.write_files(
                    files_rel,
                    list(self.rewrite.values()) if has_files_write else [],
                    rekey=(self.renames or None) if has_files_write else None,
                    delete_keys=(self.removed or None) if has_files_write else None,
                    meta_extra=(meta_update or None) if has_files_write else None,
                    expected_descriptor=expected_desc,
                    _on_tx=_commit_file_meta,
                )
            except _WriteConflict as abort:
                return abort.conflicts
            return res.conflicts

    def publish_probes(self) -> None:
        """Publish the new probe rows, with those of kept bytes read again where theirs were stale."""
        if self.unchanged and self.state is not None:
            stale_keys = {k: lp for k, lp in self.unchanged.items() if k not in self.probes}
            for row in _reprobe(self.core, self.state, stale_keys, self.capability, self.summary.notices):
                self.probes[row["input_unit_ref"]] = row
        if self.probes:
            _, stale = _publish_probes(self.core, self.collection, list(self.probes.values()))
            if stale:
                self.summary.notices.append(_stale_notice(stale))


def _ingest(
    core: Core,
    collection: str,
    state: _State | None,
    pairs: list[tuple[str, Path]],
    *,
    sync: tuple[str, str] | None = None,
    meta: Mapping[str, Any] | None = None,
    copy: bool = True,
) -> tuple[AddSummary, tuple[str, ...]]:
    """Reconcile `pairs` (logical path, source file) into the collection; return the summary and the conflicts.

    With `sync=(path_prefix, directory)` this is a single-folder sync: every row not in `pairs` is removed.
    Every write requires the files descriptor to match the one it planned against (or the freshly reserved
    descriptor when it saw no collection); if another writer changed the collection since, nothing is written
    and the conflicts are non-empty.
    """
    known = state.rows if state is not None else {}
    meta_update, sync_prefix, next_manual_sources = _ingest_meta(state, known, pairs, sync, meta)
    existing_stat_cache = state.stat_cache if state is not None else {}
    existing_manual_sources = state.manual_sources if state is not None else {}
    plan = _Ingest(core, collection, state, copy=copy, sync_prefix=sync_prefix, capability=decoder_capability())
    try:
        plan.stage(pairs, existing_stat_cache if sync is not None else None)
        if sync is None and state is not None and plan.pending and "source_path" in dict(state.desc.schema):
            # Hashing reveals duplicates under other names. Only load matching
            # blobs, including their probes, before deciding which bytes to install.
            files, probes = files_relation(collection), probe_relation(collection)
            with core._read_rev() as rev:
                if rev.relations.get(files) != state.desc:
                    return plan.summary, (files,)
                with core._read_cursor(rev, targets=[files, probes]) as con:
                    _load_matches(con, state, collection, "sha256", [item[2] for item in plan.pending])
        incoming = {lp for lp, _ in pairs}
        removed_all = sorted(lp for lp in known if lp not in incoming) if sync is not None else []
        if sync is not None:
            plan.find_renames(removed_all)
        plan.apply_renames(removed_all)
        plan.count_pending()
        next_stat_cache = plan.next_stat_cache(existing_stat_cache, removed_all, sync=sync is not None)
        if removed_all and next_manual_sources:
            for lp in removed_all:
                next_manual_sources.pop(lp, None)
        file_meta_upserts, file_meta_deletes = _file_meta_delta(
            existing_stat_cache, existing_manual_sources, next_stat_cache, next_manual_sources
        )

        meta_changed = state is None or any(state.meta.get(k) != v for k, v in meta_update.items())
        file_meta_changed = bool(file_meta_upserts or file_meta_deletes)
        if not (plan.pending or plan.rewrite or plan.removed or plan.unchanged or meta_changed or file_meta_changed):
            return plan.summary, ()

        # Names are checked and reserved before any blob is placed, so a refused add leaves no blob behind.
        if sync is None:
            _reserve(core, collection, manual=True)
        else:
            _reserve(core, collection)
        expected_desc = state.desc if state is not None else _reserved_descriptor(collection, manual=sync is None)
        expected_file_meta_desc = state.file_meta_desc if state is not None else None
        with core.catalog.read() as rev:
            current_desc = rev.relations.get(files_relation(collection))
            current_file_meta_desc = rev.relations.get(file_meta_relation(collection))
        if current_desc != expected_desc or current_file_meta_desc != expected_file_meta_desc:
            return plan.summary, (files_relation(collection),)
        conflicts = plan.write(
            meta_update,
            expected_desc,
            expected_file_meta_desc=expected_file_meta_desc,
            file_meta_upserts=file_meta_upserts,
            file_meta_deletes=file_meta_deletes,
        )
    finally:
        for staged in plan.staged_paths:
            staged.unlink(missing_ok=True)
    if not conflicts:
        plan.publish_probes()
    return plan.summary, conflicts


def _conflict_notices(paths: Sequence[str]) -> list[str]:
    return [f"{lp}: changed by another writer during this call; left as it is" for lp in paths]


def _load_matches(
    con: duckdb.DuckDBPyConnection, state: _State, collection: str, column: str, values: list[str],
) -> None:
    files, probes = files_relation(collection), probe_relation(collection)
    rows = _fetch_rows(con, f"SELECT * FROM {q(files)} WHERE {q(column)} IN (SELECT unnest(?))", [values])
    state.rows.update((r["file"], r) for r in rows)
    if rows:
        keys = [_probe_key(r["sha256"], r["file"]) for r in rows]
        facts = _fetch_rows(con, f"SELECT * FROM {q(probes)} WHERE input_unit_ref IN (SELECT unnest(?))", [keys])
        state.probes.update((p["input_unit_ref"], p) for p in facts)


def _plan_add(
    core: Core, collection: str, named: bool, sources: list[Path], root: str | None, logical: list[str] | None,
) -> tuple[_State | None, list[tuple[str, Path]], str | None, bool]:
    """Resolve paths and read their current rows from the same revision."""
    with core._read_rev() as rev:
        files, probes = files_relation(collection), probe_relation(collection)
        if not _check_names(rev.relations, collection):
            return None, *_resolve_logical_pairs(collection, None, named, sources, root, logical)
        desc = rev.relations[files]
        if "source_path" not in dict(desc.schema):
            # Collections without `source_path` track physical names in `_file_meta__<collection>`.
            state = _state(core, collection)
            _check_manual_target(collection, state)
            return state, *_resolve_logical_pairs(
                collection, state.meta if state else None, named, sources, root, logical,
                _known_logical_by_source(state) if not named and root is None else None,
            )
        meta_rel = file_meta_relation(collection)
        file_meta_desc = rev.relations.get(meta_rel)
        state = _State({}, {}, dict(desc.meta), desc, file_meta_desc=file_meta_desc)
        _check_manual_target(collection, state)
        targets = [files, probes]
        if file_meta_desc is not None:
            targets.append(meta_rel)
        with core._read_cursor(rev, targets=targets) as con:
            by_source: dict[str, set[str]] = {}
            if not named and root is None:
                for path, lp in con.execute(
                    f"SELECT source_path, file FROM {q(files)} WHERE source_path IN (SELECT unnest(?))",
                    [[str(p) for p in sources]],
                ).fetchall():
                    by_source.setdefault(path, set()).add(lp)
            pairs, effective, established = _resolve_logical_pairs(
                collection, state.meta, named, sources, root, logical, by_source
            )
            logical_paths = [lp for lp, _ in pairs]
            _load_matches(con, state, collection, "file", logical_paths)
            if file_meta_desc is not None and logical_paths:
                meta_rows = _fetch_rows(
                    con,
                    f"SELECT path, manual_source, stat_size, stat_mtime_ns, stat_ino FROM {q(meta_rel)} "
                    "WHERE path IN (SELECT unnest(?))",
                    [logical_paths],
                )
                sc, ms = _unpack_file_meta(meta_rows)
                state.stat_cache.update(sc)
                state.manual_sources.update(ms)
        return state, pairs, effective, established


def add_files(
    core: Core, collection: str, paths: FilePaths, root: str | Path | None = None, *, reprobe: bool = False,
    copy: bool = True,
) -> AddSummary:
    """Add or update files by logical path. Unchanged bytes are a no-op; changed bytes get a new row version.

    Files listed again whose probe row is stale have it recomputed; `reprobe` is checked but has no other effect.
    """
    check_name(collection, "collection name")
    _check_reprobe(reprobe)
    _check_copy(copy)
    if root is not None and isinstance(paths, Sequence) and not isinstance(paths, (str, bytes)):
        base = Path(root).resolve()
        for item in paths:
            if isinstance(item, (str, Path)) and not Path(item).resolve().is_relative_to(base):
                raise LaceleafError("invalid_argument", f"{str(item)!r} is not inside root {str(root)!r}")
    explicit_mapping = isinstance(paths, dict)
    explicit_root = root is not None
    named, sources, resolved_root, logical = _validate_file_inputs(paths, root, exclude=core.root)
    attempts = 0
    while True:
        state, pairs, effective_root, established = _plan_add(
            core, collection, named, sources, resolved_root, logical
        )
        if not explicit_mapping and not explicit_root:
            _check_add_collisions(collection, state, pairs)
        summary, conflicts = _ingest(
            core, collection, state, pairs, meta={"root": effective_root} if established else None, copy=copy
        )
        if not conflicts:
            return summary
        attempts += 1
        if attempts == SYNC_ATTEMPTS:
            after = _state(core, collection)
            _check_manual_target(collection, after)
            seen = {lp: r["unit_ref"] for lp, r in (state.rows if state is not None else {}).items()}
            now = {lp: r["unit_ref"] for lp, r in (after.rows if after is not None else {}).items()}
            moved = sorted(lp for lp in seen.keys() | now.keys() if seen.get(lp) != now.get(lp))
            return AddSummary(notices=_conflict_notices(moved or [collection]))


def sync_folder(
    core: Core,
    collection: str,
    directory: str | Path,
    *,
    prefix: str | None = None,
    suffixes: str | Sequence[str] | None = None,
    reprobe: bool = False,
    copy: bool = True,
) -> AddSummary:
    """Reconcile a single directory on disk into a file collection.

    A collection mirrors one folder and does not mix with manual `add_files()`. Syncing it to another folder
    re-points the mirror: files only in the old folder are removed, new ones are added, and files with the same
    path and content keep their unit (nothing is redone); one INFO line on the `laceleaf` logger says so.
    Files removed from the folder are removed from the collection. If another writer changes the collection
    between scan and commit, the folder is scanned again and retried up to `SYNC_ATTEMPTS` times.
    """
    check_name(collection, "collection name")
    _check_reprobe(reprobe)
    _check_copy(copy)
    path_prefix = _normalize_scope_arg(prefix)
    if not isinstance(directory, (str, Path)):
        raise LaceleafError("invalid_argument", "directory must be a str or Path")
    folder = Path(directory)
    try:
        folder.stat()
    except OSError as exc:
        raise LaceleafError("invalid_argument", f"directory {folder} is not readable: {exc}") from None
    if not folder.is_dir():
        raise LaceleafError("invalid_argument", f"{folder} is not a directory")
    endings: tuple[str, ...] | None = None
    if suffixes is not None:
        values = [p for p in re.split(r"[,\s]+", suffixes) if p] if isinstance(suffixes, str) else suffixes  # "wav,mp3"
        if not isinstance(values, Sequence) or not values or any(
            not isinstance(s, str) or not s.strip().lstrip(".") or "/" in s for s in values
        ):
            raise LaceleafError(
                "invalid_argument", 'suffixes must contain filename extensions such as "pdf", ".pdf", "pdf,txt" or ["pdf", "txt"]'
            )
        endings = tuple("." + s.strip().lstrip(".").casefold() for s in values)
    resolved = str(folder.resolve())
    reserved = False
    attempts = 0
    while True:
        # Every attempt reads the collection first, then lists the folder, then plans against that read; a listing
        # taken before the read could miss a file another writer synced in between and remove it.
        state = _state(core, collection)
        _check_sync_target(collection, state, path_prefix, resolved)
        scanned = _scan_directory(folder, exclude=core.root)
        if state is None and not reserved:
            # The listing above has refused an unreadable folder before anything is reserved. Reserve the names,
            # then plan from one read of the reserved collection; this is not an attempt.
            _reserve(core, collection)
            reserved = True
            continue
        if endings is not None:
            scanned = [(rel, p) for rel, p in scanned if p.name.casefold().endswith(endings)]
        pairs = [(f"{path_prefix}/{rel}" if path_prefix else rel, path) for rel, path in scanned]
        summary, conflicts = _ingest(core, collection, state, pairs, sync=(path_prefix, resolved), copy=copy)
        if not conflicts:
            if state is not None and state.sync_root not in (None, resolved):
                logging.getLogger("laceleaf").info("%s: now mirrors %r (was %r)", collection, resolved, state.sync_root)
            return summary
        attempts += 1
        if attempts == SYNC_ATTEMPTS:
            after = _state(core, collection)
            _check_sync_target(collection, after, path_prefix, resolved)
            seen = {lp: r["unit_ref"] for lp, r in (state.rows if state is not None else {}).items()}
            now = {lp: r["unit_ref"] for lp, r in (after.rows if after is not None else {}).items()}
            moved = sorted(lp for lp in seen.keys() | now.keys() if seen.get(lp) != now.get(lp))
            return AddSummary(notices=_conflict_notices(moved or [collection]))


def drop_files(core: Core, collection: str, paths: str | Sequence[str]) -> AddSummary:
    """Remove files from a collection by logical path. Every path is checked before anything changes."""
    path_list: object = [paths] if isinstance(paths, str) else paths
    if (
        not isinstance(path_list, Sequence)
        or isinstance(path_list, (bytes, bytearray))
        or not all(isinstance(p, str) for p in path_list)
    ):
        raise LaceleafError("invalid_argument", "logical_paths must be a logical path or a sequence of them")
    if not isinstance(collection, str) or not collection:
        raise LaceleafError("invalid_argument", "collection must be a non-empty string")
    with core._read_rev() as rev:
        desc = rev.relations.get(collection)
        if desc is not None and desc.meta.get("made_for"):
            owner = desc.meta["made_for"]
            raise LaceleafError(
                "invalid_argument",
                f"cannot drop files from made document collection {collection!r}; drop or rerun {owner!r} instead",
            )
    state = _require(core, collection)
    have = {lp: r["unit_ref"] for lp, r in state.rows.items()}
    found = {p: p if p in have else _known_logical(p, have) for p in path_list}
    missing = [p for p, match in found.items() if match is None]
    if missing:
        raise LaceleafError(
            "invalid_argument", f"{collection!r} has no file(s) {', '.join(map(repr, missing))}. Nothing was removed."
        )
    remove = {m for m in found.values() if m is not None}
    if not remove:
        return AddSummary(unchanged=len(have))
    meta_rel = file_meta_relation(collection)
    remove_keys = sorted(remove)
    out_tx: WriteSummary | None = None
    try:
        with core.catalog.write() as tx:
            out_tx = core.delete_rows(
                files_relation(collection),
                keys=remove_keys,
                expected_unit_refs={lp: have[lp] for lp in remove},
                _transaction=tx,
            )
            if out_tx.conflicts or out_tx.removed == 0:
                raise _WriteConflict(out_tx.conflicts)
            if meta_rel in tx.relations:
                core.delete_rows(meta_rel, keys=remove_keys, _transaction=tx)
    except _WriteConflict:
        pass
    assert out_tx is not None
    return AddSummary(unchanged=out_tx.unchanged, removed=out_tx.removed, notices=_conflict_notices(out_tx.conflicts))


# ---------------------------------------------------------------------------
# Bucket seams
# ---------------------------------------------------------------------------

def _bucket_relation(bucket: Bucket, name: str, summary: Any = None) -> Relation:
    proj, _ = parse_relation_name(name)
    cur, handle = bucket._cursor_with_handle(project=proj)
    return _relation(cur.sql(f"SELECT * FROM {duckdb_ref(name)}"), bucket, collection=name, summary=summary, rev_handle=handle)


def bucket_add_files(
    bucket: Bucket, name: str, paths: FilePaths, root: str | Path | None = None, *, reprobe: bool = False,
    copy: bool = True,
) -> Relation:
    summary = add_files(bucket.core, name, paths, root, reprobe=reprobe, copy=copy)
    return _bucket_relation(bucket, name, summary)


def bucket_sync_folder(
    bucket: Bucket, name: str, directory: str | Path, *, prefix: str | None = None,
    suffixes: str | Sequence[str] | None = None, reprobe: bool = False, copy: bool = True,
) -> Relation:
    summary = sync_folder(
        bucket.core, name, directory, prefix=prefix, suffixes=suffixes, reprobe=reprobe, copy=copy
    )
    return _bucket_relation(bucket, name, summary)


def bucket_drop_files(bucket: Bucket, name: str, logical_paths: str | Sequence[str]) -> AddSummary:
    return drop_files(bucket.core, name, logical_paths)


def _format_plan(relations: Mapping[str, RelationDescriptor], collection: str) -> dict[str, str]:
    desc = relations.get(collection)
    if desc is None or public_kind(desc) != "collection":
        raise LaceleafError("unknown_name", f"there is no file collection named {collection!r} in this bucket")
    by_lower = {n.lower(): d for n, d in relations.items()}
    todo: dict[str, str] = {}
    for view, kind in _FORMAT_VIEWS.items():
        sql = f"SELECT * FROM {q(collection)} WHERE kind = {lit(kind)}"
        existing = by_lower.get(view)
        if existing is not None and (existing.name != view or existing.policy != "view"):
            raise LaceleafError("name_collision", f"{view!r} already exists as {public_kind(existing) or existing.policy}")
        if existing is None or existing.meta.get("sql") != sql:
            todo[view] = sql
    return todo


def bucket_format_views(bucket: Bucket, collection: str = "files") -> dict[str, Relation]:
    """Save the format views (`pdfs`, `images`, `audio`, `video`, `text`) over `collection` in one transaction."""
    bucket.writable()
    core = bucket.core
    with core.catalog.read() as rev:
        todo = _format_plan(rev.relations, collection)
    if todo:
        with core.catalog.write() as tx:
            for view, sql in _format_plan(tx.relations, collection).items():
                core.save_view(view, sql, _transaction=tx)
    return {view: _bucket_relation(bucket, view) for view in _FORMAT_VIEWS}


def _blob_path(bucket: Bucket, blob: str) -> Path:
    path = bucket.core.root / "blobs" / blob
    fetch = getattr(getattr(bucket, "_remote", None), "fetch_blob", None)
    if fetch is not None and not path.exists():
        fetch(blob, path)
    blobs.check_linked(path)
    return path


_MAX_UNIT_REF_HOPS = 16


def _extract_render_ref(ref: str | Citation) -> tuple[str, int | None]:
    """Normalize a `unit_ref` string or `Citation` for `render_page` / `render_surface`."""
    if isinstance(ref, Citation):
        unit_ref = ref.unit_ref
        if not isinstance(unit_ref, str) or not unit_ref:
            raise LaceleafError("invalid_argument", "ref must be a non-empty page or file unit_ref or Citation")
        loc_page = getattr(ref.location, "page", None)
        cit_page = loc_page if type(loc_page) is int and loc_page >= 1 else None
        return unit_ref, cit_page
    if not isinstance(ref, str) or not ref:
        raise LaceleafError("invalid_argument", "ref must be a non-empty page or file unit_ref or Citation")
    return ref, None


def _parse_direct_file_unit(rev: Revision, ref: str) -> tuple[str, str, int | None] | None:
    rel, sep, _ = ref.partition(":")
    if not sep:
        return None
    raw = rel if rel.startswith("_files__") else files_relation(rel)
    desc = rev.relations.get(raw)
    if desc is None or desc.policy != "files":
        return None
    parsed = parse_file_unit(rel, ref)
    if parsed is None:
        return None
    collection = (
        str(desc.meta["public_name"])
        if isinstance(desc.meta.get("public_name"), str)
        else raw[len("_files__"):]
    )
    file_ref = parsed.file_ref if rel == raw else raw + parsed.file_ref[len(rel):]
    return collection, file_ref, parsed.page


def _step_unit_ref(core: Core, rev: Revision, ref: str) -> str | None:
    if (chunk := parse_chunk(ref)) is not None:
        return chunk.parent_ref
    if (region := parse_region(ref)) is not None:
        return page_ref(region.parent_ref, region.page) if region.page is not None else region.parent_ref
    rel, sep, _ = ref.partition(":")
    if not sep:
        return None
    desc = rev.relations.get(rel)
    if desc is None or desc.policy != "derived" or not any(col == "input_unit_ref" for col, _ in desc.schema):
        return None
    rows = _query_scoped_rows(
        core,
        rev,
        f"SELECT input_unit_ref FROM {duckdb_ref(rel, desc)} WHERE unit_ref = ? LIMIT 1",
        targets=[rel],
        params=[ref],
    )
    if not rows:
        return None
    nxt = rows[0].get("input_unit_ref")
    return nxt if isinstance(nxt, str) and nxt else None


def _resolve_file_unit(core: Core, rev: Revision, ref: str) -> tuple[str, str, int | None]:
    current = ref
    seen: set[str] = set()
    for _ in range(_MAX_UNIT_REF_HOPS + 1):
        if current in seen:
            break
        seen.add(current)
        if (direct := _parse_direct_file_unit(rev, current)) is not None:
            return direct
        nxt = _step_unit_ref(core, rev, current)
        if nxt is None:
            break
        current = nxt
    raise LaceleafError("unknown_ref", f"{ref!r} is not a file or page unit_ref in this bucket")


def _unit_row(bucket: Bucket, ref: str) -> tuple[dict[str, Any] | None, int | None]:
    """The current projected row of the file a file, page, or derived `ref` belongs to, and the page number, if any."""
    with bucket.core._read_rev() as rev:
        # Range requests and page renders share file metadata. Never cache bytes or
        # paths here. _blob_path still checks linked originals on every request.
        key = (rev.revision, ref)
        with bucket._file_rows_lock:
            if key in bucket._file_rows:
                bucket._file_rows.move_to_end(key)
                return bucket._file_rows[key]
        collection, file_ref, page_num = _resolve_file_unit(bucket.core, rev, ref)
        targets = [collection] if collection in rev.relations else None
        rows = _query_scoped_rows(
            bucket.core,
            rev,
            f"SELECT * FROM {duckdb_ref(collection, rev.relations.get(collection))} WHERE unit_ref = {lit(file_ref)} LIMIT 1",
            targets=targets,
        )
    if not rows:
        return None, page_num
    with bucket._file_rows_lock:
        bucket._file_rows[key] = rows[0], page_num
        if len(bucket._file_rows) > 128:
            bucket._file_rows.popitem(last=False)
    return rows[0], page_num


def check_ref_page(ref: str, ref_page: int | None, page: int | None) -> None:
    """Refuse a `page=` that differs from the page a page `ref` already names; a matching one is fine."""
    if ref_page is not None and page is not None and page != ref_page:
        raise LaceleafError(
            "invalid_argument",
            f"ref {ref!r} is page {ref_page}, not page {page}: render page {page} with page {page}'s own unit_ref "
            f"(its page_text row's unit_ref or input_unit_ref), or the file's unit_ref with page={page}",
        )


def _gone(ref: str) -> LaceleafError:
    return LaceleafError("gone", f"{ref!r} is no longer current: its file was replaced or removed")


def bucket_file_path(bucket: Bucket, ref_or_collection: str, file: str | None = None) -> Path:
    """The read-only blob path of a current file or page unit_ref, or of `(collection, logical path)`."""
    if not isinstance(ref_or_collection, str) or not ref_or_collection:
        raise LaceleafError("invalid_argument", "ref_or_collection must be a non-empty string")
    if file is None:
        row, _ = _unit_row(bucket, ref_or_collection)
        if row is None or not row.get("blob"):
            raise _gone(ref_or_collection)
        return _blob_path(bucket, str(row["blob"]))
    if not isinstance(file, str) or not file:
        raise LaceleafError("invalid_argument", "file must be a non-empty logical path string")
    with bucket.core._read_rev() as rev:
        desc = rev.relations.get(ref_or_collection)
        if desc is None or public_kind(desc) != "collection":
            raise LaceleafError("unknown_name", f"there is no file collection named {ref_or_collection!r} in this bucket")
        def lookup(logical: str) -> Path | None:
            rows = _query_scoped_rows(
                bucket.core, rev,
                f"SELECT blob FROM {duckdb_ref(ref_or_collection, desc)} WHERE file = ? AND blob IS NOT NULL LIMIT 1",
                targets=[ref_or_collection], params=[logical],
            )
            return _blob_path(bucket, str(rows[0]["blob"])) if rows else None

        match = lookup(file)
        if match is None:
            with contextlib.suppress(LaceleafError):
                logical = _logical(file)
                if logical != file:
                    match = lookup(logical)
        if match is None:
            raise LaceleafError("unknown_ref", f"{ref_or_collection!r} has no current file {file!r}")
        return match


def bucket_render_page(bucket: Bucket, ref: str | Citation, dpi: int = 150, *, page: int | None = None) -> Path:
    """Render one PDF page to a cached PNG and return its path. A snapshot handle caches outside the bucket."""
    ref_str, cit_page = _extract_render_ref(ref)
    if type(dpi) is not int or not (1 <= dpi <= 600):
        raise LaceleafError("invalid_argument", f"dpi must be an integer between 1 and 600, not {dpi!r}")
    if page is not None and (type(page) is not int or page < 1):
        raise LaceleafError("invalid_argument", f"page must be a positive integer, not {page!r}")
    row, ref_page = _unit_row(bucket, ref_str)
    if page is None and ref_page is None and cit_page is not None:
        page = cit_page
    check_ref_page(ref_str, ref_page, page)
    if ref_page is None and page is None:
        raise LaceleafError("invalid_argument", f"page= is required when rendering file ref {ref_str!r}")
    number = ref_page if ref_page is not None else page
    assert number is not None
    if row is None or not row.get("blob"):
        raise _gone(ref_str)
    if row.get("error"):
        raise LaceleafError("invalid_argument", f"{ref_str!r} could not be rendered: {row['error']}")
    if row.get("page_count") is None or not (1 <= number <= int(row["page_count"])):
        raise LaceleafError("invalid_argument", f"{ref_str!r} has no page {number}")
    cache: Path | None = None
    if getattr(bucket, "_snapshot", None) is not None and getattr(bucket, "_remote", None) is None:
        scratch = getattr(bucket.core, "scratch_dir", None)
        if scratch is not None:
            cache = scratch
        else:
            digest = hashlib.sha256(str(bucket.core.root).encode()).hexdigest()[:16]
            cache = Path(tempfile.gettempdir()) / f"laceleaf-snapshot-{digest}"
    blob = _blob_path(bucket, str(row["blob"]))
    return render_pdf_page_png(bucket.core.root, str(blob), number, dpi, sha=row.get("sha256"), cache=cache)


def _clean_rotation(raw: Any) -> int:
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return 0
    return val if val in (0, 90, 180, 270) else 0


def _clean_word_boxes(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        coords: list[float] = []
        valid = True
        for key in ("x0", "y0", "x1", "y1"):
            val = item.get(key)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                valid = False
                break
            num = float(val)
            if not math.isfinite(num):
                valid = False
                break
            coords.append(max(0.0, min(1.0, num)))
        if not valid:
            continue
        x0, y0, x1, y1 = coords
        if x0 < x1 and y0 < y1:
            out.append({"text": text, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    return out


def _embedded_page_words(blob_path: str, page_num: int) -> list[dict[str, Any]]:
    try:
        words, _, _ = extract_page_embedded_words(blob_path, page_num)
    except Exception:
        return []
    return _clean_word_boxes(words)


def _query_page_text_relation(
    core: Core,
    rev: Revision,
    name: str,
    refs: Sequence[str],
) -> dict[str, Any] | None:
    desc = rev.relations.get(name)
    if desc is None:
        return None
    col_set = {c for c, _ in desc.schema}
    wanted = [c for c in ("method", "words", "lines", "rotation", "needs_ocr") if c in col_set]
    if not wanted:
        return None
    placeholders = ", ".join("?" for _ in refs)
    cols_sql = ", ".join(q(c) for c in wanted)
    rows = _query_scoped_rows(
        core,
        rev,
        f"SELECT {cols_sql} FROM {duckdb_ref(name, desc)} WHERE input_unit_ref IN ({placeholders}) LIMIT 1",
        targets=[name],
        params=list(refs),
    )
    return rows[0] if rows else None


def _prioritize_names(names: Sequence[str], preferred: Sequence[str | None]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    name_set = set(names)
    for item in preferred:
        if item and item in name_set and item not in seen:
            ordered.append(item)
            seen.add(item)
    for item in sorted(names):
        if item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


def _resolve_page_text_target(
    bucket: Bucket,
    unit_ref: str,
    page: int | None,
) -> tuple[str, bool, int | None, list[str]]:
    if not isinstance(unit_ref, str) or not unit_ref:
        raise LaceleafError("invalid_argument", "unit_ref must be a non-empty string")
    if page is not None and (type(page) is not int or page < 1):
        raise LaceleafError("invalid_argument", f"page must be a positive integer, not {page!r}")
    row, ref_page = _unit_row(bucket, unit_ref)
    if row is None or not row.get("blob"):
        raise _gone(unit_ref)
    if row.get("error"):
        raise LaceleafError("invalid_argument", f"{unit_ref!r} could not be read: {row['error']}")
    blob_name = str(row["blob"])
    if getattr(bucket, "_remote", None) is None:
        blobs.check_linked(bucket.core.root / "blobs" / blob_name)
    is_image = row.get("kind") == "image" or Path(blob_name).suffix.lower() in blobs.IMAGE_SUFFIXES
    if is_image:
        if ref_page is not None or page is not None:
            raise LaceleafError("invalid_argument", f"{unit_ref!r} is an image file and does not take page=")
        page_num: int | None = None
        canonical_ref = str(row["unit_ref"])
    else:
        if row.get("page_count") is None:
            raise LaceleafError("invalid_argument", f"{unit_ref!r} is not a renderable PDF or image surface")
        check_ref_page(unit_ref, ref_page, page)
        page_num = ref_page if ref_page is not None else page
        if page_num is None:
            raise LaceleafError("invalid_argument", f"page= is required for PDF ref {unit_ref!r}")
        if not (1 <= page_num <= int(row["page_count"])):
            raise LaceleafError("invalid_argument", f"{unit_ref!r} has no page {page_num}")
        canonical_ref = page_ref(str(row["unit_ref"]), page_num)
    ref_candidates = [canonical_ref]
    if canonical_ref.startswith("_files__"):
        ref_candidates.append(canonical_ref[len("_files__") :])
    return blob_name, is_image, page_num, ref_candidates


def _classify_page_text_relations(
    rev: Revision,
    preferred_rel: str | None,
    is_image: bool,
) -> tuple[list[str], list[str], list[str]]:
    ocr_candidates: list[str] = []
    emb_candidates: list[str] = []
    view_candidates: list[str] = []
    for name, desc in rev.relations.items():
        if desc.meta.get("internal") or name.startswith("_"):
            continue
        cols = {c for c, _ in desc.schema}
        if "input_unit_ref" not in cols or not ({"words", "lines"} & cols):
            continue
        if desc.policy in ("derived", "keyed"):
            if "method" in cols or "rotation" in cols or "lines" in cols:
                ocr_candidates.append(name)
            elif not is_image and "words" in cols:
                emb_candidates.append(name)
        elif desc.policy == "view" and name == "page_text":
            view_candidates.append(name)
    ocr_order = _prioritize_names(ocr_candidates, (preferred_rel, "page_text_images_ocr" if is_image else "page_text_ocr"))
    emb_order = _prioritize_names(emb_candidates, (preferred_rel, "page_text_embedded"))
    return ocr_order, emb_order, view_candidates


def _lookup_stored_page_text(
    bucket: Bucket,
    ref_candidates: Sequence[str],
    preferred_rel: str | None,
    is_image: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    ocr_row: dict[str, Any] | None = None
    emb_row: dict[str, Any] | None = None
    view_row: dict[str, Any] | None = None
    with bucket.core._read_rev() as rev:
        ocr_order, emb_order, view_candidates = _classify_page_text_relations(rev, preferred_rel, is_image)
        for rel_name in ocr_order:
            found = _query_page_text_relation(bucket.core, rev, rel_name, ref_candidates)
            if found is None:
                continue
            ocr_row = found
            if _clean_word_boxes(found.get("words")) or _clean_word_boxes(found.get("lines")):
                break
        for rel_name in emb_order:
            found = _query_page_text_relation(bucket.core, rev, rel_name, ref_candidates)
            if found is None:
                continue
            emb_row = found
            if _clean_word_boxes(found.get("words")):
                break
        has_ocr = bool(ocr_row and (_clean_word_boxes(ocr_row.get("words")) or _clean_word_boxes(ocr_row.get("lines"))))
        has_emb = bool(emb_row and _clean_word_boxes(emb_row.get("words")))
        if view_candidates and not has_ocr and not has_emb:
            for rel_name in view_candidates:
                found = _query_page_text_relation(bucket.core, rev, rel_name, ref_candidates)
                if found is not None:
                    view_row = found
                    break
    return ocr_row, emb_row, view_row


def _payload_from_ocr_row(
    bucket: Bucket,
    ocr_row: Mapping[str, Any],
    emb_row: Mapping[str, Any] | None,
    *,
    blob_name: str,
    is_image: bool,
    page_num: int | None,
) -> dict[str, Any] | None:
    ocr_words = _clean_word_boxes(ocr_row.get("words"))
    ocr_lines = _clean_word_boxes(ocr_row.get("lines"))
    if not (ocr_words or ocr_lines):
        return None
    method = str(ocr_row.get("method") or "")
    rotation = _clean_rotation(ocr_row.get("rotation"))
    if method == "embedded":
        return {"words": ocr_words or ocr_lines, "source": "embedded", "rotation": rotation}
    if method.startswith("embedded+ocr:"):
        emb_words = _clean_word_boxes(emb_row.get("words")) if emb_row is not None else []
        if not emb_words and not is_image and page_num is not None and ocr_words:
            emb_words = _embedded_page_words(str(_blob_path(bucket, blob_name)), page_num)
        words = [*emb_words, *ocr_words] if (emb_words and ocr_words) else (ocr_lines or ocr_words)
        return {"words": words, "source": "ocr", "rotation": rotation}
    return {"words": ocr_words or ocr_lines, "source": "ocr", "rotation": rotation}


def bucket_page_text(bucket: Bucket, unit_ref: str, *, page: int | None = None) -> dict[str, Any]:
    """Return normalized word boxes, source (`embedded`|`ocr`|`none`), and rotation for one page or image surface."""
    blob_name, is_image, page_num, ref_candidates = _resolve_page_text_target(bucket, unit_ref, page)
    preferred_rel = unit_ref.partition(":")[0] if ":" in unit_ref else None
    ocr_row, emb_row, view_row = _lookup_stored_page_text(bucket, ref_candidates, preferred_rel, is_image)

    if ocr_row is not None:
        payload = _payload_from_ocr_row(
            bucket, ocr_row, emb_row, blob_name=blob_name, is_image=is_image, page_num=page_num,
        )
        if payload is not None:
            return payload

    if view_row is not None:
        v_words = _clean_word_boxes(view_row.get("words")) or _clean_word_boxes(view_row.get("lines"))
        if v_words:
            source = "embedded" if str(view_row.get("method") or "") == "embedded" else "ocr"
            return {"words": v_words, "source": source, "rotation": _clean_rotation(view_row.get("rotation"))}

    if emb_row is not None:
        emb_words = _clean_word_boxes(emb_row.get("words"))
        return {"words": emb_words, "source": "embedded" if emb_words else "none", "rotation": 0}

    if is_image or page_num is None:
        return {"words": [], "source": "none", "rotation": 0}

    words = _embedded_page_words(str(_blob_path(bucket, blob_name)), page_num)
    return {"words": words, "source": "embedded" if words else "none", "rotation": 0}
