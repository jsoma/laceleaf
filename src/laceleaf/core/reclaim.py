"""Garbage collection of unreferenced Parquet parts, blobs, and cached page/peak files."""
from __future__ import annotations

import fcntl
import json
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow.parquet as pq

from ..storage.catalog import RelationDescriptor
from ..storage.graph import ReclaimSummary
from ..storage.shards import objects
from .pool import _close_idle_read_conn
from .scan import dedup_keyed_sql

if TYPE_CHECKING:
    from .engine import Core


@dataclass(slots=True)
class _ReclaimScanState:
    kept_blobs: set[str] = field(default_factory=set)
    kept_shas: set[str] = field(default_factory=set)
    known_file_parts: set[str] = field(default_factory=set)
    known_non_file_parts: set[str] = field(default_factory=set)
    file_descs: list[RelationDescriptor] = field(default_factory=list)
    described_file_part_sets: list[frozenset[str]] = field(default_factory=list)
    raw_file_parts: set[str] = field(default_factory=set)


@contextmanager
def _try_blobs_gc_lock(root: Path, blobs_dir: Path) -> Iterator[bool]:
    if not blobs_dir.exists():
        yield True
        return
    lock_fh = (root / "blobs.lock").open("a+b")
    try:
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        lock_fh.close()


def _collect_accepted_sources(
    desc: RelationDescriptor,
    kept_blobs: set[str],
    kept_shas: set[str],
) -> None:
    raw_accepted = desc.meta.get("accepted_sources")
    if not isinstance(raw_accepted, Mapping):
        return
    for acc_rec in raw_accepted.values():
        if not isinstance(acc_rec, Mapping):
            continue
        b_val = acc_rec.get("blob")
        if b_val:
            kept_blobs.add(str(b_val))
        s_val = acc_rec.get("sha256")
        if s_val:
            kept_shas.add(str(s_val))


def _collect_described_states(
    head_rels: Mapping[str, RelationDescriptor],
    snap_rels_list: Sequence[Mapping[str, RelationDescriptor]],
) -> _ReclaimScanState:
    state = _ReclaimScanState()
    seen_file_states: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    for rel_map in (head_rels, *snap_rels_list):
        for desc in rel_map.values():
            if desc.policy == "files":
                state.known_file_parts.update(desc.parts)
                state_key = (tuple(desc.parts), tuple(desc.keys))
                if desc.parts and state_key not in seen_file_states:
                    seen_file_states.add(state_key)
                    state.file_descs.append(desc)
                    state.described_file_part_sets.append(frozenset(desc.parts))
            else:
                state.known_non_file_parts.update(desc.parts)
            _collect_accepted_sources(desc, state.kept_blobs, state.kept_shas)
    return state


def _collect_live_file_blobs(core: Core, state: _ReclaimScanState) -> bool:
    """Evaluate live (deduplicated, non-deleted) rows per files relation state.

    Tombstoned or overwritten rows in base delta parts should not keep unreferenced blobs or page-cache PNGs alive.
    """
    if not state.file_descs:
        return True
    with core._parquet_cursor() as con:
        for desc in state.file_descs:
            if any(not (core.data_dir / part).is_file() for part in desc.parts):
                return False
            if not desc.keys:
                state.raw_file_parts.update(desc.parts)
                continue
            try:
                sql = f'SELECT "blob", "sha256" FROM {dedup_keyed_sql(core.data_dir, desc.parts, desc.keys)}'
                rows = con.execute(sql).fetchall()
            except Exception:
                return False
            for b, s in rows:
                if b:
                    state.kept_blobs.add(str(b))
                if s:
                    state.kept_shas.add(str(s))
    return True


def _inspect_pin_file(pin_path: Path, state: _ReclaimScanState) -> bool:
    try:
        pin_fh = pin_path.open(encoding="utf-8")
    except FileNotFoundError:
        return True
    except OSError:
        return False
    with pin_fh:
        try:
            fcntl.flock(pin_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                pinned_parts = set(json.load(pin_fh))
            except Exception:
                return False
            for part in pinned_parts & state.known_file_parts:
                if not any(part in dps and dps <= pinned_parts for dps in state.described_file_part_sets):
                    state.raw_file_parts.add(part)
        except OSError:
            return False
    return True


def _collect_active_pin_raw_parts(pins_dir: Path, state: _ReclaimScanState) -> bool:
    """Keep older pinned prefixes of files relations raw so active readers never lose blobs."""
    if not pins_dir.is_dir():
        return True
    try:
        pin_paths = list(pins_dir.iterdir())
    except OSError:
        return False
    return all(_inspect_pin_file(pin_path, state) for pin_path in pin_paths)


def _collect_pin_only_raw_parts(
    data_dir: Path,
    kept_parts: AbstractSet[str],
    state: _ReclaimScanState,
) -> bool:
    """Inspect pin-only parts not described by head or any snapshot; fail closed on any error."""
    for part in kept_parts - state.known_file_parts - state.known_non_file_parts:
        p = data_dir / part
        if not p.is_file():
            return False
        try:
            cols = set(pq.read_schema(p).names)
        except Exception:
            return False
        if {"blob", "sha256"} <= cols:
            state.raw_file_parts.add(part)
    return True


def _collect_raw_part_blobs(data_dir: Path, state: _ReclaimScanState) -> bool:
    for part in state.raw_file_parts:
        p = data_dir / part
        if not p.is_file():
            return False
        try:
            tbl = pq.read_table(p, columns=["blob", "sha256"])
        except Exception:
            return False
        state.kept_blobs.update(str(b) for b in tbl.column("blob").to_pylist() if b)
        state.kept_shas.update(str(s) for s in tbl.column("sha256").to_pylist() if s)
    return True


def _unlink_unreferenced_blobs(blobs_dir: Path, kept_blobs: AbstractSet[str]) -> int:
    if not blobs_dir.exists():
        return 0
    removed = 0
    for item in objects(blobs_dir):
        # A link to a `copy=False` original counts too, even once the original is gone;
        # unlinking it removes the link, never the original.
        if item.name.startswith(".") or not (item.is_file() or item.is_symlink()):
            continue
        if item.relative_to(blobs_dir).as_posix() not in kept_blobs:
            item.unlink(missing_ok=True)
            (item.parent / f".{item.name}.stat").unlink(missing_ok=True)
            removed += 1
    return removed


_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")


def _cache_entry_sha(name: str) -> str | None:
    sha_prefix, sep, _ = name.partition("_")
    if sep:
        return sha_prefix
    stem, dot, _ = name.partition(".")
    if dot and len(stem) == 64 and all(ch in _HEX_CHARS for ch in stem):
        return stem.lower()
    return None


def _unlink_unreferenced_cache(cache_dir: Path, kept_shas: AbstractSet[str]) -> int:
    if not cache_dir.exists():
        return 0
    removed = 0
    for item in objects(cache_dir):
        if item.name.startswith(".") or not item.is_file():
            continue
        sha_prefix = _cache_entry_sha(item.name)
        if sha_prefix is not None and sha_prefix not in kept_shas:
            item.unlink(missing_ok=True)
            removed += 1
    return removed


def _reclaim_blobs_and_pages(
    core: Core,
    kept_parts: set[str],
    head_rels: Mapping[str, RelationDescriptor],
    snap_rels_list: list[Mapping[str, RelationDescriptor]],
) -> tuple[int, int]:
    blobs_dir = core.root / "blobs"
    pages_dir = core.root / "cache" / "pages"
    peaks_dir = core.root / "cache" / "peaks"
    if not blobs_dir.exists() and not pages_dir.exists() and not peaks_dir.exists():
        return 0, 0
    with _try_blobs_gc_lock(core.root, blobs_dir) as acquired:
        if not acquired:
            return 0, 0  # A concurrent file add is placing blobs before committing.
        state = _collect_described_states(head_rels, snap_rels_list)
        if not (
            _collect_live_file_blobs(core, state)
            and _collect_active_pin_raw_parts(core.root / "pins", state)
            and _collect_pin_only_raw_parts(core.data_dir, kept_parts, state)
            and _collect_raw_part_blobs(core.data_dir, state)
        ):
            return 0, 0
        blobs_removed = _unlink_unreferenced_blobs(blobs_dir, state.kept_blobs)
        pages_removed = _unlink_unreferenced_cache(pages_dir, state.kept_shas)
        _unlink_unreferenced_cache(peaks_dir, state.kept_shas)
        return blobs_removed, pages_removed


def reclaim_storage(core: Core) -> ReclaimSummary:
    """Reclaim unreferenced Parquet parts, blobs, and cached page/peak files under catalog pin coordination."""
    _close_idle_read_conn(core._read_lock, core._idle_binds, core._idle_epoch)
    candidates = (
        [p.relative_to(core.data_dir).as_posix() for p in core.data_dir.rglob("*.parquet")]
        if core.data_dir.exists()
        else []
    )
    removed_parts = 0
    removed_blobs = 0
    removed_pages = 0

    def _unlink_part(rel_path: str) -> None:
        nonlocal removed_parts
        target = core.data_dir / rel_path
        if target.exists():
            target.unlink(missing_ok=True)
            removed_parts += 1

    def _on_kept(
        kept_parts: set[str],
        head_rels: Mapping[str, RelationDescriptor],
        snap_rels_list: list[Mapping[str, RelationDescriptor]],
    ) -> None:
        nonlocal removed_blobs, removed_pages
        blobs_removed, pages_removed = _reclaim_blobs_and_pages(core, kept_parts, head_rels, snap_rels_list)
        removed_blobs += blobs_removed
        removed_pages += pages_removed

    core.catalog.reclaim(candidates, unlink=_unlink_part, on_kept=_on_kept)
    return ReclaimSummary(parts=removed_parts, blobs=removed_blobs, pages=removed_pages)
