"""Free-space-aware LRU cleanup and ETag-safe recency tracking for regenerable caches."""
from __future__ import annotations

import math
import os
import shutil
import stat
import threading
import time
from pathlib import Path
from weakref import WeakValueDictionary

from .shards import objects

DEFAULT_MIN_FREE_FRACTION: float = 0.05
DEFAULT_MIN_EVICT_AGE_SECONDS: float = 60.0
ATIME_TOUCH_INTERVAL_NS: int = 60 * 1_000_000_000
_FREE_HYSTERESIS_MULTIPLIER: float = 1.2
_MAX_BYTES_LOW_WATER_FRACTION: float = 0.8

_ENV_MIN_FREE_FRACTION = "LACELEAF_CACHE_MIN_FREE_FRACTION"
_ENV_MIN_FREE_BYTES = "LACELEAF_CACHE_MIN_FREE_BYTES"
_ENV_MAX_BYTES = "LACELEAF_CACHE_MAX_BYTES"
_ENV_MIN_AGE_SECONDS = "LACELEAF_CACHE_MIN_AGE_SECONDS"

_CACHE_SUBDIRS: tuple[str, ...] = ("pages", "peaks", "crops")

_EVICT_GUARD = threading.Lock()
_EVICT_LOCKS: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()
_CAP_ESTIMATES: dict[str, int] = {}
_MAX_ESTIMATE_ROOTS = 256


def _evict_lock(cache_root: Path) -> threading.Lock:
    key = str(cache_root.resolve())
    with _EVICT_GUARD:
        lock = _EVICT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _EVICT_LOCKS[key] = lock
        return lock


def _is_real_dir(path: Path) -> bool:
    """Return True only when `path` is a real directory, never following symlinks."""
    try:
        return stat.S_ISDIR(path.lstat().st_mode)
    except OSError:
        return False


def _parse_env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        val = int(raw.strip())
    except ValueError:
        return None
    return val if val >= 0 else None


def _parse_env_fraction(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    return val if math.isfinite(val) and 0.0 <= val < 1.0 else None


def _parse_env_nonneg_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _min_evict_age_ns() -> int:
    env_age = _parse_env_nonneg_float(_ENV_MIN_AGE_SECONDS)
    seconds = DEFAULT_MIN_EVICT_AGE_SECONDS if env_age is None else env_age
    return int(seconds * 1_000_000_000)


def _min_free_threshold(total_bytes: int) -> int:
    env_bytes = _parse_env_int(_ENV_MIN_FREE_BYTES)
    env_frac = _parse_env_fraction(_ENV_MIN_FREE_FRACTION)
    if env_bytes is None and env_frac is None:
        return int(total_bytes * DEFAULT_MIN_FREE_FRACTION)
    if env_bytes is not None and env_frac is None:
        return env_bytes
    if env_bytes is None and env_frac is not None:
        return int(total_bytes * env_frac)
    assert env_bytes is not None and env_frac is not None
    return max(env_bytes, int(total_bytes * env_frac))


def touch_atime(path: Path, st: os.stat_result | None = None) -> None:
    """Update only `st_atime_ns` on a cache hit (throttled to 60s), preserving `st_mtime_ns` for ETags."""
    try:
        if st is None:
            st = path.stat()
        now_ns = time.time_ns()
        if now_ns - st.st_atime_ns < ATIME_TOUCH_INTERVAL_NS:
            return
        os.utime(path, ns=(now_ns, st.st_mtime_ns))
    except OSError:
        pass


def _exclude_identity(exclude: Path | None) -> tuple[int, int] | None:
    if exclude is None:
        return None
    try:
        ex_st = exclude.lstat()
    except OSError:
        return None
    return (ex_st.st_dev, ex_st.st_ino)


def _protected_roots(cache_root: Path, root_resolved: Path) -> tuple[Path, ...]:
    roots: list[Path] = []
    for name in ("blobs", "parts"):
        candidate = root_resolved / name
        if candidate not in roots:
            roots.append(candidate)
        try:
            resolved = (cache_root / name).resolve()
        except OSError:
            continue
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _is_within_any(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(path.is_relative_to(root) for root in roots)


def _resolve_cache_base(cache_root: Path) -> tuple[Path, tuple[Path, ...]] | None:
    """Resolve `<cache_root>/cache` (allowing an external symlinked cache dir) unless inside `blobs`/`parts`."""
    cache_base = cache_root / "cache"
    try:
        if not cache_base.is_dir():
            return None
        root_resolved = cache_root.resolve()
        cache_resolved = cache_base.resolve()
    except OSError:
        return None
    protected = _protected_roots(cache_root, root_resolved)
    if _is_within_any(cache_resolved, protected):
        return None
    return cache_resolved, protected


def _resolve_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    try:
        return path.resolve()
    except OSError:
        return None


def _is_excluded(
    item: Path,
    item_resolved: Path,
    st: os.stat_result,
    exclude: Path | None,
    exclude_id: tuple[int, int] | None,
    exclude_resolved: Path | None,
) -> bool:
    return (
        (exclude_id is not None and (st.st_dev, st.st_ino) == exclude_id)
        or (exclude is not None and item == exclude)
        or (exclude_resolved is not None and item_resolved == exclude_resolved)
    )


def _scan_cache_subdir(
    directory: Path,
    cache_resolved: Path,
    protected: tuple[Path, ...],
    *,
    exclude: Path | None,
    exclude_id: tuple[int, int] | None,
    exclude_resolved: Path | None,
    now_ns: int,
    min_age_ns: int,
    entries: list[tuple[int, int, Path]],
) -> int:
    if not _is_real_dir(directory):
        return 0
    dir_resolved = _resolve_path(directory)
    if dir_resolved is None or not dir_resolved.is_relative_to(cache_resolved) or _is_within_any(dir_resolved, protected):
        return 0
    try:
        items = list(objects(directory))
    except OSError:
        return 0
    subdir_bytes = 0
    for item in items:
        if item.name.startswith("."):
            continue
        try:
            st = item.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        item_resolved = _resolve_path(item)
        if item_resolved is None or not item_resolved.is_relative_to(dir_resolved) or _is_within_any(item_resolved, protected):
            continue
        subdir_bytes += st.st_size
        if _is_excluded(item, item_resolved, st, exclude, exclude_id, exclude_resolved):
            continue
        lru_ns = max(st.st_atime_ns, st.st_mtime_ns)
        if min_age_ns > 0 and (now_ns - lru_ns) < min_age_ns:
            continue
        entries.append((lru_ns, st.st_size, item))
    return subdir_bytes


def _scan_cache_entries(
    cache_root: Path,
    exclude: Path | None,
) -> tuple[list[tuple[int, int, Path]], int]:
    """Collect `(lru_ns, size, path)` for evictable regular files under `cache/{pages,peaks,crops}` and total cache bytes."""
    entries: list[tuple[int, int, Path]] = []
    resolved_info = _resolve_cache_base(cache_root)
    if resolved_info is None:
        return entries, 0
    cache_resolved, protected = resolved_info
    exclude_id = _exclude_identity(exclude)
    exclude_resolved = _resolve_path(exclude)
    now_ns = time.time_ns()
    min_age_ns = _min_evict_age_ns()
    total_cache_bytes = 0
    for subdir in _CACHE_SUBDIRS:
        total_cache_bytes += _scan_cache_subdir(
            cache_resolved / subdir,
            cache_resolved,
            protected,
            exclude=exclude,
            exclude_id=exclude_id,
            exclude_resolved=exclude_resolved,
            now_ns=now_ns,
            min_age_ns=min_age_ns,
            entries=entries,
        )
    return entries, total_cache_bytes


def _unlink_oldest(entries: list[tuple[int, int, Path]], bytes_needed: int) -> tuple[int, int]:
    entries.sort(key=lambda entry: (entry[0], str(entry[2])))
    freed = 0
    evicted = 0
    for _, size, path in entries:
        if freed >= bytes_needed:
            break
        try:
            path.unlink()
        except OSError:
            continue
        freed += size
        evicted += 1
    return evicted, freed


def _exclude_size(exclude: Path | None) -> int | None:
    if exclude is None:
        return None
    try:
        st = exclude.lstat()
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None


def _set_cap_estimate(root_key: str, total_bytes: int) -> None:
    with _EVICT_GUARD:
        if len(_CAP_ESTIMATES) >= _MAX_ESTIMATE_ROOTS and root_key not in _CAP_ESTIMATES:
            _CAP_ESTIMATES.pop(next(iter(_CAP_ESTIMATES)))
        _CAP_ESTIMATES[root_key] = max(0, total_bytes)


def maybe_evict(cache_root: Path, *, exclude: Path | None = None) -> int:
    """Evict oldest regenerable entries across `<cache_root>/cache/{pages,peaks,crops}` when free space or cap requires it.

    Allows `<cache_root>/cache` itself to be a symlink to an external cache directory (outside `blobs`/`parts`),
    while requiring `pages`/`peaks`/`crops` to be real subdirectories contained inside it. Skips dotfiles, symlinks,
    `exclude`, and files touched within `LACELEAF_CACHE_MIN_AGE_SECONDS` (default 60s). Returns the number of
    evicted files. Performs no directory walk when free space is above threshold and `LACELEAF_CACHE_MAX_BYTES`
    is unset (or estimated cache size stays within `LACELEAF_CACHE_MAX_BYTES`).
    """
    max_bytes = _parse_env_int(_ENV_MAX_BYTES)
    cache_base = cache_root / "cache"
    usage_target = cache_base if cache_base.is_dir() else cache_root
    try:
        usage = shutil.disk_usage(usage_target)
    except OSError:
        return 0
    min_free = _min_free_threshold(usage.total)
    free_triggered = min_free > 0 and usage.free < min_free
    if not free_triggered and max_bytes is None:
        return 0

    root_key = str(cache_root.resolve())
    if not free_triggered and max_bytes is not None:
        added = _exclude_size(exclude)
        if added is not None:
            with _EVICT_GUARD:
                est = _CAP_ESTIMATES.get(root_key)
                if est is not None and est + added <= max_bytes:
                    _CAP_ESTIMATES[root_key] = est + added
                    return 0

    lock = _evict_lock(cache_root)
    if not lock.acquire(blocking=False):
        return 0
    try:
        entries, total_cache_bytes = _scan_cache_entries(cache_root, exclude)
        need_for_free = 0
        if free_triggered:
            target_free = min(usage.total, int(math.ceil(min_free * _FREE_HYSTERESIS_MULTIPLIER)))
            need_for_free = max(0, target_free - usage.free)
        need_for_cap = 0
        if max_bytes is not None and total_cache_bytes > max_bytes:
            need_for_cap = max(0, total_cache_bytes - int(max_bytes * _MAX_BYTES_LOW_WATER_FRACTION))
        bytes_needed = max(need_for_free, need_for_cap)
        if bytes_needed <= 0 or not entries:
            _set_cap_estimate(root_key, total_cache_bytes)
            return 0
        evicted, freed = _unlink_oldest(entries, bytes_needed)
        _set_cap_estimate(root_key, total_cache_bytes - freed)
        return evicted
    finally:
        lock.release()
