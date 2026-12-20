"""Waveform peak extraction and on-disk multi-resolution binary (TPK1) caching."""
from __future__ import annotations

import array
import hashlib
import math
import os
import struct
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from ..errors import LaceleafError
from ..storage import disk_cache as _cache
from ..storage.shards import object_path, object_root
from .formats import container_duration, import_av, open_av_stream

DEFAULT_PEAKS_PER_SECOND: float = 10.0
MIN_PEAKS_PER_SECOND: float = 0.1
MAX_PEAKS_PER_SECOND: float = 100.0
MAX_PEAKS_BINS: int = 200_000

_TPK_MAGIC: bytes = b"TPK1"
_TPK_VERSION: int = 1
_TPK_HEADER = struct.Struct("<4sHHdII")  # 24 bytes: magic, version, num_levels, duration, base_group, flags
_TPK_LEVEL = struct.Struct("<II")  # 8 bytes: count, byte_offset
_TPK_MIN_PYRAMID_LEN: int = 1024
_TPK_MAX_LEVELS: int = 32

_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_PEAKS_CACHE_GUARD = threading.Lock()
_PEAKS_CACHE_LOCKS: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()


@dataclass(frozen=True, slots=True)
class PeaksHeader:
    """Parsed header and level directory for a cached TPK1 waveform file."""

    duration: float
    base_group: int
    levels: tuple[tuple[int, int], ...]
    stat: os.stat_result


def _peaks_cache_lock(key: str) -> threading.Lock:
    with _PEAKS_CACHE_GUARD:
        lock = _PEAKS_CACHE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PEAKS_CACHE_LOCKS[key] = lock
        return lock


def validate_peak_options(bins: Any, per_second: Any = DEFAULT_PEAKS_PER_SECOND) -> tuple[int | None, float]:
    """Validate waveform peak options (`bins` and `per_second`) and return `(bins, float(per_second))`."""
    if bins is not None and (type(bins) is not int or not 1 <= bins <= MAX_PEAKS_BINS):
        raise LaceleafError(
            "invalid_argument",
            f"bins must be an integer between 1 and {MAX_PEAKS_BINS}, or None, not {bins!r}",
        )
    val = math.nan if isinstance(per_second, bool) or not isinstance(per_second, (int, float)) else float(per_second)
    if not math.isfinite(val) or not MIN_PEAKS_PER_SECOND <= val <= MAX_PEAKS_PER_SECOND:
        raise LaceleafError(
            "invalid_argument",
            f"per_second must be a finite number between {MIN_PEAKS_PER_SECOND} and {MAX_PEAKS_PER_SECOND}, not {per_second!r}",
        )
    return bins, val


def resolve_target_bins(duration: float, *, bins: int | None, per_second: float) -> int:
    """Resolve the exact requested bin count from `duration` and validated `(bins, per_second)`."""
    return bins if bins is not None else max(1, min(MAX_PEAKS_BINS, round(duration * per_second)))


def _reduce_and_normalize_peaks(env: Any, target_bins: int) -> list[float]:
    """Reduce a 10 ms RMS envelope to `target_bins`, soft-normalize by p99 (fallback max), and round to 3 decimals."""
    import numpy as np

    clean = np.maximum(np.nan_to_num(env, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    n = len(clean)
    if n == target_bins:
        binned = clean.astype(np.float64, copy=False)
    elif n < target_bins:
        binned = np.interp(np.linspace(0.0, n - 1, target_bins), np.arange(n, dtype=np.float64), clean)
    else:
        edges = np.linspace(0, n, target_bins + 1, dtype=np.int64)
        binned = np.sqrt(np.add.reduceat(np.square(clean, dtype=np.float64), edges[:-1]) / np.diff(edges))
    scale = float(np.percentile(binned, 99)) if len(binned) else 0.0
    if scale <= 0.0 and len(binned):
        scale = float(binned.max())
    norm = np.clip(binned / scale, 0.0, 1.0) if scale > 0.0 else np.zeros_like(binned)
    return [round(float(v), 3) for v in norm]


def _iter_mono_float32(container: Any, stream: Any, av: Any) -> Iterator[tuple[Any, int]]:
    """Yield `(mono_float32, sample_rate)` chunks via `fltp` fast path with lazy resampler fallback."""
    resampler: Any = None
    rate = int(stream.rate or 0)
    for frame in container.decode(stream):
        rate = rate or int(frame.sample_rate or 0)
        if resampler is None and frame.format.name == "fltp":
            raw = frame.to_ndarray()
            yield (raw if raw.ndim == 1 else (raw[0] if raw.shape[0] == 1 else raw.mean(axis=0))), rate
            continue
        if resampler is None:
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono")
        for r in resampler.resample(frame):
            arr = r.to_ndarray()
            yield (arr[0] if arr.ndim > 1 else arr), rate
    for r in resampler.resample(None) if resampler is not None else ():
        arr = r.to_ndarray()
        yield (arr[0] if arr.ndim > 1 else arr), rate


def _drain_rms_envelope(
    buf: list[Any], win: int, env: array.array[float], *, final: bool, np: Any, has_prior: bool = False
) -> tuple[list[Any], int]:
    merged = buf[0] if len(buf) == 1 else np.concatenate(buf)
    n_full = len(merged) // win
    if n_full:
        blocks = merged[: n_full * win].reshape(n_full, win)
        rms = np.sqrt(np.mean(blocks * blocks, axis=1, dtype=np.float32))
        env.frombytes(rms.astype(np.float32, copy=False).tobytes())
    rem = merged[n_full * win :]
    if final:
        if len(rem) and (not (env or has_prior) or len(rem) * 2 >= win):
            env.append(float(np.sqrt(np.mean(rem * rem, dtype=np.float64))))
        return [], 0
    return ([rem], len(rem)) if len(rem) else ([], 0)


_ENVELOPE_MAX_LEN = 4 * MAX_PEAKS_BINS


class _BoundedEnvelope:
    """RMS envelope that stays under `max_len` entries however long the media is.

    Each entry starts as one 10 ms window. When the envelope fills, adjacent pairs merge (RMS of the pair) and every
    later entry covers twice as many windows. With the default cap a 100-hour file holds no more entries than a
    2-hour one, and at least twice `MAX_PEAKS_BINS`, so the reduction to bins never runs short. Files under about
    2 hours never merge, so their peaks are unchanged.
    """

    def __init__(self, np: Any, max_len: int = _ENVELOPE_MAX_LEN) -> None:
        self._np = np
        self._max_len = max(2, max_len - max_len % 2)
        self._env = array.array("f")
        self._group = 1  # 10 ms windows per entry
        self._pending = np.zeros(0, dtype=np.float32)  # windows not yet filling a whole entry

    def add(self, fine: array.array[float]) -> None:
        np = self._np
        vals = np.frombuffer(fine, dtype=np.float32) if len(fine) else np.zeros(0, dtype=np.float32)
        if self._group > 1:
            vals = np.concatenate([self._pending, vals])
            whole = len(vals) - len(vals) % self._group
            self._pending = vals[whole:].copy()
            vals = np.sqrt(np.mean(np.square(vals[:whole].reshape(-1, self._group)), axis=1, dtype=np.float32))
        self._env.frombytes(vals.astype(np.float32, copy=False).tobytes())
        while len(self._env) >= self._max_len:
            self._halve()

    def _halve(self) -> None:
        np = self._np
        cur = np.frombuffer(self._env, dtype=np.float32)
        even = len(cur) - len(cur) % 2
        merged = np.sqrt((np.square(cur[0:even:2]) + np.square(cur[1:even:2])) / 2.0).astype(np.float32)
        # An unpaired last entry goes back to window scale, where it equals `group` windows of the same value.
        carry = np.full(self._group, cur[-1], dtype=np.float32) if even < len(cur) else np.zeros(0, dtype=np.float32)
        self._pending = np.concatenate([carry, self._pending])
        self._env = array.array("f")
        self._env.frombytes(merged.tobytes())
        self._group *= 2

    def finish(self) -> Any:
        np = self._np
        out = np.frombuffer(self._env, dtype=np.float32)
        if len(self._pending):
            tail = np.float32(np.sqrt(np.mean(np.square(self._pending), dtype=np.float64)))
            out = np.append(out, tail)
        return out

    def __len__(self) -> int:
        return len(self._env) + (1 if len(self._pending) else 0)


def compute_audio_envelope(
    path: str | Path,
    *,
    label: str | None = None,
    fallback_duration: float | None = None,
) -> tuple[float, Any, int] | None:
    """Decode local audio/video via `open_av_stream` into `(raw_duration, float32_envelope, base_group)`."""
    av = import_av()
    import numpy as np

    file_path = Path(path)
    if not file_path.is_file():
        raise LaceleafError("not_found", f"audio file does not exist: {str(path)!r}")
    name = label if label is not None else file_path.name
    env = _BoundedEnvelope(np, _ENVELOPE_MAX_LEN)
    fine: array.array[float] = array.array("f")
    buf: list[Any] = []
    buf_len = total_samples = rate = win = 0
    try:
        with open_av_stream(file_path) as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is None:
                return None
            for chunk, chunk_rate in _iter_mono_float32(container, audio_stream, av):
                if not len(chunk):
                    continue
                rate = chunk_rate or rate
                win = win or max(1, round((rate or 16000) * 0.01))
                total_samples += len(chunk)
                buf.append(chunk)
                buf_len += len(chunk)
                if buf_len >= win * 128:
                    buf, buf_len = _drain_rms_envelope(buf, win, fine, final=False, np=np)
                    env.add(fine)
                    fine = array.array("f")
            if buf:
                _drain_rms_envelope(buf, win, fine, final=True, np=np, has_prior=len(env) > 0)
            env.add(fine)
            if not len(env):
                return None
            if total_samples > 0 and rate > 0:
                duration = total_samples / rate
            elif fallback_duration is not None and fallback_duration > 0.0:
                duration = float(fallback_duration)
            else:
                duration = container_duration(container, name)
    except LaceleafError:
        raise
    except (OSError, ValueError, av.error.FFmpegError) as exc:
        raise LaceleafError("unreadable_media", f"{name}: could not decode audio ({exc})") from exc
    return float(duration), env.finish(), env._group


def compute_audio_peaks(
    path: str | Path,
    *,
    bins: int | None = None,
    per_second: float = DEFAULT_PEAKS_PER_SECOND,
    label: str | None = None,
    fallback_duration: float | None = None,
) -> tuple[float, list[float]] | None:
    """Decode local audio/video via `open_av_stream` into a 10 ms RMS envelope and normalize to `target_bins`."""
    bins, per_second = validate_peak_options(bins, per_second)
    computed = compute_audio_envelope(path, label=label, fallback_duration=fallback_duration)
    if computed is None:
        return None
    duration, env_arr, _ = computed
    target_bins = resolve_target_bins(duration, bins=bins, per_second=per_second)
    return round(duration, 3), _reduce_and_normalize_peaks(env_arr, target_bins)


def _peaks_cache_key(root: Path, blob_path: Path, *, sha: str | None) -> str:
    if isinstance(sha, str) and len(sha) == 64 and all(ch in _HEX_CHARS for ch in sha):
        return sha.lower()
    if (
        object_root(blob_path) == root / "blobs"
        and len(blob_path.stem) == 64
        and all(ch in _HEX_CHARS for ch in blob_path.stem)
    ):
        return blob_path.stem.lower()
    resolved = blob_path.resolve()
    try:
        st = resolved.stat()
    except OSError as exc:
        raise LaceleafError("not_found", f"file is not readable: {exc}") from exc
    return hashlib.sha256(f"{resolved}\0{st.st_mtime_ns}\0{st.st_size}".encode()).hexdigest()


def _build_pyramid(level0: Any) -> list[Any]:
    """Build exact 4x RMS pyramid levels (`<f4`) while `len >= 1024` and divisible by 4."""
    import numpy as np

    clean = np.maximum(np.nan_to_num(level0, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    l0 = np.ascontiguousarray(clean, dtype="<f4")
    levels = [l0]
    cur_f64 = l0.astype(np.float64)
    while len(cur_f64) >= _TPK_MIN_PYRAMID_LEN and len(cur_f64) % 4 == 0 and len(levels) < _TPK_MAX_LEVELS:
        cur_f64 = np.sqrt(np.mean(np.square(cur_f64).reshape(-1, 4), axis=1))
        levels.append(np.ascontiguousarray(cur_f64, dtype="<f4"))
    return levels


def _write_peaks_bin(dest: Path, duration: float, env: Any, base_group: int) -> tuple[tuple[int, int], ...]:
    """Atomically write a TPK1 multi-resolution waveform file to `dest` and return its level table."""
    levels = _build_pyramid(env)
    num_levels = len(levels)
    offset = _TPK_HEADER.size + num_levels * _TPK_LEVEL.size
    levels_meta: list[tuple[int, int]] = []
    table = bytearray()
    for arr in levels:
        count = len(arr)
        levels_meta.append((count, offset))
        table.extend(_TPK_LEVEL.pack(count, offset))
        offset += count * 4
    header = _TPK_HEADER.pack(_TPK_MAGIC, _TPK_VERSION, num_levels, float(duration), int(base_group), 0)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".stage-{os.getpid()}-{threading.get_ident()}-{dest.name}"
    try:
        with tmp.open("wb") as fh:
            fh.write(header)
            fh.write(table)
            for arr in levels:
                fh.write(arr.tobytes())
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return tuple(levels_meta)


def _parse_level_table(
    raw_table: bytes, num_levels: int, header_end: int, file_size: int
) -> tuple[tuple[int, int], ...] | None:
    levels: list[tuple[int, int]] = []
    expected_offset = header_end
    for idx in range(num_levels):
        count, offset = _TPK_LEVEL.unpack_from(raw_table, idx * _TPK_LEVEL.size)
        if count < 1 or offset != expected_offset or offset % 4 != 0:
            return None
        if idx > 0 and levels[idx - 1][0] != count * 4:
            return None
        levels.append((count, offset))
        expected_offset += count * 4
    return tuple(levels) if expected_offset == file_size else None


def _read_peaks_header(path: Path) -> PeaksHeader | None:
    """Validate and parse a TPK1 file's header and level table; return `None` if missing or corrupt."""
    try:
        with path.open("rb") as fh:
            st = os.fstat(fh.fileno())
            raw_hdr = fh.read(_TPK_HEADER.size) if st.st_size >= _TPK_HEADER.size else b""
            if len(raw_hdr) != _TPK_HEADER.size:
                return None
            magic, version, num_levels, duration, base_group, flags = _TPK_HEADER.unpack(raw_hdr)
            if (
                magic != _TPK_MAGIC
                or version != _TPK_VERSION
                or not (1 <= num_levels <= _TPK_MAX_LEVELS)
                or not (math.isfinite(duration) and duration >= 0.0)
                or base_group < 1
                or flags != 0
            ):
                return None
            table_bytes = num_levels * _TPK_LEVEL.size
            header_end = _TPK_HEADER.size + table_bytes
            raw_table = fh.read(table_bytes) if st.st_size >= header_end else b""
            if len(raw_table) != table_bytes:
                return None
    except (OSError, struct.error):
        return None

    levels = _parse_level_table(raw_table, num_levels, header_end, st.st_size)
    if levels is None:
        return None
    return PeaksHeader(duration=duration, base_group=base_group, levels=levels, stat=st)


def _select_level(levels: tuple[tuple[int, int], ...], target_bins: int) -> tuple[int, int]:
    """Pick the coarsest level whose count is an exact multiple of `target_bins`, else Level 0."""
    l0_count = levels[0][0]
    for idx in range(len(levels) - 1, 0, -1):
        count, offset = levels[idx]
        if count >= target_bins and count % target_bins == 0 and l0_count == count * (4**idx):
            return count, offset
    return levels[0]


def read_peaks_from_cache(path: Path, header: PeaksHeader, target_bins: int) -> dict[str, Any] | None:
    """Read the optimal pyramid level from `path` and return `{"duration", "bins", "peaks"}`, or `None` on miss/error."""
    count, offset = _select_level(header.levels, target_bins)
    byte_len = count * 4
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            raw = fh.read(byte_len)
    except OSError:
        return None
    if len(raw) != byte_len:
        return None
    import numpy as np

    arr = np.frombuffer(raw, dtype="<f4")
    peaks = _reduce_and_normalize_peaks(arr, target_bins)
    return {"duration": round(header.duration, 3), "bins": len(peaks), "peaks": peaks}


def ensure_peaks_cache(
    root: Path,
    blob_path: str | Path,
    *,
    sha: str | None = None,
    cache: Path | None = None,
    label: str | None = None,
    fallback_duration: float | None = None,
) -> tuple[Path, PeaksHeader]:
    """Ensure the single TPK1 multi-resolution cache file exists under `<cache>/cache/peaks/` and return `(path, header)`."""
    p = Path(blob_path)
    key_prefix = _peaks_cache_key(root, p, sha=sha)
    cache_root = root if cache is None else cache
    cache_dir = cache_root / "cache" / "peaks"
    dest = object_path(cache_dir, f"{key_prefix}_peaks.bin")
    written = False
    with _peaks_cache_lock(str(dest)):
        header = _read_peaks_header(dest)
        if header is not None:
            _cache.touch_atime(dest, header.stat)
            return dest, header
        resolved = p.resolve()
        computed = compute_audio_envelope(resolved, label=label, fallback_duration=fallback_duration)
        if computed is None:
            target = label if label is not None else p.name
            raise LaceleafError("no_audio", f"{target!r} has no audio stream")
        duration, env_arr, base_group = computed
        levels_meta = _write_peaks_bin(dest, duration, env_arr, base_group)
        st = dest.stat()
        header = PeaksHeader(duration=float(duration), base_group=int(base_group), levels=levels_meta, stat=st)
        written = True
    if written:
        _cache.maybe_evict(cache_root, exclude=dest)
    return dest, header


def render_peaks(
    root: Path,
    blob_path: str | Path,
    *,
    bins: int | None = None,
    per_second: float = DEFAULT_PEAKS_PER_SECOND,
    sha: str | None = None,
    cache: Path | None = None,
    label: str | None = None,
    fallback_duration: float | None = None,
) -> dict[str, Any]:
    """Compute/reuse the cached TPK1 waveform file and return `{"duration", "bins", "peaks"}`."""
    bins, per_second = validate_peak_options(bins, per_second)
    dest, header = ensure_peaks_cache(
        root,
        blob_path,
        sha=sha,
        cache=cache,
        label=label,
        fallback_duration=fallback_duration,
    )
    target_bins = resolve_target_bins(header.duration, bins=bins, per_second=per_second)
    payload = read_peaks_from_cache(dest, header, target_bins)
    if payload is None:
        dest, header = ensure_peaks_cache(
            root,
            blob_path,
            sha=sha,
            cache=cache,
            label=label,
            fallback_duration=fallback_duration,
        )
        target_bins = resolve_target_bins(header.duration, bins=bins, per_second=per_second)
        payload = read_peaks_from_cache(dest, header, target_bins)
    if payload is None:
        target = label if label is not None else Path(blob_path).name
        raise LaceleafError("unreadable_media", f"{target!r}: could not read cached waveform peaks")
    return payload
