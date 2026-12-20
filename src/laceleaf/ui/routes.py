"""Framework-agnostic HTTP route dispatcher, URL builders, asset copier, and stdlib/WSGI/ASGI adapters."""
from __future__ import annotations

import asyncio
import contextlib
import csv
import functools
import hashlib
import io
import json
import math
import mimetypes
import os
import re
import shutil
import sqlite3
import threading
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

import duckdb

from .. import offline as offline_mod
from ..citations import PROTECTED_NAMES, is_internal_name
from ..core.engine import duckdb_ref, is_internal_descriptor, parse_relation_name
from ..core.pool import checkout_read_cursor
from ..core.scan import _NoOpWrite
from ..errors import LaceleafError
from ..media.peaks import DEFAULT_PEAKS_PER_SECOND, read_peaks_from_cache, resolve_target_bins, validate_peak_options
from ..pipeline.reviews import REVIEWS, SAMPLES
from ..relation import _json_value, _scrub_duckdb_error
from ..schema import ensure_utf8, q
from ..sources import attach as attach_mod
from ..sources import files as file_sources
from ..storage import disk_cache as _cache
from ..storage import shards as _shards
from ..storage.graph import WriteSummary
from ..storage.row_types import _normalize_key
from . import upload as _upload
from .map_tiles import map_meta, map_points, map_tile

if TYPE_CHECKING:
    from ..bucket import Bucket

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_ASSET_CONTENT_TYPES: dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}
_DEFAULT_DPI = 150
_MIN_DPI = 36
_MAX_DPI = 300
_DEFAULT_CROP_PAD = 0.35
_MAX_CROP_PAD = 2.0
_CHUNK_SIZE = 65536
_MAX_QUERY_RESPONSE_BYTES = 8 * 1024 * 1024
_DEFAULT_QUERY_LIMIT = 500
_MIN_QUERY_LIMIT = 1
_MAX_QUERY_LIMIT = 5000
_DEFAULT_EXPORT_LIMIT = 50_000
_MIN_EXPORT_LIMIT = 1
_MAX_EXPORT_LIMIT = 200_000
_DEFAULT_QUERY_TIMEOUT = 10.0
_MAX_MUTATION_OPS = 500
_CSV_FILENAME_BAD_RE = re.compile(r"[^A-Za-z0-9._-]+")
_REVIEW_REQUEST_KEYS = frozenset({"layer", "target", "verdict", "aspect", "note", "reviewer", "sample"})
_INT_KEY_TYPES = frozenset({
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "INT",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
})
_FLOAT_KEY_TYPES = frozenset({"FLOAT", "DOUBLE", "REAL"})
_NOT_FOUND_CODES = frozenset({"not_found", "unknown_ref", "unknown_name"})
_DIGITS_RE = re.compile(r"^[0-9]+$")
_TRUE_VALUES = frozenset({"1", "true", "yes"})
_FALSE_VALUES = frozenset({"0", "false", "no"})
_SAFE_INLINE_MIME_TYPES = frozenset({
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "image/avif",
    "image/bmp",
    "image/tiff",
    "text/plain",
})


@dataclass(frozen=True)
class Response:
    """Framework-agnostic HTTP response with optional ranged file streaming."""

    status: int
    headers: tuple[tuple[str, str], ...]
    body: bytes = b""
    file_path: Path | None = None
    byte_range: tuple[int, int] | None = None

    def iter_chunks(self, chunk_size: int = _CHUNK_SIZE) -> Generator[bytes, None, None]:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.file_path is None:
            if self.body:
                yield self.body
            return
        with self.file_path.open("rb") as fh:
            if self.byte_range is None:
                while chunk := fh.read(chunk_size):
                    yield chunk
                return
            start, end = self.byte_range
            fh.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = fh.read(min(chunk_size, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    def to_bytes(self) -> bytes:
        if self.file_path is None:
            return self.body
        return b"".join(self.iter_chunks())


# ---------------------------------------------------------------------------
# Assets & URL builders
# ---------------------------------------------------------------------------


@functools.cache
def asset_names() -> tuple[str, ...]:
    """Sorted filenames of bundled zero-build UI assets."""
    if not _ASSETS_DIR.is_dir():
        return ()
    return tuple(sorted(p.name for p in _ASSETS_DIR.iterdir() if p.is_file() and not p.name.startswith(".")))


def copy_assets(
    dest: str | Path,
    *,
    force: bool = False,
    names: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Copy bundled UI assets into `dest`. Existing files are kept unless `force=True`."""
    available = set(asset_names())
    selected = tuple(available if names is None else names)
    for name in selected:
        if name not in available:
            raise LaceleafError("not_found", f"unknown UI asset: {name!r}")
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    skipped: list[str] = []
    for name in sorted(selected):
        target = root / name
        if target.exists() and not force:
            skipped.append(name)
            continue
        shutil.copyfile(_ASSETS_DIR / name, target)
        copied.append(name)
    return {"dest": str(root.resolve()), "copied": copied, "skipped": skipped}


def _clean_prefix(prefix: str) -> str:
    stripped = prefix.strip().strip("/")
    return f"/{stripped}" if stripped else ""


def page_url(
    unit_ref_or_surface: str | Mapping[str, Any],
    *,
    page: int | None = None,
    dpi: int = _DEFAULT_DPI,
    prefix: str = "/laceleaf",
) -> str:
    """Build a page-image route URL from a `unit_ref` or a `Citation.to_dict()['surface']` dict."""
    if isinstance(unit_ref_or_surface, Mapping):
        raw_ref = unit_ref_or_surface.get("unit_ref")
        if not isinstance(raw_ref, str) or not raw_ref:
            raise LaceleafError("invalid_argument", "surface must include a non-empty 'unit_ref'")
        unit_ref = raw_ref
        if page is None:
            raw_page = unit_ref_or_surface.get("page")
            if isinstance(raw_page, int) and not isinstance(raw_page, bool):
                page = raw_page
    elif isinstance(unit_ref_or_surface, str) and unit_ref_or_surface:
        unit_ref = unit_ref_or_surface
    else:
        raise LaceleafError("invalid_argument", "unit_ref must be a non-empty string or surface mapping")
    if type(dpi) is not int or not (_MIN_DPI <= dpi <= _MAX_DPI):
        raise LaceleafError("invalid_argument", f"dpi must be an integer between {_MIN_DPI} and {_MAX_DPI}, not {dpi!r}")
    if page is not None and (type(page) is not int or page < 1):
        raise LaceleafError("invalid_argument", f"page must be a positive integer, not {page!r}")
    params: list[tuple[str, str]] = []
    if page is not None:
        params.append(("page", str(page)))
    params.append(("dpi", str(dpi)))
    return f"{_clean_prefix(prefix)}/page/{quote(unit_ref, safe='')}?{urlencode(params, quote_via=quote)}"


def page_text_url(
    unit_ref_or_surface: str | Mapping[str, Any],
    *,
    page: int | None = None,
    prefix: str = "/laceleaf",
) -> str:
    """Build a page-text JSON route URL from a `unit_ref` or a `Citation.to_dict()['surface']` dict."""
    if isinstance(unit_ref_or_surface, Mapping):
        raw_ref = unit_ref_or_surface.get("unit_ref")
        if not isinstance(raw_ref, str) or not raw_ref:
            raise LaceleafError("invalid_argument", "surface must include a non-empty 'unit_ref'")
        unit_ref = raw_ref
        if page is None:
            raw_page = unit_ref_or_surface.get("page")
            if isinstance(raw_page, int) and not isinstance(raw_page, bool):
                page = raw_page
    elif isinstance(unit_ref_or_surface, str) and unit_ref_or_surface:
        unit_ref = unit_ref_or_surface
    else:
        raise LaceleafError("invalid_argument", "unit_ref must be a non-empty string or surface mapping")
    if page is not None and (type(page) is not int or page < 1):
        raise LaceleafError("invalid_argument", f"page must be a positive integer, not {page!r}")
    base = f"{_clean_prefix(prefix)}/page-text/{quote(unit_ref, safe='')}"
    if page is not None:
        return f"{base}?{urlencode([('page', str(page))], quote_via=quote)}"
    return base


def file_url(unit_ref: str, *, prefix: str = "/laceleaf") -> str:
    """Build a raw source-file URL (`/laceleaf/file/...`) for `unit_ref`; `ui.handle_http` serves it with HTTP Range seeking."""
    if not isinstance(unit_ref, str) or not unit_ref:
        raise LaceleafError("invalid_argument", "unit_ref must be a non-empty string")
    return f"{_clean_prefix(prefix)}/file/{quote(unit_ref, safe='')}"


def peaks_url(
    unit_ref: str,
    *,
    bins: int | None = None,
    per_second: float | None = None,
    prefix: str = "/laceleaf",
) -> str:
    """Build a `/laceleaf/peaks/...` JSON URL for waveform peaks. Computes and caches peaks on first request (about 15s for a 100-minute file)."""
    if not isinstance(unit_ref, str) or not unit_ref:
        raise LaceleafError("invalid_argument", "unit_ref must be a non-empty string")
    validated_bins, validated_rate = validate_peak_options(
        bins,
        DEFAULT_PEAKS_PER_SECOND if per_second is None else per_second,
    )
    base = f"{_clean_prefix(prefix)}/peaks/{quote(unit_ref, safe='')}"
    params: list[tuple[str, str]] = []
    if validated_bins is not None:
        params.append(("bins", str(validated_bins)))
    elif per_second is not None and validated_rate != DEFAULT_PEAKS_PER_SECOND:
        rate_str = str(int(validated_rate)) if validated_rate.is_integer() else str(validated_rate)
        params.append(("per_second", rate_str))
    return f"{base}?{urlencode(params, quote_via=quote)}" if params else base


def citation_url(
    ref: str,
    *,
    chain: bool = False,
    highlights: bool = True,
    prefix: str = "/laceleaf",
) -> str:
    """Build a citation JSON route URL using `?ref=...` so `#` fragments survive reverse proxies."""
    if not isinstance(ref, str) or not ref:
        raise LaceleafError("invalid_argument", "ref must be a non-empty string")
    params: list[tuple[str, str]] = [("ref", ref)]
    if chain:
        params.append(("chain", "1"))
    if not highlights:
        params.append(("highlights", "0"))
    return f"{_clean_prefix(prefix)}/citation?{urlencode(params, quote_via=quote)}"


def crop_url(
    ref: str,
    *,
    pad: float = _DEFAULT_CROP_PAD,
    dpi: int = _DEFAULT_DPI,
    prefix: str = "/laceleaf",
) -> str:
    """Build a cropped PNG URL (`/laceleaf/crop?ref=...`) for a citation with visual boxes."""
    if not isinstance(ref, str) or not ref:
        raise LaceleafError("invalid_argument", "ref must be a non-empty string")
    if isinstance(pad, bool) or not isinstance(pad, (int, float)) or not math.isfinite(pad) or not (0.0 <= float(pad) <= _MAX_CROP_PAD):
        raise LaceleafError("invalid_argument", f"pad must be a finite number between 0 and {_MAX_CROP_PAD}, not {pad!r}")
    if type(dpi) is not int or not (_MIN_DPI <= dpi <= _MAX_DPI):
        raise LaceleafError("invalid_argument", f"dpi must be an integer between {_MIN_DPI} and {_MAX_DPI}, not {dpi!r}")
    params: list[tuple[str, str]] = [("ref", ref)]
    pad_f = float(pad)
    if pad_f != _DEFAULT_CROP_PAD:
        params.append(("pad", f"{pad_f:g}"))
    if dpi != _DEFAULT_DPI:
        params.append(("dpi", str(dpi)))
    return f"{_clean_prefix(prefix)}/crop?{urlencode(params, quote_via=quote)}"


def ui_url(asset: str, *, prefix: str = "/laceleaf") -> str:
    """Build a static UI asset route URL."""
    if not isinstance(asset, str) or not asset:
        raise LaceleafError("invalid_argument", "asset must be a non-empty string")
    available = asset_names()
    if asset not in available:
        raise LaceleafError("invalid_argument", f"unknown UI asset {asset!r}; available assets: {list(available)!r}")
    return f"{_clean_prefix(prefix)}/ui/{quote(asset, safe='')}"


def map_meta_url(
    table: str,
    *,
    label: str | None = None,
    point: str | None = None,
    prefix: str = "/laceleaf",
) -> str:
    """Build a `/laceleaf/tables/<table>/tiles/meta` JSON URL for a geo table."""
    if not isinstance(table, str) or not table:
        raise LaceleafError("invalid_argument", "table must be a non-empty string")
    base = f"{_clean_prefix(prefix)}/tables/{quote(table, safe='')}/tiles/meta"
    params: list[tuple[str, str]] = []
    if label:
        params.append(("label", label))
    if point:
        params.append(("point", point))
    return f"{base}?{urlencode(params, quote_via=quote)}" if params else base


def map_tile_url(
    table: str,
    z: int,
    x: int,
    y: int,
    *,
    label: str | None = None,
    point: str | None = None,
    version: str | None = None,
    prefix: str = "/laceleaf",
) -> str:
    """Build a `/laceleaf/tables/<table>/tiles/{z}/{x}/{y}.mvt` vector tile URL."""
    if not isinstance(table, str) or not table:
        raise LaceleafError("invalid_argument", "table must be a non-empty string")
    base = f"{_clean_prefix(prefix)}/tables/{quote(table, safe='')}/tiles/{int(z)}/{int(x)}/{int(y)}.mvt"
    params: list[tuple[str, str]] = []
    if label:
        params.append(("label", label))
    if point:
        params.append(("point", point))
    if version:
        params.append(("v", version))
    return f"{base}?{urlencode(params, quote_via=quote)}" if params else base


def map_points_url(
    table: str,
    lat: float,
    lon: float,
    *,
    offset: int = 0,
    limit: int = 100,
    label: str | None = None,
    point: str | None = None,
    prefix: str = "/laceleaf",
) -> str:
    """Build a `/laceleaf/tables/<table>/tiles/points` URL for paged rows at one rounded location."""
    if not isinstance(table, str) or not table:
        raise LaceleafError("invalid_argument", "table must be a non-empty string")
    params: list[tuple[str, str]] = [
        ("lat", repr(float(lat))),
        ("lon", repr(float(lon))),
        ("offset", str(max(0, int(offset)))),
        ("limit", str(max(1, int(limit)))),
    ]
    if label:
        params.append(("label", label))
    if point:
        params.append(("point", point))
    return f"{_clean_prefix(prefix)}/tables/{quote(table, safe='')}/tiles/points?{urlencode(params, quote_via=quote)}"


# ---------------------------------------------------------------------------
# Internal HTTP helpers
# ---------------------------------------------------------------------------


def _status_phrase(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Unknown"


def _for_method(resp: Response, method: str) -> Response:
    if method != "HEAD":
        return resp
    return Response(status=resp.status, headers=resp.headers)


def _header_get(headers: Mapping[str, str] | None, name: str) -> str | None:
    if not headers:
        return None
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def _json_response(
    status: int,
    payload: Mapping[str, Any],
    *,
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> Response:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers: tuple[tuple[str, str], ...] = (
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(body))),
        ("X-Content-Type-Options", "nosniff"),
        *extra_headers,
    )
    return Response(status=status, headers=headers, body=body)


def _error_status_and_code(exc: LaceleafError) -> tuple[int, str]:
    if exc.code in _NOT_FOUND_CODES:
        return 404, "not_found"
    if exc.code == "gone":
        return 410, "gone"
    if exc.code == "invalid_argument":
        return 400, "invalid_argument"
    if exc.code in ("no_audio", "unreadable_media"):
        return 422, exc.code
    return 500, exc.code


def _error_response(
    status: int,
    code: str,
    message: str,
    *,
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> Response:
    return _json_response(status, {"error": {"code": code, "message": message}}, extra_headers=extra_headers)


def _laceleaf_error_response(exc: LaceleafError) -> Response:
    status, code = _error_status_and_code(exc)
    return _error_response(status, code, exc.message)


def _citation_error_response(ref: str, exc: LaceleafError) -> Response:
    status, code = _error_status_and_code(exc)
    cite_status = "gone" if code == "gone" else "error"
    return _json_response(
        status,
        {"ref": ref, "status": cite_status, "error": {"code": code, "message": exc.message}},
        extra_headers=(("Cache-Control", "no-store"),),
    )


def _file_etag(st: os.stat_result) -> str:
    return f'"{st.st_mtime_ns:x}-{st.st_size:x}"'


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    stripped = if_none_match.strip()
    if stripped == "*":
        return True
    norm = etag.removeprefix("W/")
    return any(tok.strip().removeprefix("W/") == norm for tok in stripped.split(","))


def _parse_byte_range(header: str, total: int) -> tuple[int, int] | str | None:
    """Parse an RFC 9110 single byte range. Returns `(start, end)`, `'unsatisfiable'`, or `None` (ignore)."""
    raw = header.strip()
    spec = raw[6:].strip() if raw.lower().startswith("bytes=") else ""
    if not spec or "," in spec or spec.count("-") != 1:
        return None
    start_s, end_s = spec.split("-", 1)
    if (not start_s and not end_s) or (start_s and not _DIGITS_RE.match(start_s)) or (end_s and not _DIGITS_RE.match(end_s)):
        return None
    if not start_s:
        suffix = int(end_s)
        return "unsatisfiable" if (suffix == 0 or total == 0) else (max(0, total - suffix), total - 1)
    start = int(start_s)
    end = (total - 1) if not end_s else int(end_s)
    if start >= total or end < start:
        return "unsatisfiable"
    return (start, min(end, total - 1))


def _is_safe_inline_mime(content_type: str) -> bool:
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime in _SAFE_INLINE_MIME_TYPES:
        return True
    prefix, sep, subtype = mime.partition("/")
    return bool(sep and subtype) and prefix in ("audio", "video")


def _serve_file(
    path: Path,
    *,
    content_type: str,
    cache_control: str,
    req_headers: Mapping[str, str] | None,
    allow_range: bool,
    apply_range: bool = True,
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> Response:
    try:
        st = path.stat()
    except OSError as exc:
        return _error_response(404, "not_found", f"file is not readable: {exc}")
    etag = _file_etag(st)
    if _etag_matches(_header_get(req_headers, "if-none-match"), etag):
        return Response(
            status=304,
            headers=(
                ("ETag", etag),
                ("Cache-Control", cache_control),
                ("X-Content-Type-Options", "nosniff"),
            ),
        )
    total = st.st_size
    base_headers: list[tuple[str, str]] = [
        ("Content-Type", content_type),
        ("ETag", etag),
        ("Cache-Control", cache_control),
        ("X-Content-Type-Options", "nosniff"),
        *extra_headers,
    ]
    if allow_range:
        base_headers.append(("Accept-Ranges", "bytes"))
        if apply_range:
            range_hdr = _header_get(req_headers, "range")
            if range_hdr is not None:
                parsed = _parse_byte_range(range_hdr, total)
                if parsed == "unsatisfiable":
                    return Response(
                        status=416,
                        headers=(
                            ("Content-Range", f"bytes */{total}"),
                            ("Content-Length", "0"),
                            ("X-Content-Type-Options", "nosniff"),
                        ),
                    )
                if isinstance(parsed, tuple):
                    start, end = parsed
                    base_headers.append(("Content-Range", f"bytes {start}-{end}/{total}"))
                    base_headers.append(("Content-Length", str(end - start + 1)))
                    return Response(status=206, headers=tuple(base_headers), file_path=path, byte_range=(start, end))
    base_headers.append(("Content-Length", str(total)))
    return Response(status=200, headers=tuple(base_headers), file_path=path)


def _query_one(qs: Mapping[str, list[str]], name: str) -> str | None:
    vals = qs.get(name)
    if not vals:
        return None
    return vals[-1]


def _parse_int_param(qs: Mapping[str, list[str]], name: str, *, default: int | None, low: int, high: int | None = None) -> int | None:
    raw = _query_one(qs, name)
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except ValueError:
        raise LaceleafError("invalid_argument", f"{name} must be an integer, not {raw!r}") from None
    if val < low or (high is not None and val > high):
        bounds = f"between {low} and {high}" if high is not None else f">= {low}"
        raise LaceleafError("invalid_argument", f"{name} must be {bounds}, not {val}")
    return val


def _parse_bool_param(qs: Mapping[str, list[str]], name: str, *, default: bool) -> bool:
    raw = _query_one(qs, name)
    if raw is None or raw == "":
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise LaceleafError("invalid_argument", f"{name} must be a boolean (0/1), not {raw!r}")


def _parse_float_param(qs: Mapping[str, list[str]], name: str, *, default: float, low: float, high: float) -> float:
    raw = _query_one(qs, name)
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except ValueError:
        raise LaceleafError("invalid_argument", f"{name} must be a finite number, not {raw!r}") from None
    if not math.isfinite(val) or not (low <= val <= high):
        raise LaceleafError("invalid_argument", f"{name} must be a finite number between {low:g} and {high:g}, not {raw!r}")
    return val


# ---------------------------------------------------------------------------
# Route handlers
# ---------------------------------------------------------------------------


def _handle_page(
    bucket: Bucket,
    unit_ref: str,
    qs: Mapping[str, list[str]],
    req_headers: Mapping[str, str] | None,
) -> Response:
    if not unit_ref:
        return _error_response(404, "not_found", "missing unit_ref")
    try:
        dpi = _parse_int_param(qs, "dpi", default=_DEFAULT_DPI, low=_MIN_DPI, high=_MAX_DPI)
        assert dpi is not None
        page = _parse_int_param(qs, "page", default=None, low=1)
    except LaceleafError as exc:
        return _laceleaf_error_response(exc)
    for attempt in range(2):
        try:
            rendered = bucket.render_surface(unit_ref, dpi=dpi, page=page)
        except LaceleafError as exc:
            return _laceleaf_error_response(exc)
        try:
            resp = _serve_file(
                rendered,
                content_type=mimetypes.guess_type(rendered.name)[0] or "image/png",
                cache_control="private, max-age=3600",
                req_headers=req_headers,
                allow_range=False,
            )
        except FileNotFoundError as exc:
            if attempt == 0:
                continue
            return _error_response(404, "not_found", f"file is not readable: {exc}")
        if resp.status == 404 and attempt == 0:
            continue
        return resp
    return _error_response(404, "not_found", "rendered page file is not readable")


def _handle_page_text(
    bucket: Bucket,
    unit_ref: str,
    qs: Mapping[str, list[str]],
) -> Response:
    if not unit_ref:
        return _error_response(404, "not_found", "missing unit_ref")
    try:
        page = _parse_int_param(qs, "page", default=None, low=1)
        payload = file_sources.bucket_page_text(bucket, unit_ref, page=page)
    except LaceleafError as exc:
        return _laceleaf_error_response(exc)
    return _json_response(200, payload, extra_headers=(("Cache-Control", "no-store"),))


def _handle_file(
    bucket: Bucket,
    unit_ref: str,
    req_headers: Mapping[str, str] | None,
    *,
    apply_range: bool = True,
) -> Response:
    if not unit_ref:
        return _error_response(404, "not_found", "missing unit_ref")
    try:
        file_path = bucket.file_path(unit_ref)
    except LaceleafError as exc:
        return _laceleaf_error_response(exc)
    mime = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    extra_headers: tuple[tuple[str, str], ...] = ()
    if not _is_safe_inline_mime(mime):
        extra_headers = (
            ("Content-Disposition", "attachment"),
            ("Content-Security-Policy", "sandbox; default-src 'none'"),
        )
    return _serve_file(
        file_path,
        content_type=mime,
        cache_control="private, max-age=3600",
        req_headers=req_headers,
        allow_range=True,
        apply_range=apply_range,
        extra_headers=extra_headers,
    )


def _peaks_etag(st: os.stat_result, target_bins: int) -> str:
    return f'"{st.st_mtime_ns:x}-{st.st_size:x}-b{target_bins}"'


def _handle_peaks(
    bucket: Bucket,
    unit_ref: str,
    qs: Mapping[str, list[str]],
    req_headers: Mapping[str, str] | None,
) -> Response:
    if not unit_ref:
        return _error_response(404, "not_found", "missing unit_ref")
    try:
        raw_bins = _query_one(qs, "bins")
        bins: int | None = None
        if raw_bins:
            try:
                bins = int(raw_bins)
            except ValueError:
                raise LaceleafError("invalid_argument", f"bins must be an integer, not {raw_bins!r}") from None
        raw_rate = _query_one(qs, "per_second")
        per_second = DEFAULT_PEAKS_PER_SECOND
        if raw_rate:
            try:
                per_second = float(raw_rate)
            except ValueError:
                raise LaceleafError("invalid_argument", f"per_second must be a finite number, not {raw_rate!r}") from None
        bins, per_second = validate_peak_options(bins, per_second)
    except LaceleafError as exc:
        return _laceleaf_error_response(exc)

    cache_control = "private, max-age=3600"
    for attempt in range(2):
        try:
            cached, header = bucket._ensure_peaks_cache(unit_ref)
        except LaceleafError as exc:
            return _laceleaf_error_response(exc)
        target_bins = resolve_target_bins(header.duration, bins=bins, per_second=per_second)
        etag = _peaks_etag(header.stat, target_bins)
        if attempt == 0 and _etag_matches(_header_get(req_headers, "if-none-match"), etag):
            return Response(
                status=304,
                headers=(
                    ("ETag", etag),
                    ("Cache-Control", cache_control),
                    ("X-Content-Type-Options", "nosniff"),
                ),
            )
        try:
            payload = read_peaks_from_cache(cached, header, target_bins)
        except FileNotFoundError:
            payload = None
        if payload is not None:
            return _json_response(
                200,
                payload,
                extra_headers=(
                    ("ETag", etag),
                    ("Cache-Control", cache_control),
                ),
            )
    return _error_response(404, "not_found", "cached waveform peaks could not be read")


def _handle_text(bucket: Bucket, qs: Mapping[str, list[str]]) -> Response:
    """Read a window of a public text cell, in Unicode code points like citation offsets."""
    try:
        name = _query_one(qs, "relation")
        col = _query_one(qs, "column")
        ref = _query_one(qs, "unit_ref")
        start = _parse_int_param(qs, "start", default=0, low=0)
        if not name or not col or not ref or start is None:
            return _error_response(400, "invalid_argument", "Expected relation, column and unit_ref")
        if name not in bucket.names():
            return _error_response(404, "not_found", "Unknown relation")
        rel = bucket[name]
        if "unit_ref" not in rel.columns or col not in rel.columns or str(rel.types[rel.columns.index(col)]) != "VARCHAR":
            return _error_response(400, "invalid_argument", "Expected a text column on a relation with unit_ref")
        field = q(col)
        rows = rel.filter("unit_ref = ?", params=[ref]).project(
            f"length({field}), substring({field}, {start + 1}, 20000)"
        ).limit(2).fetchall()
        if len(rows) != 1 or rows[0][0] is None:
            return _error_response(404, "not_found", "Missing or ambiguous text cell")
        total, text = rows[0]
        return _json_response(200, {"start": start, "total": total, "text": text},
                              extra_headers=(("Cache-Control", "no-store"),))
    except LaceleafError as exc:
        return _laceleaf_error_response(exc)


def _handle_citations(bucket: Bucket, refs: list[str]) -> Response:
    if not refs:
        return _error_response(400, "invalid_argument", "missing citation refs")
    results = {}
    for ref in dict.fromkeys(refs):
        try:
            results[ref] = bucket.read(ref).to_dict(chain=False, highlights=True)
        except LaceleafError as exc:
            _, code = _error_status_and_code(exc)
            results[ref] = {
                "ref": ref,
                "status": "gone" if code == "gone" else "error",
                "error": {"code": code, "message": exc.message},
            }
    return _json_response(200, {"citations": [results[r] for r in refs]}, extra_headers=(("Cache-Control", "no-store"),))


def _handle_citation(bucket: Bucket, ref: str, qs: Mapping[str, list[str]]) -> Response:
    if not ref:
        return _error_response(400, "invalid_argument", "missing citation ref")
    try:
        chain = _parse_bool_param(qs, "chain", default=False)
        highlights = _parse_bool_param(qs, "highlights", default=True)
    except LaceleafError as exc:
        return _citation_error_response(ref, exc)
    try:
        cite = bucket.read(ref)
        payload = cite.to_dict(chain=chain, highlights=highlights)
    except LaceleafError as exc:
        return _citation_error_response(ref, exc)
    return _json_response(200, payload, extra_headers=(("Cache-Control", "no-store"),))


def _crop_union_box(highlights: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(highlights, list):
        return None
    xs0: list[float] = []
    ys0: list[float] = []
    xs1: list[float] = []
    ys1: list[float] = []
    for box in highlights:
        if not isinstance(box, Mapping):
            continue
        try:
            bx0 = max(0.0, min(1.0, float(box["x0"])))
            by0 = max(0.0, min(1.0, float(box["y0"])))
            bx1 = max(0.0, min(1.0, float(box["x1"])))
            by1 = max(0.0, min(1.0, float(box["y1"])))
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(bx0) and math.isfinite(by0) and math.isfinite(bx1) and math.isfinite(by1)):
            continue
        if bx1 <= bx0 or by1 <= by0:
            continue
        xs0.append(bx0)
        ys0.append(by0)
        xs1.append(bx1)
        ys1.append(by1)
    if not xs0:
        return None
    return (min(xs0), min(ys0), max(xs1), max(ys1))


def _ensure_crop_png(
    bucket: Bucket,
    rendered: Path,
    box: tuple[float, float, float, float],
    pad: float,
) -> Path:
    from PIL import Image

    st = rendered.stat()
    x0, y0, x1, y1 = box
    key_material = f"{rendered.resolve()}|{st.st_mtime_ns}|{st.st_size}|{x0:.6f},{y0:.6f},{x1:.6f},{y1:.6f}|{pad:.6f}"
    digest = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:32]
    cache_root = bucket._snapshot_cache_root() or bucket.core.root
    crop_dir = cache_root / "cache" / "crops"
    dest = _shards.object_path(crop_dir, f"{digest}.png")
    if dest.is_file():
        try:
            dst_st = dest.stat()
            if dst_st.st_size > 0:
                _cache.touch_atime(dest, dst_st)
                return dest
        except OSError:
            pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".stage-{os.getpid()}-{threading.get_ident()}-{dest.name}"
    try:
        with Image.open(rendered) as img:
            w, h = img.size
            if w < 1 or h < 1:
                raise ValueError("rendered surface is empty")
            bw = x1 - x0
            bh = y1 - y0
            px0 = max(0, int(math.floor((x0 - pad * bw) * w)))
            py0 = max(0, int(math.floor((y0 - pad * bh) * h)))
            px1 = min(w, int(math.ceil((x1 + pad * bw) * w)))
            py1 = min(h, int(math.ceil((y1 + pad * bh) * h)))
            if px1 <= px0:
                px1 = min(w, px0 + 1)
                if px1 <= px0:
                    px0 = max(0, px1 - 1)
            if py1 <= py0:
                py1 = min(h, py0 + 1)
                if py1 <= py0:
                    py0 = max(0, py1 - 1)
            cropped = img.crop((px0, py0, px1, py1))
            if cropped.mode not in ("1", "L", "LA", "P", "RGB", "RGBA"):
                cropped = cropped.convert("RGBA")
            cropped.save(tmp, format="PNG")
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    _cache.maybe_evict(cache_root, exclude=dest)
    return dest


def _handle_crop(
    bucket: Bucket,
    qs: Mapping[str, list[str]],
    req_headers: Mapping[str, str] | None,
) -> Response:
    ref = _query_one(qs, "ref") or ""
    if not ref:
        return _error_response(400, "invalid_argument", "missing citation ref")
    try:
        pad = _parse_float_param(qs, "pad", default=_DEFAULT_CROP_PAD, low=0.0, high=_MAX_CROP_PAD)
        dpi = _parse_int_param(qs, "dpi", default=_DEFAULT_DPI, low=_MIN_DPI, high=_MAX_DPI)
        assert dpi is not None
    except LaceleafError as exc:
        return _laceleaf_error_response(exc)
    try:
        payload = bucket.read(ref).to_dict(chain=False, highlights=True)
    except LaceleafError as exc:
        return _laceleaf_error_response(exc)
    if payload.get("status") == "gone":
        return _error_response(410, "gone", f"source for citation {ref!r} is gone")
    surface = payload.get("surface")
    box = _crop_union_box(payload.get("highlights"))
    if not isinstance(surface, Mapping) or not isinstance(surface.get("unit_ref"), str) or not surface["unit_ref"] or box is None:
        return _error_response(400, "invalid_argument", f"citation {ref!r} has no visual box to crop")
    unit_ref = surface["unit_ref"]
    page = surface.get("page")
    for attempt in range(2):
        try:
            rendered = bucket.render_surface(unit_ref, dpi=dpi, page=page)
        except LaceleafError as exc:
            return _laceleaf_error_response(exc)
        try:
            cropped_path = _ensure_crop_png(bucket, rendered, box, pad)
        except FileNotFoundError as exc:
            if attempt == 0:
                continue
            return _error_response(404, "not_found", f"file is not readable: {exc}")
        except (OSError, ValueError) as exc:
            return _error_response(400, "invalid_argument", f"could not crop surface for {ref!r}: {exc}")
        resp = _serve_file(
            cropped_path,
            content_type="image/png",
            cache_control="private, max-age=3600",
            req_headers=req_headers,
            allow_range=False,
        )
        if resp.status == 404 and attempt == 0:
            continue
        return resp
    return _error_response(404, "not_found", "cropped image file is not readable")


def _handle_ui(
    raw_rest: str,
    req_headers: Mapping[str, str] | None,
    *,
    path_is_decoded: bool = False,
) -> Response:
    name = raw_rest if path_is_decoded else unquote(raw_rest)
    available = asset_names()
    if (
        not name
        or "/" in raw_rest
        or "\\" in raw_rest
        or "/" in name
        or "\\" in name
        or ".." in name
        or name not in available
    ):
        return _error_response(404, "not_found", f"unknown UI asset: {name!r}; available assets: {list(available)!r}")
    asset_path = _ASSETS_DIR / name
    mime = _ASSET_CONTENT_TYPES.get(asset_path.suffix.lower(), "application/octet-stream")
    return _serve_file(
        asset_path,
        content_type=mime,
        cache_control="public, max-age=3600",
        req_headers=req_headers,
        allow_range=False,
    )


def _handle_tables(
    bucket: Bucket,
    raw_rest: str,
    qs: Mapping[str, list[str]],
    *,
    path_is_decoded: bool = False,
) -> Response:
    parts = raw_rest.split("/")
    if len(parts) < 3 or parts[1] != "tiles":
        return _error_response(404, "not_found", f"unknown table route: /tables/{raw_rest}")
    name = parts[0] if path_is_decoded else unquote(parts[0])
    if not name:
        return _error_response(400, "invalid_argument", "table name is required")
    label = _query_one(qs, "label") or None
    point = _query_one(qs, "point") or None

    try:
        if len(parts) == 3 and parts[2] == "meta":
            return _json_response(
                200,
                map_meta(bucket, name, label_col=label, point_col=point),
                extra_headers=(("Cache-Control", "no-store"),),
            )
        if len(parts) == 3 and parts[2] == "points":
            raw_lat = _query_one(qs, "lat")
            raw_lon = _query_one(qs, "lon")
            if raw_lat is None or raw_lon is None:
                return _error_response(400, "invalid_argument", "lat and lon query parameters are required")
            try:
                lat_v = float(raw_lat)
                lon_v = float(raw_lon)
                offset_v = int(_query_one(qs, "offset") or "0")
                limit_v = int(_query_one(qs, "limit") or "100")
            except ValueError:
                return _error_response(400, "invalid_argument", "lat/lon/offset/limit must be numeric")
            payload = map_points(
                bucket,
                name,
                lat_v,
                lon_v,
                offset=offset_v,
                limit=limit_v,
                label_col=label,
                point_col=point,
            )
            return _json_response(200, payload, extra_headers=(("Cache-Control", "no-store"),))
        if len(parts) == 5 and parts[4].endswith(".mvt"):
            z_str, x_str, y_mvt = parts[2], parts[3], parts[4][:-4]
            if not (_DIGITS_RE.match(z_str) and _DIGITS_RE.match(x_str) and _DIGITS_RE.match(y_mvt)):
                return _error_response(400, "invalid_argument", "tile coordinates must be non-negative integers")
            req_v = _query_one(qs, "v") or None
            tile_bytes, immutable = map_tile(
                bucket,
                name,
                int(z_str),
                int(x_str),
                int(y_mvt),
                label_col=label,
                point_col=point,
                requested_version=req_v,
            )
            cc = "public, max-age=31536000, immutable" if immutable else "no-cache"
            if not tile_bytes:
                return Response(status=204, headers=(("Cache-Control", cc), ("X-Content-Type-Options", "nosniff")))
            return Response(
                status=200,
                headers=(
                    ("Content-Type", "application/vnd.mapbox-vector-tile"),
                    ("Content-Length", str(len(tile_bytes))),
                    ("Cache-Control", cc),
                    ("X-Content-Type-Options", "nosniff"),
                ),
                body=tile_bytes,
            )
    except LaceleafError as exc:
        status = 404 if exc.code in _NOT_FOUND_CODES else 400
        return _error_response(status, exc.code, exc.message)
    return _error_response(404, "not_found", f"unknown table tile route: /tables/{raw_rest}")


def _method_not_allowed(verb: str, allow: str) -> Response:
    return _error_response(
        405,
        "method_not_allowed",
        f"method {verb} is not allowed",
        extra_headers=(("Allow", allow),),
    )


def _parse_origin_authority(raw_url: str) -> tuple[str, str, int] | None:
    if "?" in raw_url or "#" in raw_url:
        return None
    try:
        parsed = urlsplit(raw_url)
        scheme = parsed.scheme.lower()
        port = parsed.port
    except ValueError:
        return None
    if (
        scheme not in ("http", "https")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or not parsed.hostname
    ):
        return None
    default_port = 80 if scheme == "http" else 443
    return scheme, parsed.hostname, (default_port if port is None else port)


def _origin_matches_host(origin: str, raw_host: str) -> bool:
    o_parts = _parse_origin_authority(origin.strip())
    host = raw_host.strip()
    if o_parts is None or not host:
        return False
    h_parts = _parse_origin_authority(f"{o_parts[0]}://{host}")
    return h_parts is not None and o_parts[1:] == h_parts[1:]


def _check_post_csrf(
    headers: Mapping[str, str] | None,
    *,
    expected_content_type: str = "application/json",
) -> Response | None:
    raw_ct = _header_get(headers, "content-type") or ""
    if raw_ct.split(";", 1)[0].strip().lower() != expected_content_type:
        return _error_response(
            415,
            "unsupported_media_type",
            f"Content-Type must be {expected_content_type}",
            extra_headers=(("Cache-Control", "no-store"),),
        )
    sfs = _header_get(headers, "sec-fetch-site")
    if sfs is not None and sfs.strip().lower() not in ("same-origin", "none"):
        return _error_response(
            403,
            "forbidden",
            "cross-site POST requests are forbidden",
            extra_headers=(("Cache-Control", "no-store"),),
        )
    origin = _header_get(headers, "origin")
    if origin is not None and not _origin_matches_host(origin, _header_get(headers, "host") or ""):
        return _error_response(
            403,
            "forbidden",
            "Origin header does not match Host",
            extra_headers=(("Cache-Control", "no-store"),),
        )
    return None


def _parse_json_body(body: bytes) -> tuple[dict[str, Any] | None, Response | None]:
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, _error_response(
            400,
            "invalid_argument",
            f"request body must be valid UTF-8 JSON: {exc}",
            extra_headers=(("Cache-Control", "no-store"),),
        )
    if not isinstance(parsed, dict):
        return None, _error_response(
            400,
            "invalid_argument",
            "request body must be a JSON object",
            extra_headers=(("Cache-Control", "no-store"),),
        )
    return parsed, None


def _handle_revision(bucket: Bucket, req_headers: Mapping[str, str] | None) -> Response:
    try:
        rev = bucket.revision
    except LaceleafError as exc:
        return _laceleaf_error_response(exc)
    etag = f'"rev-{rev}"'
    if _etag_matches(_header_get(req_headers, "if-none-match"), etag):
        return Response(
            status=304,
            headers=(
                ("ETag", etag),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
            ),
        )
    return _json_response(
        200,
        {"revision": rev},
        extra_headers=(
            ("ETag", etag),
            ("Cache-Control", "no-store"),
        ),
    )


def _no_store_error(
    status: int,
    code: str,
    message: str,
    *,
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> Response:
    return _error_response(status, code, message, extra_headers=(("Cache-Control", "no-store"), *extra_headers))


def _parse_query_request(
    body: bytes,
    query_timeout: float,
) -> tuple[tuple[str, list[Any] | dict[str, Any] | None, int, float] | None, Response | None]:
    data, err = _parse_json_body(body)
    if err is not None:
        return None, err
    assert data is not None
    raw_sql = data.get("sql")
    if not isinstance(raw_sql, str) or not raw_sql.strip():
        return None, _no_store_error(400, "invalid_argument", "sql must be a non-empty string")
    raw_params = data.get("params")
    if raw_params is not None and not isinstance(raw_params, (list, dict)):
        return None, _no_store_error(400, "invalid_argument", "params must be a JSON array, object, or null")
    raw_limit = data.get("limit", _DEFAULT_QUERY_LIMIT)
    if raw_limit is None:
        limit = _DEFAULT_QUERY_LIMIT
    elif type(raw_limit) is not int:
        return None, _no_store_error(400, "invalid_argument", f"limit must be an integer, not {raw_limit!r}")
    else:
        limit = max(_MIN_QUERY_LIMIT, min(_MAX_QUERY_LIMIT, raw_limit))
    if (
        isinstance(query_timeout, bool)
        or not isinstance(query_timeout, (int, float))
        or not math.isfinite(query_timeout)
        or query_timeout <= 0
    ):
        return None, _no_store_error(
            400, "invalid_argument", f"query_timeout must be a positive finite number, not {query_timeout!r}"
        )
    return (raw_sql, raw_params, limit, float(query_timeout)), None


def _map_query_duckdb_error(
    bucket: Bucket,
    clean_sql: str,
    exc: duckdb.Error,
    *,
    timed_out: bool,
    timeout_s: float,
) -> Response:
    if timed_out or isinstance(exc, duckdb.InterruptException):
        return _no_store_error(504, "query_timeout", f"query exceeded timeout of {timeout_s:g}s")
    try:
        attach_mod.explain(bucket.core, clean_sql)
    except LaceleafError as att_exc:
        return _no_store_error(400, att_exc.code, att_exc.message)
    except Exception:
        pass
    return _no_store_error(400, "invalid_sql", _scrub_duckdb_error(str(exc)))


def _execute_offline_select(
    bucket: Bucket,
    raw_sql: str,
    raw_params: list[Any] | dict[str, Any] | None,
    limit: int,
    timeout_s: float,
) -> tuple[tuple[list[str], list[tuple[Any, ...]], int] | None, Response | None]:
    try:
        with bucket.core._read_rev() as rev:
            rev_num = int(rev.revision)
            with (
                checkout_read_cursor(bucket.core, rev, offline=True) as base_con,
                contextlib.closing(base_con.cursor()) as cur,
            ):
                clean_sql = bucket._parse_single_select(cur, raw_sql)
                timed_out = threading.Event()

                def _interrupt() -> None:
                    timed_out.set()
                    with contextlib.suppress(Exception):
                        cur.interrupt()

                timer = threading.Timer(timeout_s, _interrupt)
                timer.daemon = True
                timer.start()
                try:
                    with offline_mod.offline_scope(True):
                        res = cur.execute(clean_sql, raw_params) if raw_params is not None else cur.execute(clean_sql)
                        columns = [str(d[0]) for d in (res.description or ())]
                        fetched = res.fetchmany(limit + 1)
                    return (columns, fetched, rev_num), None
                except duckdb.Error as exc:
                    return None, _map_query_duckdb_error(
                        bucket, clean_sql, exc, timed_out=timed_out.is_set(), timeout_s=timeout_s
                    )
                finally:
                    timer.cancel()
    except LaceleafError as exc:
        status = 500 if exc.code == "closed" else 400
        return None, _no_store_error(status, exc.code, exc.message)


def _handle_query(
    bucket: Bucket,
    body: bytes,
    *,
    query_timeout: float = _DEFAULT_QUERY_TIMEOUT,
) -> Response:
    parsed, err = _parse_query_request(body, query_timeout)
    if err is not None:
        return err
    assert parsed is not None
    raw_sql, raw_params, limit, timeout_s = parsed
    result, exec_err = _execute_offline_select(bucket, raw_sql, raw_params, limit, timeout_s)
    if exec_err is not None:
        return exec_err
    assert result is not None
    columns, fetched, rev_num = result
    seen: dict[str, Any] = {}
    payload = {
        "columns": columns,
        "rows": [[_json_value(v, False, False, seen) for v in row] for row in fetched[:limit]],
        "truncated": len(fetched) > limit,
        "revision": rev_num,
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False, default=str).encode("utf-8")
    if len(encoded) > _MAX_QUERY_RESPONSE_BYTES:
        return _no_store_error(413, "payload_too_large", f"query result exceeds {_MAX_QUERY_RESPONSE_BYTES} bytes")
    return Response(
        status=200,
        headers=(
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(encoded))),
            ("X-Content-Type-Options", "nosniff"),
            ("Cache-Control", "no-store"),
        ),
        body=encoded,
    )


def _sanitize_csv_filename(raw: str | None) -> str:
    if raw is None or not raw.strip():
        return "export.csv"
    segments = [seg for seg in re.split(r"[/\\]+", raw) if seg]
    leaf = segments[-1] if segments else ""
    cleaned = _CSV_FILENAME_BAD_RE.sub("_", leaf).strip("._-")
    if not cleaned:
        cleaned = "export"
    if cleaned.lower().endswith(".csv"):
        stem = cleaned[:-4].rstrip("._-") or "export"
        cleaned = f"{stem[:116]}.csv"
    else:
        cleaned = f"{cleaned[:116]}.csv"
    return cleaned


def _format_csv_cell(value: Any, seen: dict[str, Any]) -> str:
    norm = _json_value(value, False, False, seen)
    if norm is None:
        return ""
    if isinstance(norm, bool):
        return "true" if norm else "false"
    if isinstance(norm, (dict, list)):
        return json.dumps(norm, separators=(",", ":"), ensure_ascii=False, default=str)
    return str(norm)


def _render_csv_response(
    columns: Sequence[str],
    rows: Sequence[tuple[Any, ...]],
    filename: str,
) -> Response:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(columns)
    seen: dict[str, Any] = {}
    for row in rows:
        writer.writerow([_format_csv_cell(v, seen) for v in row])
    body = buf.getvalue().encode("utf-8")
    return Response(
        status=200,
        headers=(
            ("Content-Type", "text/csv; charset=utf-8"),
            ("Content-Disposition", f'attachment; filename="{filename}"'),
            ("Content-Length", str(len(body))),
            ("X-Content-Type-Options", "nosniff"),
            ("Cache-Control", "no-store"),
        ),
        body=body,
    )


def _validate_query_timeout(query_timeout: float) -> tuple[float | None, Response | None]:
    if (
        isinstance(query_timeout, bool)
        or not isinstance(query_timeout, (int, float))
        or not math.isfinite(query_timeout)
        or query_timeout <= 0
    ):
        return None, _no_store_error(
            400, "invalid_argument", f"query_timeout must be a positive finite number, not {query_timeout!r}"
        )
    return float(query_timeout), None


def _table_export_sql(bucket: Bucket, table: str) -> str:
    parse_relation_name(table)
    if is_internal_name(table) or any(seg.startswith("_") for seg in table.split(".")):
        raise LaceleafError("invalid_argument", f"cannot export internal relation {table!r}")
    if table not in bucket.names():
        raise LaceleafError("not_found", f"unknown relation: {table!r}")
    return f"SELECT * FROM {duckdb_ref(table)}"


def _resolve_export_query(bucket: Bucket, data: Mapping[str, Any]) -> tuple[str, list[Any] | dict[str, Any] | None]:
    raw_sql = data.get("sql")
    raw_table = data.get("table")
    has_sql = raw_sql is not None
    has_table = raw_table is not None
    if has_sql and has_table:
        raise LaceleafError("invalid_argument", "specify either sql or table, not both")
    if not has_sql and not has_table:
        raise LaceleafError("invalid_argument", "sql or table is required")
    raw_params: list[Any] | dict[str, Any] | None = data.get("params")
    if has_table:
        if not isinstance(raw_table, str) or not raw_table.strip():
            raise LaceleafError("invalid_argument", "table must be a non-empty string")
        if raw_params is not None:
            raise LaceleafError("invalid_argument", "params cannot be used with table export")
        return _table_export_sql(bucket, raw_table.strip()), None
    if not isinstance(raw_sql, str) or not raw_sql.strip():
        raise LaceleafError("invalid_argument", "sql must be a non-empty string")
    if raw_params is not None and not isinstance(raw_params, (list, dict)):
        raise LaceleafError("invalid_argument", "params must be a JSON array, object, or null")
    return raw_sql, raw_params


def _parse_export_sql_or_table(
    bucket: Bucket,
    data: Mapping[str, Any],
) -> tuple[tuple[str, list[Any] | dict[str, Any] | None] | None, Response | None]:
    try:
        return _resolve_export_query(bucket, data), None
    except LaceleafError as exc:
        status, code = _error_status_and_code(exc)
        return None, _no_store_error(status, code, exc.message)


def _parse_export_options(data: Mapping[str, Any]) -> tuple[tuple[int, str] | None, Response | None]:
    raw_limit = data.get("limit", _DEFAULT_EXPORT_LIMIT)
    if raw_limit is None:
        limit = _DEFAULT_EXPORT_LIMIT
    elif type(raw_limit) is not int:
        return None, _no_store_error(400, "invalid_argument", f"limit must be an integer, not {raw_limit!r}")
    else:
        limit = max(_MIN_EXPORT_LIMIT, min(_MAX_EXPORT_LIMIT, raw_limit))
    raw_filename = data.get("filename")
    if raw_filename is not None and not isinstance(raw_filename, str):
        return None, _no_store_error(400, "invalid_argument", f"filename must be a string or null, not {raw_filename!r}")
    return (limit, _sanitize_csv_filename(raw_filename)), None


def _handle_export_post(
    bucket: Bucket,
    body: bytes,
    *,
    query_timeout: float = _DEFAULT_QUERY_TIMEOUT,
) -> Response:
    timeout_s, timeout_err = _validate_query_timeout(query_timeout)
    if timeout_err is not None:
        return timeout_err
    assert timeout_s is not None
    data, err = _parse_json_body(body)
    if err is not None:
        return err
    assert data is not None
    target, target_err = _parse_export_sql_or_table(bucket, data)
    if target_err is not None:
        return target_err
    assert target is not None
    opts, opt_err = _parse_export_options(data)
    if opt_err is not None:
        return opt_err
    assert opts is not None
    sql_text, raw_params = target
    limit, filename = opts
    result, exec_err = _execute_offline_select(bucket, sql_text, raw_params, limit, timeout_s)
    if exec_err is not None:
        return exec_err
    assert result is not None
    columns, fetched, _ = result
    return _render_csv_response(columns, fetched[:limit], filename)


def _handle_export_get(
    bucket: Bucket,
    qs: Mapping[str, list[str]],
    *,
    query_timeout: float = _DEFAULT_QUERY_TIMEOUT,
) -> Response:
    timeout_s, timeout_err = _validate_query_timeout(query_timeout)
    if timeout_err is not None:
        return timeout_err
    assert timeout_s is not None
    table = (_query_one(qs, "table") or "").strip()
    if not table:
        return _no_store_error(400, "invalid_argument", "table query parameter is required")
    try:
        sql_text = _table_export_sql(bucket, table)
        limit = _parse_int_param(qs, "limit", default=_DEFAULT_EXPORT_LIMIT, low=_MIN_EXPORT_LIMIT, high=_MAX_EXPORT_LIMIT)
        assert limit is not None
    except LaceleafError as exc:
        status, code = _error_status_and_code(exc)
        return _no_store_error(status, code, exc.message)
    filename = _sanitize_csv_filename(_query_one(qs, "filename"))
    result, exec_err = _execute_offline_select(bucket, sql_text, None, limit, timeout_s)
    if exec_err is not None:
        return exec_err
    assert result is not None
    columns, fetched, _ = result
    return _render_csv_response(columns, fetched[:limit], filename)


def _handle_upload(bucket: Bucket, headers: Mapping[str, str] | None, body: bytes) -> Response:
    raw_ct = _header_get(headers, "content-type") or ""
    try:
        payload = _upload.ingest_upload(bucket, raw_ct, body)
    except (sqlite3.OperationalError, LaceleafError) as exc:
        return _map_table_write_error(exc)
    return _json_response(200, payload, extra_headers=(("Cache-Control", "no-store"),))


def _is_forbidden_table_name(name: str) -> bool:
    if is_internal_name(name) or name.lower() in PROTECTED_NAMES:
        return True
    return any(seg.startswith("_") for seg in name.split("."))


def _parse_key_spec(raw: Any) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        if not raw.strip():
            raise LaceleafError("invalid_argument", "key column name must be non-empty")
        return (raw,)
    if isinstance(raw, list) and raw and all(isinstance(k, str) and k.strip() for k in raw):
        if len(set(raw)) != len(raw):
            raise LaceleafError("invalid_argument", f"duplicate column in key={raw!r}")
        return tuple(raw)
    raise LaceleafError("invalid_argument", f"key must be a non-empty string or list of strings, not {raw!r}")


def _infer_key_type_from_rows(col: str, rows: Sequence[Mapping[str, Any]]) -> str | None:
    for r in rows:
        v = r.get(col)
        if v is None:
            continue
        if type(v) is bool:
            return "BOOLEAN"
        if type(v) is int:
            return "BIGINT"
        if type(v) is float:
            return "DOUBLE"
        if isinstance(v, str):
            return "VARCHAR"
    return None


def _coerce_key_scalar(val: Any, duck_type: str | None, *, from_string_key: bool = False) -> Any:
    if not from_string_key or not isinstance(val, str) or not duck_type:
        return val
    dt = duck_type.upper()
    if dt in _INT_KEY_TYPES:
        try:
            return int(val)
        except ValueError:
            raise LaceleafError("invalid_argument", f"expected integer key value, not {val!r}") from None
    if dt in _FLOAT_KEY_TYPES:
        try:
            out = float(val)
        except ValueError:
            raise LaceleafError("invalid_argument", f"expected numeric key value, not {val!r}") from None
        if not math.isfinite(out):
            raise LaceleafError("invalid_argument", f"expected finite numeric key value, not {val!r}")
        return out
    if dt == "BOOLEAN":
        low = val.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
        raise LaceleafError("invalid_argument", f"expected boolean key value, not {val!r}")
    return val


def _parse_delete_keys(
    raw_keys: list[Any],
    key_tuple: tuple[str, ...],
    schema_map: Mapping[str, str],
) -> list[Any]:
    n_keys = len(key_tuple)
    out: list[Any] = []
    for item in raw_keys:
        if n_keys == 1:
            if isinstance(item, (list, dict)):
                raise LaceleafError("invalid_argument", f"delete_keys entries for single key {key_tuple[0]!r} must be scalars")
            out.append(_coerce_key_scalar(item, schema_map.get(key_tuple[0])))
        else:
            if not isinstance(item, list) or len(item) != n_keys:
                raise LaceleafError("invalid_argument", f"delete_keys entries for composite key {list(key_tuple)} must be {n_keys}-element arrays")
            if any(isinstance(v, (list, dict)) for v in item):
                raise LaceleafError("invalid_argument", "composite key elements must be scalars")
            out.append(tuple(_coerce_key_scalar(v, schema_map.get(k)) for k, v in zip(key_tuple, item, strict=True)))
    return out


def _parse_expected_key(
    raw_k: Any,
    key_tuple: tuple[str, ...],
    key_types: Sequence[str | None],
    *,
    keys_are_json_strings: bool,
) -> Any:
    n_keys = len(key_tuple)
    if n_keys == 1:
        if isinstance(raw_k, (list, dict)):
            raise LaceleafError("invalid_argument", f"expected_unit_refs key for {key_tuple[0]!r} must be a scalar")
        return _coerce_key_scalar(raw_k, key_types[0], from_string_key=keys_are_json_strings)
    parsed_parts: Any = raw_k
    if keys_are_json_strings and isinstance(raw_k, str):
        try:
            parsed_parts = json.loads(raw_k)
        except json.JSONDecodeError:
            raise LaceleafError(
                "invalid_argument",
                f"composite key {raw_k!r} in expected_unit_refs must be a JSON-encoded {n_keys}-element array",
            ) from None
    if not isinstance(parsed_parts, list) or len(parsed_parts) != n_keys:
        raise LaceleafError(
            "invalid_argument",
            f"composite key in expected_unit_refs must be a {n_keys}-element array for key {list(key_tuple)}",
        )
    if any(isinstance(v, (list, dict)) for v in parsed_parts):
        raise LaceleafError("invalid_argument", "composite key elements must be scalars")
    return tuple(
        _coerce_key_scalar(v, kt, from_string_key=False) for v, kt in zip(parsed_parts, key_types, strict=True)
    )


def _parse_expected_unit_refs(
    raw_expected: Any,
    key_tuple: tuple[str, ...],
    schema_map: Mapping[str, str],
    rows: Sequence[Mapping[str, Any]],
) -> dict[Any, str | None] | None:
    if raw_expected is None:
        return None
    key_types = [schema_map.get(k) or _infer_key_type_from_rows(k, rows) for k in key_tuple]
    if isinstance(raw_expected, dict):
        items: Iterable[tuple[Any, Any]] = raw_expected.items()
        keys_are_json_strings = True
    elif isinstance(raw_expected, list):
        if any(not isinstance(e, list) or len(e) != 2 for e in raw_expected):
            raise LaceleafError("invalid_argument", "expected_unit_refs array entries must be [key, unit_ref] pairs")
        items = [(e[0], e[1]) for e in raw_expected]
        keys_are_json_strings = False
    else:
        raise LaceleafError("invalid_argument", "expected_unit_refs must be a JSON object, list of pairs, or null")

    out: dict[Any, str | None] = {}
    for raw_k, exp_ref in items:
        if exp_ref is not None and not isinstance(exp_ref, str):
            raise LaceleafError("invalid_argument", f"expected_unit_refs values must be string or null, not {exp_ref!r}")
        coerced_k = _parse_expected_key(raw_k, key_tuple, key_types, keys_are_json_strings=keys_are_json_strings)
        if coerced_k in out:
            raise LaceleafError("invalid_argument", f"duplicate key in expected_unit_refs: {coerced_k!r}")
        out[coerced_k] = exp_ref
    return out


def _find_conflict_keys(
    expected: Mapping[Any, str | None],
    current_map: Mapping[tuple[Any, ...], tuple[str, str]],
    n_keys: int,
) -> list[Any]:
    conflicts: list[Any] = []
    for raw_k, exp_ref in expected.items():
        kt = _normalize_key(raw_k, n_keys)
        cur = current_map.get(kt)
        matched = (cur is None) if exp_ref is None else (cur is not None and cur[0] == exp_ref)
        if not matched:
            conflicts.append(kt[0] if n_keys == 1 else list(kt))
    return conflicts


@dataclass(frozen=True, slots=True)
class _TableRowsReq:
    rows: list[dict[str, Any]]
    delete_keys: list[Any]
    key: tuple[str, ...] | None
    partial: bool
    expected_unit_refs: Any


def _parse_table_rows_request(body: bytes) -> tuple[_TableRowsReq | None, Response | None]:
    data, err = _parse_json_body(body)
    if err is not None:
        return None, err
    assert data is not None
    try:
        raw_mode = data.get("mode", "append")
        if raw_mode is not None and raw_mode != "append":
            raise LaceleafError("invalid_argument", f"only mode='append' is allowed, not {raw_mode!r}")
        raw_rows = data.get("rows")
        if raw_rows is None:
            rows: list[dict[str, Any]] = []
        elif isinstance(raw_rows, list) and all(isinstance(r, dict) for r in raw_rows):
            rows = raw_rows
        else:
            raise LaceleafError("invalid_argument", "rows must be a JSON array of objects")
        raw_deletes = data.get("delete_keys")
        if raw_deletes is None:
            delete_keys_raw: list[Any] = []
        elif isinstance(raw_deletes, list):
            delete_keys_raw = raw_deletes
        else:
            raise LaceleafError("invalid_argument", "delete_keys must be a JSON array")
        if len(rows) + len(delete_keys_raw) > _MAX_MUTATION_OPS:
            raise LaceleafError("invalid_argument", f"rows + delete_keys exceeds maximum of {_MAX_MUTATION_OPS} per request")
        raw_partial = data.get("partial", False)
        if type(raw_partial) is not bool:
            raise LaceleafError("invalid_argument", f"partial must be a boolean, not {raw_partial!r}")
        parsed_key = _parse_key_spec(data.get("key"))
    except LaceleafError as exc:
        return None, _no_store_error(400, exc.code, exc.message)
    return _TableRowsReq(rows, delete_keys_raw, parsed_key, raw_partial, data.get("expected_unit_refs")), None


def _resolve_table_write_target(
    name: str,
    before_desc: Any,
    req: _TableRowsReq,
) -> tuple[tuple[str, ...], dict[str, str]]:
    if before_desc is not None:
        if is_internal_descriptor(before_desc):
            raise LaceleafError("forbidden", f"cannot write to internal relation {name!r}")
        if before_desc.policy != "keyed":
            raise LaceleafError("policy_violation", f"{name!r} is a {before_desc.policy!r} relation, not a keyed table")
        if before_desc.keys and req.key is not None and req.key != before_desc.keys:
            raise LaceleafError("key_differs", f"{name!r} is keyed by {list(before_desc.keys)}, not {list(req.key)}")
        if not before_desc.keys and not req.rows and (req.delete_keys or req.expected_unit_refs is not None):
            raise LaceleafError("invalid_argument", f"table {name!r} has no key, so rows cannot be deleted or checked by key")
        key_tuple = req.key if req.key is not None else before_desc.keys
        if req.delete_keys and not key_tuple:
            raise LaceleafError("invalid_argument", f"table {name!r} has no key, so rows cannot be deleted by key")
        if req.expected_unit_refs is not None and not key_tuple:
            raise LaceleafError("invalid_argument", f"table {name!r} has no key, so expected_unit_refs is not supported")
        return key_tuple, dict(before_desc.schema)
    if not req.rows and req.delete_keys:
        raise LaceleafError("unknown_name", f"there is no table named {name!r} in this bucket")
    if not req.rows and not req.delete_keys:
        raise LaceleafError("invalid_argument", "rows or delete_keys must be non-empty")
    if req.key is None:
        raise LaceleafError("invalid_argument", f"key is required when creating new table {name!r}")
    return req.key, {}


def _run_table_rows_tx(bucket: Bucket, name: str, req: _TableRowsReq) -> tuple[WriteSummary, str | None]:
    conflict_msg: str | None = None
    summary = WriteSummary()
    try:
        with bucket.core.transaction() as tx:
            before_desc = tx.relations.get(name)
            key_tuple, schema_map = _resolve_table_write_target(name, before_desc, req)
            norm_delete_keys = _parse_delete_keys(req.delete_keys, key_tuple, schema_map) if req.delete_keys else []
            norm_expected = (
                _parse_expected_unit_refs(req.expected_unit_refs, key_tuple, schema_map, req.rows)
                if req.expected_unit_refs is not None
                else None
            )
            try:
                if not req.rows and not norm_delete_keys and not norm_expected:
                    summary = WriteSummary()
                elif not req.rows and norm_delete_keys:
                    summary = bucket.core.delete_rows(
                        name, keys=norm_delete_keys, expected_unit_refs=norm_expected, _transaction=tx
                    )
                else:
                    summary = bucket.core.write_keyed(
                        name,
                        req.rows,
                        keys=key_tuple,
                        mode="append",
                        delete_keys=norm_delete_keys or None,
                        partial=req.partial,
                        expected_unit_refs=norm_expected,
                        _transaction=tx,
                    )
            except LaceleafError as exc:
                if exc.code == "conflict" and norm_expected:
                    cur_map = bucket.core._current_key_state(before_desc) if before_desc is not None else {}
                    c_keys = _find_conflict_keys(norm_expected, cur_map, len(key_tuple))
                    conflict_msg = exc.message
                    raise _NoOpWrite(WriteSummary(unchanged=len(cur_map), conflicts=tuple(c_keys))) from None
                raise
            if summary.conflicts or tx.relations.get(name) == before_desc:
                raise _NoOpWrite(summary)
    except _NoOpWrite as noop:
        summary = noop.summary
    return summary, conflict_msg


def _map_table_write_error(exc: Exception) -> Response:
    if isinstance(exc, sqlite3.OperationalError):
        msg = str(exc)
        low = msg.lower()
        if "locked" in low or "busy" in low:
            return _no_store_error(503, "bucket_busy", f"database is busy: {msg}", extra_headers=(("Retry-After", "1"),))
        status, code = (403, "read_only") if "readonly" in low else (500, "sqlite_error")
        return _no_store_error(status, code, msg)
    assert isinstance(exc, LaceleafError)
    if exc.code == "bucket_busy":
        return _no_store_error(503, exc.code, exc.message, extra_headers=(("Retry-After", "1"),))
    if exc.code in ("read_only", "forbidden"):
        status, code = 403, exc.code
    elif exc.code in _NOT_FOUND_CODES:
        status, code = 404, "not_found"
    elif exc.code in ("policy_violation", "conflict"):
        status, code = 409, exc.code
    elif exc.code == "closed":
        status, code = 500, exc.code
    else:
        status, code = 400, exc.code
    return _no_store_error(status, code, exc.message)


def _handle_table_rows(bucket: Bucket, name: str, body: bytes) -> Response:
    try:
        if not name:
            raise LaceleafError("invalid_argument", "table name is required")
        if _is_forbidden_table_name(name):
            raise LaceleafError("forbidden", f"cannot write to internal or protected relation {name!r}")
        low = name.lower()
        if low == REVIEWS:
            raise LaceleafError(
                "forbidden",
                f"cannot write to managed review table {name!r}; use the POST reviews endpoint instead",
            )
        if low == SAMPLES:
            raise LaceleafError(
                "forbidden",
                f"cannot write to managed review table {name!r}; use review_sample() instead",
            )
        parse_relation_name(name)
        bucket.writable()
    except LaceleafError as exc:
        return _map_table_write_error(exc)

    req, err = _parse_table_rows_request(body)
    if err is not None:
        return err
    assert req is not None
    try:
        summary, conflict_msg = _run_table_rows_tx(bucket, name, req)
    except (sqlite3.OperationalError, LaceleafError) as exc:
        return _map_table_write_error(exc)

    if summary.added or summary.changed or summary.removed:
        bucket._release_cached_handles(drop_warm_conn=True)

    seen: dict[str, Any] = {}
    payload: dict[str, Any] = {
        "added": summary.added,
        "changed": summary.changed,
        "unchanged": summary.unchanged,
        "removed": summary.removed,
        "conflicts": [_json_value(c, False, False, seen) for c in summary.conflicts],
        "revision": bucket.revision,
    }
    if conflict_msg is not None or summary.conflicts:
        payload["error"] = {"code": "conflict", "message": conflict_msg or f"conflict writing to {name!r}"}
        return _json_response(409, payload, extra_headers=(("Cache-Control", "no-store"),))
    return _json_response(200, payload, extra_headers=(("Cache-Control", "no-store"),))


@dataclass(frozen=True, slots=True)
class _ReviewReq:
    layer: str
    target: str
    verdict: str
    aspect: str
    note: str
    reviewer: str
    sample: str | None


def _require_utf8_str(val: Any, field: str, *, non_empty: bool = False) -> str:
    if not isinstance(val, str) or (non_empty and not val.strip()):
        kind = "a non-empty string" if non_empty else f"a string, not {val!r}"
        raise LaceleafError("invalid_argument", f"{field} must be {kind}")
    try:
        return ensure_utf8(val)
    except UnicodeEncodeError:
        raise LaceleafError("invalid_argument", f"{field} must be valid UTF-8") from None


def _parse_review_request(body: bytes) -> tuple[_ReviewReq | None, Response | None]:
    data, err = _parse_json_body(body)
    if err is not None:
        return None, err
    assert data is not None
    try:
        unknown = sorted(set(data) - _REVIEW_REQUEST_KEYS)
        if unknown:
            raise LaceleafError("invalid_argument", f"unknown field(s): {', '.join(unknown)}")
        layer = _require_utf8_str(data.get("layer"), "layer", non_empty=True)
        target = _require_utf8_str(data.get("target"), "target", non_empty=True)
        verdict = _require_utf8_str(data.get("verdict"), "verdict", non_empty=True)
        aspect = _require_utf8_str(data.get("aspect", ""), "aspect")
        note = _require_utf8_str(data.get("note", ""), "note")
        reviewer = _require_utf8_str(data.get("reviewer", ""), "reviewer")
        raw_sample = data.get("sample", None)
        if raw_sample is None:
            sample: str | None = None
        elif isinstance(raw_sample, str):
            sample = _require_utf8_str(raw_sample, "sample")
        else:
            raise LaceleafError("invalid_argument", f"sample must be a string or null, not {raw_sample!r}")
    except LaceleafError as exc:
        return None, _no_store_error(400, exc.code, exc.message)
    return _ReviewReq(layer, target, verdict, aspect, note, reviewer, sample), None


def _handle_reviews(bucket: Bucket, body: bytes) -> Response:
    req, err = _parse_review_request(body)
    if err is not None:
        return err
    assert req is not None
    try:
        review_id = bucket.review(
            req.layer,
            req.target,
            req.verdict,
            aspect=req.aspect,
            note=req.note,
            reviewer=req.reviewer,
            sample=req.sample,
        )
        bucket._release_cached_handles(drop_warm_conn=True)
        revision = bucket.revision
    except (sqlite3.OperationalError, LaceleafError) as exc:
        return _map_table_write_error(exc)
    return _json_response(
        200,
        {"review_id": review_id, "revision": revision},
        extra_headers=(("Cache-Control", "no-store"),),
    )


def _strip_prefix(path: str, prefix: str) -> str | None:
    clean = _clean_prefix(prefix)
    if not clean:
        return path[1:] if path.startswith("/") else None
    if path == clean:
        return ""
    if path.startswith(clean + "/"):
        return path[len(clean) + 1 :]
    return None


def _dispatch_export_or_upload(
    bucket: Bucket,
    verb: str,
    route: str,
    headers: Mapping[str, str] | None,
    body: bytes,
    *,
    query_timeout: float,
    allow_upload: bool,
) -> Response | None:
    if route == "export":
        if verb == "POST":
            return _check_post_csrf(headers) or _handle_export_post(bucket, body, query_timeout=query_timeout)
        return None if verb in ("GET", "HEAD") else _method_not_allowed(verb, "GET, HEAD, POST")
    if route == "upload":
        if verb != "POST":
            return _for_method(_method_not_allowed(verb, "POST"), verb)
        if not allow_upload:
            return _no_store_error(403, "forbidden", "uploads are not enabled on this host")
        return _check_post_csrf(headers, expected_content_type="multipart/form-data") or _handle_upload(
            bucket, headers, body
        )
    return None


def _dispatch_post_route(
    bucket: Bucket,
    verb: str,
    route: str,
    sep: str,
    rest: str,
    headers: Mapping[str, str] | None,
    body: bytes,
    *,
    path_is_decoded: bool,
    query_timeout: float,
    allow_upload: bool,
) -> Response | None:
    if not sep and route in ("export", "upload"):
        return _dispatch_export_or_upload(
            bucket, verb, route, headers, body, query_timeout=query_timeout, allow_upload=allow_upload
        )
    action: Callable[[], Response] | None = None
    if route == "query" and not sep:
        action = functools.partial(_handle_query, bucket, body, query_timeout=query_timeout)
    elif route == "reviews" and not sep:
        action = functools.partial(_handle_reviews, bucket, body)
    elif route == "tables" and sep:
        parts = rest.split("/")
        if len(parts) == 2 and parts[1] == "rows":
            table_name = parts[0] if path_is_decoded else unquote(parts[0])
            action = functools.partial(_handle_table_rows, bucket, table_name, body)
    if action is None:
        return None
    if verb != "POST":
        return _for_method(_method_not_allowed(verb, "POST"), verb)
    return _check_post_csrf(headers) or action()


def _dispatch_get_route(
    bucket: Bucket,
    verb: str,
    route: str,
    sep: str,
    rest: str,
    path: str,
    qs: Mapping[str, list[str]],
    headers: Mapping[str, str] | None,
    *,
    path_is_decoded: bool,
    query_timeout: float,
) -> Response:
    if sep:
        ref = rest if path_is_decoded else unquote(rest)
        sep_handlers: dict[str, Callable[[], Response]] = {
            "page": lambda: _handle_page(bucket, ref, qs, headers),
            "page-text": lambda: _handle_page_text(bucket, ref, qs),
            "file": lambda: _handle_file(bucket, ref, headers, apply_range=(verb == "GET")),
            "peaks": lambda: _handle_peaks(bucket, ref, qs, headers),
            "tables": lambda: _handle_tables(bucket, rest, qs, path_is_decoded=path_is_decoded),
            "ui": lambda: _handle_ui(rest, headers, path_is_decoded=path_is_decoded),
        }
        fn = sep_handlers.get(route)
    else:
        plain_handlers: dict[str, Callable[[], Response]] = {
            "revision": lambda: _handle_revision(bucket, headers),
            "text": lambda: _handle_text(bucket, qs),
            "citations": lambda: _handle_citations(bucket, qs.get("ref", [])),
            "citation": lambda: _handle_citation(bucket, _query_one(qs, "ref") or "", qs),
            "crop": lambda: _handle_crop(bucket, qs, headers),
            "export": lambda: _handle_export_get(bucket, qs, query_timeout=query_timeout),
        }
        fn = plain_handlers.get(route)
    return fn() if fn is not None else _error_response(404, "not_found", f"unknown route: {path}")


def dispatch(
    bucket: Bucket,
    method: str,
    path: str,
    query: str = "",
    headers: Mapping[str, str] | None = None,
    *,
    body: bytes = b"",
    prefix: str = "/laceleaf",
    path_is_decoded: bool = False,
    query_timeout: float = _DEFAULT_QUERY_TIMEOUT,
    allow_upload: bool = False,
) -> Response | None:
    """Route a Laceleaf UI request. Returns `None` if `path` does not match `prefix`."""
    if not path_is_decoded and not query and "?" in path:
        path, _, query = path.partition("?")
    rel = _strip_prefix(path, prefix)
    if rel is None:
        return None
    verb = method.upper()
    route, sep, rest = rel.partition("/")
    post_resp = _dispatch_post_route(
        bucket,
        verb,
        route,
        sep,
        rest,
        headers,
        body,
        path_is_decoded=path_is_decoded,
        query_timeout=query_timeout,
        allow_upload=allow_upload,
    )
    if post_resp is not None:
        return post_resp
    if verb not in ("GET", "HEAD"):
        return _method_not_allowed(verb, "GET, HEAD")
    qs = parse_qs(query, keep_blank_values=True)
    resp = _dispatch_get_route(
        bucket,
        verb,
        route,
        sep,
        rest,
        path,
        qs,
        headers,
        path_is_decoded=path_is_decoded,
        query_timeout=query_timeout,
    )
    return _for_method(resp, verb)


# ---------------------------------------------------------------------------
# Framework adapters (stdlib http.server, WSGI, ASGI)
# ---------------------------------------------------------------------------


def _parse_content_length(
    headers: Mapping[str, str] | None,
) -> tuple[int | None, Response | None]:
    raw_cl = _header_get(headers, "content-length")
    if raw_cl is None or not raw_cl.strip():
        return None, None
    try:
        cl = int(raw_cl.strip())
    except ValueError:
        return None, _error_response(
            400,
            "invalid_argument",
            f"invalid Content-Length header: {raw_cl!r}",
            extra_headers=(("Cache-Control", "no-store"),),
        )
    if cl < 0:
        return None, _error_response(
            400,
            "invalid_argument",
            f"negative Content-Length header: {cl}",
            extra_headers=(("Cache-Control", "no-store"),),
        )
    return cl, None


def _with_connection_close(resp: Response) -> Response:
    if any(k.lower() == "connection" for k, _ in resp.headers):
        return resp
    return Response(
        status=resp.status,
        headers=(*resp.headers, ("Connection", "close")),
        body=resp.body,
        file_path=resp.file_path,
        byte_range=resp.byte_range,
    )


def _read_stream(
    stream: Any,
    content_length: int | None,
) -> tuple[bytes | None, Response | None]:
    if stream is None:
        if content_length is not None and content_length > 0:
            return None, _no_store_error(400, "invalid_argument", "incomplete request body")
        return b"", None
    buf = bytearray()
    if content_length is not None:
        remaining = content_length
        while remaining > 0:
            chunk = stream.read(min(_CHUNK_SIZE, remaining))
            if not chunk:
                break
            buf.extend(chunk)
            remaining -= len(chunk)
        if remaining > 0:
            return None, _no_store_error(400, "invalid_argument", "incomplete request body")
        return bytes(buf), None
    while True:
        chunk = stream.read(_CHUNK_SIZE)
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf), None


def _http_headers(handler: BaseHTTPRequestHandler) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, val in handler.headers.items():
        lk = key.lower()
        headers[lk] = f"{headers[lk]}, {val}" if lk in headers else val
    return headers


def _read_http_post_body(
    handler: BaseHTTPRequestHandler,
    headers: Mapping[str, str],
) -> tuple[bytes, Response | None, bool]:
    cl, resp = _parse_content_length(headers)
    if resp is not None:
        return b"", resp, True
    if cl is not None:
        body_opt, read_resp = _read_stream(handler.rfile, cl)
        if read_resp is not None:
            return b"", read_resp, True
        return body_opt or b"", None, False
    if _header_get(headers, "transfer-encoding"):
        resp_411 = _no_store_error(411, "length_required", "Content-Length header is required")
        return b"", resp_411, True
    return b"", None, False


def handle_http(
    handler: BaseHTTPRequestHandler,
    bucket: Bucket,
    *,
    prefix: str = "/laceleaf",
    query_timeout: float = _DEFAULT_QUERY_TIMEOUT,
    allow_upload: bool = False,
) -> bool:
    """Handle a `BaseHTTPRequestHandler` request if its path matches `prefix`."""
    parts = urlsplit(handler.path)
    if _strip_prefix(parts.path, prefix) is None:
        return False
    headers = _http_headers(handler)
    body, resp, close_conn = _read_http_post_body(handler, headers) if handler.command.upper() == "POST" else (b"", None, False)
    if resp is None:
        resp = dispatch(
            bucket,
            handler.command,
            parts.path,
            parts.query,
            headers,
            body=body,
            prefix=prefix,
            query_timeout=query_timeout,
            allow_upload=allow_upload,
        )
    if resp is None:
        return False
    if close_conn:
        resp = _with_connection_close(resp)
        handler.close_connection = True
    try:
        handler.send_response(resp.status)
        for key, val in resp.headers:
            handler.send_header(key, val)
        handler.end_headers()
        with contextlib.closing(resp.iter_chunks()) as chunks:
            for chunk in chunks:
                handler.wfile.write(chunk)
    except (BrokenPipeError, ConnectionResetError):
        return True
    return True


def _decode_wsgi_path(raw: str) -> str:
    try:
        return raw.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return raw


def _wsgi_headers(environ: Mapping[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, val in environ.items():
        if key.startswith("HTTP_") and isinstance(val, str):
            headers[key[5:].replace("_", "-").lower()] = val
        elif key in ("CONTENT_TYPE", "CONTENT_LENGTH") and isinstance(val, str) and val:
            headers[key.replace("_", "-").lower()] = val
    return headers


WSGIApp = Callable[[Mapping[str, Any], Callable[..., Any]], Iterable[bytes]]


def _read_wsgi_body(environ: Mapping[str, Any], headers: Mapping[str, str]) -> tuple[bytes, Response | None]:
    stream = environ.get("wsgi.input")
    cl, err = _parse_content_length(headers)
    if err is not None:
        return b"", err
    if cl is not None or environ.get("wsgi.input_terminated"):
        body_opt, read_err = _read_stream(stream, cl)
        return body_opt or b"", read_err
    if _header_get(headers, "transfer-encoding"):
        return b"", _no_store_error(411, "length_required", "Content-Length header is required")
    return b"", None


def wsgi_app(
    bucket: Bucket,
    *,
    prefix: str = "/laceleaf",
    fallback: WSGIApp | None = None,
    query_timeout: float = _DEFAULT_QUERY_TIMEOUT,
    allow_upload: bool = False,
) -> WSGIApp:
    """Return a WSGI 1.0 callable serving Laceleaf routes under `prefix`."""

    def app(environ: Mapping[str, Any], start_response: Callable[..., Any]) -> Iterable[bytes]:
        method = str(environ.get("REQUEST_METHOD", "GET"))
        path = _decode_wsgi_path(str(environ.get("PATH_INFO", "")))
        query = str(environ.get("QUERY_STRING", ""))
        if _strip_prefix(path, prefix) is None:
            if fallback is not None:
                return fallback(environ, start_response)
            resp = _for_method(_error_response(404, "not_found", f"not found: {path}"), method.upper())
            start_response(f"{resp.status} {_status_phrase(resp.status)}", list(resp.headers))
            return resp.iter_chunks()
        headers = _wsgi_headers(environ)
        body, resp_opt = _read_wsgi_body(environ, headers) if method.upper() == "POST" else (b"", None)
        if resp_opt is None:
            resp_opt = dispatch(
                bucket,
                method,
                path,
                query,
                headers,
                body=body,
                prefix=prefix,
                path_is_decoded=True,
                query_timeout=query_timeout,
                allow_upload=allow_upload,
            )
        assert resp_opt is not None
        start_response(f"{resp_opt.status} {_status_phrase(resp_opt.status)}", list(resp_opt.headers))
        return resp_opt.iter_chunks()

    return app


ASGIScope = Mapping[str, Any]
ASGIReceive = Callable[[], Awaitable[Mapping[str, Any]]]
ASGISend = Callable[[Mapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[ASGIScope, ASGIReceive, ASGISend], Awaitable[None]]


def _asgi_headers(scope: ASGIScope) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw_k, raw_v in scope.get("headers", ()):
        k = raw_k.decode("latin-1").lower()
        v = raw_v.decode("latin-1")
        headers[k] = f"{headers[k]}, {v}" if k in headers else v
    return headers


def _strip_asgi_root_path(path: str, root_path: str, *, encoded: bool = False) -> str:
    root = _clean_prefix(root_path)
    if not root:
        return path
    candidates = (root, quote(root, safe="/")) if encoded else (root,)
    for prefix in candidates:
        if path == prefix:
            return "/"
        if path.startswith(prefix + "/"):
            return path[len(prefix) :]
    return path


def _resolve_asgi_path_and_query(scope: ASGIScope) -> tuple[str, bool, str]:
    root_path = str(scope.get("root_path") or "")
    raw_path = scope.get("raw_path")
    if isinstance(raw_path, (bytes, bytearray)) and raw_path:
        raw_bytes = bytes(raw_path).partition(b"?")[0]
        try:
            decoded = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decoded = raw_bytes.decode("latin-1")
        path = _strip_asgi_root_path(decoded, root_path, encoded=True)
        path_is_decoded = False
    else:
        path = _strip_asgi_root_path(str(scope.get("path", "")), root_path)
        path_is_decoded = True
    raw_query = scope.get("query_string", b"")
    query = raw_query.decode("latin-1") if isinstance(raw_query, (bytes, bytearray)) else str(raw_query)
    return path, path_is_decoded, query


async def _read_asgi_body(
    headers: Mapping[str, str],
    receive: ASGIReceive,
) -> tuple[bytes | None, Response | None, bool]:
    _, cl_err = _parse_content_length(headers)
    if cl_err is not None:
        return None, cl_err, False
    buf = bytearray()
    while True:
        msg = await receive()
        msg_type = msg.get("type")
        if msg_type == "http.disconnect":
            return None, None, True
        if msg_type == "http.request":
            chunk = msg.get("body", b"")
            if chunk:
                buf.extend(chunk)
            if not msg.get("more_body", False):
                return bytes(buf), None, False


async def _send_asgi_response(resp: Response, receive: ASGIReceive, send: ASGISend) -> None:
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in resp.headers]
    await send({"type": "http.response.start", "status": resp.status, "headers": raw_headers})
    if resp.file_path is None:
        await send({"type": "http.response.body", "body": resp.body, "more_body": False})
        return
    # Some servers discard sends after a seek. Watch the connection so
    # an abandoned range doesn't keep reading to the end of the video.
    incoming = asyncio.ensure_future(receive())
    chunk_iter = resp.iter_chunks()
    try:
        pending = await asyncio.to_thread(next, chunk_iter, None)
        if pending is None:
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return
        while True:
            if incoming.done():
                if incoming.result()["type"] == "http.disconnect":
                    return
                incoming = asyncio.ensure_future(receive())
            nxt = await asyncio.to_thread(next, chunk_iter, None)
            if nxt is None:
                await send({"type": "http.response.body", "body": pending, "more_body": False})
                return
            await send({"type": "http.response.body", "body": pending, "more_body": True})
            pending = nxt
    finally:
        incoming.cancel()
        chunk_iter.close()
        with contextlib.suppress(asyncio.CancelledError):
            await incoming


def asgi_app(
    bucket: Bucket,
    *,
    prefix: str = "/laceleaf",
    fallback: ASGIApp | None = None,
    query_timeout: float = _DEFAULT_QUERY_TIMEOUT,
    allow_upload: bool = False,
) -> ASGIApp:
    """Return an ASGI 3.0 callable serving Laceleaf routes under `prefix`."""

    async def app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        if scope.get("type") != "http":
            if fallback is not None:
                await fallback(scope, receive, send)
                return
            raise LaceleafError("invalid_argument", f"unsupported ASGI scope type: {scope.get('type')!r}")
        method = str(scope.get("method", "GET"))
        path, path_is_decoded, query = _resolve_asgi_path_and_query(scope)
        if _strip_prefix(path, prefix) is None:
            if fallback is not None:
                await fallback(scope, receive, send)
                return
            resp: Response | None = _for_method(
                _error_response(404, "not_found", f"not found: {path}"), method.upper()
            )
        else:
            headers = _asgi_headers(scope)
            resp = None
            body = b""
            if method.upper() == "POST":
                body_opt, resp, disconnected = await _read_asgi_body(headers, receive)
                if disconnected:
                    return
                body = body_opt or b""
            if resp is None:
                resp = await asyncio.to_thread(
                    dispatch,
                    bucket,
                    method,
                    path,
                    query,
                    headers,
                    body=body,
                    prefix=prefix,
                    path_is_decoded=path_is_decoded,
                    query_timeout=query_timeout,
                    allow_upload=allow_upload,
                )
        assert resp is not None
        await _send_asgi_response(resp, receive, send)

    return app
