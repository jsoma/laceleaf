"""Pure-stdlib multipart/form-data parser and file-upload handler for `laceleaf.ui`."""
from __future__ import annotations

import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

from ..citations import PROTECTED_NAMES, is_internal_name
from ..errors import LaceleafError
from ..pipeline.reviews import REVIEWS, SAMPLES
from ..schema import check_name

if TYPE_CHECKING:
    from ..bucket import Bucket

_MAX_BOUNDARY_LEN = 200
_MAX_FILENAME_BYTES = 200
_TRUE_VALUES = frozenset({"1", "true", "yes"})
_FALSE_VALUES = frozenset({"0", "false", "no", ""})
_PARAM_RE = re.compile(
    r';\s*([A-Za-z0-9!#$%&\'*+\-.^_`|~]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^;\s]*))'
)
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True, slots=True)
class MultipartPart:
    """One parsed part from a `multipart/form-data` request body."""

    name: str
    filename: str | None
    content_type: str | None
    body: bytes


def _parse_header_params(header_value: str) -> tuple[str, dict[str, str]]:
    """Parse a MIME header value into `(main_value, {param_lower: value})`."""
    semi = header_value.find(";")
    if semi < 0:
        return header_value.strip().lower(), {}
    main = header_value[:semi].strip().lower()
    params: dict[str, str] = {}
    for match in _PARAM_RE.finditer(header_value, semi):
        key = match.group(1).lower()
        params[key] = (
            match.group(2).replace('\\"', '"') if match.group(2) is not None else (match.group(3) or "")
        )
    return main, params


def _extract_boundary(content_type: str) -> bytes:
    """Extract and validate the multipart boundary bytes from `Content-Type`."""
    main, params = _parse_header_params(content_type)
    if main != "multipart/form-data":
        raise LaceleafError("invalid_argument", "Content-Type must be multipart/form-data")
    raw = params.get("boundary", "").strip()
    if not raw or len(raw) > _MAX_BOUNDARY_LEN or any(ch in raw for ch in ("\r", "\n")):
        raise LaceleafError("invalid_argument", "missing or invalid multipart boundary")
    try:
        return raw.encode("ascii")
    except UnicodeEncodeError:
        raise LaceleafError("invalid_argument", "multipart boundary must be ASCII") from None


def _decode_rfc5987(value: str) -> str | None:
    """Decode an RFC 5987 `charset'lang'percent-encoded` parameter value."""
    first = value.find("'")
    if first < 0:
        return None
    second = value.find("'", first + 1)
    if second < 0:
        return None
    charset = value[:first].strip() or "utf-8"
    encoded = value[second + 1 :]
    try:
        return unquote(encoded, encoding=charset, errors="strict")
    except (LookupError, UnicodeDecodeError):
        return None


def _unfold_headers(raw_headers: bytes) -> dict[str, str]:
    unfolded: list[str] = []
    for raw_line in raw_headers.replace(b"\r\n", b"\n").split(b"\n"):
        if not raw_line:
            continue
        text = raw_line.decode("utf-8", errors="surrogateescape")
        if text[0] in (" ", "\t") and unfolded:
            unfolded[-1] += " " + text.strip()
        else:
            unfolded.append(text)
    headers: dict[str, str] = {}
    for line in unfolded:
        colon = line.find(":")
        if colon > 0:
            headers[line[:colon].strip().lower()] = line[colon + 1 :].strip()
    return headers


def _parse_part_headers(raw_headers: bytes) -> tuple[str, str | None, str | None]:
    """Parse raw MIME part headers into `(field_name, filename_or_None, content_type_or_None)`."""
    headers = _unfold_headers(raw_headers)
    disp = headers.get("content-disposition")
    if not disp:
        raise LaceleafError("invalid_argument", "multipart part is missing Content-Disposition header")
    main, params = _parse_header_params(disp)
    if main != "form-data":
        raise LaceleafError("invalid_argument", f"unsupported Content-Disposition type: {main!r}")
    name = params.get("name")
    if not name:
        raise LaceleafError("invalid_argument", "multipart part is missing field name")
    filename = _decode_rfc5987(params["filename*"]) if "filename*" in params else None
    if filename is None and "filename" in params:
        filename = params["filename"]
    if filename is not None:
        filename = filename.encode("utf-8", errors="replace").decode("utf-8")
    return name, filename, headers.get("content-type")


def _is_boundary_end(body: bytes, pos: int) -> bool:
    if body[pos : pos + 2] == b"--":
        return True
    n = len(body)
    while pos < n and body[pos] in (32, 9):
        pos += 1
    return body[pos : pos + 2] == b"\r\n" or body[pos : pos + 1] == b"\n"


def _find_opening_boundary(body: bytes, delim: bytes) -> int:
    if body.startswith(delim) and _is_boundary_end(body, len(delim)):
        return len(delim)
    lf_delim = b"\n" + delim
    search = 0
    while True:
        idx = body.find(lf_delim, search)
        if idx < 0:
            raise LaceleafError("invalid_argument", "multipart body does not contain opening boundary")
        delim_end = idx + len(lf_delim)
        if _is_boundary_end(body, delim_end):
            return delim_end
        search = idx + 1


def _consume_boundary_eol(body: bytes, pos: int) -> int:
    n = len(body)
    while pos < n and body[pos] in (32, 9):
        pos += 1
    if body[pos : pos + 2] == b"\r\n":
        return pos + 2
    if body[pos : pos + 1] == b"\n":
        return pos + 1
    raise LaceleafError("invalid_argument", "malformed multipart boundary line")


def _find_header_split(body: bytes, pos: int) -> tuple[bytes, int]:
    hdr_end_crlf = body.find(b"\r\n\r\n", pos)
    hdr_end_lf = body.find(b"\n\n", pos)
    if hdr_end_crlf >= 0 and (hdr_end_lf < 0 or hdr_end_crlf <= hdr_end_lf):
        return body[pos:hdr_end_crlf], hdr_end_crlf + 4
    if hdr_end_lf >= 0:
        return body[pos:hdr_end_lf], hdr_end_lf + 2
    raise LaceleafError("invalid_argument", "multipart part is missing header terminator")


def _find_next_boundary(body: bytes, body_start: int, delim: bytes) -> tuple[int, int]:
    lf_delim = b"\n" + delim
    search = body_start
    while True:
        idx = body.find(lf_delim, search)
        if idx < 0:
            raise LaceleafError("invalid_argument", "multipart body is missing closing boundary")
        delim_end = idx + len(lf_delim)
        if _is_boundary_end(body, delim_end):
            if idx > body_start and body[idx - 1] == 13:
                return idx - 1, 2
            return idx, 1
        search = idx + 1


def parse_multipart(content_type: str, body: bytes) -> list[MultipartPart]:
    """Parse a `multipart/form-data` payload into parts without corrupting binary bytes."""
    delim = b"--" + _extract_boundary(content_type)
    pos = _find_opening_boundary(body, delim)
    parts: list[MultipartPart] = []
    closed = False
    n = len(body)

    while pos < n:
        if body[pos : pos + 2] == b"--":
            closed = True
            break
        pos = _consume_boundary_eol(body, pos)
        raw_headers, body_start = _find_header_split(body, pos)
        name, filename, part_ct = _parse_part_headers(raw_headers)
        next_idx, sep_len = _find_next_boundary(body, body_start, delim)
        parts.append(MultipartPart(name=name, filename=filename, content_type=part_ct, body=body[body_start:next_idx]))
        pos = next_idx + sep_len + len(delim)

    if not closed:
        raise LaceleafError("invalid_argument", "multipart body is missing closing boundary")
    return parts


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def sanitize_upload_filename(raw_name: str | None) -> str:
    """Validate and sanitize an uploaded filename, rejecting path traversal."""
    if raw_name is None:
        return "upload.bin"
    if "\x00" in raw_name:
        raise LaceleafError("invalid_argument", "uploaded filename contains NUL byte")
    segments = [seg for seg in re.split(r"[/\\]+", raw_name) if seg != ""]
    if any(seg == ".." for seg in segments):
        raise LaceleafError("invalid_argument", f"uploaded filename must not contain path traversal: {raw_name!r}")
    if not segments:
        return "upload.bin"
    base = _CTRL_RE.sub("", _WINDOWS_DRIVE_RE.sub("", segments[-1])).strip().replace("/", "_").replace("\\", "_")
    cleaned = base.lstrip(".")
    if base in ("", ".", "..") or not cleaned:
        raise LaceleafError("invalid_argument", f"invalid uploaded filename: {raw_name!r}")
    if len(cleaned.encode("utf-8")) > _MAX_FILENAME_BYTES:
        p = Path(cleaned)
        suffix = _truncate_utf8(p.suffix, 32)
        stem_budget = max(1, _MAX_FILENAME_BYTES - len(suffix.encode("utf-8")))
        stem = _truncate_utf8(p.stem, stem_budget) or "upload"
        cleaned = f"{stem}{suffix}"
    return cleaned


def _dedupe_filename(name: str, seen_lower: set[str]) -> str:
    """Return a filename unique against `seen_lower` (case-insensitive) and record it."""
    if name.lower() not in seen_lower:
        seen_lower.add(name.lower())
        return name
    p = Path(name)
    stem = p.stem or "upload"
    suffix = p.suffix
    idx = 2
    while True:
        tag = f"_{idx}{suffix}"
        stem_budget = max(1, _MAX_FILENAME_BYTES - len(tag.encode("utf-8")))
        trimmed_stem = _truncate_utf8(stem, stem_budget) or "upload"
        candidate = f"{trimmed_stem}{tag}"
        if candidate.lower() not in seen_lower:
            seen_lower.add(candidate.lower())
            return candidate
        idx += 1


def _validate_upload_relation(relation: str) -> str:
    cleaned = relation.strip()
    if not cleaned:
        return "files"
    low = cleaned.lower()
    if (
        is_internal_name(cleaned)
        or low in PROTECTED_NAMES
        or low in (REVIEWS, SAMPLES)
        or any(seg.startswith("_") for seg in cleaned.split("."))
    ):
        raise LaceleafError("forbidden", f"cannot upload into internal or protected relation {cleaned!r}")
    check_name(cleaned, "collection name")
    return cleaned


def _parse_replace_flag(raw: str | None) -> bool:
    if raw is None:
        return False
    low = raw.strip().lower()
    if low in _TRUE_VALUES:
        return True
    if low in _FALSE_VALUES:
        return False
    raise LaceleafError("invalid_argument", f"replace must be a boolean (true/false/1/0), not {raw!r}")


def _decode_utf8_field(data: bytes, field: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise LaceleafError("invalid_argument", f"{field} field must be valid UTF-8") from None


def _collect_upload_fields(parts: list[MultipartPart]) -> tuple[str, bool, list[tuple[str, bytes]]]:
    relation_raw = "files"
    replace_raw: str | None = None
    file_parts: list[MultipartPart] = []

    for part in parts:
        if part.name == "relation" and part.filename is None:
            relation_raw = _decode_utf8_field(part.body, "relation")
        elif part.name == "replace" and part.filename is None:
            replace_raw = _decode_utf8_field(part.body, "replace")
        elif part.name in ("file", "files") or part.filename is not None:
            file_parts.append(part)

    relation = _validate_upload_relation(relation_raw)
    replace = _parse_replace_flag(replace_raw)
    if not file_parts:
        raise LaceleafError("invalid_argument", "at least one file part is required")

    seen_names: set[str] = set()
    staged_specs = [(_dedupe_filename(sanitize_upload_filename(fp.filename), seen_names), fp.body) for fp in file_parts]
    return relation, replace, staged_specs


def _stage_upload_files(tmp_root: Path, staged_specs: list[tuple[str, bytes]]) -> list[tuple[str, Path]]:
    staged_paths: list[tuple[str, Path]] = []
    for fname, data in staged_specs:
        dest = (tmp_root / fname).resolve()
        if dest.parent != tmp_root:
            raise LaceleafError("invalid_argument", f"invalid staged filename: {fname!r}")
        dest.write_bytes(data)
        staged_paths.append((fname, dest))
    return staged_paths


def ingest_upload(
    bucket: Bucket,
    content_type: str,
    body: bytes,
) -> dict[str, Any]:
    """Parse a multipart upload, stage files in a temp dir, ingest into `bucket`, and return summary JSON."""
    bucket.writable()
    parts = parse_multipart(content_type, body)
    relation, replace, staged_specs = _collect_upload_fields(parts)

    with tempfile.TemporaryDirectory(prefix="laceleaf-upload-") as tmp_dir_str:
        staged_paths = _stage_upload_files(Path(tmp_dir_str).resolve(), staged_specs)
        try:
            if replace:
                bucket.add_files(relation, dict(staged_paths))
            else:
                bucket.add_files(relation, [path for _, path in staged_paths])
            bucket._release_cached_handles(drop_warm_conn=True)
            revision = bucket.revision
        except sqlite3.OperationalError:
            raise

    added = [fname for fname, _ in staged_paths]
    return {
        "relation": relation,
        "added": added,
        "count": len(added),
        "revision": revision,
    }


__all__ = ["MultipartPart", "ingest_upload", "parse_multipart", "sanitize_upload_filename"]
