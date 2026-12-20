"""Unpack CSV members of ZIP archives into rows cited by `(member, row)` via `ZipRow`.

ZIP archives stay opaque at ingest (`kind = 'other'`, `mime = 'application/zip'`). This tool reads them
when a run or recipe asks: an unreadable ZIP or CSV fails its unit with `corrupt_file`, while a readable ZIP
with no CSV members finishes cleanly with zero rows. Replacing a ZIP creates a new file version, so refresh
reconciles added, edited, and deleted CSV members and invalidates citations to the previous archive version.
"""
from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
import sys
import threading
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import IO, Any, cast

import laceleaf
from laceleaf.media.textenc import legacy_codec

__all__ = ["ZipRow", "unzip_csv"]

_CSV_LIMIT_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class ZipRow:
    """One data row (1-based, header excluded) inside a CSV member of a ZIP archive."""

    member: str
    row: int

    kind = "zip_row"
    version = 1

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, Any], version: int) -> ZipRow:
        return cls(str(record["member"]), int(record["row"]))


laceleaf.register_location(ZipRow)


class _HashingReader(io.BufferedIOBase):
    """Stream wrapper that hashes raw member bytes in one pass while feeding `io.TextIOWrapper`."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self.hasher = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> bytes:
        chunk = self._stream.read(-1 if size is None else size)
        if chunk:
            self.hasher.update(chunk)
        return chunk

    def read1(self, size: int = -1) -> bytes:
        read1 = getattr(self._stream, "read1", None)
        chunk = read1(size) if callable(read1) else self._stream.read(size)
        if chunk:
            self.hasher.update(chunk)
        return bytes(chunk)


def _validate_header(file_name: str, member: str, header: list[str]) -> None:
    seen_cols: set[str] = set()
    dup_cols: list[str] = []
    for col in header:
        if col in seen_cols:
            dup_cols.append(col)
        seen_cols.add(col)
    if dup_cols:
        dup_list = ", ".join(repr(col) for col in sorted(set(dup_cols)))
        raise laceleaf.LaceleafError(
            "corrupt_file",
            f"{file_name}!{member} contains duplicate CSV header(s): {dup_list}",
        )


def _consume_csv_row(
    file_name: str,
    member: str,
    row: list[str],
    header: list[str] | None,
    records: list[tuple[int, str]],
) -> list[str] | None:
    if not row:
        return header
    if header is None:
        _validate_header(file_name, member, row)
        return row
    row_num = len(records) + 1
    if len(row) != len(header):
        raise laceleaf.LaceleafError(
            "corrupt_file",
            f"{file_name}!{member} is not a readable CSV: "
            f"row {row_num} has {len(row)} column(s), expected {len(header)}",
        )
    record = dict(zip(header, row, strict=True))
    records.append((row_num, json.dumps(record, ensure_ascii=False, sort_keys=True)))
    return header


def _format_member_rows(
    file: laceleaf.File,
    member: str,
    records: list[tuple[int, str]],
    sha: str,
) -> list[dict[str, Any]]:
    return [
        {
            "key": f"{member}:{row_num}",
            "member": member,
            "row": row_num,
            "values": values_json,
            "member_sha256": sha,
            "cite": file.cite(location=ZipRow(member, row_num), label=member),
        }
        for row_num, values_json in records
    ]


def _raise_csv_field_size_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10


_ENCODING_HEAD_BYTES = 256 * 1024


class _PrefixedReader(io.RawIOBase):
    """A readable stream of `head` followed by the rest of `stream`, so a member is opened and read once."""

    def __init__(self, head: bytes, stream: IO[bytes]) -> None:
        self._head = memoryview(head)
        self._stream = stream

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        if self._head:
            n = min(len(buffer), len(self._head))
            buffer[:n] = self._head[:n]
            self._head = self._head[n:]
            return n
        data = self._stream.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _member_encoding(head: bytes) -> str:
    """`utf-8-sig` unless the member's first bytes are not UTF-8 and a non-Western encoding is detected."""
    try:
        codecs.getincrementaldecoder("utf-8")().decode(head, final=len(head) < _ENCODING_HEAD_BYTES)
    except UnicodeDecodeError:
        return legacy_codec(head) or "utf-8-sig"
    return "utf-8-sig"


def _read_member_once(
    file: laceleaf.File,
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
) -> list[dict[str, Any]]:
    member = info.filename
    records: list[tuple[int, str]] = []
    header: list[str] | None = None
    with archive.open(info) as member_stream:
        head = member_stream.read(_ENCODING_HEAD_BYTES)
        encoding = _member_encoding(head)
        raw_stream = cast(IO[bytes], io.BufferedReader(_PrefixedReader(head, member_stream)))
        hasher = _HashingReader(raw_stream)
        with io.TextIOWrapper(cast(IO[bytes], hasher), encoding=encoding, newline="") as text_stream:
            for row in csv.reader(text_stream, strict=True):
                header = _consume_csv_row(file.file, member, row, header, records)
            while hasher.read(65536):
                pass
            sha = hasher.hasher.hexdigest()
    return _format_member_rows(file, member, records, sha)


def _read_member_oversized(
    file: laceleaf.File,
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
) -> list[dict[str, Any]]:
    """Retry one oversized CSV member under `_CSV_LIMIT_LOCK` with a raised `csv.field_size_limit`.

    `csv.field_size_limit` is process-global during this rare oversized-member retry, so concurrent
    retries serialize on `_CSV_LIMIT_LOCK` and the prior limit is always restored in `finally`.
    """
    member = info.filename
    with _CSV_LIMIT_LOCK:
        old_limit = csv.field_size_limit()
        try:
            _raise_csv_field_size_limit()
            return _read_member_once(file, archive, info)
        except laceleaf.LaceleafError:
            raise
        except (csv.Error, UnicodeDecodeError) as exc:
            raise laceleaf.LaceleafError("corrupt_file", f"{file.file}!{member} is not a readable CSV: {exc}") from None
        except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, OSError, EOFError, RuntimeError) as exc:
            raise laceleaf.LaceleafError(
                "corrupt_file", f"{file.file}!{member} is not a readable ZIP member: {exc}"
            ) from None
        finally:
            csv.field_size_limit(old_limit)


def _read_member_rows(file: laceleaf.File, archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> list[dict[str, Any]]:
    """Stream, hash, validate, and parse one CSV member of `archive` in a single pass."""
    member = info.filename
    try:
        return _read_member_once(file, archive, info)
    except laceleaf.LaceleafError:
        raise
    except csv.Error as exc:
        if "field larger than field limit" in str(exc):
            return _read_member_oversized(file, archive, info)
        raise laceleaf.LaceleafError("corrupt_file", f"{file.file}!{member} is not a readable CSV: {exc}") from None
    except UnicodeDecodeError as exc:
        raise laceleaf.LaceleafError("corrupt_file", f"{file.file}!{member} is not a readable CSV: {exc}") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, OSError, EOFError, RuntimeError) as exc:
        raise laceleaf.LaceleafError("corrupt_file", f"{file.file}!{member} is not a readable ZIP member: {exc}") from None


@laceleaf.tool(columns={"member": str, "row": int, "values": str, "member_sha256": str}, name="unzip_csv")
def unzip_csv(file: laceleaf.File) -> list[dict[str, Any]]:
    """Unpack every CSV member of a ZIP file into JSON-serialized row dicts with `ZipRow` citations."""
    if not isinstance(file, laceleaf.File):
        raise laceleaf.LaceleafError("invalid_argument", "unzip_csv runs over files")
    out: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(file.path) as archive:
            members = [info for info in archive.infolist() if not info.is_dir() and info.filename.casefold().endswith(".csv")]
            seen_names: set[str] = set()
            duplicates: list[str] = []
            for info in members:
                if info.filename in seen_names:
                    duplicates.append(info.filename)
                seen_names.add(info.filename)
            if duplicates:
                dup_list = ", ".join(repr(name) for name in sorted(set(duplicates)))
                raise laceleaf.LaceleafError(
                    "corrupt_file",
                    f"{file.file} contains duplicate CSV member(s): {dup_list}",
                )
            for info in sorted(members, key=lambda item: item.filename):
                out.extend(_read_member_rows(file, archive, info))
    except laceleaf.LaceleafError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, OSError, EOFError) as exc:
        raise laceleaf.LaceleafError("corrupt_file", f"{file.file} is not a readable ZIP: {exc}") from None
    return out
