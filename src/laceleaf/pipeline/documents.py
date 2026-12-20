"""Documents a tool makes. A value is checked when its unit finishes; its file is written to blobs/
once every result of the unit has passed, and the commit that publishes the result names it."""
import hashlib
import os
import tempfile
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..core.spec import coerce_str
from ..errors import LaceleafError
from ..media.blobs import copy_and_hash, pdf_page_count, place_blob, probe_duration, sha256_file, write_pdf_pages
from ..media.formats import DOCUMENT_SUFFIXES, MEDIA_SUFFIXES
from ..units import Citation, Document, File, Unit

KINDS: tuple[str, ...] = DOCUMENT_SUFFIXES


@dataclass
class Checked:
    """A document that passed. `token` says what it holds, for its result's content hash."""

    token: str
    name: str
    page_count: int | None = None
    duration: float | None = None
    parent: str | None = None
    path: str | None = None
    first: int | None = None
    cite: str | None = None
    data: bytes | str | Path | None = None
    sha: str | None = None


def _bad(message: str) -> LaceleafError:
    return LaceleafError("invalid_result", message)


def _check_page_range(unit: Unit, column: str, doc: Document) -> Checked:
    whole = unit
    owner = getattr(doc, "unit", None)
    target: Any = owner if unit._run.selection and getattr(owner, "_run", None) is unit._run else unit
    if owner is not target or not isinstance(target, File):
        raise _bad(f"column {column!r}: a page range is cut from the PDF file unit its result belongs to")
    count = target.page_count or 0
    first, last = doc.first, doc.last
    if type(first) is not int or type(last) is not int or not 1 <= first <= last <= count:
        raise _bad(
            f"column {column!r}: pages {first!r} to {last!r} are not a range within the {count} page(s) of {target.file!r}"
        )
    token = f"pages:{first}-{last}" if target is whole else f"pages:{target.ref}:{first}-{last}"
    return Checked(
        token,
        f"{PurePosixPath(target.file).stem}.p{first}-{last}.pdf",
        last - first + 1,
        parent=target.ref,
        path=target.path,
        first=first,
    )


def _check_new_document(unit: Unit, column: str, doc: Document, cites: list[Citation]) -> Checked:
    name, data, cite = doc.name, doc.data, doc.cite
    try:
        clean_name = coerce_str(name)
        suffix: str | None = Path(clean_name).suffix.lower()
    except (TypeError, ValueError):
        clean_name = ""
        suffix = None
    if suffix not in KINDS or clean_name != os.path.basename(clean_name) or not clean_name.isprintable():
        raise _bad(
            f"column {column!r}: a new document needs name= a file name ending in one of {', '.join(KINDS)}, not {name!r}"
        )
    if cite is not None and not isinstance(cite, Citation):
        raise _bad(f"column {column!r}: cite= takes a citation made by unit.cite(...), not {cite!r}")
    try:
        stored_data: bytes | str | Path
        if isinstance(data, (bytes, bytearray, memoryview)):
            stored_data = bytes(data)
            sha = hashlib.sha256(stored_data).hexdigest()
        elif isinstance(data, (str, Path)) and os.path.isfile(data):
            stored_data = data
            sha = sha256_file(data)
        else:
            raise _bad(f"column {column!r}: a new document is bytes or the path of a file, not {type(data).__name__}")
        pages = pdf_page_count(stored_data) if suffix == ".pdf" else None
        duration = _media_duration(unit._run, stored_data, clean_name, suffix) if suffix in MEDIA_SUFFIXES else None
    except LaceleafError:
        raise
    except Exception as e:
        raise _bad(f"column {column!r}: {clean_name!r} could not be read as a document ({type(e).__name__}: {e})") from None
    if cite is not None:
        cites.append(cite)
    cite_ref = cite.ref if cite is not None else None
    return Checked(
        f"new:{sha}:{clean_name}:{cite_ref}",
        clean_name,
        pages,
        duration,
        cite=cite_ref,
        data=stored_data,
        sha=sha,
    )


def check(unit: Unit, column: str, value: object, cites: list[Citation]) -> Checked:
    """Refuse anything but a page range of this unit's PDF, or bytes or a file under a usable name."""
    made = getattr(value, "made", None) if isinstance(value, Document) else None
    if not isinstance(value, Document) or made not in ("pages", "new"):
        raise _bad(
            f"column {column!r} holds a document: unit.pages(first, last) or unit.new_document(...), "
            f"not {type(value).__name__}"
        )
    if made == "pages":
        return _check_page_range(unit, column, value)
    return _check_new_document(unit, column, value, cites)


def _stage_path(run_or_store: Any) -> Path:
    store = getattr(run_or_store, "store", run_or_store)
    stage_fn = getattr(store, "stage_path", None)
    if callable(stage_fn):
        return Path(stage_fn())
    bucket_ref = getattr(run_or_store, "bucket", None)
    bucket = bucket_ref() if isinstance(bucket_ref, weakref.ref) else bucket_ref
    core = getattr(bucket, "core", bucket)
    stage_dir = getattr(core, "stage_dir", None)
    if isinstance(stage_dir, Path):
        stage_dir.mkdir(parents=True, exist_ok=True)
        return stage_dir / uuid.uuid4().hex
    return Path(tempfile.gettempdir()) / f"laceleaf_doc_{uuid.uuid4().hex}"


def _media_duration(run_or_store: Any, data: bytes | str | Path, name: str, suffix: str) -> float:
    """Audio and video get their duration from PyAV, as an added file does. Bytes are probed from stage/."""
    staged: Path | None = None
    try:
        if isinstance(data, bytes):
            staged = _stage_path(run_or_store).with_suffix(suffix)
            staged.write_bytes(data)
            target = staged
        else:
            target = Path(data)
        return probe_duration(target, name)
    except LaceleafError as e:
        raise _bad(str(e)) from None
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def snapshot(doc: Checked) -> Checked:
    """Freeze a path-backed Checked document into verified immutable bytes so cached previews stay stable."""
    if doc.parent is not None or not isinstance(doc.data, (str, Path)):
        return doc
    raw = Path(doc.data).read_bytes()
    if doc.sha is not None and hashlib.sha256(raw).hexdigest() != doc.sha:
        raise _bad(f"document {doc.name!r} changed while it was being read")
    return Checked(
        token=doc.token,
        name=doc.name,
        page_count=doc.page_count,
        duration=doc.duration,
        parent=doc.parent,
        path=doc.path,
        first=doc.first,
        cite=doc.cite,
        data=raw,
        sha=doc.sha,
    )


def write(run: Any, doc: Checked) -> tuple[str, int, str]:
    """Put a checked document's file in blobs/ under its content hash. Returns (sha256, bytes, blob name)."""
    suffix = Path(doc.name).suffix.lower()
    staged = run.store.stage_path().with_suffix(suffix)
    try:
        if doc.parent is not None:
            assert doc.path is not None and doc.first is not None and doc.page_count is not None
            write_pdf_pages(doc.path, doc.first, doc.page_count, staged)
            sha = sha256_file(staged)
        elif isinstance(doc.data, bytes):
            staged.write_bytes(doc.data)
            sha = hashlib.sha256(doc.data).hexdigest()
        else:
            assert doc.data is not None
            sha = copy_and_hash(doc.data, staged)
        if doc.parent is None and sha != doc.sha:
            raise OSError("the file changed while it was being read")
        return place_blob(run.store, staged, suffix, sha=sha)
    except Exception as e:
        staged.unlink(missing_ok=True)
        raise _bad(f"document {doc.name!r} could not be written ({type(e).__name__}: {e})") from None
