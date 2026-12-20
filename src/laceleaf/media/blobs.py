"""Content-addressed blob placement, page PNG caching, and file metadata probing (image size, media duration, PDF re-exports)."""
import hashlib
import os
import threading
from collections.abc import Callable, Container
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO
from weakref import WeakValueDictionary

from PIL import Image, ImageOps

from ..errors import LaceleafError
from ..pdfs import ops as pdf_ops
from ..pdfs.ops import PDFIUM_LOCK as PDFIUM_LOCK
from ..pdfs.ops import OcrGateDecision as OcrGateDecision
from ..pdfs.ops import evaluate_ocr_gate_text as evaluate_ocr_gate_text
from ..pdfs.ops import forget_pdf as forget_pdf
from ..pdfs.ops import open_pdf as open_pdf
from ..pdfs.ops import pdf_object_bounds as pdf_object_bounds
from ..pdfs.ops import pdf_page_count as pdf_page_count
from ..pdfs.ops import pdf_page_ocr_gate as pdf_page_ocr_gate
from ..pdfs.ops import pdf_page_size as pdf_page_size
from ..pdfs.ops import pdf_page_text as pdf_page_text
from ..pdfs.ops import pdf_pages_text_and_sizes as pdf_pages_text_and_sizes
from ..pdfs.ops import pdfium_text as pdfium_text
from ..pdfs.ops import pdfium_text_units as pdfium_text_units
from ..pdfs.ops import render_pdf_page_image as render_pdf_page_image
from ..pdfs.ops import write_pdf_pages as write_pdf_pages
from ..storage import disk_cache as _cache
from ..storage.shards import object_path, object_root
from .formats import IMAGE_SUFFIXES as IMAGE_SUFFIXES
from .formats import MEDIA_SUFFIXES as MEDIA_SUFFIXES
from .formats import container_duration as container_duration
from .formats import import_av as import_av
from .formats import open_av_stream as open_av_stream
from .formats import probe_duration as probe_duration

_CHUNK_BYTES = 1 << 20
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_PAGE_CACHE_GUARD = threading.Lock()
_PAGE_CACHE_LOCKS: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()


REMOTES: dict[str, Callable[[str, Path], object]] = {}   # a pulled copy's blobs/ -> fetches an original into it


def remote_missing(path: str) -> bool:
    """Whether `path` is a pulled copy's original that has not been fetched yet."""
    return str(object_root(Path(path))) in REMOTES and not os.path.exists(path)


def ensure(path: str) -> str:
    """`path`, once it is on disk: a pulled copy's original is fetched the first time its bytes are read, and a
    file added with `copy=False` is checked to be where it was and as it was."""
    p = Path(path)
    directory = object_root(p)
    fetch = REMOTES.get(str(directory))
    if fetch is not None and not p.exists():
        fetch(p.name, p)
    check_linked(p)
    return path


def link_stat_path(blob_path: Path) -> Path:
    """Where the size and modification time of a `copy=False` original are kept, next to its link."""
    return blob_path.parent / f".{blob_path.name}.stat"


def reusable_blob(dest: Path, staged: Path | None = None) -> bool:
    """Whether `dest` already holds its bytes in a form `staged` can be dropped for: a copy, or a link whose
    `copy=False` original is unchanged. A staged copy always replaces a link, so a copied file never depends on
    another file's original."""
    if not dest.exists():
        return False
    if dest.is_symlink() and staged is not None and not staged.is_symlink():
        return False
    try:
        check_linked(dest)
    except LaceleafError:
        return False
    return True


def repair_backing(dest: Path, original: Path, *, copy: bool) -> None:
    """Make `dest` back its blob the way the caller asked, once `original` is known to hold the same bytes.

    `copy=True` turns a link into a copy. `copy=False` keeps a copy as it is, and points a missing or stale link
    at `original` with its current size and modification time."""
    if not dest.is_symlink() and dest.exists():
        return
    if not copy and reusable_blob(dest):
        if dest.is_symlink() and Path(os.readlink(dest)) != Path(original).resolve():
            share_link_to(dest, Path(original))
        return
    staged = dest.parent / f".stage-{os.getpid()}-{threading.get_ident()}-{dest.name}"
    staged.unlink(missing_ok=True)
    if copy:
        if copy_and_hash(original, staged) != dest.name[:64]:
            staged.unlink(missing_ok=True)   # not the same bytes after all: keep what the blob holds
            return
        with open(staged, "rb") as fh:
            os.fsync(fh.fileno())
    else:
        os.symlink(Path(original).resolve(), staged)
    record_link_stat(staged, dest)
    os.replace(staged, dest)
    _fsync_dir(dest.parent)


def share_link(staged: Path, dest: Path) -> None:
    """Before `staged` is dropped for an existing `dest`: when both link to different `copy=False` originals with the
    same bytes, `dest` becomes a copy, so neither file depends on the other's original staying put."""
    if not (staged.is_symlink() and dest.is_symlink()) or os.readlink(staged) == os.readlink(dest):
        return
    tmp = dest.parent / f".stage-{os.getpid()}-{threading.get_ident()}-{dest.name}"
    tmp.unlink(missing_ok=True)
    if copy_and_hash(staged, tmp) != dest.name[:64]:
        tmp.unlink(missing_ok=True)
        return
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    link_stat_path(dest).unlink(missing_ok=True)
    os.replace(tmp, dest)
    _fsync_dir(dest.parent)


def share_link_to(dest: Path, original: Path) -> None:
    """`share_link` for an existing row whose original is `original`."""
    probe = dest.parent / f".probe-{os.getpid()}-{threading.get_ident()}-{dest.name}"
    probe.unlink(missing_ok=True)
    os.symlink(original.resolve(), probe)
    try:
        share_link(probe, dest)
    finally:
        probe.unlink(missing_ok=True)


def install_staged(staged: Path, dest: Path) -> None:
    """Settle `staged` against the existing blob `dest` with the same bytes: a staged copy replaces a link or a
    missing or stale blob, twin `copy=False` originals get a copy, and otherwise `staged` is dropped."""
    if reusable_blob(dest, staged):
        share_link(staged, dest)
        staged.unlink(missing_ok=True)
        return
    if not staged.is_symlink():
        with open(staged, "rb") as fh:
            os.fsync(fh.fileno())
    record_link_stat(staged, dest)
    os.replace(staged, dest)
    _fsync_dir(dest.parent)


def record_link_stat(staged: Path, dest: Path) -> None:
    """Before `staged` replaces `dest`: keep a `copy=False` original's size and modification time beside it."""
    if staged.is_symlink():
        st = staged.stat()
        link_stat_path(dest).write_text(f"{st.st_size} {st.st_mtime_ns}", encoding="ascii")
    else:
        link_stat_path(dest).unlink(missing_ok=True)


def linked_and_unavailable(path: str | Path) -> bool:
    """Whether `path` was added with `copy=False` and its original has since moved, gone or changed."""
    p = Path(path)
    if not (p.is_symlink() or link_stat_path(p).exists()):
        return False
    try:
        check_linked(p)
    except LaceleafError:
        return True
    return False


def available(path: str | Path | None) -> bool:
    """Whether the bytes at `path` can be read as the ones they were stored as: present, and not a `copy=False`
    original that has since moved or changed. A pulled copy's unfetched original counts as available."""
    if path is None:
        return False
    if remote_missing(str(path)):
        return True
    try:
        check_linked(path)
    except LaceleafError:
        return False
    return Path(path).is_file()


def check_linked(path: str | Path) -> None:
    """Raise `gone` when `path` links to a file added with `copy=False` that has moved, gone or changed since.

    Its bytes may no longer be the ones its results and citations were made from, so they are not read."""
    p = Path(path)
    if not p.is_symlink():
        return
    original = os.readlink(p)
    try:
        st = os.stat(p)
    except OSError:
        raise LaceleafError(
            "gone", f"{original} was added with copy=False and is no longer there; add it again from where it is now"
        ) from None
    try:
        recorded = link_stat_path(p).read_text(encoding="ascii").split()
    except OSError:
        recorded = None
    if recorded != [str(st.st_size), str(st.st_mtime_ns)]:
        raise LaceleafError(
            "gone", f"{original} was added with copy=False and has changed since; add it again to use its new bytes"
        )


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 digest of a file on disk."""
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _page_cache_lock(key: str) -> threading.Lock:
    with _PAGE_CACHE_GUARD:
        lock = _PAGE_CACHE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PAGE_CACHE_LOCKS[key] = lock
        return lock


def render_pdf_page_png(
    root: Path,
    blob_path: str,
    page: int,
    dpi: int,
    *,
    sha: str | None = None,
    cache: Path | None = None,
) -> Path:
    """Render and cache one PDF page as PNG under `<cache>/cache/pages/`; `cache` is
    `root` unless given."""
    p = Path(blob_path)
    if sha is None:
        if object_root(p) == root / "blobs" and len(p.stem) == 64 and all(ch in _HEX_CHARS for ch in p.stem):
            sha = p.stem.lower()
        else:
            sha = sha256_file(blob_path)
    cache_root = root if cache is None else cache
    cache_dir = cache_root / "cache" / "pages"
    dest = object_path(cache_dir, f"{sha}_p{page}_d{dpi}.png")
    key = str(dest)
    written = False
    with _page_cache_lock(key):
        if dest.is_file():
            try:
                st = dest.stat()
                if st.st_size > 0:
                    _cache.touch_atime(dest, st)
                    return dest
            except OSError:
                pass
        check_linked(blob_path)
        pdf_ops._rasterize_pdf_page_to_png(blob_path, page, dpi, dest)
        written = True
    if written:
        _cache.maybe_evict(cache_root, exclude=dest)
    return dest


def copy_and_hash(src: str | Path, dst: str | Path) -> str:
    """Stream-copy `src` to `dst` in one read pass and return the hex SHA-256 digest."""
    digest = hashlib.sha256()
    with open(src, "rb") as reader, open(dst, "wb") as writer:
        while chunk := reader.read(_CHUNK_BYTES):
            writer.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def _copy_prefix(reader: BinaryIO, writer: BinaryIO, nbytes: int) -> None:
    """Copy exactly `nbytes` from the start of immutable `reader` into `writer`."""
    reader.seek(0)
    remaining = nbytes
    while remaining > 0:
        buf = reader.read(min(_CHUNK_BYTES, remaining))
        if not buf:
            raise OSError("unexpected EOF while copying cached blob prefix")
        writer.write(buf)
        remaining -= len(buf)


def _compare_with_old_blob(
    reader: BinaryIO,
    old_reader: BinaryIO | None,
    first: bytes,
    digest: Any,
) -> tuple[int, bytes | None]:
    """Advance `reader` and `digest` while bytes match `old_reader`; return `(matched_bytes, diverged_chunk)`."""
    if old_reader is None or old_reader.read(len(first)) != first:
        return 0, first
    matched = len(first)
    while chunk := reader.read(_CHUNK_BYTES):
        digest.update(chunk)
        if old_reader.read(len(chunk)) != chunk:
            return matched, chunk
        matched += len(chunk)
    return matched, None


def stage_if_changed(
    src: str | Path,
    stage_factory: Callable[[], Path],
    old_sha: str,
    *,
    old_blob: Path | None = None,
) -> tuple[str, Path] | None:
    """Hash `src` in a single read pass; return `(sha256, staged_path)` if bytes differ from `old_sha`, else `None`.

    Never creates a staged file when `src` matches `old_sha`.
    """
    with ExitStack() as stack:
        reader = stack.enter_context(open(src, "rb"))
        first = reader.read(_CHUNK_BYTES + 1)
        if len(first) <= _CHUNK_BYTES:
            sha = hashlib.sha256(first).hexdigest()
            if sha == old_sha:
                return None
            dst = stage_factory()
            with open(dst, "wb") as writer:
                writer.write(first)
            return sha, dst

        digest = hashlib.sha256(first)
        old_reader: BinaryIO | None = None
        if old_blob is not None:
            try:
                old_reader = stack.enter_context(open(old_blob, "rb"))
            except OSError:
                old_reader = None

        matched, diverged_chunk = _compare_with_old_blob(reader, old_reader, first, digest)
        if diverged_chunk is None:
            sha = digest.hexdigest()
            if sha == old_sha:
                return None
            dst = stage_factory()
            assert old_reader is not None
            with open(dst, "wb") as writer:
                _copy_prefix(old_reader, writer, matched)
            return sha, dst

        dst = stage_factory()
        with open(dst, "wb") as writer:
            if matched > 0:
                assert old_reader is not None
                _copy_prefix(old_reader, writer, matched)
            writer.write(diverged_chunk)
            while chunk := reader.read(_CHUNK_BYTES):
                writer.write(chunk)
                digest.update(chunk)
        sha = digest.hexdigest()
        if sha == old_sha:
            dst.unlink(missing_ok=True)
            return None
        return sha, dst


def _fsync_dir(directory: Path) -> None:
    """Flush a directory's entries to disk on POSIX so renamed blobs survive a crash."""
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_blob_dirs(root: Path, parents: set[Path]) -> None:
    """Flush each touched shard once, children before parents, before catalog commit."""
    if parents:
        for directory in parents - {root}:
            _fsync_dir(directory)
        for directory in {p.parent for p in parents if p != root}:
            _fsync_dir(directory)
        _fsync_dir(root)


def place_blob(
    store: Any,
    staged_path: str | Path,
    suffix: str,
    *,
    sha: str | None = None,
    deferred_sync: list[Path] | None = None,
    committed_blobs: Container[str] | None = None,
) -> tuple[str, int, str]:
    """Atomically place `staged_path` under `<root>/blobs/` with fsync.

    Returns `(sha256, byte_size, blob_name)`. If an identical blob already exists, removes `staged_path`.
    When `deferred_sync` is passed, every placed or uncommitted blob path (not confirmed in `committed_blobs`)
    is appended to it for caller-managed syncing.
    """
    staged = Path(staged_path)
    if sha is None:
        sha = sha256_file(staged)
    size = staged.stat().st_size
    directory = store.root / "blobs"
    dest = object_path(directory, sha + suffix)
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = dest.relative_to(directory).as_posix()
    existed = reusable_blob(dest, staged)
    if not existed:
        record_link_stat(staged, dest)
        os.replace(staged, dest)
    else:
        share_link(staged, dest)
        staged.unlink(missing_ok=True)
    if not existed or committed_blobs is None or blob not in committed_blobs:
        if deferred_sync is None:
            store.durable(dest)
            sync_blob_dirs(directory, {dest.parent})
        else:
            deferred_sync.append(dest)
    return sha, size, blob


_EXIF_ORIENTATION_TAG = 274
_EXIF_SWAP_ORIENTATIONS: frozenset[int] = frozenset({5, 6, 7, 8})
_EXIF_NON_NORMAL_ORIENTATIONS: frozenset[int] = frozenset({2, 3, 4, 5, 6, 7, 8})


def open_oriented_image(path: str | Path) -> Image.Image:
    """Open an image file and apply EXIF orientation (`ImageOps.exif_transpose`), returning a detached PIL image."""
    check_linked(path)
    with Image.open(path) as raw:
        transposed = ImageOps.exif_transpose(raw)
        if transposed is raw:
            return raw.copy()
        return transposed


def render_oriented_image_png(
    root: Path,
    blob_path: str,
    *,
    cache: Path | None = None,
) -> Path:
    """Cache a PNG for TIFF, BMP and EXIF-rotated images. Other upright images pass through."""
    check_linked(blob_path)
    p = Path(blob_path)
    try:
        with Image.open(p) as raw:
            orient = raw.getexif().get(_EXIF_ORIENTATION_TAG)
            if orient not in _EXIF_NON_NORMAL_ORIENTATIONS and raw.format not in {"TIFF", "BMP"}:
                return p
    except (OSError, ValueError, Image.DecompressionBombError):
        return p
    if object_root(p) == root / "blobs" and len(p.stem) == 64 and all(ch in _HEX_CHARS for ch in p.stem):
        sha = p.stem.lower()
    else:
        sha = sha256_file(blob_path)
    cache_root = root if cache is None else cache
    cache_dir = cache_root / "cache" / "pages"
    dest = object_path(cache_dir, f"{sha}_oriented.png")
    key = str(dest)
    written = False
    with _page_cache_lock(key):
        if dest.is_file():
            try:
                st = dest.stat()
                if st.st_size > 0:
                    _cache.touch_atime(dest, st)
                    return dest
            except OSError:
                pass
        check_linked(blob_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".stage-{os.getpid()}-{threading.get_ident()}-{dest.name}"
        tmp.unlink(missing_ok=True)
        try:
            with open_oriented_image(blob_path) as oriented:
                if oriented.mode in {"I", "F"}:
                    # Keep contrast in high-depth scans instead of clipping every value above 255.
                    low, high = oriented.getextrema()
                    if high > low and (high > 255 or low < 0 or high <= 1):
                        oriented = oriented.point(lambda v: (v - low) * (255 / (high - low)))
                    oriented = oriented.convert("L")
                elif oriented.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "I;16", "I;16B"}:
                    target = {"La": "LA", "PA": "RGBA", "RGBa": "RGBA"}.get(oriented.mode, "RGB")
                    oriented = oriented.convert(target)
                oriented.save(tmp, format="PNG")
            os.replace(tmp, dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        written = True
    if written:
        _cache.maybe_evict(cache_root, exclude=dest)
    return dest


def image_size(path: str | Path) -> tuple[float | None, float | None]:
    """Oriented pixel width and height of an image file (applying EXIF orientation), or (None, None) if unreadable."""
    check_linked(path)
    try:
        with Image.open(path) as image:
            width, height = image.size
            orient = image.getexif().get(_EXIF_ORIENTATION_TAG)
            if orient in _EXIF_SWAP_ORIENTATIONS:
                width, height = height, width
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, None
    return float(width), float(height)
