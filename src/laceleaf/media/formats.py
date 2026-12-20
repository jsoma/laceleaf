"""Byte-first media classification and canonical media extension / MIME mappings.

This module is the single source of truth for PDF, image, audio, and video file suffixes and preferred
MIME-to-extension mappings across `laceleaf.media.formats`, `laceleaf.media.blobs`, and `laceleaf.pipeline.documents`.
"""
from __future__ import annotations

import codecs
import mimetypes
import re
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

from PIL import Image

from ..errors import LaceleafError, import_optional
from ..pdfs.ops import pdf_page_count
from .textenc import decode_text, looks_like_legacy_text

_HEAD_BYTES = 4096
_TEXT_CHUNKS = 64  # up to 256 KB
_CTRL_BYTES = bytes(b for b in range(32) if b not in (9, 10, 12, 13))
_CTRL_BYTES_CP1252 = _CTRL_BYTES + bytes([0x7F])
_LEADING_COMMENTS = re.compile(rb"^(?:\s+|<!--.*?-->|<\?xml[^>]*\?>)*", re.S)
_HTML_PREFIXES = (b"<!doctype html", b"<html", b"<head", b"<body", b"<title", b"<meta")
_ZIP_MAGIC = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_IMAGE_MAGIC = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"II*\x00",
    b"MM\x00*",
    b"II+\x00",
    b"MM\x00+",
    b"BM",
    b"\x00\x00\x01\x00",
)
_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
_XLSM_MIME = "application/vnd.ms-excel.sheet.macroEnabled.12"
_DOCM_MIME = "application/vnd.ms-word.document.macroEnabled.12"
_PPTM_MIME = "application/vnd.ms-powerpoint.presentation.macroEnabled.12"
_XLSB_MIME = "application/vnd.ms-excel.sheet.binary.macroEnabled.12"
_DOTX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.template"
_XLTX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.template"
_POTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.template"
_PPSX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.slideshow"
_RECLASSIFIED_OFFICE_MIMES: frozenset[str] = frozenset(
    m.lower() for m in (_XLSX_MIME, _DOCX_MIME, _PPTX_MIME, _XLSM_MIME, _DOCM_MIME, _PPTM_MIME)
)
_AV_SUBTYPE = {"mov": "mp4", "matroska": "x-matroska", "mp3": "mpeg", "wav": "x-wav", "ogg": "ogg"}
_NON_MEDIA_DEMUXERS = frozenset({"bin", "tty", "image2", "image2pipe", "ansi", "rawvideo"})


@dataclass(frozen=True, slots=True)
class MediaFormat:
    """Canonical media format entry linking kind, MIME type(s), preferred extension, and accepted suffixes."""

    kind: str
    mime: str
    preferred_ext: str
    suffixes: tuple[str, ...]
    aliases: tuple[str, ...] = ()


MEDIA_FORMATS: tuple[MediaFormat, ...] = (
    # PDF
    MediaFormat("pdf", "application/pdf", ".pdf", (".pdf",)),
    # Images
    MediaFormat("image", "image/png", ".png", (".png",)),
    MediaFormat("image", "image/jpeg", ".jpg", (".jpg", ".jpeg")),
    MediaFormat("image", "image/tiff", ".tiff", (".tiff", ".tif")),
    MediaFormat("image", "image/webp", ".webp", (".webp",)),
    MediaFormat("image", "image/gif", ".gif", (".gif",)),
    MediaFormat("image", "image/bmp", ".bmp", (".bmp",)),
    # Audio
    MediaFormat("audio", "audio/mpeg", ".mp3", (".mp3",)),
    MediaFormat("audio", "audio/x-wav", ".wav", (".wav",), aliases=("audio/wav",)),
    MediaFormat("audio", "audio/mp4", ".m4a", (".m4a",)),
    MediaFormat("audio", "audio/flac", ".flac", (".flac",), aliases=("audio/x-flac",)),
    MediaFormat("audio", "audio/ogg", ".ogg", (".ogg",)),
    MediaFormat("audio", "audio/opus", ".opus", (".opus",)),
    MediaFormat("audio", "audio/aac", ".aac", (".aac",), aliases=("audio/x-aac",)),
    # Video
    MediaFormat("video", "video/mp4", ".mp4", (".mp4",)),
    MediaFormat("video", "video/quicktime", ".mov", (".mov",)),
    MediaFormat("video", "video/webm", ".webm", (".webm",)),
    MediaFormat("video", "video/x-matroska", ".mkv", (".mkv",)),
    MediaFormat("video", "video/x-msvideo", ".avi", (".avi",), aliases=("video/avi",)),
    # Other / Text
    MediaFormat("other", "application/zip", ".zip", (".zip",)),
    MediaFormat("other", _XLSX_MIME, ".xlsx", (".xlsx",)),
    MediaFormat("other", _DOCX_MIME, ".docx", (".docx",)),
    MediaFormat("other", _PPTX_MIME, ".pptx", (".pptx",)),
    MediaFormat("other", _XLSM_MIME, ".xlsm", (".xlsm",)),
    MediaFormat("other", _DOCM_MIME, ".docm", (".docm",)),
    MediaFormat("other", _PPTM_MIME, ".pptm", (".pptm",)),
    MediaFormat("other", _XLSB_MIME, ".xlsb", (".xlsb",)),
    MediaFormat("other", _DOTX_MIME, ".dotx", (".dotx",)),
    MediaFormat("other", _XLTX_MIME, ".xltx", (".xltx",)),
    MediaFormat("other", _POTX_MIME, ".potx", (".potx",)),
    MediaFormat("other", _PPSX_MIME, ".ppsx", (".ppsx",)),
    MediaFormat("text", "text/plain", ".txt", (".txt",)),
    MediaFormat("text", "text/html", ".html", (".html", ".htm")),
)


def _suffixes_for(kind: str) -> frozenset[str]:
    return frozenset(ext for fmt in MEDIA_FORMATS if fmt.kind == kind for ext in fmt.suffixes)


PDF_SUFFIXES: frozenset[str] = _suffixes_for("pdf")
IMAGE_SUFFIXES: frozenset[str] = _suffixes_for("image")
AUDIO_SUFFIXES: frozenset[str] = _suffixes_for("audio")
VIDEO_SUFFIXES: frozenset[str] = _suffixes_for("video")
MEDIA_SUFFIXES: frozenset[str] = AUDIO_SUFFIXES | VIDEO_SUFFIXES
DOCUMENT_SUFFIXES: tuple[str, ...] = (*sorted(PDF_SUFFIXES), *sorted(IMAGE_SUFFIXES), *sorted(MEDIA_SUFFIXES))

_PREFERRED_EXT: dict[str, str] = {
    mime: fmt.preferred_ext
    for fmt in MEDIA_FORMATS
    for mime in (fmt.mime, *fmt.aliases)
}
_EXT_TO_MIME: dict[str, str] = {
    ext: fmt.mime
    for fmt in MEDIA_FORMATS
    for ext in fmt.suffixes
}


def _guess_mime(name: str) -> str | None:
    named = Path(name).suffix.lower()
    return _EXT_TO_MIME.get(named) or mimetypes.guess_type(name, strict=False)[0]


@dataclass(frozen=True, slots=True)
class MediaProbe:
    """Detected media properties for one staged file."""

    kind: str
    mime: str
    page_count: int | None = None
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    has_audio: bool | None = None
    has_video: bool | None = None
    error: str | None = None

    def suffix(self, logical: str) -> str:
        """Choose stored blob extension: logical suffix when it matches detected MIME, else detected extension."""
        named = Path(logical).suffix.lower()
        guessed = _guess_mime(logical)
        if named and guessed is not None and (
            guessed == self.mime
            or (_PREFERRED_EXT.get(guessed) is not None and _PREFERRED_EXT.get(guessed) == _PREFERRED_EXT.get(self.mime))
        ):
            return named
        return _PREFERRED_EXT.get(self.mime) or mimetypes.guess_extension(self.mime, strict=False) or named


def _probe_pdf(path: Path) -> MediaProbe:
    try:
        return MediaProbe("pdf", "application/pdf", page_count=pdf_page_count(path))
    except Exception as exc:
        return MediaProbe("pdf", "application/pdf", error=f"could not be read as a PDF ({exc})")


def decode_text_bytes(raw: bytes) -> str:
    """Decode text file bytes as `laceleaf_tools.decode_html_bytes` decodes a page without a charset: a BOM,
    ISO-2022-JP, strict UTF-8, a detected legacy encoding, then cp1252 with undefined bytes replaced."""
    return decode_text(raw)[0]


def _is_utf8_text(path: Path, head: bytes | None = None) -> bool:
    """Return True when the first 256 KB decode as UTF-8 without binary control bytes."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    if head is not None:
        if len(head.translate(None, _CTRL_BYTES)) != len(head):
            return False
        try:
            decoder.decode(head, final=len(head) < _HEAD_BYTES)
        except UnicodeDecodeError:
            return False
        if len(head) < _HEAD_BYTES:
            return True
    with path.open("rb") as stream:
        start = 0
        if head is not None:
            stream.seek(_HEAD_BYTES)
            start = 1
        for _ in range(start, _TEXT_CHUNKS):
            chunk = stream.read(_HEAD_BYTES)
            if len(chunk.translate(None, _CTRL_BYTES)) != len(chunk):
                return False
            try:
                decoder.decode(chunk, final=not chunk)
            except UnicodeDecodeError:
                return False
            if not chunk:
                break
    return True


def _is_cp1252_text(path: Path, head: bytes | None = None) -> bool:
    """Return True when the first 256 KB decode strictly as cp1252 without binary control bytes."""
    if head is not None:
        if len(head.translate(None, _CTRL_BYTES_CP1252)) != len(head):
            return False
        try:
            head.decode("cp1252")
        except UnicodeDecodeError:
            return False
        if len(head) < _HEAD_BYTES:
            return True
    with path.open("rb") as stream:
        start = 0
        if head is not None:
            stream.seek(_HEAD_BYTES)
            start = 1
        for _ in range(start, _TEXT_CHUNKS):
            chunk = stream.read(_HEAD_BYTES)
            if not chunk:
                break
            if len(chunk.translate(None, _CTRL_BYTES_CP1252)) != len(chunk):
                return False
            try:
                chunk.decode("cp1252")
            except UnicodeDecodeError:
                return False
    return True


def _sniff_markup(head: bytes) -> str | None:
    body = head.removeprefix(codecs.BOM_UTF8)
    matched = _LEADING_COMMENTS.match(body)
    rest = body[matched.end() if matched is not None else 0 :].lower()
    if rest.startswith(_HTML_PREFIXES):
        return "text/html"
    if body.lstrip().startswith(b"<?xml") or (rest.startswith(b"<") and rest[1:2].isalpha()):
        return "application/xml"
    return None


class _UnnamedStream:
    """File wrapper without `.name`, so FFmpeg probes content bytes instead of trusting filename extensions."""

    def __init__(self, stream: BinaryIO) -> None:
        self.read = stream.read
        self.seek = stream.seek
        self.tell = stream.tell


def import_av() -> Any:
    """PyAV, or `LaceleafError("missing_dependency")` saying to install `laceleaf[media]`."""
    return import_optional("av", "Audio and video need PyAV. Install it with python -m pip install 'laceleaf[media]'.")


@contextmanager
def open_av_stream(path: str | Path) -> Iterator[Any]:
    """Open a media container via PyAV with an unnamed byte stream and empty protocol whitelist."""
    av = import_av()

    with open(path, "rb") as raw, av.open(_UnnamedStream(raw), mode="r", options={"protocol_whitelist": ""}) as media:
        yield media


def container_duration(media: Any, name: str) -> float:
    """Read positive container duration in seconds, falling back to stream durations."""
    av = import_av()

    if media.duration is not None and media.duration > 0:
        return float(media.duration / av.time_base)
    durations = [
        float(stream.duration * stream.time_base)
        for stream in media.streams
        if stream.duration is not None and stream.time_base is not None
    ]
    if durations and max(durations) > 0:
        return max(durations)
    raise LaceleafError("unreadable_media", f"{name}: could not determine a positive media duration")


def probe_duration(path: str | Path, name: str) -> float:
    """Read the container duration, falling back to stream timestamps when needed."""
    av = import_av()

    try:
        with open_av_stream(path) as media:
            return container_duration(media, name)
    except (OSError, ValueError, av.error.FFmpegError) as exc:
        raise LaceleafError("unreadable_media", f"{name}: could not read media duration ({exc})") from exc


def _import_av_or_none() -> Any:
    """PyAV, or None when it is not installed (probing then falls back to the file's name)."""
    try:
        import av
    except ModuleNotFoundError as exc:
        if exc.name != "av":
            raise
        return None
    return av


def _probe_av(path: Path, name: str) -> MediaProbe | None:
    av = _import_av_or_none()
    if av is None:
        return None
    try:
        with open_av_stream(path) as media:
            fmts = [part.strip() for part in media.format.name.split(",") if part.strip()]
            if not fmts or any(f in _NON_MEDIA_DEMUXERS or f.endswith("_pipe") for f in fmts):
                return None
            attached_pic = av.stream.Disposition.attached_pic
            has_video = any(not (s.disposition & attached_pic) for s in media.streams.video)
            has_audio = bool(media.streams.audio)
            if not (has_video or has_audio):
                return None
            duration = container_duration(media, name)
            kind = "video" if has_video else "audio"
            fmt = fmts[0]
            subtype = "webm" if fmt == "matroska" and name.lower().endswith(".webm") else _AV_SUBTYPE.get(fmt, fmt)
            return MediaProbe(
                kind=kind,
                mime=f"{kind}/{subtype}",
                duration=duration,
                has_audio=has_audio,
                has_video=has_video,
            )
    except (OSError, ValueError, LaceleafError, av.error.FFmpegError):
        return None


def _probe_image(path: Path, guess: str) -> MediaProbe | None:
    try:
        with Image.open(path) as img:
            width, height = img.size
            if img.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
            mime = img.get_format_mimetype() or Image.MIME.get(img.format or "", guess)
            return MediaProbe("image", mime, width=int(width), height=int(height))
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


_OOXML_FAMILIES: tuple[tuple[str, str, str, str], ...] = (
    ("xl/workbook.xml", "xl/", _XLSX_MIME, _XLSM_MIME),
    ("word/document.xml", "word/", _DOCX_MIME, _DOCM_MIME),
    ("ppt/presentation.xml", "ppt/", _PPTX_MIME, _PPTM_MIME),
)


def _probe_zip_mime(path: Path, guess: str) -> str:
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
    except (zipfile.BadZipFile, OSError, ValueError):
        return "application/zip"
    if guess.startswith("application/vnd.") and guess.lower() not in _RECLASSIFIED_OFFICE_MIMES:
        return guess
    if "[Content_Types].xml" in names:
        if "xl/workbook.bin" in names:
            return _XLSB_MIME
        family = next((fam for fam in _OOXML_FAMILIES if fam[0] in names), None)
        if family is None:
            family = next((fam for fam in _OOXML_FAMILIES if any(n.startswith(fam[1]) for n in names)), None)
        if family is not None:
            _, prefix, standard_mime, macro_mime = family
            has_vba = any(n.startswith(prefix) and n.rsplit("/", 1)[-1].lower() == "vbaproject.bin" for n in names)
            return macro_mime if (has_vba or guess.lower() == macro_mime.lower()) else standard_mime
    return "application/zip"


def _looks_like_image(head: bytes, major: str) -> bool:
    return (
        major == "image"
        or head.startswith(_IMAGE_MAGIC)
        or (len(head) >= 12 and head.startswith(b"RIFF") and head[8:12] == b"WEBP")
    )


def _probe_binary_headers(path: Path, head: bytes, guess: str, major: str) -> MediaProbe | None:
    stripped = head.removeprefix(codecs.BOM_UTF8).lstrip()
    if stripped.startswith(b"%PDF-"):
        pdf = _probe_pdf(path)
        if pdf.error is None or not (
            major == "text" and (_is_utf8_text(path, head) or _is_cp1252_text(path, head))
        ):
            return pdf

    markup = _sniff_markup(head)
    if markup is not None and _is_utf8_text(path, head):
        return MediaProbe("text", markup)

    if _looks_like_image(head, major):
        img = _probe_image(path, guess)
        if img is not None:
            return img

    if head.startswith(_ZIP_MAGIC):
        return MediaProbe("other", _probe_zip_mime(path, guess))

    # Rescue PDFs with leading non-text junk before %PDF- inside the first 1024 bytes.
    if b"%PDF-" in head[:1024] and not _is_utf8_text(path, head):
        pdf = _probe_pdf(path)
        if pdf.error is None:
            return pdf
    return None


def _late_legacy_text(path: Path) -> bool:
    """True when the first 256 KB are ASCII-led text (no control bytes) whose non-ASCII bytes come after the probe head.

    `_fallback_probe` only reaches this for text-typed files, so later decoding decides which encoding they are.
    """
    with path.open("rb") as stream:
        data = stream.read(_HEAD_BYTES * _TEXT_CHUNKS)
    return len(data.translate(None, _CTRL_BYTES_CP1252)) == len(data) and not data.isascii()


def _fallback_probe(
    guess: str,
    major: str,
    *,
    empty: bool = False,
    path: Path | None = None,
    head: bytes = b"",
) -> MediaProbe:
    if guess == "application/pdf":
        msg = "the file is empty" if empty else "could not be read as a PDF (no %PDF- header)"
        return MediaProbe("pdf", guess, error=msg)
    if major in ("image", "audio", "video"):
        msg = "the file is empty" if empty else f"could not be read as {major}"
        return MediaProbe(major, guess, error=msg)
    if empty:
        return MediaProbe("text", guess if major == "text" else "text/plain")
    if path is not None and (major == "text" or guess == "application/xml") and (
        _is_cp1252_text(path, head or None)
        or (len(head.translate(None, _CTRL_BYTES)) == len(head) and (looks_like_legacy_text(head) or (len(head) >= _HEAD_BYTES and head.isascii() and _late_legacy_text(path))))
    ):
        return MediaProbe("text", _sniff_markup(head) or guess)
    return MediaProbe("other", guess)


def inspect_file(path: Path, name: str) -> MediaProbe:
    """Classify `path` (logical `name`) by bytes/container headers first, then canonical extensions / `mimetypes`."""
    with path.open("rb") as stream:
        head = stream.read(_HEAD_BYTES)
    guess = _guess_mime(name) or "application/octet-stream"
    major = guess.partition("/")[0]
    if not head:
        return _fallback_probe(guess, major, empty=True)

    header_probe = _probe_binary_headers(path, head, guess, major)
    if header_probe is not None:
        return header_probe

    if guess != "application/pdf" and _is_utf8_text(path, head):
        mime = guess if major == "text" or guess in ("application/json", "application/xml") else "text/plain"
        return MediaProbe("text", mime)

    av_probe = _probe_av(path, name)
    if av_probe is not None:
        return av_probe

    probe = _fallback_probe(guess, major, path=path, head=head)
    if probe.kind in ("audio", "video") and _import_av_or_none() is None:
        error = (
            f"could not be read as {major} without PyAV. Install it with python -m pip install 'laceleaf[media]', "
            f"then add the file again with reprobe=True."
        )
        probe = replace(probe, error=error)
    return probe
