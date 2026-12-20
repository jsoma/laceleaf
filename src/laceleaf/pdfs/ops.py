"""Internal module. Do not import directly; use the public laceleaf.Bucket API instead (see help(laceleaf)).

PDFium operations: page counting/splitting, text extraction, OCR gating, and page rendering.
"""
import atexit
import ctypes
import io
import os
import re
import threading
import unicodedata
import uuid
from collections import OrderedDict
from collections.abc import Container, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from . import garbled as _garbled

PDFIUM_LOCK = threading.RLock()

# Open documents kept between reads, least recently used first. 16 covers a `parallel=N` tool whose workers each read
# their own PDF plus a citation display pass over a few more, for 16 file descriptors and PDFium's parsed xref per file.
PDF_DOC_CACHE_SIZE = 16
_PDF_DOCS: OrderedDict[str, tuple[tuple[int, ...], Any]] = OrderedDict()


def open_pdf(path: str) -> Any:
    """The open `PdfDocument` for the PDF file at `path` (call under `PDFIUM_LOCK`; do not close it).

    Kept open across calls and reopened when the file's device, inode, size, mtime or ctime changes."""
    st = os.stat(path)
    ident = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    hit = _PDF_DOCS.pop(path, None)
    if hit is not None and hit[0] == ident:
        _PDF_DOCS[path] = hit
        return hit[1]
    if hit is not None:
        hit[1].close()
    doc = pdfium.PdfDocument(path)
    _PDF_DOCS[path] = (ident, doc)
    while len(_PDF_DOCS) > PDF_DOC_CACHE_SIZE:
        _PDF_DOCS.popitem(last=False)[1][1].close()
    return doc


def forget_pdf(path: str) -> None:
    """Close the cached document for `path` after a caller changed it in memory (call under `PDFIUM_LOCK`)."""
    hit = _PDF_DOCS.pop(path, None)
    if hit is not None:
        hit[1].close()


@atexit.register
def close_pdf_docs() -> None:
    """Close every cached document."""
    with PDFIUM_LOCK:
        while _PDF_DOCS:
            _PDF_DOCS.popitem()[1][1].close()


_CID_ARTIFACT_RE = re.compile(r"\(cid:\d+\)")
_BROKEN_FONT_MIN_CHARS = 20
_BROKEN_FONT_RATIO = 0.10
_BROKEN_FONT_SHORT_MIN_BAD = 3
_BROKEN_FONT_SHORT_RATIO = 0.25
_IMAGE_DOMINATED_MIN_COVERAGE = 0.50
_IMAGE_DOMINATED_MAX_NON_WS_CHARS = 120

_MAX_FORM_DEPTH = 15
_IDENTITY_MATRIX: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def pdf_page_count(source: str | Path | bytes) -> int:
    """Number of pages in a PDF given its path or bytes."""
    with PDFIUM_LOCK:
        if isinstance(source, bytes):
            with closing(pdfium.PdfDocument(source)) as doc:
                return len(doc)
        return len(open_pdf(str(source)))


def write_pdf_pages(path: str, first: int, count: int, dst: str | Path) -> None:
    """Write pages `first` to `first + count - 1` of the PDF at `path` as a new PDF at `dst`."""
    with PDFIUM_LOCK, closing(pdfium.PdfDocument(path)) as src, closing(pdfium.PdfDocument.new()) as out:
        out.import_pages(src, list(range(first - 1, first - 1 + count)))
        out.save(str(dst))


def selected_pdf_bytes(pages: Sequence[tuple[str, int]]) -> bytes:
    """Copy the listed (path, 1-based page) pairs to one PDF in input order."""
    buffer = io.BytesIO()
    with PDFIUM_LOCK, closing(pdfium.PdfDocument.new()) as dest:
        for path, group in groupby(pages, key=lambda page: page[0]):
            with closing(pdfium.PdfDocument(path)) as src:
                dest.import_pages(src, [number - 1 for _, number in group])
        dest.save(buffer)
    return buffer.getvalue()


def pdf_page_size(path: str, number: int) -> tuple[float, float]:
    """Visible page size in points, including CropBox and intrinsic rotation."""
    with PDFIUM_LOCK:
        width, height = open_pdf(path).get_page_size(number - 1)
        return float(width), float(height)


def pdfium_text(textpage: Any) -> tuple[str, str]:
    """PDFium's text for a text page (call under `PDFIUM_LOCK`): the raw UTF-16 view and the page text made from it.

    The page text turns CR LF and a lone CR into LF and the char PDFium reports for a hyphen that ends a line
    (U+0002 or U+FFFE) into `-`, so each str char still matches one span of the raw text (see `pdfium_text_units`).
    """
    count = textpage.count_chars()
    # Pass index and count: pypdfium2 4.28+ turns the default (0, -1) into get_text_bounded, which drops cropped text.
    # errors="replace" makes an unpaired UTF-16 unit one U+FFFD, so later str offsets still line up with text indices.
    raw: str = textpage.get_text_range(0, count, errors="replace") if count > 0 else ""
    if "\u0644" in raw:
        raw = _lam_ligatures_in_logical_order(textpage, raw)
    if not raw.isascii():
        raw = _blank_glyphs_as_spaces(textpage, raw)
    return raw, raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x02", "-").replace("\ufffe", "-")


# PDFium leaves a few thousandths of a point on a blank glyph's box; the smallest inked glyph (a period at 2 pt) is
# about 0.2 pt.
_BLANK_GLYPH_PT = 0.05


def _single_byte_high_chars() -> frozenset[str]:
    """Letters, digits, punctuation and symbols that PDFium's built-in single-byte tables (WinAnsi, MacRoman) give
    for codes 0x80-0xFF. Only these come from decoding a code with no ToUnicode map; any other char was mapped on
    purpose, and a glyph missing from its font (an emoji in a Latin font) draws nothing but is still that char."""
    out: set[str] = set()
    for codec in ("cp1252", "mac_roman"):
        for code in range(0x80, 0x100):
            try:
                ch = bytes([code]).decode(codec)
            except UnicodeDecodeError:
                continue
            if unicodedata.category(ch)[0] in "LNPS":
                out.add(ch)
    return frozenset(out)


_SINGLE_BYTE_HIGH_CHARS = _single_byte_high_chars()


def _blank_glyphs_as_spaces(textpage: Any, raw: str) -> str:
    """Read a glyph that draws nothing as the space it stands for.

    A subset font with no ToUnicode map and no /Encoding can use a high code for its blank space glyph; PDFium then
    decodes that code through a built-in table ("Invoice\u00c4Date" for "Invoice Date"). Such a glyph has a box of
    (almost) zero height or width. A letter, digit, punctuation mark or symbol from those tables always draws ink,
    so one with an empty box is a space. The text keeps its length, so offsets still line up with PDFium's char
    indices.
    """
    chars = list(raw)
    unit = 0
    changed = False
    for i, ch in enumerate(chars):
        if ch in _SINGLE_BYTE_HIGH_CHARS:
            # Text indices count UTF-16 units; an astral char before this one shifts them off PDFium's char indices.
            ci = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage.raw, unit)
            if ci >= 0:
                left, bottom, right, top = textpage.get_charbox(ci)
                if right - left < _BLANK_GLYPH_PT or top - bottom < _BLANK_GLYPH_PT:
                    chars[i] = " "
                    changed = True
        unit += 2 if ord(ch) > 0xFFFF else 1
    return "".join(chars) if changed else raw


# Second letters of the lam-initial ligatures: lam-alef (لا لأ لإ لآ), lam-meem, lam-jeem, lam-hah, lam-khah.
_LAM_LIGATURE_SECONDS = frozenset("\u0627\u0623\u0625\u0622\u0645\u062c\u062d\u062e")


def _lam_ligatures_in_logical_order(textpage: Any, raw: str) -> str:
    """Put lam first again in each lam ligature that PDFium reports in visual order.

    Some Arabic fonts map a ligature glyph such as lam-alef to its two chars backwards ("األمم" for "الأمم",
    "املطبعة" for "المطبعة"). Both chars then share the glyph's one box, while a real alef or meem before lam
    ("إلى", "علم") has two boxes. Fonts that already report "لا" in order are unchanged; so is the text length.
    """
    chars = list(raw)
    unit = 0
    for i, ch in enumerate(chars[:-1]):
        if (
            ch in _LAM_LIGATURE_SECONDS
            and chars[i + 1] == "\u0644"
            and textpage.get_charbox(unit) == textpage.get_charbox(unit + 1)
        ):
            chars[i], chars[i + 1] = "\u0644", ch
        unit += 2 if ord(ch) > 0xFFFF else 1
    return "".join(chars)


def pdfium_text_units(raw: str) -> list[int]:
    """The UTF-16 text index in `raw` where each str char of the page text starts, plus the end index."""
    if not raw:
        return [0]
    if raw.isascii() or max(raw) <= "\uffff":
        if "\r\n" not in raw:
            return list(range(len(raw) + 1))
        units: list[int] = []
        offset = 0
        for part in raw.split("\r\n"):
            end = offset + len(part) + 1
            units.extend(range(offset, end))
            offset = end + 1
        return units
    units = []
    pos = i = 0
    while i < len(raw):
        units.append(pos)
        step = 2 if raw.startswith("\r\n", i) else 1
        pos += sum(2 if ord(ch) > 0xFFFF else 1 for ch in raw[i:i + step])
        i += step
    units.append(pos)
    return units


def pdf_page_text(path: str, number: int) -> str:
    """Text of one PDF page as PDFium extracts it; empty for a page with no text layer."""
    with (
        PDFIUM_LOCK,
        closing(open_pdf(path)[number - 1]) as page,
        closing(page.get_textpage()) as textpage,
    ):
        return pdfium_text(textpage)[1]


def pdf_pages_text_and_sizes(
    path: str,
    page_nums: Sequence[int],
    *,
    text_pages: Container[int] = (),
    size_pages: Container[int] = (),
) -> tuple[dict[int, str], dict[int, tuple[float, float]]]:
    """Read embedded text and/or visible sizes for 1-based PDF pages."""
    texts: dict[int, str] = {}
    sizes: dict[int, tuple[float, float]] = {}
    if not page_nums:
        return texts, sizes
    with PDFIUM_LOCK:
        doc = open_pdf(path)
        for pnum in page_nums:
            if pnum in size_pages:
                w, h = doc.get_page_size(pnum - 1)
                sizes[pnum] = (float(w), float(h))
            if pnum in text_pages:
                with closing(doc[pnum - 1]) as pdf_page, closing(pdf_page.get_textpage()) as textpage:
                    texts[pnum] = pdfium_text(textpage)[1]
    return texts, sizes


@dataclass(frozen=True, slots=True)
class OcrGateDecision:
    """Inspectable result of evaluating whether a PDF page's embedded text should trigger OCR."""

    text: str
    needs_ocr: bool
    reason: str
    char_count: int
    unreadable_ratio: float
    image_coverage: float
    # Advisory only, never sets `needs_ocr`: excess trigram bits per letter over typical text in the page's script
    # (0 typical, above 1.5 likely garbled). None when the gate flags the page, it has under 50 letters, or the model
    # has no baseline for its script.
    garbled_score: float | None = None


def _is_broken_font_char(ch: str) -> bool:
    """True for U+FFFD, Private Use Area glyphs, or non-whitespace C0/C1/DEL control characters."""
    cp = ord(ch)
    if cp == 0xFFFD:
        return True
    if 0xE000 <= cp <= 0xF8FF or 0xF0000 <= cp <= 0xFFFFD or 0x100000 <= cp <= 0x10FFFD:
        return True
    if cp < 0x20:
        return cp not in (0x09, 0x0A, 0x0B, 0x0C, 0x0D)
    return cp == 0x7F or 0x80 <= cp <= 0x9F


def _text_quality_stats(text: str) -> tuple[int, int, float]:
    """Return `(non_ws_chars, unreadable_chars, unreadable_ratio)` for extracted PDF page text."""
    total_non_ws = 0
    bad_chars = 0
    for ch in text:
        if _is_broken_font_char(ch):
            total_non_ws += 1
            bad_chars += 1
        elif not ch.isspace():
            total_non_ws += 1
    if total_non_ws == 0:
        return 0, 0, 0.0
    cid_chars = sum(match.end() - match.start() for match in _CID_ARTIFACT_RE.finditer(text))
    unreadable = min(total_non_ws, bad_chars + cid_chars)
    return total_non_ws, unreadable, unreadable / total_non_ws


def _is_broken_font_stats(char_count: int, unreadable: int, unreadable_ratio: float) -> bool:
    if char_count <= 0 or unreadable <= 0:
        return False
    if unreadable >= char_count:
        return True
    if char_count >= _BROKEN_FONT_MIN_CHARS:
        return unreadable_ratio >= _BROKEN_FONT_RATIO
    return unreadable >= _BROKEN_FONT_SHORT_MIN_BAD and unreadable_ratio >= _BROKEN_FONT_SHORT_RATIO


def evaluate_ocr_gate_text(
    text: str,
    *,
    min_chars: int = 1,
    image_coverage: float = 0.0,
) -> OcrGateDecision:
    """Evaluate embedded page text and raster image coverage against the OCR gate rules."""
    decision = _gate_text(text, min_chars=min_chars, image_coverage=image_coverage)
    return decision if decision.needs_ocr else replace(decision, garbled_score=_garbled.garbled_score(text))


def _gate_text(text: str, *, min_chars: int, image_coverage: float) -> OcrGateDecision:
    """The gate rules alone, without the garbled-text score."""
    coverage = max(0.0, min(1.0, float(image_coverage)))
    char_count, unreadable, unreadable_ratio = _text_quality_stats(text)
    reason = "ok"
    if min_chars > 0 and max(len(text.strip()), char_count) < min_chars:
        reason = "empty_or_short"
    elif _is_broken_font_stats(char_count, unreadable, unreadable_ratio):
        reason = "broken_font"
    elif coverage >= _IMAGE_DOMINATED_MIN_COVERAGE and char_count < _IMAGE_DOMINATED_MAX_NON_WS_CHARS:
        reason = "image_dominated"
    return OcrGateDecision(
        text=text,
        needs_ocr=reason != "ok",
        reason=reason,
        char_count=char_count,
        unreadable_ratio=unreadable_ratio,
        image_coverage=coverage,
    )


def _rect_union_area(rects: list[tuple[float, float, float, float]]) -> float:
    """Exact union area of axis-aligned `(x0, y0, x1, y1)` rectangles via vertical sweep."""
    if not rects:
        return 0.0
    xs = sorted({x for rect in rects for x in (rect[0], rect[2])})
    total = 0.0
    for x0, x1 in zip(xs, xs[1:], strict=False):
        if x1 <= x0:
            continue
        ys = sorted((rect[1], rect[3]) for rect in rects if rect[0] < x1 and rect[2] > x0)
        if not ys:
            continue
        covered_y = 0.0
        cur_y0, cur_y1 = ys[0]
        for y0, y1 in ys[1:]:
            if y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        total += (x1 - x0) * covered_y
    return total


def _compose_matrix(
    outer: tuple[float, float, float, float, float, float],
    inner: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Compose two PDF affine matrices `(a, b, c, d, e, f)` applying `inner` then `outer`."""
    oa, ob, oc, od, oe, of = outer
    ia, ib, ic, id_, ie, if_ = inner
    return (
        oa * ia + oc * ib,
        ob * ia + od * ib,
        oa * ic + oc * id_,
        ob * ic + od * id_,
        oa * ie + oc * if_ + oe,
        ob * ie + od * if_ + of,
    )


def _transform_bounds(
    bounds: tuple[float, float, float, float],
    matrix: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float]:
    """Transform an axis-aligned rectangle `(left, bottom, right, top)` through a PDF affine matrix."""
    left, bottom, right, top = bounds
    a, b, c, d, e, f = matrix
    corners = (
        (a * left + c * bottom + e, b * left + d * bottom + f),
        (a * right + c * bottom + e, b * right + d * bottom + f),
        (a * left + c * top + e, b * left + d * top + f),
        (a * right + c * top + e, b * right + d * top + f),
    )
    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]
    return min(xs), min(ys), max(xs), max(ys)


type _Bounds = tuple[float, float, float, float]


def _clip_bounds(obj: Any) -> _Bounds | None:
    """Return the intersection of the graphics-state clips’ enclosing boxes in parent coordinates."""
    clip = pdfium_c.FPDFPageObj_GetClipPath(obj)
    bounds = None
    for path in range(pdfium_c.FPDFClipPath_CountPaths(clip)):
        points = []
        for i in range(pdfium_c.FPDFClipPath_CountPathSegments(clip, path)):
            segment = pdfium_c.FPDFClipPath_GetPathSegment(clip, path, i)
            x, y = ctypes.c_float(), ctypes.c_float()
            if pdfium_c.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y)):
                points.append((x.value, y.value))
        if points:
            xs, ys = zip(*points, strict=True)
            bounds = _intersect_bounds(bounds, (min(xs), min(ys), max(xs), max(ys)))
    return bounds


def _intersect_bounds(a: _Bounds | None, b: _Bounds) -> _Bounds:
    return b if a is None else (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _object_page_bounds(
    raw_obj: Any, object_type: int, matrix: tuple[float, float, float, float, float, float], inherited_clip: _Bounds | None,
) -> _Bounds | None:
    left = ctypes.c_float()
    bottom = ctypes.c_float()
    right = ctypes.c_float()
    top = ctypes.c_float()
    if pdfium_c.FPDFPageObj_GetBounds(
        raw_obj,
        ctypes.byref(left),
        ctypes.byref(bottom),
        ctypes.byref(right),
        ctypes.byref(top),
    ):
        raw_bounds = (float(left.value), float(bottom.value), float(right.value), float(top.value))
        if object_type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            raw_bounds = _intersect_bounds(_clip_bounds(raw_obj), raw_bounds)
            if raw_bounds[0] >= raw_bounds[2] or raw_bounds[1] >= raw_bounds[3]:
                return None
        page_bounds = _transform_bounds(raw_bounds, matrix) if matrix != _IDENTITY_MATRIX else raw_bounds
        bounds = _intersect_bounds(inherited_clip, page_bounds)
        if inherited_clip is None or (bounds[0] < bounds[2] and bounds[1] < bounds[3]):
            return bounds
    return None


def pdf_object_bounds(
    container: Any,
    object_type: int,
    *,
    depth: int = 0,
    matrix: tuple[float, float, float, float, float, float] = _IDENTITY_MATRIX,
    inherited_clip: tuple[float, float, float, float] | None = None,
) -> Iterator[tuple[float, float, float, float]]:
    """Yield page-space bounds for objects of the requested type, including objects inside forms."""
    is_form = depth > 0
    count = int(
        pdfium_c.FPDFFormObj_CountObjects(container)
        if is_form
        else pdfium_c.FPDFPage_CountObjects(container)
    )
    if count <= 0:
        return
    for idx in range(count):
        raw_obj = (
            pdfium_c.FPDFFormObj_GetObject(container, idx)
            if is_form
            else pdfium_c.FPDFPage_GetObject(container, idx)
        )
        if not raw_obj:
            continue
        obj_type = int(pdfium_c.FPDFPageObj_GetType(raw_obj))
        if obj_type == object_type:
            bounds = _object_page_bounds(raw_obj, object_type, matrix, inherited_clip)
            if bounds is not None:
                yield bounds
        elif obj_type == pdfium_c.FPDF_PAGEOBJ_FORM and depth < _MAX_FORM_DEPTH:
            mat = pdfium_c.FS_MATRIX()
            if pdfium_c.FPDFPageObj_GetMatrix(raw_obj, ctypes.byref(mat)):
                form_matrix = (float(mat.a), float(mat.b), float(mat.c), float(mat.d), float(mat.e), float(mat.f))
                child_matrix = _compose_matrix(matrix, form_matrix)
            else:
                child_matrix = matrix
            clip = inherited_clip
            if object_type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
                local = _clip_bounds(raw_obj)
                if local is not None:
                    if local[0] >= local[2] or local[1] >= local[3]:
                        continue
                    clip = _intersect_bounds(clip, _transform_bounds(local, matrix))
            yield from pdf_object_bounds(raw_obj, object_type, depth=depth + 1, matrix=child_matrix, inherited_clip=clip)


def _pdf_page_bbox(page: Any, raw_page: Any) -> tuple[float, float, float, float]:
    """Visible page bounding box `(left, bottom, right, top)` in PDF page coordinates."""
    rect = pdfium_c.FS_RECTF()
    if pdfium_c.FPDF_GetPageBoundingBox(raw_page, ctypes.byref(rect)):
        return float(rect.left), float(rect.bottom), float(rect.right), float(rect.top)
    width, height = page.get_size()
    return 0.0, 0.0, float(width), float(height)


def _pdf_page_image_coverage(page: Any) -> float:
    """Fraction `[0.0, 1.0]` of visible page area covered by raster image objects (call under `PDFIUM_LOCK`)."""
    raw_page = getattr(page, "raw", None)
    if raw_page is None:
        return 0.0
    px0, py0, px1, py1 = _pdf_page_bbox(page, raw_page)
    page_area = max(0.0, px1 - px0) * max(0.0, py1 - py0)
    if page_area <= 0.0:
        return 0.0
    image_bounds = pdf_object_bounds(raw_page, pdfium_c.FPDF_PAGEOBJ_IMAGE)
    clipped: list[tuple[float, float, float, float]] = []
    for bounds in image_bounds:
        x0 = max(px0, min(px1, bounds[0]))
        y0 = max(py0, min(py1, bounds[1]))
        x1 = max(px0, min(px1, bounds[2]))
        y1 = max(py0, min(py1, bounds[3]))
        if x1 > x0 and y1 > y0:
            clipped.append((x0, y0, x1, y1))
    if not clipped:
        return 0.0
    return min(1.0, _rect_union_area(clipped) / page_area)


def _pdf_page_ocr_gate_open(page: Any, textpage: Any, *, min_chars: int = 1) -> tuple[OcrGateDecision, str]:
    """Run the OCR gate on an already-open PDFium page and textpage (call under `PDFIUM_LOCK`)."""
    raw_text, text = pdfium_text(textpage)
    decision = _gate_text(text, min_chars=min_chars, image_coverage=0.0)
    if not decision.needs_ocr:
        coverage = _pdf_page_image_coverage(page)
        if coverage > 0.0:
            decision = _gate_text(text, min_chars=min_chars, image_coverage=coverage)
    if decision.needs_ocr:
        return decision, raw_text
    return replace(decision, garbled_score=_garbled.garbled_score(text)), raw_text


def pdf_page_ocr_gate(path: str, number: int, *, min_chars: int = 1) -> OcrGateDecision:
    """Inspect a PDF page's embedded text and raster image coverage to decide whether OCR is needed."""
    with (
        PDFIUM_LOCK,
        closing(open_pdf(path)[number - 1]) as page,
        closing(page.get_textpage()) as textpage,
    ):
        return _pdf_page_ocr_gate_open(page, textpage, min_chars=min_chars)[0]


def _render_pdf_page_open(pdf_page: Any, dpi: int) -> Any:
    """Render an already-open PDFium page to a detached PIL Image (call under `PDFIUM_LOCK`)."""
    with closing(pdf_page.render(scale=dpi / 72.0)) as bitmap:
        return bitmap.to_pil().copy()


def render_pdf_page_image(path: str, page: int, dpi: int) -> Any:
    """Render one PDF page to a detached PIL Image under a process-wide PDFium serialization lock."""
    with (
        PDFIUM_LOCK,
        closing(open_pdf(path)[page - 1]) as pdf_page,
    ):
        return _render_pdf_page_open(pdf_page, dpi)


def _rasterize_pdf_page_to_png(blob_path: str, page: int, dpi: int, dest: Path) -> None:
    """Rasterize one PDF page with PDFium and write it atomically to `dest` as PNG."""
    img = render_pdf_page_image(blob_path, page, dpi)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        img.save(tmp, format="PNG")
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

