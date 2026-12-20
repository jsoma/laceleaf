"""Internal module. Do not import directly; use the public laceleaf.Bucket API instead (see help(laceleaf)).

PDFium page geometry, character/path boxes, and highlight box resolution.
"""
from __future__ import annotations

import ctypes
import math
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pypdfium2.raw as pdfium_c

from ..media.blobs import (
    IMAGE_SUFFIXES,
    PDFIUM_LOCK,
    ensure,
    image_size,
    open_pdf,
    pdf_object_bounds,
    pdfium_text,
    pdfium_text_units,
)
from .locations import Box, TextSpan

if TYPE_CHECKING:
    from .citation_model import Citation

_DEGENERATE_RECT_PT = 0.2
_MIN_FALLBACK_HEIGHT_PT = 1.0
_DEFAULT_FALLBACK_HEIGHT_PT = 10.0
_MIN_EXPANDED_HEIGHT_PT = 6.0
_MAX_EXPANDED_HEIGHT_PT = 36.0
_MIN_RECT_PT = 0.12  # a hairline is widened to about one 1/10 pt device pixel so it keeps a box


@dataclass(frozen=True, slots=True)
class PageChar:
    """One char of a PDF page's text: its offset into `Page.text()`, the char, its box and its font size in points."""

    offset: int
    char: str
    box: Box
    size: float


def _rect_to_box(
    pdf_page: Any,
    left: float,
    bottom: float,
    right: float,
    top: float,
    *,
    dev_w: int,
    dev_h: int,
    page_number: int,
    page_w: float,
    page_h: float,
) -> Box | None:
    dx0, dy0 = ctypes.c_int(), ctypes.c_int()
    dx1, dy1 = ctypes.c_int(), ctypes.c_int()
    pdfium_c.FPDF_PageToDevice(
        pdf_page.raw, 0, 0, dev_w, dev_h, 0, left, top, ctypes.byref(dx0), ctypes.byref(dy0)
    )
    pdfium_c.FPDF_PageToDevice(
        pdf_page.raw, 0, 0, dev_w, dev_h, 0, right, bottom, ctypes.byref(dx1), ctypes.byref(dy1)
    )
    x0 = max(0.0, min(1.0, min(dx0.value, dx1.value) / dev_w))
    x1 = max(0.0, min(1.0, max(dx0.value, dx1.value) / dev_w))
    y0 = max(0.0, min(1.0, min(dy0.value, dy1.value) / dev_h))
    y1 = max(0.0, min(1.0, max(dy0.value, dy1.value) / dev_h))
    if x0 < x1 and y0 < y1:
        return Box(x0, y0, x1, y1, page=page_number, width=float(page_w), height=float(page_h))
    return None


def _is_degenerate_rect(left: float, bottom: float, right: float, top: float) -> bool:
    if left == 0.0 and bottom == 0.0 and right == 0.0 and top == 0.0:
        return True
    return (right > left and (top - bottom) < _DEGENERATE_RECT_PT) or (
        top > bottom and (right - left) < _DEGENERATE_RECT_PT
    )


def _estimate_char_height(textpage: Any, char_idx: int) -> float:
    font_size = float(pdfium_c.FPDFText_GetFontSize(textpage.raw, char_idx))
    mat = pdfium_c.FS_MATRIX()
    if pdfium_c.FPDFText_GetMatrix(textpage.raw, char_idx, ctypes.byref(mat)):
        scale = max(math.hypot(float(mat.a), float(mat.b)), math.hypot(float(mat.c), float(mat.d)))
        est = font_size * scale
    else:
        est = font_size
    return est if math.isfinite(est) and est > 0.0 else 0.0


def _char_rect_and_height(textpage: Any, char_idx: int) -> tuple[float, float, float, float, float] | None:
    loose = pdfium_c.FS_RECTF()
    ok_loose = bool(pdfium_c.FPDFText_GetLooseCharBox(textpage.raw, char_idx, ctypes.byref(loose)))
    ll, lb, lr, lt = float(loose.left), float(loose.bottom), float(loose.right), float(loose.top)
    loose_ok = ok_loose and all(math.isfinite(v) for v in (ll, lb, lr, lt)) and lr > ll
    if loose_ok and (lt - lb) >= _MIN_FALLBACK_HEIGHT_PT:
        return (ll, lb, lr, lt, lt - lb)

    cl, cr, cb, ct = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    ok_cb = bool(
        pdfium_c.FPDFText_GetCharBox(
            textpage.raw, char_idx, ctypes.byref(cl), ctypes.byref(cr), ctypes.byref(cb), ctypes.byref(ct)
        )
    )
    cl_v, cb_v, cr_v, ct_v = float(cl.value), float(cb.value), float(cr.value), float(ct.value)
    char_ok = ok_cb and all(math.isfinite(v) for v in (cl_v, cb_v, cr_v, ct_v)) and cr_v > cl_v
    if char_ok:
        est_h = _estimate_char_height(textpage, char_idx)
        return (cl_v, cb_v, cr_v, ct_v, max(ct_v - cb_v, est_h))
    if loose_ok:
        est_h = _estimate_char_height(textpage, char_idx)
        return (ll, lb, lr, lt, max(lt - lb, est_h))
    return None


def _char_fallback_boxes(
    pdf_page: Any,
    textpage: Any,
    index: int,
    count: int,
    *,
    dev_w: int,
    dev_h: int,
    page_number: int,
    page_w: float,
    page_h: float,
) -> tuple[Box, ...]:
    """Per-line highlight fallback using loose/char boxes when PDFium's `get_rect()` collapses."""
    # Each line holds [left, bottom, right, top, base_y, ref_h, est_h].
    lines: list[list[float]] = []
    cur: list[float] | None = None
    force_new_line = False
    for ci in range(index, index + count):
        code = int(pdfium_c.FPDFText_GetUnicode(textpage.raw, ci))
        if code in (0x0A, 0x0D):
            force_new_line = True
            continue
        if code == 0 or chr(code).isspace():
            continue
        geom = _char_rect_and_height(textpage, ci)
        if geom is None:
            continue
        cl, cb, cr, ct, est_h = geom
        char_h = max(ct - cb, est_h)
        if cur is None or force_new_line or abs(cb - cur[4]) > max(2.0, 0.5 * max(cur[5], char_h)):
            if cur is not None:
                lines.append(cur)
            cur = [cl, cb, cr, ct, cb, char_h, est_h]
            force_new_line = False
        else:
            cur[0] = min(cur[0], cl)
            cur[1] = min(cur[1], cb)
            cur[2] = max(cur[2], cr)
            cur[3] = max(cur[3], ct)
            cur[5] = max(cur[5], char_h)
            cur[6] = max(cur[6], est_h)
    if cur is not None:
        lines.append(cur)

    boxes: list[Box] = []
    for left, bottom, right, top, _base_y, _ref_h, est_h in lines:
        if (top - bottom) < _MIN_FALLBACK_HEIGHT_PT:
            pad_h = (
                _DEFAULT_FALLBACK_HEIGHT_PT
                if est_h < _MIN_FALLBACK_HEIGHT_PT
                else min(max(est_h, _MIN_EXPANDED_HEIGHT_PT), _MAX_EXPANDED_HEIGHT_PT)
            )
            top = bottom + pad_h
        box = _rect_to_box(
            pdf_page,
            left,
            bottom,
            right,
            top,
            dev_w=dev_w,
            dev_h=dev_h,
            page_number=page_number,
            page_w=page_w,
            page_h=page_h,
        )
        if box is not None:
            boxes.append(box)
    return tuple(boxes)


def _rect_covers(outer: tuple[float, float, float, float], left: float, bottom: float, right: float, top: float) -> bool:
    ol, ob, or_, ot = outer
    mid_x = 0.5 * (left + right)
    mid_y = 0.5 * (bottom + top)
    return (ol - 0.5) <= mid_x <= (or_ + 0.5) and (ob - 0.5) <= mid_y <= (ot + 0.5)


def _has_uncovered_degenerate_char(
    textpage: Any,
    index: int,
    count: int,
    valid_rects: Sequence[tuple[float, float, float, float]],
) -> bool:
    """True if any char in `[index, index + count)` has degenerate height and was omitted by `get_rect()`."""
    cl, cr, cb, ct = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    for ci in range(index, index + count):
        if not pdfium_c.FPDFText_GetCharBox(
            textpage.raw, ci, ctypes.byref(cl), ctypes.byref(cr), ctypes.byref(cb), ctypes.byref(ct)
        ):
            continue
        cl_v, cb_v, cr_v, ct_v = float(cl.value), float(cb.value), float(cr.value), float(ct.value)
        if not (cr_v > cl_v and (ct_v - cb_v) < _DEGENERATE_RECT_PT):
            continue
        if not any(_rect_covers(rect, cl_v, cb_v, cr_v, ct_v) for rect in valid_rects):
            return True
    return False


def _range_boxes(pdf_page: Any, textpage: Any, index: int, count: int, page_number: int) -> tuple[Box, ...]:
    """PDFium's rectangles for chars [index, index + count), in rendered-page coordinates."""
    page_w, page_h = pdf_page.get_size()
    if page_w <= 0 or page_h <= 0 or count <= 0:
        return ()
    # PDFium maps to integer device pixels; use a virtual 10x render for sub-point precision.
    dev_w, dev_h = max(1, round(page_w * 10)), max(1, round(page_h * 10))
    boxes: list[Box] = []
    valid_rects: list[tuple[float, float, float, float]] = []
    has_degenerate = False
    for r_idx in range(textpage.count_rects(index, count)):
        left, bottom, right, top = textpage.get_rect(r_idx)
        if _is_degenerate_rect(left, bottom, right, top):
            has_degenerate = True
            continue
        box = _rect_to_box(
            pdf_page,
            left,
            bottom,
            right,
            top,
            dev_w=dev_w,
            dev_h=dev_h,
            page_number=page_number,
            page_w=page_w,
            page_h=page_h,
        )
        if box is not None:
            boxes.append(box)
            valid_rects.append((left, bottom, right, top))
    if boxes and not has_degenerate and not _has_uncovered_degenerate_char(textpage, index, count, valid_rects):
        return tuple(boxes)
    fallback = _char_fallback_boxes(
        pdf_page,
        textpage,
        index,
        count,
        dev_w=dev_w,
        dev_h=dev_h,
        page_number=page_number,
        page_w=page_w,
        page_h=page_h,
    )
    return fallback if fallback else tuple(boxes)


def _pdf_span_highlights(
    path: str, page_number: int, full_text: str | None, ranges: Sequence[tuple[int, int]]
) -> tuple[Box, ...]:
    """Boxes for each str offset range [start, end) of the page text, when the PDF still extracts exactly `full_text`."""
    if full_text is None:
        return ()
    with PDFIUM_LOCK:
        doc = open_pdf(path)
        if not 1 <= page_number <= len(doc):
            return ()
        with closing(doc[page_number - 1]) as pdf_page, closing(pdf_page.get_textpage()) as textpage:
            raw, text = pdfium_text(textpage)
            if text != full_text or not all(0 <= start < end <= len(text) for start, end in ranges):
                return ()
            units = pdfium_text_units(raw)
            boxes: list[Box] = []
            for start, end in ranges:
                first = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, units[start])
                last = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, units[end] - 1)
                if first < 0 or last < first:
                    return ()
                boxes.extend(_range_boxes(pdf_page, textpage, first, last - first + 1, page_number))
            return tuple(boxes)


def _shift_into(parent: TextSpan, child: TextSpan) -> TextSpan | None:
    """Each piece of `child`, offsets into `parent`'s quote, mapped back onto the text `parent` points into."""
    out: list[tuple[int, int]] = []
    for start, end in child.ranges:
        pos = 0
        for p_start, p_end in parent.ranges:
            lo, hi = max(start, pos), min(end, pos + p_end - p_start)
            if lo < hi:
                mapped = (p_start + lo - pos, p_start + hi - pos)
                if out and out[-1][1] >= mapped[0]:
                    out[-1] = (out[-1][0], max(out[-1][1], mapped[1]))
                else:
                    out.append(mapped)
            pos += p_end - p_start + 1
    if not out:
        return None
    return TextSpan(
        out[0][0], out[-1][1], field=parent.field, page=parent.page, spans=tuple(out) if len(out) > 1 else None
    )


def span_line_indices(
    line_texts: Sequence[str],
    spans: Sequence[tuple[int, int]],
) -> list[tuple[int, ...]]:
    """For each `(start, end)` span into `'\\n'.join(line_texts)`, return the overlapped line indices in order."""
    ranges: list[tuple[int, int, int]] = []
    pos = 0
    for idx, text in enumerate(line_texts):
        ranges.append((idx, pos, pos + len(text)))
        pos += len(text) + 1
    return [
        tuple(idx for idx, l_start, l_end in ranges if span_start < l_end and l_start < span_end)
        for span_start, span_end in spans
    ]


Rect = tuple[float, float, float, float]


def _on_line(word: Rect, line: Rect) -> bool:
    """The word's vertical center is inside the line box and the two overlap horizontally (OCR engines can draw a
    trailing word's box past its line's)."""
    return line[1] <= (word[1] + word[3]) / 2 <= line[3] and word[0] <= line[2] and line[0] <= word[2]


def _line_words(
    lines: Sequence[tuple[str, Rect]], words: Sequence[tuple[str, Rect]]
) -> list[list[tuple[int, int, Rect]]]:
    """Each line's words as `(start, end, box)` offsets into the newline-joined line texts.

    `words` is the page's flat word list in line order. A line takes the run of next words that sit on it
    (`_on_line`), and each must be found in the line text after the one before it; when one is not, the line gets
    no words and is boxed whole.
    """
    out: list[list[tuple[int, int, Rect]]] = []
    wi, pos = 0, 0
    for text, line_box in lines:
        placed: list[tuple[int, int, Rect]] = []
        at, aligned = 0, True
        while wi < len(words) and _on_line(words[wi][1], line_box):
            word = words[wi][0].strip()
            k = text.find(word, at) if word and aligned else -1
            if k < 0:
                aligned = False
            else:
                placed.append((pos + k, pos + k + len(word), words[wi][1]))
                at = k + len(word)
            wi += 1
        out.append(placed if aligned else [])
        pos += len(text) + 1
    return out


def _word_part(joined: str, word: tuple[int, int, Rect], lo: int, hi: int) -> Rect:
    """The part of a word's box under chars [lo, hi), split evenly by char for a horizontal left-to-right word (an
    OCR word such as "HILLCEMETERY." can hold more than the cited word); the whole box otherwise."""
    start, end, (x0, y0, x1, y1) = word
    if (lo <= start and end <= hi) or x1 - x0 < y1 - y0 or any(
        unicodedata.bidirectional(c) in ("R", "AL") for c in joined[start:end]
    ):
        return word[2]
    per_char = (x1 - x0) / (end - start)
    return (x0 + (max(lo, start) - start) * per_char, y0, x0 + (min(hi, end) - start) * per_char, y1)


def _line_boxes(
    lines: Sequence[tuple[str, Rect]],
    ranges: Sequence[tuple[int, int]],
    on: Citation,
    words: Sequence[tuple[str, Rect]] = (),
) -> tuple[Box, ...]:
    """Boxes for each char range [start, end) of the newline-joined `lines`, placed on the page `on` cites.

    On each line a range touches, the box is the union of the `words` it touches (only the cited chars' share of a
    word the range starts or ends inside) when every non-space char of the range on that line is inside one of them,
    and the whole line's box otherwise. When a non-whitespace char left
    out between two ranges falls under a box, that box would cover the omitted text, so there are no boxes at all.
    """
    page = on.page
    loc = on.location
    if isinstance(loc, Box) and loc.width is not None:
        size: tuple[float | None, float | None] = (loc.width, loc.height)
    elif page is not None and on.path:
        with PDFIUM_LOCK:
            width, height = open_pdf(ensure(on.path)).get_page_size(page - 1)
        size = (float(width), float(height))
    elif on.path and Path(on.path).suffix.lower() in IMAGE_SUFFIXES:
        size = image_size(ensure(on.path))
    else:
        size = (None, None)
    texts = [text for text, _ in lines]
    joined = "\n".join(texts)
    per_line = _line_words(lines, words) if words else [[] for _ in lines]
    starts = [0]
    for text in texts:
        starts.append(starts[-1] + len(text) + 1)
    covered: list[tuple[int, int]] = []
    rects: list[Rect] = []
    for start, end in ranges:
        for idx in span_line_indices(texts, [(start, end)])[0]:
            lo, hi = max(start, starts[idx]), min(end, starts[idx] + len(texts[idx]))
            hit = [w for w in per_line[idx] if w[0] < hi and lo < w[1]]
            inside = all(
                joined[i].isspace() or any(w[0] <= i < w[1] for w in hit) for i in range(lo, hi)
            )
            if hit and inside:
                covered.append((max(lo, hit[0][0]), min(hi, hit[-1][1])))
                parts = [_word_part(joined, w, lo, hi) for w in hit]
                rect = (
                    min(r[0] for r in parts), min(r[1] for r in parts),
                    max(r[2] for r in parts), max(r[3] for r in parts),
                )
            else:
                covered.append((starts[idx], starts[idx] + len(texts[idx])))
                rect = lines[idx][1]
            if rect not in rects:
                rects.append(rect)
    omitted = (
        i
        for (_, gap_start), (gap_end, _) in zip(ranges, ranges[1:], strict=False)
        for i in range(gap_start, gap_end)
        if not joined[i].isspace()
    )
    if any(lo <= i < hi for i in omitted for lo, hi in covered):
        return ()
    return tuple(Box(*rect, page=page, width=size[0], height=size[1]) for rect in rects)


@contextmanager
def _open_pdf_page(path: str, page_number: int) -> Iterator[tuple[Any, int, int, float, float] | None]:
    """(pdf page, device width, device height, page width, page height) under `PDFIUM_LOCK`, or None for no page."""
    with PDFIUM_LOCK:
        doc = open_pdf(path)
        if not 1 <= page_number <= len(doc):
            yield None
            return
        with closing(doc[page_number - 1]) as pdf_page:
            page_w, page_h = pdf_page.get_size()
            if page_w <= 0 or page_h <= 0:
                yield None
                return
            # The same virtual 10x device as citation highlights, so boxes round the same way.
            yield pdf_page, max(1, round(page_w * 10)), max(1, round(page_h * 10)), float(page_w), float(page_h)


def _char_font_size(textpage: Any, char_idx: int) -> float:
    """The drawn font size in points: the font size times the length of the text matrix's transformed y unit vector."""
    font_size = float(pdfium_c.FPDFText_GetFontSize(textpage.raw, char_idx))
    mat = pdfium_c.FS_MATRIX()
    if pdfium_c.FPDFText_GetMatrix(textpage.raw, char_idx, ctypes.byref(mat)):
        font_size *= math.hypot(float(mat.c), float(mat.d))
    return font_size if math.isfinite(font_size) and font_size > 0.0 else 0.0


def pdf_page_chars(path: str, page_number: int) -> tuple[PageChar, ...]:
    """Every non-whitespace char of the page text that PDFium places on the page, in text order, with its box and font
    size. A char drawn outside the crop box (text past the page edge) has no box on the rendered page and is left out."""
    out: list[PageChar] = []
    with _open_pdf_page(path, page_number) as opened:
        if opened is None:
            return ()
        pdf_page, dev_w, dev_h, page_w, page_h = opened
        with closing(pdf_page.get_textpage()) as textpage:
            raw, text = pdfium_text(textpage)
            units = pdfium_text_units(raw)
            for offset, char in enumerate(text):
                if char.isspace():
                    continue
                ci = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, units[offset])
                if ci < 0 or pdfium_c.FPDFText_IsGenerated(textpage, ci) == 1:
                    continue
                left, bottom, right, top = textpage.get_charbox(ci)
                box = _rect_to_box(
                    pdf_page,
                    left,
                    bottom,
                    right,
                    top,
                    dev_w=dev_w,
                    dev_h=dev_h,
                    page_number=page_number,
                    page_w=page_w,
                    page_h=page_h,
                )
                if box is None and (geom := _char_rect_and_height(textpage, ci)) is not None:
                    left, bottom, right, _top, height = geom
                    box = _rect_to_box(
                        pdf_page,
                        left,
                        bottom,
                        right,
                        bottom + height,
                        dev_w=dev_w,
                        dev_h=dev_h,
                        page_number=page_number,
                        page_w=page_w,
                        page_h=page_h,
                    )
                if box is not None:
                    out.append(PageChar(offset, char, box, _char_font_size(textpage, ci)))
    return tuple(out)


def pdf_page_rects(path: str, page_number: int) -> tuple[Box, ...]:
    """The bounding box of each vector path drawn on the page, including paths inside form XObjects."""
    out: list[Box] = []
    with _open_pdf_page(path, page_number) as opened:
        if opened is None:
            return ()
        pdf_page, dev_w, dev_h, page_w, page_h = opened
        bounds = pdf_object_bounds(pdf_page.raw, pdfium_c.FPDF_PAGEOBJ_PATH)
        for left, bottom, right, top in bounds:
            if right - left < _MIN_RECT_PT:
                left, right = (left + right - _MIN_RECT_PT) / 2, (left + right + _MIN_RECT_PT) / 2
            if top - bottom < _MIN_RECT_PT:
                bottom, top = (bottom + top - _MIN_RECT_PT) / 2, (bottom + top + _MIN_RECT_PT) / 2
            box = _rect_to_box(
                pdf_page,
                left,
                bottom,
                right,
                top,
                dev_w=dev_w,
                dev_h=dev_h,
                page_number=page_number,
                page_w=page_w,
                page_h=page_h,
            )
            if box is not None:
                out.append(box)
    return tuple(out)
