"""Group a PDF page's characters into words with normalized boxes."""
from __future__ import annotations

import ctypes
import math
import unicodedata
from collections.abc import Sequence
from contextlib import closing
from typing import Any

import pypdfium2.raw as pdfium_c

from ..media.blobs import PDFIUM_LOCK, ensure, open_pdf, pdfium_text, pdfium_text_units
from ..media.byte_facts import blob_fact, page_size, page_text
from ..units.pdf_geometry import (
    PageChar,
    _char_font_size,
    _char_rect_and_height,
    _rect_to_box,
    pdf_page_chars,
)

# Native PDF char-to-word grouping thresholds in points (aligned with pdfplumber's WordExtractor and `forms.py`).
_CHAR_LINE_DY_RATIO: float = 0.65
_CHAR_LINE_BACKSTEP_RATIO: float = 0.40
_CHAR_WORD_GAP_MIN_PT: float = 2.0
_CHAR_WORD_GAP_RATIO: float = 0.35
# Between two chars with no PDFium space, a word break needs an advance gap (the next char's origin minus where this
# char's advance ends) wider than the line's median advance gap plus this share of its median advance.
_CHAR_PITCH_GAP_RATIO: float = 0.5
_CHAR_PITCH_GAP_MIN_PT: float = 1.0
_LINE_BREAK_CHARS = frozenset("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")

Rect = tuple[float, float, float, float]
# `(offset, char, x0, y0, x1, y1, size, direction, adv0, adv1)`: `adv0..adv1` is the char's origin-to-advance span along
# its reading axis in display points (`_NO_SPAN` when PDFium gives none).
_RawChar = tuple[int, str, float, float, float, float, float, int, float, float]
_Span = tuple[float, float]
_NO_SPAN: _Span = (0.0, 0.0)
_DeviceAffine = tuple[float, float, float, float, float, float]


def _page_device_affine(pdf_page: Any, dev_w: int, dev_h: int) -> _DeviceAffine | None:
    """Affine map `(ax, bx, tx, ay, by, ty)` from PDF page points to virtual `dev_w x dev_h` device coordinates."""
    raw = pdf_page.raw
    px, py = ctypes.c_double(), ctypes.c_double()
    px_ref, py_ref = ctypes.byref(px), ctypes.byref(py)
    if not pdfium_c.FPDF_DeviceToPage(raw, 0, 0, dev_w, dev_h, 0, 0, 0, px_ref, py_ref):
        return None
    ox, oy = px.value, py.value
    if not pdfium_c.FPDF_DeviceToPage(raw, 0, 0, dev_w, dev_h, 0, dev_w, 0, px_ref, py_ref):
        return None
    ux, uy = px.value - ox, py.value - oy
    if not pdfium_c.FPDF_DeviceToPage(raw, 0, 0, dev_w, dev_h, 0, 0, dev_h, px_ref, py_ref):
        return None
    vx, vy = px.value - ox, py.value - oy
    det = ux * vy - vx * uy
    if not math.isfinite(det) or det == 0.0:
        return None
    inv_det = 1.0 / det
    ax = (vy * inv_det) * dev_w
    bx = (-vx * inv_det) * dev_w
    ay = (-uy * inv_det) * dev_h
    by = (ux * inv_det) * dev_h
    tx = -(ax * ox + bx * oy)
    ty = -(ay * ox + by * oy)
    if not all(math.isfinite(v) for v in (ax, bx, tx, ay, by, ty)):
        return None
    return ax, bx, tx, ay, by, ty


def _char_angle_dir(page_rot: int, base_dir: int, tp_raw: Any, ci: int) -> int:
    rad = pdfium_c.FPDFText_GetCharAngle(tp_raw, ci)
    if rad == 0.0:
        return base_dir
    deg = math.degrees(rad) if math.isfinite(rad) else 0.0
    return (round((page_rot + deg) / 90.0) * 90) % 360


def _advance_span(
    loose: Any,
    affine: _DeviceAffine,
    scale: tuple[float, float],
    page_dims: tuple[float, float],
    direction: int,
) -> _Span:
    """A char's loose box (origin to origin plus advance, from `FPDFText_GetLooseCharBox`) along its reading axis, in
    display points; `scale` maps the affine's virtual device units to points."""
    ax, bx, tx, ay, by, ty = affine
    left, top, right, bottom = loose.left, loose.top, loose.right, loose.bottom
    if direction in {0, 180}:
        sa, sb = (ax * left + bx * top + tx) * scale[0], (ax * right + bx * bottom + tx) * scale[0]
        lo, hi = (sa, sb) if sa <= sb else (sb, sa)
        if direction == 180:
            lo, hi = page_dims[0] - hi, page_dims[0] - lo
    else:
        sa, sb = (ay * left + by * top + ty) * scale[1], (ay * right + by * bottom + ty) * scale[1]
        lo, hi = (sa, sb) if sa <= sb else (sb, sa)
        if direction == 270:
            lo, hi = page_dims[1] - hi, page_dims[1] - lo
    return (lo, hi) if lo < hi and math.isfinite(hi - lo) else _NO_SPAN


def _extract_open_page_chars(
    pdf_page: Any,
    textpage: Any,
    page_number: int,
    raw: str,
    text: str,
) -> tuple[tuple[PageChar, ...], tuple[int, ...], tuple[_Span, ...], float, float]:
    """Extract canonical PDFium `PageChar`s, display directions and advance spans (call under `PDFIUM_LOCK`).

    Uses the exact `_rect_to_box` / `_char_font_size` geometry shared with `pdf_page_chars` so public
    `Page.chars()` and region-clipped word extraction agree identically across cold and warm caches.
    """
    page_w, page_h = pdf_page.get_size()
    if page_w <= 0 or page_h <= 0 or not text:
        return (), (), (), float(page_w), float(page_h)
    page_rot = int(pdf_page.get_rotation())
    base_dir = (round(page_rot / 90.0) * 90) % 360
    dev_w, dev_h = max(1, round(page_w * 10)), max(1, round(page_h * 10))
    affine = _page_device_affine(pdf_page, dev_w, dev_h)
    dims = (float(page_w), float(page_h))
    scale = (dims[0] / dev_w, dims[1] / dev_h)
    loose = pdfium_c.FS_RECTF()
    loose_ref = ctypes.byref(loose)
    units = pdfium_text_units(raw)
    tp_raw = textpage.raw
    out: list[PageChar] = []
    dirs: list[int] = []
    spans: list[_Span] = []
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
            page_w=float(page_w),
            page_h=float(page_h),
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
                page_w=float(page_w),
                page_h=float(page_h),
            )
        if box is not None:
            out.append(PageChar(offset, char, box, _char_font_size(textpage, ci)))
            ch_dir = _char_angle_dir(page_rot, base_dir, tp_raw, ci)
            dirs.append(ch_dir)
            spans.append(
                _advance_span(loose, affine, scale, dims, ch_dir)
                if affine is not None and pdfium_c.FPDFText_GetLooseCharBox(tp_raw, ci, loose_ref)
                else _NO_SPAN
            )
    return tuple(out), tuple(dirs), tuple(spans), float(page_w), float(page_h)


def _char_axes_pt(x0: float, y0: float, x1: float, y1: float, direction: int, page_w: float, page_h: float) -> Rect:
    """Project normalized top-left box into `(inline_start, inline_end, cross_start, cross_end)` in points."""
    if direction == 90:
        return y0 * page_h, y1 * page_h, x0 * page_w, x1 * page_w
    if direction == 180:
        return (1.0 - x1) * page_w, (1.0 - x0) * page_w, y0 * page_h, y1 * page_h
    if direction == 270:
        return (1.0 - y1) * page_h, (1.0 - y0) * page_h, x0 * page_w, x1 * page_w
    return x0 * page_w, x1 * page_w, y0 * page_h, y1 * page_h


def _line_pitch_tols(page_text_str: str, raw_chars: Sequence[_RawChar]) -> list[float | None]:
    """Per char, the advance gap above which an unspaced step breaks a word on that char's text line, or None.

    A text line is a run of same-direction chars with no line break between them in the page text. Its tolerance is
    the median advance gap between unspaced neighbours (letter spacing, 0 or more) plus `_CHAR_PITCH_GAP_RATIO` of the
    median advance, so letter-spaced headings, wide-advance glyphs and fixed-pitch CJK stay whole. Chars without an
    advance (combining marks, fonts PDFium has no widths for) are left out of the medians.
    """
    tols: list[float | None] = []
    advances: list[float] = []
    gaps: list[float] = []
    line_start = 0
    prev_offset, prev_dir = -1, -1
    span_offset, p0, p1 = -1, 0.0, 0.0  # the last char on this line with an advance
    for idx, raw_ch in enumerate(raw_chars):
        offset, ch_dir, a0, a1 = raw_ch[0], raw_ch[7], raw_ch[8], raw_ch[9]
        if idx and (
            ch_dir != prev_dir
            or offset <= prev_offset
            or (
                offset > prev_offset + 1
                and any(c in _LINE_BREAK_CHARS for c in page_text_str[prev_offset + 1 : offset])
            )
        ):
            tols.extend([_pitch_tol(advances, gaps)] * (idx - line_start))
            advances.clear()
            gaps.clear()
            line_start, span_offset = idx, -1
        prev_offset, prev_dir = offset, ch_dir
        if a1 <= a0:
            span_offset = -1
            continue
        advances.append(a1 - a0)
        if span_offset >= 0 and (
            offset == span_offset + 1 or not any(c.isspace() for c in page_text_str[span_offset + 1 : offset])
        ):
            gaps.append(a0 - p1 if a0 + a1 >= p0 + p1 else p0 - a1)
        span_offset, p0, p1 = offset, a0, a1
    tols.extend([_pitch_tol(advances, gaps)] * (len(raw_chars) - line_start))
    return tols


def _pitch_tol(advances: list[float], gaps: list[float]) -> float | None:
    if not advances:
        return None
    return max(_CHAR_PITCH_GAP_MIN_PT, max(0.0, _median(gaps)) + _CHAR_PITCH_GAP_RATIO * _median(advances))


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def _step_breaks_word(  # noqa: PLR0913
    page_text_str: str,
    prev: _RawChar,
    ch: _RawChar,
    prev_axes: Rect,
    ch_axes: Rect,
    *,
    is_nsm: bool,
    word_sign: int,
    ch_sign: int,
    pitch_tol: float | None,
) -> tuple[bool, int]:
    """Return `(should_split, updated_word_sign)` for consecutive chars `(prev, ch)`."""
    prev_offset, offset = prev[0], ch[0]
    if ch[7] != prev[7] or offset <= prev_offset:
        return True, 0
    if word_sign != 0 and ch_sign not in (0, word_sign):
        return True, 0
    if (offset > prev_offset + 1 and any(c.isspace() for c in page_text_str[prev_offset + 1 : offset])) or (
        ("\u2500" <= prev[1] <= "\u259f") != ("\u2500" <= ch[1] <= "\u259f")  # box-drawing table rules vs text
    ):
        return True, 0
    p_in0, p_in1, p_cr0, p_cr1 = prev_axes
    c_in0, c_in1, c_cr0, c_cr1 = ch_axes
    max_cross = max(c_cr1 - c_cr0, p_cr1 - p_cr0)
    font_pt = max(float(ch[6]), float(prev[6]))
    ref_pt = max(max_cross, font_pt) if font_pt > 0.0 else max(max_cross, c_in1 - c_in0, p_in1 - p_in0, 6.0)
    if abs(0.5 * (c_cr0 + c_cr1) - 0.5 * (p_cr0 + p_cr1)) > ref_pt * _CHAR_LINE_DY_RATIO:
        return True, 0
    inline_gap_tol = max(_CHAR_WORD_GAP_MIN_PT, (font_pt if font_pt > 0.0 else ref_pt) * _CHAR_WORD_GAP_RATIO)
    step_sign = word_sign or ch_sign
    if step_sign == 0:
        c_mid, p_mid = 0.5 * (c_in0 + c_in1), 0.5 * (p_in0 + p_in1)
        step_sign = -1 if c_mid < p_mid else (1 if c_mid > p_mid else 0)
    if step_sign < 0:
        inline_gap = p_in0 - c_in1
        backstep = (c_in0 - p_in1 > inline_gap_tol) or (
            not is_nsm and c_in1 > p_in1 + ref_pt * _CHAR_LINE_BACKSTEP_RATIO
        )
    else:
        inline_gap = c_in0 - p_in1
        backstep = (p_in0 - c_in1 > inline_gap_tol) or (
            not is_nsm and c_in0 < p_in0 - ref_pt * _CHAR_LINE_BACKSTEP_RATIO
        )
    if backstep or (not is_nsm and _gap_breaks(prev, ch, step_sign, pitch_tol, inline_gap > inline_gap_tol)):
        return True, 0
    return False, (word_sign or step_sign)


def _gap_breaks(prev: _RawChar, ch: _RawChar, step_sign: int, pitch_tol: float | None, ink_breaks: bool) -> bool:
    """Whether the unspaced gap between `prev` and `ch` is a word break: their advance gap against the line's
    `pitch_tol`, or `ink_breaks` (the ink gap rule) when either char has no advance span."""
    p_a0, p_a1, c_a0, c_a1 = prev[8], prev[9], ch[8], ch[9]
    if pitch_tol is None or p_a1 <= p_a0 or c_a1 <= c_a0:
        return ink_breaks
    return (p_a0 - c_a1 if step_sign < 0 else c_a0 - p_a1) > pitch_tol


def _flush_word(
    words: list[dict[str, Any]], cur_chars: list[str], wx0: float, wy0: float, wx1: float, wy1: float
) -> None:
    word_text = "".join(cur_chars).strip()
    if word_text:
        rx0 = round(max(0.0, min(1.0, wx0)), 5)
        ry0 = round(max(0.0, min(1.0, wy0)), 5)
        rx1 = round(max(0.0, min(1.0, wx1)), 5)
        ry1 = round(max(0.0, min(1.0, wy1)), 5)
        if rx0 < rx1 and ry0 < ry1:
            words.append({"text": word_text, "x0": rx0, "y0": ry0, "x1": rx1, "y1": ry1})
    cur_chars.clear()


def _group_raw_chars_to_words(
    page_text_str: str,
    raw_chars: Sequence[_RawChar],
    page_w: float,
    page_h: float,
    *,
    pitch_tols: Sequence[float | None] | None = None,
) -> list[dict[str, Any]]:
    """Group lightweight `_RawChar` tuples into normalized word boxes (`pitch_tols` defaults to `_line_pitch_tols`)."""
    if not raw_chars:
        return []
    if pitch_tols is None:
        pitch_tols = _line_pitch_tols(page_text_str, raw_chars)
    pw = page_w if page_w > 0.0 else 612.0
    ph = page_h if page_h > 0.0 else 792.0
    words: list[dict[str, Any]] = []
    cur_chars: list[str] = []
    wx0 = wy0 = 1.0
    wx1 = wy1 = 0.0
    prev_char: _RawChar | None = None
    prev_is_nsm = False
    prev_axes: Rect | None = None
    word_sign = 0
    bidirectional = unicodedata.bidirectional

    for idx, raw_ch in enumerate(raw_chars):
        char, x0, y0, x1, y1, ch_dir = raw_ch[1], raw_ch[2], raw_ch[3], raw_ch[4], raw_ch[5], raw_ch[7]
        ch_axes: Rect = (x0 * pw, x1 * pw, y0 * ph, y1 * ph) if ch_dir == 0 else _char_axes_pt(x0, y0, x1, y1, ch_dir, pw, ph)
        bidi = bidirectional(char)
        ch_sign = -1 if bidi in ("R", "AL") else (1 if bidi == "L" else 0)
        ch_is_nsm = bidi == "NSM"
        if cur_chars and prev_char is not None and prev_axes is not None:
            should_split, next_sign = _step_breaks_word(
                page_text_str,
                prev_char,
                raw_ch,
                prev_axes,
                ch_axes,
                is_nsm=prev_is_nsm or ch_is_nsm,
                word_sign=word_sign,
                ch_sign=ch_sign,
                pitch_tol=pitch_tols[idx],
            )
            if should_split:
                _flush_word(words, cur_chars, wx0, wy0, wx1, wy1)
                word_sign = 0
            else:
                word_sign = next_sign
        if not cur_chars:
            wx0, wy0, wx1, wy1 = x0, y0, x1, y1
            word_sign = ch_sign
        else:
            wx0, wy0 = min(wx0, x0), min(wy0, y0)
            wx1, wy1 = max(wx1, x1), max(wy1, y1)
            if word_sign == 0 and ch_sign != 0:
                word_sign = ch_sign
        cur_chars.append(char)
        prev_char = raw_ch
        prev_is_nsm = ch_is_nsm
        prev_axes = ch_axes
    if cur_chars:
        _flush_word(words, cur_chars, wx0, wy0, wx1, wy1)
    return words


def _page_chars_to_raw(
    chars: Sequence[PageChar],
    directions: Sequence[int] | None,
    spans: Sequence[_Span] | None,
) -> list[_RawChar]:
    return [
        (
            ch.offset, ch.char, ch.box.x0, ch.box.y0, ch.box.x1, ch.box.y1, ch.size,
            directions[idx] if directions is not None else 0,
            *(spans[idx] if spans is not None else _NO_SPAN),
        )
        for idx, ch in enumerate(chars)
    ]


def group_chars_to_words(
    page_text_str: str,
    chars: Sequence[PageChar],
    page_w: float,
    page_h: float,
    *,
    directions: Sequence[int] | None = None,
    spans: Sequence[_Span] | None = None,
) -> list[dict[str, Any]]:
    """Group non-whitespace `PageChar`s into normalized top-left `[0, 1]` word boxes matching `LINES_COLUMN_TYPE`.

    Works in display points along each character's reading axis (0/90/180/270) for both LTR and RTL scripts: splits
    on whitespace in `page_text_str`, reading-direction or strong-bidi changes, box-drawing/text boundaries, cross-axis
    line breaks, inline backsteps, and unspaced gaps wider than the line's letter spacing (`_line_pitch_tols`, from the
    advance `spans`; chars without one fall back to ink gaps over `max(_CHAR_WORD_GAP_MIN_PT, font_pt *
    _CHAR_WORD_GAP_RATIO)`), which catches unspaced adjacent table columns.
    """
    if not chars:
        return []
    return _group_raw_chars_to_words(page_text_str, _page_chars_to_raw(chars, directions, spans), page_w, page_h)


_PageLayout = tuple[str, tuple[PageChar, ...], tuple[int, ...] | None, tuple[_Span, ...] | None, float, float]


def _cached_page_chars_and_layout(resolved: str, number: int) -> _PageLayout:
    """Return `(text, chars, dirs, spans, page_w, page_h)` reusing `BYTE_FACTS` without duplicating `PageChar` entries."""
    fresh: list[_PageLayout] = []

    def _compute_layout() -> tuple[tuple[int, ...], tuple[_Span, ...]] | None:
        with PDFIUM_LOCK:
            doc = open_pdf(resolved)
            if not 1 <= number <= len(doc):
                return None
            with closing(doc[number - 1]) as pdf_page, closing(pdf_page.get_textpage()) as textpage:
                raw_text, text = pdfium_text(textpage)
                chars, dirs, spans, page_w, page_h = _extract_open_page_chars(
                    pdf_page, textpage, number, raw_text, text
                )
        blob_fact(resolved, number, "text", lambda: text)
        blob_fact(resolved, number, "size", lambda: (page_w, page_h))
        cached_chars = blob_fact(resolved, number, "chars", lambda: chars)
        ok = len(dirs) == len(cached_chars)
        fresh.append((text, cached_chars, dirs if ok else None, spans if ok else None, page_w, page_h))
        return dirs, spans

    layout = blob_fact(resolved, number, "char_layout", _compute_layout)
    if layout is None:
        return "", (), (), (), 0.0, 0.0
    dirs, spans = layout
    if fresh:
        return fresh[0]
    text = page_text(resolved, number)
    page_w, page_h = page_size(resolved, number)
    chars = blob_fact(resolved, number, "chars", lambda: pdf_page_chars(resolved, number))
    ok = len(dirs) == len(chars)
    return text, chars, dirs if ok else None, spans if ok else None, float(page_w), float(page_h)


def extract_page_embedded_words(
    path: str,
    number: int,
) -> tuple[list[dict[str, Any]], float, float]:
    """Return `(words, page_w, page_h)` for one native PDF page using the unified char-to-word grouper."""
    resolved = ensure(path)
    text, chars, dirs, spans, page_w, page_h = _cached_page_chars_and_layout(resolved, number)
    words = group_chars_to_words(text, chars, page_w, page_h, directions=dirs, spans=spans) if chars else []
    return words, page_w, page_h
