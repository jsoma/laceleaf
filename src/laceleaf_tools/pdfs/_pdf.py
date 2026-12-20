"""PDFium helpers used only by the OCR tool: the single-open page inspection, embedded image regions, text stripping,
embedded-text line/word boxes, and phrase search for `page_boxes`."""
from __future__ import annotations

import ctypes
import math
from contextlib import closing
from dataclasses import dataclass
from typing import Any

import pypdfium2.raw as pdfium_c
from PIL import Image

from laceleaf.media.blobs import (
    PDFIUM_LOCK,
    OcrGateDecision,
    ensure,
    forget_pdf,
    open_pdf,
    pdf_object_bounds,
    pdfium_text,
    pdfium_text_units,
)
from laceleaf.media.byte_facts import blob_fact
from laceleaf.pdfs.ops import _pdf_page_bbox, _pdf_page_ocr_gate_open
from laceleaf.pdfs.words import (
    Rect,
    _advance_span,
    _cached_page_chars_and_layout,
    _char_angle_dir,
    _group_raw_chars_to_words,
    _line_pitch_tols,
    _page_chars_to_raw,
    _page_device_affine,
    _RawChar,
)
from laceleaf.units import Box, _range_boxes, find_quote_spans
from laceleaf.units.pdf_geometry import (
    _char_rect_and_height,
)
from laceleaf.units.region_geometry import CHAR_CONTAINMENT_EPS, box_fully_inside

_EMBEDDED_IMAGE_MIN_AREA_FRACTION = 0.015
_EMBEDDED_IMAGE_MIN_DIM_PT = 36.0
_MAX_FORM_DEPTH = 15


def _render(pdf_page: Any, dpi: int) -> Image.Image:
    """Render an open PDFium page to a detached PIL image (call under `PDFIUM_LOCK`)."""
    with closing(pdf_page.render(scale=dpi / 72.0)) as bitmap:
        image: Image.Image = bitmap.to_pil().copy()
    return image


def _strip_text_objects(container: Any, *, is_form: bool, depth: int = 0) -> bool:
    """Remove all PDF text objects from a page or form object in memory (call under `PDFIUM_LOCK`)."""
    removed = False
    count = int(
        pdfium_c.FPDFFormObj_CountObjects(container)
        if is_form
        else pdfium_c.FPDFPage_CountObjects(container)
    )
    can_remove_form = hasattr(pdfium_c, "FPDFFormObj_RemoveObject")
    for idx in range(count - 1, -1, -1):
        raw_obj = (
            pdfium_c.FPDFFormObj_GetObject(container, idx)
            if is_form
            else pdfium_c.FPDFPage_GetObject(container, idx)
        )
        if not raw_obj:
            continue
        obj_type = int(pdfium_c.FPDFPageObj_GetType(raw_obj))
        if obj_type == pdfium_c.FPDF_PAGEOBJ_TEXT:
            ok = (
                bool(pdfium_c.FPDFFormObj_RemoveObject(container, raw_obj))
                if is_form
                else bool(pdfium_c.FPDFPage_RemoveObject(container, raw_obj))
            )
            if ok:
                pdfium_c.FPDFPageObj_Destroy(raw_obj)
                removed = True
        elif (
            obj_type == pdfium_c.FPDF_PAGEOBJ_FORM
            and can_remove_form
            and depth < _MAX_FORM_DEPTH
            and _strip_text_objects(raw_obj, is_form=True, depth=depth + 1)
        ):
            removed = True
    return removed


def _render_images_only(pdf_page: Any, dpi: int) -> Image.Image:
    """Render an open page with its text objects stripped in memory (call under `PDFIUM_LOCK`)."""
    raw_page = getattr(pdf_page, "raw", None)
    if raw_page is not None and _strip_text_objects(raw_page, is_form=False):
        pdfium_c.FPDFPage_GenerateContent(raw_page)
    return _render(pdf_page, dpi)


def _image_regions(page: Any) -> list[Rect]:
    """Qualifying raster image regions `(x0, y0, x1, y1)` of an open page, normalized to the rendered page.

    Drops images under 1.5% of the visible page area or under 36 pt on a side, drops boxes inside a larger kept
    region, and orders the rest top-to-bottom then left-to-right (call under `PDFIUM_LOCK`).
    """
    raw_page = getattr(page, "raw", None)
    if raw_page is None:
        return []
    px0, py0, px1, py1 = _pdf_page_bbox(page, raw_page)
    page_w, page_h = page.get_size()
    if page_w <= 0.0 or page_h <= 0.0 or px1 <= px0 or py1 <= py0:
        return []
    image_bounds = list(pdf_object_bounds(raw_page, pdfium_c.FPDF_PAGEOBJ_IMAGE))
    if not image_bounds:
        return []
    dev_w, dev_h = max(1, round(page_w * 10)), max(1, round(page_h * 10))
    candidates: list[Rect] = []
    for b0, b1, b2, b3 in image_bounds:
        left = max(px0, min(px1, b0))
        bottom = max(py0, min(py1, b1))
        right = max(px0, min(px1, b2))
        top = max(py0, min(py1, b3))
        if right <= left or top <= bottom:
            continue
        dx0, dy0 = ctypes.c_int(), ctypes.c_int()
        dx1, dy1 = ctypes.c_int(), ctypes.c_int()
        pdfium_c.FPDF_PageToDevice(raw_page, 0, 0, dev_w, dev_h, 0, left, top, ctypes.byref(dx0), ctypes.byref(dy0))
        pdfium_c.FPDF_PageToDevice(raw_page, 0, 0, dev_w, dev_h, 0, right, bottom, ctypes.byref(dx1), ctypes.byref(dy1))
        nx0 = max(0.0, min(1.0, min(dx0.value, dx1.value) / dev_w))
        nx1 = max(0.0, min(1.0, max(dx0.value, dx1.value) / dev_w))
        ny0 = max(0.0, min(1.0, min(dy0.value, dy1.value) / dev_h))
        ny1 = max(0.0, min(1.0, max(dy0.value, dy1.value) / dev_h))
        if nx1 <= nx0 or ny1 <= ny0:
            continue
        area_frac = (nx1 - nx0) * (ny1 - ny0)
        if area_frac < _EMBEDDED_IMAGE_MIN_AREA_FRACTION or min((nx1 - nx0) * page_w, (ny1 - ny0) * page_h) < _EMBEDDED_IMAGE_MIN_DIM_PT:
            continue
        candidates.append((nx0, ny0, nx1, ny1))
    candidates.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
    kept: list[Rect] = []
    eps = 1e-4
    for region in candidates:
        if any(
            outer[0] <= region[0] + eps
            and outer[1] <= region[1] + eps
            and outer[2] >= region[2] - eps
            and outer[3] >= region[3] - eps
            for outer in kept
        ):
            continue
        kept.append(region)
    kept.sort(key=lambda r: (round(r[1], 3), round(r[0], 3)))
    return kept


def _embedded_text_line_boxes(
    pdf_page: Any,
    textpage: Any,
    page_number: int,
    raw: str,
    text: str,
) -> list[Rect | None]:
    """The union box of each `\\n`-separated line of the page text, or None for a blank or unplaceable line."""
    parts = text.split("\n")
    line_boxes: list[Rect | None] = [None] * len(parts)
    units = pdfium_text_units(raw)
    pos = 0
    for idx, line in enumerate(parts):
        end = pos + len(line)
        if line.strip():
            first = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, units[pos])
            last = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, units[end] - 1)
            if first >= 0 and last >= first:
                boxes = _range_boxes(pdf_page, textpage, first, last - first + 1, page_number)
                if boxes:
                    line_boxes[idx] = (
                        min(b.x0 for b in boxes),
                        min(b.y0 for b in boxes),
                        max(b.x1 for b in boxes),
                        max(b.y1 for b in boxes),
                    )
        pos = end + 1
    return line_boxes


def _rect_to_norm_pdfium(
    raw_page: Any,
    left: float,
    bottom: float,
    right: float,
    top: float,
    dev_w: int,
    dev_h: int,
) -> Rect | None:
    dx0, dy0 = ctypes.c_int(), ctypes.c_int()
    dx1, dy1 = ctypes.c_int(), ctypes.c_int()
    pdfium_c.FPDF_PageToDevice(raw_page, 0, 0, dev_w, dev_h, 0, left, top, ctypes.byref(dx0), ctypes.byref(dy0))
    pdfium_c.FPDF_PageToDevice(raw_page, 0, 0, dev_w, dev_h, 0, right, bottom, ctypes.byref(dx1), ctypes.byref(dy1))
    ix0, ix1 = dx0.value, dx1.value
    iy0, iy1 = dy0.value, dy1.value
    if ix0 > ix1:
        ix0, ix1 = ix1, ix0
    if iy0 > iy1:
        iy0, iy1 = iy1, iy0
    x0 = 0.0 if ix0 <= 0 else (1.0 if ix0 >= dev_w else ix0 / dev_w)
    x1 = 0.0 if ix1 <= 0 else (1.0 if ix1 >= dev_w else ix1 / dev_w)
    y0 = 0.0 if iy0 <= 0 else (1.0 if iy0 >= dev_h else iy0 / dev_h)
    y1 = 0.0 if iy1 <= 0 else (1.0 if iy1 >= dev_h else iy1 / dev_h)
    return (x0, y0, x1, y1) if (x0 < x1 and y0 < y1) else None


def _fallback_char_norm(
    raw_page: Any,
    textpage: Any,
    ci: int,
    rect: Rect,
    dev_size: tuple[int, int],
) -> Rect | None:
    """Exact PDFium rect projection plus degenerate-glyph height fallback for rare/hairline chars."""
    dev_w, dev_h = dev_size
    left, bottom, right, top = rect
    norm = _rect_to_norm_pdfium(raw_page, left, bottom, right, top, dev_w, dev_h)
    if norm is None and (geom := _char_rect_and_height(textpage, ci)) is not None:
        gl, gb, gr, _gt, gh = geom
        norm = _rect_to_norm_pdfium(raw_page, gl, gb, gr, gb + gh, dev_w, dev_h)
    return norm


def _extract_open_page_raw_chars(  # noqa: C901, PLR0912, PLR0915 - one hot per-char loop, kept inline for speed
    pdf_page: Any,
    textpage: Any,
    raw: str,
    text: str,
    *,
    page_dims: tuple[float, float] | None = None,
) -> tuple[list[_RawChar], float, float]:
    """Extract lightweight `_RawChar` tuples from an open PDFium page (call under `PDFIUM_LOCK`)."""
    page_w, page_h = pdf_page.get_size() if page_dims is None else page_dims
    pw, ph = float(page_w), float(page_h)
    if pw <= 0.0 or ph <= 0.0 or not text:
        return [], pw, ph
    page_rot = int(pdf_page.get_rotation())
    dev_w, dev_h = max(1, round(pw * 10)), max(1, round(ph * 10))
    affine = _page_device_affine(pdf_page, dev_w, dev_h)
    ax, bx, tx, ay, by, ty = affine if affine is not None else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    units = pdfium_text_units(raw)

    raw_page, tp_raw = pdf_page.raw, textpage.raw
    cl, cr, cb, ct = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    cl_ref, cr_ref, cb_ref, ct_ref = ctypes.byref(cl), ctypes.byref(cr), ctypes.byref(cb), ctypes.byref(ct)
    mat = pdfium_c.FS_MATRIX()
    mat_ref = ctypes.byref(mat)
    loose = pdfium_c.FS_RECTF()
    loose_ref = ctypes.byref(loose)
    get_loose_box = pdfium_c.FPDFText_GetLooseCharBox
    scale, dims = (pw / dev_w, ph / dev_h), (pw, ph)
    sx = scale[0]

    get_char_index, is_generated = pdfium_c.FPDFText_GetCharIndexFromTextIndex, pdfium_c.FPDFText_IsGenerated
    get_char_box, get_font_size = pdfium_c.FPDFText_GetCharBox, pdfium_c.FPDFText_GetFontSize
    get_matrix = pdfium_c.FPDFText_GetMatrix
    floor, hypot, isfinite = math.floor, math.hypot, math.isfinite
    base_dir = (round(page_rot / 90.0) * 90) % 360

    out: list[_RawChar] = []
    for offset, char in enumerate(text):
        if char.isspace():
            continue
        ci = get_char_index(tp_raw, units[offset])
        if ci < 0 or is_generated(tp_raw, ci) == 1:
            continue
        if get_char_box(tp_raw, ci, cl_ref, cr_ref, cb_ref, ct_ref):
            left, bottom, right, top = cl.value, cb.value, cr.value, ct.value
        else:
            left, bottom, right, top = textpage.get_charbox(ci)

        norm: Rect | None = None
        if affine is not None:
            dx0, dy0 = floor(ax * left + bx * top + tx + 0.5), floor(ay * left + by * top + ty + 0.5)
            dx1, dy1 = floor(ax * right + bx * bottom + tx + 0.5), floor(ay * right + by * bottom + ty + 0.5)
            if abs(dx1 - dx0) > 1 and abs(dy1 - dy0) > 1:
                ix0, ix1 = (dx0, dx1) if dx0 <= dx1 else (dx1, dx0)
                iy0, iy1 = (dy0, dy1) if dy0 <= dy1 else (dy1, dy0)
                x0, x1 = (
                    0.0 if ix0 <= 0 else (1.0 if ix0 >= dev_w else ix0 / dev_w),
                    0.0 if ix1 <= 0 else (1.0 if ix1 >= dev_w else ix1 / dev_w),
                )
                y0, y1 = (
                    0.0 if iy0 <= 0 else (1.0 if iy0 >= dev_h else iy0 / dev_h),
                    0.0 if iy1 <= 0 else (1.0 if iy1 >= dev_h else iy1 / dev_h),
                )
                if x0 < x1 and y0 < y1:
                    norm = (x0, y0, x1, y1)
        if norm is None:
            norm = _fallback_char_norm(raw_page, textpage, ci, (left, bottom, right, top), (dev_w, dev_h))
        if norm is not None:
            font_size = get_font_size(tp_raw, ci)
            mat_ok = bool(get_matrix(tp_raw, ci, mat_ref))
            if mat_ok:
                font_size *= abs(mat.d) if mat.c == 0.0 else hypot(mat.c, mat.d)
            size = font_size if isfinite(font_size) and font_size > 0.0 else 0.0
            ch_dir = base_dir if (mat_ok and mat.b == 0.0 and mat.a > 0.0) else _char_angle_dir(page_rot, base_dir, tp_raw, ci)
            a0 = a1 = 0.0
            if affine is not None and get_loose_box(tp_raw, ci, loose_ref):
                if ch_dir == 0:  # inline `_advance_span` for the common case; same arithmetic, same floats
                    sa, sb = (ax * loose.left + bx * loose.top + tx) * sx, (ax * loose.right + bx * loose.bottom + tx) * sx
                    a0, a1 = (sa, sb) if sa <= sb else (sb, sa)
                    if not (a0 < a1 and isfinite(a1 - a0)):
                        a0 = a1 = 0.0
                else:
                    a0, a1 = _advance_span(loose, affine, scale, dims, ch_dir)
            out.append((offset, char, norm[0], norm[1], norm[2], norm[3], size, ch_dir, a0, a1))
    return out, pw, ph


def extract_region_embedded_words(
    path: str,
    number: int,
    region_box: Box,
) -> list[dict[str, Any]]:
    """Extract normalized embedded word boxes clipped to `region_box` using the same 4-direction grouping rules.

    Letter spacing is measured on the page's whole text lines, so a word clipped by the region splits where it
    would on the page.
    """
    resolved = ensure(path)
    text, all_chars, all_dirs, all_spans, page_w, page_h = _cached_page_chars_and_layout(resolved, number)
    if not text or not all_chars:
        return []
    raw_all = _page_chars_to_raw(all_chars, all_dirs, all_spans)
    tols_all = _line_pitch_tols(text, raw_all)
    keep = [i for i, ch in enumerate(all_chars) if box_fully_inside(region_box, ch.box, eps=CHAR_CONTAINMENT_EPS)]
    return _group_raw_chars_to_words(
        text, [raw_all[i] for i in keep], page_w, page_h, pitch_tols=[tols_all[i] for i in keep]
    )


@dataclass(frozen=True, slots=True)
class PageOcrPrep:
    """What one PDFium open of a page tells the OCR tool.

    `image` is the page rendered at the OCR dpi when the page needs OCR, or the page with its text stripped when
    it passed the gate and has image `regions` to OCR. `embedded_line_boxes` places each embedded text line when
    there are regions, and `embedded_words` holds normalized word boxes when embedded text passed the gate.
    """

    decision: OcrGateDecision
    regions: list[Rect]
    page_size: tuple[float, float] | None
    image: Image.Image | None
    embedded_line_boxes: list[Rect | None] | None = None
    embedded_words: list[dict[str, Any]] | None = None


def inspect_page_for_ocr(
    path: str,
    number: int,
    *,
    dpi: int,
    min_chars: int = 1,
    force: bool = False,
    include_regions: bool = False,
) -> PageOcrPrep:
    """Open `path` once under `PDFIUM_LOCK` to gate OCR, find image regions, extract raw char geometry, and render what needs OCR."""
    regions: list[Rect] = []
    page_size_val: tuple[float, float] | None = None
    image: Image.Image | None = None
    line_boxes: list[Rect | None] | None = None
    raw_chars: list[_RawChar] | None = None
    with PDFIUM_LOCK:
        doc = open_pdf(path)
        with closing(doc[number - 1]) as pdf_page:
            with closing(pdf_page.get_textpage()) as textpage:
                if force:
                    decision = OcrGateDecision(
                        text=pdfium_text(textpage)[1],
                        needs_ocr=True,
                        reason="forced",
                        char_count=0,
                        unreadable_ratio=0.0,
                        image_coverage=0.0,
                    )
                else:
                    decision, raw_text = _pdf_page_ocr_gate_open(pdf_page, textpage, min_chars=min_chars)
                    if not decision.needs_ocr:
                        if decision.text:
                            raw_chars, page_w, page_h = _extract_open_page_raw_chars(
                                pdf_page, textpage, raw_text, decision.text
                            )
                            page_size_val = (page_w, page_h)
                        if include_regions and decision.image_coverage > 0.0:
                            regions = _image_regions(pdf_page)
                            if regions and decision.text:
                                line_boxes = _embedded_text_line_boxes(pdf_page, textpage, number, raw_text, decision.text)
            if decision.needs_ocr:
                w, h = doc.get_page_size(number - 1)
                page_size_val = (float(w), float(h))
                image = _render(pdf_page, dpi)
            elif regions:
                try:
                    image = _render_images_only(pdf_page, dpi)
                finally:
                    forget_pdf(path)  # the images-only render strips text from the shared document, even if it fails
    embedded_words = (
        _group_raw_chars_to_words(decision.text, raw_chars, page_size_val[0], page_size_val[1])
        if raw_chars is not None and page_size_val is not None
        else None
    )
    return PageOcrPrep(
        decision=decision,
        regions=regions,
        page_size=page_size_val,
        image=image,
        embedded_line_boxes=line_boxes,
        embedded_words=embedded_words,
    )


def inspect_page_for_text(
    path: str,
    number: int,
    *,
    min_chars: int = 1,
) -> tuple[OcrGateDecision, list[dict[str, Any]]]:
    """Open `path` once under `PDFIUM_LOCK` to run the OCR gate and extract embedded word boxes when usable."""
    resolved = ensure(path)
    raw_chars: list[_RawChar] | None = None
    dims: tuple[float, float] | None = None
    with (
        PDFIUM_LOCK,
        closing(open_pdf(resolved)[number - 1]) as pdf_page,
        closing(pdf_page.get_textpage()) as textpage,
    ):
        decision, raw_text = _pdf_page_ocr_gate_open(pdf_page, textpage, min_chars=min_chars)
        pw, ph = pdf_page.get_size()
        dims = (float(pw), float(ph))
        if not decision.needs_ocr and decision.text:
            raw_chars, page_w, page_h = _extract_open_page_raw_chars(
                pdf_page, textpage, raw_text, decision.text, page_dims=dims
            )
            dims = (page_w, page_h)
    words = (
        _group_raw_chars_to_words(decision.text, raw_chars, dims[0], dims[1])
        if raw_chars and dims is not None
        else []
    )
    blob_fact(resolved, number, f"ocr_gate:{min_chars}", lambda: decision)
    blob_fact(resolved, number, "text", lambda: decision.text)
    if dims is not None:
        blob_fact(resolved, number, "size", lambda: dims)
    return decision, words


def pdf_text_matches(path: str, page_number: int, phrase: str, *, match_case: bool = False) -> list[tuple[Box, ...]]:
    """Return one group of visible rectangles per PDFium match, in rendered-page coordinates."""
    with PDFIUM_LOCK:
        doc = open_pdf(path)
        if not 1 <= page_number <= len(doc):
            return []
        with closing(doc[page_number - 1]) as pdf_page, closing(pdf_page.get_textpage()) as textpage:
            with closing(textpage.search(phrase, match_case=match_case)) as searcher:
                hits = []
                while (hit := searcher.get_next()) is not None:
                    hits.append(hit)
            if hits:
                return [_range_boxes(pdf_page, textpage, index, count, page_number) for index, count in hits]
            raw, text = pdfium_text(textpage)
            spans = find_quote_spans(text, phrase, case_sensitive=match_case)
            if not spans:
                return []
            units = pdfium_text_units(raw)
            out: list[tuple[Box, ...]] = []
            for span_start, span_end in spans:
                first = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, units[span_start])
                last = pdfium_c.FPDFText_GetCharIndexFromTextIndex(textpage, units[span_end] - 1)
                if first >= 0 and last >= first:
                    out.append(_range_boxes(pdf_page, textpage, first, last - first + 1, page_number))
            return out
