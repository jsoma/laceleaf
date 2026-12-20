"""Fallback highlight boxes for ScanSnap-style zero/sub-pixel-height invisible OCR text layers."""
from __future__ import annotations

import ctypes
from contextlib import closing
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest
from conftest import make_pdf, pdf_bytes

import laceleaf
from laceleaf.units import _range_boxes
from laceleaf_tools.pdfs._pdf import pdf_text_matches


def _type3_thin_pdf(path: Path, stream: bytes, *, glyph_h: float = 0.001, glyph_w: float = 0.6, rotate: int = 0) -> Path:
    """Minimal Type3 PDF whose glyphs have valid horizontal advance but sub-pixel vertical height (like ScanSnap p1)."""
    charproc = f"{glyph_w} 0 0 0 {glyph_w} {glyph_h} d1".encode()
    chars = list(range(32, 127))
    diffs = " ".join(f"{code} /G" for code in chars)
    widths = " ".join(f"{0.3 if code == 32 else glyph_w:.4f}" for code in chars)
    extra = f" /Rotate {rotate}" if rotate else ""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]{extra}"
            f" /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ).encode(),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        (
            b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] "
            b"/CharProcs << /G 6 0 R >> /Encoding << /Type /Encoding /Differences ["
            + diffs.encode()
            + b"] >> /FirstChar 32 /LastChar 126 /Widths ["
            + widths.encode()
            + b"] >>"
        ),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(charproc), charproc),
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
    return path


def _cite_phrase(b: laceleaf.Bucket, pdf: Path, phrase: str) -> laceleaf.Citation:
    name = pdf.stem.replace("-", "_")
    b.add_files(name, [pdf])

    @laceleaf.tool(columns={"hit": str})
    def find(page: laceleaf.Page) -> dict[str, object]:
        return {"hit": phrase, "cite": page.cite(phrase)}

    assert b.run(find, over=b.pages(name), into=f"{name}_hits", strict=True).summary.with_results == 1
    ref = b.sql(f"SELECT cite FROM {name}_hits").fetchone()[0]
    return b.read(ref)


def _assert_valid_box(box: laceleaf.Box, *, page: int = 1) -> None:
    assert box.page == page
    assert 0.0 <= box.x0 < box.x1 <= 1.0
    assert 0.0 <= box.y0 < box.y1 <= 1.0


def test_collapsed_zero_rect_single_line_fallback(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Squashed vertical text matrix where PDFium get_rect() collapses to (0,0,0,0) (ScanSnap p2/p3 pattern)."""
    pdf = tmp_path / "collapsed_single.pdf"
    stream = b"BT 3 Tr /F1 12 Tf 1 0 0 0.001 72 700 Tm (Board of Trustees) Tj ET"
    pdf.write_bytes(pdf_bytes([stream]))

    # Confirm the fixture actually triggers PDFium's collapsed zero rect.
    with closing(pdfium.PdfDocument(str(pdf))) as doc, closing(doc[0]) as page, closing(page.get_textpage()) as tp:
        assert tp.count_rects(0, tp.count_chars()) == 1
        assert tp.get_rect(0) == (0.0, 0.0, 0.0, 0.0)

    ev = _cite_phrase(b, pdf, "Board of Trustees")
    (box,) = ev.highlights()
    _assert_valid_box(box)
    assert (box.width, box.height) == (612.0, 792.0)
    # Horizontal start near x=72 pt; vertical box covers upward from baseline y=700 pt (~12 pt tall).
    assert box.x0 == pytest.approx(72 / 612, abs=0.01)
    assert box.x1 > box.x0 + 0.10
    baseline_y = (792.0 - 700.0) / 792.0
    assert box.y0 < baseline_y <= box.y1 + 0.005
    assert (box.y1 - box.y0) * 792.0 == pytest.approx(12.0, abs=3.0)

    matches = pdf_text_matches(str(pdf), 1, "Board of Trustees")
    assert len(matches) == 1
    assert matches[0] == (box,)


def test_subpixel_height_rect_single_line_fallback(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Type3 invisible text whose get_rect() has 0.012 pt height (dy0 == dy1 at 10x scale, ScanSnap p1 pattern)."""
    pdf = _type3_thin_pdf(
        tmp_path / "subpixel_single.pdf",
        b"BT 3 Tr /F1 1 Tf 12 0 0 12 148 540 Tm (POLICIES AND BYLAWS) Tj ET",
        glyph_h=0.001,
    )

    with closing(pdfium.PdfDocument(str(pdf))) as doc, closing(doc[0]) as page, closing(page.get_textpage()) as tp:
        assert tp.count_rects(0, tp.count_chars()) >= 1
        left, bottom, right, top = tp.get_rect(0)
        assert right > left and 0.0 < (top - bottom) < 0.05

    ev = _cite_phrase(b, pdf, "POLICIES AND BYLAWS")
    (box,) = ev.highlights()
    _assert_valid_box(box)
    assert box.x0 == pytest.approx(148 / 612, abs=0.01)
    baseline_y = (792.0 - 540.0) / 792.0
    assert box.y0 < baseline_y <= box.y1 + 0.005
    assert (box.y1 - box.y0) * 792.0 >= 6.0

    matches = pdf_text_matches(str(pdf), 1, "POLICIES AND BYLAWS")
    assert len(matches) == 1 and matches[0] == (box,)


def test_multiline_degenerate_height_produces_per_line_boxes(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """A 2-line quote over degenerate-height invisible text emits 2 distinct line boxes, not 1 union box."""
    pdf = tmp_path / "multiline_deg.pdf"
    stream = (
        b"BT 3 Tr /F1 12 Tf "
        b"1 0 0 0.001 240 540 Tm (Board of Trustees) Tj "
        b"1 0 0 0.001 190 515 Tm (Institutions of Higher Learning) Tj ET"
    )
    pdf.write_bytes(pdf_bytes([stream]))

    ev = _cite_phrase(b, pdf, "Trustees\nInstitutions")
    boxes = ev.highlights()
    assert len(boxes) == 2
    for bx in boxes:
        _assert_valid_box(bx)
    upper, lower = sorted(boxes, key=lambda bx: bx.y0)
    assert upper.y1 <= lower.y0 + 1e-6
    # "Trustees" sits further right on line 1 than "Institutions" at x=190 on line 2.
    assert upper.x0 > lower.x0
    assert lower.x0 == pytest.approx(190 / 612, abs=0.01)

    matches = pdf_text_matches(str(pdf), 1, "Trustees\nInstitutions")
    assert len(matches) == 1 and len(matches[0]) == 2


def test_mixed_normal_and_degenerate_multiline_span(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Span covering one normal line and one degenerate-height line keeps valid boxes for both lines."""
    pdf = tmp_path / "mixed_lines.pdf"
    stream = (
        b"BT /F1 12 Tf 72 700 Td (Normal heading) Tj ET "
        b"BT 3 Tr /F1 12 Tf 1 0 0 0.001 72 670 Tm (Collapsed body line) Tj ET"
    )
    pdf.write_bytes(pdf_bytes([stream]))

    ev = _cite_phrase(b, pdf, "heading\nCollapsed")
    boxes = ev.highlights()
    assert len(boxes) == 2
    upper, lower = sorted(boxes, key=lambda bx: bx.y0)
    _assert_valid_box(upper)
    _assert_valid_box(lower)
    assert upper.y1 <= lower.y0 + 1e-6


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_rotated_page_degenerate_height_aligns_with_display_coords(
    b: laceleaf.Bucket, tmp_path: Path, rotate: int
) -> None:
    """Degenerate-height invisible text on rotated pages maps through FPDF_PageToDevice like normal text."""
    normal_pdf = tmp_path / f"rot_normal_{rotate}.pdf"
    deg_pdf = tmp_path / f"rot_deg_{rotate}.pdf"
    normal_pdf.write_bytes(pdf_bytes([b"BT /F1 12 Tf 1 0 0 1 72 700 Tm (Rotated quote) Tj ET"], rotate=rotate))
    deg_pdf.write_bytes(pdf_bytes([b"BT 3 Tr /F1 12 Tf 1 0 0 0.001 72 700 Tm (Rotated quote) Tj ET"], rotate=rotate))

    normal_ev = _cite_phrase(b, normal_pdf, "Rotated quote")
    deg_ev = _cite_phrase(b, deg_pdf, "Rotated quote")
    (nbox,) = normal_ev.highlights()
    (dbox,) = deg_ev.highlights()
    _assert_valid_box(dbox)
    assert (dbox.width, dbox.height) == (nbox.width, nbox.height)
    # Expanded box should sit directly on the same display region as the 12pt normal text at (72, 700).
    assert dbox.x0 == pytest.approx(nbox.x0, abs=0.015)
    assert dbox.x1 == pytest.approx(nbox.x1, abs=0.015)
    assert dbox.y0 == pytest.approx(nbox.y0, abs=0.015)
    assert dbox.y1 == pytest.approx(nbox.y1, abs=0.015)

    matches = pdf_text_matches(str(deg_pdf), 1, "Rotated quote")
    assert len(matches) == 1 and matches[0] == (dbox,)


def test_normal_pdf_highlights_unchanged(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Normal PDFs keep the exact textpage.get_rect() fast path without coordinate drift."""
    pdf = make_pdf(tmp_path / "normal.pdf", ["Opposed: Rivera, Saka"])
    ev = _cite_phrase(b, pdf, "Rivera")
    (box,) = ev.highlights()

    with closing(pdfium.PdfDocument(str(pdf))) as doc, closing(doc[0]) as page, closing(page.get_textpage()) as tp:
        page_w, page_h = page.get_size()
        dev_w, dev_h = round(page_w * 10), round(page_h * 10)
        idx = tp.get_text_range(0, tp.count_chars()).index("Rivera")
        assert tp.count_rects(idx, len("Rivera")) == 1
        left, bottom, right, top = tp.get_rect(0)
        dx0, dy0, dx1, dy1 = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        pdfium_c.FPDF_PageToDevice(page.raw, 0, 0, dev_w, dev_h, 0, left, top, ctypes.byref(dx0), ctypes.byref(dy0))
        pdfium_c.FPDF_PageToDevice(page.raw, 0, 0, dev_w, dev_h, 0, right, bottom, ctypes.byref(dx1), ctypes.byref(dy1))
        expected = laceleaf.Box(
            min(dx0.value, dx1.value) / dev_w,
            min(dy0.value, dy1.value) / dev_h,
            max(dx0.value, dx1.value) / dev_w,
            max(dy0.value, dy1.value) / dev_h,
            page=1,
            width=float(page_w),
            height=float(page_h),
        )
    assert box == expected


def test_empty_or_zero_width_chars_return_no_boxes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whitespace-only and truly geometry-less (left == right) characters never fabricate a box at (0, 0)."""
    deg_pdf = tmp_path / "spaces_only.pdf"
    deg_pdf.write_bytes(pdf_bytes([b"BT 3 Tr /F1 12 Tf 1 0 0 0.001 72 700 Tm (A   B) Tj ET"]))

    # 1. Whitespace-only range on a degenerate PDF returns ().
    with closing(pdfium.PdfDocument(str(deg_pdf))) as doc, closing(doc[0]) as page, closing(page.get_textpage()) as tp:
        txt = tp.get_text_range(0, tp.count_chars())
        sp_idx = txt.index(" ")
        assert _range_boxes(page, tp, sp_idx, 1, 1) == ()

    # 2. Non-whitespace chars whose char/loose boxes are all (0, 0, 0, 0) return () instead of fabricating at (0, 0).
    def _zero_char_box(_tp: object, _idx: int, left: object, right: object, bottom: object, top: object) -> int:
        return 1

    def _zero_loose_box(_tp: object, _idx: int, rect: object) -> int:
        return 1

    monkeypatch.setattr(pdfium_c, "FPDFText_GetCharBox", _zero_char_box)
    monkeypatch.setattr(pdfium_c, "FPDFText_GetLooseCharBox", _zero_loose_box)
    with closing(pdfium.PdfDocument(str(deg_pdf))) as doc, closing(doc[0]) as page, closing(page.get_textpage()) as tp:
        assert _range_boxes(page, tp, 0, tp.count_chars(), 1) == ()
    assert pdf_text_matches(str(deg_pdf), 1, "A") == [()]
