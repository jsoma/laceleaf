"""Tests for Wave 3 Build 2: OCR gate detecting stamp-only scans and broken fonts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, pdf_bytes

import laceleaf
import laceleaf_tools
from laceleaf.media.blobs import OcrGateDecision, evaluate_ocr_gate_text, pdf_page_ocr_gate


def _build_pdf(objects: list[bytes]) -> bytes:
    out = bytearray(b"%PDF-1.7\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_image_and_text_pdf(
    path: Path,
    *,
    image_rects: list[tuple[float, float, float, float]],
    lines: list[str],
    width: int = 612,
    height: int = 792,
    cropbox: tuple[int, int, int, int] | None = None,
    rotate: int = 0,
) -> Path:
    """Write a real PDF with raster Image XObjects at `image_rects` (x, y, w, h) plus Helvetica text lines."""
    stream_parts: list[bytes] = []
    for x, y, w, h in image_rects:
        stream_parts.append(f"q {w:g} 0 0 {h:g} {x:g} {y:g} cm /Im1 Do Q".encode())
    if lines:
        ops = ["BT /F1 12 Tf 16 TL 48 740 Td"]
        for idx, line in enumerate(lines):
            if idx:
                ops.append("T*")
            ops.append(f"({_escape_pdf_text(line)}) Tj")
        ops.append("ET")
        stream_parts.append(" ".join(ops).encode("latin-1"))
    page_stream = b"\n".join(stream_parts)
    img_data = b"\x20\x40\x60" * 4  # 2x2 RGB raster
    extra = (
        (f" /CropBox [{' '.join(map(str, cropbox))}]" if cropbox is not None else "")
        + (f" /Rotate {rotate}" if rotate else "")
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}]{extra}"
            f" /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> /Contents 4 0 R >>"
        ).encode(),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(page_stream), page_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB"
            b" /BitsPerComponent 8 /Length %d >>\nstream\n%s\nendstream" % (len(img_data), img_data)
        ),
    ]
    path.write_bytes(_build_pdf(objects))
    return path


def _make_form_wrapped_scan_pdf(path: Path, *, stamp: str) -> Path:
    """Write a real PDF whose full-page scan image lives inside a scaled Form XObject, with a text stamp on top."""
    img_data = b"\x10\x20\x30" * 4
    form_stream = b"q 1 0 0 1 0 0 cm /Im1 Do Q"
    page_stream = (
        b"q 550 0 0 720 31 36 cm /Fm1 Do Q\n"
        + f"BT /F1 10 Tf 40 20 Td ({_escape_pdf_text(stamp)}) Tj ET".encode("latin-1")
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
            b" /Resources << /Font << /F1 5 0 R >> /XObject << /Fm1 6 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(page_stream), page_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /Im1 7 0 R >> >>"
            b" /Length %d >>\nstream\n%s\nendstream" % (len(form_stream), form_stream)
        ),
        (
            b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB"
            b" /BitsPerComponent 8 /Length %d >>\nstream\n%s\nendstream" % (len(img_data), img_data)
        ),
    ]
    path.write_bytes(_build_pdf(objects))
    return path


def _make_unicode_cmap_pdf(path: Path, lines: list[str], *, raw_hex_map: dict[str, str] | None = None) -> Path:
    """Write a one-page PDF with an Identity-H ToUnicode CMap supporting arbitrary Unicode and malformed targets."""
    chars = sorted({ch for line in lines for ch in line})
    gid = {ch: i + 1 for i, ch in enumerate(chars)}
    pairs_list: list[str] = []
    for ch in chars:
        if raw_hex_map is not None and ch in raw_hex_map:
            target_hex = raw_hex_map[ch]
        else:
            target_hex = ch.encode("utf-16-be").hex().upper()
        pairs_list.append(f"<{gid[ch]:04X}> <{target_hex}>")
    pairs = " ".join(pairs_list)
    cmap = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T def /CMapType 2 def "
        f"1 begincodespacerange <0000> <FFFF> endcodespacerange {len(chars)} beginbfchar {pairs} endbfchar "
        "endcmap CMapName currentdict /CMap defineresource pop end end"
    ).encode()
    ops = ["BT /F1 12 Tf 14 TL 72 720 Td"]
    for idx, line in enumerate(lines):
        if idx:
            ops.append("T*")
        ops.append("<" + "".join(f"{gid[ch]:04X}" for ch in line) + "> Tj")
    stream = " ".join([*ops, "ET"]).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        (
            b"<< /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding /Identity-H"
            b" /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
        ),
        (
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica"
            b" /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 600 >>"
        ),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap),
    ]
    path.write_bytes(_build_pdf(objects))
    return path


def test_stamp_only_scanned_pdf_triggers_ocr(b: laceleaf.Bucket, tmp_path: Path) -> None:
    # Full-page raster scan (~78% area) plus a 35-char Bates stamp must trigger OCR, never skip as embedded.
    pdf = _make_image_and_text_pdf(
        tmp_path / "bates_scan.pdf",
        image_rects=[(36, 46, 540, 700)],
        lines=["CONFIDENTIAL EXHIBIT A - BATES 0042"],
    )
    decision = pdf_page_ocr_gate(str(pdf), 1)
    assert isinstance(decision, OcrGateDecision)
    assert decision.needs_ocr is True
    assert decision.reason == "image_dominated"
    assert decision.image_coverage == pytest.approx((540 * 700) / (612 * 792), abs=0.01)
    assert "BATES 0042" in decision.text

    calls: list[int] = []

    def fake_ocr(_image: Any) -> list[dict[str, Any]]:
        calls.append(1)
        return [
            {"text": "SCANNED CONTRACT BODY", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25},
            {"text": "TOTAL PAYMENT $420,000", "x0": 0.1, "y0": 0.3, "x1": 0.7, "y1": 0.35},
        ]

    laceleaf_tools.register_ocr_engine("test_w3_stamp_ocr", fake_ocr, version="1")
    try:
        b.add_files("foia", [pdf])
        b.pages("foia").run(laceleaf_tools.ocr_pages(engine="test_w3_stamp_ocr"), into="page_text", strict=True)
        row = b.sql("SELECT text, method, lines FROM page_text").fetchone()
        assert row is not None
        text, method, lines = row
        assert calls == [1]
        assert method == "ocr:test_w3_stamp_ocr"
        assert "SCANNED CONTRACT BODY" in text
        assert len(lines) == 2
    finally:
        laceleaf_tools.unregister_ocr_engine("test_w3_stamp_ocr")


def test_tiled_form_and_rotated_cropped_stamp_scans_trigger_ocr(tmp_path: Path) -> None:
    # 1. Tiled scan (4 horizontal strips of 20% each = 80% union) + Bates stamp.
    tiled = _make_image_and_text_pdf(
        tmp_path / "tiled_scan.pdf",
        image_rects=[
            (30, 40, 550, 176),
            (30, 216, 550, 176),
            (30, 392, 550, 176),
            (30, 568, 550, 176),
        ],
        lines=["FOIA-2026-0091"],
    )
    d_tiled = pdf_page_ocr_gate(str(tiled), 1)
    assert d_tiled.needs_ocr is True
    assert d_tiled.reason == "image_dominated"
    assert d_tiled.image_coverage >= 0.75

    # 2. Form XObject-wrapped scan (common Acrobat/stamping output) + Bates stamp.
    form_scan = _make_form_wrapped_scan_pdf(tmp_path / "form_scan.pdf", stamp="EXHIBIT B - BATES 0019")
    d_form = pdf_page_ocr_gate(str(form_scan), 1)
    assert d_form.needs_ocr is True
    assert d_form.reason == "image_dominated"
    assert d_form.image_coverage == pytest.approx((550 * 720) / (612 * 792), abs=0.01)

    # 3. Rotated and cropped full-page scan + short stamp: coverage clipped to visible CropBox.
    cropped_rot = _make_image_and_text_pdf(
        tmp_path / "rot_crop_scan.pdf",
        image_rects=[(0, 0, 612, 792)],
        lines=["STAMP 7"],
        cropbox=(50, 100, 550, 760),
        rotate=90,
    )
    d_crop = pdf_page_ocr_gate(str(cropped_rot), 1)
    assert d_crop.needs_ocr is True
    assert d_crop.reason == "image_dominated"
    assert d_crop.image_coverage == pytest.approx(1.0, abs=0.01)


def test_digital_pdf_with_large_photo_and_real_text_keeps_embedded(b: laceleaf.Bucket, tmp_path: Path) -> None:
    paragraph = [
        "City Council approved contract amendment #4412 with Northstar Water Alliance",
        "for $1,840,000 covering pump station upgrades, telemetry sensors, and five years",
        "of scheduled maintenance across Districts 2, 4, and 7 effective October 1, 2026.",
    ]
    # ~60% raster image + >200 chars of real digital text must stay on fast embedded path.
    photo_doc = _make_image_and_text_pdf(
        tmp_path / "photo_report.pdf",
        image_rects=[(56, 120, 500, 580)],
        lines=paragraph,
    )
    # Small 15% figure + short caption also stays embedded.
    small_chart = _make_image_and_text_pdf(
        tmp_path / "small_chart.pdf",
        image_rects=[(72, 400, 300, 240)],
        lines=["Figure 1: Q3 revenue"],
    )
    # Two identical overlapping 30% images must NOT double-count to 60%.
    overlapping = _make_image_and_text_pdf(
        tmp_path / "overlap.pdf",
        image_rects=[(72, 200, 400, 360), (72, 200, 400, 360)],
        lines=["Short caption under stacked watermark"],
    )

    d_photo = pdf_page_ocr_gate(str(photo_doc), 1)
    assert d_photo.needs_ocr is False
    assert d_photo.reason == "ok"
    assert d_photo.image_coverage == pytest.approx((500 * 580) / (612 * 792), abs=0.01)
    assert d_photo.char_count >= 180

    d_small = pdf_page_ocr_gate(str(small_chart), 1)
    assert d_small.needs_ocr is False
    assert d_small.reason == "ok"
    assert d_small.image_coverage < 0.20

    d_overlap = pdf_page_ocr_gate(str(overlapping), 1)
    assert d_overlap.needs_ocr is False
    assert d_overlap.reason == "ok"
    assert d_overlap.image_coverage == pytest.approx((400 * 360) / (612 * 792), abs=0.01)

    calls: list[str] = []

    def forbid_ocr(_image: Any) -> list[dict[str, Any]]:
        calls.append("called")
        return [{"text": "SHOULD NOT RUN", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    laceleaf_tools.register_ocr_engine("test_w3_forbid_ocr", forbid_ocr, version="1")
    try:
        b.add_files("reports", [photo_doc, small_chart, overlapping], root=tmp_path)
        b.pages("reports").run(laceleaf_tools.ocr_pages(engine="test_w3_forbid_ocr"), into="page_text", strict=True)
        rows = dict(b.sql("SELECT file, method FROM page_text").fetchall())
        assert rows == {
            "photo_report.pdf": "embedded",
            "small_chart.pdf": "embedded",
            "overlap.pdf": "embedded",
        }
        assert calls == []
    finally:
        laceleaf_tools.unregister_ocr_engine("test_w3_forbid_ocr")


def test_broken_font_pdfs_trigger_ocr(b: laceleaf.Bucket, tmp_path: Path) -> None:
    # 1. Private Use Area glyphs from broken ToUnicode CMap.
    pua_pdf = _make_unicode_cmap_pdf(
        tmp_path / "pua.pdf",
        ["\ue001\ue002\ue003\ue004\ue005\ue006\ue007\ue008\ue009\ue00a" * 3],
    )
    # 2. Unpaired UTF-16 surrogate mapped to U+FFFD replacement characters.
    fffd_pdf = _make_unicode_cmap_pdf(
        tmp_path / "fffd.pdf",
        ["A!B!C!D!E!F!G!H!I!J!K!L!"],
        raw_hex_map={"!": "D83D"},
    )
    # 3. Non-whitespace C0/C1 control characters.
    ctrl_pdf = _make_unicode_cmap_pdf(
        tmp_path / "ctrl.pdf",
        ["Header \x01\x03\x07\x1c\x7f\x85\x01\x03\x07\x1c\x7f\x85"],
    )
    # 4. Literal (cid:N) glyph-ID artifacts.
    cid_pdf = make_pdf(
        tmp_path / "cid.pdf",
        ["(cid:42)(cid:43)(cid:44)(cid:45) (cid:46)(cid:47)(cid:48)(cid:49)"],
    )
    # 5. Control: long clean digital text with only 1 stray U+FFFD (< 1%) stays embedded.
    mostly_clean_pdf = _make_unicode_cmap_pdf(
        tmp_path / "mostly_clean.pdf",
        [
            "The Department of Transportation released its quarterly bridge inspection report",
            "covering 142 arterial spans, load ratings, concrete deck measurements, and",
            "rehabilitation schedules across King County with one stray ! glyph noted here.",
        ],
        raw_hex_map={"!": "D83D"},
    )

    for path in (pua_pdf, fffd_pdf, ctrl_pdf, cid_pdf):
        decision = pdf_page_ocr_gate(str(path), 1)
        assert decision.needs_ocr is True, (path.name, decision)
        assert decision.reason == "broken_font", (path.name, decision)

    clean_decision = pdf_page_ocr_gate(str(mostly_clean_pdf), 1)
    assert clean_decision.needs_ocr is False
    assert clean_decision.reason == "ok"
    assert 0.0 < clean_decision.unreadable_ratio < 0.02

    ocr_seen: list[str] = []

    def recover_ocr(_image: Any) -> list[dict[str, Any]]:
        ocr_seen.append("called")
        return [{"text": "RECOVERED CLEAN TEXT", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]

    laceleaf_tools.register_ocr_engine("test_w3_broken_ocr", recover_ocr, version="1")
    try:
        b.add_files("mixed", [pua_pdf, fffd_pdf, ctrl_pdf, cid_pdf, mostly_clean_pdf], root=tmp_path)
        b.pages("mixed").run(laceleaf_tools.ocr_pages(engine="test_w3_broken_ocr"), into="page_text", strict=True)
        rows = dict(b.sql("SELECT file, method FROM page_text").fetchall())
        assert rows == {
            "pua.pdf": "ocr:test_w3_broken_ocr",
            "fffd.pdf": "ocr:test_w3_broken_ocr",
            "ctrl.pdf": "ocr:test_w3_broken_ocr",
            "cid.pdf": "ocr:test_w3_broken_ocr",
            "mostly_clean.pdf": "embedded",
        }
        assert len(ocr_seen) == 4
    finally:
        laceleaf_tools.unregister_ocr_engine("test_w3_broken_ocr")


def test_multilingual_and_symbol_digital_pdfs_pass_without_ocr(b: laceleaf.Bucket, tmp_path: Path) -> None:
    docs = [
        _make_unicode_cmap_pdf(tmp_path / "cjk.pdf", ["東京都渋谷区の契約書 2026年度予算 ¥4,200,000"]),
        _make_unicode_cmap_pdf(tmp_path / "cyrillic.pdf", ["Договор поставки оборудования № 42 от 15.03.2026"]),
        _make_unicode_cmap_pdf(tmp_path / "arabic.pdf", ["عقد توريد معدات طبية لعام 2026 بقيمة 50000"]),
        _make_unicode_cmap_pdf(
            tmp_path / "latin_math.pdf",
            ["Café résumé naïve — façade & über €1,250.50 ± 0.5% ∑x ≤ ∞ “official” \ufb01ling"],
        ),
    ]
    for path in docs:
        decision = pdf_page_ocr_gate(str(path), 1)
        assert decision.needs_ocr is False, (path.name, decision)
        assert decision.reason == "ok"
        assert decision.unreadable_ratio == 0.0

    def forbid_ocr(_image: Any) -> list[dict[str, Any]]:
        raise AssertionError("Multilingual digital PDF must not invoke OCR")

    laceleaf_tools.register_ocr_engine("test_w3_multi_forbid", forbid_ocr, version="1")
    try:
        b.add_files("intl", docs, root=tmp_path)
        b.pages("intl").run(laceleaf_tools.ocr_pages(engine="test_w3_multi_forbid"), into="page_text", strict=True)
        methods = {m for (m,) in b.sql("SELECT method FROM page_text").fetchall()}
        assert methods == {"embedded"}
    finally:
        laceleaf_tools.unregister_ocr_engine("test_w3_multi_forbid")


def test_min_chars_and_force_preserve_existing_behavior(b: laceleaf.Bucket, tmp_path: Path) -> None:
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(pdf_bytes([b""]))
    short_pdf = make_pdf(tmp_path / "short.pdf", ["Hi"])
    normal_pdf = make_pdf(tmp_path / "normal.pdf", ["Regular digital memo with clean text."])

    assert pdf_page_ocr_gate(str(empty_pdf), 1).reason == "empty_or_short"
    assert pdf_page_ocr_gate(str(short_pdf), 1, min_chars=1).needs_ocr is False
    assert pdf_page_ocr_gate(str(short_pdf), 1, min_chars=10).reason == "empty_or_short"

    calls: list[str] = []

    def counting_ocr(_image: Any) -> list[dict[str, Any]]:
        calls.append("called")
        return [{"text": "FORCED OCR", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]

    laceleaf_tools.register_ocr_engine("test_w3_force_ocr", counting_ocr, version="1")
    try:
        b.add_files("docs", [empty_pdf, short_pdf, normal_pdf], root=tmp_path)
        b.pages("docs").run(laceleaf_tools.ocr_pages(engine="test_w3_force_ocr"), into="default_ocr", strict=True)
        assert dict(b.sql("SELECT file, method FROM default_ocr").fetchall()) == {
            "empty.pdf": "ocr:test_w3_force_ocr",
            "short.pdf": "embedded",
            "normal.pdf": "embedded",
        }
        assert len(calls) == 1

        calls.clear()
        b.pages("docs").run(
            laceleaf_tools.ocr_pages(engine="test_w3_force_ocr", min_chars=10),
            into="min10_ocr",
            strict=True,
        )
        assert dict(b.sql("SELECT file, method FROM min10_ocr").fetchall()) == {
            "empty.pdf": "ocr:test_w3_force_ocr",
            "short.pdf": "ocr:test_w3_force_ocr",
            "normal.pdf": "embedded",
        }
        assert len(calls) == 2

        calls.clear()
        b.pages("docs").run(
            laceleaf_tools.ocr_pages(engine="test_w3_force_ocr", force=True),
            into="forced_ocr",
            strict=True,
        )
        assert dict(b.sql("SELECT file, method FROM forced_ocr").fetchall()) == {
            "empty.pdf": "ocr:test_w3_force_ocr",
            "short.pdf": "ocr:test_w3_force_ocr",
            "normal.pdf": "ocr:test_w3_force_ocr",
        }
        assert len(calls) == 3
    finally:
        laceleaf_tools.unregister_ocr_engine("test_w3_force_ocr")


def test_evaluate_ocr_gate_text_boundaries() -> None:
    # Pure whitespace fails min_chars=1.
    d_ws = evaluate_ocr_gate_text("   \n\t  ")
    assert d_ws.needs_ocr is True and d_ws.reason == "empty_or_short"

    # Normal tabs/newlines/CR are NOT counted as control chars.
    d_nl = evaluate_ocr_gate_text("Line one\tcol2\nLine two\r\nLine three")
    assert d_nl.needs_ocr is False and d_nl.unreadable_ratio == 0.0

    # C0/C1 control chars including \x1c and \x85 (where str.isspace() is True) ARE caught.
    d_c1 = evaluate_ocr_gate_text("\x1c\x1d\x1e\x1f\x85\x86")
    assert d_c1.needs_ocr is True and d_c1.reason == "broken_font" and d_c1.unreadable_ratio == 1.0

    # Mentioning (cid:42) once in a long clean technical article does NOT trigger broken_font.
    article = "PDF parsers occasionally emit (cid:42) when a Type0 font lacks a ToUnicode table. " + ("Clean prose. " * 15)
    d_art = evaluate_ocr_gate_text(article)
    assert d_art.needs_ocr is False and d_art.reason == "ok"

    # Image coverage boundary: >= 0.50 with sparse text triggers; >= 0.50 with >= 120 non-ws chars passes.
    d_img_sparse = evaluate_ocr_gate_text("BATES-0042", image_coverage=0.50)
    assert d_img_sparse.needs_ocr is True and d_img_sparse.reason == "image_dominated"

    d_img_dense = evaluate_ocr_gate_text("word " * 35, image_coverage=0.95)
    assert d_img_dense.needs_ocr is False and d_img_dense.reason == "ok"
