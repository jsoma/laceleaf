"""Tests for Page.ocr_gate(), Page.has_text(), and laceleaf_tools.page_text()."""
from __future__ import annotations

import builtins
import importlib
import os
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, pdf_bytes
from PIL import Image

import laceleaf
import laceleaf_tools
from laceleaf import units as units_mod
from laceleaf.media import blobs
from laceleaf.pdfs import ops as pdf_ops


def _page_for(b: laceleaf.Bucket, collection: str, file: str, page_num: int = 1) -> laceleaf.Page:
    pages = b.pages(collection)
    ref = next(r["unit_ref"] for r in pages.rows() if r["file"] == file and r["page"] == page_num)
    unit = pages.row(ref)
    assert isinstance(unit, laceleaf.Page)
    return unit


def _make_raster_only_pdf(path: Path, *, width: int = 200, height: int = 260) -> Path:
    """Create a real scanned-style PDF containing only a raster image and no embedded text layer."""
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    img.save(path, "PDF", resolution=72.0)
    return path


def _make_stamp_scan_pdf(path: Path, *, stamp: str) -> Path:
    """Create a 1-page PDF with a full-page raster image (~78% coverage) and a short Bates text stamp."""
    escaped = stamp.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    page_stream = (
        b"q 540 0 0 700 36 46 cm /Im1 Do Q\n"
        + f"BT /F1 12 Tf 48 740 Td ({escaped}) Tj ET".encode("latin-1")
    )
    img_data = b"\x20\x40\x60" * 4
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
            b" /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(page_stream), page_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB"
            b" /BitsPerComponent 8 /Length %d >>\nstream\n%s\nendstream" % (len(img_data), img_data)
        ),
    ]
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
    path.write_bytes(bytes(out))
    return path


def test_born_digital_page_ocr_gate_and_cache_seeding(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "memo.pdf", ["City Council approved water contract #4412."])
    b.add_files("pdfs", [pdf], root=tmp_path)
    page = _page_for(b, "pdfs", "memo.pdf")

    gate_calls = 0
    text_calls = 0
    real_gate = pdf_ops.pdf_page_ocr_gate
    real_text = blobs.pdf_page_text

    def count_gate(path: str, number: int, *, min_chars: int = 1) -> laceleaf.OcrGateDecision:
        nonlocal gate_calls
        gate_calls += 1
        return real_gate(path, number, min_chars=min_chars)

    def count_text(path: str, number: int) -> str:
        nonlocal text_calls
        text_calls += 1
        return real_text(path, number)

    monkeypatch.setattr(units_mod, "pdf_page_ocr_gate", count_gate)
    monkeypatch.setattr(blobs, "pdf_page_text", count_text)

    decision = page.ocr_gate()
    assert isinstance(decision, laceleaf.OcrGateDecision)
    assert decision.needs_ocr is False
    assert decision.reason == "ok"
    assert decision.char_count > 0
    assert decision.text == "City Council approved water contract #4412."
    assert page.has_text() is True
    assert page.text() == decision.text
    cite = page.cite()
    assert cite.quote == decision.text

    # Cached ocr_gate plus seeded text cache means one PDFium gate open and zero extra text opens.
    assert gate_calls == 1
    assert text_calls == 0


def test_blank_scanned_and_broken_font_pages(b: laceleaf.Bucket, tmp_path: Path) -> None:
    blank = tmp_path / "blank.pdf"
    blank.write_bytes(pdf_bytes([b""]))
    raster = _make_raster_only_pdf(tmp_path / "scan.pdf")
    stamped = _make_stamp_scan_pdf(tmp_path / "stamped.pdf", stamp="CONFIDENTIAL BATES 0042")
    broken = make_pdf(tmp_path / "broken.pdf", ["(cid:42)(cid:43)(cid:44)(cid:45) (cid:46)(cid:47)(cid:48)(cid:49)"])

    b.add_files("pdfs", [blank, raster, stamped, broken], root=tmp_path)

    p_blank = _page_for(b, "pdfs", "blank.pdf")
    d_blank = p_blank.ocr_gate()
    assert p_blank.has_text() is False
    assert d_blank.needs_ocr is True
    assert d_blank.reason == "empty_or_short"
    assert d_blank.char_count == 0

    p_raster = _page_for(b, "pdfs", "scan.pdf")
    d_raster = p_raster.ocr_gate()
    assert p_raster.has_text() is False
    assert d_raster.needs_ocr is True
    assert d_raster.reason in ("empty_or_short", "image_dominated")

    p_stamped = _page_for(b, "pdfs", "stamped.pdf")
    d_stamped = p_stamped.ocr_gate()
    assert p_stamped.has_text() is False
    assert d_stamped.needs_ocr is True
    assert d_stamped.reason == "image_dominated"

    p_broken = _page_for(b, "pdfs", "broken.pdf")
    d_broken = p_broken.ocr_gate()
    assert p_broken.has_text() is False
    assert d_broken.needs_ocr is True
    assert d_broken.reason == "broken_font"


def test_min_chars_threshold_tuning(b: laceleaf.Bucket, tmp_path: Path) -> None:
    short = make_pdf(tmp_path / "header.pdf", ["TITLE"])
    blank = tmp_path / "blank.pdf"
    blank.write_bytes(pdf_bytes([b""]))
    b.add_files("pdfs", [short, blank], root=tmp_path)

    page = _page_for(b, "pdfs", "header.pdf")
    assert page.has_text(min_chars=1) is True
    assert page.has_text(min_chars=5) is True
    assert page.has_text(min_chars=20) is False
    d20 = page.ocr_gate(min_chars=20)
    assert d20.needs_ocr is True
    assert d20.reason == "empty_or_short"
    assert d20.char_count == 5

    blank_page = _page_for(b, "pdfs", "blank.pdf")
    assert blank_page.has_text(min_chars=0) is True
    assert blank_page.has_text(min_chars=1) is False


@pytest.mark.parametrize("bad", [-1, True, False, "5", 1.5])
def test_invalid_min_chars_rejected(b: laceleaf.Bucket, tmp_path: Path, bad: Any) -> None:
    pdf = make_pdf(tmp_path / "doc.pdf", ["Valid text"])
    b.add_files("pdfs", [pdf], root=tmp_path)
    page = _page_for(b, "pdfs", "doc.pdf")

    with pytest.raises(laceleaf.LaceleafError, match="min_chars") as err1:
        page.ocr_gate(min_chars=bad)
    assert err1.value.code == "invalid_argument"

    with pytest.raises(laceleaf.LaceleafError, match="min_chars") as err2:
        page.has_text(min_chars=bad)
    assert err2.value.code == "invalid_argument"

    with pytest.raises(laceleaf.LaceleafError, match="min_chars") as err3:
        laceleaf_tools.page_text(min_chars=bad)
    assert err3.value.code == "invalid_argument"

    with pytest.raises(laceleaf.LaceleafError, match="min_chars") as err4:
        laceleaf_tools.page_text(page, min_chars=bad)
    assert err4.value.code == "invalid_argument"


@pytest.mark.parametrize("mutation", ["delete", "edit"])
def test_copy_false_mutated_original_raises_gone_even_after_cache(
    b: laceleaf.Bucket, tmp_path: Path, mutation: str
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    pdf = make_pdf(src / "linked.pdf", ["Original linked content"])
    b.add_files("pdfs", [pdf], root=src, copy=False)
    page = _page_for(b, "pdfs", "linked.pdf")

    # Warm the process-wide byte-facts cache before mutating the linked original.
    assert page.has_text() is True
    assert page.ocr_gate().text == "Original linked content"

    if mutation == "delete":
        pdf.unlink()
    else:
        make_pdf(pdf, ["Edited linked content that is longer"])
        st = pdf.stat()
        os.utime(pdf, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

    with pytest.raises(laceleaf.LaceleafError) as err_gate:
        page.ocr_gate()
    assert err_gate.value.code == "gone"

    with pytest.raises(laceleaf.LaceleafError) as err_has:
        page.has_text()
    assert err_has.value.code == "gone"


def _forbid_ocr_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".", 1)[0] in ("rapidocr", "onnxruntime", "rapid_orientation"):
            raise AssertionError(f"page_text must not import {name}")
        return real_import(name, *args, **kwargs)

    ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")

    def forbid_rapidocr(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("page_text must not initialize RapidOCR")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(ocr_mod, "_get_rapidocr", forbid_rapidocr)


def test_two_pass_page_text_then_ocr_only_needs_ocr(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digital = make_pdf(tmp_path / "digital.pdf", ["Born-digital contract page one", "Born-digital appendix page two"])
    scanned = _make_raster_only_pdf(tmp_path / "scanned.pdf")
    blank = tmp_path / "blank.pdf"
    blank.write_bytes(pdf_bytes([b""]))
    stamped = _make_stamp_scan_pdf(tmp_path / "stamped.pdf", stamp="BATES STAMP 9999")
    broken = make_pdf(tmp_path / "broken.pdf", ["(cid:10)(cid:11)(cid:12)(cid:13) (cid:14)(cid:15)(cid:16)(cid:17)"])
    b.add_files("pdfs", [digital, scanned, blank, stamped, broken], root=tmp_path)

    # Pass 1: forbid rapidocr/onnxruntime imports and initialization completely.
    _forbid_ocr_engine(monkeypatch)
    summary = b.pages("pdfs").run(laceleaf_tools.page_text(), into="embedded", parallel=4, strict=True).summary
    assert (summary.processed, summary.with_results, summary.failed) == (6, 6, 0)

    by_key = {(r["file"], r["page"]): r for r in b["embedded"].rows()}
    assert set(by_key) == {
        ("digital.pdf", 1), ("digital.pdf", 2), ("scanned.pdf", 1),
        ("blank.pdf", 1), ("stamped.pdf", 1), ("broken.pdf", 1),
    }

    for pnum, expected_text in ((1, "Born-digital contract page one"), (2, "Born-digital appendix page two")):
        r = by_key[("digital.pdf", pnum)]
        assert (r["has_text"], r["needs_ocr"], r["reason"], r["text"]) == (True, False, "ok", expected_text)
        assert r["char_count"] > 0

    for fname, expected_reasons in (
        ("scanned.pdf", ("empty_or_short", "image_dominated")),
        ("blank.pdf", ("empty_or_short",)),
        ("stamped.pdf", ("image_dominated",)),
        ("broken.pdf", ("broken_font",)),
    ):
        r = by_key[(fname, 1)]
        assert (r["has_text"], r["needs_ocr"], r["text"]) == (False, True, "")
        assert r["reason"] in expected_reasons
    assert by_key[("stamped.pdf", 1)]["char_count"] > 0 and by_key[("broken.pdf", 1)]["char_count"] > 0

    # Citations resolve cleanly for both has_text=True and needs_ocr=True rows.
    for (fname, pnum), r in by_key.items():
        cite = b.read(r["cite"][0].ref)
        assert (cite.file, cite.page) == (fname, pnum)

    # Searching embedded text finds born-digital pages and never indexes stamp/broken-font garbage.
    assert {(r["file"], r["page"]) for r in b["embedded"].search("contract").rows()} == {("digital.pdf", 1)}
    assert b["embedded"].search("BATES").rows() == []
    assert b["embedded"].search("cid").rows() == []

    # Pass 2: run OCR only over pages flagged needs_ocr=True.
    ocr_calls: list[tuple[int, int]] = []

    def stub_ocr(image: Image.Image) -> list[dict[str, Any]]:
        ocr_calls.append(image.size)
        return [{"text": "OCR RECOVERED PAGE", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    laceleaf_tools.register_ocr_engine("test_two_pass_stub", stub_ocr, version="1")
    try:
        needs_ocr_pages = b.pages(b["embedded"].filter("needs_ocr").project("input_unit_ref AS unit_ref"))
        ocr_summary = needs_ocr_pages.run(
            laceleaf_tools.ocr_pages(engine="test_two_pass_stub"),
            into="scanned_ocr",
            strict=True,
        ).summary
        assert (ocr_summary.processed, ocr_summary.with_results, ocr_summary.failed) == (4, 4, 0)
        assert len(ocr_calls) == 4
        assert {r["file"] for r in b["scanned_ocr"].rows()} == {"scanned.pdf", "blank.pdf", "stamped.pdf", "broken.pdf"}
    finally:
        laceleaf_tools.unregister_ocr_engine("test_two_pass_stub")


def test_page_text_rejects_file_units(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "doc.pdf", ["Some text"])
    b.add_files("pdfs", [pdf], root=tmp_path)

    summary = b["pdfs"].run(laceleaf_tools.page_text(), into="bad_embedded").summary
    assert (summary.processed, summary.with_results, summary.failed) == (1, 0, 1)
    errs = b.errors().rows()
    assert len(errs) == 1
    assert errs[0]["code"] == "invalid_argument"
    assert "b.pages(" in errs[0]["message"]


def test_page_text_parallel_multipage_and_recipe_portability(b: laceleaf.Bucket, tmp_path: Path) -> None:
    paths = [
        make_pdf(tmp_path / f"doc{i}.pdf", [f"Document {i} page {p}" for p in range(1, 7)])
        for i in range(3)
    ]
    b.add_files("pdfs", paths, root=tmp_path)

    summary = b.pages("pdfs").run(laceleaf_tools.page_text(min_chars=5), into="embedded", parallel=4, strict=True).summary
    assert (summary.processed, summary.with_results, summary.failed) == (18, 18, 0)
    rows = b["embedded"].rows()
    assert len(rows) == 18
    assert all(r["has_text"] is True and r["needs_ocr"] is False and r["reason"] == "ok" for r in rows)

    # Verify recipe definition and cross-open refresh portability.
    b.define("rec_embedded", laceleaf_tools.page_text(min_chars=5), over=b.pages("pdfs"))
    root = b.core.root
    with laceleaf.open(root) as reopened:
        out = reopened.refresh("rec_embedded", strict=True)
        assert out["rec_embedded"].summary.processed == 18
        assert len(reopened["rec_embedded"].rows()) == 18
