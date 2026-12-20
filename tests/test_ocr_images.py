"""Tests for opt-in `ocr_pages(images=True)` embedded raster image OCR on digital PDF pages."""
from __future__ import annotations

import base64
import functools
import importlib
import inspect
import io
import re
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import laceleaf
import laceleaf_tools
from laceleaf.media.blobs import pdf_page_ocr_gate
from laceleaf.pipeline import recipe_tools

ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")

_IMG_DATA_URI_RE = re.compile(r'<img\b[^>]*\bsrc="data:image/png;base64,([A-Za-z0-9+/=]+)"')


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


def _render_text_raster(
    lines: list[str],
    *,
    width: int = 900,
    height: int = 360,
    font_size: int = 44,
    rotate_ccw: int = 0,
) -> Image.Image:
    """Create a crisp high-contrast RGB raster image carrying readable text lines."""
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=font_size)
    draw.rectangle([6, 6, width - 7, height - 7], outline=(40, 40, 40), width=3)
    y = 48
    for line in lines:
        draw.text((48, y), line, fill=(0, 0, 0), font=font)
        y += int(font_size * 1.9)
    if rotate_ccw == 90:
        img = img.transpose(Image.Transpose.ROTATE_90)
    elif rotate_ccw == 270:
        img = img.transpose(Image.Transpose.ROTATE_270)
    return img


def _make_digital_pdf_with_rasters(
    path: Path,
    *,
    text_lines: list[str],
    rasters: list[tuple[Image.Image, tuple[float, float, float, float]]],
    width: int = 612,
    height: int = 792,
    rotate: int = 0,
    text_render_mode: int | None = None,
) -> Path:
    """Write a single-page digital PDF with selectable Helvetica text and embedded raster Image XObjects.

    Each entry in `rasters` is `(pil_image, (x, y, w, h))` in PDF page points (origin bottom-left).
    """
    stream_parts: list[bytes] = []
    xobj_entries: list[str] = []
    image_objs: list[bytes] = []
    first_img_obj_num = 6

    for idx, (pil_img, (x, y, w, h)) in enumerate(rasters):
        rgb = pil_img.convert("RGB")
        iw, ih = rgb.size
        compressed = zlib.compress(rgb.tobytes())
        name = f"/Im{idx + 1}"
        obj_num = first_img_obj_num + idx
        xobj_entries.append(f"{name} {obj_num} 0 R")
        stream_parts.append(f"q {w:g} 0 0 {h:g} {x:g} {y:g} cm {name} Do Q".encode())
        image_objs.append(
            (
                f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
                f"/Length {len(compressed)} >>\nstream\n"
            ).encode()
            + compressed
            + b"\nendstream"
        )

    if text_lines:
        tr_prefix = f"{text_render_mode} Tr " if text_render_mode is not None else ""
        ops = [f"BT {tr_prefix}/F1 12 Tf 16 TL 54 730 Td"]
        for idx, line in enumerate(text_lines):
            if idx:
                ops.append("T*")
            ops.append(f"({_escape_pdf_text(line)}) Tj")
        ops.append("ET")
        stream_parts.append(" ".join(ops).encode("latin-1"))

    page_stream = b"\n".join(stream_parts)
    xobj_dict = f"/XObject << {' '.join(xobj_entries)} >>" if xobj_entries else ""
    rot_entry = f" /Rotate {rotate}" if rotate else ""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}]{rot_entry}"
            f" /Resources << /Font << /F1 5 0 R >> {xobj_dict} >> /Contents 4 0 R >>"
        ).encode(),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(page_stream), page_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        *image_objs,
    ]
    path.write_bytes(_build_pdf(objects))
    return path


def _extract_embedded_pngs(markup: str) -> list[Image.Image]:
    out: list[Image.Image] = []
    for match in _IMG_DATA_URI_RE.finditer(markup):
        raw = base64.b64decode(match.group(1))
        with Image.open(io.BytesIO(raw)) as im:
            out.append(im.convert("RGB"))
    return out


def _box_mean_rgb(img: Image.Image, box: laceleaf.Box) -> np.ndarray:
    w, h = img.size
    x0 = max(0, min(w - 1, int(box.x0 * w)))
    y0 = max(0, min(h - 1, int(box.y0 * h)))
    x1 = max(x0 + 1, min(w, int(box.x1 * w)))
    y1 = max(y0 + 1, min(h, int(box.y1 * h)))
    return np.asarray(img.convert("RGB"), dtype=np.float64)[y0:y1, x0:x1].mean(axis=(0, 1))


def test_ocr_pages_signature_and_images_validation() -> None:
    sig = inspect.signature(laceleaf_tools.ocr_pages)
    assert "images" in sig.parameters
    assert sig.parameters["images"].default is False

    for invalid in ("yes", 1, 0, None, [True]):
        with pytest.raises(laceleaf.LaceleafError, match="images") as exc:
            laceleaf_tools.ocr_pages(images=invalid)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"


def test_tiny_logo_skips_ocr_even_with_images_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class CountingRapidOCR:
        def __init__(self, *, params: dict[str, Any] | None = None) -> None:
            pass

        def __call__(self, image: Any, **_kw: Any) -> Any:
            calls.append(image.size)
            return SimpleNamespace(boxes=[], txts=[])

    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=CountingRapidOCR))

    tiny_logo = Image.new("RGB", (48, 48), color=(20, 60, 140))
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "tiny_logo.pdf",
        text_lines=[
            "City of Glendale Procurement Letter",
            "Pursuant to our recent conversation, this document confirms standard terms",
            "and general conditions for municipal software maintenance.",
        ],
        # 24 x 24 pt icon (~0.12% of page area, below 36 pt min dimension and 1.5% area threshold)
        rasters=[(tiny_logo, (54, 740, 24, 24))],
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=True), into="page_text", strict=True)
        text, method, lines = b.sql("SELECT text, method, lines FROM page_text").fetchone()
        assert method == "embedded"
        assert lines == []
        assert "Procurement Letter" in text
        assert calls == []


def test_images_flag_participates_in_recipe_fingerprint_and_triggers_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    class StubRapidOCR:
        def __init__(self, *, params: dict[str, Any] | None = None) -> None:
            pass

        def __call__(self, image: Any, **_kw: Any) -> Any:
            w, h = image.size
            calls.append((w, h))
            return SimpleNamespace(
                boxes=[[(w * 0.1, h * 0.3), (w * 0.9, h * 0.3), (w * 0.9, h * 0.6), (w * 0.1, h * 0.6)]],
                txts=["2-Year Total $134,307"],
            )

    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=StubRapidOCR))

    t_off = laceleaf_tools.ocr_pages(images=False)
    t_on = laceleaf_tools.ocr_pages(images=True)
    assert recipe_tools.identity(t_off) != recipe_tools.identity(t_on)

    table_img = Image.new("RGB", (600, 300), color=(240, 240, 240))
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "quote.pdf",
        text_lines=[
            "City of Glendale Pricing Quote",
            "Pursuant to our recent conversation, please review the pricing schedule below.",
            "All prices are stated in United States Dollars and valid for thirty days.",
        ],
        # Embedded table at bottom-middle of page: x=[80, 532], y=[200, 420] (20.5% page area)
        rasters=[(table_img, (80, 200, 452, 220))],
    )

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        res_off = b.pages("docs").run(t_off, into="page_text", strict=True)
        assert res_off.summary.processed == 1
        text_off, method_off, lines_off = b.sql("SELECT text, method, lines FROM page_text").fetchone()
        assert method_off == "embedded"
        assert "$134,307" not in text_off
        assert lines_off == []
        assert calls == []

        # Toggling images=False -> images=True MUST invalidate and rerun the page.
        res_on = b.pages("docs").run(t_on, into="page_text", strict=True)
        assert res_on.summary.processed == 1
        assert res_on.summary.reused == 0
        text_on, method_on, lines_on = b.sql("SELECT text, method, lines FROM page_text").fetchone()
        assert method_on == "embedded+ocr:rapidocr"
        assert "City of Glendale Pricing Quote" in text_on
        assert "$134,307" in text_on
        assert "\n".join(item["text"] for item in lines_on) == text_on
        assert len(calls) == 1


def test_real_rapidocr_embedded_image_extracts_text_and_tight_citation_highlights(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    raster = _render_text_raster(
        [
            "Glendale Software Quote",
            "Year 1 Cost: $66,161",
            "2-Year Total: $134,307",
        ],
        width=900,
        height=360,
        font_size=46,
    )
    # Place raster at x=[80, 532], y=[180, 360] (PDF bottom-left coords -> top-left y in [0.545, 0.773]).
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "pricing_quote.pdf",
        text_lines=[
            "CONFIDENTIAL PROPOSAL",
            "Martha Ray, Information Technology, City of Glendale",
            "Pursuant to our recent conversation, this written quote outlines the proposed",
            "software subscription and training schedule for the Glendale Police Department.",
        ],
        rasters=[(raster, (80, 180, 452, 180))],
    )
    dec = pdf_page_ocr_gate(str(pdf), 1)
    assert dec.needs_ocr is False and dec.reason == "ok"

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("quotes", [pdf])

        # Default images=False keeps embedded-only fast path.
        b.pages("quotes").run(laceleaf_tools.ocr_pages(cpu_threads=2), into="ocr_off", strict=True)
        text_off, method_off = b.sql("SELECT text, method FROM ocr_off").fetchone()
        assert method_off == "embedded"
        assert "134,307" not in text_off

        # Opt-in images=True extracts BOTH embedded digital text AND embedded raster pricing text.
        b.pages("quotes").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr_on", strict=True)
        text_on, method_on, lines_on = b.sql("SELECT text, method, lines FROM ocr_on").fetchone()
        assert method_on == "embedded+ocr:rapidocr"
        assert "Martha Ray" in text_on
        assert "$134,307" in text_on
        assert "\n".join(item["text"] for item in lines_on) == text_on

        @laceleaf.tool(columns={"kind": str, "value": str})
        def extract_facts(row: laceleaf.Row) -> list[dict[str, Any]]:
            return [
                {"key": "total", "kind": "total", "value": "$134,307", "cite": row.cite("$134,307", field="text")},
                {"key": "contact", "kind": "contact", "value": "Martha Ray", "cite": row.cite("Martha Ray", field="text")},
            ]

        b["ocr_on"].run(extract_facts, into="facts", strict=True)
        cites = {
            kind: b.read(cite_ref)
            for kind, cite_ref in b.sql("SELECT kind, cite FROM facts").fetchall()
        }

        # Embedded-image quote highlights a TIGHT box strictly inside the image region (NOT whole page!).
        (total_box,) = cites["total"].highlights()
        assert total_box.page == 1
        img_x0, img_x1 = 80.0 / 612.0, (80.0 + 452.0) / 612.0
        img_y0, img_y1 = (792.0 - 360.0) / 792.0, (792.0 - 180.0) / 792.0
        assert total_box.x0 >= img_x0 - 0.01 and total_box.x1 <= img_x1 + 0.01
        assert total_box.y0 >= img_y0 - 0.01 and total_box.y1 <= img_y1 + 0.01
        assert (total_box.x1 - total_box.x0) * (total_box.y1 - total_box.y0) < 0.15

        # Embedded digital text quote on the same row ALSO highlights tightly in the top text area.
        (contact_box,) = cites["contact"].highlights()
        assert contact_box.page == 1
        assert contact_box.y1 < 0.20

        # cite.show() renders a highlighted PNG with amber tint inside the total box.
        view = cites["total"].show(dpi=150)
        pngs = _extract_embedded_pngs(view.html)
        assert len(pngs) == 1
        with Image.open(cites["total"].page_image(dpi=150)) as raw_img:
            raw_rgb = _box_mean_rgb(raw_img, total_box)
            hi_rgb = _box_mean_rgb(pngs[0], total_box)
            assert raw_rgb[2] - hi_rgb[2] > 20.0
            assert hi_rgb[0] - hi_rgb[2] > 20.0

        # page_boxes() with stored lines returns the matched line's box; the citation's word box lies inside it.
        pb = laceleaf_tools.page_boxes(str(pdf), "$134,307", page=1, lines=lines_on)
        assert len(pb) == 1
        lx0, ly0, lx1, ly1 = pb[0].rect
        assert lx0 <= total_box.x0 < total_box.x1 <= lx1 and ly0 <= total_box.y0 < total_box.y1 <= ly1


def test_real_rapidocr_sideways_embedded_image_rotates_and_maps_box_back(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    # Render text horizontally, then rotate the bitmap 90 deg CCW so text runs vertically inside the image.
    sideways = _render_text_raster(
        [
            "SIDEWAYS EXHIBIT",
            "TOTAL AWARD $98,765",
        ],
        width=800,
        height=320,
        font_size=46,
        rotate_ccw=90,
    )
    # Place the vertical strip (w=180, h=450 pt) on the right side of an upright digital page.
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "sideways_embed.pdf",
        text_lines=[
            "City Clerk Attachment Cover Sheet",
            "This digital cover page embeds a sideways scanned exhibit table on the right.",
            "All figures below remain subject to final council appropriation.",
        ],
        rasters=[(sideways, (350, 120, 180, 450))],
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("exhibits", [pdf])
        b.pages("exhibits").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr", strict=True)
        text, method, lines = b.sql("SELECT text, method, lines FROM ocr").fetchone()
        assert method == "embedded+ocr:rapidocr"
        assert "98,765" in text

        @laceleaf.tool(columns={"amount": str})
        def pull(row: laceleaf.Row) -> dict[str, Any]:
            return {"amount": "$98,765", "cite": row.cite("98,765", field="text")}

        b["ocr"].run(pull, into="awards", strict=True)
        ev = b.read(b.sql("SELECT cite FROM awards").fetchone()[0])
        (box,) = ev.highlights()
        # Must map back inside the right-hand image region x=[350/612, 530/612], y=[(792-570)/792, (792-120)/792].
        assert box.x0 >= (350.0 / 612.0) - 0.02 and box.x1 <= (530.0 / 612.0) + 0.02
        assert box.y0 >= ((792.0 - 570.0) / 792.0) - 0.02 and box.y1 <= ((792.0 - 120.0) / 792.0) + 0.02


def test_rotated_pdf_page_embedded_image_maps_coords_accurately(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    # On a /Rotate 90 page (rotated 90 deg CW for display), a bitmap rendered rotated 90 deg CCW
    # appears upright after PDFium applies /Rotate 90!
    raster = _render_text_raster(
        ["ROTATED PAGE TOTAL", "AMOUNT $45,600"],
        width=800,
        height=320,
        font_size=46,
        rotate_ccw=90,
    )
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "rot90_embed.pdf",
        text_lines=[
            "City of Glendale Rotated Schedule",
            "This landscape-rotated page carries an embedded raster pricing box.",
            "All values are confirmed by the finance director.",
        ],
        rasters=[(raster, (200, 120, 180, 450))],
        rotate=90,
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("rot", [pdf])
        b.pages("rot").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr", strict=True)
        text, method = b.sql("SELECT text, method FROM ocr").fetchone()
        assert method == "embedded+ocr:rapidocr"
        assert "45,600" in text

        @laceleaf.tool(columns={"amount": str})
        def pull(row: laceleaf.Row) -> dict[str, Any]:
            return {"amount": "$45,600", "cite": row.cite("45,600", field="text")}

        b["ocr"].run(pull, into="totals", strict=True)
        ev = b.read(b.sql("SELECT cite FROM totals").fetchone()[0])
        (box,) = ev.highlights()
        # Verify the highlight box actually lands on dark ink on the rotated page image!
        png = ev.page_image(dpi=144)
        with Image.open(png) as im:
            crop = im.crop((
                int(box.x0 * im.width),
                int(box.y0 * im.height),
                int(box.x1 * im.width) + 1,
                int(box.y1 * im.height) + 1,
            ))
            assert np.asarray(crop.convert("L")).min() < 120


def test_custom_engine_images_true_reads_image_crops_and_maps_boxes(tmp_path: Path) -> None:
    table_img = Image.new("RGB", (600, 300), color=(240, 240, 240))
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "custom_embed.pdf",
        text_lines=[
            "City of Glendale Pricing Quote",
            "Pursuant to our recent conversation, please review the pricing schedule below.",
            "All prices are stated in United States Dollars and valid for thirty days.",
        ],
        # Image at x=[80, 532] (~[0.13, 0.87]), y=[200, 420] (top-left y ~[0.47, 0.75])
        rasters=[(table_img, (80, 200, 452, 220))],
    )
    seen: list[tuple[int, int]] = []

    def custom_lines_engine(image: Image.Image) -> list[dict[str, Any]]:
        seen.append(image.size)
        return [{"text": "EMBEDDED AMOUNT $77,000", "x0": 0.0, "y0": 0.5, "x1": 1.0, "y1": 1.0}]

    laceleaf_tools.register_ocr_engine("test_custom_img_lines", custom_lines_engine, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_custom_img_lines", images=True, dpi=72),
                into="ocr",
                strict=True,
            )
            text, method, lines = b.sql("SELECT text, method, lines FROM ocr").fetchone()
            assert method == "embedded+ocr:test_custom_img_lines"
            assert text.startswith("City of Glendale Pricing Quote")
            assert text.endswith("\n\nEMBEDDED AMOUNT $77,000")
            assert "\n".join(item["text"] for item in lines) == text
            # The engine read only the image's pixels: a 452 x 220 pt crop at 72 dpi.
            assert len(seen) == 1
            assert abs(seen[0][0] - 452) <= 1 and abs(seen[0][1] - 220) <= 1
            # The bottom half of the crop maps back onto the bottom half of the image on the page.
            last = lines[-1]
            assert last["x0"] == pytest.approx(80 / 612, abs=0.003)
            assert last["x1"] == pytest.approx(532 / 612, abs=0.003)
            assert last["y0"] == pytest.approx((792 - 310) / 792, abs=0.003)
            assert last["y1"] == pytest.approx((792 - 200) / 792, abs=0.003)
    finally:
        laceleaf_tools.unregister_ocr_engine("test_custom_img_lines")


def test_real_rapidocr_suppresses_native_text_over_blank_raster_keeps_distant_repeat(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    invoice_lines = [
        "City of Glendale Invoice #1042",
        "Total Amount Due: $45,000.00",
    ]
    blank_white = Image.new("RGB", (430, 80), color=(255, 255, 255))

    # Codex exact repro: blank white raster at PDF (40, 680), size 430 x 80 pt,
    # placed behind two selectable invoice lines starting at (54, 730).
    pdf_overlap_only = _make_digital_pdf_with_rasters(
        tmp_path / "blank_behind_text.pdf",
        text_lines=invoice_lines,
        rasters=[(blank_white, (40, 680, 430, 80))],
    )
    assert pdf_page_ocr_gate(str(pdf_overlap_only), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b_overlap", create=True) as b:
        b.add_files("docs", [pdf_overlap_only])
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=False, cpu_threads=2), into="ocr_off", strict=True)
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr_on", strict=True)

        text_off, method_off, lines_off = b.sql("SELECT text, method, lines FROM ocr_off").fetchone()
        text_on, method_on, lines_on = b.sql("SELECT text, method, lines FROM ocr_on").fetchone()

        assert method_off == "embedded"
        assert lines_off == []
        assert text_off.count("$45,000.00") == 1
        assert text_off.count("Invoice #1042") == 1

        # All OCR detections from the blank white raster overlap native text -> suppressed cleanly.
        assert text_on == text_off
        assert text_on.count("$45,000.00") == 1
        assert text_on.count("Invoice #1042") == 1
        assert method_on == "embedded"
        assert lines_on == []

    # True repetition of the EXACT same invoice amount inside a second raster elsewhere on the page
    # MUST be preserved while the overlapping blank-raster duplicate stays suppressed.
    repeat_raster = _render_text_raster(
        ["Total Amount Due: $45,000.00"],
        width=900,
        height=240,
        font_size=46,
    )
    pdf_with_repeat = _make_digital_pdf_with_rasters(
        tmp_path / "blank_behind_text_plus_repeat_raster.pdf",
        text_lines=invoice_lines,
        rasters=[
            (blank_white, (40, 680, 430, 80)),
            (repeat_raster, (80, 180, 452, 160)),
        ],
    )
    assert pdf_page_ocr_gate(str(pdf_with_repeat), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b_repeat", create=True) as b:
        b.add_files("docs", [pdf_with_repeat])
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr_on", strict=True)
        text, method, lines = b.sql("SELECT text, method, lines FROM ocr_on").fetchone()

        assert method == "embedded+ocr:rapidocr"
        assert text.count("Invoice #1042") == 1
        assert text.count("$45,000.00") == 2
        assert "\n".join(item["text"] for item in lines) == text

        boxes = laceleaf_tools.page_boxes(str(pdf_with_repeat), "$45,000.00", page=1, lines=lines)
        assert len(boxes) == 2
        assert boxes[0].y1 < 0.20
        assert boxes[1].y0 > 0.50


def test_custom_text_only_engine_appends_image_text_without_boxes(tmp_path: Path) -> None:
    blank_white = Image.new("RGB", (430, 80), color=(255, 255, 255))
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "text_only_engine.pdf",
        text_lines=[
            "City of Glendale Invoice #1042",
            "Total Amount Due: $45,000.00",
        ],
        rasters=[(blank_white, (40, 680, 430, 80))],
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is False

    def text_only_engine(_image: Image.Image) -> str:
        return "45000 dollars"

    laceleaf_tools.register_ocr_engine("test_text_only_img_engine", text_only_engine, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_text_only_img_engine", images=True), into="ocr", strict=True,
            )
            (row,) = b["ocr"].rows()
            assert row["text"].startswith("City of Glendale Invoice #1042")
            assert row["text"].endswith("\n\n45000 dollars")
            assert (row["lines"], row["words"]) == ([], [])
            assert b.cite(row["unit_ref"], quote="45000 dollars").to_dict()["highlights"] == []
        with laceleaf.open(tmp_path / "b") as b:
            (row,) = b["ocr"].rows()
            stored = row["cite"][0].to_dict(highlights=True)
            assert stored["status"] == "located"
            assert (stored["quote"], stored["highlights"]) == (None, [])
            assert stored["surface"]["page"] == 1
    finally:
        laceleaf_tools.unregister_ocr_engine("test_text_only_img_engine")


def test_real_rapidocr_mixed_line_raster_amount_next_to_native_text(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    mixed_img = Image.new("RGB", (860, 160), color=(255, 255, 255))
    draw = ImageDraw.Draw(mixed_img)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 24) if font_path.is_file() else ImageFont.load_default(size=24)
    draw.text((435, 60), "$750", fill=(0, 0, 0), font=font, anchor="ls")

    label = "Approved invoice total for this contract"
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "mixed_line_amount.pdf",
        text_lines=[label],
        rasters=[(mixed_img, (40, 680, 430, 80))],
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr", strict=True)
        text, method, lines = b.sql("SELECT text, method, lines FROM ocr").fetchone()

        assert method == "embedded+ocr:rapidocr"
        assert "$750" in text
        assert text.count(label) == 1
        assert text.count("$750") == 1
        assert "\n".join(item["text"] for item in lines) == text

        @laceleaf.tool(columns={"value": str})
        def pull_amount(row: laceleaf.Row) -> dict[str, Any]:
            return {"value": "$750", "cite": row.cite("$750", field="text")}

        b["ocr"].run(pull_amount, into="amounts", strict=True)
        ev = b.read(b.sql("SELECT cite FROM amounts").fetchone()[0])
        (box,) = ev.highlights()
        assert box.page == 1
        # Highlight must stay tightly around the raster "$750" to the right of the native text,
        # not spanning the native label starting at x=54/612 (~0.088).
        assert box.x0 >= 0.35 and box.x1 <= 0.56
        assert box.y0 >= 0.04 and box.y1 <= 0.14
        assert (box.x1 - box.x0) < 0.15
        assert (box.y1 - box.y0) < 0.06


def test_real_rapidocr_searchable_scan_3tr_deduplicates_and_keeps_distant_repeat(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    invoice_lines = [
        "City of Glendale Invoice #1042",
        "Total Amount Due: $45,000.00",
    ]
    scan_img = Image.new("RGB", (860, 160), color=(255, 255, 255))
    draw = ImageDraw.Draw(scan_img)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 24) if font_path.is_file() else ImageFont.load_default(size=24)
    draw.text((28, 60), invoice_lines[0], fill=(0, 0, 0), font=font, anchor="ls")
    draw.text((28, 92), invoice_lines[1], fill=(0, 0, 0), font=font, anchor="ls")

    pdf_3tr = _make_digital_pdf_with_rasters(
        tmp_path / "searchable_scan_3tr.pdf",
        text_lines=invoice_lines,
        rasters=[(scan_img, (40, 680, 430, 80))],
        text_render_mode=3,
    )
    assert pdf_page_ocr_gate(str(pdf_3tr), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b_3tr", create=True) as b:
        b.add_files("docs", [pdf_3tr])
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=False, cpu_threads=2), into="ocr_off", strict=True)
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr_on", strict=True)

        text_off, method_off, lines_off = b.sql("SELECT text, method, lines FROM ocr_off").fetchone()
        text_on, method_on, lines_on = b.sql("SELECT text, method, lines FROM ocr_on").fetchone()

        assert method_off == "embedded"
        assert lines_off == []
        assert text_on == text_off
        assert text_on.count("Invoice #1042") == 1
        assert text_on.count("$45,000.00") == 1
        assert method_on == "embedded"
        assert lines_on == []

    # True repetition of the same line in a non-overlapping raster elsewhere on the page MUST be kept.
    repeat_raster = _render_text_raster(
        ["Total Amount Due: $45,000.00"],
        width=900,
        height=240,
        font_size=46,
    )
    pdf_3tr_repeat = _make_digital_pdf_with_rasters(
        tmp_path / "searchable_scan_3tr_plus_repeat.pdf",
        text_lines=invoice_lines,
        rasters=[
            (scan_img, (40, 680, 430, 80)),
            (repeat_raster, (80, 180, 452, 160)),
        ],
        text_render_mode=3,
    )
    assert pdf_page_ocr_gate(str(pdf_3tr_repeat), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b_3tr_repeat", create=True) as b:
        b.add_files("docs", [pdf_3tr_repeat])
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr_on", strict=True)
        text, method, lines = b.sql("SELECT text, method, lines FROM ocr_on").fetchone()

        assert method == "embedded+ocr:rapidocr"
        assert text.count("Invoice #1042") == 1
        assert text.count("$45,000.00") == 2
        assert "\n".join(item["text"] for item in lines) == text

        boxes = laceleaf_tools.page_boxes(str(pdf_3tr_repeat), "$45,000.00", page=1, lines=lines)
        assert len(boxes) == 2
        assert boxes[0].y1 < 0.20
        assert boxes[1].y0 > 0.50


def test_custom_engine_over_blank_raster_deduplicates_native_text(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    invoice_lines = [
        "City of Glendale Invoice #1042",
        "Total Amount Due: $45,000.00",
    ]
    blank_white = Image.new("RGB", (430, 80), color=(255, 255, 255))
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "custom_whole_page_blank_raster.pdf",
        text_lines=invoice_lines,
        rasters=[(blank_white, (40, 680, 430, 80))],
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is False

    def custom_rapidocr(image: Image.Image) -> list[dict[str, Any]]:
        return ocr_mod._rapidocr(image, cpu_threads=2)

    laceleaf_tools.register_ocr_engine("test_custom_rapidocr", custom_rapidocr, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_custom_rapidocr", images=True),
                into="ocr_on",
                strict=True,
            )
            text, method, lines = b.sql("SELECT text, method, lines FROM ocr_on").fetchone()

            assert method == "embedded"
            assert lines == []
            assert text.count("Invoice #1042") == 1
            assert text.count("$45,000.00") == 1
    finally:
        laceleaf_tools.unregister_ocr_engine("test_custom_rapidocr")


def test_real_rapidocr_adjacent_row_identical_raster_amount_preserved(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    adj_img = Image.new("RGB", (860, 160), color=(255, 255, 255))
    draw = ImageDraw.Draw(adj_img)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 24) if font_path.is_file() else ImageFont.load_default(size=24)
    draw.text((28, 116), "$750", fill=(0, 0, 0), font=font, anchor="ls")

    label = "Approved invoice total for this contract"
    pdf = _make_digital_pdf_with_rasters(
        tmp_path / "adjacent_row_amount.pdf",
        text_lines=[label, "$750"],
        rasters=[(adj_img, (40, 680, 430, 80))],
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is False

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.pages("docs").run(laceleaf_tools.ocr_pages(images=True, cpu_threads=2), into="ocr", strict=True)
        text, method, lines = b.sql("SELECT text, method, lines FROM ocr").fetchone()

        assert method == "embedded+ocr:rapidocr"
        assert text.count(label) == 1
        assert text.count("$750") == 2
        assert "\n".join(item["text"] for item in lines) == text

        boxes = laceleaf_tools.page_boxes(str(pdf), "$750", page=1, lines=lines)
        assert len(boxes) == 2
        native_box, raster_box = boxes
        assert native_box.rect != raster_box.rect
        assert native_box.y0 < raster_box.y0
        assert native_box.y1 < raster_box.y1
        # Centers belong to two distinct adjacent rows (no substantial vertical overlap).
        native_cy = 0.5 * (native_box.y0 + native_box.y1)
        raster_cy = 0.5 * (raster_box.y0 + raster_box.y1)
        assert native_cy < raster_box.y0
        assert raster_cy > native_box.y1

