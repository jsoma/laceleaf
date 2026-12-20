"""Comprehensive acceptance tests for laceleaf.Region, EXIF-oriented images, and region extraction."""
from __future__ import annotations

import base64
import io
import math
import wave
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest
from conftest import found_fields
from PIL import Image, ImageDraw
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.errors import LaceleafError
from laceleaf.media.blobs import image_size
from laceleaf.units import WholeUnit
from laceleaf_tools.pdfs.ocr import register_ocr_engine, unregister_ocr_engine


def _decode_data_uri_image(uri: str) -> Image.Image:
    prefix = "data:image/png;base64,"
    assert uri.startswith(prefix), f"unexpected image URI: {uri[:40]!r}"
    raw = base64.b64decode(uri[len(prefix):])
    with Image.open(io.BytesIO(raw)) as img:
        return img.copy()


def _make_pdf_bytes(
    *,
    width: float = 400.0,
    height: float = 600.0,
    rotate: int = 0,
    rects: list[tuple[float, float, float, float, tuple[float, float, float]]] = (),
    texts: list[tuple[float, float, str, float]] = (),
) -> bytes:
    """Create a minimal PDF with explicit MediaBox, /Rotate, colored rectangles, and Helvetica text."""
    stream_lines: list[str] = []
    for x0, y0, x1, y1, (r, g, b) in rects:
        stream_lines.append(f"q {r:.3f} {g:.3f} {b:.3f} rg {x0:.2f} {y0:.2f} {x1 - x0:.2f} {y1 - y0:.2f} re f Q")
    for x, y, text, size in texts:
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_lines.append(f"BT /F1 {size:.1f} Tf 0 0 0 rg 1 0 0 1 {x:.2f} {y:.2f} Tm ({esc}) Tj ET")
    content = "\n".join(stream_lines).encode("latin-1")

    objs: list[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.1f} {height:.1f}] "
            f"/Rotate {rotate} /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ).encode("ascii"),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(content)} >> stream\n".encode("ascii") + content + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _make_quadrant_rotated_pdf(path: Path, rotate: int) -> Path:
    """Create a PDF whose upright rendered page has 4 distinct colored quadrants and distinct text per quadrant.

    We paint 4 colored blocks and place distinct labels in raw PDF coordinates, then verify rendered
    quadrant positions directly with PDFium so tests work identically for /Rotate=90 and /Rotate=270.
    """
    # MediaBox 400 x 600: after /Rotate 90 or 270, visible rendered page is 600 x 400 (landscape).
    rects = [
        (0, 0, 200, 300, (0.95, 0.10, 0.10)),      # red
        (200, 0, 400, 300, (0.10, 0.85, 0.10)),    # green
        (0, 300, 200, 600, (0.10, 0.20, 0.95)),    # blue
        (200, 300, 400, 600, (0.95, 0.85, 0.10)),  # yellow
    ]
    texts = [
        (30, 140, "ALPHA_RED 111", 16),
        (230, 140, "BETA_GREEN 222", 16),
        (30, 440, "GAMMA_BLUE 333", 16),
        (230, 440, "DELTA_YELLOW 444", 16),
    ]
    path.write_bytes(_make_pdf_bytes(width=400.0, height=600.0, rotate=rotate, rects=rects, texts=texts))
    return path


def _dominant_color_name(img: Image.Image) -> str:
    rgb = img.convert("RGB")
    w, h = rgb.size
    counts = {"red": 0, "green": 0, "blue": 0, "yellow": 0}
    for y in range(0, h, max(1, h // 20)):
        for x in range(0, w, max(1, w // 20)):
            r, g, b = rgb.getpixel((x, y))
            if r > 180 and g < 90 and b < 90:
                counts["red"] += 1
            elif g > 160 and r < 90 and b < 90:
                counts["green"] += 1
            elif b > 180 and r < 90 and g < 100:
                counts["blue"] += 1
            elif r > 180 and g > 160 and b < 90:
                counts["yellow"] += 1
    return max(counts, key=lambda k: counts[k])


def _make_exif_orientation6_jpeg(path: Path) -> Path:
    """Create a JPEG whose upright visual image is 200x400 with 4 colored quadrants, stored rotated 90° CCW with EXIF Orientation=6."""
    upright = Image.new("RGB", (200, 400), (255, 255, 255))
    draw = ImageDraw.Draw(upright)
    draw.rectangle((0, 0, 99, 199), fill=(240, 20, 20))      # top-left: red
    draw.rectangle((100, 0, 199, 199), fill=(20, 210, 20))   # top-right: green
    draw.rectangle((0, 200, 99, 399), fill=(20, 40, 240))    # bottom-left: blue
    draw.rectangle((100, 200, 199, 399), fill=(240, 215, 20))  # bottom-right: yellow
    # Orientation=6 means viewer rotates raw pixels 90° CW (270° CCW) to show upright.
    # So store raw pixels rotated 90° CCW (ROTATE_90 in PIL = 90° CCW), which has raw size 400x200.
    stored = upright.transpose(Image.Transpose.ROTATE_90)
    assert stored.size == (400, 200)
    exif = Image.Exif()
    exif[274] = 6
    stored.save(path, format="JPEG", quality=98, exif=exif.tobytes())
    return path


class FieldResult(BaseModel):
    label: str
    code: str | None = None
    note: str | None = None


class AmountItem(BaseModel):
    amount: str


@pytest.mark.parametrize("rotate", [90, 270])
def test_rotated_pdf_saved_region_crop_and_grounding(tmp_path: Path, rotate: int) -> None:  # noqa: PLR0915
    """Saved region over /Rotate=90 and /Rotate=270 PDF crops only target pixels and remaps model_bbox, text_match, and unlocated fallback."""
    pdf_path = _make_quadrant_rotated_pdf(tmp_path / f"rot{rotate}.pdf", rotate=rotate)

    # Locate the exact rendered quadrant of GAMMA_BLUE 333 via PDFium so the test verifies true rendered geometry.
    with pdfium.PdfDocument(str(pdf_path)) as doc:
        p = doc[0]
        pw, ph = p.get_size()
        assert pw > ph  # rotated 400x600 -> 600x400 landscape

    seen_crops: list[Image.Image] = []

    def fake_rot_ext(_sys: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        assert isinstance(user_content, list)
        img_parts = [p for p in user_content if p.get("type") == "image_url"]
        assert len(img_parts) == 1
        crop = _decode_data_uri_image(img_parts[0]["image_url"]["url"])
        seen_crops.append(crop)
        return found_fields({
            "label": {"value": "gamma", "quote": "GAMMA_BLUE", "bbox": [0.1, 0.2, 0.6, 0.7]},
            "code": {"value": "333", "quote": "333", "bbox": []},
            "note": {"value": "unfound", "quote": "DOES NOT EXIST", "bbox": []},
        })

    eng = f"test_rot_{rotate}_ext"
    laceleaf_tools.register_extractor(eng, fake_rot_ext, version="1")
    try:
        with laceleaf.open(tmp_path / f"rot{rotate}.bucket", create=True) as b:
            b.add_files("files", [pdf_path])
            page_unit = b.pages("files").row(b.pages("files").project("unit_ref").fetchone()[0])
            blue_chars = [ch for ch in page_unit.chars() if ch.offset in range(page_unit.text().index("GAMMA_BLUE"), page_unit.text().index("GAMMA_BLUE") + len("GAMMA_BLUE 333"))]
            assert blue_chars
            # Pick the exact rendered quadrant containing GAMMA_BLUE 333.
            cx = sum(0.5 * (c.box.x0 + c.box.x1) for c in blue_chars) / len(blue_chars)
            cy = sum(0.5 * (c.box.y0 + c.box.y1) for c in blue_chars) / len(blue_chars)
            qx0, qx1 = (0.0, 0.5) if cx < 0.5 else (0.5, 1.0)
            qy0, qy1 = (0.0, 0.5) if cy < 0.5 else (0.5, 1.0)

            b.add_table(
                "saved_boxes",
                [{"box_id": "target_q", "file": pdf_path.name, "page": 1, "x0": qx0, "y0": qy0, "x1": qx1, "y1": qy1}],
                key="box_id",
            )

            res = b.run(
                laceleaf_tools.extract(schema=FieldResult, engine=eng, dpi=150),
                over=b.regions("saved_boxes"),
                into="extracted",
                strict=True,
            )
            rows = res.rows()
            assert len(rows) == 1
            assert len(seen_crops) == 1

            # Cropped PNG contains ONLY the blue quadrant pixels (no red/green/yellow leakage).
            assert _dominant_color_name(seen_crops[0]) == "blue"
            full_img = page_unit.image(dpi=150)
            assert abs(seen_crops[0].width - full_img.width / 2) <= 2
            assert abs(seen_crops[0].height - full_img.height / 2) <= 2

            cites = {c.label: c for c in rows[0]["cite"]}
            assert set(cites) == {"label", "code", "note"}

            # 1) model_bbox: crop-local [0.1, 0.2, 0.6, 0.7] affinely remapped into [qx0, qy0, qx1, qy1]
            c_box = b.read(cites["label"].ref)
            assert c_box.file == pdf_path.name
            assert c_box.page == 1
            assert c_box.meta is not None and c_box.meta["grounding"] == "model_bbox"
            (hb,) = c_box.highlights()
            assert math.isclose(hb.x0, qx0 + 0.1 * (qx1 - qx0), abs_tol=1e-6)
            assert math.isclose(hb.y0, qy0 + 0.2 * (qy1 - qy0), abs_tol=1e-6)
            assert math.isclose(hb.x1, qx0 + 0.6 * (qx1 - qx0), abs_tol=1e-6)
            assert math.isclose(hb.y1, qy0 + 0.7 * (qy1 - qy0), abs_tol=1e-6)
            assert c_box.page_image(dpi=150).is_file()
            with Image.open(c_box.page_image(dpi=150)) as pi:
                crop_from_pi = pi.crop((
                    int(hb.x0 * pi.width),
                    int(hb.y0 * pi.height),
                    int(hb.x1 * pi.width),
                    int(hb.y1 * pi.height),
                ))
                assert _dominant_color_name(crop_from_pi) == "blue"
            assert "<img " in c_box.show().markup

            # 2) text_match: exact full-page TextSpan strictly inside the blue quadrant
            c_txt = b.read(cites["code"].ref)
            assert c_txt.file == pdf_path.name
            assert c_txt.page == 1
            assert c_txt.quote == "333"
            assert c_txt.meta is not None and c_txt.meta["grounding"] == "text_match"
            txt_boxes = c_txt.highlights()
            assert txt_boxes
            for tb in txt_boxes:
                assert qx0 - 0.01 <= tb.x0 < tb.x1 <= qx1 + 0.01
                assert qy0 - 0.01 <= tb.y0 < tb.y1 <= qy1 + 0.01

            # 3) unlocated fallback: stays bounded to region.box (NEVER widens to WholeFile)
            c_fb = b.read(cites["note"].ref)
            assert c_fb.file == pdf_path.name
            assert c_fb.page == 1
            assert c_fb.quote is None
            assert c_fb.meta == {"grounding": "region", "attempted_quote": "DOES NOT EXIST"}
            (fb_box,) = c_fb.highlights()
            assert fb_box.rect == (qx0, qy0, qx1, qy1)
    finally:
        laceleaf_tools.unregister_extractor(eng)


def test_exif_rotated_standalone_image_region_and_whole_file_extract(tmp_path: Path) -> None:  # noqa: PLR0915
    """EXIF Orientation=6 JPEG agrees across File.image(), image_size(), Region.image(), page_image(), highlights(), and extract()."""
    jpg_path = _make_exif_orientation6_jpeg(tmp_path / "photo.jpg")
    # image_size() returns upright 200 x 400 (NOT raw 400 x 200).
    assert image_size(jpg_path) == (200.0, 400.0)

    seen_region_crops: list[Image.Image] = []
    seen_whole_imgs: list[Image.Image] = []

    def fake_img_region_ext(_sys: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        crop = _decode_data_uri_image(user_content[0]["image_url"]["url"])
        seen_region_crops.append(crop)
        return found_fields({
            "label": {"value": "bottom_left_blue", "quote": "blue", "bbox": [0.2, 0.25, 0.8, 0.75]},
            "code": {"value": None, "quote": "", "bbox": []},
            "note": {"value": "missing_text", "quote": "NO_MATCH", "bbox": []},
        })

    def fake_whole_img_ext(_sys: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        img = _decode_data_uri_image(user_content[0]["image_url"]["url"])
        seen_whole_imgs.append(img)
        return found_fields({
            "label": {"value": "upright_photo", "quote": "top-right green", "bbox": [0.55, 0.05, 0.95, 0.45]},
            "code": {"value": None, "quote": "", "bbox": []},
            "note": {"value": "fallback", "quote": "UNLOCATED", "bbox": []},
        })

    laceleaf_tools.register_extractor("test_exif_reg_ext", fake_img_region_ext, version="1")
    laceleaf_tools.register_extractor("test_exif_whole_ext", fake_whole_img_ext, version="1")
    try:
        with laceleaf.open(tmp_path / "exif.bucket", create=True) as b:
            b.add_files("files", [jpg_path])
            # Probed width/height match EXIF-transposed upright dimensions.
            w_db, h_db = b.sql("SELECT width, height FROM files").fetchone()
            assert (w_db, h_db) == (200, 400)

            f_unit = b["files"].row(b["files"].project("unit_ref").fetchone()[0])
            upright = f_unit.image()
            assert upright.size == (200, 400)
            assert _dominant_color_name(upright.crop((0, 0, 100, 200))) == "red"
            assert _dominant_color_name(upright.crop((100, 0, 200, 200))) == "green"
            assert _dominant_color_name(upright.crop((0, 200, 100, 400))) == "blue"
            assert _dominant_color_name(upright.crop((100, 200, 200, 400))) == "yellow"

            # 1) Saved region targeting bottom-left (blue) quadrant on upright image.
            b.add_table(
                "img_boxes",
                [{"box_id": "bl", "file": "photo.jpg", "x0": 0.0, "y0": 0.5, "x1": 0.5, "y1": 1.0}],
                key="box_id",
            )
            reg_rows = b.run(
                laceleaf_tools.extract(schema=FieldResult, engine="test_exif_reg_ext"),
                over=b.regions("img_boxes"),
                into="img_reg_out",
                strict=True,
            ).rows()
            assert len(reg_rows) == 1
            assert seen_region_crops[0].size == (100, 200)
            assert _dominant_color_name(seen_region_crops[0]) == "blue"

            cites = {c.label: c for c in reg_rows[0]["cite"]}
            c_box = b.read(cites["label"].ref)
            assert c_box.page is None
            assert c_box.file == "photo.jpg"
            (hb,) = c_box.highlights()
            assert math.isclose(hb.x0, 0.10, abs_tol=1e-6)
            assert math.isclose(hb.y0, 0.625, abs_tol=1e-6)
            assert math.isclose(hb.x1, 0.40, abs_tol=1e-6)
            assert math.isclose(hb.y1, 0.875, abs_tol=1e-6)
            assert (hb.width, hb.height) == (200.0, 400.0)
            # page_image() returns upright image matching highlights() coordinates!
            with Image.open(c_box.page_image()) as pi:
                assert pi.size == (200, 400)
                crop_from_pi = pi.crop((int(hb.x0 * pi.width), int(hb.y0 * pi.height), int(hb.x1 * pi.width), int(hb.y1 * pi.height)))
                assert _dominant_color_name(crop_from_pi) == "blue"
            assert "<img " in c_box.show().markup

            c_fb = b.read(cites["note"].ref)
            assert c_fb.page is None
            assert c_fb.meta == {"grounding": "region", "attempted_quote": "NO_MATCH"}
            assert c_fb.highlights()[0].rect == (0.0, 0.5, 0.5, 1.0)

            # 2) Whole standalone File(kind="image") extraction works cleanly!
            whole_rows = b.run(
                laceleaf_tools.extract(schema=FieldResult, engine="test_exif_whole_ext"),
                over="files",
                into="whole_img_out",
                strict=True,
            ).rows()
            assert len(whole_rows) == 1
            assert seen_whole_imgs[0].size == (200, 400)
            wcites = {c.label: c for c in whole_rows[0]["cite"]}
            assert b.read(wcites["label"].ref).page is None
            assert b.read(wcites["label"].ref).highlights()[0].rect == (0.55, 0.05, 0.95, 0.45)
            assert b.read(wcites["note"].ref).meta == {"grounding": "unit", "attempted_quote": "UNLOCATED"}
            assert isinstance(b.read(wcites["note"].ref).location, laceleaf.WholeFile)

            # Standalone image (.jpg / .png) and non-PDF binary (.wav) reject input_mode="pdf" early.
            with pytest.raises(LaceleafError) as exc_info:
                b.run(
                    laceleaf_tools.extract(schema=FieldResult, engine="test_exif_whole_ext", input_mode="pdf"),
                    over="files",
                    strict=True,
                )
            assert exc_info.value.code == "invalid_argument"

            png_path = tmp_path / "flat.png"
            Image.new("RGB", (64, 64), (20, 200, 20)).save(png_path, format="PNG")
            b.add_files("pngs", [png_path])
            with pytest.raises(LaceleafError) as exc_png:
                b.run(
                    laceleaf_tools.extract(schema=FieldResult, engine="test_exif_whole_ext", input_mode="pdf"),
                    over="pngs",
                    strict=True,
                )
            assert exc_png.value.code == "invalid_argument"

            wav_path = tmp_path / "clip.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(b"\x00\x00" * 800)
            b.add_files("audio", [wav_path])
            with pytest.raises(LaceleafError) as exc_wav:
                b.run(
                    laceleaf_tools.extract(schema=FieldResult, engine="test_exif_whole_ext", input_mode="pdf"),
                    over="audio",
                    strict=True,
                )
            assert exc_wav.value.code == "invalid_argument"
    finally:
        laceleaf_tools.unregister_extractor("test_exif_reg_ext")
        laceleaf_tools.unregister_extractor("test_exif_whole_ext")


def test_region_ocr_boundary_verbatim_include_text_off_and_zero_lines(tmp_path: Path) -> None:  # noqa: PLR0915
    """Strict OCR boundary rule (#10686): only fully-contained lines pass verbatim; straddling lines omitted whole; include_text=False and 0 eligible lines work image-only."""
    # Scanned-like PDF (no embedded text, only a colored rectangle) so OCR lines come solely from upstream page_text.
    pdf_path = tmp_path / "scan.pdf"
    pdf_path.write_bytes(_make_pdf_bytes(width=400.0, height=400.0, rects=[(0, 0, 400, 400, (0.98, 0.98, 0.98))]))

    ocr_calls = 0

    def fake_ocr(_image: Image.Image) -> list[dict[str, Any]]:
        nonlocal ocr_calls
        ocr_calls += 1
        return [
            {"text": "INSIDE VERBATIM $42.00", "x0": 0.15, "y0": 0.15, "x1": 0.45, "y1": 0.25},
            {"text": "STRADDLING BOUNDARY SECRET", "x0": 0.35, "y0": 0.30, "x1": 0.65, "y1": 0.40},
            {"text": "OUTSIDE TEXT", "x0": 0.60, "y0": 0.60, "x1": 0.90, "y1": 0.70},
        ]

    seen_payloads: list[Any] = []

    def spy_ext(_sys: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        seen_payloads.append(user_content)
        return found_fields({
            "amount": {"value": "$42.00", "quote": "INSIDE VERBATIM $42.00", "bbox": []},
        })

    def straddle_quote_ext(_sys: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        seen_payloads.append(user_content)
        return found_fields({
            "amount": {"value": "SECRET", "quote": "STRADDLING BOUNDARY SECRET", "bbox": []},
        })

    register_ocr_engine("test_boundary_ocr", fake_ocr, version="1")
    laceleaf_tools.register_extractor("test_boundary_ext", spy_ext, version="1")
    laceleaf_tools.register_extractor("test_boundary_straddle_ext", straddle_quote_ext, version="1")
    try:
        with laceleaf.open(tmp_path / "ocr_boundary.bucket", create=True) as b:
            b.add_files("files", [pdf_path])
            b.run(laceleaf_tools.ocr_pages(engine="test_boundary_ocr", force=True), over=b.pages("files"), into="page_text", strict=True)
            assert ocr_calls == 1

            # Crop covering [0.1, 0.1, 0.5, 0.5]: line 1 is strictly inside; line 2 straddles x1=0.5; line 3 is outside.
            crop_sel = b.regions("files", box=(0.1, 0.1, 0.5, 0.5))

            # 1) With source=b["page_text"] and include_text=True (default): ONLY line 1 verbatim, never re-runs OCR!
            out_with_text = b.run(
                laceleaf_tools.extract(schema=AmountItem, source=b["page_text"], engine="test_boundary_ext"),
                over=crop_sel,
                into="ext_with_text",
                strict=True,
            ).rows()
            assert ocr_calls == 1  # extract() NEVER re-runs OCR!
            assert len(seen_payloads) == 1
            text_parts = [p["text"] for p in seen_payloads[0] if p.get("type") == "text"]
            assert text_parts == ["INSIDE VERBATIM $42.00"]
            assert "STRADDLING" not in text_parts[0]
            assert "OUTSIDE" not in text_parts[0]
            # Grounded via ocr_match to the exact verbatim line box!
            c = b.read(out_with_text[0]["cite"][0].ref)
            assert c.meta == {"grounding": "ocr_match"}
            assert c.highlights()[0].rect == (0.15, 0.15, 0.45, 0.25)

            # Even if the model hallucinates the straddling line's quote, ocr_match MUST NOT match it (falls back to region.box)!
            seen_payloads.clear()
            out_straddle = b.run(
                laceleaf_tools.extract(schema=AmountItem, source=b["page_text"], engine="test_boundary_straddle_ext"),
                over=crop_sel,
                into="ext_straddle",
                strict=True,
            ).rows()
            c_st = b.read(out_straddle[0]["cite"][0].ref)
            assert c_st.meta == {"grounding": "region", "attempted_quote": "STRADDLING BOUNDARY SECRET"}
            assert c_st.highlights()[0].rect == (0.1, 0.1, 0.5, 0.5)

            # 2) With include_text=False: image-only prompt (no text parts), yet ocr_match grounding still works!
            seen_payloads.clear()
            out_no_text = b.run(
                laceleaf_tools.extract(schema=AmountItem, source=b["page_text"], include_text=False, engine="test_boundary_ext"),
                over=crop_sel,
                into="ext_no_text",
                strict=True,
            ).rows()
            assert [p for p in seen_payloads[0] if p.get("type") == "text"] == []
            assert len([p for p in seen_payloads[0] if p.get("type") == "image_url"]) == 1
            assert b.read(out_no_text[0]["cite"][0].ref).meta == {"grounding": "ocr_match"}

            # 3) Crop with ZERO eligible OCR lines ([0.0, 0.28, 0.5, 0.5] only touches straddling line 2): works image-only!
            seen_payloads.clear()
            zero_sel = b.regions("files", box=(0.0, 0.28, 0.5, 0.5))
            out_zero = b.run(
                laceleaf_tools.extract(schema=AmountItem, source=b["page_text"], engine="test_boundary_ext"),
                over=zero_sel,
                into="ext_zero",
                strict=True,
            ).rows()
            assert [p for p in seen_payloads[0] if p.get("type") == "text"] == []
            assert len([p for p in seen_payloads[0] if p.get("type") == "image_url"]) == 1
            assert b.read(out_zero[0]["cite"][0].ref).meta == {
                "grounding": "region",
                "attempted_quote": "INSIDE VERBATIM $42.00",
            }
            assert ocr_calls == 1
    finally:
        unregister_ocr_engine("test_boundary_ocr")
        laceleaf_tools.unregister_extractor("test_boundary_ext")
        laceleaf_tools.unregister_extractor("test_boundary_straddle_ext")


def test_identical_words_outside_crop_never_leak_or_match(tmp_path: Path) -> None:
    """Identical words immediately outside region.box never leak into cropped PNG, region.text(), or text_match grounding."""
    pdf_path = tmp_path / "twocol.pdf"
    # Left half (x=30..160) and right half (x=230..360) both contain "AMOUNT 500"; right half also has "OUTSIDE_SECRET".
    pdf_path.write_bytes(
        _make_pdf_bytes(
            width=400.0,
            height=400.0,
            rects=[(0, 0, 200, 400, (0.95, 0.95, 1.0)), (200, 0, 400, 400, (1.0, 0.95, 0.95))],
            texts=[
                (30, 300, "AMOUNT 500", 14),
                (230, 300, "AMOUNT 500", 14),
                (230, 220, "OUTSIDE_SECRET", 14),
            ],
        )
    )

    def quote_only_ext(_sys: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        if input_mode == "text":
            assert "OUTSIDE_SECRET" not in user_content
            assert user_content.count("AMOUNT 500") == 1
        return found_fields({"amount": {"value": "500", "quote": "AMOUNT 500", "bbox": []}})

    laceleaf_tools.register_extractor("test_noleak_ext", quote_only_ext, version="1")
    try:
        with laceleaf.open(tmp_path / "noleak.bucket", create=True) as b:
            b.add_files("files", [pdf_path])
            left_regions = b.regions("files", box=(0.0, 0.0, 0.48, 1.0))

            # Inspect Region.text() directly: contains ONLY the left-half text, once!
            reg_unit = left_regions.row(left_regions.project("unit_ref").fetchone()[0])
            assert isinstance(reg_unit, laceleaf.Region)
            assert "AMOUNT 500" in reg_unit.text()
            assert reg_unit.text().count("AMOUNT 500") == 1
            assert "OUTSIDE_SECRET" not in reg_unit.text()

            # Image-mode extraction: text_match grounds uniquely to the LEFT copy (not ambiguous with right copy!).
            out_img = b.run(
                laceleaf_tools.extract(schema=AmountItem, engine="test_noleak_ext"),
                over=left_regions,
                into="left_img",
                strict=True,
            ).rows()
            c = b.read(out_img[0]["cite"][0].ref)
            assert c.meta == {"grounding": "text_match"}
            assert c.quote == "500"
            assert c.highlights()
            for box in c.highlights():
                assert box.x1 <= 0.48 + 0.01

            # Explicit text-mode extraction also receives ONLY region.text() and grounds cleanly!
            out_txt = b.run(
                laceleaf_tools.extract(schema=AmountItem, input_mode="text", engine="test_noleak_ext"),
                over=left_regions,
                into="left_txt",
                strict=True,
            ).rows()
            assert b.read(out_txt[0]["cite"][0].ref).meta == {"grounding": "text_match"}

            # Rejects input_mode="pdf" on Region with a clear error.
            with pytest.raises(LaceleafError) as exc_info:
                b.run(
                    laceleaf_tools.extract(schema=AmountItem, input_mode="pdf", engine="test_noleak_ext"),
                    over=left_regions,
                    strict=True,
                )
            assert exc_info.value.code == "invalid_argument"
            assert "off-region" in str(exc_info.value).lower()
    finally:
        laceleaf_tools.unregister_extractor("test_noleak_ext")


def test_two_regions_same_page_embed_ocr_and_cache_invalidation(tmp_path: Path) -> None:  # noqa: PLR0915
    """Two distinct regions on the same page keep distinct results, text, embeddings, OCR, and invalidate cache when a box moves."""
    pdf_path = tmp_path / "dual.pdf"
    pdf_path.write_bytes(
        _make_pdf_bytes(
            width=400.0,
            height=400.0,
            rects=[(0, 200, 400, 400, (0.95, 0.15, 0.15)), (0, 0, 400, 200, (0.15, 0.25, 0.95))],
            texts=[
                (30, 320, "HEADER TRANSIT CONTRACT", 14),
                (30, 100, "FOOTER SEWER BOND", 14),
            ],
        )
    )

    calls: list[tuple[float, float]] = []

    @laceleaf.tool(columns={"snippet": str, "color": str})
    def inspect_region(region: laceleaf.Region) -> dict[str, Any]:
        assert isinstance(region, laceleaf.Region)
        calls.append((region.y0, region.y1))
        crop = region.image(dpi=72)
        return {
            "snippet": region.text().strip(),
            "color": _dominant_color_name(crop),
            "cite": region.cite(),
        }

    def fake_crop_ocr(img: Image.Image, **_kwargs: Any) -> list[dict[str, Any]]:
        color = _dominant_color_name(img)
        return [{"text": f"OCR_{color.upper()}", "x0": 0.1, "y0": 0.2, "x1": 0.9, "y1": 0.6}]

    register_ocr_engine("test_reg_crop_ocr", fake_crop_ocr, version="1")
    try:
        with laceleaf.open(tmp_path / "dual.bucket", create=True) as b:
            b.add_files("files", [pdf_path])
            b.add_table(
                "boxes",
                [
                    {"box_id": "top", "file": "dual.pdf", "page": 1, "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 0.45},
                    {"box_id": "bot", "file": "dual.pdf", "page": 1, "x0": 0.0, "y0": 0.55, "x1": 1.0, "y1": 1.0},
                ],
                key="box_id",
            )

            # 1) Saved run over two distinct regions on page 1: zero key collisions, distinct outputs!
            layer = b.run(inspect_region, over=b.regions(b["boxes"]), into="reg_info", strict=True)
            rows = {r["box_id"]: r for r in layer.rows()}
            assert set(rows) == {"top", "bot"}
            assert rows["top"]["snippet"] == "HEADER TRANSIT CONTRACT"
            assert rows["top"]["color"] == "red"
            assert rows["bot"]["snippet"] == "FOOTER SEWER BOND"
            assert rows["bot"]["color"] == "blue"
            # Both point to the same underlying page ref, with distinct boxes.
            c_top = b.read(rows["top"]["cite"][0].ref)
            c_bot = b.read(rows["bot"]["cite"][0].ref)
            assert c_top.unit_ref == c_bot.unit_ref
            assert c_top.highlights()[0].rect == (0.0, 0.0, 1.0, 0.45)
            assert c_bot.highlights()[0].rect == (0.0, 0.55, 1.0, 1.0)

            # 2) Unchanged plan() reuses both regions (0 to run, 2 reused).
            p0 = b.plan(inspect_region, over=b.regions("boxes"), into="reg_info")
            assert (p0.to_run, p0.reused) == (0, 2)

            # 3) Move ONLY "top" box -> plan() invalidates ONLY "top" (1 rerun input changed, 1 reused)!
            b.add_table(
                "boxes",
                [{"box_id": "top", "file": "dual.pdf", "page": 1, "x0": 0.0, "y0": 0.02, "x1": 1.0, "y1": 0.45}],
                key="box_id",
                mode="append",
            )
            p1 = b.plan(inspect_region, over=b.regions("boxes"), into="reg_info")
            assert (p1.to_run, p1.reused) == (1, 1)
            assert p1.rerun == {"input changed": 1}

            calls.clear()
            layer2 = b.run(inspect_region, over=b.regions("boxes"), into="reg_info", strict=True)
            assert len(calls) == 1
            rows2 = {r["box_id"]: r for r in layer2.rows()}
            assert len(rows2) == 2  # old version of "top" cleanly superseded!
            assert math.isclose(rows2["top"]["y0"], 0.02)

            # 4) Distinct embeddings per region + similar(region) works!
            vecs = b.run(laceleaf_tools.embed(), over=b.regions("boxes"), into="reg_vecs", strict=True)
            v_rows = {r["box_id"]: r for r in vecs.rows()}
            assert v_rows["top"]["vec"] != v_rows["bot"]["vec"]
            top_region = b.regions("boxes").filter("box_id = 'top'").row(
                b.regions("boxes").filter("box_id = 'top'").project("unit_ref").fetchone()[0]
            )
            hits = vecs.similar(top_region, limit=2).rows()
            assert hits[0]["box_id"] == "top"

            # 5) ocr_pages() on Region remaps crop-local OCR line boxes to full-page coordinates!
            ocr_out = b.run(
                laceleaf_tools.ocr_pages(engine="test_reg_crop_ocr", force=True, dpi=72),
                over=b.regions("boxes"),
                into="reg_ocr",
                strict=True,
            )
            ocr_rows = {r["box_id"]: r for r in ocr_out.rows()}
            assert ocr_rows["top"]["text"] == "OCR_RED"
            assert ocr_rows["bot"]["text"] == "OCR_BLUE"
            bot_line = ocr_rows["bot"]["lines"][0]
            assert math.isclose(bot_line["y0"], 0.55 + 0.2 * 0.45, abs_tol=1e-6)
            assert math.isclose(bot_line["y1"], 0.55 + 0.6 * 0.45, abs_tol=1e-6)

            # 6) Fixed template cache invalidation + Relation.regions() chaining + SQL macros!
            tpl_a = b.pages("files").filter("page = 1").regions(box=(0.0, 0.0, 1.0, 0.45))
            b.run(inspect_region, over=tpl_a, into="tpl_out", strict=True)
            assert b.plan(inspect_region, over=tpl_a, into="tpl_out").reused == 1
            tpl_b = b.pages("files").filter("page = 1").regions(box=(0.0, 0.55, 1.0, 1.0))
            pb = b.plan(inspect_region, over=tpl_b, into="tpl_out")
            assert pb.to_run == 1 and pb.reused == 0

            # Replacing underlying PDF bytes invalidates saved-box regions via source_sig!
            pdf_path.write_bytes(
                _make_pdf_bytes(
                    width=400.0,
                    height=400.0,
                    rects=[(0, 200, 400, 400, (0.95, 0.15, 0.15)), (0, 0, 400, 200, (0.15, 0.25, 0.95))],
                    texts=[(30, 320, "HEADER UPDATED", 14), (30, 100, "FOOTER UPDATED", 14)],
                )
            )
            b.add_files("files", [pdf_path])
            p_file_changed = b.plan(inspect_region, over=b.regions("boxes"), into="reg_info")
            assert (p_file_changed.to_run, p_file_changed.reused) == (2, 0)
            assert p_file_changed.rerun == {"input changed": 2}

            # file_ref() and page_of() SQL macros work on template region unit_refs (never NULL).
            tpl_uref = tpl_a.project("unit_ref").fetchone()[0]
            fref, pnum = b.sql("SELECT file_ref(?), page_of(?)", [tpl_uref, tpl_uref]).fetchone()
            assert fref is not None and fref.startswith("_files__files:")
            assert pnum == 1
    finally:
        unregister_ocr_engine("test_reg_crop_ocr")


def test_region_box_and_citation_columns_preview_cost_and_validation(tmp_path: Path) -> None:
    """Dynamic regions from Box/Citation columns, custom tool saved+preview, invalid box validation, and usage.cost/max_cost."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(_make_pdf_bytes(width=400.0, height=400.0, texts=[(40, 320, "COST CHECK $99", 14)]))

    @laceleaf.tool(columns={"found": str})
    def custom_region_tool(region: laceleaf.Region) -> dict[str, Any]:
        txt = region.text()
        idx = txt.index("$99")
        return {
            "found": "$99",
            "cite": [
                region.cite("$99", start=idx, end=idx + 3, label="span"),
                region.cite("box_note", bbox=[0.1, 0.1, 0.9, 0.9], label="subbox"),
            ],
        }

    def paid_ext(_sys: str, _user: Any) -> dict[str, Any]:
        laceleaf.report_usage("fake/vision", tokens_in=100, tokens_out=20, cost=0.05)
        return found_fields({"amount": {"value": "$99", "quote": "$99", "bbox": [0.2, 0.2, 0.8, 0.8]}})

    laceleaf_tools.register_extractor("test_paid_reg_ext", paid_ext, version="1")
    try:
        with laceleaf.open(tmp_path / "misc.bucket", create=True) as b:
            b.add_files("files", [pdf_path])
            p_uref = b.pages("files").project("unit_ref").fetchone()[0]
            box_cite = b.cite(p_uref, bbox=[0.0, 0.0, 1.0, 0.5])

            # Saved table with a Box Citation column (no separate file/page/x0/y0/x1/y1 columns needed!).
            b.add_table(
                "cited_boxes",
                [{"cid": "c1", "box_cite": box_cite}],
                key="cid",
                types={"box_cite": laceleaf.Citation},
            )
            # Saved table with a list `box` column.
            b.add_table(
                "list_boxes",
                [{"bid": "b1", "file": "doc.pdf", "page": 1, "box": [0.0, 0.0, 1.0, 0.5]}],
                key="bid",
            )

            # Custom tool over preview (into=None) and saved run (into=...) works cleanly!
            prev = b.run(custom_region_tool, over=b.regions("cited_boxes"), strict=True)
            assert len(prev.rows) == 1
            assert prev.rows[0]["found"] == "$99"
            prev_cites = {c.label: c for c in prev.rows[0]["cite"]}
            assert prev_cites["span"].quote == "$99"
            assert prev_cites["subbox"].highlights()[0].rect == (0.1, 0.05, 0.9, 0.45)

            saved = b.run(custom_region_tool, over=b.regions("list_boxes"), into="custom_out", strict=True)
            s_cites = {c.label: b.read(c.ref) for c in saved.rows()[0]["cite"]}
            assert s_cites["span"].quote == "$99"
            assert s_cites["subbox"].highlights()[0].rect == (0.1, 0.05, 0.9, 0.45)

            # usage.cost and max_cost work cleanly on Region runs!
            b.add_table(
                "two_boxes",
                [
                    {"bid": "a", "file": "doc.pdf", "page": 1, "x0": 0.0, "y0": 0.0, "x1": 0.5, "y1": 0.5},
                    {"bid": "b", "file": "doc.pdf", "page": 1, "x0": 0.5, "y0": 0.0, "x1": 1.0, "y1": 0.5},
                ],
                key="bid",
            )
            cost_run = b.run(
                laceleaf_tools.extract(schema=AmountItem, engine="test_paid_reg_ext"),
                over=b.regions("two_boxes"),
                into="paid_out",
                max_cost=0.05,
                strict=True,
            )
            assert cost_run.summary.cost == pytest.approx(0.05)
            assert cost_run.summary.cost_limit_reached is True
            assert cost_run.summary.processed == 1

            # Invalid boxes are rejected cleanly!
            for bad_box in (
                (0.5, 0.1, 0.5, 0.9),
                (0.8, 0.1, 0.2, 0.9),
                (-0.1, 0.0, 0.5, 0.5),
                (0.0, 0.0, 1.1, 0.5),
                (0.0, 0.0, math.nan, 0.5),
                (True, 0.0, 1.0, 0.5),
                (0.1, 0.2, 0.3),
            ):
                with pytest.raises(LaceleafError) as exc_info:
                    b.regions("files", box=bad_box)
                assert exc_info.value.code == "invalid_argument"
    finally:
        laceleaf_tools.unregister_extractor("test_paid_reg_ext")


def test_in_tool_region_cite_resolution_and_image_embedder(tmp_path: Path) -> None:  # noqa: PLR0915
    """In-tool citation resolution (#10674) on Region + downstream OCR rows, and image embedding via embedders.py."""
    pdf_path = tmp_path / "dual_intool.pdf"
    pdf_path.write_bytes(
        _make_pdf_bytes(
            width=400.0,
            height=400.0,
            rects=[(0, 200, 400, 400, (0.95, 0.15, 0.15)), (0, 0, 400, 200, (0.15, 0.25, 0.95))],
            texts=[
                (30, 320, "TOP RED ITEM", 14),
                (30, 100, "BOT BLUE ITEM", 14),
            ],
        )
    )
    jpg_path = _make_exif_orientation6_jpeg(tmp_path / "intool_photo.jpg")

    def _mean_rgb(region: laceleaf.Region) -> list[float]:
        rgb = region.image(dpi=72).convert("RGB")
        w, h = rgb.size
        rs: list[float] = []
        gs: list[float] = []
        bs: list[float] = []
        for y in range(0, h, max(1, h // 10)):
            for x in range(0, w, max(1, w // 10)):
                r, g, b = rgb.getpixel((x, y))
                rs.append(float(r))
                gs.append(float(g))
                bs.append(float(b))
        n = float(len(rs))
        return [sum(rs) / n, sum(gs) / n, sum(bs) / n]

    @laceleaf.tool(columns={"resolved_page": int, "resolved_file": str, "box_count": int, "vec": list[float]})
    def check_region_in_tool(region: laceleaf.Region) -> dict[str, Any]:
        c_whole = region.cite(label="whole")
        c_sub = region.cite("sub", bbox=[0.2, 0.2, 0.8, 0.8], label="sub")
        # Immediate in-tool resolution (#10674): page, file, highlights(), page_image().
        assert c_whole.page == region.page
        assert c_whole.file == region.file
        assert c_whole.highlights()[0].rect == region.box.rect
        assert c_whole.page_image(dpi=72).is_file()
        assert c_sub.page == region.page
        assert c_sub.file == region.file
        assert len(c_sub.highlights()) == 1
        cites = [c_whole, c_sub]
        if region.page is not None:
            txt = region.text()
            idx = txt.index("ITEM")
            c_span = region.cite("ITEM", start=idx, end=idx + 4, label="span")
            assert c_span.page == region.page
            assert c_span.file == region.file
            assert len(c_span.highlights()) >= 1
            cites.append(c_span)
        return {
            "resolved_page": c_whole.page,
            "resolved_file": c_whole.file or "",
            "box_count": len(c_whole.highlights()),
            "vec": _mean_rgb(region),
            "cite": cites,
        }

    def fake_ocr(img: Image.Image, **_kwargs: Any) -> list[dict[str, Any]]:
        color = _dominant_color_name(img)
        return [{"text": f"OCR_{color.upper()}", "x0": 0.1, "y0": 0.2, "x1": 0.9, "y1": 0.6}]

    register_ocr_engine("test_intool_reg_ocr", fake_ocr, version="1")

    @laceleaf.tool(columns={"down_page": int, "down_file": str, "hl_y0": float})
    def check_downstream_in_tool(row: laceleaf.Row) -> dict[str, Any]:
        c = row.cite(row["text"], field="text")
        assert c.page == 1
        assert c.file == "dual_intool.pdf"
        hl = c.highlights()
        assert len(hl) == 1
        return {
            "down_page": c.page,
            "down_file": c.file or "",
            "hl_y0": hl[0].y0,
            "cite": c,
        }

    try:
        with laceleaf.open(tmp_path / "intool.bucket", create=True) as b:
            b.add_files("files", [pdf_path, jpg_path])
            b.add_table(
                "boxes",
                [
                    {"bid": "pdf_top", "file": "dual_intool.pdf", "page": 1, "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 0.45},
                    {"bid": "pdf_bot", "file": "dual_intool.pdf", "page": 1, "x0": 0.0, "y0": 0.55, "x1": 1.0, "y1": 1.0},
                    {"bid": "img_bl", "file": "intool_photo.jpg", "page": None, "x0": 0.0, "y0": 0.5, "x1": 0.5, "y1": 1.0},
                ],
                key="bid",
            )

            # 1) Saved run exercises in-tool region.cite() resolution for both PDF & standalone image regions.
            layer = b.run(check_region_in_tool, over=b.regions("boxes"), into="reg_img_vecs", strict=True)
            rows = {r["bid"]: r for r in layer.rows()}
            assert rows["pdf_top"]["resolved_page"] == 1 and rows["pdf_top"]["resolved_file"] == "dual_intool.pdf"
            assert rows["pdf_bot"]["resolved_page"] == 1 and rows["pdf_bot"]["resolved_file"] == "dual_intool.pdf"
            assert rows["img_bl"]["resolved_page"] is None and rows["img_bl"]["resolved_file"] == "intool_photo.jpg"

            # 2) Image embedder via embedders.py (`similar(region, embedder=...)`) distinguishes same-page regions!
            top_reg = b.regions("boxes").filter("bid = 'pdf_top'").row(
                b.regions("boxes").filter("bid = 'pdf_top'").project("unit_ref").fetchone()[0]
            )
            bot_reg = b.regions("boxes").filter("bid = 'pdf_bot'").row(
                b.regions("boxes").filter("bid = 'pdf_bot'").project("unit_ref").fetchone()[0]
            )
            pdf_vecs = b["reg_img_vecs"].filter("resolved_page = 1")
            assert pdf_vecs.similar(top_reg, embedder=_mean_rgb, limit=2).rows()[0]["bid"] == "pdf_top"
            assert pdf_vecs.similar(bot_reg, embedder=_mean_rgb, limit=2).rows()[0]["bid"] == "pdf_bot"

            # 3) Downstream tool over region OCR rows resolves row.cite() page, file, and full-page highlights in-tool!
            pdf_boxes = b.regions("boxes").filter("page IS NOT NULL")
            b.run(laceleaf_tools.ocr_pages(engine="test_intool_reg_ocr", force=True, dpi=72), over=pdf_boxes, into="reg_ocr", strict=True)
            down = b.run(check_downstream_in_tool, over="reg_ocr", into="down_out", strict=True)
            drows = {r["bid"]: r for r in down.rows()}
            assert math.isclose(drows["pdf_top"]["hl_y0"], 0.0 + 0.2 * 0.45, abs_tol=1e-6)
            assert math.isclose(drows["pdf_bot"]["hl_y0"], 0.55 + 0.2 * 0.45, abs_tol=1e-6)
    finally:
        unregister_ocr_engine("test_intool_reg_ocr")


def test_region_ocr_exact_edge_included_and_near_edge_straddler_omitted(tmp_path: Path) -> None:
    """Blocker 1 (#10808): OCR line touching crop x1=0.500 is included verbatim; near-edge x1=0.501 is omitted from payload and grounding."""
    pdf_path = tmp_path / "edge_scan.pdf"
    pdf_path.write_bytes(_make_pdf_bytes(width=400.0, height=400.0, rects=[(0, 0, 400, 400, (0.98, 0.98, 0.98))]))

    def fake_edge_ocr(_image: Image.Image) -> list[dict[str, Any]]:
        return [
            {"text": "EXACT EDGE LINE $10.00", "x0": 0.10, "y0": 0.15, "x1": 0.500, "y1": 0.25},
            {"text": "STRADDLING BOUNDARY SECRET", "x0": 0.35, "y0": 0.30, "x1": 0.501, "y1": 0.40},
        ]

    seen_payloads: list[Any] = []

    def exact_edge_ext(_sys: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        seen_payloads.append(user_content)
        return found_fields({"amount": {"value": "$10.00", "quote": "EXACT EDGE LINE $10.00", "bbox": []}})

    def near_edge_straddle_ext(_sys: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        seen_payloads.append(user_content)
        return found_fields({"amount": {"value": "SECRET", "quote": "STRADDLING BOUNDARY SECRET", "bbox": []}})

    register_ocr_engine("test_exact_edge_ocr", fake_edge_ocr, version="1")
    laceleaf_tools.register_extractor("test_exact_edge_ext", exact_edge_ext, version="1")
    laceleaf_tools.register_extractor("test_near_edge_straddle_ext", near_edge_straddle_ext, version="1")
    try:
        with laceleaf.open(tmp_path / "edge_ocr.bucket", create=True) as b:
            b.add_files("files", [pdf_path])
            b.run(laceleaf_tools.ocr_pages(engine="test_exact_edge_ocr", force=True), over=b.pages("files"), into="page_text", strict=True)
            crop_sel = b.regions("files", box=(0.1, 0.1, 0.5, 0.5))

            # 1) Line exactly touching x1 == 0.500 is INCLUDED verbatim and grounded via ocr_match.
            out_edge = b.run(
                laceleaf_tools.extract(schema=AmountItem, source=b["page_text"], engine="test_exact_edge_ext"),
                over=crop_sel,
                into="ext_exact_edge",
                strict=True,
            ).rows()
            text_parts = [p["text"] for p in seen_payloads[0] if p.get("type") == "text"]
            assert text_parts == ["EXACT EDGE LINE $10.00"]
            assert "STRADDLING" not in text_parts[0]
            c_edge = b.read(out_edge[0]["cite"][0].ref)
            assert c_edge.meta == {"grounding": "ocr_match"}
            assert c_edge.highlights()[0].rect == (0.10, 0.15, 0.500, 0.25)

            # 2) Near-edge straddler (x1 == 0.501 against crop x1 == 0.500) is OMITTED from payload AND OCR grounding.
            seen_payloads.clear()
            out_near = b.run(
                laceleaf_tools.extract(schema=AmountItem, source=b["page_text"], engine="test_near_edge_straddle_ext"),
                over=crop_sel,
                into="ext_near_edge",
                strict=True,
            ).rows()
            text_parts_near = [p["text"] for p in seen_payloads[0] if p.get("type") == "text"]
            assert text_parts_near == ["EXACT EDGE LINE $10.00"]
            c_near = b.read(out_near[0]["cite"][0].ref)
            assert c_near.meta == {"grounding": "region", "attempted_quote": "STRADDLING BOUNDARY SECRET"}
            assert c_near.highlights()[0].rect == (0.1, 0.1, 0.5, 0.5)
    finally:
        unregister_ocr_engine("test_exact_edge_ocr")
        laceleaf_tools.unregister_extractor("test_exact_edge_ext")
        laceleaf_tools.unregister_extractor("test_near_edge_straddle_ext")


def test_region_cite_location_validation_image(tmp_path: Path) -> None:  # noqa: PLR0915
    """Blocker 2 (#10808): image Region.cite(location=...) / cite_location(...) and provenance checks strictly enforce region.box."""
    jpg_path = _make_exif_orientation6_jpeg(tmp_path / "loc_photo.jpg")

    with laceleaf.open(tmp_path / "cite_loc_img.bucket", create=True) as b:
        b.add_files("imgs", [jpg_path])
        img_region_sel = b.regions("imgs", box=(0.1, 0.1, 0.4, 0.4))

        # 1) Exact Codex repro: saved strict=True run over image region (0.1, 0.1, 0.4, 0.4)
        #    calling r.cite(location=laceleaf.Box(0.7, 0.7, 0.9, 0.9)) MUST raise invalid_argument!
        @laceleaf.tool(columns={"ok": str})
        def bad_img_cite_via_kw(region: laceleaf.Region) -> dict[str, Any]:
            return {"ok": "no", "cite": region.cite(location=laceleaf.Box(0.7, 0.7, 0.9, 0.9))}

        with pytest.raises(LaceleafError) as exc_kw:
            b.run(bad_img_cite_via_kw, over=img_region_sel, into="bad_img_kw", strict=True)
        assert exc_kw.value.code == "invalid_argument"

        # 2) Same repro via r.cite_location(laceleaf.Box(0.7, 0.7, 0.9, 0.9)) MUST raise invalid_argument!
        @laceleaf.tool(columns={"ok": str})
        def bad_img_cite_via_method(region: laceleaf.Region) -> dict[str, Any]:
            return {"ok": "no", "cite": region.cite_location(laceleaf.Box(0.7, 0.7, 0.9, 0.9))}

        with pytest.raises(LaceleafError) as exc_method:
            b.run(bad_img_cite_via_method, over=img_region_sel, into="bad_img_method", strict=True)
        assert exc_method.value.code == "invalid_argument"

        # 3) Near-edge outside Box (0.401 > 0.400) and wrong-page Box on image region raise invalid_argument.
        @laceleaf.tool(columns={"ok": str})
        def bad_img_near_edge(region: laceleaf.Region) -> dict[str, Any]:
            return {"ok": "no", "cite": region.cite(location=laceleaf.Box(0.1, 0.1, 0.401, 0.4))}

        with pytest.raises(LaceleafError) as exc_near:
            b.run(bad_img_near_edge, over=img_region_sel, into="bad_img_near", strict=True)
        assert exc_near.value.code == "invalid_argument"

        @laceleaf.tool(columns={"ok": str})
        def bad_img_box_with_page(region: laceleaf.Region) -> dict[str, Any]:
            return {"ok": "no", "cite": region.cite(location=laceleaf.Box(0.15, 0.15, 0.35, 0.35, page=1))}

        with pytest.raises(LaceleafError) as exc_img_page:
            b.run(bad_img_box_with_page, over=img_region_sel, into="bad_img_page", strict=True)
        assert exc_img_page.value.code == "invalid_argument"

        # 4) Contained full-image Box(0.15, 0.15, 0.35, 0.35) succeeds and preserves exact coordinates (no double-remap).
        @laceleaf.tool(columns={"ok": str})
        def good_img_contained_box(region: laceleaf.Region) -> dict[str, Any]:
            return {
                "ok": "yes",
                "cite": [
                    region.cite("via_kw", location=laceleaf.Box(0.15, 0.15, 0.35, 0.35), label="kw"),
                    region.cite_location(laceleaf.Box(0.15, 0.15, 0.35, 0.35), quote="via_method", label="method"),
                ],
            }

        good_img = b.run(good_img_contained_box, over=img_region_sel, into="good_img_box", strict=True).rows()
        cites_img = {c.label: b.read(c.ref) for c in good_img[0]["cite"]}
        assert cites_img["kw"].highlights()[0].rect == (0.15, 0.15, 0.35, 0.35)
        assert cites_img["method"].highlights()[0].rect == (0.15, 0.15, 0.35, 0.35)

        # 5) Image region rejects TextSpan and unsupported location shapes (WholeFile, WholeUnit, TimeRange).
        img_reg = img_region_sel.row(img_region_sel.project("unit_ref").fetchone()[0])
        assert isinstance(img_reg, laceleaf.Region)
        for bad_call in (
            lambda: img_reg.cite(location=laceleaf.TextSpan(0, 4)),
            lambda: img_reg.cite_location(laceleaf.TextSpan(0, 4)),
            lambda: img_reg.cite(start=0, end=4),
            lambda: img_reg.cite(location=laceleaf.WholeFile()),
            lambda: img_reg.cite_location(laceleaf.WholeFile()),
            lambda: img_reg.cite(location=WholeUnit()),
            lambda: img_reg.cite_location(WholeUnit()),
            lambda: img_reg.cite(location=laceleaf.TimeRange(0.0, 1.0)),
            lambda: img_reg.cite_location(laceleaf.TimeRange(0.0, 1.0)),
        ):
            with pytest.raises(LaceleafError) as exc_bad:
                bad_call()
            assert exc_bad.value.code == "invalid_argument"

        # 6) Hand-constructed out-of-region Citations (bypassing region.cite) are also rejected by saved strict=True provenance checks!
        img_file_uref = b["imgs"].project("unit_ref").fetchone()[0]
        outside_hand_cite = b.cite(img_file_uref, bbox=[0.7, 0.7, 0.9, 0.9])
        whole_hand_cite = b.cite(img_file_uref)

        @laceleaf.tool(columns={"ok": str})
        def bypass_outside_box(_region: laceleaf.Region) -> dict[str, Any]:
            return {"ok": "no", "cite": outside_hand_cite}

        @laceleaf.tool(columns={"ok": str})
        def bypass_whole_file(_region: laceleaf.Region) -> dict[str, Any]:
            return {"ok": "no", "cite": whole_hand_cite}

        with pytest.raises(LaceleafError) as exc_bypass_box:
            b.run(bypass_outside_box, over=img_region_sel, into="bypass_box_out", strict=True)
        assert exc_bypass_box.value.code == "citation_mismatch"

        with pytest.raises(LaceleafError) as exc_bypass_whole:
            b.run(bypass_whole_file, over=img_region_sel, into="bypass_whole_out", strict=True)
        assert exc_bypass_whole.value.code == "citation_mismatch"


def test_region_cite_location_validation_pdf(tmp_path: Path) -> None:
    """Blocker 2 (#10808): PDF Region.cite(location=...) / cite_location(...) strictly validate TextSpan pieces, Box bounds, and unsupported locations."""
    pdf_path = tmp_path / "loc_doc.pdf"
    pdf_path.write_bytes(
        _make_pdf_bytes(
            width=400.0,
            height=400.0,
            texts=[
                (30, 320, "LEFT_ONE", 14),
                (240, 320, "RIGHT_SECRET", 14),
                (30, 260, "LEFT_TWO", 14),
            ],
        )
    )

    with laceleaf.open(tmp_path / "cite_loc_pdf.bucket", create=True) as b:
        b.add_files("pdfs", [pdf_path])
        pdf_region_sel = b.regions("pdfs", box=(0.0, 0.0, 0.48, 1.0))
        pdf_reg = pdf_region_sel.row(pdf_region_sel.project("unit_ref").fetchone()[0])
        assert isinstance(pdf_reg, laceleaf.Region)

        page_unit = b.pages("pdfs").row(b.pages("pdfs").project("unit_ref").fetchone()[0])
        full_text = page_unit.text()
        s_left1 = full_text.index("LEFT_ONE")
        e_left1 = s_left1 + len("LEFT_ONE")
        s_right = full_text.index("RIGHT_SECRET")
        e_right = s_right + len("RIGHT_SECRET")
        s_left2 = full_text.index("LEFT_TWO")
        e_left2 = s_left2 + len("LEFT_TWO")

        mixed_pieces = tuple(sorted([(s_left1, e_left1), (s_right, e_right)]))
        inside_pieces = tuple(sorted([(s_left1, e_left1), (s_left2, e_left2)]))
        bridge_start = min(s_left1, s_right)
        bridge_end = max(e_left1, e_right)
        ws_idx = next(i for i, ch in enumerate(full_text) if ch.isspace())

        invalid_locs: list[Any] = [
            laceleaf.TextSpan(s_right, e_right, page=1),
            laceleaf.TextSpan(mixed_pieces[0][0], mixed_pieces[-1][1], page=1, spans=mixed_pieces),
            laceleaf.TextSpan(bridge_start, bridge_end, page=1),
            laceleaf.TextSpan(s_left1, e_left1, page=2),
            laceleaf.TextSpan(s_left1, s_left1, page=1),
            laceleaf.TextSpan(0, len(full_text) + 5, page=1),
            laceleaf.TextSpan(ws_idx, ws_idx + 1, page=1),
            laceleaf.Box(0.05, 0.05, 0.40, 0.40, page=2),
            laceleaf.Box(0.60, 0.10, 0.90, 0.40, page=1),
            laceleaf.WholeFile(),
            WholeUnit(),
            laceleaf.TimeRange(0.0, 1.0),
        ]
        for bad_loc in invalid_locs:
            with pytest.raises(LaceleafError) as exc_kw:
                pdf_reg.cite(location=bad_loc)
            assert exc_kw.value.code == "invalid_argument"
            with pytest.raises(LaceleafError) as exc_m:
                pdf_reg.cite_location(bad_loc)
            assert exc_m.value.code == "invalid_argument"

        # Single-piece and multi-piece TextSpan fully inside the PDF region succeed in a saved strict=True run!
        @laceleaf.tool(columns={"ok": str})
        def good_pdf_text_spans(region: laceleaf.Region) -> dict[str, Any]:
            single_loc = laceleaf.TextSpan(s_left1, e_left1, page=1)
            multi_loc = laceleaf.TextSpan(inside_pieces[0][0], inside_pieces[-1][1], page=1, spans=inside_pieces)
            return {
                "ok": "yes",
                "cite": [
                    region.cite(location=single_loc, label="single"),
                    region.cite_location(multi_loc, label="multi"),
                ],
            }

        good_pdf = b.run(good_pdf_text_spans, over=pdf_region_sel, into="good_pdf_spans", strict=True).rows()
        cites_pdf = {c.label: b.read(c.ref) for c in good_pdf[0]["cite"]}
        assert cites_pdf["single"].quote == "LEFT_ONE"
        assert cites_pdf["multi"].quote == "LEFT_ONE LEFT_TWO"
        for c_ok in cites_pdf.values():
            hl = c_ok.highlights()
            assert hl
            assert all(hb.x1 <= 0.48 + 1e-3 for hb in hl)
