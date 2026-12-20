"""Tests for opt-in `ocr_pages(auto_rotate=True)` orientation correction with `rapid-orientation`."""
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


def _make_pdf_with_rasters(
    path: Path,
    *,
    rasters: list[tuple[Image.Image, tuple[float, float, float, float]]],
    text_lines: list[str] | None = None,
    width: int = 612,
    height: int = 792,
) -> Path:
    """Write a single-page PDF containing embedded RGB rasters and optional selectable text."""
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
        ops = ["BT /F1 12 Tf 16 TL 54 730 Td"]
        for idx, line in enumerate(text_lines):
            if idx:
                ops.append("T*")
            ops.append(f"({_escape_pdf_text(line)}) Tj")
        ops.append("ET")
        stream_parts.append(" ".join(ops).encode("latin-1"))

    page_stream = b"\n".join(stream_parts)
    xobj_dict = f"/XObject << {' '.join(xobj_entries)} >>" if xobj_entries else ""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}]"
            f" /Resources << /Font << /F1 5 0 R >> {xobj_dict} >> /Contents 4 0 R >>"
        ).encode(),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(page_stream), page_stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        *image_objs,
    ]
    path.write_bytes(_build_pdf(objects))
    return path


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    if font_path.is_file():
        return ImageFont.truetype(str(font_path), size)
    return ImageFont.load_default(size=size)


def _render_asymmetric_page(angle_cw: int) -> Image.Image:
    """Create a scanned page with text anchored in the top-left corner, then rotated `angle_cw` degrees CW."""
    img = Image.new("RGB", (1200, 1600), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(44)
    # Place text strictly in the top-left quadrant (x in [70..720], y in [90..260]).
    draw.text((70, 90), "GLENDALE RECORD", fill=(0, 0, 0), font=font)
    draw.text((70, 175), "AWARD $4,000", fill=(0, 0, 0), font=font)
    if angle_cw == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if angle_cw == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if angle_cw == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def _render_rotated_table_raster(lines: list[str], *, angle_cw: int) -> Image.Image:
    """Create a crisp raster table with text at top-left, then rotated `angle_cw` degrees CW."""
    img = Image.new("RGB", (900, 360), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(42)
    draw.rectangle([6, 6, 893, 353], outline=(40, 40, 40), width=3)
    y = 48
    for line in lines:
        draw.text((48, y), line, fill=(0, 0, 0), font=font)
        y += 88
    if angle_cw == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if angle_cw == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if angle_cw == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def _box_min_luma(img: Image.Image, box: laceleaf.Box) -> int:
    w, h = img.size
    x0 = max(0, min(w - 1, int(box.x0 * w)))
    y0 = max(0, min(h - 1, int(box.y0 * h)))
    x1 = max(x0 + 1, min(w, int(box.x1 * w)))
    y1 = max(y0 + 1, min(h, int(box.y1 * h)))
    return int(np.asarray(img.convert("L"))[y0:y1, x0:x1].min())


def _box_mean_rgb(img: Image.Image, box: laceleaf.Box) -> np.ndarray:
    w, h = img.size
    x0 = max(0, min(w - 1, int(box.x0 * w)))
    y0 = max(0, min(h - 1, int(box.y0 * h)))
    x1 = max(x0 + 1, min(w, int(box.x1 * w)))
    y1 = max(y0 + 1, min(h, int(box.y1 * h)))
    return np.asarray(img.convert("RGB"), dtype=np.float64)[y0:y1, x0:x1].mean(axis=(0, 1))


def _extract_embedded_pngs(markup: str) -> list[Image.Image]:
    out: list[Image.Image] = []
    for match in _IMG_DATA_URI_RE.finditer(markup):
        raw = base64.b64decode(match.group(1))
        with Image.open(io.BytesIO(raw)) as im:
            out.append(im.convert("RGB"))
    return out


def _install_fake_rapid_orientation(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    calls: list[tuple[int, int]] | None = None,
) -> None:
    class FakeRapidOrientation:
        def __init__(self) -> None:
            pass

        def __call__(self, image: Any) -> tuple[str, float]:
            if calls is not None:
                calls.append(image.size)
            return label, 0.01

    monkeypatch.setattr(ocr_mod, "_rapid_orientation_classifier", functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__))
    monkeypatch.setitem(sys.modules, "rapid_orientation", SimpleNamespace(RapidOrientation=FakeRapidOrientation))


def test_ocr_pages_signature_and_auto_rotate_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sig = inspect.signature(laceleaf_tools.ocr_pages)
    assert "auto_rotate" in sig.parameters
    assert sig.parameters["auto_rotate"].default is False

    for invalid in ("yes", 1, 0, None, [True]):
        with pytest.raises(laceleaf.LaceleafError, match="auto_rotate") as exc:
            laceleaf_tools.ocr_pages(auto_rotate=invalid)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"

    # The tool turns the page upright, so any engine works with auto_rotate=True and gets the turned image.
    seen: list[tuple[int, int]] = []

    def plain_engine(image: Any) -> list[dict[str, Any]]:
        seen.append(image.size)
        return [{"text": "plain", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]

    _install_fake_rapid_orientation(monkeypatch, "90")
    laceleaf_tools.register_ocr_engine("test_plain_ori_ocr", plain_engine, version="1")
    try:
        assert laceleaf_tools.ocr_pages(engine="test_plain_ori_ocr", auto_rotate=True).settings is not None
        scan = _make_pdf_with_rasters(
            tmp_path / "scan.pdf",
            rasters=[(Image.new("RGB", (200, 200), color=(255, 255, 255)), (0, 0, 612, 792))],
        )
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [scan])
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_plain_ori_ocr", auto_rotate=True, dpi=72),
                into="ocr",
                strict=True,
            )
            assert b.sql("SELECT text FROM ocr").fetchall() == [("plain",)]
        assert seen == [(792, 612)]
    finally:
        laceleaf_tools.unregister_ocr_engine("test_plain_ori_ocr")


def test_auto_rotate_missing_dependency_and_disabled_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StubRapidOCR:
        def __init__(self, *, params: dict[str, Any] | None = None) -> None:
            pass

        def __call__(self, image: Any, **_kw: Any) -> Any:
            w, h = image.size
            return SimpleNamespace(
                boxes=[[(w * 0.1, h * 0.1), (w * 0.5, h * 0.1), (w * 0.5, h * 0.2), (w * 0.1, h * 0.2)]],
                txts=["UPRIGHT TEXT"],
            )

    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setattr(ocr_mod, "_rapid_orientation_classifier", functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=StubRapidOCR))
    monkeypatch.setitem(sys.modules, "rapid_orientation", None)

    scan = _make_pdf_with_rasters(
        tmp_path / "scan.pdf",
        rasters=[(Image.new("RGB", (300, 400), color=(255, 255, 255)), (0, 0, 612, 792))],
    )
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [scan])
        # auto_rotate=False MUST work without rapid_orientation installed.
        res_off = b.pages("docs").run(laceleaf_tools.ocr_pages(auto_rotate=False), into="ocr_off", strict=True)
        assert res_off.summary.processed == 1
        assert b.sql("SELECT text FROM ocr_off").fetchone()[0] == "UPRIGHT TEXT"

        # auto_rotate=True MUST fail fast at configure time with missing_dependency and a version-appropriate hint.
        with pytest.raises(laceleaf.LaceleafError) as exc:
            laceleaf_tools.ocr_pages(auto_rotate=True)
        assert exc.value.code == "missing_dependency"
        assert "rapid-orientation" in str(exc.value)
        if sys.version_info >= (3, 13):
            assert "pip install 'laceleaf[ocr]'" not in str(exc.value)
            assert "auto_rotate=False" in str(exc.value)
        else:
            assert "python -m pip install 'laceleaf[ocr]'" in str(exc.value)


def test_auto_rotate_missing_dependency_hints_by_python_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_mod, "_rapid_orientation_classifier", functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__))
    monkeypatch.setitem(sys.modules, "rapid_orientation", None)

    # Python 3.13+: must fail fast at configure time without suggesting pip install 'laceleaf[ocr]'.
    monkeypatch.setattr(sys, "version_info", (3, 13, 0, "final", 0))
    with pytest.raises(laceleaf.LaceleafError) as exc_313:
        laceleaf_tools.ocr_pages(auto_rotate=True)
    assert exc_313.value.code == "missing_dependency"
    msg_313 = str(exc_313.value)
    assert "rapid-orientation" in msg_313
    assert "3.13" in msg_313
    assert "auto_rotate=False" in msg_313
    assert "pip install 'laceleaf[ocr]'" not in msg_313

    # Python < 3.13: keeps the laceleaf[ocr] install hint.
    monkeypatch.setattr(sys, "version_info", (3, 12, 9, "final", 0))
    with pytest.raises(laceleaf.LaceleafError, match=r"python -m pip install 'laceleaf\[ocr\]'") as exc_312:
        laceleaf_tools.ocr_pages(auto_rotate=True)
    assert exc_312.value.code == "missing_dependency"

    # Direct tool invocation also fails fast before touching the page.
    scan = _make_pdf_with_rasters(
        tmp_path / "scan.pdf",
        rasters=[(Image.new("RGB", (200, 200), color=(255, 255, 255)), (0, 0, 612, 792))],
    )
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [scan])
        pages = b.pages("docs")
        page = pages.row(pages.rows()[0]["unit_ref"])
        with pytest.raises(laceleaf.LaceleafError) as exc_direct:
            ocr_mod._ocr_pages_tool.fn(page, auto_rotate=True)
        assert exc_direct.value.code == "missing_dependency"

    # Once rapid_orientation is present in sys.modules, configure-time validation succeeds.
    monkeypatch.setitem(sys.modules, "rapid_orientation", SimpleNamespace())
    assert laceleaf_tools.ocr_pages(auto_rotate=True).settings is not None


def test_auto_rotate_flag_participates_in_recipe_fingerprint_and_triggers_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ori_calls: list[tuple[int, int]] = []
    ocr_calls: list[tuple[int, int]] = []

    class StubRapidOCR:
        def __init__(self, *, params: dict[str, Any] | None = None) -> None:
            pass

        def __call__(self, image: Any, **_kw: Any) -> Any:
            w, h = image.size
            ocr_calls.append((w, h))
            text = "ROTATED RECOVERY" if ori_calls else "GARBLED SIDEWAYS"
            return SimpleNamespace(
                boxes=[[(w * 0.1, h * 0.1), (w * 0.6, h * 0.1), (w * 0.6, h * 0.2), (w * 0.1, h * 0.2)]],
                txts=[text],
            )

    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=StubRapidOCR))
    _install_fake_rapid_orientation(monkeypatch, "270", calls=ori_calls)

    t_off = laceleaf_tools.ocr_pages(auto_rotate=False)
    t_on = laceleaf_tools.ocr_pages(auto_rotate=True)
    assert recipe_tools.identity(t_off) != recipe_tools.identity(t_on)

    scan = _make_pdf_with_rasters(
        tmp_path / "sideways.pdf",
        rasters=[(Image.new("RGB", (300, 400), color=(255, 255, 255)), (0, 0, 612, 792))],
    )
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [scan])
        res_off = b.pages("docs").run(t_off, into="page_text", strict=True)
        assert res_off.summary.processed == 1
        assert b.sql("SELECT text FROM page_text").fetchone()[0] == "GARBLED SIDEWAYS"
        assert ori_calls == []

        # Toggling auto_rotate=False -> auto_rotate=True MUST invalidate and rerun the page.
        res_on = b.pages("docs").run(t_on, into="page_text", strict=True)
        assert res_on.summary.processed == 1
        assert res_on.summary.reused == 0
        assert b.sql("SELECT text FROM page_text").fetchone()[0] == "ROTATED RECOVERY"
        assert len(ori_calls) == 1
        # RapidOCR received the rotated (landscape) image after 270 -> ROTATE_270 transpose.
        assert ocr_calls[-1] == (ori_calls[0][1], ori_calls[0][0])


@pytest.mark.parametrize("angle_cw", [0, 90, 180, 270])
def test_auto_rotate_all_four_orientations_recover_text_and_exact_ink_highlights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, angle_cw: int,
) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    ori_calls: list[tuple[int, int]] = []
    _install_fake_rapid_orientation(monkeypatch, str(angle_cw), calls=ori_calls)

    scan_img = _render_asymmetric_page(angle_cw)
    page_w, page_h = (792, 612) if angle_cw in (90, 270) else (612, 792)
    pdf = _make_pdf_with_rasters(
        tmp_path / f"scan_{angle_cw}.pdf",
        rasters=[(scan_img, (0, 0, page_w, page_h))],
        width=page_w,
        height=page_h,
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is True

    with laceleaf.open(tmp_path / f"b_{angle_cw}", create=True) as b:
        b.add_files("scans", [pdf])
        b.pages("scans").run(
            laceleaf_tools.ocr_pages(auto_rotate=True, cpu_threads=2),
            into="ocr",
            strict=True,
        )
        text, method, lines = b.sql("SELECT text, method, lines FROM ocr").fetchone()
        assert method == "ocr:rapidocr"
        assert "4,000" in text
        assert len(ori_calls) == 1
        assert "\n".join(item["text"] for item in lines) == text

        @laceleaf.tool(columns={"amount": str})
        def extract_amount(row: laceleaf.Row) -> dict[str, Any]:
            return {"amount": "$4,000", "cite": row.cite("4,000", field="text")}

        b["ocr"].run(extract_amount, into="awards", strict=True)
        ev = b.read(b.sql("SELECT cite FROM awards").fetchone()[0])
        (box,) = ev.highlights()
        assert box.page == 1

        # Verify highlight box sits in the EXACT expected quadrant of the original unrotated page:
        # Upright text is in top-left (x < 0.65, y < 0.25):
        #   0° CW   -> top-left     (x < 0.65, y < 0.25)
        #   90° CW  -> top-right    (x > 0.75, y < 0.65)
        #   180° CW -> bottom-right (x > 0.35, y > 0.75)
        #   270° CW -> bottom-left  (x < 0.25, y > 0.35)
        if angle_cw == 0:
            assert box.x1 < 0.65 and box.y1 < 0.25
        elif angle_cw == 90:
            assert box.x0 > 0.75 and box.y1 < 0.65
        elif angle_cw == 180:
            assert box.x0 > 0.35 and box.y0 > 0.75
        elif angle_cw == 270:
            assert box.x1 < 0.25 and box.y0 > 0.35

        # Verify highlight lands directly on dark ink pixels of the original unrotated page!
        with Image.open(ev.page_image(dpi=150)) as raw_img:
            assert _box_min_luma(raw_img, box) < 80
            # Verify cite.show() tints that exact highlight region amber.
            view = ev.show(dpi=150)
            pngs = _extract_embedded_pngs(view.html)
            assert len(pngs) == 1
            raw_rgb = _box_mean_rgb(raw_img, box)
            hi_rgb = _box_mean_rgb(pngs[0], box)
            assert raw_rgb[2] - hi_rgb[2] > 20.0
            assert hi_rgb[0] - hi_rgb[2] > 20.0


@pytest.mark.parametrize("angle_cw", [180, 270])
def test_embedded_image_crop_auto_rotate_recovers_text_and_exact_ink_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, angle_cw: int,
) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")

    ori_calls: list[tuple[int, int]] = []
    _install_fake_rapid_orientation(monkeypatch, str(angle_cw), calls=ori_calls)

    raster = _render_rotated_table_raster(
        ["EXHIBIT SCHEDULE", "TOTAL AWARD $98,765"],
        angle_cw=angle_cw,
    )
    # Place raster in the lower-right/middle region of an upright digital PDF page.
    rect = (80, 180, 452, 180) if angle_cw == 180 else (350, 120, 180, 450)
    pdf = _make_pdf_with_rasters(
        tmp_path / f"embed_rot_{angle_cw}.pdf",
        text_lines=[
            "City of Glendale Attachment Cover Sheet",
            "Pursuant to our recent review, this cover sheet embeds a rotated exhibit table.",
            "All figures remain subject to final verification by the finance director.",
        ],
        rasters=[(raster, rect)],
    )
    assert pdf_page_ocr_gate(str(pdf), 1).needs_ocr is False

    with laceleaf.open(tmp_path / f"b_embed_{angle_cw}", create=True) as b:
        b.add_files("exhibits", [pdf])
        b.pages("exhibits").run(
            laceleaf_tools.ocr_pages(images=True, auto_rotate=True, cpu_threads=2),
            into="ocr",
            strict=True,
        )
        text, method, lines = b.sql("SELECT text, method, lines FROM ocr").fetchone()
        assert method == "embedded+ocr:rapidocr"
        assert "Attachment Cover Sheet" in text
        assert "98,765" in text
        assert len(ori_calls) == 1
        assert "\n".join(item["text"] for item in lines) == text

        @laceleaf.tool(columns={"amount": str})
        def pull(row: laceleaf.Row) -> dict[str, Any]:
            return {"amount": "$98,765", "cite": row.cite("98,765", field="text")}

        b["ocr"].run(pull, into="awards", strict=True)
        ev = b.read(b.sql("SELECT cite FROM awards").fetchone()[0])
        (box,) = ev.highlights()
        rx, ry, rw, rh = rect
        img_x0, img_x1 = rx / 612.0, (rx + rw) / 612.0
        img_y0, img_y1 = (792.0 - (ry + rh)) / 792.0, (792.0 - ry) / 792.0
        assert box.x0 >= img_x0 - 0.02 and box.x1 <= img_x1 + 0.02
        assert box.y0 >= img_y0 - 0.02 and box.y1 <= img_y1 + 0.02

        with Image.open(ev.page_image(dpi=150)) as raw_img:
            assert _box_min_luma(raw_img, box) < 80


def test_rapid_orientation_cached_per_thread_and_caps_cfg_path(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_cfgs: list[str] = []

    class FakeCfgOrientation:
        def __init__(self, *, cfg_path: str | Path | None = None) -> None:
            assert cfg_path is not None
            seen_cfgs.append(Path(cfg_path).read_text(encoding="utf-8"))

        def __call__(self, _image: Any) -> tuple[str, float]:
            return "0", 0.01

    monkeypatch.setattr(ocr_mod, "_rapid_orientation_classifier", functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapid_orientation", SimpleNamespace(RapidOrientation=FakeCfgOrientation))

    ori_a = ocr_mod._get_rapid_orientation(2)
    ori_b = ocr_mod._get_rapid_orientation(2)
    ori_c = ocr_mod._get_rapid_orientation(1)
    assert ori_a is ori_b
    assert ori_c is not ori_a
    assert len(seen_cfgs) == 2
    assert "intra_op_num_threads: 2" in seen_cfgs[0]
    assert "inter_op_num_threads: 1" in seen_cfgs[0]
    assert "intra_op_num_threads: 1" in seen_cfgs[1]


def test_embedded_crop_auto_rotate_takes_precedence_over_vertical_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr_sizes: list[tuple[int, int]] = []
    ori_sizes: list[tuple[int, int]] = []

    class StubRapidOCR:
        def __init__(self, *, params: dict[str, Any] | None = None) -> None:
            pass

        def __call__(self, image: Any, **_kw: Any) -> Any:
            w, h = image.size
            ocr_sizes.append((w, h))
            # Return a tall box even after rotation; auto_rotate=True must NOT trigger extra 90/270 retries.
            return SimpleNamespace(
                boxes=[[(w * 0.2, h * 0.1), (w * 0.3, h * 0.1), (w * 0.3, h * 0.8), (w * 0.2, h * 0.8)]],
                txts=["ROTATED TABLE $12,345"],
                scores=[0.99],
            )

    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=StubRapidOCR))
    _install_fake_rapid_orientation(monkeypatch, "270", calls=ori_sizes)

    pdf = _make_pdf_with_rasters(
        tmp_path / "embed_single_call.pdf",
        text_lines=[
            "City of Glendale Procurement Cover Sheet",
            "Pursuant to our recent review, this cover sheet embeds a sideways exhibit table.",
            "All figures remain subject to final verification by the finance director.",
        ],
        rasters=[(Image.new("RGB", (320, 800), color=(240, 240, 240)), (350, 120, 180, 450))],
    )
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.pages("docs").run(
            laceleaf_tools.ocr_pages(images=True, auto_rotate=True, cpu_threads=2),
            into="ocr",
            strict=True,
        )
        text = b.sql("SELECT text FROM ocr").fetchone()[0]
        assert "ROTATED TABLE $12,345" in text
        assert len(ori_sizes) == 1
        assert len(ocr_sizes) == 1
        assert ocr_sizes[0] == (ori_sizes[0][1], ori_sizes[0][0])


def test_auto_rotate_custom_engine_without_rapid_orientation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_mod, "_rapid_orientation_classifier", functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__))
    monkeypatch.setitem(sys.modules, "rapid_orientation", None)

    # Built-in rapidocr still fails fast with missing_dependency when rapid_orientation is missing.
    with pytest.raises(laceleaf.LaceleafError) as exc_builtin:
        laceleaf_tools.ocr_pages(engine="rapidocr", auto_rotate=True)
    assert exc_builtin.value.code == "missing_dependency"

    plain_calls: list[tuple[int, int]] = []
    opt_calls: list[tuple[tuple[int, int], bool]] = []

    def plain_custom(image: Any) -> list[dict[str, Any]]:
        plain_calls.append(image.size)
        # Return a tall box to also verify embedded-image mode skips 90/270 retries when auto_rotate=True.
        return [{"text": "PLAIN CUSTOM", "x0": 0.2, "y0": 0.1, "x1": 0.3, "y1": 0.8}]

    def opt_custom(image: Any, *, auto_rotate: bool = False) -> list[dict[str, Any]]:
        opt_calls.append((image.size, auto_rotate))
        return [{"text": f"OPT auto={auto_rotate}", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]

    laceleaf_tools.register_ocr_engine("test_custom_no_opt_ori", plain_custom, version="1")
    laceleaf_tools.register_ocr_engine("test_custom_with_opt_ori", opt_custom, version="1")
    try:
        scan = _make_pdf_with_rasters(
            tmp_path / "scan.pdf",
            rasters=[(Image.new("RGB", (200, 300), color=(255, 255, 255)), (0, 0, 612, 792))],
        )
        embed = _make_pdf_with_rasters(
            tmp_path / "embed.pdf",
            text_lines=[
                "Cover Sheet With Embedded Vertical Exhibit",
                "This page has enough selectable text to pass the OCR gate cleanly.",
            ],
            rasters=[(Image.new("RGB", (240, 600), color=(240, 240, 240)), (350, 120, 180, 450))],
        )
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("scans", [scan])
            b.add_files("embeds", [embed])

            b.pages("scans").run(
                laceleaf_tools.ocr_pages(engine="test_custom_no_opt_ori", auto_rotate=True, dpi=72),
                into="ocr_plain",
                strict=True,
            )
            assert b.sql("SELECT text, rotation FROM ocr_plain").fetchall() == [("PLAIN CUSTOM", 0)]
            assert plain_calls == [(612, 792)]

            # Embedded raster with images=True, auto_rotate=True makes exactly one engine call (no 90/270 retries).
            plain_calls.clear()
            b.pages("embeds").run(
                laceleaf_tools.ocr_pages(engine="test_custom_no_opt_ori", images=True, auto_rotate=True, dpi=72),
                into="ocr_embed",
                strict=True,
            )
            assert "PLAIN CUSTOM" in b.sql("SELECT text FROM ocr_embed").fetchone()[0]
            assert len(plain_calls) == 1

            # Custom engine declaring auto_rotate receives auto_rotate=True and reports rotation=0.
            b.pages("scans").run(
                laceleaf_tools.ocr_pages(engine="test_custom_with_opt_ori", auto_rotate=True, dpi=72),
                into="ocr_opt_on",
                strict=True,
            )
            assert b.sql("SELECT text, rotation FROM ocr_opt_on").fetchall() == [("OPT auto=True", 0)]
            assert opt_calls == [((612, 792), True)]

            # With auto_rotate=False, auto_rotate=False is forwarded.
            opt_calls.clear()
            b.pages("scans").run(
                laceleaf_tools.ocr_pages(engine="test_custom_with_opt_ori", auto_rotate=False, dpi=72),
                into="ocr_opt_off",
                strict=True,
            )
            assert b.sql("SELECT text, rotation FROM ocr_opt_off").fetchall() == [("OPT auto=False", 0)]
            assert opt_calls == [((612, 792), False)]
    finally:
        laceleaf_tools.unregister_ocr_engine("test_custom_no_opt_ori")
        laceleaf_tools.unregister_ocr_engine("test_custom_with_opt_ori")


def test_auto_rotate_explicitly_passed_to_default_true_custom_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[int, int], bool]] = []

    def default_true_engine(image: Any, *, auto_rotate: bool = True) -> list[dict[str, Any]]:
        calls.append((image.size, auto_rotate))
        return [{"text": f"DEFAULT_TRUE auto={auto_rotate}", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]

    laceleaf_tools.register_ocr_engine("test_default_true_ori", default_true_engine, version="1")
    try:
        scan = _make_pdf_with_rasters(
            tmp_path / "scan.pdf",
            rasters=[(Image.new("RGB", (200, 300), color=(255, 255, 255)), (0, 0, 612, 792))],
        )
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("scans", [scan])

            # 1. Without rapid_orientation: auto_rotate=False explicitly passes False (overriding default True).
            monkeypatch.setattr(
                ocr_mod,
                "_rapid_orientation_classifier",
                functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__),
            )
            monkeypatch.setitem(sys.modules, "rapid_orientation", None)
            b.pages("scans").run(
                laceleaf_tools.ocr_pages(engine="test_default_true_ori", auto_rotate=False, dpi=72),
                into="ocr_off",
                strict=True,
            )
            assert b.sql("SELECT text, rotation FROM ocr_off").fetchall() == [("DEFAULT_TRUE auto=False", 0)]
            assert calls == [((612, 792), False)]

            # 2. Without rapid_orientation: auto_rotate=True passes auto_rotate=True to the engine.
            calls.clear()
            b.pages("scans").run(
                laceleaf_tools.ocr_pages(engine="test_default_true_ori", auto_rotate=True, dpi=72),
                into="ocr_engine_on",
                strict=True,
            )
            assert b.sql("SELECT text, rotation FROM ocr_engine_on").fetchall() == [("DEFAULT_TRUE auto=True", 0)]
            assert calls == [((612, 792), True)]

            # 3. With rapid_orientation available: Laceleaf rotates externally and passes auto_rotate=False
            #    so a default-True engine does not double-rotate.
            calls.clear()
            ori_calls: list[tuple[int, int]] = []
            monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
            _install_fake_rapid_orientation(monkeypatch, "90", calls=ori_calls)
            b.pages("scans").run(
                laceleaf_tools.ocr_pages(engine="test_default_true_ori", auto_rotate=True, dpi=72),
                into="ocr_ext_on",
                strict=True,
            )
            assert b.sql("SELECT text, rotation FROM ocr_ext_on").fetchall() == [("DEFAULT_TRUE auto=False", 90)]
            assert ori_calls == [(612, 792)]
            assert calls == [((792, 612), False)]

            # 4. With rapid_orientation available and auto_rotate=False: skips external rotation and passes False.
            calls.clear()
            ori_calls.clear()
            b.pages("scans").run(
                laceleaf_tools.ocr_pages(engine="test_default_true_ori", auto_rotate=False, dpi=72),
                into="ocr_ext_off",
                strict=True,
            )
            assert b.sql("SELECT text, rotation FROM ocr_ext_off").fetchall() == [("DEFAULT_TRUE auto=False", 0)]
            assert ori_calls == []
            assert calls == [((612, 792), False)]
    finally:
        laceleaf_tools.unregister_ocr_engine("test_default_true_ori")
