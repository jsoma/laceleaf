"""A custom OCR engine is `fn(image, **opts) -> lines`; the tool maps its boxes back onto the page."""
from __future__ import annotations

import functools
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from conftest import pdf_bytes
from PIL import Image, ImageDraw, ImageFont

import laceleaf
import laceleaf_tools
from laceleaf.media.blobs import render_pdf_page_image

ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")

DPI = 72
# One black bar, wider than tall, off-centre, on an otherwise blank page with no text layer.
BAR = b"0 g 100 600 160 40 re f"
# Two asymmetric black bars on an otherwise blank page with no text layer:
# a wider upper-left bar and a narrower right-lower bar so every rotation is unambiguous.
TWO_BARS = b"0 g 80 620 140 36 re f 260 600 90 30 re f"


def _ink_boxes_split(image: Image.Image) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Return the normalized boxes of the two separate dark bars on `image` via connected components."""
    mask = np.asarray(image.convert("L")) < 128
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes: list[tuple[float, float, float, float]] = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist(), strict=True):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        min_x = max_x = sx
        min_y = max_y = sy
        while stack:
            cy, cx = stack.pop()
            min_x = min(min_x, cx)
            max_x = max(max_x, cx)
            min_y = min(min_y, cy)
            max_y = max(max_y, cy)
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        boxes.append((min_x / w, min_y / h, (max_x + 1) / w, (max_y + 1) / h))
    assert len(boxes) == 2, f"expected 2 dark bars, found {len(boxes)}"
    # Identify bars uniquely by normalized area (bar A is 140*36=5040, bar B is 90*30=2700), invariant under rotation.
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes[0], boxes[1]


def _box_min_luma(image: Image.Image, box: dict[str, Any]) -> int:
    w, h = image.size
    x0 = max(0, min(w - 1, int(box["x0"] * w)))
    y0 = max(0, min(h - 1, int(box["y0"] * h)))
    x1 = max(x0 + 1, min(w, int(box["x1"] * w)))
    y1 = max(y0 + 1, min(h, int(box["y1"] * h)))
    return int(np.asarray(image.convert("L"))[y0:y1, x0:x1].min())


def _load_test_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    if font_path.is_file():
        return ImageFont.truetype(str(font_path), size)
    return ImageFont.load_default(size=size)


def _ink_box(image: Image.Image) -> tuple[float, float, float, float]:
    """The normalized box around the dark pixels of `image`."""
    dark = np.argwhere(np.asarray(image.convert("L")) < 128)
    (y0, x0), (y1, x1) = dark.min(axis=0), dark.max(axis=0) + 1
    w, h = image.size
    return x0 / w, y0 / h, x1 / w, y1 / h


def _fake_orientation(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    monkeypatch.setattr(
        ocr_mod, "_rapid_orientation_classifier", functools.cache(ocr_mod._rapid_orientation_classifier.__wrapped__)
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "rapid_orientation", SimpleNamespace(RapidOrientation=lambda: lambda _image: (label, 0.9)),
    )


@pytest.fixture
def ink_engine():
    seen: list[tuple[int, int]] = []

    def engine(image: Image.Image, **_opts: Any) -> list[dict[str, Any]]:
        seen.append(image.size)
        x0, y0, x1, y1 = _ink_box(image)
        return [{"text": "BAR", "x0": x0, "y0": y0, "x1": x1, "y1": y1}]

    laceleaf_tools.register_ocr_engine("test_contract_ink", engine, version="1")
    yield seen
    laceleaf_tools.unregister_ocr_engine("test_contract_ink")


@pytest.mark.parametrize("label", ["0", "90", "180", "270"])
@pytest.mark.parametrize("rotate", [0, 90])
def test_custom_engine_boxes_map_back_to_page_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ink_engine: list[tuple[int, int]], rotate: int, label: str,
) -> None:
    pdf = tmp_path / "bar.pdf"
    pdf.write_bytes(pdf_bytes([BAR], rotate=rotate))
    page_image = render_pdf_page_image(str(pdf), 1, DPI)
    expected = _ink_box(page_image)
    auto_rotate = label != "0"
    if auto_rotate:
        _fake_orientation(monkeypatch, label)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.pages("docs").run(
            laceleaf_tools.ocr_pages(engine="test_contract_ink", dpi=DPI, auto_rotate=auto_rotate),
            into="ocr",
            strict=True,
        )
        text, method, lines, words, cite = b.sql("SELECT text, method, lines, words, cite FROM ocr").fetchone()
        assert (text, method) == ("BAR", "ocr:test_contract_ink")
        (line,) = lines
        assert words == []
        got = (line["x0"], line["y0"], line["x1"], line["y1"])
        assert got == pytest.approx(expected, abs=1e-4)
        ev = b.read(cite)
        assert ev.bbox == pytest.approx(expected, abs=1e-4)
        assert (ev.location.width, ev.location.height) == ((792.0, 612.0) if rotate == 90 else (612.0, 792.0))

    # The engine saw the page turned upright by the label's angle: a quarter turn swaps width and height.
    (size,) = ink_engine
    assert size == (page_image.size[::-1] if label in ("90", "270") else page_image.size)


def test_custom_engine_on_region_gets_the_crop_and_boxes_map_to_the_page(
    tmp_path: Path, ink_engine: list[tuple[int, int]],
) -> None:
    pdf = tmp_path / "bar.pdf"
    pdf.write_bytes(pdf_bytes([BAR], rotate=90))
    expected = _ink_box(render_pdf_page_image(str(pdf), 1, DPI))
    region_box = (expected[0] - 0.05, expected[1] - 0.05, expected[2] + 0.05, expected[3] + 0.05)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.run(
            laceleaf_tools.ocr_pages(engine="test_contract_ink", dpi=DPI, force=True),
            over=b.regions("docs", box=region_box),
            into="ocr",
            strict=True,
        )
        (line,) = b.sql("SELECT lines FROM ocr").fetchone()[0]
        got = (line["x0"], line["y0"], line["x1"], line["y1"])
        # Within a pixel of the bar: the crop snaps the region to whole pixels.
        assert got == pytest.approx(expected, abs=1.5 / 612)

    (size,) = ink_engine
    assert size[0] < 0.4 * 792 and size[1] < 0.4 * 612


def test_engine_with_the_old_path_and_page_signature_is_refused() -> None:
    def old_engine(path: str, page: int) -> str:
        return ""

    with pytest.raises(laceleaf.LaceleafError, match="must take \\(image, \\*\\*opts\\)") as exc:
        laceleaf_tools.register_ocr_engine("test_contract_old", old_engine)
    assert exc.value.code == "invalid_argument"
    assert "test_contract_old" not in laceleaf_tools.ocr_engines()


@pytest.mark.parametrize("option", ["lang", "cpu_threads"])
def test_engine_requiring_an_option_without_a_default_is_refused(option: str) -> None:
    ns: dict[str, Any] = {}
    exec(f"def engine(image, *, {option}): return []", ns)

    with pytest.raises(laceleaf.LaceleafError, match=f"it also requires {option}") as exc:
        laceleaf_tools.register_ocr_engine("test_contract_required_option", ns["engine"])
    assert exc.value.code == "invalid_argument"
    assert "test_contract_required_option" not in laceleaf_tools.ocr_engines()


def test_engine_with_optional_options_gets_the_configured_values(tmp_path: Path) -> None:
    seen: list[tuple[str | None, int | None]] = []

    def engine(image: Image.Image, *, lang: str | None = None, cpu_threads: int | None = None) -> list[dict[str, Any]]:
        seen.append((lang, cpu_threads))
        return [{"text": "BAR", "x0": 0.1, "y0": 0.1, "x1": 0.3, "y1": 0.2}]

    laceleaf_tools.register_ocr_engine("test_contract_options", engine, version="1")
    try:
        pdf = tmp_path / "bar.pdf"
        pdf.write_bytes(pdf_bytes([BAR]))
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_contract_options", dpi=DPI, lang="fr", cpu_threads=2),
                into="with_opts",
                strict=True,
            )
            b.pages("docs").run(laceleaf_tools.ocr_pages(engine="test_contract_options", dpi=DPI), into="defaults", strict=True)
            assert b.sql("SELECT text FROM with_opts").fetchone() == ("BAR",)
    finally:
        laceleaf_tools.unregister_ocr_engine("test_contract_options")
    assert seen == [("fr", 2), (None, None)]


@pytest.fixture
def ink_words_engine():
    def engine(image: Image.Image, **_opts: Any) -> list[dict[str, Any]]:
        bar_a, bar_b = _ink_boxes_split(image)
        ux0 = min(bar_a[0], bar_b[0])
        uy0 = min(bar_a[1], bar_b[1])
        ux1 = max(bar_a[2], bar_b[2])
        uy1 = max(bar_a[3], bar_b[3])
        return [
            {
                "text": "WIDE NARROW",
                "x0": ux0,
                "y0": uy0,
                "x1": ux1,
                "y1": uy1,
                "words": [
                    {"text": "WIDE", "x0": bar_a[0], "y0": bar_a[1], "x1": bar_a[2], "y1": bar_a[3]},
                    {"text": "NARROW", "x0": bar_b[0], "y0": bar_b[1], "x1": bar_b[2], "y1": bar_b[3]},
                ],
            }
        ]

    laceleaf_tools.register_ocr_engine("test_contract_ink_words", engine, version="1")
    yield
    laceleaf_tools.unregister_ocr_engine("test_contract_ink_words")


@pytest.mark.parametrize("label", ["0", "90", "180", "270"])
@pytest.mark.parametrize("rotate", [0, 90])
def test_custom_engine_word_boxes_map_back_to_page_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ink_words_engine: None, rotate: int, label: str,
) -> None:
    pdf = tmp_path / "two_bars.pdf"
    pdf.write_bytes(pdf_bytes([TWO_BARS], rotate=rotate))
    page_image = render_pdf_page_image(str(pdf), 1, DPI)
    expected_wide, expected_narrow = _ink_boxes_split(page_image)
    expected_union = (
        min(expected_wide[0], expected_narrow[0]),
        min(expected_wide[1], expected_narrow[1]),
        max(expected_wide[2], expected_narrow[2]),
        max(expected_wide[3], expected_narrow[3]),
    )
    auto_rotate = label != "0"
    if auto_rotate:
        _fake_orientation(monkeypatch, label)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.pages("docs").run(
            laceleaf_tools.ocr_pages(engine="test_contract_ink_words", dpi=DPI, auto_rotate=auto_rotate),
            into="ocr",
            strict=True,
        )
        text, method, lines, words = b.sql("SELECT text, method, lines, words FROM ocr").fetchone()
        assert (text, method) == ("WIDE NARROW", "ocr:test_contract_ink_words")
        (line,) = lines
        assert set(line) == {"text", "x0", "y0", "x1", "y1"}
        assert (line["x0"], line["y0"], line["x1"], line["y1"]) == pytest.approx(expected_union, abs=1e-4)
        assert [w["text"] for w in words] == ["WIDE", "NARROW"]
        by_text = {w["text"]: w for w in words}
        assert (
            by_text["WIDE"]["x0"], by_text["WIDE"]["y0"], by_text["WIDE"]["x1"], by_text["WIDE"]["y1"]
        ) == pytest.approx(expected_wide, abs=1e-4)
        assert (
            by_text["NARROW"]["x0"], by_text["NARROW"]["y0"], by_text["NARROW"]["x1"], by_text["NARROW"]["y1"]
        ) == pytest.approx(expected_narrow, abs=1e-4)


@pytest.mark.parametrize("label", ["0", "90"])
def test_custom_engine_word_boxes_on_region_crop_on_rotated_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ink_words_engine: None, label: str,
) -> None:
    pdf = tmp_path / "two_bars_rot90.pdf"
    pdf.write_bytes(pdf_bytes([TWO_BARS], rotate=90))
    page_image = render_pdf_page_image(str(pdf), 1, DPI)
    expected_wide, expected_narrow = _ink_boxes_split(page_image)
    region_box = (
        min(expected_wide[0], expected_narrow[0]) - 0.05,
        min(expected_wide[1], expected_narrow[1]) - 0.05,
        max(expected_wide[2], expected_narrow[2]) + 0.05,
        max(expected_wide[3], expected_narrow[3]) + 0.05,
    )
    auto_rotate = label != "0"
    if auto_rotate:
        _fake_orientation(monkeypatch, label)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.run(
            laceleaf_tools.ocr_pages(engine="test_contract_ink_words", dpi=DPI, force=True, auto_rotate=auto_rotate),
            over=b.regions("docs", box=region_box),
            into="ocr",
            strict=True,
        )
        lines, words = b.sql("SELECT lines, words FROM ocr").fetchone()
        assert len(lines) == 1
        assert set(lines[0]) == {"text", "x0", "y0", "x1", "y1"}
        assert [w["text"] for w in words] == ["WIDE", "NARROW"]
        by_text = {w["text"]: w for w in words}
        assert (
            by_text["WIDE"]["x0"], by_text["WIDE"]["y0"], by_text["WIDE"]["x1"], by_text["WIDE"]["y1"]
        ) == pytest.approx(expected_wide, abs=1.5 / 612)
        assert (
            by_text["NARROW"]["x0"], by_text["NARROW"]["y0"], by_text["NARROW"]["x1"], by_text["NARROW"]["y1"]
        ) == pytest.approx(expected_narrow, abs=1.5 / 612)


def test_custom_engine_word_boxes_on_embedded_image_crop_and_auto_rotate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ink_words_engine: None,
) -> None:
    from test_ocr_orientation import _make_pdf_with_rasters

    # Create a raster with two distinct dark bars (wide upper-left, narrow right-lower), rotated 90° CW.
    raster = Image.new("RGB", (400, 200), "white")
    draw = ImageDraw.Draw(raster)
    draw.rectangle([30, 30, 170, 80], fill="black")    # area 140*50 = 7000 (WIDE)
    draw.rectangle([240, 110, 330, 150], fill="black")  # area 90*40 = 3600 (NARROW)
    rot_raster = raster.transpose(Image.Transpose.ROTATE_270)
    rect = (320, 140, 200, 400)

    pdf = _make_pdf_with_rasters(
        tmp_path / "embed_words.pdf",
        text_lines=[
            "City of Glendale Cover Letter",
            "This digital page embeds a rotated exhibit image containing two markers.",
        ],
        rasters=[(rot_raster, rect)],
    )
    _fake_orientation(monkeypatch, "90")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        b.pages("docs").run(
            laceleaf_tools.ocr_pages(engine="test_contract_ink_words", dpi=DPI, images=True, auto_rotate=True),
            into="ocr",
            strict=True,
        )
        method, lines, words = b.sql("SELECT method, lines, words FROM ocr").fetchone()
        assert method == "embedded+ocr:test_contract_ink_words"
        assert all(set(ln) == {"text", "x0", "y0", "x1", "y1"} for ln in lines)
        assert [w["text"] for w in words] == ["WIDE", "NARROW"]
        # Both word boxes must sit inside the embedded raster rect on the full page and land on dark ink.
        rx, ry, rw, rh = rect
        img_x0, img_x1 = rx / 612.0, (rx + rw) / 612.0
        img_y0, img_y1 = (792.0 - (ry + rh)) / 792.0, (792.0 - ry) / 792.0
        page_img = render_pdf_page_image(str(pdf), 1, DPI)
        for wb in words:
            assert img_x0 - 0.01 <= wb["x0"] < wb["x1"] <= img_x1 + 0.01
            assert img_y0 - 0.01 <= wb["y0"] < wb["y1"] <= img_y1 + 0.01
            assert _box_min_luma(page_img, wb) < 80


@pytest.mark.parametrize(
    "bad_words",
    [
        "not-a-list",
        None,
        ["not-a-dict"],
        [{"text": 123, "x0": 0.1, "y0": 0.1, "x1": 0.2, "y1": 0.2}],
        [{"text": "bool", "x0": True, "y0": 0.1, "x1": 0.2, "y1": 0.2}],
        [{"text": "inverted", "x0": 0.5, "y0": 0.1, "x1": 0.2, "y1": 0.2}],
        [{"text": "oob", "x0": -0.1, "y0": 0.1, "x1": 0.2, "y1": 0.2}],
        [{"text": "nan", "x0": float("nan"), "y0": 0.1, "x1": 0.2, "y1": 0.2}],
    ],
)
def test_custom_engine_malformed_words_rejected(tmp_path: Path, bad_words: Any) -> None:
    def bad_engine(_image: Image.Image) -> list[dict[str, Any]]:
        return [{"text": "LINE", "x0": 0.1, "y0": 0.1, "x1": 0.8, "y1": 0.2, "words": bad_words}]

    laceleaf_tools.register_ocr_engine("test_contract_bad_words", bad_engine, version="1")
    try:
        pdf = tmp_path / "bar.pdf"
        pdf.write_bytes(pdf_bytes([BAR]))
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            with pytest.raises(laceleaf.LaceleafError) as exc:
                b.pages("docs").run(
                    laceleaf_tools.ocr_pages(engine="test_contract_bad_words", dpi=DPI),
                    into="ocr",
                    strict=True,
                )
            assert exc.value.code == "invalid_result"
    finally:
        laceleaf_tools.unregister_ocr_engine("test_contract_bad_words")


def _make_invoice_scan_image() -> Image.Image:
    img = Image.new("RGB", (1600, 500), "white")
    draw = ImageDraw.Draw(img)
    draw.text(
        (80, 140),
        "Balance due: $125.00     Invoice total: $450.00",
        fill="black",
        font=_load_test_font(40),
    )
    return img


def _assert_expected_words(
    words: list[dict[str, Any]],
    image: Image.Image,
    tokens: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    assert isinstance(words, list) and len(words) >= len(tokens)
    by_text = {w["text"]: w for w in words}
    for tok in tokens:
        assert tok in by_text, f"missing word {tok!r} in {[w['text'] for w in words]}"
        wb = by_text[tok]
        assert 0.0 <= wb["x0"] < wb["x1"] <= 1.0
        assert 0.0 <= wb["y0"] < wb["y1"] <= 1.0
        assert _box_min_luma(image, wb) < 80
    return by_text


def test_real_rapidocr_word_boxes_upright_rotated_90_and_read_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    from conftest import make_pdf

    upright_img = _make_invoice_scan_image()
    upright_pdf = tmp_path / "invoice_upright.pdf"
    upright_img.save(upright_pdf, "PDF", resolution=150.0)

    # Rotate 90° CW (PIL ROTATE_270) so `auto_rotate=True` with label "90" turns it 90° CCW back upright.
    rotated_img = upright_img.transpose(Image.Transpose.ROTATE_270)
    rotated_pdf = tmp_path / "invoice_rot90.pdf"
    rotated_img.save(rotated_pdf, "PDF", resolution=150.0)

    expected_tokens = ("Balance", "due:", "$125.00", "Invoice", "total:", "$450.00")

    # 1. Upright scanned PDF via ocr_pages + read_pages
    memo_pdf = make_pdf(tmp_path / "memo.pdf", ["Standard embedded cover memo text for testing."])
    with laceleaf.open(tmp_path / "b_up", create=True) as b:
        b.add_files("files", [memo_pdf, upright_pdf], root=tmp_path)
        laceleaf_tools.read_pages(b, ocr="rapidocr")
        b.pages(b["page_text_pending"]).run(
            laceleaf_tools.ocr_pages(cpu_threads=2),
            into="page_text_ocr",
            strict=True,
        )

        # Verify read_pages view exposes `words` on both embedded and OCR rows.
        by_file = {r["file"]: r for r in b["page_text"].rows()}
        assert (by_file["memo.pdf"]["method"], by_file["memo.pdf"]["lines"]) == ("embedded", None)
        memo_words = by_file["memo.pdf"]["words"]
        assert isinstance(memo_words, list)
        assert [w["text"] for w in memo_words] == [
            "Standard", "embedded", "cover", "memo", "text", "for", "testing.",
        ]
        for wb in memo_words:
            assert 0.0 <= wb["x0"] < wb["x1"] <= 1.0
            assert 0.0 <= wb["y0"] < wb["y1"] <= 1.0

        ocr_row = by_file["invoice_upright.pdf"]
        assert ocr_row["method"] == "ocr:rapidocr"
        up_words = ocr_row["words"]
        up_by_text = _assert_expected_words(up_words, upright_img, expected_tokens)

        # Spatial ordering in upright [0, 1] coordinates.
        assert up_by_text["Balance"]["x1"] < up_by_text["due:"]["x0"]
        assert up_by_text["$125.00"]["x1"] < up_by_text["Invoice"]["x0"]
        assert up_by_text["total:"]["x1"] < up_by_text["$450.00"]["x0"]

        # Typed DuckDB unnest(words) queryability.
        unnested = b.sql(
            "SELECT w.text, w.x0, w.y0, w.x1, w.y1 FROM page_text_ocr, unnest(words) AS t(w)"
        ).fetchall()
        assert len(unnested) == len(up_words)

    # 2. 90° CW rotated scanned PDF with auto_rotate=True: word boxes map back to original rotated page coords.
    _fake_orientation(monkeypatch, "90")
    with laceleaf.open(tmp_path / "b_rot", create=True) as b:
        b.add_files("scans", [rotated_pdf], root=tmp_path)
        b.pages("scans").run(
            laceleaf_tools.ocr_pages(auto_rotate=True, cpu_threads=2),
            into="ocr_rot",
            strict=True,
        )
        rot_lines, rot_words = b.sql("SELECT lines, words FROM ocr_rot").fetchone()
        assert all(set(ln) == {"text", "x0", "y0", "x1", "y1"} for ln in rot_lines)
        rot_by_text = _assert_expected_words(rot_words, rotated_img, expected_tokens)
        for tok in expected_tokens:
            rb, ub = rot_by_text[tok], up_by_text[tok]
            # Expected inverse-rotation of upright box for rot=90: (1 - y1, x0, 1 - y0, x1)
            expected_rot = (1.0 - ub["y1"], ub["x0"], 1.0 - ub["y0"], ub["x1"])
            assert (rb["x0"], rb["y0"], rb["x1"], rb["y1"]) == pytest.approx(expected_rot, abs=0.02)

        # On a 90° CW rotated page, left-to-right text runs top-to-bottom along y:
        assert rot_by_text["$125.00"]["y1"] < rot_by_text["Invoice"]["y0"]
        assert rot_by_text["total:"]["y1"] < rot_by_text["$450.00"]["y0"]


def test_region_ocr_respects_ocr_gate_on_image_dominated_and_broken_font_pages(tmp_path: Path) -> None:
    from conftest import make_pdf
    from test_ocr_orientation import _make_pdf_with_rasters

    calls: list[tuple[int, int]] = []

    def stub_engine(image: Image.Image) -> list[dict[str, Any]]:
        calls.append(image.size)
        return [
            {
                "text": "SCANNED REGION TEXT",
                "x0": 0.1,
                "y0": 0.2,
                "x1": 0.9,
                "y1": 0.5,
                "words": [
                    {"text": "SCANNED", "x0": 0.1, "y0": 0.2, "x1": 0.4, "y1": 0.5},
                    {"text": "REGION", "x0": 0.45, "y0": 0.2, "x1": 0.7, "y1": 0.5},
                    {"text": "TEXT", "x0": 0.75, "y0": 0.2, "x1": 0.9, "y1": 0.5},
                ],
            }
        ]

    # 1. image_dominated page: full-page raster (~78% coverage) + stray Bates stamp at top-left.
    stamped = _make_pdf_with_rasters(
        tmp_path / "stamped.pdf",
        rasters=[(Image.new("RGB", (200, 260), color=(235, 235, 235)), (36, 46, 540, 700))],
        text_lines=["BATES 0042"],
    )
    # 2. broken_font page: CID garbage in the top region.
    broken = make_pdf(tmp_path / "broken.pdf", ["(cid:42)(cid:43)(cid:44)(cid:45) (cid:46)(cid:47)(cid:48)(cid:49)"])
    # 3. Clean born-digital page: region over text should return embedded text AND embedded words.
    clean = make_pdf(tmp_path / "clean.pdf", ["Alpha Beta Gamma"])

    laceleaf_tools.register_ocr_engine("test_region_gate_ocr", stub_engine, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [stamped, broken, clean], root=tmp_path)
            b.run(
                laceleaf_tools.ocr_pages(engine="test_region_gate_ocr", dpi=DPI),
                over=b.regions("docs", box=(0.0, 0.0, 1.0, 0.35)),
                into="reg_ocr",
                strict=True,
            )
            by_file = {r["file"]: r for r in b["reg_ocr"].rows()}

            # image_dominated and broken_font MUST trigger OCR instead of returning stray/garbage embedded text.
            for fname in ("stamped.pdf", "broken.pdf"):
                row = by_file[fname]
                assert row["method"] == "ocr:test_region_gate_ocr", fname
                assert row["text"] == "SCANNED REGION TEXT", fname
                assert [w["text"] for w in row["words"]] == ["SCANNED", "REGION", "TEXT"]
            assert len(calls) == 2

            # Clean digital page accepts embedded text and populates normalized words inside the region.
            clean_row = by_file["clean.pdf"]
            assert clean_row["method"] == "embedded"
            assert "Alpha Beta Gamma" in clean_row["text"]
            assert [w["text"] for w in clean_row["words"]] == ["Alpha", "Beta", "Gamma"]
            for wb in clean_row["words"]:
                assert 0.0 <= wb["x0"] < wb["x1"] <= 1.0
                assert 0.0 <= wb["y0"] < wb["y1"] <= 0.36
    finally:
        laceleaf_tools.unregister_ocr_engine("test_region_gate_ocr")


def test_ocr_pages_embedded_rows_populate_normalized_words_and_emit_no_global_warnings(tmp_path: Path) -> None:
    from conftest import make_pdf

    from laceleaf.core.spec import Tool

    # Static check: neither ocr_pages nor page_text reads mutable module globals.
    assert Tool(ocr_mod._ocr_pages_tool.fn).mutable_globals == ()
    assert Tool(ocr_mod._ocr_pages_tool.fn).unhashable_mutable == ()
    assert Tool(ocr_mod._page_text_tool.fn).mutable_globals == ()
    assert Tool(ocr_mod._page_text_tool.fn).unhashable_mutable == ()

    pdf = make_pdf(tmp_path / "memo.pdf", ["Harbor Pumps invoice total $420.00"])
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf], root=tmp_path)

        # Live plan + run for page_text(): zero mutable-module-global notices, embedded words populated.
        pt_plan = b.pages("docs").plan(laceleaf_tools.page_text(), into="pt")
        assert not any("mutable module global" in n for n in pt_plan.notices), pt_plan.notices
        pt_res = b.pages("docs").run(laceleaf_tools.page_text(), into="pt", strict=True)
        assert not any("mutable module global" in n for n in pt_res.summary.notices), pt_res.summary.notices

        # Live plan + run for ocr_pages(): zero mutable-module-global notices, embedded words populated.
        ocr_plan = b.pages("docs").plan(laceleaf_tools.ocr_pages(), into="ocr")
        assert not any("mutable module global" in n for n in ocr_plan.notices), ocr_plan.notices
        ocr_res = b.pages("docs").run(laceleaf_tools.ocr_pages(), into="ocr", strict=True)
        assert not any("mutable module global" in n for n in ocr_res.summary.notices), ocr_res.summary.notices

        pt_words = b.sql("SELECT words FROM pt").fetchone()[0]
        ocr_method, ocr_words = b.sql("SELECT method, words FROM ocr").fetchone()
        assert ocr_method == "embedded"
        assert [w["text"] for w in pt_words] == ["Harbor", "Pumps", "invoice", "total", "$420.00"]
        assert ocr_words == pt_words
        page_img = render_pdf_page_image(str(pdf), 1, 150)
        for wb in pt_words:
            assert 0.0 <= wb["x0"] < wb["x1"] <= 1.0
            assert 0.0 <= wb["y0"] < wb["y1"] <= 1.0
            assert _box_min_luma(page_img, wb) < 120
        # Words on the same line are ordered strictly left-to-right.
        for left, right in zip(pt_words, pt_words[1:], strict=False):
            assert left["x1"] < right["x0"]


def test_embedded_words_handle_multiline_visual_gaps_rotation_and_region_clipping(tmp_path: Path) -> None:
    # 1. Multi-line + visual Td gap without an explicit space character (upright and /Rotate 90).
    stream = (
        b"BT /F1 14 Tf "
        b"60 700 Td (Total) Tj "
        b"180 0 Td ($450.00) Tj "
        b"-180 -28 Td (Second) Tj "
        b"0 -24 Td (Line) Tj "
        b"ET"
    )
    upright_pdf = tmp_path / "upright_multiline.pdf"
    upright_pdf.write_bytes(pdf_bytes([stream]))
    rot_pdf = tmp_path / "rot_multiline.pdf"
    rot_pdf.write_bytes(pdf_bytes([stream], rotate=90))

    # 2. Digital page with text in upper half and a blank lower half (region over blank area must still OCR).
    split_stream = b"BT /F1 14 Tf 60 720 Td (TOP HEADER) Tj 0 -400 Td (BOTTOM FOOTER) Tj ET"
    split_pdf = tmp_path / "split.pdf"
    split_pdf.write_bytes(pdf_bytes([split_stream]))

    ocr_calls: list[tuple[int, int]] = []

    def fallback_engine(image: Image.Image) -> list[dict[str, Any]]:
        ocr_calls.append(image.size)
        return [{"text": "DIAGRAM OCR", "x0": 0.1, "y0": 0.1, "x1": 0.8, "y1": 0.4}]

    laceleaf_tools.register_ocr_engine("test_empty_region_fallback", fallback_engine, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [upright_pdf, rot_pdf, split_pdf], root=tmp_path)
            b.pages("docs").run(laceleaf_tools.page_text(), into="pt", strict=True)
            pt_by_file = {r["file"]: r for r in b["pt"].rows()}

            up_words = pt_by_file["upright_multiline.pdf"]["words"]
            assert [w["text"] for w in up_words] == ["Total", "$450.00", "Second", "Line"]
            assert up_words[0]["x1"] < up_words[1]["x0"]
            assert up_words[1]["y1"] < up_words[2]["y0"]
            assert up_words[2]["y1"] < up_words[3]["y0"]

            rot_words = pt_by_file["rot_multiline.pdf"]["words"]
            assert [w["text"] for w in rot_words] == pt_by_file["rot_multiline.pdf"]["text"].split()
            assert {w["text"] for w in rot_words} == {"Total", "$450.00", "Second", "Line"}
            rot_img = render_pdf_page_image(str(rot_pdf), 1, 150)
            for wb in rot_words:
                assert 0.0 <= wb["x0"] < wb["x1"] <= 1.0
                assert 0.0 <= wb["y0"] < wb["y1"] <= 1.0
                assert _box_min_luma(rot_img, wb) < 120

            # Region covering only the top band of split.pdf returns ONLY top words (excludes BOTTOM FOOTER).
            b.run(
                laceleaf_tools.ocr_pages(engine="test_empty_region_fallback", dpi=DPI),
                over=b.regions(b["docs"].filter("file = 'split.pdf'"), box=(0.0, 0.0, 1.0, 0.25)),
                into="top_reg",
                strict=True,
            )
            top_row = b["top_reg"].rows()[0]
            assert top_row["method"] == "embedded"
            assert [w["text"] for w in top_row["words"]] == ["TOP", "HEADER"]
            assert ocr_calls == []

            # Region covering the empty middle band of split.pdf still runs OCR.
            b.run(
                laceleaf_tools.ocr_pages(engine="test_empty_region_fallback", dpi=DPI),
                over=b.regions(b["docs"].filter("file = 'split.pdf'"), box=(0.0, 0.25, 1.0, 0.50)),
                into="mid_reg",
                strict=True,
            )
            mid_row = b["mid_reg"].rows()[0]
            assert mid_row["method"] == "ocr:test_empty_region_fallback"
            assert mid_row["text"] == "DIAGRAM OCR"
            assert len(ocr_calls) == 1
    finally:
        laceleaf_tools.unregister_ocr_engine("test_empty_region_fallback")


def test_embedded_words_handle_all_four_rotations_mixed_directions_and_unspaced_tables(tmp_path: Path) -> None:
    wide_stream = b"BT /F1 14 Tf 60 700 Td (WWWW INVOICE TOTAL $450.00) Tj ET"
    rot_files = []
    for angle in (0, 90, 180, 270):
        rp = tmp_path / f"wide_rot_{angle}.pdf"
        rp.write_bytes(pdf_bytes([wide_stream], rotate=angle))
        rot_files.append(rp)
    tbl_pdf = tmp_path / "unspaced_table.pdf"
    tbl_pdf.write_bytes(
        pdf_bytes([
            b"BT /F1 10 Tf "
            b"50 700 Td (Item) Tj 120 0 Td (Qty) Tj 80 0 Td (Amount) Tj "
            b"-200 -14 Td (Pump) Tj 120 0 Td (3) Tj 80 0 Td ($420.00) Tj "
            b"ET"
        ])
    )
    mixed_pdf = tmp_path / "mixed_dir.pdf"
    mixed_pdf.write_bytes(
        pdf_bytes([
            b"BT /F1 12 Tf 0 1 -1 0 60 300 Tm (VERTICAL HEADER) Tj ET\n"
            b"BT /F1 12 Tf 1 0 0 1 120 500 Tm (Horizontal Body) Tj ET"
        ])
    )
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("extra", [*rot_files, tbl_pdf, mixed_pdf], root=tmp_path)
        b.pages("extra").run(laceleaf_tools.page_text(), into="pt_extra", strict=True)
        extra_by_file = {r["file"]: r for r in b["pt_extra"].rows()}
        for angle in (0, 90, 180, 270):
            words = extra_by_file[f"wide_rot_{angle}.pdf"]["words"]
            assert [w["text"] for w in words] == ["WWWW", "INVOICE", "TOTAL", "$450.00"], angle
        assert [w["text"] for w in extra_by_file["unspaced_table.pdf"]["words"]] == [
            "Item", "Qty", "Amount", "Pump", "3", "$420.00",
        ]
        assert [w["text"] for w in extra_by_file["mixed_dir.pdf"]["words"]] == [
            "VERTICAL", "HEADER", "Horizontal", "Body",
        ]


def test_group_chars_to_words_handles_rtl_digits_punctuation_and_column_gaps() -> None:
    from laceleaf.pdfs.words import group_chars_to_words
    from laceleaf.units.pdf_geometry import PageChar

    pw, ph = 428.0, 653.0

    def _mk(offset: int, ch: str, x0_pt: float, x1_pt: float, y0_pt: float = 84.0, y1_pt: float = 98.0, size: float = 16.0) -> PageChar:
        return PageChar(
            offset=offset,
            char=ch,
            box=laceleaf.Box(x0_pt / pw, y0_pt / ph, x1_pt / pw, y1_pt / ph, page=1, width=pw, height=ph),
            size=size,
        )

    # 1. Upright Arabic line with RTL words, parens, ASCII + Arabic-Indic digits advancing LTR,
    #    combining mark (damma), unspaced RTL table column gap, and RTL->LTR script switch.
    line = "قانون رقم 8 لسنة 2022 )مكرر( ٢٠٢٢ ُيلغى عمود١عمود٢ قانونABC"
    chars: list[PageChar] = []
    pos = 0

    def _emit(word: str, start_pt: float, *, rtl: bool, y0: float = 84.0, y1: float = 98.0, step: float = 8.0, space_after: bool = True) -> None:
        nonlocal pos
        x = start_pt
        for ch in word:
            chars.append(_mk(pos, ch, x - step, x, y0, y1) if rtl else _mk(pos, ch, x, x + step, y0, y1))
            pos += 1
            x += -(step - 0.5) if rtl else (step + 1.0)
        if space_after:
            pos += 1

    for word, x_pt, rtl in (
        ("قانون", 380.0, True),
        ("رقم", 330.0, True),
        ("8", 295.0, False),
        ("لسنة", 285.0, True),
        ("2022", 215.0, False),
        (")مكرر(", 205.0, True),
        ("٢٠٢٢", 125.0, False),
    ):
        _emit(word, x_pt, rtl=rtl, step=8.0 if rtl else 7.0)

    # Combining damma slightly left of following base letter on line 2 (matching real Arabic PDF geometry).
    chars.append(_mk(pos, "ُ", 359.6, 362.3, y0_pt=120.0, y1_pt=123.5, size=15.0))
    pos += 1
    _emit("يلغى", 369.5, rtl=True, y0=123.0, y1=133.0, step=7.5)
    # Two unspaced RTL columns separated by a large horizontal gap MUST split; RTL->LTR MUST also split.
    _emit("عمود١", 310.0, rtl=True, y0=123.0, y1=133.0, step=7.5, space_after=False)
    _emit("عمود٢", 200.0, rtl=True, y0=123.0, y1=133.0, step=7.5)
    _emit("قانون", 140.0, rtl=True, y0=123.0, y1=133.0, step=7.5, space_after=False)
    _emit("ABC", 65.0, rtl=False, y0=123.0, y1=133.0, step=7.0, space_after=False)

    words = group_chars_to_words(line, chars, pw, ph, directions=[0] * len(chars))
    assert [w["text"] for w in words] == [
        "قانون", "رقم", "8", "لسنة", "2022", ")مكرر(", "٢٠٢٢", "ُيلغى", "عمود١", "عمود٢", "قانون", "ABC",
    ]
    assert words[0]["x0"] > words[1]["x1"] and words[1]["x0"] > words[2]["x1"]
    assert words[0]["x1"] == pytest.approx(380.0 / pw, abs=1e-4)

    # 2. 90° CW rotated RTL word (glyph angle 90 -> inline runs along y; RTL advances -y).
    rot_word = "قانون"
    rot_chars = [
        PageChar(
            offset=i,
            char=ch,
            box=laceleaf.Box(0.20, (300.0 - i * 8.0) / ph, 0.24, (308.0 - i * 8.0) / ph, page=1, width=pw, height=ph),
            size=16.0,
        )
        for i, ch in enumerate(rot_word)
    ]
    rot_words = group_chars_to_words(rot_word, rot_chars, pw, ph, directions=[90] * len(rot_chars))
    assert [w["text"] for w in rot_words] == ["قانون"]
