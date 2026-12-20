"""The boxes a citation highlights, and how `cite.show(dpi=150)` draws them on PDF pages and images."""
from __future__ import annotations

import base64
import io
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from conftest import found_fields, make_pdf
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.errors import LaceleafError
from laceleaf.schema import LINES_COLUMN_TYPE
from laceleaf_tools.pdfs.ocr import _match_ocr_lines

_IMG_DATA_URI_RE = re.compile(r'<img\b[^>]*\bsrc="data:image/png;base64,([A-Za-z0-9+/=]+)"')
_MUCKROCK_SAMPLE_PDF = Path(os.environ.get("LACELEAF_MUCKROCK_PDF") or "/nonexistent/mr_10723.pdf")


def _extract_embedded_pngs(markup: str) -> list[Image.Image]:
    """Decode every embedded PNG data URI in `markup` into RGB PIL Images."""
    images: list[Image.Image] = []
    for match in _IMG_DATA_URI_RE.finditer(markup):
        raw = base64.b64decode(match.group(1))
        with Image.open(io.BytesIO(raw)) as img:
            images.append(img.convert("RGB"))
    return images


def _box_mean_rgb(img: Image.Image, box: laceleaf.Box) -> np.ndarray:
    """Mean RGB inside `box` (normalized [0, 1]) on `img`."""
    w, h = img.size
    x0 = max(0, min(w - 1, int(box.x0 * w)))
    y0 = max(0, min(h - 1, int(box.y0 * h)))
    x1 = max(x0 + 1, min(w, int(box.x1 * w)))
    y1 = max(y0 + 1, min(h, int(box.y1 * h)))
    arr = np.asarray(img.convert("RGB"), dtype=np.float64)
    return arr[y0:y1, x0:x1].mean(axis=(0, 1))


def _assert_amber_tinted(highlighted: Image.Image, raw: Image.Image, box: laceleaf.Box) -> None:
    """Verify pixels inside `box` shifted strongly toward warm amber compared to `raw`."""
    hi_rgb = _box_mean_rgb(highlighted, box)
    raw_rgb = _box_mean_rgb(raw, box)
    # Warm amber overlay (253, 224, 71, 95) drops the blue channel dramatically on a white page while keeping R high.
    assert raw_rgb[2] - hi_rgb[2] > 30.0, f"expected blue channel drop inside {box.rect}, got raw={raw_rgb} hi={hi_rgb}"
    assert hi_rgb[0] - hi_rgb[2] > 30.0, f"expected warm amber (R > B) inside {box.rect}, got hi={hi_rgb}"


def test_digital_pdf_cite_show_dpi_repr_html_and_save(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Digital PDF `page.cite(quote)` renders a highlighted PNG at requested dpi, via `_repr_html_()`, and `.save()`."""
    pdf = make_pdf(tmp_path / "minutes.pdf", ["Opposed: Rivera, Saka on Resolution 42"])
    b.add_files("minutes", [pdf])

    @laceleaf.tool(columns={"name": str})
    def find_name(page: laceleaf.Page) -> dict[str, Any]:
        return {"name": "Rivera", "cite": page.cite("Rivera")}

    b.pages("minutes").run(find_name, into="votes", strict=True)
    cite = b["votes"].citations()[0]
    (box,) = cite.highlights()

    view_150 = cite.show(dpi=150)
    assert isinstance(view_150, laceleaf.DisplayView)
    assert "minutes.pdf" in str(view_150) and "Rivera" in str(view_150)
    assert "data:image/png;base64," not in str(view_150)

    pngs_150 = _extract_embedded_pngs(view_150.html)
    assert len(pngs_150) == 1
    with Image.open(cite.page_image(dpi=150)) as raw_150:
        assert pngs_150[0].size == raw_150.size
        _assert_amber_tinted(pngs_150[0], raw_150.convert("RGB"), box)
        # Unhighlighted region far from the top-of-page text stays untouched white.
        raw_bottom = np.asarray(raw_150.convert("RGB"))[-40:, -40:]
        hi_bottom = np.asarray(pngs_150[0])[-40:, -40:]
        assert np.array_equal(raw_bottom, hi_bottom)

    # Higher dpi produces a larger rendered PNG matching page_image(dpi=200).
    view_200 = cite.show(dpi=200)
    pngs_200 = _extract_embedded_pngs(view_200.html)
    assert len(pngs_200) == 1
    with Image.open(cite.page_image(dpi=200)) as raw_200:
        assert pngs_200[0].size == raw_200.size
    assert pngs_200[0].width > pngs_150[0].width and pngs_200[0].height > pngs_150[0].height

    # `_repr_html_()` renders the same default dpi=150 highlighted PNG.
    repr_html = cite._repr_html_()
    assert repr_html == view_150.html
    assert len(_extract_embedded_pngs(repr_html)) == 1

    # `.save()` writes a standalone HTML file containing the embedded PNG and quote.
    out_html = view_150.save(tmp_path / "preview.html")
    saved = out_html.read_text(encoding="utf-8")
    assert saved.startswith("<!doctype html>")
    assert "data:image/png;base64," in saved
    assert "Rivera" in saved


def _two_line_ocr_engine(_image: Any) -> list[dict[str, Any]]:
    return [
        {"text": "KING COUNTY AUDITOR", "x0": 0.1, "y0": 0.1, "x1": 0.85, "y1": 0.2},
        {"text": "TOTAL DUE $19,500", "x0": 0.1, "y0": 0.35, "x1": 0.85, "y1": 0.45},
    ]


def test_scanned_ocr_layer_citation_draws_ocr_line_box(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Citations through an OCR layer draw their OCR line highlight box onto the rendered PDF page."""
    scan = make_pdf(tmp_path / "scan.pdf", [""])
    b.add_files("scans", [scan])
    laceleaf_tools.register_ocr_engine("cite_show_ocr_lines", _two_line_ocr_engine, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="cite_show_ocr_lines"), into="ocr")
    finally:
        laceleaf_tools.unregister_ocr_engine("cite_show_ocr_lines")

    @laceleaf.tool(columns={"amount": str})
    def pull_total(row: laceleaf.Row) -> dict[str, Any]:
        return {"amount": "$19,500", "cite": [
            row.cite("TOTAL DUE $19,500", field="text", label="total"),
            row.cite("AUDITOR\nTOTAL", field="text", label="two lines"),
        ]}

    b["ocr"].run(pull_total, into="totals", strict=True)
    cite, two_lines = b["totals"].citations()
    (box,) = cite.highlights()
    assert box == laceleaf.Box(0.1, 0.35, 0.85, 0.45, page=1, width=612.0, height=792.0)
    assert [bx.rect for bx in two_lines.highlights()] == [(0.1, 0.1, 0.85, 0.2), (0.1, 0.35, 0.85, 0.45)]
    # The OCR row's own citation is a box on the page.
    (own,) = b["ocr"].citations()
    assert own.highlights() == (own.location,)

    view = cite.show(dpi=150)
    pngs = _extract_embedded_pngs(view.html)
    assert len(pngs) == 1
    with Image.open(cite.page_image(dpi=150)) as raw_img:
        _assert_amber_tinted(pngs[0], raw_img.convert("RGB"), box)
    assert "TOTAL DUE $19,500" in view.html
    assert "total" in view.html


def test_image_file_box_citation_draws_highlight(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Image file `file.cite(bbox=...)` renders the image PNG with the amber highlight box drawn."""
    img_path = tmp_path / "receipt.png"
    Image.new("RGB", (400, 300), color=(255, 255, 255)).save(img_path)
    b.add_files("receipts", [img_path])

    @laceleaf.tool(columns={"tag": str})
    def mark_stamp(f: laceleaf.File) -> dict[str, Any]:
        return {
            "tag": "paid",
            "cite": f.cite("PAID STAMP", bbox=(0.2, 0.25, 0.7, 0.55), label="stamp"),
        }

    b["receipts"].run(mark_stamp, into="stamps", strict=True)
    cite = b["stamps"].citations()[0]
    (box,) = cite.highlights()

    view = cite.show()
    pngs = _extract_embedded_pngs(view.html)
    assert len(pngs) == 1
    assert pngs[0].size == (400, 300)
    with Image.open(cite.page_image()) as raw_img:
        _assert_amber_tinted(pngs[0], raw_img.convert("RGB"), box)
        # Bottom-right corner outside box remains pure white.
        assert tuple(np.asarray(pngs[0])[-5, -5]) == (255, 255, 255)
    assert "PAID STAMP" in view.html


def test_multi_citation_shared_page_grouping_and_multipage_split(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Citations on the same PDF page render ONE shared PNG with all boxes; distinct pages render separate PNGs."""
    pdf = make_pdf(
        tmp_path / "invoice.pdf",
        [
            "Vendor: Harbor Pumps Inc    Amount: $19,000.00",
            "Approved by: Comptroller Office",
        ],
    )
    b.add_files("invoices", [pdf])

    @laceleaf.tool(columns={"vendor": str, "amount": str})
    def extract_fields(f: laceleaf.File) -> dict[str, Any]:
        p1 = f.page(1)
        p2 = f.page(2)
        return {
            "vendor": "Harbor Pumps Inc",
            "amount": "$19,000.00",
            "cite": [
                p1.cite("Harbor Pumps Inc", label="vendor"),
                p1.cite("$19,000.00", label="amount"),
                p2.cite("Comptroller Office", label="approver"),
            ],
        }

    b["invoices"].run(extract_fields, into="extracted", strict=True)
    all_cites = b["extracted"].evidence.citations()
    by_label = {c.label: c for c in all_cites}
    c_vendor = by_label["vendor"]
    c_amount = by_label["amount"]
    c_approver = by_label["approver"]
    (vendor_box,) = c_vendor.highlights()
    (amount_box,) = c_amount.highlights()
    (approver_box,) = c_approver.highlights()

    # 1. Two citations on page 1 -> ONE shared <img> with BOTH boxes drawn and both quotes in caption.
    shared_view = laceleaf.show(c_vendor, c_amount, dpi=150)
    shared_pngs = _extract_embedded_pngs(shared_view.html)
    assert len(shared_pngs) == 1
    with Image.open(c_vendor.page_image(dpi=150)) as raw_p1:
        raw_p1_rgb = raw_p1.convert("RGB")
        _assert_amber_tinted(shared_pngs[0], raw_p1_rgb, vendor_box)
        _assert_amber_tinted(shared_pngs[0], raw_p1_rgb, amount_box)
    assert "Harbor Pumps Inc" in shared_view.html and "$19,000.00" in shared_view.html
    assert "Harbor Pumps Inc" in str(shared_view) and "$19,000.00" in str(shared_view)

    # 2. Same-page evidence relation `.evidence.show(dpi=150)` and `.citations().show(dpi=150)`.
    p1_only = b["extracted"].evidence.filter("label IN ('vendor', 'amount')")
    ev_view = p1_only.show(dpi=150)
    assert len(_extract_embedded_pngs(ev_view.html)) == 1
    cites_view = p1_only.citations().show(dpi=150)
    assert len(_extract_embedded_pngs(cites_view.html)) == 1

    # 3. Citations across 2 pages (including interleaved p1, p2, p1 order) -> EXACTLY 2 images.
    interleaved = laceleaf.show(c_vendor, c_approver, c_amount, dpi=150)
    interleaved_pngs = _extract_embedded_pngs(interleaved.html)
    assert len(interleaved_pngs) == 2
    with Image.open(c_vendor.page_image(dpi=150)) as raw_p1, Image.open(c_approver.page_image(dpi=150)) as raw_p2:
        _assert_amber_tinted(interleaved_pngs[0], raw_p1.convert("RGB"), vendor_box)
        _assert_amber_tinted(interleaved_pngs[0], raw_p1.convert("RGB"), amount_box)
        _assert_amber_tinted(interleaved_pngs[1], raw_p2.convert("RGB"), approver_box)
    assert "Comptroller Office" in interleaved.html


def test_non_visual_table_citation_keeps_text_and_html_without_img(b: laceleaf.Bucket) -> None:
    """Text-table citations render inline `<mark>` context with no `<img>` tag and keep plain text output."""
    b.add_table(
        "reports",
        pa.table({
            "id": [1, 2, 3],
            "memo": [
                "Power alarm tripped at substation",
                "Power alarm tripped; second alarm cleared",
                ("A" * 200) + " critical <alarm> & alert " + ("Z" * 200),
            ],
        }),
        key="id",
    )

    @laceleaf.tool(columns={"lead": str})
    def find_alarm(row: laceleaf.Row) -> list[dict[str, Any]]:
        if row["id"] == 1:
            return [{"key": "single", "lead": "single", "cite": row.cite("alarm")}]
        if row["id"] == 2:
            first_at = row["memo"].index("alarm")
            second_at = row["memo"].index("alarm", first_at + 1)
            return [
                {"key": "rep_first", "lead": "rep_first", "cite": row.cite("alarm", at=first_at)},
                {"key": "rep_second", "lead": "rep_second", "cite": row.cite("alarm", at=second_at)},
            ]
        return [{"key": "long", "lead": "long", "cite": row.cite("<alarm> & alert")}]

    b["reports"].run(find_alarm, into="alerts", strict=True)
    by_lead = {
        lead: b.read(cite_ref)
        for lead, cite_ref in b.sql("SELECT lead, cite FROM alerts").fetchall()
    }

    # 1. Basic table row citation: inline <mark>alarm</mark> inside surrounding sentence, no <img>, clean text.
    view = by_lead["single"].show()
    assert isinstance(view, laceleaf.DisplayView)
    assert "<img" not in view.html
    assert "<blockquote>Power <mark>alarm</mark> tripped at substation</blockquote>" in view._repr_html_()
    assert "alarm" in str(view) and "reports" in str(view)
    assert "<mark>" not in str(view)
    assert by_lead["single"].highlights() == ()
    with pytest.raises(LaceleafError) as exc:
        by_lead["single"].page_image()
    assert exc.value.code == "invalid_argument"

    # 2. Repeated-word text: ONLY the cited [start, end) occurrence is wrapped in <mark>; the other stays unmarked.
    first_html = by_lead["rep_first"].show()._repr_html_()
    assert "<img" not in first_html
    assert "<blockquote>Power <mark>alarm</mark> tripped; second alarm cleared</blockquote>" in first_html
    assert first_html.count("<mark>") == 1

    second_html = by_lead["rep_second"].show()._repr_html_()
    assert "<img" not in second_html
    assert "<blockquote>Power alarm tripped; second <mark>alarm</mark> cleared</blockquote>" in second_html
    assert second_html.count("<mark>") == 1

    # 3. Long text trims surrounding context with ellipsis and escapes HTML entities safely.
    long_html = by_lead["long"].show()._repr_html_()
    assert "<img" not in long_html
    assert "<mark>&lt;alarm&gt; &amp; alert</mark>" in long_html
    assert "<blockquote>…" in long_html and "…</blockquote>" in long_html
    assert ("A" * 200) not in long_html and ("Z" * 200) not in long_html
    assert ("A" * 100) in long_html and ("Z" * 100) in long_html


def test_text_file_citation_renders_inline_mark_without_img(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Plain text file `TextSpan` citations render inline `<mark>` context with no `<img>` tag."""
    txt = tmp_path / "memo.txt"
    txt.write_text("First line before budget overrun; second budget line.", encoding="utf-8")
    b.add_files("memos", [txt])

    @laceleaf.tool(columns={"tag": str})
    def tag_budget(f: laceleaf.File) -> dict[str, Any]:
        return {"tag": "overrun", "cite": f.cite("budget overrun")}

    b["memos"].run(tag_budget, into="budget_hits", strict=True)
    cite = b["budget_hits"].citations()[0]
    view = cite.show()
    assert "<img" not in view.html
    assert "<blockquote>First line before <mark>budget overrun</mark>; second budget line.</blockquote>" in view.html
    assert "budget overrun" in str(view)


def test_detached_closed_bucket_and_invalid_dpi_handling(tmp_path: Path) -> None:
    """Detached and closed-bucket citations fall back cleanly to text/HTML; invalid `dpi` raises `LaceleafError`."""
    pdf = make_pdf(tmp_path / "doc.pdf", ["Budget Hearing Notice"])
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_files("docs", [pdf])
    b.add_table("notes", [{"id": 1, "body": "Plain text note"}], key="id")

    @laceleaf.tool(columns={"word": str})
    def tag_pdf(page: laceleaf.Page) -> dict[str, Any]:
        return {"word": "Budget", "cite": page.cite("Budget")}

    @laceleaf.tool(columns={"word": str})
    def tag_row(row: laceleaf.Row) -> dict[str, Any]:
        return {"word": "Plain", "cite": row.cite("Plain")}

    b.pages("docs").run(tag_pdf, into="pdf_hits", strict=True)
    b["notes"].run(tag_row, into="note_hits", strict=True)

    pdf_cite = b["pdf_hits"].citations()[0]
    text_cite = b["note_hits"].citations()[0]
    detached_cite = laceleaf.Citation(
        "docs:0.0#p1@0.1,0.1,0.5,0.2",
        "docs:0.0#p1",
        "doc.pdf",
        laceleaf.Box(0.1, 0.1, 0.5, 0.2, page=1),
        quote="Budget",
    )

    # Detached citation (no bucket) renders cleanly with no <img>.
    detached_view = detached_cite.show()
    assert "<img" not in detached_view.html
    assert "Budget" in detached_view.html and "doc.pdf" in str(detached_view)

    # Invalid dpi rejected on visual, text-only, detached, and grouped citations.
    bad_dpis: list[Any] = [0, -10, True, False, 1.5, "150", None]
    for bad_dpi in bad_dpis:
        for target in (pdf_cite, text_cite, detached_cite):
            with pytest.raises(LaceleafError) as exc:
                target.show(dpi=bad_dpi)
            assert exc.value.code == "invalid_argument"
        with pytest.raises(LaceleafError) as exc_grp:
            laceleaf.show(pdf_cite, text_cite, dpi=bad_dpi)
        assert exc_grp.value.code == "invalid_argument"

    # Closing the bucket makes `pdf_cite.show()` fall back cleanly to text/HTML without crashing.
    b.close()
    closed_view = pdf_cite.show()
    assert isinstance(closed_view, laceleaf.DisplayView)
    assert "<img" not in closed_view.html
    assert "Budget" in closed_view.html and "doc.pdf" in str(closed_view)

    # Invalid dpi is STILL rejected even after the bucket is closed.
    with pytest.raises(LaceleafError) as exc_closed:
        pdf_cite.show(dpi=0)
    assert exc_closed.value.code == "invalid_argument"


def test_registered_display_renderer_keeps_precedence_and_receives_dpi(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """External `laceleaf.register_display(...)` renderers keep 100% precedence and receive `dpi=` untouched."""
    pdf = make_pdf(tmp_path / "memo.pdf", ["Alpha item and Beta item"])
    b.add_files("memos", [pdf])

    @laceleaf.tool(columns={"tag": str})
    def pick(page: laceleaf.Page) -> dict[str, Any]:
        return {
            "tag": "ok",
            "cite": [page.cite("Alpha", label="a"), page.cite("Beta", label="b")],
        }

    b.pages("memos").run(pick, into="picks", strict=True)
    c1, c2 = b["picks"].evidence.citations()

    seen_single: list[tuple[str, dict[str, Any]]] = []
    seen_many: list[tuple[int, dict[str, Any]]] = []

    def custom_citation(cite: laceleaf.Citation, **kwargs: Any) -> str:
        seen_single.append((cite.ref, dict(kwargs)))
        return f"CUSTOM:{cite.ref}:{kwargs.get('dpi')}"

    def custom_citations(cites: Sequence[laceleaf.Citation], **kwargs: Any) -> str:
        seen_many.append((len(cites), dict(kwargs)))
        return f"CUSTOM_MANY:{len(cites)}:{kwargs.get('dpi')}"

    laceleaf.register_display("citation", custom_citation)
    try:
        assert c1.show(dpi=200) == f"CUSTOM:{c1.ref}:200"
        assert seen_single == [(c1.ref, {"dpi": 200})]

        laceleaf.register_display("citations", custom_citations)
        assert laceleaf.show(c1, c2, dpi=200) == "CUSTOM_MANY:2:200"
        assert seen_many == [(2, {"dpi": 200})]
    finally:
        laceleaf.unregister_display("citation")
        laceleaf.unregister_display("citations")


def test_muckrock_real_foia_pdf_smoke(b: laceleaf.Bucket) -> None:
    """Smoke test against a real MuckRock FOIA PDF when present in the local research corpus."""
    if not _MUCKROCK_SAMPLE_PDF.is_file():
        pytest.skip("local MuckRock sample PDF not available")

    b.add_files("foia", [_MUCKROCK_SAMPLE_PDF])

    @laceleaf.tool(columns={"agency": str, "date": str})
    def extract_header(page: laceleaf.Page) -> dict[str, Any]:
        if page.number != 1:
            return []
        return {
            "agency": "Armed Forces Retirement Home",
            "date": "February 1, 2013",
            "cite": [
                page.cite("Office of the Inspector General", label="agency"),
                page.cite("February 1, 2013", label="date"),
            ],
        }

    b.pages("foia").run(extract_header, into="headers", strict=True)
    cites = b["headers"].evidence.citations()
    assert len(cites) == 2

    view = b["headers"].evidence.show(dpi=150)
    pngs = _extract_embedded_pngs(view.html)
    assert len(pngs) == 1
    with Image.open(cites[0].page_image(dpi=150)) as raw_p1:
        raw_p1_rgb = raw_p1.convert("RGB")
        assert pngs[0].size == raw_p1_rgb.size
        for cite in cites:
            boxes = cite.highlights()
            assert boxes
            _assert_amber_tinted(pngs[0], raw_p1_rgb, boxes[0])


def test_core_display_degrades_to_plain_text_without_laceleaf_tools(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `laceleaf_tools.display` is unavailable, core `laceleaf.units.display` falls back cleanly to plain text."""
    pdf = make_pdf(tmp_path / "memo.pdf", ["Alpha item and Beta item"])
    b.add_files("memos", [pdf])

    @laceleaf.tool(columns={"tag": str})
    def pick(page: laceleaf.Page) -> dict[str, Any]:
        return {
            "tag": "ok",
            "cite": [page.cite("Alpha", label="a"), page.cite("Beta", label="b")],
        }

    preview = b.pages("memos").run(pick)
    b.pages("memos").run(pick, into="picks", strict=True)
    c1, c2 = b["picks"].evidence.citations()

    monkeypatch.setitem(sys.modules, "laceleaf_tools.display", None)

    single = c1.show()
    assert isinstance(single, laceleaf.DisplayView)
    assert "Alpha" in single.text and "memo.pdf" in single.text
    assert single.html.startswith("<pre>") and "<img" not in single.html and "<figure" not in single.html

    grouped = laceleaf.show(c1, c2)
    assert isinstance(grouped, laceleaf.DisplayView)
    assert "Alpha" in grouped.text and "Beta" in grouped.text
    assert "<img" not in grouped.html

    empty = laceleaf.show([])
    assert isinstance(empty, laceleaf.DisplayView) and empty.text == "(no citations)"

    rel_view = b["picks"].show()
    assert isinstance(rel_view, laceleaf.DisplayView)
    assert "ok" in rel_view.text and rel_view.html.startswith("<pre>") and "<table" not in rel_view.html

    prev_view = preview.show()
    assert isinstance(prev_view, laceleaf.DisplayView)
    assert "ok" in prev_view.text and prev_view.html.startswith("<pre>") and "<table" not in prev_view.html

    with pytest.raises(LaceleafError) as exc:
        c1.show(dpi=0)
    assert exc.value.code == "invalid_argument"


def test_lines_on_a_table_row_have_no_drawable_surface(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1], "body": ["some words"]}), key="id")

    @laceleaf.tool(columns={"text": str, "lines": LINES_COLUMN_TYPE})
    def layout(row):
        return {
            "cite": row.cite(field="body"),
            "text": "some words",
            "lines": [{"text": "some words", "x0": 0.1, "y0": 0.2, "x1": 0.7, "y1": 0.4}],
        }

    @laceleaf.tool(columns={"tag": str})
    def tag(row):
        return {"tag": "words", "cite": row.cite("words", field="text")}

    b.run(layout, over="notes", into="layout", strict=True)
    b.run(tag, over="layout", into="hits", strict=True)
    ev = b.read(b.sql("SELECT cite FROM hits").fetchone()[0])
    assert ev.highlights() == ()
    with pytest.raises(LaceleafError) as exc:
        ev.page_image()
    assert exc.value.code == "invalid_argument"


W, H = 1700, 2200  # US letter at 200 dpi
LINES = [
    "The council approved the cemetery budget for next year.",
    "A second snowplow was bought for the north district roads.",
]
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.truetype(str(FONT), size) if FONT.exists() else ImageFont.load_default(size=size)


def _scan(path: Path) -> dict[str, tuple[float, float, float, float]]:
    """An image-only PDF of LINES, and the normalized ink box of each word on it."""
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    font = _font(40)
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for n, line in enumerate(LINES):
        x, y = 150, 300 + 90 * n
        draw.text((x, y), line, fill="black", font=font)
        pos = 0
        for word in line.split(" "):
            left = x + draw.textlength(line[: line.index(word, pos)], font=font)
            x0, y0, x1, y1 = draw.textbbox((left, y), word, font=font)
            boxes[word.strip(".")] = (x0 / W, y0 / H, x1 / W, y1 / H)
            pos = line.index(word, pos) + len(word)
    img.save(path, "PDF", resolution=200)
    return boxes


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def test_ocr_text_citation_is_highlighted_with_its_words_not_whole_lines(b: laceleaf.Bucket, tmp_path: Path) -> None:
    words = _scan(tmp_path / "scan.pdf")
    b.add_files("scans", [tmp_path / "scan.pdf"])
    b.pages("scans").run(laceleaf_tools.ocr_pages(), into="page_text", strict=True)
    assert b.sql("SELECT method FROM page_text").fetchone() == ("ocr:rapidocr",)

    @laceleaf.tool(columns={"n": int})
    def find(row: laceleaf.Row) -> dict[str, Any]:
        return {"n": 1, "cite": [row.cite("cemetery", field="text"), row.cite("next year.\nA second", field="text")]}

    b.run(find, over="page_text", into="found", strict=True)
    one_word, two_lines = b["found"].citations()
    (rect,) = [box.rect for box in one_word.highlights()]
    assert _iou(rect, words["cemetery"]) >= 0.5
    first, second = [box.rect for box in two_lines.highlights()]
    assert _iou(first, (*words["next"][:2], *words["year"][2:])) >= 0.5
    assert _iou(second, (*words["A"][:2], *words["second"][2:])) >= 0.5


def test_quote_over_ocr_lines_boxes_each_whole_line(tmp_path: Path) -> None:
    lines = [
        {"text": "KING COUNTY", "x0": 0.12, "y0": 0.10, "x1": 0.88, "y1": 0.16},
        {"text": "\u201cSTATE\u00a0OF WA\u201d", "x0": 0.14, "y0": 0.22, "x1": 0.76, "y1": 0.28},
        {"text": "GOVERN-", "x0": 0.10, "y0": 0.34, "x1": 0.52, "y1": 0.40},
        {"text": "MENT BUDGET", "x0": 0.10, "y0": 0.44, "x1": 0.70, "y1": 0.50},
    ]

    # Single-line sub-phrase MUST keep exact measured x0/x1 (no proportional horizontal clipping).
    single = _match_ocr_lines(lines, "COUNTY", 1, match_case=False)
    assert [bx.rect for bx in single] == [(0.12, 0.10, 0.88, 0.16)]

    # Multi-line quote spanning lines 0 and 1 (crossing line break, NBSP, curly quotes).
    two_line = _match_ocr_lines(lines, 'COUNTY "STATE OF WA"', 1, match_case=False)
    assert [bx.rect for bx in two_line] == [
        (0.12, 0.10, 0.88, 0.16),
        (0.14, 0.22, 0.76, 0.28),
    ]

    # Hyphenated line break across lines 2 and 3 via page_boxes().
    pdf = make_pdf(tmp_path / "dummy.pdf", [""])
    hyph_boxes = laceleaf_tools.page_boxes(pdf, "government budget", page=1, lines=lines)
    assert [bx.rect for bx in hyph_boxes] == [
        (0.10, 0.34, 0.52, 0.40),
        (0.10, 0.44, 0.70, 0.50),
    ]

    # Three-line quote returns all three measured line boxes untouched.
    three_line = laceleaf_tools.page_boxes(pdf, 'KING COUNTY "STATE OF WA" GOVERN-', page=1, lines=lines)
    assert [bx.rect for bx in three_line] == [
        (0.12, 0.10, 0.88, 0.16),
        (0.14, 0.22, 0.76, 0.28),
        (0.10, 0.34, 0.52, 0.40),
    ]


def test_ocr_lines_without_a_valid_box_still_count_as_text() -> None:
    missing_box_lines: list[dict[str, Any]] = [
        {"text": "north", "x0": 0.10, "y0": 0.10, "x1": 0.40, "y1": 0.15},
        {"text": "not"},
        {"text": "approved", "x0": 0.10, "y0": 0.30, "x1": 0.50, "y1": 0.35},
    ]
    # Omitting the middle line from the text stream would falsely fabricate "north approved".
    assert _match_ocr_lines(missing_box_lines, "north approved", 1, match_case=False) == []

    # Invalid geometry (x0 >= x1) must also remain in the text stream.
    invalid_box_lines: list[dict[str, Any]] = [
        {"text": "north", "x0": 0.10, "y0": 0.10, "x1": 0.40, "y1": 0.15},
        {"text": "not", "x0": 0.60, "y0": 0.20, "x1": 0.20, "y1": 0.25},
        {"text": "approved", "x0": 0.10, "y0": 0.30, "x1": 0.50, "y1": 0.35},
    ]
    assert _match_ocr_lines(invalid_box_lines, "north approved", 1, match_case=False) == []

    # Matching the real full phrase emits only the measured boxes for lines with valid geometry.
    real_match = _match_ocr_lines(missing_box_lines, "north not approved", 1, match_case=False)
    assert [bx.rect for bx in real_match] == [
        (0.10, 0.10, 0.40, 0.15),
        (0.10, 0.30, 0.50, 0.35),
    ]


def test_extract_quote_over_two_ocr_lines_cites_each_line_box(
    b: laceleaf.Bucket, tmp_path: Path,
) -> None:
    b.add_files("docs", [make_pdf(tmp_path / "scanned_multiline.pdf", [""])])

    def two_col_ocr(_image: Any) -> list[dict[str, Any]]:
        return [
            {"text": "Vendor: Harbor Pumps", "x0": 0.08, "y0": 0.10, "x1": 0.42, "y1": 0.15},
            {"text": "Engineering LLC", "x0": 0.58, "y0": 0.22, "x1": 0.92, "y1": 0.27},
        ]

    class VendorOnly(BaseModel):
        vendor: str

    def fake_ext(_sys: str, _user: Any) -> dict[str, Any]:
        return found_fields({
            "vendor": {"value": "Harbor Pumps Engineering LLC", "quote": "Harbor Pumps Engineering LLC", "page": 1},
        })

    laceleaf_tools.register_ocr_engine("two_columns_ocr", two_col_ocr, version="1")
    laceleaf_tools.register_extractor("two_columns_ext", fake_ext, version="1")
    try:
        b.pages("docs").run(laceleaf_tools.ocr_pages(engine="two_columns_ocr"), into="page_text")
        b["docs"].run(
            laceleaf_tools.extract(schema=VendorOnly, source=b["page_text"], engine="two_columns_ext"),
            into="filings",
            strict=True,
        )
        cites = [b.read(ref) for (ref,) in b.sql("SELECT cite FROM filings_evidence").fetchall()]
        # Must emit one citation per exact measured line box, NEVER a single min/max union box covering gutter space.
        assert sorted(c.bbox for c in cites if c.bbox is not None) == [
            (0.08, 0.10, 0.42, 0.15),
            (0.58, 0.22, 0.92, 0.27),
        ]
        assert len(cites) == 2
        assert all(c.label == "vendor" and c.meta == {"model_page": 1, "grounding": "ocr_match"} for c in cites)
    finally:
        laceleaf_tools.unregister_ocr_engine("two_columns_ocr")
        laceleaf_tools.unregister_extractor("two_columns_ext")
