"""Page.chars() and Page.rects(): per-char boxes keyed by page-text offsets, and drawn path boxes, on one PDF page."""
import re
from pathlib import Path

import pytest
from conftest import pdf_bytes
from test_pdfium_text import _pdf, unicode_pdf

import laceleaf

EPS = 1e-9
# Two lines with descenders, then a filled 30 x 1 pt rect across the middle of "word" (x 109.5-134.7, y 720-726.5).
STRUCK = b"BT /F1 12 Tf 14 TL 72 720 Td (Struck word here) Tj T* (gypsy second line) Tj ET 0 0 0 rg 108 723 28 1 re f"


def on_page(b: laceleaf.Bucket, pdf: Path, make):  # type: ignore[no-untyped-def]
    """Run `make(page)` inside a tool over the PDF's first page and return what it captured."""
    seen: dict[str, object] = {}
    errors: list[BaseException] = []
    name = re.sub(r"\W", "_", pdf.stem)
    b.add_files(name, [pdf])

    @laceleaf.tool(columns={"n": int})
    def probe(page: laceleaf.Page):  # type: ignore[no-untyped-def]
        if page.number == 1:
            try:
                seen.update(make(page))
            except Exception as exc:  # re-raised below so the test shows the real error, not a missing key
                errors.append(exc)
        yield {"n": 1, "cite": page.cite()}

    b.run(probe, over=b.pages(name), into=f"{name}_probe")
    if errors:
        raise errors[0]
    return seen


def words(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def inside(inner: laceleaf.Box, outer: laceleaf.Box) -> bool:
    return (
        outer.x0 - EPS <= inner.x0 and inner.x1 <= outer.x1 + EPS
        and outer.y0 - EPS <= inner.y0 and inner.y1 <= outer.y1 + EPS
    )


def capture(page: laceleaf.Page) -> dict[str, object]:
    text = page.text()
    return {
        "text": text,
        "chars": page.chars(),
        "rects": page.rects(),
        "number": page.number,
        "words": {span: page.cite(start=span[0], end=span[1]).highlights() for span in words(text)},
    }


def struck_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "struck.pdf"
    path.write_bytes(pdf_bytes([STRUCK]))
    return path


@pytest.fixture(params=["crlf", "unicode", "rotated"])
def multiline(request, tmp_path):  # type: ignore[no-untyped-def]
    if request.param == "crlf":
        return struck_pdf(tmp_path)
    lines = ["Café 😀 naïve résumé", "second line inter-", "national third"]
    extra = " /Rotate 90" if request.param == "rotated" else ""
    return unicode_pdf(tmp_path / f"{request.param}.pdf", lines, extra=extra)


def test_every_char_offset_indexes_page_text(b, multiline):
    seen = on_page(b, multiline, capture)
    text, chars = seen["text"], seen["chars"]
    assert "\n" in text and "\r" not in text
    assert chars, "a page with a text layer has chars"
    for c in chars:
        assert text[c.offset] == c.char
    # Every visible char of the page text has exactly one record, in page-text order; whitespace has none.
    assert [c.offset for c in chars] == [i for i, ch in enumerate(text) if not ch.isspace()]


def test_offsets_after_a_line_break_do_not_drift(b, tmp_path):
    seen = on_page(b, struck_pdf(tmp_path), capture)
    text = seen["text"]
    assert text == "Struck word here\ngypsy second line"
    by_offset = {c.offset: c for c in seen["chars"]}
    second = text.index("second")
    assert "".join(by_offset[i].char for i in range(second, second + 6)) == "second"
    # The second line sits below the first (top-left coordinates).
    assert by_offset[second].box.y0 > by_offset[0].box.y1 - 0.01


def test_hyphen_pdfium_reports_as_u0002_is_a_dash_char(b, tmp_path):
    pdf = unicode_pdf(tmp_path / "hyphen.pdf", ["second line inter-", "national third"])
    seen = on_page(b, pdf, capture)
    dash = seen["text"].index("-")
    (c,) = [c for c in seen["chars"] if c.offset == dash]
    assert c.char == "-"


def test_cite_by_char_offsets_covers_those_char_boxes(b, multiline):
    seen = on_page(b, multiline, capture)
    by_offset = {c.offset: c for c in seen["chars"]}
    assert seen["words"]
    for (start, end), highlights in seen["words"].items():
        assert highlights, (start, end)
        for i in range(start, end):
            box = by_offset[i].box
            assert any(inside(box, h) for h in highlights), (seen["text"][start:end], box, highlights)


def test_char_boxes_follow_cite_box_conventions(b, multiline):
    seen = on_page(b, multiline, capture)
    sample = next(iter(seen["words"].values()))[0]
    for c in seen["chars"]:
        box = c.box
        assert isinstance(box, laceleaf.Box)
        assert 0.0 <= box.x0 < box.x1 <= 1.0 and 0.0 <= box.y0 < box.y1 <= 1.0
        assert box.page == seen["number"] == sample.page
        assert (box.width, box.height) == (sample.width, sample.height)


def test_char_box_is_normalized_top_left(b, tmp_path):
    seen = on_page(b, struck_pdf(tmp_path), capture)
    s = seen["chars"][0]
    assert s.char == "S" and (s.box.width, s.box.height) == (612.0, 792.0)
    # Helvetica "S" at x=72, baseline 720, 12 pt: PDFium's tight box is about 72.6-79.4 x 719.8-728.8 pt.
    assert s.box.x0 == pytest.approx(72.6 / 612, abs=0.002) and s.box.x1 == pytest.approx(79.4 / 612, abs=0.002)
    assert s.box.y0 == pytest.approx((792 - 728.8) / 792, abs=0.002)
    assert s.box.y1 == pytest.approx((792 - 719.8) / 792, abs=0.002)


def test_rotated_char_boxes_are_in_display_coordinates(b, tmp_path):
    pdf = unicode_pdf(tmp_path / "rot.pdf", ["Rotated quote here"], extra=" /Rotate 90")
    seen = on_page(b, pdf, capture)
    (box,) = seen["words"][(8, 13)]
    assert (box.width, box.height) == (792.0, 612.0)
    q = seen["chars"][7]
    assert q.char == "q" and inside(q.box, box)
    # /Rotate 90: display y grows with PDF x, so later chars sit lower on the displayed page.
    assert seen["chars"][8].box.y0 > q.box.y0


def test_size_is_the_rendered_font_size(b, tmp_path):
    plain = tmp_path / "plain.pdf"
    plain.write_bytes(pdf_bytes([b"BT /F1 12 Tf 72 720 Td (Twelve) Tj ET"]))
    # Georgia bills set a 1 pt font and carry the scale in the text matrix; the size is still 12.
    scaled = tmp_path / "scaled.pdf"
    scaled.write_bytes(pdf_bytes([b"BT /F1 1 Tf 12 0 0 12 72 720 Tm (Twelve) Tj ET"]))
    for pdf in (plain, scaled):
        seen = on_page(b, pdf, capture)
        assert [c.size for c in seen["chars"]] == pytest.approx([12.0] * 6, abs=0.01)


@pytest.mark.parametrize(
    "matrix",
    [
        "2 0 0 1 72 720",  # stretched to twice the width: glyphs are wider, not taller
        "0.5 0 0 1 72 720",  # condensed to half the width
        "0 1 -1 0 300 400",  # rotated 90 degrees
        "0 2 -1 0 300 400",  # rotated and stretched along the baseline
    ],
)
def test_size_ignores_horizontal_stretch_and_rotation(b, tmp_path, matrix):
    pdf = tmp_path / "stretch.pdf"
    pdf.write_bytes(pdf_bytes([f"BT /F1 12 Tf {matrix} Tm (Twelve) Tj ET".encode()]))
    seen = on_page(b, pdf, capture)
    assert [c.size for c in seen["chars"]] == pytest.approx([12.0] * 6, abs=0.01)


def test_page_without_text_has_no_chars(b, tmp_path):
    blank = tmp_path / "blank.pdf"
    blank.write_bytes(pdf_bytes([b"0 0 0 rg 100 100 50 50 re f"]))
    seen = on_page(b, blank, capture)
    assert seen["text"] == "" and seen["chars"] == ()
    (rect,) = seen["rects"]
    assert rect.rect == pytest.approx((100 / 612, (792 - 150) / 792, 150 / 612, (792 - 100) / 792), abs=0.001)


def test_rects_find_a_strike_line_over_known_chars(b, tmp_path):
    seen = on_page(b, struck_pdf(tmp_path), capture)
    text = seen["text"]
    (rule,) = seen["rects"]
    assert isinstance(rule, laceleaf.Box) and (rule.page, rule.width, rule.height) == (1, 612.0, 792.0)
    assert rule.rect == pytest.approx((108 / 612, (792 - 724) / 792, 136 / 612, (792 - 723) / 792), abs=0.001)
    mid = (rule.y0 + rule.y1) / 2
    struck = "".join(
        c.char for c in seen["chars"]
        if rule.x0 <= (c.box.x0 + c.box.x1) / 2 <= rule.x1 and c.box.y0 < mid < c.box.y1
    )
    assert struck == "word"
    assert text[text.index("word"):text.index("word") + 4] == struck


def test_rects_inside_a_form_xobject_are_in_page_coordinates(b, tmp_path):
    form = b"0 0 28 1 re f"
    pdf = _pdf(
        tmp_path / "form.pdf",
        b"BT /F1 12 Tf 72 720 Td (Struck word here) Tj ET q 1 0 0 1 100 0 cm /X1 Do Q",
        fonts=b"<< /Font << /F1 5 0 R >> /XObject << /X1 6 0 R >> >>",
        objects=(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Matrix [1 0 0 1 8 723] /Length %d >> stream\n"
            % len(form) + form + b"\nendstream",
        ),
    )
    seen = on_page(b, pdf, capture)
    (rule,) = seen["rects"]
    # The form's cm (x+100) and its /Matrix (x+8, y+723) both apply: the rule spans x 108-136, y 723-724.
    assert rule.rect == pytest.approx((108 / 612, (792 - 724) / 792, 136 / 612, (792 - 723) / 792), abs=0.001)
