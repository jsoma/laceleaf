"""Page text comes from PDFium, so citation offsets index the characters PDFium has boxes for."""
from contextlib import closing
from pathlib import Path

import pypdfium2 as pdfium
import pytest

import laceleaf
import laceleaf_tools
from laceleaf.pdfs.ops import pdfium_text


def _pdf(path: Path, stream: bytes, *, fonts: bytes, extra: str = "", objects: tuple[bytes, ...] = ()) -> Path:
    """Write a one-page PDF from a raw content stream; objects 5+ are the font and any extra objects."""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]{extra} /Contents 4 0 R /Resources {fonts.decode()} >>".encode(),
        b"<< /Length %d >> stream\n" % len(stream) + stream + b"\nendstream",
        *objects,
    ]
    out, offsets = bytearray(b"%PDF-1.7\n"), []
    for n, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj " % n + body + b" endobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(bytes(out))
    return path


def unicode_pdf(path: Path, lines: list[str], *, extra: str = "") -> Path:
    """Lines of arbitrary Unicode (emoji included) via an Identity-H font whose ToUnicode CMap names each glyph."""
    chars = sorted({ch for line in lines for ch in line})
    gid = {ch: i + 1 for i, ch in enumerate(chars)}
    pairs = " ".join(f"<{gid[ch]:04X}> <{ch.encode('utf-16-be').hex().upper()}>" for ch in chars)
    cmap = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T def /CMapType 2 def "
        f"1 begincodespacerange <0000> <FFFF> endcodespacerange {len(chars)} beginbfchar {pairs} endbfchar "
        "endcmap CMapName currentdict /CMap defineresource pop end end"
    ).encode()
    ops = ["BT /F1 12 Tf 14 TL 72 720 Td"]
    for i, line in enumerate(lines):
        ops.extend((["T*"] if i else []) + ["<" + "".join(f"{gid[ch]:04X}" for ch in line) + "> Tj"])
    stream = " ".join([*ops, "ET"]).encode()
    return _pdf(
        path,
        stream,
        fonts=b"<< /Font << /F1 5 0 R >> >>",
        extra=extra,
        objects=(
            b"<< /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding /Identity-H /DescendantFonts [6 0 R] "
            b"/ToUnicode 7 0 R >>",
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica "
            b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 600 >>",
            b"<< /Length %d >> stream\n" % len(cmap) + cmap + b"\nendstream",
        ),
    )


def helvetica_pdf(path: Path, stream: bytes) -> Path:
    return _pdf(
        path,
        stream,
        fonts=b"<< /Font << /F1 5 0 R >> >>",
        objects=(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",),
    )


def pdfium_char_span(path: Path, first: int, count: int) -> tuple[float, float, float, float]:
    """Union of PDFium's own char boxes for chars [first, first + count), in PDF points (left, bottom, right, top)."""
    with closing(pdfium.PdfDocument(str(path))) as doc, closing(doc[0]) as page, closing(page.get_textpage()) as tp:
        boxes = [tp.get_charbox(i) for i in range(first, first + count)]
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def cite_on_page(b: laceleaf.Bucket, pdf: Path, make: object) -> dict[str, object]:
    """Run `make(page)` once over the PDF's only page and return what it captured."""
    seen: dict[str, object] = {}
    name = pdf.stem.replace("-", "_")
    b.add_files(name, [pdf])

    @laceleaf.tool(columns={"n": int})
    def probe(page: laceleaf.Page):  # type: ignore[no-untyped-def]
        seen.update(make(page))  # type: ignore[operator]
        cites = {k: v for k, v in seen.items() if isinstance(v, laceleaf.Citation)} or {"page": page.cite()}
        for key, cite in cites.items():
            yield {"key": key, "n": 1, "cite": cite}

    assert b.run(probe, over=b.pages(name), into=f"{name}_probe").summary.with_results == 1
    return seen


def test_unicode_offsets_are_python_string_offsets(b, tmp_path):
    pdf = unicode_pdf(tmp_path / "unicode.pdf", ["Café 😀 naïve résumé", "second line ok"])

    def make(page: laceleaf.Page) -> dict[str, object]:
        return {"text": page.text(), "cite": page.cite("naïve"), "emoji": page.cite("😀")}

    seen = cite_on_page(b, pdf, make)
    text = seen["text"]
    assert text == "Café 😀 naïve résumé\nsecond line ok"
    cite, emoji = seen["cite"], seen["emoji"]
    assert (cite.start, cite.end) == (text.index("naïve"), text.index("naïve") + len("naïve"))
    assert (emoji.start, emoji.end) == (text.index("😀"), text.index("😀") + 1)
    assert cite.text[cite.start:cite.end] == "naïve"

    # PDFium holds the emoji as two UTF-16 chars, so "naïve" is PDFium chars 8..12 while it is str index 7..11.
    left, _bottom, right, _top = pdfium_char_span(pdf, 8, 5)
    (box,) = b.read(str(cite)).highlights()
    assert box.x0 == pytest.approx(left / 612, abs=0.004)
    assert box.x1 == pytest.approx(right / 612, abs=0.004)
    assert 0 < box.y0 < (792 - 720) / 792 < box.y1


def test_spacing_and_ligatures_follow_pdfium(b, tmp_path):
    # Literal runs of spaces and an "fi" ligature glyph (0xAE in StandardEncoding).
    pdf = helvetica_pdf(tmp_path / "spacing.pdf", b"BT /F1 12 Tf 72 720 Td (Paid   the \xaenal office) Tj ET")
    seen = cite_on_page(b, pdf, lambda page: {"text": page.text(), "cite": page.cite("final")})
    assert seen["text"] == "Paid the final office"
    (box,) = seen["cite"].highlights()
    assert box.x1 > box.x0


def test_line_breaks_are_newlines_and_a_quote_can_span_them(b, tmp_path):
    pdf = unicode_pdf(tmp_path / "lines.pdf", ["first line ends", "second line inter-", "national third"])

    def make(page: laceleaf.Page) -> dict[str, object]:
        text = page.text()
        return {"text": text, "cite": page.cite("ends\nsecond")}

    seen = cite_on_page(b, pdf, make)
    assert "\r" not in seen["text"]
    # PDFium joins a word hyphenated across lines and keeps the hyphen glyph (it reports U+0002 for it).
    assert seen["text"] == "first line ends\nsecond line inter-national third"
    boxes = b.read(str(seen["cite"])).highlights()
    assert len(boxes) == 2
    upper, lower = sorted(boxes, key=lambda bx: bx.y0)
    assert upper.y1 <= lower.y0 + 1e-6
    assert upper.x0 > lower.x0


def test_rotated_page_highlight_is_in_display_coordinates(b, tmp_path):
    pdf = unicode_pdf(tmp_path / "rotated.pdf", ["Rotated quote here"], extra=" /Rotate 90")
    seen = cite_on_page(b, pdf, lambda page: {"text": page.text(), "cite": page.cite("quote")})
    assert seen["text"] == "Rotated quote here"
    (box,) = b.read(str(seen["cite"])).highlights()
    assert (box.width, box.height) == (792.0, 612.0)
    left, bottom, right, top = pdfium_char_span(pdf, len("Rotated "), len("quote"))
    # /Rotate 90 turns the page clockwise: display x follows PDF y, display y follows PDF x.
    assert box.x0 == pytest.approx(bottom / 792, abs=0.01) and box.x1 == pytest.approx(top / 792, abs=0.01)
    assert box.y0 == pytest.approx(left / 612, abs=0.004) and box.y1 == pytest.approx(right / 612, abs=0.004)


def test_cropped_page_highlight_is_relative_to_the_crop(b, tmp_path):
    pdf = unicode_pdf(tmp_path / "cropped.pdf", ["Cropped quote here"], extra=" /CropBox [50 600 350 750]")
    seen = cite_on_page(b, pdf, lambda page: {"text": page.text(), "cite": page.cite("quote")})
    assert seen["text"] == "Cropped quote here"
    (box,) = b.read(str(seen["cite"])).highlights()
    assert (box.width, box.height) == (300.0, 150.0)
    left, _bottom, right, _top = pdfium_char_span(pdf, len("Cropped "), len("quote"))
    assert box.x0 == pytest.approx((left - 50) / 300, abs=0.006)
    assert box.x1 == pytest.approx((right - 50) / 300, abs=0.006)
    assert box.y0 < (750 - 720) / 150 < box.y1


def test_crop_box_that_cuts_a_line_keeps_the_text_inside_it(b, tmp_path):
    # The reviewer's fixture: the crop hides the first line (y=720) and keeps the second (y=706).
    # PDFium's bounded text extraction drops chars at the crop edge; the char-list range keeps them.
    pdf = unicode_pdf(tmp_path / "crop.pdf", ["SECRET FIRST", "VISIBLE"], extra=" /CropBox [40 700 350 716]")
    seen = cite_on_page(b, pdf, lambda page: {"text": page.text(), "cite": page.cite("VISIBLE")})
    assert "VISIBLE" in seen["text"]
    (box,) = b.read(str(seen["cite"])).highlights()
    assert (box.width, box.height) == (310.0, 16.0)
    left, _bottom, right, _top = pdfium_char_span(pdf, seen["text"].index("VISIBLE") + 1, len("VISIBLE"))
    assert box.x0 == pytest.approx((left - 40) / 310, abs=0.006)
    assert box.x1 == pytest.approx((right - 40) / 310, abs=0.006)


def test_repeated_quote_selected_by_offset_gives_distinct_boxes(b, tmp_path):
    # An astral emoji first: PDFium counts it as two UTF-16 chars, str as one, so every later offset shifts by one.
    pdf = unicode_pdf(tmp_path / "repeat.pdf", ["😀 Paid  on Monday,  Paid again"])

    def make(page: laceleaf.Page) -> dict[str, object]:
        text = page.text()
        first = text.index("Paid")
        second = text.index("Paid", first + 1)
        return {"text": text, "first": page.cite("Paid", at=first), "second": page.cite("Paid", at=second)}

    seen = cite_on_page(b, pdf, make)
    # PDFium keeps one char for a run of literal spaces, so the text has single spaces.
    assert seen["text"] == "😀 Paid on Monday, Paid again"
    (h1,) = b.read(str(seen["first"])).highlights()
    (h2,) = b.read(str(seen["second"])).highlights()
    assert h1 != h2 and h2.x0 > h1.x1
    for (cite, box), pdfium_at in zip(((seen["first"], h1), (seen["second"], h2)), (3, len("😀 Paid on Monday, ") + 1)):
        assert cite.start == pdfium_at - 1
        left, _b, right, _t = pdfium_char_span(pdf, pdfium_at, 4)
        assert box.x0 == pytest.approx(left / 612, abs=0.004) and box.x1 == pytest.approx(right / 612, abs=0.004)


def test_scanned_page_without_text_layer_has_empty_text_and_goes_to_ocr(b, tmp_path):
    from PIL import Image

    scan = tmp_path / "scan.pdf"
    Image.new("RGB", (300, 200), "white").save(scan, "PDF", resolution=72.0)
    seen = cite_on_page(b, scan, lambda page: {"text": page.text()})
    assert seen["text"] == ""

    calls: list[int] = []

    def fake_ocr(image) -> list[dict]:
        calls.append(1)
        return [{"text": "OCR TEXT", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    laceleaf_tools.register_ocr_engine("pdfium_text_fake_ocr", fake_ocr, version="1")
    try:
        b.pages("scan").run(laceleaf_tools.ocr_pages(engine="pdfium_text_fake_ocr"), into="scan_text")
    finally:
        laceleaf_tools.unregister_ocr_engine("pdfium_text_fake_ocr")
    assert calls == [1]
    assert b.sql("SELECT text, method FROM scan_text").fetchall() == [("OCR TEXT", "ocr:pdfium_text_fake_ocr")]


def test_unpaired_surrogate_keeps_later_offsets_aligned(b, tmp_path):
    # The reviewer's fixture: a malformed ToUnicode CMap maps "!" to a lone high surrogate on every line.
    body = b"BT /F1 18 Tf 50 700 Td (A! TOP) Tj 0 -80 Td (A! TARGET) Tj 0 -80 Td (A! TARGET) Tj ET"
    cmap = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def "
        b"/CMapName /Unicode def /CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange "
        b"3 beginbfrange <00> <20> <0000> <22> <40> <0022> <41> <FF> <0041> endbfrange "
        b"1 beginbfchar <21> <D83D> endbfchar endcmap CMapName currentdict /CMap defineresource pop end end"
    )
    pdf = _pdf(
        tmp_path / "surrogate.pdf",
        body,
        fonts=b"<< /Font << /F1 5 0 R >> >>",
        objects=(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
            b"<< /Length %d >> stream\n" % len(cmap) + cmap + b"\nendstream",
        ),
    )

    def make(page: laceleaf.Page) -> dict[str, object]:
        text = page.text()
        return {"text": text, "cite": page.cite("TARGET", at=text.rindex("TARGET"))}

    seen = cite_on_page(b, pdf, make)
    # Each unpaired UTF-16 unit is one replacement char, so str offsets still count PDFium's text units.
    assert seen["text"].count("�") == 3 and seen["text"].count("TARGET") == 2
    (box,) = b.read(str(seen["cite"])).highlights()
    # The second TARGET is printed at y=540: display y0 is near (792 - 540 - 18) / 792.
    assert 0.27 < box.y0 < 0.34


class _FakeTextPage:
    """A PDFium text page stand-in: the text plus one box per char."""

    def __init__(self, text: str, boxes: list[tuple[float, float, float, float]]) -> None:
        self.text, self.boxes = text, boxes
        self.raw = None

    def count_chars(self) -> int:
        return len(self.text)

    def get_text_range(self, index: int, count: int, errors: str = "strict") -> str:
        return self.text[index : index + count]

    def get_charbox(self, index: int, loose: bool = False) -> tuple[float, float, float, float]:
        return self.boxes[index]


def _distinct_boxes(n: int) -> list[tuple[float, float, float, float]]:
    return [(500.0 - 6 * i, 700.0, 505.0 - 6 * i, 710.0) for i in range(n)]


def test_arabic_lam_alef_ligature_is_put_back_in_logical_order():
    # PDFium reports the lam-alef ligature glyph of "الأمم" as alef then lam, both on the glyph's one box.
    broken = "األمم المتحدة"
    boxes = _distinct_boxes(len(broken))
    boxes[2] = boxes[1]
    raw, text = pdfium_text(_FakeTextPage(broken, boxes))
    assert text == "الأمم المتحدة"
    assert raw == text
    assert len(text) == len(broken)


def test_lam_meem_ligature_is_put_back_in_logical_order():
    broken = "املطبعة"
    boxes = _distinct_boxes(len(broken))
    boxes[2] = boxes[1]
    assert pdfium_text(_FakeTextPage(broken, boxes))[1] == "المطبعة"


def test_in_order_lam_alef_and_separate_letters_are_left_alone():
    # "اطلاعات": a font that reports the lam-alef ligature in order, on one box.
    word = "اطلاعات"
    boxes = _distinct_boxes(len(word))
    boxes[3] = boxes[2]
    assert pdfium_text(_FakeTextPage(word, boxes))[1] == word
    # "إلى", "علم": alef or meem really comes before lam, each on its own box.
    for word in ("باللغة", "إلى", "ال", "علم"):
        raw, text = pdfium_text(_FakeTextPage(word, _distinct_boxes(len(word))))
        assert text == word


def test_lam_alef_fix_keeps_offsets_after_an_astral_char():
    broken = "𝐀 األمم"
    # PDFium indexes UTF-16 units: the astral char takes two char slots.
    units = "𝐀 األمم"
    boxes = _distinct_boxes(len(units))
    boxes[5] = boxes[4]
    page = _FakeTextPage(broken, boxes)
    page.count_chars = lambda: len(units)  # type: ignore[method-assign]
    page.get_text_range = lambda index, count, errors="strict": broken  # type: ignore[method-assign]
    _, text = pdfium_text(page)
    assert text == "𝐀 الأمم"


@pytest.fixture
def same_text_and_char_index(monkeypatch):  # type: ignore[no-untyped-def]
    # _FakeTextPage has no PDFium handle; in these texts every text index is its char index.
    import laceleaf.pdfs.ops

    monkeypatch.setattr(laceleaf.pdfs.ops.pdfium_c, "FPDFText_GetCharIndexFromTextIndex", lambda _page, index: index)


def test_blank_glyph_decoded_as_a_letter_reads_as_a_space(same_text_and_char_index):
    # A subset font with no ToUnicode or /Encoding draws its space with a high code that PDFium decodes as "Ä".
    # The glyph has no ink: its box is a few thousandths of a point tall.
    broken = "InvoiceÄDate"
    boxes = _distinct_boxes(len(broken))
    left, bottom, right, _ = boxes[7]
    boxes[7] = (left, bottom, right, bottom + 0.008)
    raw, text = pdfium_text(_FakeTextPage(broken, boxes))
    assert text == "Invoice Date"
    assert raw == text and len(text) == len(broken)


def test_inked_accents_and_inkless_marks_are_kept(same_text_and_char_index):
    # Accented letters draw ink and stay. A combining accent, a zero-width joiner, or an emoji whose glyph the font
    # lacks draws nothing but was mapped on purpose, so it stays too.
    for word, blank in (("Café Ä€", None), ("e\u0301te", 1), ("\u0915\u200d\u0937", 1), ("a \U0001f600 b", 2)):
        boxes = _distinct_boxes(len(word))
        if blank is not None:
            left, bottom, right, _ = boxes[blank]
            boxes[blank] = (left, bottom, right, bottom)
        assert pdfium_text(_FakeTextPage(word, boxes))[1] == word
