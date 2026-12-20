"""Embedded words split at PDFium spaces and at unspaced gaps wider than the line's letter spacing, measured on
glyph advances: a capital with a wide advance, fixed-pitch kana and an RTL word with tatweel stay whole."""
from __future__ import annotations

from pathlib import Path

import pytest

from laceleaf.pdfs.words import extract_page_embedded_words
from laceleaf_tools.pdfs._pdf import extract_region_embedded_words, inspect_page_for_text

# Helvetica AFM advances (per 1000 em) for the Latin chars used below.
HELVETICA = {" ": 278, "I": 278, "R": 722, "c": 500, "d": 556, "e": 556, "i": 222, "n": 556, "o": 556, "p": 556,
             "r": 333, "t": 278, "Q": 778, "y": 500, "A": 667, "m": 833, "u": 556, "1": 556, "2": 556, "$": 556,
             "0": 556, ".": 278}


def font_pdf(path: Path, stream: bytes, *, widths: dict[int, int], to_unicode: dict[int, str] | None = None) -> Path:
    """A one-page PDF whose /F1 is Helvetica with /Widths for codes 32..126 (`widths`, else 556) and an optional
    ToUnicode CMap, so the advance of each glyph and the text PDFium reads for it are both set by the test."""
    width_list = " ".join(str(widths.get(code, 556)) for code in range(32, 127))
    font = f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 126 /Widths [{width_list}]"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> "
        b"/Contents 5 0 R >>",
    ]
    if to_unicode:
        pairs = " ".join(f"<{code:02X}> <{text.encode('utf-16-be').hex().upper()}>" for code, text in to_unicode.items())
        cmap = (
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T def /CMapType 2 def "
            f"1 begincodespacerange <00> <FF> endcodespacerange {len(to_unicode)} beginbfchar {pairs} endbfchar "
            "endcmap CMapName currentdict /CMap defineresource pop end end"
        ).encode()
        font += " /ToUnicode 6 0 R"
    objects.append((font + " >>").encode())
    objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
    if to_unicode:
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap))
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
    return path


def _words(pdf: Path) -> list[str]:
    """Word texts from the read_pages path, checked against the cached-chars path and a whole-page region."""
    decision, words = inspect_page_for_text(str(pdf), 1)
    assert decision.needs_ocr is False
    texts = [w["text"] for w in words]
    cached, _w, _h = extract_page_embedded_words(str(pdf), 1)
    from laceleaf.units import Box

    region = extract_region_embedded_words(str(pdf), 1, Box(0.0, 0.0, 1.0, 1.0, page=1))
    assert [w["text"] for w in cached] == texts
    assert [w["text"] for w in region] == texts
    return texts


def _helvetica(**overrides: int) -> dict[int, int]:
    return {ord(ch): width for ch, width in {**HELVETICA, **overrides}.items()}


def test_capital_with_wide_advance_stays_in_its_word(tmp_path: Path) -> None:
    # mr_5727 p1: the heading font gives "I" a wide advance and a thin stem, so its ink gap to "n" (about 7 pt at
    # 16 pt) looks like a word break while the next glyph starts where the "I" advance ends.
    pdf = font_pdf(tmp_path / "incident.pdf", b"BT /F1 16 Tf 72 700 Td (Incident Report) Tj ET",
                   widths=_helvetica(I=600))
    assert _words(pdf) == ["Incident", "Report"]


def test_fixed_pitch_kana_stay_one_word(tmp_path: Path) -> None:
    # pdf_sample_land_registry_japan p1: full-width cells (advance = font size) hold narrower kana, so the ink gap
    # between キ and ャ is 3 pt at 8.4 pt; the cells themselves touch.
    word = "キャメルジャパン"
    codes = {"キ": ord("i"), "ャ": ord("l"), "メ": ord("."), "ル": ord(","), "ジ": ord("j"), "パ": ord("!"),
             "ン": ord(":")}
    text = bytes(codes[ch] for ch in word).decode("latin-1")
    stream = f"BT /F1 8.4 Tf 72 700 Td ({text}) Tj ET".encode("latin-1")
    pdf = font_pdf(tmp_path / "kana.pdf", stream, widths={code: 1000 for code in codes.values()},
                   to_unicode={code: ch for ch, code in codes.items()})
    assert _words(pdf) == [word]


def test_rtl_word_with_tatweel_stays_whole(tmp_path: Path) -> None:
    # An Arabic word in logical order, each glyph placed right to left at its own origin with touching advances;
    # the glyphs' ink (narrow Helvetica marks standing in for Arabic letters) leaves gaps of 5 pt at 12 pt.
    word = "أحكـــام"
    codes = {"أ": ord("i"), "ح": ord("l"), "ك": ord("j"), "ـ": ord("."), "ا": ord("!"), "م": ord(":")}
    ops, x = [b"BT /F1 12 Tf"], 300.0
    for ch in word:
        x -= 7.2
        ops.append(b"1 0 0 1 %.2f 700 Tm (%s) Tj" % (x, bytes([codes[ch]])))
    ops += [b"1 0 0 1 %.2f 700 Tm (%s) Tj" % (x - 12.0, bytes([codes["م"]])), b"ET"]
    pdf = font_pdf(tmp_path / "tatweel.pdf", b"\n".join(ops), widths={code: 600 for code in codes.values()},
                   to_unicode={code: ch for ch, code in codes.items()})
    # The lone "م" sits 4.8 pt past the word's last advance with no space in the text: a column gap, so it splits.
    assert _words(pdf) == [word, "م"]


@pytest.mark.parametrize("spacing", [0.0, 2.5])
def test_unspaced_column_gap_splits_and_letter_spacing_does_not(tmp_path: Path, spacing: float) -> None:
    # Two table cells drawn with no space char between them, 14 pt apart; with 2.5 pt letter spacing (Tc) every
    # glyph gap grows, the cell gap is still wider than the line's letter spacing.
    qty_end = 72.0 + 10 * (778 + 278 + 500) / 1000 + 3 * spacing
    stream = b"BT /F1 10 Tf %.1f Tc 1 0 0 1 72 700 Tm (Qty) Tj 1 0 0 1 %.2f 700 Tm (Amount) Tj ET" % (
        spacing, qty_end + 14.0
    )
    pdf = font_pdf(tmp_path / f"cells_{spacing}.pdf", stream, widths=_helvetica())
    assert _words(pdf) == ["Qty", "Amount"]


def test_box_drawing_rule_is_its_own_word(tmp_path: Path) -> None:
    # Registry tables draw cell borders as box-drawing chars in the text stream, right against the cell text.
    codes = {"│": ord("|"), "平": ord("i"), "成": ord("l")}
    stream = b"BT /F1 8.4 Tf 72 700 Td (|il|) Tj ET"
    pdf = font_pdf(tmp_path / "rule.pdf", stream, widths={code: 1000 for code in codes.values()},
                   to_unicode={code: ch for ch, code in codes.items()})
    assert _words(pdf) == ["│", "平成", "│"]
