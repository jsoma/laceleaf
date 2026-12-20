"""`Relation.search(..., highlights=True)` gives the page boxes of every match in each hit row."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from conftest import pdf_bytes
from test_cite_show_highlights import _iou, _scan

import laceleaf
import laceleaf_tools

LINE_1 = "Staff said the water main replacement starts in May."
LINE_2 = "Residents asked whether water service would stop."


def _text_pdf(path: Path) -> Path:
    path.write_bytes(pdf_bytes([
        f"BT /F1 12 Tf 72 700 Td ({LINE_1}) Tj ET BT /F1 12 Tf 72 400 Td ({LINE_2}) Tj ET".encode()
    ]))
    return path


def _char_union(path: Path, text_start: int, text_end: int) -> tuple[float, float, float, float]:
    """The normalized top-left union of PDFium's char boxes for page-text chars [text_start, text_end)."""
    doc = pdfium.PdfDocument(str(path))
    with closing(doc[0]) as page, closing(page.get_textpage()) as textpage:
        w, h = page.get_size()
        boxes = [textpage.get_charbox(i) for i in range(text_start, text_end)]
    doc.close()
    left, bottom = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, top = max(b[2] for b in boxes), max(b[3] for b in boxes)
    return left / w, 1 - top / h, right / w, 1 - bottom / h


def _rects(row: dict) -> list[tuple[float, float, float, float]]:
    return [(h["x0"], h["y0"], h["x1"], h["y1"]) for h in row["highlights"]]


def _page_text(b: laceleaf.Bucket, pdf: Path) -> laceleaf.Relation:
    b.add_files("docs", [pdf])
    b.pages("docs").run(laceleaf_tools.ocr_pages(), into="page_text", strict=True)
    return b["page_text"]


def test_phrase_on_a_text_layer_page_is_one_box(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = _text_pdf(tmp_path / "minutes.pdf")
    rel = _page_text(b, pdf)
    (row,) = rel.search('"water main replacement"', highlights=True).rows()
    assert row["method"] == "embedded"
    text = row["text"]
    start = text.index("water main replacement")
    # Tantivy also marks the lone "water" on line 2; it is not the phrase, so it gets no box.
    (phrase,) = row["highlights"]
    assert phrase["page"] == 1
    assert _iou(_rects(row)[0], _char_union(pdf, start, start + len("water main replacement"))) >= 0.5
    # The same box a citation of that match gives.
    cite = b.cite(row["unit_ref"], field="text", start=start, end=start + len("water main replacement"))
    assert cite.to_dict()["highlights"] == [{k: phrase[k] for k in ("x0", "y0", "x1", "y1")}]


def test_every_match_in_the_row_gets_a_box(b: laceleaf.Bucket, tmp_path: Path) -> None:
    rel = _page_text(b, _text_pdf(tmp_path / "minutes.pdf"))
    (row,) = rel.search("water", highlights=True).rows()
    first, second = _rects(row)
    assert first[1] < 0.15 and second[1] > 0.45  # one on each line, far apart


def test_phrase_on_a_scanned_page_is_its_word_boxes(b: laceleaf.Bucket, tmp_path: Path) -> None:
    truth = _scan(tmp_path / "scan.pdf")
    rel = _page_text(b, tmp_path / "scan.pdf")
    (row,) = rel.search('"cemetery budget"', highlights=True).rows()
    assert row["method"] == "ocr:rapidocr"
    (rect,) = _rects(row)
    want = (truth["cemetery"][0], truth["cemetery"][1], truth["budget"][2], truth["budget"][3])
    assert _iou(rect, want) >= 0.5


def test_plain_table_rows_get_empty_lists(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "text": "the water main broke"}], key="id")
    (row,) = b["notes"].search("water", highlights=True).rows()
    assert row["highlights"] == []
    assert b.core._unsaved_cites == {}


def test_highlights_are_off_by_default(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "text": "the water main broke"}], key="id")
    assert "highlights" not in b["notes"].search("water").columns
    assert "highlights" not in b["notes"].search("water", snippets=True).columns
    assert b["notes"].search("nothing", highlights=True).columns[-1] == "highlights"


def test_highlights_must_be_a_bool(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "text": "the water main broke"}], key="id")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["notes"].search("water", highlights="yes").rows()  # type: ignore[arg-type]
    assert exc.value.code == "invalid_argument"


def test_phrase_occurrences_skip_stray_words_and_span_stopwords() -> None:
    from laceleaf.search.fts import _occurrences, _phrase_terms
    from laceleaf.search.fts_index import _build_tantivy_analyzer, _FtsOptions

    analyzer = _build_tantivy_analyzer(_FtsOptions(query="x"))
    text = "The Board of Trustees met. The board chair spoke."
    spans = [{"start": m, "end": m + len(w)} for w, m in (("Board", 4), ("Trustees", 13), ("board", 31))]
    assert _phrase_terms(analyzer, "board of trustees") == 2
    assert _occurrences(text, spans, analyzer, 2) == [(4, 21)]
    assert _occurrences(text, spans, analyzer) == [(4, 21), (31, 36)]
    assert _phrase_terms(analyzer, "李明 visited") == 2
