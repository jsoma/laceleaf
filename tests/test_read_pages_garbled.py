"""`read_pages` flags pages whose embedded letters look garbled, keeps their text, and `ocr(pages=...)` swaps it."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf
from test_garbled_text import ENGLISH, _shift

import laceleaf
import laceleaf_tools
from laceleaf.pdfs.garbled import GARBLED_THRESHOLD

ENGINE = "test_garbled_ocr"


@pytest.fixture
def ocr_engine():  # type: ignore[no-untyped-def]
    def engine(_image: Any) -> list[dict[str, Any]]:
        return [{"text": "OCR TEXT OF THE PAGE", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}]

    laceleaf_tools.register_ocr_engine(ENGINE, engine, version="1")
    try:
        yield ENGINE
    finally:
        laceleaf_tools.unregister_ocr_engine(ENGINE)


@pytest.fixture
def drop(tmp_path: Path) -> Path:
    src = tmp_path / "drop"
    src.mkdir()
    make_pdf(src / "clean.pdf", [ENGLISH, "Short page 7"])
    make_pdf(src / "garbled.pdf", [_shift(ENGLISH)])
    return src


def test_page_text_gains_garbled_columns_and_keeps_embedded_text(b: laceleaf.Bucket, drop: Path) -> None:
    b.add_files("files", str(drop / "*.pdf"), root=str(drop))
    pages = laceleaf_tools.read_pages(b, ocr=None)

    assert {"garbled", "garbled_score"} <= set(pages.columns)
    assert {"garbled", "garbled_score"} <= set(b["page_text_embedded"].columns)
    rows = {(r["file"], r["page"]): r for r in pages.rows()}
    assert rows[("clean.pdf", 1)]["garbled"] is False
    assert rows[("clean.pdf", 1)]["garbled_score"] < GARBLED_THRESHOLD
    assert rows[("clean.pdf", 2)]["garbled"] is False
    assert rows[("clean.pdf", 2)]["garbled_score"] is None
    bad = rows[("garbled.pdf", 1)]
    assert bad["garbled"] is True and bad["garbled_score"] > GARBLED_THRESHOLD
    assert bad["method"] == "embedded" and bad["text"] == _shift(ENGLISH)
    assert [r["file"] for r in pages.filter("garbled").rows()] == ["garbled.pdf"]
    assert b["page_text_pending"].rows() == []
    (emb,) = b["page_text_embedded"].filter("file = 'garbled.pdf'").rows()
    assert emb["needs_ocr"] is False


def test_read_pages_logs_garbled_pages(b: laceleaf.Bucket, drop: Path, caplog: pytest.LogCaptureFixture) -> None:
    b.add_files("docs", str(drop / "*.pdf"), root=str(drop))
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.read_pages(b, "docs", ocr=None)

    assert [r.getMessage() for r in caplog.records if r.name == "laceleaf" and "garbled" in r.getMessage()] == [
        'read_pages: 1 page looks garbled (b["page_text"].filter("garbled") lists them); '
        'laceleaf_tools.ocr(b, "docs", engine="rapidocr:auto") re-reads those files'
    ]
    assert all(r.levelno == logging.INFO for r in caplog.records if r.name == "laceleaf")


def test_read_pages_without_garbled_pages_logs_no_garbled_line(
    b: laceleaf.Bucket, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    make_pdf(tmp_path / "clean.pdf", [ENGLISH])
    b.add_files("files", str(tmp_path / "clean.pdf"), root=str(tmp_path))
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.read_pages(b, ocr=None)
    assert not [r for r in caplog.records if "garbled" in r.getMessage()]


def test_ocr_of_garbled_pages_swaps_in_ocr_text(b: laceleaf.Bucket, drop: Path, ocr_engine: str) -> None:
    b.add_files("files", str(drop / "*.pdf"), root=str(drop))
    laceleaf_tools.read_pages(b, ocr=ocr_engine)
    assert [r["file"] for r in b["page_text"].filter("garbled").rows()] == ["garbled.pdf"]

    laceleaf_tools.ocr(b, "files", engine=ocr_engine, pages=b["page_text"].filter("garbled"))

    rows = {(r["file"], r["page"]): r for r in b["page_text"].rows()}
    swapped = rows[("garbled.pdf", 1)]
    assert (swapped["text"], swapped["method"]) == ("OCR TEXT OF THE PAGE", f"ocr:{ocr_engine}")
    assert swapped["garbled"] is False and swapped["garbled_score"] is None
    assert rows[("clean.pdf", 1)]["method"] == "embedded"
    assert b["page_text"].filter("garbled").rows() == []


def test_auto_with_no_pages_rereads_every_page_of_a_file_with_a_garbled_page(b: laceleaf.Bucket, tmp_path: Path) -> None:
    calls: list[str | None] = []

    def engine(_image: Any, lang: str | None = None) -> list[dict[str, Any]]:
        calls.append(lang)
        return [{"text": "OCR TEXT OF THE PAGE", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}]

    laceleaf_tools.register_ocr_engine("test_garbled_auto", engine, version="1")
    try:
        src = tmp_path / "drop"
        src.mkdir()
        make_pdf(src / "clean.pdf", [ENGLISH])
        make_pdf(src / "garbled.pdf", [_shift(ENGLISH), "Short page 7"])  # page 2 is too short to score
        b.add_files("files", str(src / "*.pdf"), root=str(src))
        laceleaf_tools.read_pages(b, ocr=None)

        laceleaf_tools.ocr(b, "files", engine="test_garbled_auto:auto")
        methods = {(r["file"], r["page"]): r["method"] for r in b["page_text"].rows()}
        assert methods[("clean.pdf", 1)] == "embedded"
        assert methods[("garbled.pdf", 1)].startswith("ocr:test_garbled_auto")
        assert methods[("garbled.pdf", 2)].startswith("ocr:test_garbled_auto")
    finally:
        laceleaf_tools.unregister_ocr_engine("test_garbled_auto")


def _garbled_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "laceleaf" and " garbled (" in r.getMessage()]


STILL = (
    'ocr: 1 page still looks garbled (b["page_text"].filter("garbled") lists them); '
    'laceleaf_tools.ocr(b, "files", engine="rapidocr:auto") re-reads those files'
)


def test_plain_ocr_says_which_garbled_pages_it_left(
    b: laceleaf.Bucket, drop: Path, ocr_engine: str, caplog: pytest.LogCaptureFixture
) -> None:
    b.add_files("files", str(drop / "*.pdf"), root=str(drop))
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.read_pages(b, ocr=ocr_engine)  # read_pages with an engine: the ocr step says it, once
    assert _garbled_lines(caplog) == [STILL]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.ocr(b, "files", engine=ocr_engine)  # a plain ocr call reads scans only and says what it left
    assert _garbled_lines(caplog) == [STILL]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.ocr(b, "files", engine=ocr_engine, pages=b["page_text"].filter("garbled"))  # explicit pages: silent
    assert _garbled_lines(caplog) == []

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.ocr(b, "files", engine=ocr_engine)  # nothing garbled is left: silent
    assert _garbled_lines(caplog) == []
