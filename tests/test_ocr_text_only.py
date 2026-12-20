"""An OCR engine without geometry (a vision model that returns text) stores searchable, citable text and no boxes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import found_fields, make_pdf
from PIL import Image
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.ui import citation_url, dispatch

ENGINE = "test_ocr_text_only"
TEXT = "NOTICE OF HEARING\nThe water main hearing is on Tuesday."


@pytest.fixture
def scan(b: laceleaf.Bucket, tmp_path: Path) -> laceleaf.Bucket:
    src = tmp_path / "drop"
    src.mkdir()
    make_pdf(src / "scan.pdf", [""])
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    return b


def _register(result: Any) -> None:
    laceleaf_tools.register_ocr_engine(ENGINE, lambda _image: result, version="1")


@pytest.fixture(autouse=True)
def _unregister():  # type: ignore[no-untyped-def]
    yield
    if ENGINE in laceleaf_tools.ocr_engines():
        laceleaf_tools.unregister_ocr_engine(ENGINE)


@pytest.mark.parametrize(
    "result",
    [TEXT, [{"text": line} for line in TEXT.split("\n")]],
    ids=["string", "text_only_lines"],
)
def test_text_only_engine_stores_text_without_geometry_and_cites_without_boxes(
    scan: laceleaf.Bucket, result: Any,
) -> None:
    b = scan
    _register(result)
    laceleaf_tools.read_pages(b, ocr=ENGINE)

    (row,) = b["page_text"].rows()
    assert (row["method"], row["text"]) == (f"ocr:{ENGINE}", TEXT)
    assert not row["lines"]
    assert not row["words"]
    assert {r["text"] for r in b.search(["page_text"], "hearing").rows()} == {TEXT}

    cite = b.cite(row["input_unit_ref"], quote="water main")
    assert cite.quote == "water main"
    assert cite.highlights() == ()
    as_dict = cite.to_dict(highlights=True)
    assert as_dict["status"] == "located"
    assert as_dict["highlights"] == []
    assert as_dict["page"] == 1

    resp = dispatch(b, "GET", citation_url(cite.ref))
    assert resp is not None and resp.status == 200
    body = json.loads(resp.to_bytes())
    assert (body["quote"], body["highlights"]) == ("water main", [])
    assert b.render_page(row["input_unit_ref"], dpi=72).is_file()
    assert b.read(cite.ref).page_image(dpi=72).is_file()


class Hearing(BaseModel):
    day: str | None = None


def test_page_citation_of_text_only_ocr_is_the_whole_page_across_reopen(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Re-reading a text-bearing (say garbled) page with a text-only engine cites the page, not its old text layer."""
    make_pdf(tmp_path / "garbled.pdf", ["Old embedded layer water main"])
    b.add_files("files", [tmp_path / "garbled.pdf"])
    _register(TEXT)
    b.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE, force=True), into="ocr_text", strict=True)
    reopened = laceleaf.open(tmp_path / "bucket")
    for bucket in (b, reopened):
        (row,) = bucket["ocr_text"].rows()
        assert row["text"] == TEXT
        assert not row["lines"]
        (parent,) = row["cite"]
        as_dict = parent.to_dict(highlights=True)
        assert as_dict["kind"] == "whole_file"
        assert (as_dict["status"], as_dict["quote"], as_dict["highlights"]) == ("located", None, [])
        assert as_dict["surface"] == {"unit_ref": row["input_unit_ref"], "page": 1}
        cite = bucket.cite(row["unit_ref"], quote="water main")
        assert cite.to_dict(highlights=True)["highlights"] == []
    reopened.close()


def test_extract_over_text_only_ocr_rows_cites_the_row_text(scan: laceleaf.Bucket) -> None:
    b = scan
    extractor = "test_ocr_text_only_extract_rows"
    reply = found_fields({"day": {"value": "Tuesday", "quote": "hearing is on Tuesday"}})
    laceleaf_tools.register_extractor(extractor, lambda _sys, _user: reply, version="1")
    _register(TEXT)
    try:
        laceleaf_tools.read_pages(b, ocr=ENGINE)
        b["page_text"].run(laceleaf_tools.extract(schema=Hearing, engine=extractor), into="found", strict=True)
        (cite,) = b["found"].citations()
        as_dict = cite.to_dict(highlights=True)
        assert (as_dict["status"], as_dict["quote"], as_dict["page"]) == ("located", "Tuesday", 1)
        assert as_dict["highlights"] == []
    finally:
        laceleaf_tools.unregister_extractor(extractor)


def test_extract_over_text_only_ocr_image_file_cites_the_image(b: laceleaf.Bucket, tmp_path: Path) -> None:
    src = tmp_path / "imgs"
    src.mkdir()
    Image.new("RGB", (200, 100), "white").save(src / "notice.png")
    b.add_files("imgs", str(src / "*"), root=str(src))
    extractor = "test_ocr_text_only_extract_image"
    reply = found_fields({"day": {"value": "Tuesday", "quote": "hearing is on Tuesday"}})
    laceleaf_tools.register_extractor(extractor, lambda _sys, _user: reply, version="1")
    _register(TEXT)
    try:
        b["imgs"].run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)
        (row,) = b["ocr_text"].rows()
        assert (row["text"], row["lines"]) == (TEXT, [])
        b["imgs"].run(
            laceleaf_tools.extract(schema=Hearing, engine=extractor, source=b["ocr_text"], input_mode="text"),
            into="found", strict=True,
        )
        (cite,) = b["found"].citations()
        assert (cite.quote, cite.meta["grounding"]) == ("hearing is on Tuesday", "ocr_match")
        as_dict = cite.to_dict(highlights=True)
        assert (as_dict["status"], as_dict["highlights"]) == ("located", [])
    finally:
        laceleaf_tools.unregister_extractor(extractor)


def test_extract_over_text_only_ocr_files_cites_the_page_without_boxes(scan: laceleaf.Bucket) -> None:
    """File mode: `over` the files with the OCR rows as `source=`; the quote is found in the OCR text."""
    b = scan
    extractor = "test_ocr_text_only_extract"
    reply = found_fields({"day": {"value": "Tuesday", "quote": "hearing is on Tuesday", "page": 1}})
    laceleaf_tools.register_extractor(extractor, lambda _sys, _user: reply, version="1")
    _register(TEXT)
    try:
        laceleaf_tools.read_pages(b, ocr=ENGINE)
        b["files"].run(
            laceleaf_tools.extract(schema=Hearing, engine=extractor, source=b["page_text"]), into="found", strict=True,
        )
        (row,) = b["found"].rows()
        assert row["day"] == "Tuesday"
        (cite,) = b["found"].citations()
        assert (cite.page, cite.quote, cite.meta["grounding"]) == (1, "Tuesday", "ocr_match")
        assert cite.highlights() == ()
        as_dict = cite.to_dict(highlights=True)
        assert (as_dict["status"], as_dict["highlights"]) == ("located", [])
        assert dispatch(b, "GET", citation_url(cite.ref)).status == 200  # type: ignore[union-attr]
    finally:
        laceleaf_tools.unregister_extractor(extractor)


def test_mixed_boxed_and_text_only_lines_is_an_error(scan: laceleaf.Bucket) -> None:
    _register([{"text": "boxed", "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.2}, {"text": "no box"}])
    with pytest.raises(laceleaf.LaceleafError, match="some lines with boxes and some without") as exc:
        scan.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)
    assert exc.value.code == "invalid_result"


def test_text_only_lines_with_words_is_an_error(scan: laceleaf.Bucket) -> None:
    _register([{"text": "a b", "words": [{"text": "a"}, {"text": "b"}]}])
    with pytest.raises(laceleaf.LaceleafError) as exc:
        scan.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)
    assert exc.value.code == "invalid_result"
