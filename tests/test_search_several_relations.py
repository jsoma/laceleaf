"""`b.search([rel1, rel2], q)` keeps each hit's file, page and unit_ref and takes `snippets=` and `highlights=`."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_pdf, make_wav

import laceleaf
import laceleaf_tools

COLUMNS = ["found_in", "unit_ref", "file", "page", "t0", "t1", "text", "cite", "score"]


@pytest.fixture
def bucket(b: laceleaf.Bucket, tmp_path: Path) -> laceleaf.Bucket:
    make_pdf(tmp_path / "memo.pdf", ["Dredging of the harbor begins in March", "Nothing here"])
    b.add_files("files", [tmp_path / "memo.pdf"])
    laceleaf_tools.read_pages(b, "files", ocr=None)
    b.add_table("notes", [{"key": "n1", "text": "Call the harbor master about dredging"}], key="key")
    return b


@pytest.mark.parametrize("pdf_side", ["page_text", "page_text_embedded"])  # a saved view, then a stored layer
def test_hits_keep_file_page_and_unit_ref(bucket: laceleaf.Bucket, pdf_side: str) -> None:
    hits = bucket.search([pdf_side, "notes"], "dredging").rows()
    by_source = {h["found_in"]: h for h in hits}
    assert set(by_source) == {pdf_side, "notes"}
    pdf = by_source[pdf_side]
    assert (pdf["file"], pdf["page"]) == ("memo.pdf", 1)
    assert pdf["unit_ref"].startswith("page_text_embedded:")
    assert (by_source["notes"]["file"], by_source["notes"]["page"]) == (None, None)
    assert list(bucket.search([pdf_side, "notes"], "dredging").columns) == COLUMNS


@pytest.mark.parametrize("pdf_side", ["page_text", "page_text_embedded"])
def test_snippets_and_highlights(bucket: laceleaf.Bucket, pdf_side: str) -> None:
    rel = bucket.search([pdf_side, "notes"], "dredging", snippets=True, highlights=True)
    assert list(rel.columns) == [*COLUMNS, "snippet", "snippet_start", "match_spans", "highlights"]
    by_source = {h["found_in"]: h for h in rel.rows()}
    pdf = by_source[pdf_side]
    (box,) = pdf["highlights"]
    assert box["page"] == 1
    cite = bucket.cite(pdf["unit_ref"], quote="Dredging")
    assert [{k: box[k] for k in ("x0", "y0", "x1", "y1")}] == [
        {k: h[k] for k in ("x0", "y0", "x1", "y1")} for h in cite.to_dict()["highlights"]
    ]
    assert by_source["notes"]["highlights"] == []
    span = by_source["notes"]["match_spans"][0]
    assert by_source["notes"]["text"][span["start"]:span["end"]].lower() == "dredging"


def test_no_hits_have_the_same_columns(bucket: laceleaf.Bucket) -> None:
    rel = bucket.search(["page_text", "notes"], "zeppelin", snippets=True, highlights=True)
    assert list(rel.columns) == [*COLUMNS, "snippet", "snippet_start", "match_spans", "highlights"]
    assert rel.rows() == []


def test_highlights_follow_a_shared_column_not_named_text(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("a", [{"key": "1", "body": "harbor dredging"}], key="key")
    b.add_table("c", [{"key": "1", "body": "dredging permit"}], key="key")
    rel = b.search(["a", "c"], "dredging", column="body", highlights=True)
    assert [h["highlights"] for h in rel.rows()] == [[], []]


@pytest.mark.parametrize("pdf_side", ["page_text", "page_text_embedded"])
def test_hits_preserve_page_and_t0_t1_across_pdf_and_transcripts(
    b: laceleaf.Bucket, tmp_path: Path, pdf_side: str,
) -> None:
    make_pdf(tmp_path / "memo.pdf", ["Dredging of the harbor begins in March"])
    wav = make_wav(tmp_path / "hearing.wav", 20.0)

    def _stub_asr(_path: Path, **_kw: object) -> list[dict[str, object]]:
        return [{"t0": 12.5, "t1": 18.75, "text": "The harbor dredging schedule was approved."}]

    laceleaf_tools.register_transcriber("multi_t0_t1_asr", _stub_asr, version="1")
    try:
        b.add_files("files", [tmp_path / "memo.pdf", wav], root=tmp_path)
        laceleaf_tools.read_pages(b, "files", ocr=None)
        b.run(laceleaf_tools.transcribe_audio(engine="multi_t0_t1_asr"), over="files", into="transcripts")

        rel = b.search([pdf_side, "transcripts"], "dredging", snippets=True, highlights=True)
        assert list(rel.columns) == [*COLUMNS, "snippet", "snippet_start", "match_spans", "highlights"]
        hits = rel.to_records()
        assert json.loads(json.dumps(hits)) == hits
        by_source = {h["found_in"]: h for h in hits}
        assert set(by_source) == {pdf_side, "transcripts"}

        pdf_hit = by_source[pdf_side]
        assert pdf_hit["file"] == "memo.pdf"
        assert pdf_hit["page"] == 1
        assert pdf_hit["t0"] is None and pdf_hit["t1"] is None
        assert len(pdf_hit["highlights"]) == 1
        assert pdf_hit["snippet"] and pdf_hit["match_spans"]

        audio_hit = by_source["transcripts"]
        assert audio_hit["file"] == "hearing.wav"
        assert audio_hit["page"] is None
        assert audio_hit["t0"] == pytest.approx(12.5)
        assert audio_hit["t1"] == pytest.approx(18.75)
        assert audio_hit["highlights"] == []
        assert audio_hit["snippet"] and audio_hit["match_spans"]
    finally:
        laceleaf_tools.unregister_transcriber("multi_t0_t1_asr")
