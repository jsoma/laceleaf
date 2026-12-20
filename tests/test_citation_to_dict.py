"""`Citation.to_dict()` is the JSON a web page needs to show a citation without reading laceleaf's internals."""
from __future__ import annotations

import copy
import dataclasses
import json
import pickle
from collections.abc import Mapping
from pathlib import Path

import pytest
from conftest import make_pdf, make_wav, pdf_bytes

import laceleaf
import laceleaf_tools
from laceleaf import Citation
from laceleaf.units.locations import TextSpan, TimeRange, WholeUnit


def _pdf_cite(tmp_path: Path, b: laceleaf.Bucket, copy: bool = True) -> Citation:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    pdf = make_pdf(src / "agenda.pdf", ["Page 1 cover", "Page 2 vendor Clark Dietz approved"])
    b.add_files("files", [pdf], root=src, copy=copy)
    f_ref = b["files"].rows()[0]["unit_ref"]
    return b.cite(f_ref, "Clark Dietz", page=2)


def test_pdf_span_has_file_page_quote_and_boxes(tmp_path: Path, b: laceleaf.Bucket) -> None:
    c = _pdf_cite(tmp_path, b)
    d = c.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["ref"] == str(c)
    assert d["kind"] == "text_span"
    assert d["status"] == "located"
    assert d["quote"] == "Clark Dietz"
    assert d["file"] == "agenda.pdf"
    assert d["page"] == 2
    assert d["location"]["page"] == 2
    assert d["location"]["start"] == c.start and d["location"]["end"] == c.end
    assert d["surface"] == {"unit_ref": c.unit_ref, "page": 2}
    (box,) = d["highlights"]
    assert set(box) == {"x0", "y0", "x1", "y1"}
    assert 0.0 <= box["x0"] < box["x1"] <= 1.0 and 0.0 <= box["y0"] < box["y1"] <= 1.0
    assert d["parent"] is None


def test_highlights_can_be_skipped(tmp_path: Path, b: laceleaf.Bucket) -> None:
    d = _pdf_cite(tmp_path, b).to_dict(highlights=False)
    assert "highlights" not in d


def test_table_row_citation_reaches_the_pdf_through_its_chain(tmp_path: Path, b: laceleaf.Bucket) -> None:
    c_pdf = _pdf_cite(tmp_path, b)
    b.add_table("awards", [{"id": 1, "vendor": "Clark Dietz", "evidence": c_pdf}], key="id", types={"evidence": Citation})
    a_ref = b["awards"].rows()[0]["unit_ref"]
    d = b.cite(a_ref).to_dict(chain=True)
    assert json.loads(json.dumps(d)) == d
    assert d["kind"] == "whole_unit"
    assert d["status"] == "located"
    assert d["file"] == "agenda.pdf"
    assert d["page"] == 2
    assert d["parent"] == str(c_pdf)
    assert [p["ref"] for p in d["chain"]] == [str(c_pdf)]
    assert d["chain"][0]["quote"] == "Clark Dietz"
    assert "chain" not in d["chain"][0]
    # the row has no box of its own; the page it lands on is its surface
    assert d["surface"] == {"unit_ref": c_pdf.unit_ref, "page": 2}


def test_quote_that_was_not_found_is_not_located() -> None:
    c = Citation(
        ref="cite:x",
        unit_ref="unit:x",
        found_in="layer",
        location=WholeUnit(),
        meta={"grounding": "page", "attempted_quote": "the vendor was paid"},
    )
    d = c.to_dict()
    assert d["status"] == "not_located"
    assert d["attempted_quote"] == "the vendor was paid"
    assert d["grounding"] == "page"
    assert d["quote"] is None
    assert d["highlights"] == []
    assert d["meta"] == {"grounding": "page", "attempted_quote": "the vendor was paid"}


def test_time_range_without_a_bucket() -> None:
    c = Citation(ref="cite:t", unit_ref="unit:t", found_in="audio", location=TimeRange(1.0, 2.5), quote="hello there")
    d = c.to_dict(chain=True)
    assert d["kind"] == "time_range"
    assert d["status"] == "located"
    assert d["location"] == {"t0": 1.0, "t1": 2.5}
    assert d["chain"] == []
    assert d["surface"] is None
    assert d["time_range"] == {"t0": 1.0, "t1": 2.5}


def test_span_in_a_transcript_carries_its_recordings_time_range(tmp_path: Path, b: laceleaf.Bucket) -> None:
    from urllib.parse import quote

    from laceleaf.ui import dispatch

    src = tmp_path / "src"
    src.mkdir()
    make_wav(src / "hearing.wav", 20)
    b.add_files("audio", [src / "hearing.wav"], root=src)

    @laceleaf.tool(columns={"text": str})
    def transcribe(file):
        yield {"key": "0", "text": "The council approved the budget.", "cite": file.cite(t0=12.5, t1=18.0)}

    b.run(transcribe, over=b["audio"], into="words", strict=True)
    span = b.cite(b["words"].rows()[0]["unit_ref"], "approved the budget")
    d = span.to_dict()
    assert d["kind"] == "text_span"
    assert d["time_range"] == {"t0": 12.5, "t1": 18.0}
    assert d["location"].get("t0") is None

    batch = dispatch(b, "GET", f"/laceleaf/citations?ref={quote(str(span))}&ref={quote(str(_pdf_cite(tmp_path, b)))}")
    timed, page = json.loads(batch.to_bytes())["citations"]
    assert timed["time_range"] == {"t0": 12.5, "t1": 18.0}
    assert "time_range" in page and page["time_range"] is None


def test_moved_original_is_gone_without_raising(tmp_path: Path, b: laceleaf.Bucket) -> None:
    c = _pdf_cite(tmp_path, b, copy=False)
    (tmp_path / "src" / "agenda.pdf").unlink()
    d = c.to_dict()
    assert d["status"] == "gone"
    assert d["highlights"] == []
    assert d["quote"] == "Clark Dietz"


@pytest.mark.parametrize("name", ["records", "pages"])
def test_relation_to_records_carries_citations(tmp_path: Path, b: laceleaf.Bucket, name: str) -> None:
    c_pdf = _pdf_cite(tmp_path, b)
    b.add_table("records", [{"id": 1, "vendor": "Clark Dietz", "evidence": c_pdf}], key="id", types={"evidence": Citation})
    rel = b["records"] if name == "records" else b.pages("files")
    recs = rel.to_records()
    assert json.loads(json.dumps(recs)) == recs
    if name == "records":
        (rec,) = recs
        assert rec["id"] == 1 and rec["vendor"] == "Clark Dietz"
        assert rec["evidence"]["ref"] == str(c_pdf)
        assert rec["evidence"]["page"] == 2
        assert "highlights" not in rec["evidence"]
        assert rel.to_records(highlights=True)[0]["evidence"]["highlights"]
        assert rel.to_records(citations=False)[0]["evidence"] == str(c_pdf)
    else:
        assert [r["page"] for r in recs] == [1, 2]


def test_to_records_layer_cite_column_is_a_list_of_dicts(tmp_path: Path, b: laceleaf.Bucket) -> None:
    _pdf_cite(tmp_path, b)

    @laceleaf.tool(columns={"n": int})
    def mention(page: laceleaf.Page) -> dict[str, object]:
        return {"n": page.number, "cite": page.cite("Clark Dietz") if page.number == 2 else page.cite()}

    b.run(mention, over=b.pages("files"), into="mentions", strict=True)
    rec = next(r for r in b["mentions"].to_records(highlights=True) if r["n"] == 2)
    assert isinstance(rec["cite"], list) and len(rec["cite"]) == 1
    (d,) = rec["cite"]
    assert (d["quote"], d["page"]) == ("Clark Dietz", 2)
    assert d["highlights"] and set(d["highlights"][0]) == {"x0", "y0", "x1", "y1"}
    assert b["mentions"].to_records(citations=False)[1]["cite"] == [d["ref"]]


def test_found_quote_with_a_value_error_is_still_located() -> None:
    # extractors keep attempted_quote beside a found quote when only the value failed validation
    c = Citation(
        ref="docs:1.0#body:18-36",
        unit_ref="docs:1.0",
        found_in="docs",
        location=TextSpan(18, 36, field="body"),
        quote="about forty crates",
        meta={"grounding": "text_match", "value_error": "not an integer", "attempted_quote": "about forty crates"},
    )
    d = c.to_dict()
    assert d["status"] == "located"
    assert d["grounding"] == "text_match"


def test_unfetchable_remote_copy_gives_no_boxes_without_raising(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = _pdf_cite(tmp_path, b)

    def unreachable(self: Citation, depth: int) -> tuple[object, ...]:
        raise laceleaf.LaceleafError("unreachable", "files/x.pdf is unavailable")

    monkeypatch.setattr(Citation, "_placed", unreachable)
    d = c.to_dict()
    assert d["status"] == "located"
    assert d["highlights"] == []


def test_citation_whose_layer_was_dropped_keeps_the_citation_shape(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "text": "Clark Dietz approved"}], key="id")
    note = b.cite(b["notes"].rows()[0]["unit_ref"], "Clark Dietz", field="text")
    b.add_table("awards", [{"id": 1, "evidence": note}], key="id", types={"evidence": Citation})
    b.drop("notes")
    (rec,) = b["awards"].to_records(highlights=True)
    ev = rec["evidence"]
    assert ev["ref"] == str(note)
    assert ev["status"] == "gone"
    assert ev["highlights"] == []
    assert set(ev) >= {"ref", "kind", "quote", "status", "file", "page", "surface"}
    assert b["awards"].to_records(citations=False)[0]["evidence"] == str(note)


def test_to_records_converts_each_distinct_citation_once(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    c_pdf = _pdf_cite(tmp_path, b)
    other = b.cite(b["files"].rows()[0]["unit_ref"], "Page 1 cover", page=1)
    rows = [{"id": i, "evidence": (c_pdf, other)[i % 2], "also": c_pdf} for i in range(10)]
    b.add_table("awards", rows, key="id", types={"evidence": Citation, "also": Citation})
    expected = b["awards"].to_records(highlights=True)
    calls: list[str] = []
    real = Citation.to_dict

    def counting(self: Citation, **kwargs: object) -> dict:
        calls.append(self.ref)
        return real(self, **kwargs)

    monkeypatch.setattr(Citation, "to_dict", counting)
    for hl in (False, True):
        calls.clear()
        recs = b["awards"].to_records(highlights=hl)
        assert sorted(calls) == sorted({str(c_pdf), str(other)})
        assert [r["evidence"]["ref"] for r in recs] == [str((c_pdf, other)[i % 2]) for i in range(10)]
    assert recs == expected


def test_meta_and_location_match_the_canonical_json_round_trip() -> None:
    # to_dict builds `meta` and `location` without a JSON round trip; the values must be what one would give
    meta = {"z": [1, 2.5, {"b": None, "a": True}], "grounding": "ocr_match", "nested": {"y": "é", "x": [[]]}}
    c = Citation(
        ref="docs:1.0#body:0-5", unit_ref="docs:1.0", found_in="docs",
        location=TextSpan(0, 5, field="body", spans=((0, 2), (3, 5))), quote="hello", meta=meta,
    )
    d = c.to_dict()
    assert json.dumps(d["meta"]) == json.dumps(json.loads(json.dumps(meta, sort_keys=True)))
    assert d["location"] == {"start": 0, "end": 5, "field": "body", "page": None, "spans": [[0, 2], [3, 5]]}
    assert json.dumps(d["location"]) == json.dumps(d["location"], sort_keys=True)
    assert type(d["meta"]) is dict and type(d["meta"]["z"]) is list and type(d["meta"]["z"][2]) is dict


def _off_page_pdf(path: Path) -> Path:
    """One 612 pt wide page: "Visible notice" on the page and "Hidden city" drawn at x=700, past the MediaBox (the
    way a magazine cover split from a spread keeps the back cover's text). PDFium extracts both."""
    path.write_bytes(pdf_bytes([
        b"BT /F1 12 Tf 72 700 Td (Visible notice) Tj ET BT /F1 12 Tf 700 100 Td (Hidden city) Tj ET"
    ]))
    return path


def test_page_text_drawn_off_the_page_is_not_located(tmp_path: Path, b: laceleaf.Bucket) -> None:
    b.add_files("files", [_off_page_pdf(tmp_path / "cover.pdf")])
    laceleaf_tools.read_pages(b, ocr=None)
    pt = b["page_text"]
    (hit,) = pt.search("Hidden", highlights=True).rows()
    assert hit["highlights"] == []
    text = hit["text"]
    at = text.index("Hidden city")

    off = pt.row(hit["unit_ref"]).cite("Hidden city", field="text", at=at).to_dict()
    # the text is in the page's text layer but has no place on the rendered page: no box to draw, so not located
    assert off["status"] == "not_located"
    assert off["highlights"] == []
    assert off["quote"] == "Hidden city"
    assert off["surface"] == {"unit_ref": hit["input_unit_ref"], "page": 1}

    on = pt.row(hit["unit_ref"]).cite("Visible notice", field="text").to_dict()
    assert on["status"] == "located"
    assert len(on["highlights"]) == 1

    # the same on a citation made straight on the file's page
    f_ref = b["files"].rows()[0]["unit_ref"]
    direct = b.cite(f_ref, "Hidden city", page=1).to_dict()
    assert (direct["status"], direct["highlights"]) == ("not_located", [])
    # with highlights=False nothing is resolved and the status stays located
    assert b.cite(f_ref, "Hidden city", page=1).to_dict(highlights=False)["status"] == "located"


@pytest.mark.parametrize("attr", ["get", "keys", "items", "values", "setdefault", "pop"])
def test_citation_dict_method_lookup_points_to_to_dict_and_to_records(attr: str) -> None:
    c = Citation(ref="docs:1.0#body:0-5", unit_ref="docs:1.0", found_in="docs", location=TextSpan(0, 5), quote="hello")
    assert not isinstance(c, Mapping)
    assert not hasattr(c, attr)
    assert getattr(c, attr, "fallback") == "fallback"
    with pytest.raises(AttributeError) as exc_info:
        getattr(c, attr)
    msg = str(exc_info.value)
    assert f"has no attribute {attr!r}" in msg
    assert "to_dict()" in msg
    assert "to_records()" in msg


def test_citation_unknown_and_dunder_attributes_deepcopy_and_pickle() -> None:
    c = Citation(ref="docs:1.0#body:0-5", unit_ref="docs:1.0", found_in="docs", location=TextSpan(0, 5), quote="hello")
    with pytest.raises(AttributeError) as exc_info:
        _ = c.unknown_xyz
    msg = str(exc_info.value)
    assert msg == "'Citation' object has no attribute 'unknown_xyz'"
    assert "to_dict()" not in msg

    with pytest.raises(AttributeError, match="^_nonexistent_attr$"):
        _ = c._nonexistent_attr
    with pytest.raises(AttributeError, match="^__custom_dunder__$"):
        _ = c.__custom_dunder__

    c_with_meta = Citation(
        ref="docs:1.0#body:0-5",
        unit_ref="docs:1.0",
        found_in="docs",
        location=TextSpan(0, 5),
        quote="hello",
        meta={"grounding": "text_match"},
    )
    assert copy.deepcopy(c) == c
    assert copy.deepcopy(c_with_meta) == c_with_meta
    assert dataclasses.replace(c, label="vendor").label == "vendor"
    assert pickle.loads(pickle.dumps(c)) == c
