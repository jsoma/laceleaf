"""Extractor citations when the model's quote cannot be located in the input it read."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import found_fields, make_pdf, make_wav
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.schema import LINES_COLUMN_TYPE


class Finding(BaseModel):
    vendor: str


def _engine(name: str, reply: dict[str, Any]) -> str:
    laceleaf_tools.register_extractor(name, lambda _sys, _user: reply, version="1")
    return name


@pytest.mark.parametrize("repeated", [False, True])
def test_pdf_valid_hint_keeps_unlocated_quote_on_reported_page(b: laceleaf.Bucket, tmp_path: Path, repeated: bool) -> None:
    quote = "Acme Water Works"
    pages = ["Cover memo", quote, quote if repeated else "Signature"]
    b.add_files("docs", [make_pdf(tmp_path / "terms.pdf", pages)])
    engine = _engine("test_wrong_page_hint", found_fields({"vendor": {"value": quote, "quote": quote, "page": 1}}))
    try:
        b["docs"].run(laceleaf_tools.extract(schema=Finding, engine=engine), into="found", strict=True)
        (citation,) = b["found"].citations()
        assert isinstance(citation.location, laceleaf.WholeFile)
        assert citation.page == 1 and citation.quote is None and citation.highlights() == ()
        assert citation.meta == {"grounding": "page", "model_page": 1, "attempted_quote": quote}
        assert citation.page_image(dpi=72).is_file()
    finally:
        laceleaf_tools.unregister_extractor(engine)


@pytest.mark.parametrize("bad_evidence", [{}, {"page": 0}, {"page": 9}, {"page": 1, "bbox": [1, 0, 0, 1]}])
def test_pdf_location_repair_keeps_the_corrected_page_even_on_a_quote_miss(b, tmp_path, bad_evidence):
    b.add_files("docs", [make_pdf(tmp_path / "terms.pdf", ["cover", "actual words"])])
    calls = []

    def respond(system, user, *, response_format):
        assert "report the page" in system
        assert "page" in response_format["json_schema"]["schema"]["properties"]["found"]["items"]["required"]
        calls.append(user)
        location = bad_evidence if len(calls) == 1 else {"page": 1}
        return found_fields({"vendor": {"value": "Acme", "quote": "actual words", **location}})

    engine = "test_location_repair"
    laceleaf_tools.register_extractor(engine, respond)
    mode = "images" if "bbox" in bad_evidence else "text"   # a box is ignored in text mode, so test it on images
    try:
        b["docs"].run(laceleaf_tools.extract(schema=Finding, engine=engine, input_mode=mode), into="found", strict=True)
        assert len(calls) == 2
        assert ("found[0].bbox" if "bbox" in bad_evidence else "found[0].page") in str(calls[1])
        (cite,) = b["found"].citations()
        assert cite.page == 1 and cite.quote is None and cite.highlights() == ()
        assert cite.meta == {"model_page": 1, "grounding": "page", "attempted_quote": "actual words"}
    finally:
        laceleaf_tools.unregister_extractor(engine)


def test_transcript_row_unmatched_quote_cites_row_and_reaches_audio(tmp_path: Path) -> None:
    bucket_path = tmp_path / "bucket"
    b = laceleaf.open(bucket_path, create=True)
    b.add_files("audio", [make_wav(tmp_path / "hearing.wav", seconds=6.0)])
    asr = "t_unloc_asr"
    laceleaf_tools.register_transcriber(asr, lambda _path: [{"t0": 1.0, "t1": 4.0, "text": "Inspection at East Station."}], version="1")
    engine = _engine("t_unloc_row", found_fields({"vendor": {"value": "North Station", "quote": "West Station"}}))
    try:
        b["audio"].run(laceleaf_tools.transcribe_audio(engine=asr), into="segments")
        b["segments"].run(laceleaf_tools.extract(schema=Finding, source="text", engine=engine), into="out", strict=True)
        b.close()
        with laceleaf.open(bucket_path) as reopened:
            (cite,) = reopened["out"].citations()
            assert cite.found_in == "segments" and cite.label == "vendor"
            assert cite.location == laceleaf.units.WholeUnit() and cite.quote is None and cite.field is None
            assert cite.highlights() == ()
            assert cite.meta == {"grounding": "unit", "attempted_quote": "West Station"}
            assert reopened.read(cite.ref) == cite
            chain = cite.chain()
            assert len(chain) == 2 and chain[1].found_in == "hearing.wav"
            assert isinstance(chain[1].location, laceleaf.TimeRange) and (chain[1].t0, chain[1].t1) == (1.0, 4.0)
    finally:
        b.close()
        laceleaf_tools.unregister_transcriber(asr)
        laceleaf_tools.unregister_extractor(engine)


@pytest.mark.parametrize("table", ["articles", "unit"])
def test_two_column_row_unmatched_quote_gives_one_citation(tmp_path, table: str) -> None:
    """A table named `unit` gives refs that start with `unit:` too; its decorated row citation is still a stored
    citation, readable after reopen."""
    path = tmp_path / "bucket"
    b = laceleaf.open(path, create=True)
    b.add_table(table, [{"id": 1, "title": "Pump outage", "body": "Crews isolated the leak."}], key="id")
    engine = _engine("t_unloc_two_col", found_fields({"vendor": {"value": "Acme", "quote": "Acme Pumping Corp"}}))
    try:
        b[table].run(
            laceleaf_tools.extract(schema=Finding, source=["title", "body"], engine=engine), into="out", strict=True
        )
        (cite,) = b["out"].citations()
        assert cite.location == laceleaf.units.WholeUnit() and cite.quote is None and cite.label == "vendor"
        assert cite.meta == {"grounding": "unit", "attempted_quote": "Acme Pumping Corp"}
        assert b.sql("SELECT count(*) FROM out_evidence").fetchone() == (1,)
        b.close()
        with laceleaf.open(path) as reopened:
            (again,) = reopened["out"].citations()
            assert again == cite and reopened.read(cite.ref) == cite
            assert reopened.cite(f"{table}:1.0").ref == f"unit:{table}:1.0"
    finally:
        b.close()
        laceleaf_tools.unregister_extractor(engine)


def test_no_attempted_quote_keeps_value_without_citation(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_files("docs", [make_pdf(tmp_path / "memo.pdf", ["Vendor: Acme Water Works LLC"])])
    b.add_table("notes", [{"id": 1, "body": "Vendor: Acme Water Works LLC"}], key="id")
    engine = _engine("t_unloc_none", found_fields({"vendor": {"value": "Acme", "quote": None}}))
    try:
        b.pages("docs").run(laceleaf_tools.extract(schema=Finding, engine=engine), into="page_out", strict=True)
        b["notes"].run(laceleaf_tools.extract(schema=Finding, source="body", engine=engine), into="row_out", strict=True)
        assert b.sql("SELECT vendor, cite FROM page_out").fetchone() == ("Acme", None)
        assert b.sql("SELECT vendor, cite FROM row_out").fetchone() == ("Acme", None)
    finally:
        laceleaf_tools.unregister_extractor(engine)


def test_whole_row_citation_refs_plain_and_decorated(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "body": "Vendor: Acme"}], key="id")

    @laceleaf.tool(columns={"n": int})
    def whole_rows(row: laceleaf.Row) -> dict[str, Any]:
        return {
            "n": 1,
            "cite": [
                row.cite(location=laceleaf.units.WholeUnit()),
                row.cite(location=laceleaf.units.WholeUnit(), label="vendor", meta={"attempted_quote": "a"}),
                row.cite(location=laceleaf.units.WholeUnit(), label="vendor", meta={"attempted_quote": "b"}),
            ],
        }

    b["notes"].run(whole_rows, into="whole", strict=True)
    stored = sorted(r for (r,) in b.sql("SELECT cite FROM whole_evidence").fetchall())
    row_ref = b.sql("SELECT unit_ref FROM notes").fetchone()[0]
    plain, *decorated = sorted(stored, key=lambda r: not r.startswith("unit:"))
    assert plain == f"unit:{row_ref}"
    assert len(set(decorated)) == 2 and all(r.startswith(f"{row_ref}#unit~") for r in decorated)
    assert {b.read(r).meta["attempted_quote"] for r in decorated} == {"a", "b"}
    assert b.read(plain).meta is None and b.read(plain).label is None

    b["notes"].run(whole_rows, into="whole_again", strict=True)
    assert sorted(r for (r,) in b.sql("SELECT cite FROM whole_again_evidence").fetchall()) == stored


def test_row_fallback_on_a_layer_named_unit_keeps_its_page_in_sql(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """`cite_page` in SQL and `.page` in Python agree for a decorated row citation whose ref starts with `unit:`."""
    b.add_files("docs", [make_pdf(tmp_path / "memo.pdf", ["Crews arrived at the pump station."])])

    @laceleaf.tool(columns={"body": str})
    def summarize(row):
        return {"body": "Crews arrived", "cite": row.cite()}

    b.pages("docs").run(summarize, into="unit")
    engine = _engine("t_unloc_unit_page", found_fields({"vendor": {"value": "Acme", "quote": "Acme Pumping Corp"}}))
    try:
        b["unit"].run(laceleaf_tools.extract(schema=Finding, source="body", engine=engine), into="out", strict=True)
        (cite,) = b["out"].citations()
        assert cite.ref.startswith("unit:1.0#unit~") and cite.page == 1
        assert b.sql("SELECT cite_page(cite[1]) FROM out").fetchone() == (1,)
        assert b.sql("SELECT cite_page(cite) FROM out_evidence").fetchone() == (1,)
    finally:
        laceleaf_tools.unregister_extractor(engine)


@pytest.mark.parametrize(("hint", "use_lines"), [(1, False), (3, False), (1, True)])
def test_mixed_pdf_quote_checks_all_text_sources_per_page(
    b: laceleaf.Bucket, tmp_path: Path, hint: int | None, use_lines: bool,
) -> None:
    quote = "From: James"
    b.add_files("docs", [make_pdf(tmp_path / "packet.pdf", ["", quote, "Cover"])])
    lines = [{"text": quote, "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.3}]
    b.add_table("typed", [
        {"id": i, "file": "packet.pdf", "page": i, "text": text, "lines": lines if i == 1 and use_lines else []}
        for i, text in enumerate(["Untranscribed scan" if use_lines else quote, quote, "Cover"], 1)
    ], key="id", types={"lines": LINES_COLUMN_TYPE})
    engine = _engine("t_mixed_pdf_quote", found_fields({"vendor": {"value": "James", "quote": quote, "page": hint}}))
    try:
        b["docs"].run(laceleaf_tools.extract(schema=Finding, source=b["typed"], engine=engine), into="found", strict=True)
        (citation,) = b["found"].citations()
        assert citation.page == hint
        assert citation.meta["grounding"] == ("ocr_match" if use_lines else "page")
        assert citation.quote == (quote if use_lines else None)
    finally:
        laceleaf_tools.unregister_extractor(engine)


@pytest.mark.parametrize(("as_page", "page_count"), [(False, 1), (True, 1), (False, 2)])
@pytest.mark.parametrize("with_box", [False, True])
def test_repeated_quote_on_hinted_page_keeps_model_box_or_page(
    b: laceleaf.Bucket, tmp_path: Path, as_page: bool, page_count: int, with_box: bool,
) -> None:
    quote = "Acme Corp"
    pages = [f"Header {quote} and footer {quote}", "Signature"][:page_count]
    b.add_files("docs", [make_pdf(tmp_path / "memo.pdf", pages)])
    box = {"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}
    engine = _engine("t_repeat_box", found_fields({"vendor": {"value": quote, "quote": quote, "page": 1,
                                                 "bbox": box if with_box else None}}))
    try:
        source = b.pages("docs") if as_page else b["docs"]
        mode = "images" if as_page else "pdf"
        source.run(laceleaf_tools.extract(schema=Finding, engine=engine, input_mode=mode), into="found", strict=True)
        (citation,) = b["found"].citations()
        assert citation.page == 1
        assert citation.meta["grounding"] == ("model_bbox" if with_box else "page")
        assert citation.meta.get("grounding_reason") == (None if with_box else "ambiguous")
        if with_box:
            assert isinstance(citation.location, laceleaf.Box)
            assert (citation.location.x0, citation.location.y0, citation.location.x1, citation.location.y1) == tuple(box.values())
            assert citation.quote == quote
        else:
            assert isinstance(citation.location, laceleaf.WholeFile)
            assert citation.quote is None
    finally:
        laceleaf_tools.unregister_extractor(engine)


@pytest.mark.parametrize("quote", [None, "Missing quote", "Acme"])
def test_single_page_file_keeps_reported_model_box(
    b: laceleaf.Bucket, tmp_path: Path, quote: str | None,
) -> None:
    b.add_files("docs", [make_pdf(tmp_path / "memo.pdf", ["Acme and Acme"])])
    box = {"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4}
    engine = _engine("t_bad_page_box", found_fields({"vendor": {"value": "Acme", "quote": quote, "page": 1, "bbox": box}}))
    try:
        b["docs"].run(laceleaf_tools.extract(schema=Finding, engine=engine, input_mode="images"), into="found", strict=True)
        (citation,) = b["found"].citations()
        assert citation.page == 1
        assert citation.meta == {"grounding": "model_bbox", "model_page": 1}
        assert isinstance(citation.location, laceleaf.Box)
        assert (citation.location.x0, citation.location.y0, citation.location.x1, citation.location.y1) == tuple(box.values())
    finally:
        laceleaf_tools.unregister_extractor(engine)


def test_multi_pdf_repairs_all_invalid_locations_in_one_retry(b, tmp_path):
    class Invoice(BaseModel):
        vendor: str
        amount: float

    b.add_files("docs", [make_pdf(tmp_path / "invoices.pdf", ["Acme", "Beta"])])
    prompts = []

    def respond(system, user):
        prompts.append(user)
        if len(prompts) == 1:
            return {"items": [
                found_fields({"vendor": {"value": "Acme", "page": 9, "bbox": [1, 0, 0, 1]}, "amount": {"value": 1}}),
                found_fields({"vendor": {"value": "Beta", "page": 8}, "amount": {"value": 2, "page": 2}}),
            ]}
        return {"items": [
            found_fields({"vendor": {"value": "Acme", "page": 1}, "amount": {"value": 1, "page": 1}}),
            found_fields({"vendor": {"value": "Beta", "page": 2}, "amount": {"value": 2, "page": 2}}),
        ]}

    engine = "test_multi_location_repair"
    laceleaf_tools.register_extractor(engine, respond)
    try:
        b["docs"].run(laceleaf_tools.extract(schema=Invoice, engine=engine, multi=True, input_mode="images"),
                      into="found", strict=True)
        assert len(prompts) == 2
        feedback = str(prompts[1]).split("Correction required:")[-1]
        for path in ("items[0].found[0].page", "items[0].found[0].bbox", "items[0].found[1].page",
                     "items[1].found[0].page"):
            assert path in feedback
        assert "items[1].found[1]" not in feedback
        assert b.sql("SELECT vendor, amount FROM found ORDER BY vendor").fetchall() == [("Acme", 1), ("Beta", 2)]
    finally:
        laceleaf_tools.unregister_extractor(engine)


@pytest.mark.parametrize("quote", ["missing words", "repeated"])
def test_plain_text_file_extraction_sends_text_and_cites_document(b, tmp_path, quote):
    text = "A café\r\nrepeated repeated"
    path = tmp_path / "notes.txt"
    path.write_bytes(text.encode("cp1252"))
    b.add_files("docs", [path])
    calls = []

    def respond(system, user, *, response_format):
        calls.append(user)
        entry = response_format["json_schema"]["schema"]["properties"]["found"]["items"]
        assert "page" not in entry["properties"] and "bbox" not in entry["properties"]
        return found_fields({"vendor": {"value": "Café", "quote": quote}})

    engine = "test_txt_extract"
    laceleaf_tools.register_extractor(engine, respond)
    try:
        b["docs"].run(laceleaf_tools.extract(schema=Finding, engine=engine), into="found", strict=True)
        assert calls == [text]
        assert b.sql("SELECT vendor FROM found").fetchone() == ("Café",)
        (cite,) = b["found"].citations()
        assert cite.page is None and cite.found_in == "notes.txt"
        if quote != "repeated":
            assert cite.quote == "café" and (cite.start, cite.end) == (2, 6)
        else:
            assert isinstance(cite.location, laceleaf.WholeFile)
            assert cite.quote is None and cite.meta["attempted_quote"] == quote
    finally:
        laceleaf_tools.unregister_extractor(engine)


@pytest.mark.parametrize("amount, expected", [(25, None), (125, None), (125000, "125,000")])
def test_extracted_amount_must_match_whole_number(b, tmp_path, amount, expected):
    class Award(BaseModel):
        amount: int

    b.add_files("docs", [make_pdf(tmp_path / "award.pdf", ["Contract value: $125,000."])])
    quote = f"{amount:,}"
    engine = _engine("t_award_quote", found_fields({"amount": {"value": amount, "quote": quote, "page": 1}}))
    try:
        b.pages("docs").run(laceleaf_tools.extract(schema=Award, engine=engine), into="awards", strict=True)
        (cite,) = b["awards"].citations()
        assert cite.quote == expected
        assert bool(cite.highlights()) == (expected is not None)
    finally:
        laceleaf_tools.unregister_extractor(engine)


@pytest.mark.parametrize(("text", "value", "quote", "expected"), [
    ("Invoice 162, vendor 62 and 62.50", "62", "Invoice 162, vendor 62", "62"),
    ("Invoice 162, vendor 62.50", "62", "Vendor Number 62", None),
    ("A pressure dropped", "pressure drop", "pressure dropped", "pressure dropped"),
    ("Joanne", "Ann", "missing", None),
    ("Invoice 62.50", "62", "Invoice 62", "Invoice 62"),
    ("Date 03/20/2025", "2025-03-20", "Date 03/20/2025", "Date 03/20/2025"),
    ("Vendor Number\n62 Acme", "62", "Vendor Number 62", "62"),
    ("Vendor Number\nCode Name\n62 Acme", "62", "Vendor Number 62", "62"),
    ("62 Acme, 62 Smith", "62", "Vendor Number 62", None),
    ("62 Acme, 62 Smith", "62", "62 Acme, 62 Smith", "62 Acme, 62 Smith"),
    ("62 Acme, 62 Smith", "62", "62 Smith", "62"),
])
def test_scalar_in_grouped_text(b, text, value, quote, expected):
    b.add_table("pages", [{"file": "a", "page": 1, "text": text}, {"file": "a", "page": 2, "text": "62"}])
    engine = _engine("scalar_quote", found_fields({"vendor": {"value": value, "quote": quote, "page": 1}}))
    try:
        b["pages"].per("file").run(
            laceleaf_tools.extract(schema=Finding, source="text", engine=engine, input="selection"),
            into="out", strict=True,
        )
        (cite,) = b["out"].citations()
        assert cite.quote == expected
        ambiguous = expected is None and text.startswith("62 Acme")
        assert cite.meta.get("grounding_reason") == ("ambiguous" if ambiguous else None)
        if quote == "62 Smith":
            assert cite.location.start == text.index(quote)
    finally:
        laceleaf_tools.unregister_extractor(engine)
