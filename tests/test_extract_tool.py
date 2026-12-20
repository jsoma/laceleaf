"""Tests for bundled Pydantic-schema extraction (`laceleaf_tools.extract`)."""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pytest
from conftest import found_fields, make_pdf, make_wav, pdf_bytes
from pydantic import BaseModel, Field

import laceleaf


class FilingRecord(BaseModel):
    vendor: str = Field(description="Vendor or entity name")
    amount: float = Field(description="Contract dollar amount")
    note: str | None = Field(default=None, description="Optional note")


class TranscriptFinding(BaseModel):
    speaker_topic: str = Field(description="Main topic mentioned")
    facility: str = Field(description="Facility named in the clip")


class RowSummary(BaseModel):
    entity: str
    risk: str | None = None


class OrderRecord(BaseModel):
    name: str
    quantity: int = Field(ge=1)


class CodeRecord(BaseModel):
    code: str


def _fake_pdf_extract(system_prompt: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
    text = user_content if isinstance(user_content, str) else json.dumps(user_content)
    if "Harbor Pumps Inc" in text:
        return found_fields({
            "vendor": {"value": "Harbor Pumps Inc", "quote": "Harbor Pumps Inc", "page": 1},
            "amount": {"value": 19000.0, "quote": "19000.00", "page": 1},
            "note": {"value": "", "quote": None, "page": None},
        })
    return found_fields({
        "vendor": {"value": "Acme Water Works LLC", "quote": "Acme Water Works LLC", "page": 1},
        "amount": {"value": 42500.5, "quote": "42500.50", "page": 2},
        "note": {"value": None, "quote": None, "page": None},
    })


def _fake_scanned_ocr(image: Any) -> list[dict[str, Any]]:
    return [
        {"text": "Vendor: Harbor Pumps Inc", "x0": 0.1, "y0": 0.1, "x1": 0.75, "y1": 0.16},
        {"text": "Amount: 19000.00", "x0": 0.1, "y0": 0.2, "x1": 0.55, "y1": 0.26},
    ]


def test_extract_columns_pydantic_only_and_rejects_unsupported_types() -> None:
    import laceleaf_tools

    class Status(Enum):
        OPEN = "open"
        CLOSED = "closed"

    class RichModel(BaseModel):
        title: str
        count: int
        score: float | None = None
        active: bool
        tags: list[str]
        weights: list[float]
        level: Literal["low", "high"]
        status: Status

    assert laceleaf_tools.extract_columns(RichModel) == {
        "title": str,
        "count": int,
        "score": float,
        "active": bool,
        "tags": list[str],
        "weights": list[float],
        "level": str,
        "status": str,
    }

    with pytest.raises(laceleaf.LaceleafError):
        laceleaf_tools.extract_columns({"type": "object", "properties": {"a": {"type": "string"}}})  # type: ignore[arg-type]

    class Nested(BaseModel):
        meta: dict[str, Any]

    with pytest.raises(laceleaf.LaceleafError):
        laceleaf_tools.extract_columns(Nested)


def test_extract_pdf_with_ocr_lines_and_group(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import laceleaf_tools

    digital_pdf = make_pdf(
        tmp_path / "contract.pdf",
        [
            "Vendor: Acme Water Works LLC",
            "Total contract amount: 42500.50 approved by board. Acme Water Works LLC signed.",
        ],
    )
    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(pdf_bytes([b""]))
    b.add_files("docs", [digital_pdf, scanned_pdf])

    laceleaf_tools.register_ocr_engine("test_extract_ocr", _fake_scanned_ocr, version="1")
    laceleaf_tools.register_extractor("test_pdf_ext", _fake_pdf_extract, version="1")
    try:
        b.pages("docs").run(laceleaf_tools.ocr_pages(engine="test_extract_ocr"), into="page_text")
        b["docs"].run(
            laceleaf_tools.extract(schema=FilingRecord, source=b["page_text"], engine="test_pdf_ext"),
            into="filings",
        )
        rows = {r[0]: (r[1], r[2], r[3]) for r in b.sql("SELECT file, vendor, amount, note FROM filings").fetchall()}
        assert rows["contract.pdf"] == ("Acme Water Works LLC", 42500.5, None)
        assert rows["scanned.pdf"] == ("Harbor Pumps Inc", 19000.0, None)

        digital_cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql(
                "SELECT e.cite FROM filings_evidence e JOIN filings f ON e.result_ref = f.unit_ref "
                "WHERE f.file = 'contract.pdf'"
            ).fetchall()
        }
        assert set(digital_cites) == {"vendor", "amount"}
        assert isinstance(digital_cites["vendor"].location, laceleaf.TextSpan) and digital_cites["vendor"].page == 1
        assert len(digital_cites["vendor"].highlights()) >= 1
        assert isinstance(digital_cites["amount"].location, laceleaf.TextSpan) and digital_cites["amount"].page == 2

        scanned_cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql(
                "SELECT e.cite FROM filings_evidence e JOIN filings f ON e.result_ref = f.unit_ref "
                "WHERE f.file = 'scanned.pdf'"
            ).fetchall()
        }
        assert scanned_cites["vendor"].bbox == (0.1, 0.1, 0.75, 0.16)
        assert scanned_cites["vendor"].meta == {"model_page": 1, "grounding": "ocr_match"}
        assert scanned_cites["amount"].bbox == (0.1, 0.2, 0.55, 0.26)

        b["page_text"].per("file").run(
            laceleaf_tools.extract(schema=FilingRecord, source="text", engine="test_pdf_ext", input="selection"),
            into="grouped_filings",
        )
        grp_cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql(
                "SELECT e.cite FROM grouped_filings_evidence e "
                "JOIN grouped_filings g ON e.result_ref = g.unit_ref WHERE g.vendor = 'Harbor Pumps Inc'"
            ).fetchall()
        }
        chain = grp_cites["vendor"].chain()
        assert len(chain) == 2
        assert chain[0].found_in == "page_text" and chain[0].quote == "Harbor Pumps Inc"
        assert chain[1].found_in == "scanned.pdf" and isinstance(chain[1].location, laceleaf.Box)
        assert [bx.rect for bx in grp_cites["vendor"].highlights()] == [(0.1, 0.1, 0.75, 0.16)]
        assert grp_cites["vendor"].page_image(dpi=72).is_file()
    finally:
        laceleaf_tools.unregister_ocr_engine("test_extract_ocr")
        laceleaf_tools.unregister_extractor("test_pdf_ext")


def test_extract_pdf_direct_file_and_page(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import laceleaf_tools

    digital_pdf = make_pdf(
        tmp_path / "contract.pdf",
        ["Vendor: Acme Water Works LLC", "Total contract amount: 42500.50 approved by board."],
    )
    b.add_files("docs", [digital_pdf])
    laceleaf_tools.register_extractor("test_direct_pdf_ext", _fake_pdf_extract, version="1")
    try:
        b["docs"].run(laceleaf_tools.extract(schema=FilingRecord, engine="test_direct_pdf_ext"), into="direct_pdf")
        assert b.sql("SELECT vendor, amount FROM direct_pdf").fetchone() == ("Acme Water Works LLC", 42500.5)
        direct_cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql("SELECT cite FROM direct_pdf_evidence").fetchall()
        }
        assert direct_cites["vendor"].quote == "Acme Water Works LLC"
        assert direct_cites["amount"].quote == "42500.50"

        # The extractor reports page 2 even when it was only given page 1: after the repair the value stays,
        # and its citation covers the page and reports the unresolved location.
        b.pages("docs").filter("page = 1").run(
            laceleaf_tools.extract(schema=FilingRecord, engine="test_direct_pdf_ext"),
            into="page_extract", strict=True,
        )
        assert b.sql("SELECT vendor, amount FROM page_extract").fetchone() == ("Acme Water Works LLC", 42500.5)
        page_cites = {
            b.read(ref).label: b.read(ref) for (ref,) in b.sql("SELECT cite FROM page_extract_evidence").fetchall()
        }
        assert page_cites["vendor"].meta["grounding"] == "text_match"
        assert page_cites["amount"].meta["grounding"] == "unit"
        assert page_cites["amount"].meta["attempted_page"] == 2
        assert "page" in page_cites["amount"].meta["location_error"]
    finally:
        laceleaf_tools.unregister_extractor("test_direct_pdf_ext")


def test_extract_pdf_images_and_pdf_bytes_modes(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import laceleaf_tools

    pdf_path = make_pdf(tmp_path / "memo.pdf", ["Memo regarding North Dam valve"])
    b.add_files("memos", [pdf_path])
    seen_modes: list[tuple[str, Any]] = []

    def fake_vision(system_prompt: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        seen_modes.append((input_mode, user_content))
        return found_fields({
            "entity": {
                "value": "North Dam",
                "quote": "Unprinted stamp",
                "page": 1,
                "bbox": {"x0": 0.2, "y0": 0.3, "x1": 0.6, "y1": 0.4},
            },
            "risk": {"value": "valve leak", "quote": "North Dam valve", "page": 1},
        })

    laceleaf_tools.register_extractor("test_vision_ext", fake_vision, version="1")
    try:
        b["memos"].run(
            laceleaf_tools.extract(schema=RowSummary, input_mode="images", engine="test_vision_ext", dpi=72),
            into="from_images",
        )
        b["memos"].run(
            laceleaf_tools.extract(schema=RowSummary, input_mode="pdf", engine="test_vision_ext"),
            into="from_pdf",
        )
        assert [m for m, _ in seen_modes] == ["images", "pdf"]
        assert any(p.get("type") == "image_url" for p in seen_modes[0][1])
        assert any(p.get("type") == "file" for p in seen_modes[1][1])

        by_label = {b.read(ref).label: b.read(ref) for (ref,) in b.sql("SELECT cite FROM from_images_evidence").fetchall()}
        assert by_label["entity"].bbox == (0.2, 0.3, 0.6, 0.4)
        assert by_label["entity"].meta == {"model_page": 1, "grounding": "model_bbox"}
        assert isinstance(by_label["risk"].location, laceleaf.TextSpan) and by_label["risk"].quote == "North Dam valve"
    finally:
        laceleaf_tools.unregister_extractor("test_vision_ext")


def test_extract_transcript_text_with_two_hop_timerange_chain(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import laceleaf_tools

    wav = make_wav(tmp_path / "hearing.wav", seconds=8.0)
    b.add_files("audio", [wav])

    def fake_asr(path: str) -> list[dict[str, Any]]:
        return [
            {"t0": 0.5, "t1": 3.5, "text": "The turbine inspection at East Station showed vibration."},
            {"t0": 4.0, "t1": 7.0, "text": "No further issues were reported."},
        ]

    def fake_extract(system_prompt: str, user_content: str) -> dict[str, Any]:
        if "East Station" in user_content:
            return found_fields({
                "speaker_topic": {"value": "turbine vibration", "quote": "turbine inspection"},
                "facility": {"value": "East Station", "quote": "East Station"},
            })
        return found_fields({
            "speaker_topic": {"value": "all clear", "quote": "No further issues"},
            "facility": {"value": "unspecified", "quote": None},
        })

    laceleaf_tools.register_transcriber("test_extract_asr", fake_asr, version="1")
    laceleaf_tools.register_extractor("test_asr_ext", fake_extract, version="1")
    try:
        b["audio"].run(laceleaf_tools.transcribe_audio(engine="test_extract_asr"), into="segments")
        b["segments"].run(
            laceleaf_tools.extract(schema=TranscriptFinding, source="text", engine="test_asr_ext"),
            into="findings",
        )
        row = b.sql(
            "SELECT speaker_topic, facility, unit_ref FROM findings WHERE facility = 'East Station'"
        ).fetchone()
        assert row is not None and row[:2] == ("turbine vibration", "East Station")
        finding_cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql("SELECT cite FROM findings_evidence WHERE result_ref = ?", [row[2]]).fetchall()
        }
        chain = finding_cites["speaker_topic"].chain()
        assert len(chain) == 2
        assert chain[0].found_in == "segments" and chain[0].field == "text" and chain[0].quote == "turbine inspection"
        assert chain[1].found_in == "hearing.wav" and isinstance(chain[1].location, laceleaf.TimeRange)
        assert (chain[1].t0, chain[1].t1) == (0.5, 3.5)

        b["segments"].per("file").run(
            laceleaf_tools.extract(schema=TranscriptFinding, source="text", engine="test_asr_ext", input="selection"),
            into="recording_findings",
        )
        rec_row = b.sql("SELECT facility, unit_ref FROM recording_findings").fetchone()
        assert rec_row is not None and rec_row[0] == "East Station"
        rec_cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql("SELECT cite FROM recording_findings_evidence WHERE result_ref = ?", [rec_row[1]]).fetchall()
        }
        assert len(rec_cites["facility"].chain()) == 2
        assert isinstance(rec_cites["facility"].chain()[1].location, laceleaf.TimeRange)
    finally:
        laceleaf_tools.unregister_transcriber("test_extract_asr")
        laceleaf_tools.unregister_extractor("test_asr_ext")


def test_unicode_casefold_span_and_ambiguous_quote_ungrounded(b: laceleaf.Bucket) -> None:
    """Codex #3897 regressions: Turkish İ offset accuracy and ambiguous quote refusal."""
    import laceleaf_tools

    b.add_table(
        "notes",
        [{"id": 1, "body": "İ OK done"}, {"id": 2, "body": "ok before; ok after"}],
        key="id",
    )
    laceleaf_tools.register_extractor("test_unicode_ext", lambda s, u: found_fields({"code": {"value": "OK", "quote": "ok"}}))
    try:
        b["notes"].run(
            laceleaf_tools.extract(schema=CodeRecord, source="body", engine="test_unicode_ext"),
            into="codes",
            strict=True,
        )
        rows = dict(b.sql("SELECT id, cite FROM codes ORDER BY id").fetchall())
        assert len(rows[1]) == 1 and len(rows[2]) == 1
        c1 = b.read(rows[1][0])
        assert c1.quote == "OK"
        assert c1.location == laceleaf.TextSpan(2, 4, field="body")
        # "ok" appears twice in row 2, so no span is chosen; the citation is the whole row.
        c2 = b.read(rows[2][0])
        assert c2.location == laceleaf.units.WholeUnit() and c2.quote is None
        assert c2.meta == {"grounding": "unit", "attempted_quote": "ok", "grounding_reason": "ambiguous"}
    finally:
        laceleaf_tools.unregister_extractor("test_unicode_ext")


def test_extract_rows_multi_column_reuse_and_pydantic_validation(b: laceleaf.Bucket) -> None:
    import laceleaf_tools

    b.add_table(
        "articles",
        pa.table({
            "id": [1],
            "title": ["Pump outage at Pier 4"],
            "body": ["Crews isolated the leak after pressure dropped."],
        }),
        key="id",
    )

    calls = 0

    def fake_extract(system_prompt: str, user_content: str) -> str:
        nonlocal calls
        calls += 1
        return json.dumps(found_fields({
            "entity": {"value": "Pier 4", "quote": "Pier 4"},
            "risk": {"value": "pressure drop", "quote": "pressure dropped"},
        }))

    laceleaf_tools.register_extractor("test_row_ext", fake_extract, version="1")
    laceleaf_tools.register_extractor("test_bad_val_ext", lambda s, u: found_fields({"quantity": {"value": -3}}), version="1")
    try:
        cfg = laceleaf_tools.extract(schema=RowSummary, source=["title", "body"], engine="test_row_ext")
        b["articles"].run(cfg, into="out", strict=True)
        row = b.sql("SELECT entity, risk, unit_ref FROM out").fetchone()
        assert row is not None and row[:2] == ("Pier 4", "pressure drop")
        cites = {b.read(ref).label: b.read(ref) for (ref,) in b.sql("SELECT cite FROM out_evidence WHERE result_ref = ?", [row[2]]).fetchall()}
        assert cites["entity"].field == "title" and cites["entity"].quote == "Pier 4"
        assert cites["risk"].field == "body" and cites["risk"].quote == "pressure dropped"
        assert calls == 1

        # Unchanged rerun reuses result
        plan = b["articles"].plan(cfg, into="out")
        assert plan.reused == 1 and plan.to_run == 0

        # A value that still fails the schema after the repair is stored as None; the row is kept
        b["articles"].run(
            laceleaf_tools.extract(schema=OrderRecord, source="body", engine="test_bad_val_ext"),
            into="orders",
            strict=True,
        )
        assert b.sql("SELECT name, quantity FROM orders").fetchall() == [(None, None)]
    finally:
        laceleaf_tools.unregister_extractor("test_row_ext")
        laceleaf_tools.unregister_extractor("test_bad_val_ext")


def test_extract_validation_errors_and_explicit_hosted_model(b: laceleaf.Bucket) -> None:
    import laceleaf_tools

    b.add_table("items", pa.table({"id": [1], "body": ["hello"]}), key="id")
    called = 0

    def spy_extract(system_prompt: str, user_content: str) -> dict[str, Any]:
        nonlocal called
        called += 1
        return found_fields({"entity": "x", "risk": None})

    laceleaf_tools.register_extractor("test_spy_ext", spy_extract, version="1")
    try:
        # Default 'litellm' backend requires explicit model= (no implicit hosted model)
        with pytest.raises(laceleaf.LaceleafError):
            laceleaf_tools.extract(schema=RowSummary, source="body")

        # Plain JSON Schema dicts are rejected up front
        with pytest.raises(laceleaf.LaceleafError):
            laceleaf_tools.extract(
                schema={"type": "object", "properties": {"a": {"type": "string"}}},  # type: ignore[arg-type]
                source="body",
                engine="test_spy_ext",
            )
        with pytest.raises(laceleaf.LaceleafError):
            laceleaf_tools.extract(schema=RowSummary, source=[], engine="test_spy_ext")
        with pytest.raises(laceleaf.LaceleafError):
            laceleaf_tools.extract(schema=RowSummary, source=["body", "body"], engine="test_spy_ext")
        with pytest.raises(laceleaf.LaceleafError):
            laceleaf_tools.extract(schema=RowSummary, source="body", input_mode="bad", engine="test_spy_ext")
        with pytest.raises(laceleaf.LaceleafError):
            laceleaf_tools.extract(schema=RowSummary, source="body", engine="no_such_engine")

        # Missing column fails strictly before calling extractor
        res = b["items"].run(
            laceleaf_tools.extract(schema=RowSummary, source="missing_col", engine="test_spy_ext"),
            into="bad_col",
        )
        assert res.summary.failed == 1 and called == 0
    finally:
        laceleaf_tools.unregister_extractor("test_spy_ext")


def test_aliased_model_uses_python_field_names_end_to_end(b: laceleaf.Bucket) -> None:
    """Codex #3902 fix 1: prompt schema, unpacking, validation, and citations all use Python field names."""
    import laceleaf_tools

    class AliasedCase(BaseModel):
        case_number: str | None = Field(default=None, alias="caseNumber")

    b.add_table("filings", [{"id": 1, "body": "Docket AB123 was filed Monday."}], key="id")
    seen_prompts: list[str] = []

    def backend(system_prompt: str, user_content: str) -> dict[str, Any]:
        seen_prompts.append(system_prompt)
        return found_fields({"case_number": {"value": "AB123", "quote": "AB123"}})

    laceleaf_tools.register_extractor("test_alias_ext", backend, version="1")
    try:
        b["filings"].run(
            laceleaf_tools.extract(schema=AliasedCase, source="body", engine="test_alias_ext"),
            into="cases",
            strict=True,
        )
        assert '"case_number"' in seen_prompts[0] and '"caseNumber"' not in seen_prompts[0]
        row = b.sql("SELECT case_number, cite FROM cases").fetchone()
        assert row is not None and row[0] == "AB123" and len(row[1]) == 1
        cite = b.read(row[1][0])
        assert cite.quote == "AB123" and cite.label == "case_number"
    finally:
        laceleaf_tools.unregister_extractor("test_alias_ext")


def test_jinja2_template_loops_strict_undefined_and_upstream_invalidation(b: laceleaf.Bucket) -> None:
    import laceleaf_tools

    b.add_table(
        "articles",
        pa.table({
            "id": [1],
            "title": ["Pump outage at Pier 4"],
            "body": ["Crews isolated the leak after pressure dropped."],
        }),
        key="id",
    )
    b.add_table("notes", pa.table({"id": [1], "memo": ["Prior outage in May"]}), key="id")

    seen: list[str] = []

    def backend(system_prompt: str, user_content: str) -> dict[str, Any]:
        seen.append(user_content)
        return found_fields({
            "entity": {"value": "Pier 4", "quote": "Pier 4"},
            "risk": {"value": "recurring outage", "quote": "pressure dropped"},
        })

    laceleaf_tools.register_extractor("test_jinja_ext", backend, version="1")
    try:
        with pytest.raises(laceleaf.LaceleafError):
            laceleaf_tools.Template("static text with no variables")
        with pytest.raises(laceleaf.LaceleafError):
            laceleaf_tools.Template("{% if unclosed")

        tpl = laceleaf_tools.Template(
            "Headline: {{ title }}\nBody: {{ body }}\nNotes:\n{% for n in notes %}- {{ n.memo }}\n{% endfor %}",
            notes=b["notes"],
        )
        cfg = laceleaf_tools.extract(schema=RowSummary, source=tpl, engine="test_jinja_ext")
        b["articles"].run(cfg, into="tpl_out", strict=True)
        assert "- Prior outage in May" in seen[0]
        row = b.sql("SELECT entity, risk, unit_ref FROM tpl_out").fetchone()
        assert row is not None and row[:2] == ("Pier 4", "recurring outage")
        cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql("SELECT cite FROM tpl_out_evidence WHERE result_ref = ?", [row[2]]).fetchall()
        }
        assert cites["entity"].field == "title" and cites["risk"].field == "body"

        # Unchanged rerun reuses result; updating upstream `notes` invalidates it
        assert b["articles"].plan(cfg, into="tpl_out").reused == 1
        b.add_table("notes", pa.table({"id": [1], "memo": ["Updated May memo"]}), key="id")
        assert b["articles"].plan(cfg, into="tpl_out").to_run == 1

        # StrictUndefined fails strictly before calling the extractor
        before_calls = len(seen)
        bad = b["articles"].run(
            laceleaf_tools.extract(
                schema=RowSummary,
                source=laceleaf_tools.Template("Need {{ missing_var }}"),
                engine="test_jinja_ext",
            ),
            into="bad_tpl",
        )
        assert bad.summary.failed == 1 and len(seen) == before_calls
    finally:
        laceleaf_tools.unregister_extractor("test_jinja_ext")


def test_file_and_page_reject_row_sources_and_empty_relation_before_calling_backend(
    b: laceleaf.Bucket, tmp_path: Path,
) -> None:
    """Codex #3908 regression: never silently substitute PDF text for invalid or empty sources."""
    import laceleaf_tools

    pdf = make_pdf(tmp_path / "secret.pdf", ["CONFIDENTIAL BODY TEXT"])
    b.add_files("docs", [pdf])
    b.add_table("empty_pages", pa.table({"id": [1], "file": ["other.pdf"], "page": [1], "text": ["other"]}), key="id")

    seen: list[Any] = []

    def spy_backend(system_prompt: str, user_content: Any) -> dict[str, Any]:
        seen.append(user_content)
        return found_fields({"code": {"value": "X", "quote": "X"}})

    laceleaf_tools.register_extractor("test_pdf_guard_ext", spy_backend, version="1")
    try:
        bad_sources: list[Any] = [
            laceleaf_tools.Template("ONLY {{ missing }}"),
            "body",
            ["body", "title"],
            b["empty_pages"],
        ]
        for idx, bad_src in enumerate(bad_sources):
            file_res = b["docs"].run(
                laceleaf_tools.extract(schema=CodeRecord, source=bad_src, engine="test_pdf_guard_ext"),
                into=f"bad_file_{idx}",
            )
            assert file_res.summary.failed == 1
            page_res = b.pages("docs").run(
                laceleaf_tools.extract(schema=CodeRecord, source=bad_src, engine="test_pdf_guard_ext"),
                into=f"bad_page_{idx}",
            )
            assert page_res.summary.failed == 1
        assert seen == []
    finally:
        laceleaf_tools.unregister_extractor("test_pdf_guard_ext")



@pytest.mark.parametrize("grouped", [False, True])
def test_extract_native_selected_pages(b: laceleaf.Bucket, tmp_path: Path, grouped: bool) -> None:
    import base64

    import laceleaf_tools
    from laceleaf.pdfs.ops import pdf_page_count, pdf_page_text

    original = make_pdf(tmp_path / "original.pdf", [f"Marker {i}" for i in range(1, 9)])
    b.add_files("docs", [original])
    uploads = []
    texts: list[str] = []
    filenames: list[str] = []

    def extract(_system: str, content: Any) -> dict[str, Any]:
        texts.append("\n".join(part["text"] for part in content if part["type"] == "text"))
        filenames.append(next(part["file"]["filename"] for part in content if part["type"] == "file"))
        data = next(part["file"]["file_data"] for part in content if part["type"] == "file")
        attachment = tmp_path / "sent.pdf"
        attachment.write_bytes(base64.b64decode(data.split(",", 1)[1]))
        count = pdf_page_count(attachment)
        uploads.append([pdf_page_text(str(attachment), n).strip() for n in range(1, count + 1)])
        # Original page 8 is outside the attachment. It must trigger repair.
        pos = 8 if len(uploads) == 1 else count
        return found_fields({"code": {"value": "Marker 8", "quote": "Marker 8", "page": pos}})

    laceleaf_tools.register_extractor("inspect_selected_pdf", extract, version="1")
    try:
        tool = laceleaf_tools.extract(schema=CodeRecord, engine="inspect_selected_pdf", input_mode="pdf",
                                   input="selection" if grouped else "unit")
        b.pages("docs").filter("page IN (3, 8)" if grouped else "page = 8").run(tool, into="codes", strict=True)
    finally:
        laceleaf_tools.unregister_extractor("inspect_selected_pdf")
    assert uploads == [["Marker 3", "Marker 8"] if grouped else ["Marker 8"]] * 2
    page_map = (
        "Attachment page 1 = original.pdf page 3\nAttachment page 2 = original.pdf page 8"
        if grouped else "Attachment page 1 = original.pdf page 8"
    )
    assert all(page_map in text for text in texts)
    assert "not a number printed on the page" in texts[0]
    count = 2 if grouped else 1
    assert f"supply an attachment page from 1 to {count}; got 8" in texts[1]
    assert filenames == ["original.pdf"] * 2
    cite, = b["codes"].rows()[0]["cite"]
    assert (cite.file, cite.page, cite.meta["model_page"], cite.quote) == ("original.pdf", 8, 8, "Marker 8")
    assert cite.meta["attachment_page"] == count


def test_native_selection_maps_each_field_to_its_source_pdf(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import base64

    import laceleaf_tools
    from laceleaf.pdfs.ops import pdf_page_count, pdf_page_text

    b.add_files("docs", [make_pdf(tmp_path / f"{name}.pdf", ["Private", name]) for name in ("Acme", "Beta")])
    sent: list[tuple[str, str]] = []

    def respond(_system: str, content: Any) -> dict[str, Any]:
        sent.append((
            "\n".join(part["text"] for part in content if part["type"] == "text"),
            next(part["file"]["filename"] for part in content if part["type"] == "file"),
        ))
        data = next(part["file"]["file_data"] for part in content if part["type"] == "file")
        attachment = tmp_path / "packet.pdf"
        attachment.write_bytes(base64.b64decode(data.split(",", 1)[1]))
        assert pdf_page_count(attachment) == 2
        fields = {}
        for position in (1, 2):
            name = pdf_page_text(str(attachment), position).strip()
            fields[{"Acme": "entity", "Beta": "risk"}[name]] = {"value": name, "quote": name, "page": position}
        return found_fields(fields)

    laceleaf_tools.register_extractor("inspect_two_files", respond, version="1")
    try:
        tool = laceleaf_tools.extract(schema=RowSummary, engine="inspect_two_files", input_mode="pdf", input="selection")
        b.pages("docs").filter("page = 2").run(tool, into="found", strict=True)
    finally:
        laceleaf_tools.unregister_extractor("inspect_two_files")
    (text, filename), = sent
    assert "Attachment page 1 = Acme.pdf page 2\nAttachment page 2 = Beta.pdf page 2" in text
    assert filename == "selected-pages.pdf"
    cites = b["found"].rows()[0]["cite"]
    assert {(c.file, c.page, c.meta["model_page"], c.meta["attachment_page"], c.quote) for c in cites} == {
        ("Acme.pdf", 2, 2, 1, "Acme"), ("Beta.pdf", 2, 2, 2, "Beta")
    }


def test_native_pdf_selections_run_in_parallel_by_file(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import laceleaf_tools

    names = [f"report-{idx}.pdf" for idx in range(8)]
    b.add_files("docs", [make_pdf(tmp_path / name, ["First", "Excluded", "Total"]) for name in names])

    def respond(_system: str, _content: Any) -> dict[str, Any]:
        return found_fields({"code": {"value": "Total", "quote": "Total", "page": 2}})

    laceleaf_tools.register_extractor("grouped_native_pdf", respond, version="1")
    try:
        tool = laceleaf_tools.extract(schema=CodeRecord, engine="grouped_native_pdf", input_mode="pdf", input="selection")
        b.pages("docs").filter("page IN (1, 3)").run(tool, into="found", group_by="file", parallel=4, strict=True)
    finally:
        laceleaf_tools.unregister_extractor("grouped_native_pdf")
    rows = b["found"].rows()
    assert sorted(row["file"] for row in rows) == names
    for row in rows:
        cite, = row["cite"]
        assert (cite.file, cite.page) == (row["file"], 3)


class _AmountOnly(BaseModel):
    amount: str | None


def test_row_cite_on_unlocated_page_citation_reports_the_model_page(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import laceleaf_tools

    pdf = make_pdf(tmp_path / "memo.pdf", ["Cover page", "Second page text"])
    b.add_files("docs", [pdf])

    def fake(system_prompt: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        return found_fields({"amount": {"value": "unlisted", "quote": "a quote not on the page", "page": 2}})

    laceleaf_tools.register_extractor("test_unlocated_ext", fake, version="1")
    try:
        b["docs"].run(laceleaf_tools.extract(schema=_AmountOnly, engine="test_unlocated_ext"), into="memo")
        (ref,) = b.sql("SELECT unit_ref FROM memo").fetchone()
        saved = b.read(b.sql("SELECT cite[1] FROM memo").fetchone()[0])
        assert saved.meta["grounding"] == "page" and saved.page == 2

        outside = b["memo"].row(ref).cite("unlisted", field="amount")
        assert outside.page == b.read(outside.ref).page == 2
    finally:
        laceleaf_tools.unregister_extractor("test_unlocated_ext")


def test_extract_one_record_per_file_from_a_page_selection(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """The docstring's per-file call shape: input="selection" over page_text, grouped by file."""
    import laceleaf_tools

    class Contract(BaseModel):
        project: str | None = None
        amount: float | None = None

    prompts: list[str] = []

    def fake(system_prompt: str, user_content: Any) -> dict[str, Any]:
        prompts.append(user_content)
        if "water main" in user_content:
            return found_fields({
                "project": {"value": "water main repair", "quote": "water main repair", "page": 1},
                "amount": {"value": 1250000.0, "quote": "1,250,000", "page": 2},
            })
        return found_fields({"project": {"value": "paving", "quote": "paving", "page": 1}})

    src = tmp_path / "drop"
    src.mkdir()
    make_pdf(src / "minutes.pdf", ["Item 4: water main repair", "Approved for $1,250,000"])
    make_pdf(src / "agenda.pdf", ["Item 1: paving"])
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    laceleaf_tools.read_pages(b, ocr=None)
    laceleaf_tools.register_extractor("test_per_file_ext", fake, version="1")
    try:
        b.run(laceleaf_tools.extract(schema=Contract, engine="test_per_file_ext", input="selection"),
              over=b["page_text"], group_by="file", into="records")
    finally:
        laceleaf_tools.unregister_extractor("test_per_file_ext")

    assert len(prompts) == 2
    rows = {r["file"]: r for r in b["records"].rows()}
    assert set(rows) == {"minutes.pdf", "agenda.pdf"}
    row = rows["minutes.pdf"]
    assert (row["project"], row["amount"]) == ("water main repair", 1250000.0)
    assert {c.label: c.quote for c in row["cite"]} == {"project": "water main repair", "amount": "1,250,000"}
    assert len({c.unit_ref for c in row["cite"]}) == 2  # the record's fields cite two pages
