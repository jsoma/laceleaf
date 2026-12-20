"""Tests for Wave 3 Build 1: capped re-ask with exact errors in `laceleaf_tools.extract`."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import found_fields, make_pdf
from pydantic import BaseModel, Field, model_validator

import laceleaf
import laceleaf_tools


class InvoiceRecord(BaseModel):
    vendor: str
    amount: float


class DateRangeRecord(BaseModel):
    start_date: str
    end_date: str

    @model_validator(mode="after")
    def _check_dates(self) -> DateRangeRecord:
        if self.end_date < self.start_date:
            raise ValueError("end_date must be >= start_date")
        return self


class FilingNote(BaseModel):
    vendor: str
    clause: str = Field(description="Key clause summary")


def test_invalid_retries_argument_rejected() -> None:
    def dummy(system_prompt: str, user_content: str) -> dict[str, Any]:
        return found_fields({"vendor": {"value": "X", "quote": None}, "amount": {"value": 1.0, "quote": None}})

    laceleaf_tools.register_extractor("test_w3_invalid_retries", dummy, version="1")
    try:
        for bad in (-1, True, False, "1", 1.5, None):
            with pytest.raises(laceleaf.LaceleafError) as exc:
                laceleaf_tools.extract(
                    schema=InvoiceRecord,
                    source="body",
                    engine="test_w3_invalid_retries",
                    retries=bad,  # type: ignore[arg-type]
                )
            assert exc.value.code == "invalid_argument"
    finally:
        laceleaf_tools.unregister_extractor("test_w3_invalid_retries")


def test_reask_fixes_pydantic_type_error_on_retry_1_with_exact_feedback(b: laceleaf.Bucket) -> None:
    """Wrong type ('$' formatted float) triggers retry with field name & validation error, then succeeds."""
    b.add_table("invoices", pa.table({"id": [1], "body": ["Acme Corp billed $12,500 on Monday."]}), key="id")
    seen_users: list[str] = []

    def engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        seen_users.append(user_content)
        if len(seen_users) == 1:
            return found_fields({
                "vendor": {"value": "Acme Corp", "quote": "Acme Corp"},
                "amount": {"value": "$12,500", "quote": "$12,500"},
            })
        return found_fields({
            "vendor": {"value": "Acme Corp", "quote": "Acme Corp"},
            "amount": {"value": 12500.0, "quote": "$12,500"},
        })

    laceleaf_tools.register_extractor("test_w3_type_retry", engine, version="1")
    try:
        b["invoices"].run(
            laceleaf_tools.extract(schema=InvoiceRecord, source="body", engine="test_w3_type_retry", retries=1),
            into="parsed",
            strict=True,
        )
        assert len(seen_users) == 2
        retry_prompt = seen_users[1]
        assert "amount" in retry_prompt
        assert "valid number" in retry_prompt.lower() or "float" in retry_prompt.lower()

        row = b.sql("SELECT vendor, amount, unit_ref FROM parsed").fetchone()
        assert row is not None and row[:2] == ("Acme Corp", 12500.0)
        cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql("SELECT cite FROM parsed_evidence WHERE result_ref = ?", [row[2]]).fetchall()
        }
        assert cites["vendor"].quote == "Acme Corp"
        assert cites["amount"].quote == "$12,500"
    finally:
        laceleaf_tools.unregister_extractor("test_w3_type_retry")


def test_missing_required_field_is_null_without_a_reask(b: laceleaf.Bucket) -> None:
    """A required field the model leaves out is null and not found; it is not a validation error."""
    b.add_table("invoices", pa.table({"id": [1], "body": ["Acme Corp billed 400.00."]}), key="id")
    seen_users: list[str] = []

    def engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        seen_users.append(user_content)
        return found_fields({"vendor": {"value": "Acme Corp", "quote": "Acme Corp"}})

    laceleaf_tools.register_extractor("test_w3_missing_retry", engine, version="1")
    try:
        b["invoices"].run(
            laceleaf_tools.extract(schema=InvoiceRecord, source="body", engine="test_w3_missing_retry"),
            into="parsed_missing",
            strict=True,
        )
        assert len(seen_users) == 1
        assert b.sql("SELECT vendor, amount FROM parsed_missing").fetchone() == ("Acme Corp", None)
    finally:
        laceleaf_tools.unregister_extractor("test_w3_missing_retry")


def test_reask_fixes_model_validator_error_with_multiturn_messages(b: laceleaf.Bucket) -> None:
    """@model_validator error feeds back exact message over multi-turn `messages` for engines supporting it."""
    b.add_table(
        "leases",
        pa.table({"id": [1], "body": ["Lease runs from 2025-01-01 through 2025-12-31."]}),
        key="id",
    )
    seen_messages: list[list[dict[str, Any]]] = []

    def engine(
        system_prompt: str,
        user_content: str,
        *,
        messages: list[dict[str, Any]] | None = None,
    ) -> str:
        assert messages is not None
        seen_messages.append(list(messages))
        if len(seen_messages) == 1:
            return json.dumps(found_fields({
                "start_date": {"value": "2025-12-31", "quote": "2025-12-31"},
                "end_date": {"value": "2025-01-01", "quote": "2025-01-01"},
            }))
        return json.dumps(found_fields({
            "start_date": {"value": "2025-01-01", "quote": "2025-01-01"},
            "end_date": {"value": "2025-12-31", "quote": "2025-12-31"},
        }))

    laceleaf_tools.register_extractor("test_w3_model_val_retry", engine, version="1")
    try:
        b["leases"].run(
            laceleaf_tools.extract(schema=DateRangeRecord, source="body", engine="test_w3_model_val_retry"),
            into="dates",
            strict=True,
        )
        assert len(seen_messages) == 2
        assert [m["role"] for m in seen_messages[0]] == ["system", "user"]
        assert [m["role"] for m in seen_messages[1]] == ["system", "user", "assistant", "user"]
        assert "2025-12-31" in seen_messages[1][2]["content"]
        assert "end_date must be >= start_date" in seen_messages[1][3]["content"]

        row = b.sql("SELECT start_date, end_date FROM dates").fetchone()
        assert row == ("2025-01-01", "2025-12-31")
    finally:
        laceleaf_tools.unregister_extractor("test_w3_model_val_retry")


def test_reask_fixes_malformed_and_non_object_json_on_retry_1(b: laceleaf.Bucket) -> None:
    """Malformed JSON and non-object JSON trigger retry with parse error and succeed on retry 1."""
    b.add_table("invoices", pa.table({"id": [1], "body": ["Harbor Co billed 500.00."]}), key="id")
    seen_users: list[str] = []

    def malformed_engine(system_prompt: str, user_content: str) -> str:
        seen_users.append(user_content)
        if len(seen_users) == 1:
            return '{"vendor": {"value": "Harbor Co", '
        return json.dumps(found_fields({
            "vendor": {"value": "Harbor Co", "quote": "Harbor Co"},
            "amount": {"value": 500.0, "quote": "500.00"},
        }))

    seen_non_obj: list[str] = []

    def non_object_engine(system_prompt: str, user_content: str) -> str:
        seen_non_obj.append(user_content)
        if len(seen_non_obj) == 1:
            return "[1, 2, 3]"
        return json.dumps(found_fields({
            "vendor": {"value": "Harbor Co", "quote": "Harbor Co"},
            "amount": {"value": 500.0, "quote": "500.00"},
        }))

    laceleaf_tools.register_extractor("test_w3_json_retry", malformed_engine, version="1")
    laceleaf_tools.register_extractor("test_w3_non_obj_retry", non_object_engine, version="1")
    try:
        b["invoices"].run(
            laceleaf_tools.extract(schema=InvoiceRecord, source="body", engine="test_w3_json_retry"),
            into="parsed_json",
            strict=True,
        )
        assert len(seen_users) == 2
        assert "json" in seen_users[1].lower()
        assert b.sql("SELECT vendor, amount FROM parsed_json").fetchone() == ("Harbor Co", 500.0)

        b["invoices"].run(
            laceleaf_tools.extract(schema=InvoiceRecord, source="body", engine="test_w3_non_obj_retry"),
            into="parsed_non_obj",
            strict=True,
        )
        assert len(seen_non_obj) == 2
        assert "json object" in seen_non_obj[1].lower()
        assert b.sql("SELECT vendor, amount FROM parsed_non_obj").fetchone() == ("Harbor Co", 500.0)
    finally:
        laceleaf_tools.unregister_extractor("test_w3_json_retry")
        laceleaf_tools.unregister_extractor("test_w3_non_obj_retry")


def test_unmatched_quote_does_not_reask_on_row_or_pdf_page(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Valid Pydantic values with an unmatched quote take strictly 1 engine call (no quote re-ask)."""
    b.add_table(
        "memos",
        pa.table({"id": [1], "body": ["Northwind Energy agreed to indemnify all subcontractors."]}),
        key="id",
    )
    pdf = make_pdf(
        tmp_path / "agreement.pdf",
        ["Vendor: Cascade Steel Works. Clause: strictly prohibits late delivery fees."],
    )
    b.add_files("docs", [pdf])

    row_calls = 0

    def row_engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        nonlocal row_calls
        row_calls += 1
        return found_fields({
            "vendor": {"value": "Northwind Energy", "quote": "Northwind Corp"},
            "clause": {"value": "indemnity", "quote": "promised to cover subcontractor liability"},
        })

    pdf_calls = 0

    def pdf_engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        nonlocal pdf_calls
        pdf_calls += 1
        return found_fields({
            "vendor": {"value": "Cascade Steel Works", "quote": "Cascade Steel Works"},
            "clause": {"value": "no late fees", "quote": "forbids penalties for tardy shipments"},
        })

    laceleaf_tools.register_extractor("test_w3_row_no_quote_retry", row_engine, version="1")
    laceleaf_tools.register_extractor("test_w3_pdf_no_quote_retry", pdf_engine, version="1")
    try:
        b["memos"].run(
            laceleaf_tools.extract(schema=FilingNote, source="body", engine="test_w3_row_no_quote_retry", retries=2),
            into="row_notes",
            strict=True,
        )
        assert row_calls == 1
        assert b.sql("SELECT vendor, clause FROM row_notes").fetchone() == ("Northwind Energy", "indemnity")
        row_cites = {c.label: c for c in b["row_notes"].citations()}
        assert set(row_cites) == {"vendor", "clause"}
        assert row_cites["vendor"].quote == "Northwind Energy"
        assert row_cites["vendor"].meta == {"grounding": "text_match"}
        assert row_cites["clause"].quote is None
        assert row_cites["clause"].meta == {
            "grounding": "unit", "attempted_quote": "promised to cover subcontractor liability",
        }

        b.pages("docs").run(
            laceleaf_tools.extract(schema=FilingNote, engine="test_w3_pdf_no_quote_retry", retries=2),
            into="page_notes",
            strict=True,
        )
        assert pdf_calls == 1
        row = b.sql("SELECT vendor, clause, unit_ref FROM page_notes").fetchone()
        assert row is not None and row[:2] == ("Cascade Steel Works", "no late fees")
        cites = {
            b.read(ref).label: b.read(ref)
            for (ref,) in b.sql("SELECT cite FROM page_notes_evidence WHERE result_ref = ?", [row[2]]).fetchall()
        }
        assert set(cites) == {"vendor", "clause"}
        assert cites["vendor"].quote == "Cascade Steel Works"
        assert cites["clause"].meta == {"model_page": None, "grounding": "unit", "attempted_quote": "forbids penalties for tardy shipments"}
    finally:
        laceleaf_tools.unregister_extractor("test_w3_row_no_quote_retry")
        laceleaf_tools.unregister_extractor("test_w3_pdf_no_quote_retry")


def test_happy_path_makes_strictly_one_engine_call(b: laceleaf.Bucket) -> None:
    b.add_table("invoices", pa.table({"id": [1], "body": ["Acme Corp billed 750.00."]}), key="id")
    calls = 0

    def engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return found_fields({
            "vendor": {"value": "Acme Corp", "quote": "Acme Corp"},
            "amount": {"value": 750.0, "quote": "750.00"},
        })

    laceleaf_tools.register_extractor("test_w3_happy", engine, version="1")
    try:
        b["invoices"].run(
            laceleaf_tools.extract(schema=InvoiceRecord, source="body", engine="test_w3_happy", retries=3),
            into="ok",
            strict=True,
        )
        assert calls == 1
        assert b.sql("SELECT vendor, amount FROM ok").fetchone() == ("Acme Corp", 750.0)
    finally:
        laceleaf_tools.unregister_extractor("test_w3_happy")


def test_exhausted_value_retries_null_the_field_and_json_retries_raise_invalid_result(b: laceleaf.Bucket) -> None:
    b.add_table("invoices", pa.table({"id": [1], "body": ["Acme Corp billed $12,500."]}), key="id")
    val_calls = 0

    def always_bad_val(system_prompt: str, user_content: str) -> dict[str, Any]:
        nonlocal val_calls
        val_calls += 1
        return found_fields({
            "vendor": {"value": "Acme Corp", "quote": "Acme Corp"},
            "amount": {"value": "$12,500", "quote": "$12,500"},
        })

    json_calls = 0

    def always_bad_json(system_prompt: str, user_content: str) -> str:
        nonlocal json_calls
        json_calls += 1
        return "{not valid json"

    laceleaf_tools.register_extractor("test_w3_always_bad_val", always_bad_val, version="1")
    laceleaf_tools.register_extractor("test_w3_always_bad_json", always_bad_json, version="1")
    try:
        for retries, into in ((1, "val_r1"), (0, "val_r0")):
            val_calls = 0
            b["invoices"].run(
                laceleaf_tools.extract(schema=InvoiceRecord, source="body", engine="test_w3_always_bad_val", retries=retries),
                into=into,
                strict=True,
            )
            assert val_calls == retries + 1
            assert b.sql(f"SELECT vendor, amount FROM {into}").fetchone() == ("Acme Corp", None)
            cites = {c.label: c for c in b[into].citations()}
            assert "value_error" not in (cites["vendor"].meta or {})
            assert cites["amount"].meta["value_error"]
            assert cites["amount"].meta["attempted_quote"] == "$12,500"

        with pytest.raises(laceleaf.LaceleafError) as exc_j1:
            b["invoices"].run(
                laceleaf_tools.extract(schema=InvoiceRecord, source="body", engine="test_w3_always_bad_json", retries=1),
                into="fail_json_r1",
                strict=True,
            )
        assert exc_j1.value.code == "invalid_result"
        assert json_calls == 2

        json_calls = 0
        with pytest.raises(laceleaf.LaceleafError) as exc_j0:
            b["invoices"].run(
                laceleaf_tools.extract(schema=InvoiceRecord, source="body", engine="test_w3_always_bad_json", retries=0),
                into="fail_json_r0",
                strict=True,
            )
        assert exc_j0.value.code == "invalid_result"
        assert json_calls == 1
    finally:
        laceleaf_tools.unregister_extractor("test_w3_always_bad_val")
        laceleaf_tools.unregister_extractor("test_w3_always_bad_json")


def test_litellm_multiturn_reask_with_mock_completion(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Built-in litellm extractor passes multi-turn messages (system, user, assistant, user) on retry."""
    b.add_table("invoices", pa.table({"id": [1], "body": ["River LLC billed $300."]}), key="id")
    calls: list[dict[str, Any]] = []
    replies = [
        '{"found": [{"field": "vendor", "value": "River LLC", "quote": "River LLC"}, {"field": "amount", "value": "$300", "quote": "$300"}]}',
        '{"found": [{"field": "vendor", "value": "River LLC", "quote": "River LLC"}, {"field": "amount", "value": 300.0, "quote": "$300"}]}',
    ]

    def fake_completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        msg = types.SimpleNamespace(content=replies.pop(0))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_completion))

    b["invoices"].run(
        laceleaf_tools.extract(schema=InvoiceRecord, source="body", model="openai/gpt-4.1-mini", retries=1),
        into="litellm_retry",
        strict=True,
    )
    assert len(calls) == 2
    assert [m["role"] for m in calls[0]["messages"]] == ["system", "user"]
    assert [m["role"] for m in calls[1]["messages"]] == ["system", "user", "assistant", "user"]
    assert '"$300"' in calls[1]["messages"][2]["content"]
    assert "amount" in calls[1]["messages"][3]["content"]
    assert b.sql("SELECT vendor, amount FROM litellm_retry").fetchone() == ("River LLC", 300.0)


@pytest.mark.parametrize("as_dict", [False, True])
def test_litellm_terminal_provider_outcomes_fail_after_one_call(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
    as_dict: bool,
) -> None:
    """Codex #5100: length truncation, content_filter, and refusal fail fast in 1 call without retrying."""
    b.add_table("invoices", pa.table({"id": [1], "body": ["River LLC billed $300."]}), key="id")

    def _make_response(
        *,
        content: str | None,
        finish_reason: str | None,
        refusal: str | None = None,
    ) -> Any:
        if as_dict:
            return {
                "choices": [
                    {
                        "finish_reason": finish_reason,
                        "message": {"content": content, "refusal": refusal},
                    }
                ]
            }
        msg = types.SimpleNamespace(content=content, refusal=refusal)
        choice = types.SimpleNamespace(finish_reason=finish_reason, message=msg)
        return types.SimpleNamespace(choices=[choice])

    cases = [
        (
            "length",
            _make_response(content='{"vendor": {"value": "River LLC"', finish_reason="length"),
            ("length", "truncat"),
        ),
        (
            "content_filter",
            _make_response(content="", finish_reason="content_filter"),
            ("content_filter",),
        ),
        (
            "refusal",
            _make_response(
                content=None,
                finish_reason="stop",
                refusal="I cannot process private records",
            ),
            ("refus", "I cannot process private records"),
        ),
    ]

    for tag, response_obj, expected_tokens in cases:
        calls: list[dict[str, Any]] = []

        def _make_completion(resp: Any, log: list[dict[str, Any]]) -> Any:
            def _complete(**kwargs: Any) -> Any:
                log.append(kwargs)
                return resp

            return _complete

        monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=_make_completion(response_obj, calls)))
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b["invoices"].run(
                laceleaf_tools.extract(schema=InvoiceRecord, source="body", model="openai/gpt-4.1-mini", retries=2),
                into=f"litellm_term_{tag}_{int(as_dict)}",
                strict=True,
            )
        assert exc.value.code == "invalid_result"
        assert len(calls) == 1
        err_text = str(exc.value).lower()
        for token in expected_tokens:
            assert token.lower() in err_text


def test_litellm_finish_reason_stop_still_retries_malformed_json_and_validation_errors(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordinary finish_reason='stop' with malformed JSON or Pydantic ValidationError still retries once."""
    b.add_table("invoices", pa.table({"id": [1], "body": ["River LLC billed $300."]}), key="id")

    json_calls: list[dict[str, Any]] = []
    json_replies = [
        types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    finish_reason="stop",
                    message=types.SimpleNamespace(content='{"vendor": "River LLC", ', refusal=None),
                )
            ]
        ),
        types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    finish_reason="stop",
                    message=types.SimpleNamespace(
                        content='{"found": [{"field": "vendor", "value": "River LLC", "quote": "River LLC"}, {"field": "amount", "value": 300.0, "quote": "$300"}]}',
                        refusal=None,
                    ),
                )
            ]
        ),
    ]

    def fake_json_completion(**kwargs: Any) -> Any:
        json_calls.append(kwargs)
        return json_replies.pop(0)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_json_completion))
    b["invoices"].run(
        laceleaf_tools.extract(schema=InvoiceRecord, source="body", model="openai/gpt-4.1-mini", retries=1),
        into="litellm_stop_json_retry",
        strict=True,
    )
    assert len(json_calls) == 2
    assert b.sql("SELECT vendor, amount FROM litellm_stop_json_retry").fetchone() == ("River LLC", 300.0)

    val_calls: list[dict[str, Any]] = []
    val_replies = [
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"found": [{"field": "vendor", "value": "River LLC"}, {"field": "amount", "value": "$300"}]}',
                        "refusal": None,
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"found": [{"field": "vendor", "value": "River LLC", "quote": "River LLC"}, {"field": "amount", "value": 300.0, "quote": "$300"}]}',
                        "refusal": None,
                    },
                }
            ]
        },
    ]

    def fake_val_completion(**kwargs: Any) -> Any:
        val_calls.append(kwargs)
        return val_replies.pop(0)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_val_completion))
    b["invoices"].run(
        laceleaf_tools.extract(schema=InvoiceRecord, source="body", model="openai/gpt-4.1-mini", retries=1),
        into="litellm_stop_val_retry",
        strict=True,
    )
    assert len(val_calls) == 2
    assert b.sql("SELECT vendor, amount FROM litellm_stop_val_retry").fetchone() == ("River LLC", 300.0)
