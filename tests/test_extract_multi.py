"""Tests for Wave 3 D2: one-to-many `extract(..., multi=True, key=None, max_tokens=None)`."""
from __future__ import annotations

import json
import sys
import types
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
from conftest import flat_reply, found_fields, make_pdf, pdf_bytes
from pydantic import BaseModel, Field

import laceleaf
import laceleaf_tools
from laceleaf_tools.extraction.extract import _extract_tool


class Donation(BaseModel):
    donor: str
    date: str
    amount: float = Field(gt=0)


class NullableDonation(BaseModel):
    donor: str | None = None
    date: str | None = None
    amount: float | None = None


class DocketEntry(BaseModel):
    entry_no: int
    motion: str
    status: str


class RulingKind(Enum):
    GRANTED = "granted"
    DENIED = "denied"


class EnumDocketEntry(BaseModel):
    motion: str
    ruling: RulingKind


def _completion(
    content: str | None,
    *,
    finish_reason: str = "stop",
    refusal: str | None = None,
    tokens_in: int = 0,
    tokens_out: int = 0,
) -> Any:
    msg = types.SimpleNamespace(content=content, refusal=refusal)
    choice = types.SimpleNamespace(message=msg, finish_reason=finish_reason)
    usage = types.SimpleNamespace(
        prompt_tokens=tokens_in,
        completion_tokens=tokens_out,
        total_tokens=tokens_in + tokens_out,
    )
    return types.SimpleNamespace(choices=[choice], usage=usage)


def test_multi_key_and_max_tokens_config_validation(b: laceleaf.Bucket) -> None:
    def dummy(system_prompt: str, user_content: Any) -> dict[str, Any]:
        return {"items": []}

    laceleaf_tools.register_extractor("test_multi_cfg_dummy", dummy, version="1")
    try:
        # multi must be a bool
        for bad_multi in (1, 0, "true", None):
            with pytest.raises(laceleaf.LaceleafError) as exc:
                laceleaf_tools.extract(
                    schema=Donation,
                    source="body",
                    engine="test_multi_cfg_dummy",
                    multi=bad_multi,  # type: ignore[arg-type]
                )
            assert exc.value.code == "invalid_argument"

        # key rejected when multi=False
        with pytest.raises(laceleaf.LaceleafError) as exc_key_single:
            laceleaf_tools.extract(
                schema=Donation,
                source="body",
                engine="test_multi_cfg_dummy",
                multi=False,
                key="donor",
            )
        assert exc_key_single.value.code == "invalid_argument"

        # invalid key shapes, duplicates, non-strings, unknown schema fields
        for bad_key in ("", "   ", [], (), ["donor", "donor"], [123], b"donor", "typo", ("donor", "typo")):
            with pytest.raises(laceleaf.LaceleafError) as exc_key:
                laceleaf_tools.extract(
                    schema=Donation,
                    source="body",
                    engine="test_multi_cfg_dummy",
                    multi=True,
                    key=bad_key,  # type: ignore[arg-type]
                )
            assert exc_key.value.code == "invalid_argument"

        # max_tokens must be a positive int or None (booleans rejected)
        for bad_mt in (0, -10, True, False, "100", 1.5):
            with pytest.raises(laceleaf.LaceleafError) as exc_mt:
                laceleaf_tools.extract(
                    schema=Donation,
                    source="body",
                    engine="test_multi_cfg_dummy",
                    multi=True,
                    max_tokens=bad_mt,  # type: ignore[arg-type]
                )
            assert exc_mt.value.code == "invalid_argument"

        # Normalized key tuples stored in settings
        single_key = laceleaf_tools.extract(
            schema=Donation,
            source="body",
            engine="test_multi_cfg_dummy",
            multi=True,
            key="donor",
            max_tokens=2048,
        )
        assert single_key.settings is not None
        assert single_key.settings["multi"] is True
        assert single_key.settings["key"] == ("donor",)
        assert single_key.settings["max_tokens"] == 2048

        tuple_key = laceleaf_tools.extract(
            schema=Donation,
            source="body",
            engine="test_multi_cfg_dummy",
            multi=True,
            key=["donor", "date"],
        )
        assert tuple_key.settings is not None
        assert tuple_key.settings["key"] == ("donor", "date")

        # Direct _extract_tool.fn calls also enforce validation
        b.add_table("rows", [{"id": 1, "body": "hello"}], key="id")
        with pytest.raises(laceleaf.LaceleafError) as exc_direct:
            _extract_tool.fn(
                None,  # type: ignore[arg-type]
                schema=Donation,
                multi=False,
                key="donor",
                engine="test_multi_cfg_dummy",
            )
        assert exc_direct.value.code == "invalid_argument"
    finally:
        laceleaf_tools.unregister_extractor("test_multi_cfg_dummy")


def test_multi_zero_one_and_n_items_saved_unsaved_and_define_refresh(b: laceleaf.Bucket) -> None:
    b.add_table(
        "pages",
        [
            {"id": 1, "body": "Cover page — no donations listed."},
            {"id": 2, "body": "Alice Smith 2024-01-05 $250.00"},
            {"id": 3, "body": "Bob Jones 2024-02-01 $100.00; Carol Lee 2024-02-02 $500.00; Dan Wu 2024-02-03 $75.50"},
        ],
        key="id",
    )
    calls = 0

    def engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if "Cover page" in user_content:
            return {"items": []}
        if "Alice Smith" in user_content:
            return {
                "items": [
                    found_fields({
                        "donor": {"value": "Alice Smith", "quote": "Alice Smith"},
                        "date": {"value": "2024-01-05", "quote": "2024-01-05"},
                        "amount": {"value": 250.0, "quote": "$250.00"},
                    })
                ]
            }
        return {
            "items": [
                found_fields({
                    "donor": {"value": "Bob Jones", "quote": "Bob Jones"},
                    "date": {"value": "2024-02-01", "quote": "2024-02-01"},
                    "amount": {"value": 100.0, "quote": "$100.00"},
                }),
                found_fields({
                    "donor": {"value": "Carol Lee", "quote": "Carol Lee"},
                    "date": {"value": "2024-02-02", "quote": "2024-02-02"},
                    "amount": {"value": 500.0, "quote": "$500.00"},
                }),
                found_fields({
                    "donor": {"value": "Dan Wu", "quote": "Dan Wu"},
                    "date": {"value": "2024-02-03", "quote": "2024-02-03"},
                    "amount": {"value": 75.5, "quote": "$75.50"},
                }),
            ]
        }

    laceleaf_tools.register_extractor("test_multi_01n", engine, version="1")
    try:
        tool = laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_multi_01n")

        # Unsaved run preserves order and counts nothing_found
        unsaved = b["pages"].run(tool)
        assert unsaved.summary.with_results == 2
        assert unsaved.summary.nothing_found == 1
        assert unsaved.summary.failed == 0
        assert [(r["id"], r["donor"], r["amount"]) for r in unsaved.rows] == [
            (2, "Alice Smith", 250.0),
            (3, "Bob Jones", 100.0),
            (3, "Carol Lee", 500.0),
            (3, "Dan Wu", 75.5),
        ]
        assert calls == 3

        # Saved run reuses session results, records nothing_found cleanly, 0 errors
        saved = b["pages"].run(tool, into="donations", strict=True)
        assert saved.summary.with_results == 0  # reused from session
        assert saved.summary.reused_from_preview == 3
        assert saved.summary.failed == 0
        assert b.errors().fetchall() == []
        states = dict(b.sql("SELECT state, count(*) FROM donations_status GROUP BY state").fetchall())
        assert states == {"done": 2, "nothing_found": 1}
        assert b.sql("SELECT id, donor, amount FROM donations").fetchall() == [
            (2, "Alice Smith", 250.0),
            (3, "Bob Jones", 100.0),
            (3, "Carol Lee", 500.0),
            (3, "Dan Wu", 75.5),
        ]

        # Subsequent rerun reuses all 3 units including nothing_found (0 engine calls)
        before_calls = calls
        rerun = b["pages"].run(tool, into="donations", strict=True)
        assert rerun.summary.reused == 3
        assert rerun.summary.processed == 0
        assert calls == before_calls

        # Works with b.define(...) and b.refresh()
        b.define("defined_donations", tool, over="pages")
        ref = b.refresh()
        assert "defined_donations" in ref
        def_states = dict(b.sql("SELECT state, count(*) FROM defined_donations_status GROUP BY state").fetchall())
        assert def_states == {"done": 2, "nothing_found": 1}
        assert b.sql("SELECT donor FROM defined_donations").fetchall() == [
            ("Alice Smith",),
            ("Bob Jones",),
            ("Carol Lee",),
            ("Dan Wu",),
        ]
    finally:
        laceleaf_tools.unregister_extractor("test_multi_01n")


def test_all_null_item_preserved_as_one_row_not_dropped(b: laceleaf.Bucket) -> None:
    b.add_table("pages", [{"id": 1, "body": "[illegible ledger row]"}], key="id")

    def engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        return {
            "items": [
                found_fields({
                    "donor": {"value": None, "quote": None},
                    "date": {"value": None, "quote": None},
                    "amount": {"value": None, "quote": None},
                })
            ]
        }

    laceleaf_tools.register_extractor("test_multi_all_null", engine, version="1")
    try:
        res = b["pages"].run(
            laceleaf_tools.extract(
                schema=NullableDonation,
                multi=True,
                key=("donor", "date"),
                source="body",
                engine="test_multi_all_null",
            ),
            into="null_rows",
            strict=True,
        )
        assert res.summary.with_results == 1
        assert res.summary.nothing_found == 0
        rows = b.sql("SELECT donor, date, amount, key FROM null_rows").fetchall()
        assert rows == [(None, None, None, None)]
    finally:
        laceleaf_tools.unregister_extractor("test_multi_all_null")


def test_key_stability_on_top_insertion_duplicates_and_null_omission(b: laceleaf.Bucket) -> None:
    b.add_table("pages", [{"id": 1, "body": "v1 ledger"}], key="id")

    state: dict[str, list[dict[str, Any]]] = {
        "items": [
            found_fields({
                "donor": {"value": "Alice", "quote": None},
                "date": {"value": "2024-01-01", "quote": None},
                "amount": {"value": 100.0, "quote": None},
            }),
            found_fields({
                "donor": {"value": "Bob", "quote": None},
                "date": {"value": "2024-01-02", "quote": None},
                "amount": {"value": 200.0, "quote": None},
            }),
            # Duplicate key on the same unit -> slot=0 and slot=1
            found_fields({
                "donor": {"value": "Alice", "quote": None},
                "date": {"value": "2024-01-01", "quote": None},
                "amount": {"value": 150.0, "quote": None},
            }),
            # Partial null tuple key -> still emits JSON key
            found_fields({
                "donor": {"value": "Carol", "quote": None},
                "date": {"value": None, "quote": None},
                "amount": {"value": 50.0, "quote": None},
            }),
            # All-null key fields -> key omitted (NULL)
            found_fields({
                "donor": {"value": None, "quote": None},
                "date": {"value": None, "quote": None},
                "amount": {"value": 25.0, "quote": None},
            }),
        ]
    }

    def engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        return {"items": list(state["items"])}

    laceleaf_tools.register_extractor("test_multi_key_engine", engine, version="1")
    try:
        tuple_tool = laceleaf_tools.extract(
            schema=NullableDonation,
            multi=True,
            key=("donor", "date"),
            source="body",
            engine="test_multi_key_engine",
        )
        single_tool = laceleaf_tools.extract(
            schema=NullableDonation,
            multi=True,
            key="donor",
            source="body",
            engine="test_multi_key_engine",
        )
        b["pages"].run(tuple_tool, into="by_tuple", strict=True)
        b["pages"].run(single_tool, into="by_single", strict=True)

        rows_v1 = b.sql("SELECT unit_ref, donor, date, amount, key FROM by_tuple").fetchall()
        assert len(rows_v1) == 5
        # Exact deterministic key serialization
        assert [r[4] for r in rows_v1] == [
            '["Alice","2024-01-01"]',
            '["Bob","2024-01-02"]',
            '["Alice","2024-01-01"]',
            '["Carol",null]',
            None,
        ]
        # Duplicate keys get distinct unit_refs (slot=0 vs slot=1)
        alice_refs_v1 = [r[0] for r in rows_v1 if r[1] == "Alice"]
        assert len(alice_refs_v1) == 2 and alice_refs_v1[0] != alice_refs_v1[1]

        single_keys = [r[0] for r in b.sql("SELECT key FROM by_single").fetchall()]
        assert single_keys == ["Alice", "Bob", "Alice", "Carol", None]

        # Record entity prefixes before inserting a brand new row at index 0
        entities_v1 = {
            (r[1], r[3]): r[0].split(".")[0] for r in rows_v1 if r[1] in ("Alice", "Bob", "Carol")
        }

        # Amend source row so the page reruns with a newly inserted donation at index 0
        state["items"] = [
            found_fields({
                "donor": {"value": "Zara", "quote": None},
                "date": {"value": "2023-12-31", "quote": None},
                "amount": {"value": 999.0, "quote": None},
            }),
            *state["items"],
        ]
        b.add_table("pages", [{"id": 1, "body": "v2 amended ledger"}], key="id")
        b["pages"].run(tuple_tool, into="by_tuple", strict=True)

        rows_v2 = b.sql("SELECT unit_ref, donor, date, amount, key FROM by_tuple").fetchall()
        assert len(rows_v2) == 6
        entities_v2 = {
            (r[1], r[3]): r[0].split(".")[0] for r in rows_v2 if r[1] in ("Alice", "Bob", "Carol")
        }
        # Existing rows keep identical entity identity despite index shift from top insertion
        assert entities_v2 == entities_v1
        zara_entity = next(r[0].split(".")[0] for r in rows_v2 if r[1] == "Zara")
        assert zara_entity not in entities_v1.values()
    finally:
        laceleaf_tools.unregister_extractor("test_multi_key_engine")


def test_per_item_citations_across_row_page_ocr_selection_and_images_bbox(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    # 1. Row mode
    b.add_table(
        "ledgers",
        [
            {
                "id": 1,
                "body": "Alice Smith donated $250.00 on 2024-01-05.\nBob Jones donated $500.00 on 2024-02-01.",
            }
        ],
        key="id",
    )

    def row_engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        return {
            "items": [
                found_fields({
                    "donor": {"value": "Alice Smith", "quote": "Alice Smith"},
                    "date": {"value": "2024-01-05", "quote": "2024-01-05"},
                    "amount": {"value": 250.0, "quote": "donated $250.00"},
                }),
                found_fields({
                    "donor": {"value": "Bob Jones", "quote": "Bob Jones"},
                    "date": {"value": "2024-02-01", "quote": "2024-02-01"},
                    "amount": {"value": 500.0, "quote": "donated $500.00"},
                }),
            ]
        }

    # 2. Page mode (digital + scanned OCR) and Selection mode
    digital_pdf = make_pdf(
        tmp_path / "filing.pdf",
        ["Alice Smith gave $250.00 on 2024-01-05. Bob Jones gave $500.00 on 2024-02-01."],
    )
    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(pdf_bytes([b""]))
    b.add_files("filings", [digital_pdf, scanned_pdf])

    def fake_ocr(image: Any) -> list[dict[str, Any]]:
        return [
            {"text": "Carol Lee 2024-03-01 $300.00", "x0": 0.1, "y0": 0.1, "x1": 0.7, "y1": 0.15},
            {"text": "Dan Wu 2024-03-02 $400.00", "x0": 0.1, "y0": 0.2, "x1": 0.7, "y1": 0.25},
        ]

    def page_engine(system_prompt: str, user_content: Any) -> dict[str, Any]:
        text = user_content if isinstance(user_content, str) else json.dumps(user_content)
        if "Carol Lee" in text:
            return {
                "items": [
                    found_fields({
                        "donor": {"value": "Carol Lee", "quote": "Carol Lee"},
                        "date": {"value": "2024-03-01", "quote": "2024-03-01"},
                        "amount": {"value": 300.0, "quote": "Carol Lee 2024-03-01 $300.00"},
                    }),
                    found_fields({
                        "donor": {"value": "Dan Wu", "quote": "Dan Wu"},
                        "date": {"value": "2024-03-02", "quote": "2024-03-02"},
                        "amount": {"value": 400.0, "quote": "Dan Wu 2024-03-02 $400.00"},
                    }),
                ]
            }
        result = {
            "items": [
                found_fields({
                    "donor": {"value": "Alice Smith", "quote": "Alice Smith"},
                    "date": {"value": "2024-01-05", "quote": "2024-01-05"},
                    "amount": {"value": 250.0, "quote": "gave $250.00"},
                }),
                found_fields({
                    "donor": {"value": "Bob Jones", "quote": "Bob Jones"},
                    "date": {"value": "2024-02-01", "quote": "2024-02-01"},
                    "amount": {"value": 500.0, "quote": "gave $500.00"},
                }),
            ]
        }

        if "--- PAGE 2 ---" in text:
            for page, item in enumerate(result["items"], 1):
                for field in item["found"]:
                    field["page"] = page
        return result

    # 3. Vision / images bbox mode
    def vision_engine(system_prompt: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        return {
            "items": [
                found_fields({
                    "donor": {
                        "value": "Alice Smith",
                        "quote": "Handwritten Alice",
                        "bbox": {"x0": 0.1, "y0": 0.1, "x1": 0.4, "y1": 0.15},
                    },
                    "date": {
                        "value": "2024-01-05",
                        "quote": "Handwritten date 1",
                        "bbox": {"x0": 0.45, "y0": 0.1, "x1": 0.65, "y1": 0.15},
                    },
                    "amount": {
                        "value": 250.0,
                        "quote": "gave $250.00",
                        "bbox": {"x0": 0.7, "y0": 0.1, "x1": 0.9, "y1": 0.15},
                    },
                }),
                found_fields({
                    "donor": {
                        "value": "Bob Jones",
                        "quote": "Handwritten Bob",
                        "bbox": {"x0": 0.1, "y0": 0.3, "x1": 0.4, "y1": 0.35},
                    },
                    "date": {
                        "value": "2024-02-01",
                        "quote": "Handwritten date 2",
                        "bbox": {"x0": 0.45, "y0": 0.3, "x1": 0.65, "y1": 0.35},
                    },
                    "amount": {
                        "value": 500.0,
                        "quote": "Handwritten 500",
                        "bbox": {"x0": 0.7, "y0": 0.3, "x1": 0.9, "y1": 0.35},
                    },
                }),
            ]
        }

    laceleaf_tools.register_ocr_engine("test_multi_ocr", fake_ocr, version="1")
    laceleaf_tools.register_extractor("test_multi_row_cite", row_engine, version="1")
    laceleaf_tools.register_extractor("test_multi_page_cite", page_engine, version="1")
    laceleaf_tools.register_extractor("test_multi_vision_cite", vision_engine, version="1")
    try:
        # Row citations isolated per item
        b["ledgers"].run(
            laceleaf_tools.extract(schema=Donation, multi=True, key="donor", source="body", engine="test_multi_row_cite"),
            into="row_donations",
            strict=True,
        )
        alice_row_cites = {c.label: c for c in b["row_donations"].filter("donor = 'Alice Smith'").citations()}
        bob_row_cites = {c.label: c for c in b["row_donations"].filter("donor = 'Bob Jones'").citations()}
        assert {k: v.quote for k, v in alice_row_cites.items()} == {
            "donor": "Alice Smith",
            "date": "2024-01-05",
            "amount": "donated $250.00",
        }
        assert {k: v.quote for k, v in bob_row_cites.items()} == {
            "donor": "Bob Jones",
            "date": "2024-02-01",
            "amount": "donated $500.00",
        }

        # Page (digital + OCR) citations isolated per item
        b.pages("filings").run(laceleaf_tools.ocr_pages(engine="test_multi_ocr"), into="ocr_pages")
        b.pages("filings").run(
            laceleaf_tools.extract(
                schema=Donation,
                multi=True,
                key="donor",
                source=b["ocr_pages"],
                engine="test_multi_page_cite",
            ),
            into="page_donations",
            strict=True,
        )
        alice_page_cites = {c.label: c for c in b["page_donations"].filter("donor = 'Alice Smith'").citations()}
        carol_page_cites = {c.label: c for c in b["page_donations"].filter("donor = 'Carol Lee'").citations()}
        dan_page_cites = {c.label: c for c in b["page_donations"].filter("donor = 'Dan Wu'").citations()}
        assert alice_page_cites["donor"].quote == "Alice Smith"
        assert isinstance(alice_page_cites["donor"].location, laceleaf.TextSpan)
        assert carol_page_cites["donor"].bbox == (0.1, 0.1, 0.7, 0.15)
        assert carol_page_cites["donor"].meta == {"model_page": None, "grounding": "ocr_match"}
        assert dan_page_cites["donor"].bbox == (0.1, 0.2, 0.7, 0.25)

        # Selection (per("file")) citations isolated per item and chain back to OCR page
        b["ocr_pages"].per("file").run(
            laceleaf_tools.extract(
                schema=Donation,
                multi=True,
                key="donor",
                source="text",
                engine="test_multi_page_cite",
                input="selection",
            ),
            into="selection_donations",
            strict=True,
        )
        carol_sel = {c.label: c for c in b["selection_donations"].filter("donor = 'Carol Lee'").citations()}
        dan_sel = {c.label: c for c in b["selection_donations"].filter("donor = 'Dan Wu'").citations()}
        assert carol_sel["donor"].quote == "Carol Lee"
        assert dan_sel["donor"].quote == "Dan Wu"
        assert carol_sel["donor"].chain()[1].found_in == "scanned.pdf"

        # Images bbox mode isolated per item
        b.pages("filings").filter("file = 'filing.pdf'").run(
            laceleaf_tools.extract(
                schema=Donation,
                multi=True,
                key="donor",
                input_mode="images",
                dpi=72,
                engine="test_multi_vision_cite",
            ),
            into="vision_donations",
            strict=True,
        )
        alice_vis = {c.label: c for c in b["vision_donations"].filter("donor = 'Alice Smith'").citations()}
        bob_vis = {c.label: c for c in b["vision_donations"].filter("donor = 'Bob Jones'").citations()}
        assert alice_vis["donor"].bbox == (0.1, 0.1, 0.4, 0.15)
        assert alice_vis["donor"].meta == {"model_page": None, "grounding": "model_bbox"}
        assert alice_vis["amount"].bbox == (0.7, 0.1, 0.9, 0.15)
        assert bob_vis["donor"].bbox == (0.1, 0.3, 0.4, 0.35)
        assert bob_vis["amount"].bbox == (0.7, 0.3, 0.9, 0.35)

        # Whole-File multi-page extraction grounds each item to its own page
        two_page = make_pdf(
            tmp_path / "two_page.pdf",
            ["Alice Smith gave $250.00 on 2024-01-05.", "Bob Jones gave $500.00 on 2024-02-01."],
        )
        b.add_files("multi_page_docs", [two_page])
        b["multi_page_docs"].run(
            laceleaf_tools.extract(
                schema=Donation,
                multi=True,
                key="donor",
                engine="test_multi_page_cite",
            ),
            into="file_donations",
            strict=True,
        )
        alice_file = {c.label: c for c in b["file_donations"].filter("donor = 'Alice Smith'").citations()}
        bob_file = {c.label: c for c in b["file_donations"].filter("donor = 'Bob Jones'").citations()}
        assert alice_file["donor"].page == 1 and alice_file["donor"].quote == "Alice Smith"
        assert bob_file["donor"].page == 2 and bob_file["donor"].quote == "Bob Jones"
    finally:
        laceleaf_tools.unregister_ocr_engine("test_multi_ocr")
        laceleaf_tools.unregister_extractor("test_multi_row_cite")
        laceleaf_tools.unregister_extractor("test_multi_page_cite")
        laceleaf_tools.unregister_extractor("test_multi_vision_cite")


def test_multi_reask_fixes_malformed_json_bad_items_and_indexed_pydantic_errors(b: laceleaf.Bucket) -> None:
    b.add_table("pages", [{"id": 1, "body": "Entry 1, Entry 2, Entry 3"}], key="id")

    # Case 1: Malformed JSON -> fixed on retry 1
    malformed_seen: list[str] = []

    def malformed_engine(system_prompt: str, user_content: str) -> str:
        malformed_seen.append(user_content)
        if len(malformed_seen) == 1:
            return '{"items": [{"donor": {"value": "Alice"'
        return json.dumps({
            "items": [
                found_fields({
                    "donor": {"value": "Alice", "quote": None},
                    "date": {"value": "2024-01-01", "quote": None},
                    "amount": {"value": 100.0, "quote": None},
                })
            ]
        })

    # Case 2: Missing / null / non-list "items" -> re-asked and fixed on retry 1
    bad_envelope_replies: list[dict[str, Any]] = [
        {"not_items": []},
        {"items": None},
        {"items": "not a list"},
        {"items": ["not a dict"]},
    ]
    envelope_prompts: list[str] = []

    def bad_envelope_engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        envelope_prompts.append(user_content)
        if len(envelope_prompts) % 2 == 1:
            return bad_envelope_replies.pop(0)
        return {"items": []}

    # Case 3: Multi-item Pydantic ValidationError collects ALL indexed paths in one retry
    indexed_messages: list[list[dict[str, Any]]] = []

    def indexed_err_engine(
        system_prompt: str,
        user_content: str,
        *,
        messages: list[dict[str, Any]] | None = None,
    ) -> str:
        assert messages is not None
        indexed_messages.append(list(messages))
        if len(indexed_messages) == 1:
            return json.dumps({
                "items": [
                    found_fields({
                        "donor": {"value": "Alice", "quote": None},
                        "date": {"value": "2024-01-01", "quote": None},
                        "amount": {"value": 100.0, "quote": None},
                    }),
                    found_fields({
                        "donor": {"value": "Bob", "quote": None},
                        "date": {"value": "2024-01-02", "quote": None},
                        "amount": {"value": "$250", "quote": None},  # items[1].amount bad float
                    }),
                    found_fields({
                        "date": {"value": "2024-01-03", "quote": None},
                        "amount": {"value": -5.0, "quote": None},  # items[2].donor missing & items[2].amount <= 0
                    }),
                ]
            })
        return json.dumps({
            "items": [
                found_fields({
                    "donor": {"value": "Alice", "quote": None},
                    "date": {"value": "2024-01-01", "quote": None},
                    "amount": {"value": 100.0, "quote": None},
                }),
                found_fields({
                    "donor": {"value": "Bob", "quote": None},
                    "date": {"value": "2024-01-02", "quote": None},
                    "amount": {"value": 250.0, "quote": None},
                }),
                found_fields({
                    "donor": {"value": "Carol", "quote": None},
                    "date": {"value": "2024-01-03", "quote": None},
                    "amount": {"value": 50.0, "quote": None},
                }),
            ]
        })

    # Case 4: Exhausted retry on missing items raises invalid_result
    def always_null_items(system_prompt: str, user_content: str) -> dict[str, Any]:
        return {"items": None}

    # Case 5: Valid items with unmatched quotes do NOT retry
    unmatched_calls = 0

    def unmatched_quote_engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        nonlocal unmatched_calls
        unmatched_calls += 1
        return {
            "items": [
                found_fields({
                    "donor": {"value": "Alice", "quote": "nonexistent quote"},
                    "date": {"value": "2024-01-01", "quote": "also missing"},
                    "amount": {"value": 100.0, "quote": "missing"},
                })
            ]
        }

    laceleaf_tools.register_extractor("test_m_malformed", malformed_engine, version="1")
    laceleaf_tools.register_extractor("test_m_bad_env", bad_envelope_engine, version="1")
    laceleaf_tools.register_extractor("test_m_indexed", indexed_err_engine, version="1")
    laceleaf_tools.register_extractor("test_m_null_items", always_null_items, version="1")
    laceleaf_tools.register_extractor("test_m_unmatched", unmatched_quote_engine, version="1")
    try:
        b["pages"].run(
            laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_m_malformed", retries=1),
            into="m_malformed",
            strict=True,
        )
        assert len(malformed_seen) == 2
        assert b.sql("SELECT donor, amount FROM m_malformed").fetchall() == [("Alice", 100.0)]

        for idx in range(4):
            res = b["pages"].run(
                laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_m_bad_env", retries=1),
                into=f"m_bad_env_{idx}",
                strict=True,
            )
            assert res.summary.nothing_found == 1
        assert len(envelope_prompts) == 8

        b["pages"].run(
            laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_m_indexed", retries=1),
            into="m_indexed",
            strict=True,
        )
        assert len(indexed_messages) == 2
        feedback = indexed_messages[1][3]["content"]
        assert "items[1].found[2].value (amount)" in feedback
        assert "items[2].found[1].value (amount)" in feedback
        assert "donor" not in feedback  # a missing required field is null, not a repair
        assert b.sql("SELECT donor, amount FROM m_indexed").fetchall() == [
            ("Alice", 100.0),
            ("Bob", 250.0),
            ("Carol", 50.0),
        ]

        with pytest.raises(laceleaf.LaceleafError) as exc_fail:
            b["pages"].run(
                laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_m_null_items", retries=1),
                into="m_null_fail",
                strict=True,
            )
        assert exc_fail.value.code == "invalid_result"

        b["pages"].run(
            laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_m_unmatched", retries=2),
            into="m_unmatched",
            strict=True,
        )
        assert unmatched_calls == 1
    finally:
        for name in ("test_m_malformed", "test_m_bad_env", "test_m_indexed", "test_m_null_items", "test_m_unmatched"):
            laceleaf_tools.unregister_extractor(name)


def test_litellm_multi_tokens_max_tokens_and_fail_fast_terminal_outcomes(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table("pages", [{"id": 1, "body": "Alice 2024-01-01 $100"}], key="id")

    # 1. max_tokens forwarded + token usage summed across re-ask attempts
    seen_kwargs: list[dict[str, Any]] = []
    replies = [
        _completion(
            flat_reply({
                "items": [
                    {
                        "donor": {"value": "Alice", "quote": "Alice"},
                        "date": {"value": "2024-01-01", "quote": "2024-01-01"},
                        "amount": {"value": "$100", "quote": "$100"},
                    }
                ]
            }),
            tokens_in=120,
            tokens_out=30,
        ),
        _completion(
            flat_reply({
                "items": [
                    {
                        "donor": {"value": "Alice", "quote": "Alice"},
                        "date": {"value": "2024-01-01", "quote": "2024-01-01"},
                        "amount": {"value": 100.0, "quote": "$100"},
                    }
                ]
            }),
            tokens_in=180,
            tokens_out=40,
        ),
    ]

    def fake_completion(**kwargs: Any) -> Any:
        seen_kwargs.append(kwargs)
        return replies.pop(0)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_completion))
    summary = b["pages"].run(
        laceleaf_tools.extract(
            schema=Donation,
            multi=True,
            source="body",
            model="openai/gpt-4.1-mini",
            retries=1,
            max_tokens=4096,
        ),
        into="litellm_multi",
        strict=True,
    ).summary

    assert len(seen_kwargs) == 2
    assert seen_kwargs[0]["max_tokens"] == 4096
    assert seen_kwargs[1]["max_tokens"] == 4096
    assert summary.usage == {"openai/gpt-4.1-mini": {"tokens_in": 300, "tokens_out": 70}}
    assert b.sql("SELECT tokens_in, tokens_out FROM litellm_multi_status").fetchone() == (300, 70)

    # Check response_format wrapper shape
    rf_schema = seen_kwargs[0]["response_format"]["json_schema"]["schema"]
    assert rf_schema["type"] == "object"
    assert rf_schema["required"] == ["items"]
    assert rf_schema["additionalProperties"] is False
    assert rf_schema["properties"]["items"]["type"] == "array"
    item_schema = rf_schema["properties"]["items"]["items"]
    assert set(item_schema["properties"]) == {"found"}
    assert item_schema["properties"]["found"]["items"]["properties"]["field"]["enum"] == ["donor", "date", "amount"]

    # 2. max_tokens omitted when None
    none_kwargs: list[dict[str, Any]] = []

    def fake_no_mt(**kwargs: Any) -> Any:
        none_kwargs.append(kwargs)
        return _completion('{"items": []}', tokens_in=50, tokens_out=5)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_no_mt))
    b["pages"].run(
        laceleaf_tools.extract(schema=Donation, multi=True, source="body", model="openai/gpt-4.1-mini"),
        into="litellm_no_mt",
        strict=True,
    )
    assert "max_tokens" not in none_kwargs[0]

    # 3. Terminal provider outcomes fail fast in 1 call AND still record usage
    terminal_cases = [
        ("length", _completion('{"items": [{"donor":', finish_reason="length", tokens_in=90, tokens_out=512)),
        ("content_filter", _completion("", finish_reason="content_filter", tokens_in=90, tokens_out=0)),
        ("refusal", _completion(None, finish_reason="stop", refusal="cannot comply", tokens_in=90, tokens_out=12)),
    ]
    for tag, resp_obj in terminal_cases:
        term_calls: list[dict[str, Any]] = []

        def _make_term(resp: Any, log: list[dict[str, Any]]) -> Any:
            def _fn(**kwargs: Any) -> Any:
                log.append(kwargs)
                return resp

            return _fn

        monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=_make_term(resp_obj, term_calls)))
        res = b["pages"].run(
            laceleaf_tools.extract(
                schema=Donation,
                multi=True,
                source="body",
                model="openai/gpt-4.1-mini",
                retries=2,
                max_tokens=512,
            ),
            into=f"litellm_term_{tag}",
        )
        assert res.summary.failed == 1
        assert len(term_calls) == 1
        assert res.summary.usage["openai/gpt-4.1-mini"]["tokens_in"] == 90


def test_switching_multi_false_to_true_triggers_settings_changed_rerun(b: laceleaf.Bucket) -> None:
    b.add_table("pages", [{"id": 1, "body": "Alice 2024-01-01 $100"}], key="id")

    def engine(system_prompt: str, user_content: str, *, multi: bool = False) -> dict[str, Any]:
        item = found_fields({
            "donor": {"value": "Alice", "quote": "Alice"},
            "date": {"value": "2024-01-01", "quote": "2024-01-01"},
            "amount": {"value": 100.0, "quote": "$100"},
        })
        return {"items": [item]} if multi else item

    laceleaf_tools.register_extractor("test_switch_multi", engine, version="1")
    try:
        single_tool = laceleaf_tools.extract(schema=Donation, multi=False, source="body", engine="test_switch_multi")
        multi_tool = laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_switch_multi")

        b["pages"].run(single_tool, into="donations_switch", strict=True)
        plan = b["pages"].plan(multi_tool, into="donations_switch")
        assert plan.to_run == 1
        assert plan.rerun == {"settings changed": 1}

        b["pages"].run(multi_tool, into="donations_switch", strict=True)
        assert b.sql("SELECT donor, amount FROM donations_switch").fetchall() == [("Alice", 100.0)]
    finally:
        laceleaf_tools.unregister_extractor("test_switch_multi")


def test_custom_extractor_legacy_and_multi_aware_compatibility_and_enum_defs(b: laceleaf.Bucket) -> None:
    b.add_table("pages", [{"id": 1, "body": "Motion to dismiss: granted."}], key="id")

    legacy_prompts: list[str] = []

    def legacy_engine(system_prompt: str, user_content: str) -> dict[str, Any]:
        legacy_prompts.append(system_prompt)
        return {
            "items": [
                found_fields({
                    "motion": {"value": "Motion to dismiss", "quote": "Motion to dismiss"},
                    "ruling": {"value": "granted", "quote": "granted"},
                })
            ]
        }

    aware_calls: list[dict[str, Any]] = []

    def multi_aware_engine(
        system_prompt: str,
        user_content: str,
        *,
        multi: bool = False,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        aware_calls.append({
            "system_prompt": system_prompt,
            "multi": multi,
            "max_tokens": max_tokens,
            "response_format": response_format,
        })
        item = found_fields({
            "motion": {"value": "Motion to dismiss", "quote": "Motion to dismiss"},
            "ruling": {"value": "granted", "quote": "granted"},
        })
        return {"items": [item]} if multi else item

    laceleaf_tools.register_extractor("test_legacy_multi", legacy_engine, version="1")
    laceleaf_tools.register_extractor("test_aware_multi", multi_aware_engine, version="1")
    try:
        # Legacy engine does not receive multi/max_tokens kwargs
        b["pages"].run(
            laceleaf_tools.extract(
                schema=EnumDocketEntry,
                multi=True,
                max_tokens=1024,
                source="body",
                engine="test_legacy_multi",
            ),
            into="legacy_out",
            strict=True,
        )
        assert b.sql("SELECT motion, ruling FROM legacy_out").fetchall() == [("Motion to dismiss", "granted")]
        assert '{"items": []}' in legacy_prompts[0]

        # Multi-aware engine receives multi, max_tokens, and root-level $defs in response_format
        b["pages"].run(
            laceleaf_tools.extract(
                schema=EnumDocketEntry,
                multi=True,
                max_tokens=2048,
                source="body",
                engine="test_aware_multi",
            ),
            into="aware_multi_out",
            strict=True,
        )
        assert aware_calls[0]["multi"] is True
        assert aware_calls[0]["max_tokens"] == 2048
        rf = aware_calls[0]["response_format"]["json_schema"]["schema"]
        assert "$defs" not in json.dumps(rf)  # values travel as strings; the prompt carries the value schema
        assert "RulingKind" in aware_calls[0]["system_prompt"]

        # Single-row mode leaves response_format unchanged (no items wrapper)
        b["pages"].run(
            laceleaf_tools.extract(
                schema=EnumDocketEntry,
                multi=False,
                source="body",
                engine="test_aware_multi",
            ),
            into="aware_single_out",
            strict=True,
        )
        for call in aware_calls:
            assert "adjacent words verbatim in reading order on the same line" in call["system_prompt"]
        assert aware_calls[1]["multi"] is False
        assert aware_calls[1]["max_tokens"] is None
        single_rf = aware_calls[1]["response_format"]["json_schema"]["schema"]
        assert set(single_rf["properties"]) == {"found"}
        assert single_rf["properties"]["found"]["items"]["properties"]["field"]["enum"] == ["motion", "ruling"]
        assert "items" not in single_rf["properties"]
    finally:
        laceleaf_tools.unregister_extractor("test_legacy_multi")
        laceleaf_tools.unregister_extractor("test_aware_multi")


def test_forwarding_wrapper_omits_default_multi_and_preserves_explicit_and_multi_true(b: laceleaf.Bucket) -> None:
    """Codex #5306 regression: generic **options forwarding adapters keep unchanged default kwargs."""
    b.add_table("pages", [{"id": 1, "body": "Alice 2024-01-05 $5.00"}], key="id")

    seen_backend_kwargs: list[dict[str, Any]] = []

    def strict_single_backend(
        system_prompt: str,
        user_content: str,
        *,
        schema: type[BaseModel],
        input_mode: str,
        response_format: dict[str, Any],
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        seen_backend_kwargs.append({
            "schema": schema,
            "input_mode": input_mode,
            "response_format": response_format,
            "messages": messages,
        })
        return found_fields({
            "donor": {"value": "Alice", "quote": "Alice"},
            "date": {"value": "2024-01-05", "quote": "2024-01-05"},
            "amount": {"value": 5.0, "quote": "$5.00"},
        })

    seen_wrapper_keys: list[set[str]] = []

    def forwarding_wrapper(system_prompt: str, user_content: str, **options: Any) -> dict[str, Any]:
        seen_wrapper_keys.append(set(options))
        return strict_single_backend(system_prompt, user_content, **options)

    sentinel = object()
    explicit_multi_values: list[Any] = []

    def explicit_multi_engine(system_prompt: str, user_content: str, *, multi: Any = sentinel) -> dict[str, Any]:
        explicit_multi_values.append(multi)
        item = found_fields({
            "donor": {"value": "Alice", "quote": "Alice"},
            "date": {"value": "2024-01-05", "quote": "2024-01-05"},
            "amount": {"value": 5.0, "quote": "$5.00"},
        })
        return {"items": [item]} if multi else item

    multi_forwarded: list[dict[str, Any]] = []

    def multi_forwarding_backend(
        system_prompt: str,
        user_content: str,
        *,
        schema: type[BaseModel],
        input_mode: str,
        response_format: dict[str, Any],
        messages: list[dict[str, Any]],
        multi: bool = False,
    ) -> dict[str, Any]:
        multi_forwarded.append({"multi": multi})
        item = found_fields({
            "donor": {"value": "Alice", "quote": "Alice"},
            "date": {"value": "2024-01-05", "quote": "2024-01-05"},
            "amount": {"value": 5.0, "quote": "$5.00"},
        })
        return {"items": [item]} if multi else item

    def multi_forwarding_wrapper(system_prompt: str, user_content: str, **options: Any) -> dict[str, Any]:
        return multi_forwarding_backend(system_prompt, user_content, **options)

    laceleaf_tools.register_extractor("test_fwd_single", forwarding_wrapper, version="1")
    laceleaf_tools.register_extractor("test_explicit_multi", explicit_multi_engine, version="1")
    laceleaf_tools.register_extractor("test_fwd_multi", multi_forwarding_wrapper, version="1")
    try:
        # 1. Default extract() call omits multi and max_tokens for **options forwarding adapter
        b["pages"].run(
            laceleaf_tools.extract(schema=Donation, source="body", engine="test_fwd_single"),
            into="fwd_single_out",
            strict=True,
        )
        assert b.sql("SELECT donor, amount FROM fwd_single_out").fetchall() == [("Alice", 5.0)]
        assert len(seen_backend_kwargs) == 1
        assert "multi" not in seen_wrapper_keys[0]
        assert "max_tokens" not in seen_wrapper_keys[0]

        # 2. Engine explicitly declaring multi receives multi=False on default and multi=True on multi
        b["pages"].run(
            laceleaf_tools.extract(schema=Donation, source="body", engine="test_explicit_multi"),
            into="explicit_single_out",
            strict=True,
        )
        b["pages"].run(
            laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_explicit_multi"),
            into="explicit_multi_out",
            strict=True,
        )
        assert explicit_multi_values == [False, True]

        # 3. Forwarding adapter **options calling a multi-aware backend receives multi=True when multi=True
        b["pages"].run(
            laceleaf_tools.extract(schema=Donation, multi=True, source="body", engine="test_fwd_multi"),
            into="fwd_multi_out",
            strict=True,
        )
        assert multi_forwarded == [{"multi": True}]
        assert b.sql("SELECT donor, amount FROM fwd_multi_out").fetchall() == [("Alice", 5.0)]
    finally:
        laceleaf_tools.unregister_extractor("test_fwd_single")
        laceleaf_tools.unregister_extractor("test_explicit_multi")
        laceleaf_tools.unregister_extractor("test_fwd_multi")
