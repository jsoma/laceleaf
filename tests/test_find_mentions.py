"""Comprehensive offline tests for `laceleaf_tools.find_mentions` built on `laceleaf_tools.extraction._evidence`."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pytest
from conftest import make_pdf, make_wav
from PIL import Image
from test_pdfium_text import unicode_pdf

import laceleaf
import laceleaf_tools
from laceleaf.pdfs.ops import pdf_page_text
from laceleaf.schema import LINES_COLUMN_TYPE


def _walk_schema_objects(node: Any) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("type") == "object":
            objs.append(node)
        for v in node.values():
            objs.extend(_walk_schema_objects(v))
    elif isinstance(node, list):
        for item in node:
            objs.extend(_walk_schema_objects(item))
    return objs


def _has_union(node: Any) -> bool:
    if isinstance(node, dict):
        if "anyOf" in node or "oneOf" in node or isinstance(node.get("type"), list):
            return True
        return any(_has_union(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_union(item) for item in node)
    return False


def _completion(content: str, tokens_in: int = 120, tokens_out: int = 40, *, cost: float | None = None) -> Any:
    msg = types.SimpleNamespace(content=content, refusal=None)
    choice = types.SimpleNamespace(message=msg, finish_reason="stop")
    usage_kw: dict[str, Any] = {
        "prompt_tokens": tokens_in,
        "completion_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out,
    }
    if cost is not None:
        usage_kw["cost"] = cost
    return types.SimpleNamespace(choices=[choice], usage=types.SimpleNamespace(**usage_kw))


def _multiline_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a real multi-page PDF with properly wrapped lines inside a 612x792 MediaBox."""
    streams: list[bytes] = []
    for lines in pages:
        ops = ["BT /F1 11 Tf 14 TL 54 740 Td"]
        for i, line in enumerate(lines):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.extend((["T*"] if i else []) + [f"({escaped}) Tj"])
        ops.append("ET")
        streams.append(" ".join(ops).encode("latin-1"))

    page_ids: list[int] = []
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for stream in streams:
        page_id = len(objs) + 1
        stream_id = page_id + 1
        page_ids.append(page_id)
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {stream_id} 0 R "
            f"/Resources << /Font << /F1 3 0 R >> >> >>".encode("ascii")
        )
        objs.append(b"<< /Length %d >> stream\n" % len(stream) + stream + b"\nendstream")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objs[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    out, offsets = bytearray(b"%PDF-1.7\n"), []
    for idx, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj " % idx + body + b" endobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(bytes(out))
    return path


@pytest.fixture
def engines() -> Any:
    names: list[str] = []
    yield names
    for name in names:
        laceleaf_tools.unregister_extractor(name)


@pytest.fixture
def ocr_engines_used() -> Any:
    names: list[str] = []
    yield names
    for name in names:
        laceleaf_tools.unregister_ocr_engine(name)


def test_disambiguates_repeated_phrase_with_different_referents_and_indirect_page2(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    pdf_path = _multiline_pdf(
        tmp_path / "briefing.pdf",
        [
            [
                "Briefing memo: The NYPD requested overtime funding for precinct staffing.",
                "Separately, the Fire Department requested funds for new ladder trucks.",
            ],
            [
                "The Fire Chief argued that the department needs three new ladder trucks.",
                "Later, the council reviewed the budget approved for the department to hire 200 officers.",
            ],
        ],
    )
    b.add_files("docs", [pdf_path])

    eng = "fm_disambig"
    engines.append(eng)

    def respond(system: str, _user: Any) -> dict[str, Any]:
        assert "Target: NYPD" in system
        assert "referring phrases" in system
        return {
            "found": [
                {
                    "reasoning": "Direct reference to NYPD by name.",
                    "quote": "NYPD",
                    "before_context": "Briefing memo: The",
                    "after_context": "requested overtime funding",
                    "page": 1,
                    "bbox": [],
                    "confidence": 0.99,
                },
                {
                    "reasoning": "Indirect coreference to NYPD staffing request introduced on page 1.",
                    "quote": "the department",
                    "before_context": "budget approved for",
                    "after_context": "to hire 200 officers",
                    "page": 2,
                    "bbox": [],
                    "confidence": 0.91,
                },
            ]
        }

    laceleaf_tools.register_extractor(eng, respond, version="1")
    tool = laceleaf_tools.find_mentions("NYPD", engine=eng, input_mode="pdf", reasoning=True, confidence=True)
    preview = b["docs"].run(tool)
    saved = b["docs"].run(tool, into="nypd_mentions", strict=True)

    assert len(preview.rows) == 2
    rows = saved.rows()
    assert len(rows) == 2

    # Row 0: page 1 direct mention
    assert rows[0]["confidence"] == pytest.approx(0.99)
    assert "Direct reference" in rows[0]["reasoning"]
    (c1,) = rows[0]["cite"]
    assert c1.page == 1 and c1.quote == "NYPD"
    assert c1.meta["grounding"] == "text_match" and c1.meta["model_page"] == 1
    assert c1.meta["confidence"] == pytest.approx(0.99)
    assert c1.meta["reasoning"] == "Direct reference to NYPD by name."
    assert len(c1.highlights()) >= 1

    # Row 1: page 2 indirect mention -> MUST cite ONLY the second "the department" (NYPD), NOT Fire Dept!
    assert rows[1]["confidence"] == pytest.approx(0.91)
    assert "Indirect coreference" in rows[1]["reasoning"]
    (c2,) = rows[1]["cite"]
    assert c2.page == 2 and c2.quote == "the department"
    assert c2.meta["grounding"] == "text_match" and c2.meta["model_page"] == 2
    assert isinstance(c2.location, laceleaf.TextSpan)
    embedded_p2 = pdf_page_text(pdf_path, 2)
    first_idx = embedded_p2.index("the department")
    second_idx = embedded_p2.index("the department", first_idx + 1)
    assert (c2.location.start, c2.location.end) == (second_idx, second_idx + len("the department"))
    assert len(c2.highlights()) >= 1


def test_instruction_narrowing_passed_in_prompt_and_filters_output(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    pdf_path = make_pdf(
        tmp_path / "memo.pdf",
        ["NYPD opened an inquiry.", "Later the department closed the inquiry."],
    )
    b.add_files("docs", [pdf_path])
    seen_systems: list[str] = []

    def respond(system: str, _user: Any) -> dict[str, Any]:
        seen_systems.append(system)
        if "only explicit mentions of NYPD by name" in system:
            return {
                "found": [
                    {
                        "quote": "NYPD",
                        "before_context": "",
                        "after_context": "opened an inquiry.",
                        "page": 1,
                    }
                ]
            }
        return {
            "found": [
                {"quote": "NYPD", "before_context": "", "after_context": "opened an inquiry.", "page": 1},
                {"quote": "the department", "before_context": "Later", "after_context": "closed the inquiry.", "page": 2},
            ]
        }

    eng = "fm_instruction"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, respond, version="1")
    b["docs"].run(
        laceleaf_tools.find_mentions("NYPD", instruction="only explicit mentions of NYPD by name", engine=eng),
        into="explicit_only",
        strict=True,
    )
    assert len(seen_systems) == 1
    assert "only explicit mentions of NYPD by name" in seen_systems[0]
    rows = b["explicit_only"].rows()
    assert len(rows) == 1
    assert rows[0]["cite"][0].quote == "NYPD"


def test_typed_columns_soft_per_item_validation_and_fingerprinting(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    txt = tmp_path / "docket.txt"
    txt.write_text(
        "Jeffrey Epstein paid 5000.50 as financier. Mr. Epstein later owed about fifty. "
        "The defendant paid 0.00 with no tags.\n",
        encoding="utf-8",
    )
    b.add_files("docs", [txt])

    cols_spec: dict[str, Any] = {
        "role": str,
        "amount": float | None,
        "kind": Literal["direct", "alias", "referring"],
        "tags": list[str] | None,
        "settled": bool | None,
    }
    bad_reply = {
        "found": [
            {
                "quote": "Jeffrey Epstein",
                "before_context": "",
                "after_context": "paid 5000.50 as financier.",
                "role": "financier",
                "amount": "5000.50",
                "kind": "direct",
                "tags": '["wire", "usd"]',
                "settled": "true",
            },
            {
                "quote": "Mr. Epstein",
                "before_context": "as financier.",
                "after_context": "later owed about fifty.",
                "role": "debtor",
                "amount": "about fifty",  # invalid float!
                "kind": "bogus",          # invalid Literal!
                "tags": "",
                "settled": "",
            },
            {
                "quote": "The defendant",
                "before_context": "about fifty.",
                "after_context": "paid 0.00 with no tags.",
                "role": "defendant",
                "amount": "0.00",
                "kind": "referring",
                "tags": "[]",
                "settled": "false",
            },
        ]
    }
    seen_prompts: list[str] = []

    def respond(_sys: str, user: str) -> dict[str, Any]:
        seen_prompts.append(user)
        return bad_reply

    eng = "fm_typed_cols_soft"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, respond, version="1")

    tool = laceleaf_tools.find_mentions("Jeffrey Epstein", columns=cols_spec, engine=eng, retries=1)
    saved = b["docs"].run(tool, into="mentions_cols", strict=True)
    assert len(seen_prompts) == 2
    assert "found[1].amount" in seen_prompts[1] and "found[1].kind" in seen_prompts[1]

    rows = saved.rows()
    assert len(rows) == 3

    # Row 0: fully valid
    assert (rows[0]["role"], rows[0]["amount"], rows[0]["kind"], rows[0]["tags"], rows[0]["settled"]) == (
        "financier",
        5000.5,
        "direct",
        ["wire", "usd"],
        True,
    )
    assert "value_error" not in (rows[0]["cite"][0].meta or {})

    # Row 1: bad amount & kind become None + value_error, while sibling column role="debtor" survives!
    assert (rows[1]["role"], rows[1]["amount"], rows[1]["kind"], rows[1]["tags"], rows[1]["settled"]) == (
        "debtor",
        None,
        None,
        None,
        None,
    )
    c_bad = rows[1]["cite"][0]
    assert c_bad.quote == "Mr. Epstein"
    assert "amount" in c_bad.meta["value_error"] and "kind" in c_bad.meta["value_error"]
    assert c_bad.meta["attempted_quote"] == "Mr. Epstein"

    # Row 2: falsy valid values (0.0, [], False) survive intact!
    assert (rows[2]["role"], rows[2]["amount"], rows[2]["kind"], rows[2]["tags"], rows[2]["settled"]) == (
        "defendant",
        0.0,
        "referring",
        [],
        False,
    )
    assert "value_error" not in (rows[2]["cite"][0].meta or {})

    # Fingerprinting: same columns -> 0 to run; changed Literal -> rerun (settings changed)
    assert b["docs"].plan(tool, into="mentions_cols").to_run == 0
    changed_tool = laceleaf_tools.find_mentions(
        "Jeffrey Epstein",
        columns={**cols_spec, "kind": Literal["direct", "indirect"]},
        engine=eng,
        retries=1,
    )
    assert b["docs"].plan(changed_tool, into="mentions_cols").to_run == 1


def test_short_repair_preserves_valid_sibling_mentions(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    txt = tmp_path / "note.txt"
    txt.write_text("Ann paid 10. Bee paid twenty.\n", encoding="utf-8")
    b.add_files("docs", [txt])

    replies = [
        {
            "found": [
                {"quote": "Ann", "before_context": "", "after_context": "paid 10.", "amount": "10"},
                {"quote": "Bee", "before_context": "paid 10.", "after_context": "paid twenty.", "amount": "twenty"},
            ]
        },
        # Short repair drops Ann and only sends fixed Bee -> must NOT drop Ann!
        {
            "found": [
                {"quote": "Bee", "before_context": "paid 10.", "after_context": "paid twenty.", "amount": "20"},
            ]
        },
    ]
    eng = "fm_short_repair"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, lambda _s, _u: replies.pop(0), version="1")
    b["docs"].run(
        laceleaf_tools.find_mentions("payer", columns={"amount": int | None}, engine=eng, retries=1),
        into="out",
        strict=True,
    )
    rows = b["out"].rows()
    assert len(rows) == 2
    assert [(r["cite"][0].quote, r["amount"]) for r in rows] == [("Ann", 10), ("Bee", None)]
    assert rows[1]["cite"][0].meta["value_error"]


@pytest.mark.parametrize(
    ("case", "repair_found", "expected"),
    [
        (
            "complete",
            [
                {"quote": "Ann", "before_context": "", "after_context": "and Bee"},
                {"quote": "Bee", "before_context": "Ann and", "after_context": "and Cal"},
            ],
            ["Ann", "Bee"],
        ),
        (
            "short",
            [{"quote": "Bee", "before_context": "Ann and", "after_context": "and Cal"}],
            ["Ann"],
        ),
        (
            "empty_entry",
            [
                {"quote": "Bee", "before_context": "Ann and", "after_context": "and Cal"},
                {"quote": "", "before_context": "", "after_context": ""},
            ],
            ["Ann"],
        ),
        (
            "non_dict_entry",
            [
                {"quote": "Bee", "before_context": "Ann and", "after_context": "and Cal"},
                123,
            ],
            ["Ann"],
        ),
        (
            "extra_entry",
            [
                {"quote": "Ann", "before_context": "", "after_context": "and Bee"},
                {"quote": "Bee", "before_context": "Ann and", "after_context": "and Cal"},
                {"quote": "Cal", "before_context": "Bee and", "after_context": ""},
            ],
            ["Ann"],
        ),
    ],
)
def test_repair_after_empty_quote_entry_uses_raw_wire_count(
    b: laceleaf.Bucket,
    tmp_path: Path,
    engines: list[str],
    case: str,
    repair_found: list[Any],
    expected: list[str],
) -> None:
    txt = tmp_path / "doc.txt"
    txt.write_text("Ann and Bee and Cal", encoding="utf-8")
    b.add_files("docs", [txt])

    replies: list[dict[str, Any]] = [
        {
            "found": [
                {"quote": "Ann", "before_context": "", "after_context": "and Bee"},
                {"quote": "", "before_context": "", "after_context": ""},
            ]
        },
        {"found": repair_found},
    ]
    eng = f"fm_wire_count_{case}"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, lambda _s, _u: replies.pop(0), version="1")
    b["docs"].run(
        laceleaf_tools.find_mentions("people", engine=eng, retries=1),
        into="out",
        strict=True,
    )
    assert not replies
    assert [r["cite"][0].quote for r in b["out"].rows()] == expected


def test_complete_valid_repair_fixes_bad_column_and_keeps_siblings(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    txt = tmp_path / "note.txt"
    txt.write_text("Ann paid ten. Bee paid 20.\n", encoding="utf-8")
    b.add_files("docs", [txt])

    replies = [
        {
            "found": [
                {"quote": "Ann", "before_context": "", "after_context": "paid ten.", "amount": "ten"},
                {"quote": "Bee", "before_context": "paid ten.", "after_context": "paid 20.", "amount": "20"},
            ]
        },
        {
            "found": [
                {"quote": "Ann", "before_context": "", "after_context": "paid ten.", "amount": "10"},
                {"quote": "Bee", "before_context": "paid ten.", "after_context": "paid 20.", "amount": "20"},
            ]
        },
    ]
    eng = "fm_complete_col_repair"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, lambda _s, _u: replies.pop(0), version="1")
    b["docs"].run(
        laceleaf_tools.find_mentions("payer", columns={"amount": int | None}, engine=eng, retries=1),
        into="out",
        strict=True,
    )
    assert not replies
    rows = b["out"].rows()
    assert [(r["cite"][0].quote, r["amount"]) for r in rows] == [("Ann", 10), ("Bee", 20)]
    assert all("value_error" not in (r["cite"][0].meta or {}) for r in rows)


def test_invalid_page_kept_only_as_attempt_under_page_granularity(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    b.add_files("docs", [make_pdf(tmp_path / "a.pdf", ["Ann is here", "Bee is here"])])
    reply = {"found": [{"quote": "Ann", "before_context": "", "after_context": "", "page": 99, "bbox": []}]}
    eng = "fm_invalid_page_granularity"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, lambda _s, _u: reply, version="1")
    b["docs"].run(
        laceleaf_tools.find_mentions("people", engine=eng, granularity="page"),
        into="out",
        strict=True,
    )
    (row,) = b["out"].rows()
    (cite,) = row["cite"]
    assert (row["page"], cite.page, cite.meta["attempted_page"]) == (None, None, 99)


def test_reasoning_confidence_off_by_default_and_wire_schema_strictness(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    txt = tmp_path / "plain.txt"
    txt.write_text("NYPD issued a bulletin.\n", encoding="utf-8")
    pdf = make_pdf(tmp_path / "doc.pdf", ["NYPD issued a bulletin."])
    b.add_files("txts", [txt])
    b.add_files("pdfs", [pdf])

    seen_formats: list[dict[str, Any]] = []
    seen_prompts: list[str] = []

    def respond(system: str, _user: Any, *, response_format: dict[str, Any]) -> dict[str, Any]:
        seen_prompts.append(system)
        seen_formats.append(response_format)
        item_props = response_format["json_schema"]["schema"]["properties"]["found"]["items"]["properties"]
        entry: dict[str, Any] = {"quote": "NYPD", "before_context": "", "after_context": "issued a bulletin."}
        if "role" in item_props:
            entry["role"] = "agency"
        if "page" in item_props:
            entry["page"] = 1
        if "bbox" in item_props:
            entry["bbox"] = []
        if "reasoning" in item_props:
            entry["reasoning"] = "Explicit mention."
        if "confidence" in item_props:
            entry["confidence"] = 0.95
        return {"found": [entry]}

    eng = "fm_schema_check"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, respond, version="1")

    # 1. Default (reasoning=False, confidence=False) on plain text -> pure citation-only
    b["txts"].run(laceleaf_tools.find_mentions("NYPD", engine=eng), into="cite_only_txt", strict=True)
    assert "reasoning" not in b["cite_only_txt"].columns
    assert "confidence" not in b["cite_only_txt"].columns
    (c_off,) = b["cite_only_txt"].citations()
    assert c_off.quote == "NYPD" and not ({"reasoning", "confidence"} & set(c_off.meta or {}))

    # 2. Full PDF with reasoning=True, confidence=True, columns={"role": str}
    b["pdfs"].run(
        laceleaf_tools.find_mentions(
            "NYPD", columns={"role": str}, input_mode="pdf", reasoning=True, confidence=True, engine=eng
        ),
        into="full_pdf",
        strict=True,
    )
    assert {"role", "reasoning", "confidence"} <= set(b["full_pdf"].columns)

    # 3. PDF text mode (page present, bbox omitted, reasoning only)
    b["pdfs"].run(
        laceleaf_tools.find_mentions("NYPD", input_mode="text", reasoning=True, confidence=False, engine=eng),
        into="text_pdf",
        strict=True,
    )
    assert "reasoning" in b["text_pdf"].columns and "confidence" not in b["text_pdf"].columns

    assert len(seen_formats) == 3
    for fmt in seen_formats:
        schema = fmt["json_schema"]["schema"]
        assert not _has_union(schema)
        assert "$defs" not in schema
        objs = _walk_schema_objects(schema)
        assert len(objs) == 2
        for obj in objs:
            assert obj["additionalProperties"] is False
            assert obj["required"] == list(obj["properties"])

    txt_props = seen_formats[0]["json_schema"]["schema"]["properties"]["found"]["items"]["properties"]
    assert list(txt_props) == ["quote", "before_context", "after_context"]

    pdf_props = seen_formats[1]["json_schema"]["schema"]["properties"]["found"]["items"]["properties"]
    assert list(pdf_props) == ["reasoning", "quote", "before_context", "after_context", "role", "page", "bbox", "confidence"]

    pdf_text_props = seen_formats[2]["json_schema"]["schema"]["properties"]["found"]["items"]["properties"]
    assert list(pdf_text_props) == ["reasoning", "quote", "before_context", "after_context", "page"]


def test_per_item_fault_isolation_invalid_confidence_and_bad_page(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    pdf = make_pdf(tmp_path / "three.pdf", ["NYPD first. NYPD second. NYPD third."])
    b.add_files("docs", [pdf])

    # 1. Invalid confidence (-0.1) becomes None without retry; all 3 occurrences survive!
    seen_conf: list[Any] = []

    def respond_conf(_s: str, u: Any) -> dict[str, Any]:
        seen_conf.append(u)
        return {
            "found": [
                {"quote": "NYPD", "before_context": "", "after_context": "first.", "page": 1, "confidence": 0.9},
                {"quote": "NYPD", "before_context": "first.", "after_context": "second.", "page": 1, "confidence": -0.1},
                {"quote": "NYPD", "before_context": "second.", "after_context": "third.", "page": 1, "confidence": 0.8},
            ]
        }

    eng_conf = "fm_bad_conf"
    engines.append(eng_conf)
    laceleaf_tools.register_extractor(eng_conf, respond_conf, version="1")
    b["docs"].run(
        laceleaf_tools.find_mentions("NYPD", engine=eng_conf, confidence=True),
        into="conf_out",
        strict=True,
    )
    assert len(seen_conf) == 1
    rows = b["conf_out"].rows()
    assert len(rows) == 3
    assert [r["confidence"] for r in rows] == [pytest.approx(0.9), None, pytest.approx(0.8)]
    assert [r["cite"][0].meta["confidence"] for r in rows] == [pytest.approx(0.9), None, pytest.approx(0.8)]

    # 2. Bad page on 1 occurrence in a page selection drops only that occurrence; valid siblings survive!
    eng_bad_sel = "fm_bad_sel_page"
    engines.append(eng_bad_sel)
    reply_sel = {
        "found": [
            {"quote": "NYPD", "before_context": "", "after_context": "first.", "page": 1},
            {"quote": "NYPD", "before_context": "first.", "after_context": "second.", "page": 9},
            {"quote": "NYPD", "before_context": "second.", "after_context": "third.", "page": 1},
        ]
    }
    laceleaf_tools.register_extractor(eng_bad_sel, lambda _s, _u: reply_sel, version="1")
    b.pages("docs").per("file").run(
        laceleaf_tools.find_mentions("NYPD", engine=eng_bad_sel, input="selection", retries=1),
        into="sel_survive",
        strict=True,
    )
    sel_rows = b["sel_survive"].rows()
    assert len(sel_rows) == 2
    assert all(len(r["cite"]) == 1 and r["cite"][0].meta["grounding"] == "text_match" for r in sel_rows)


def test_duplicate_and_overlapping_spans_merge_keeping_higher_confidence(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    pdf = make_pdf(
        tmp_path / "cellebrite.pdf",
        ["Contract awarded to Cellebrite USA, Inc. (Israel) and later renewed with Cellebrite USA, Inc. in May."],
    )
    b.add_files("docs", [pdf])

    eng = "fm_dedupe"
    engines.append(eng)
    laceleaf_tools.register_extractor(
        eng,
        lambda _s, _u: {
            "found": [
                # Duplicate overlapping spans at the SAME start offset (first occurrence)
                {
                    "quote": "Cellebrite USA, Inc.",
                    "before_context": "Contract awarded to",
                    "after_context": "(Israel) and later",
                    "page": 1,
                    "confidence": 0.72,
                    "reasoning": "Short name.",
                },
                {
                    "quote": "Cellebrite USA, Inc. (Israel)",
                    "before_context": "Contract awarded to",
                    "after_context": "and later renewed",
                    "page": 1,
                    "confidence": 0.94,
                    "reasoning": "Full legal name.",
                },
                # Distinct second occurrence later on the same page -> MUST remain separate!
                {
                    "quote": "Cellebrite USA, Inc.",
                    "before_context": "later renewed with",
                    "after_context": "in May.",
                    "page": 1,
                    "confidence": 0.88,
                    "reasoning": "Renewal mention.",
                },
            ]
        },
        version="1",
    )

    b["docs"].run(
        laceleaf_tools.find_mentions("Cellebrite", engine=eng, reasoning=True, confidence=True),
        into="dedup_occ",
        strict=True,
    )
    rows = b["dedup_occ"].rows()
    assert len(rows) == 2
    assert rows[0]["confidence"] == pytest.approx(0.94)
    assert rows[0]["cite"][0].quote == "Cellebrite USA, Inc. (Israel)"
    assert rows[1]["confidence"] == pytest.approx(0.88)
    assert rows[1]["cite"][0].quote == "Cellebrite USA, Inc."

    # Page granularity also has exactly 2 non-overlapping citations
    b["docs"].run(
        laceleaf_tools.find_mentions("Cellebrite", granularity="page", engine=eng, confidence=True),
        into="dedup_page",
        strict=True,
    )
    (prow,) = b["dedup_page"].rows()
    assert prow["page"] == 1
    assert len(prow["cite"]) == 2
    assert prow["confidence"] == pytest.approx(0.94)


def test_unlocated_mentions_with_distinct_context_stay_separate_and_duplicates_merge(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    scan = make_pdf(tmp_path / "scan.pdf", ["", ""])
    b.add_files("docs", [scan])

    eng = "fm_unloc_ctx_dedupe"
    engines.append(eng)
    laceleaf_tools.register_extractor(
        eng,
        lambda _s, _u: {
            "found": [
                {
                    "quote": "the defendant",
                    "before_context": "",
                    "after_context": "lied.",
                    "role": "liar",
                    "page": 1,
                    "bbox": [],
                    "confidence": 0.70,
                },
                {
                    "quote": "the defendant",
                    "before_context": "",
                    "after_context": "wept.",
                    "role": "weeper",
                    "page": 1,
                    "bbox": [],
                    "confidence": 0.85,
                },
                # True duplicate of the first mention (same normalized context) -> must merge, keeping higher confidence.
                {
                    "quote": "the defendant",
                    "before_context": "",
                    "after_context": "  LIED. ",
                    "role": "liar",
                    "page": 1,
                    "bbox": [],
                    "confidence": 0.92,
                },
                # Distinct before_context on the same page/quote -> must stay a separate row.
                {
                    "quote": "the defendant",
                    "before_context": "The witness claimed",
                    "after_context": "lied.",
                    "role": "accused",
                    "page": 1,
                    "bbox": [],
                    "confidence": 0.80,
                },
            ]
        },
        version="1",
    )

    b["docs"].run(
        laceleaf_tools.find_mentions(
            "Jeffrey Epstein",
            columns={"role": str},
            input_mode="pdf",
            confidence=True,
            engine=eng,
        ),
        into="unloc_out",
        strict=True,
    )
    rows = b["unloc_out"].rows()
    assert len(rows) == 3
    by_role = {r["role"]: r for r in rows}
    assert set(by_role) == {"liar", "weeper", "accused"}
    assert by_role["liar"]["confidence"] == pytest.approx(0.92)
    assert by_role["weeper"]["confidence"] == pytest.approx(0.85)
    assert by_role["accused"]["confidence"] == pytest.approx(0.80)
    for r in rows:
        (c,) = r["cite"]
        assert c.page == 1
        assert c.meta["grounding"] == "page"
        assert c.meta["attempted_quote"] == "the defendant"


def test_granularities_occurrence_page_column_document_deterministic_order_and_zero_hits(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    doc_hits = make_pdf(
        tmp_path / "hits.pdf",
        [
            "Page 1 mentions NYPD first and NYPD second.",
            "Page 2 has nothing relevant.",
            "Page 3 mentions NYPD again.",
        ],
    )
    doc_empty = make_pdf(tmp_path / "empty.pdf", ["No relevant agency mentioned here."])
    b.add_files("docs", [doc_hits, doc_empty])

    eng = "fm_granularities"
    engines.append(eng)

    def respond(_sys: str, user: Any) -> dict[str, Any]:
        # Intentionally return page 3, then page 1 second mention, then page 1 first mention!
        if "No relevant agency" in str(user):
            return {"found": []}
        return {
            "found": [
                {
                    "reasoning": "Page 3 mention.",
                    "quote": "NYPD",
                    "before_context": "Page 3 mentions",
                    "after_context": "again.",
                    "page": 3,
                    "confidence": 0.80,
                },
                {
                    "reasoning": "Second mention on page 1.",
                    "quote": "NYPD",
                    "before_context": "first and",
                    "after_context": "second.",
                    "page": 1,
                    "confidence": 0.70,
                },
                {
                    "reasoning": "First mention on page 1.",
                    "quote": "NYPD",
                    "before_context": "Page 1 mentions",
                    "after_context": "first and NYPD",
                    "page": 1,
                    "confidence": 0.95,
                },
            ]
        }

    laceleaf_tools.register_extractor(eng, respond, version="1")

    # 1. occurrence: deterministically sorted by (file, page, offset)!
    occ_tool = laceleaf_tools.find_mentions("NYPD", granularity="occurrence", engine=eng, reasoning=True, confidence=True)
    occ_prev = b["docs"].run(occ_tool)
    occ_saved = b["docs"].run(occ_tool, into="m_occ", strict=True)
    assert len(occ_prev.rows) == 3
    orows = occ_saved.rows()
    assert len(orows) == 3
    assert [(r["cite"][0].page, r["cite"][0].location.start) for r in orows] == [
        (1, 16),
        (1, 31),
        (3, 16),
    ]
    assert [r["confidence"] for r in orows] == [pytest.approx(0.95), pytest.approx(0.70), pytest.approx(0.80)]

    # 2. page: emits `page` column on File inputs, SQL-filterable with WHERE page = 3!
    page_tool = laceleaf_tools.find_mentions("NYPD", granularity="page", engine=eng, reasoning=True, confidence=True)
    page_prev = b["docs"].run(page_tool)
    page_saved = b["docs"].run(page_tool, into="m_page", strict=True)
    assert len(page_prev.rows) == 2
    assert "page" in b["m_page"].columns
    assert b.sql("SELECT file, page FROM m_page WHERE page = 3").fetchall() == [("hits.pdf", 3)]
    prows = page_saved.rows()
    assert [r["page"] for r in prows] == [1, 3]
    assert [(c.page, c.location.start) for c in prows[0]["cite"]] == [(1, 16), (1, 31)]
    assert prows[0]["confidence"] == pytest.approx(0.95)
    assert prows[0]["reasoning"] == "First mention on page 1.\nSecond mention on page 1."
    assert [c.page for c in prows[1]["cite"]] == [3]
    assert prows[1]["confidence"] == pytest.approx(0.80)

    # 3. document: 1 row for hits.pdf, 0 rows for empty.pdf
    doc_tool = laceleaf_tools.find_mentions("NYPD", granularity="document", engine=eng, reasoning=True, confidence=True)
    doc_prev = b["docs"].run(doc_tool)
    doc_saved = b["docs"].run(doc_tool, into="m_doc", strict=True)
    assert len(doc_prev.rows) == 1
    drows = doc_saved.rows()
    assert len(drows) == 1
    assert drows[0]["file"] == "hits.pdf"
    assert [(c.page, c.location.start) for c in drows[0]["cite"]] == [(1, 16), (1, 31), (3, 16)]
    assert drows[0]["confidence"] == pytest.approx(0.95)
    states = dict(b.sql("SELECT state, count(*) FROM m_doc_status GROUP BY state").fetchall())
    assert states == {"done": 1, "nothing_found": 1}


def test_two_mentions_on_single_ocr_line_produce_two_separate_citations(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str], ocr_engines_used: list[str]
) -> None:
    scan_pdf = make_pdf(tmp_path / "scan.pdf", [""])
    b.add_files("files", [scan_pdf])

    ocr_eng = "fm_single_ocr_line"
    ocr_engines_used.append(ocr_eng)
    line_text = "NYPD briefed NYPD liaison officers at HQ"

    def ocr_fn(_image: Any) -> list[dict[str, Any]]:
        return [{"text": line_text, "x0": 0.1, "y0": 0.2, "x1": 0.85, "y1": 0.25}]

    ext_eng = "fm_ocr_two_hits"
    engines.append(ext_eng)

    def respond(_sys: str, _user: Any) -> dict[str, Any]:
        return {
            "found": [
                {
                    "quote": "NYPD",
                    "before_context": "",
                    "after_context": "briefed NYPD liaison",
                    "page": 1,
                    "bbox": [],
                    "confidence": 0.98,
                },
                {
                    "quote": "NYPD",
                    "before_context": "NYPD briefed",
                    "after_context": "liaison officers at HQ",
                    "page": 1,
                    "bbox": [],
                    "confidence": 0.95,
                },
            ]
        }

    laceleaf_tools.register_ocr_engine(ocr_eng, ocr_fn, version="1")
    laceleaf_tools.register_extractor(ext_eng, respond, version="1")

    laceleaf_tools.read_pages(b, ocr=ocr_eng)
    b.pages(b["page_text_pending"]).run(laceleaf_tools.ocr_pages(engine=ocr_eng), into="page_text_ocr")

    # 1. Over Row units from page_text_ocr (occurrence + document granularities)
    b["page_text_ocr"].run(
        laceleaf_tools.find_mentions("NYPD", granularity="occurrence", engine=ext_eng, confidence=True),
        into="row_occ",
        strict=True,
    )
    occ_rows = b["row_occ"].rows()
    assert len(occ_rows) == 2
    c_first, c_second = occ_rows[0]["cite"][0], occ_rows[1]["cite"][0]
    assert c_first.ref != c_second.ref
    assert (c_first.location.start, c_first.location.end) == (0, 4)
    assert (c_second.location.start, c_second.location.end) == (13, 17)
    assert c_first.highlights()[0].rect == pytest.approx((0.1, 0.2, 0.85, 0.25))
    assert c_second.highlights()[0].rect == pytest.approx((0.1, 0.2, 0.85, 0.25))

    # 2. Over PDF File with source=b["page_text"] (occurrence + page granularities)
    b["files"].run(
        laceleaf_tools.find_mentions(
            "NYPD", source=b["page_text"], granularity="occurrence", engine=ext_eng, confidence=True
        ),
        into="pdf_ocr_occ",
        strict=True,
    )
    pc1, pc2 = (r["cite"][0] for r in b["pdf_ocr_occ"].rows())
    assert pc1.ref != pc2.ref
    assert (pc1.meta["grounding"], pc1.meta["ocr_span"]) == ("ocr_match", [0, 4])
    assert (pc2.meta["grounding"], pc2.meta["ocr_span"]) == ("ocr_match", [13, 17])
    assert pc1.highlights()[0].rect == pytest.approx((0.1, 0.2, 0.85, 0.25))
    assert pc2.highlights()[0].rect == pytest.approx((0.1, 0.2, 0.85, 0.25))

    b["files"].run(
        laceleaf_tools.find_mentions("NYPD", source=b["page_text"], granularity="page", engine=ext_eng, confidence=True),
        into="pdf_ocr_page",
        strict=True,
    )
    (pdf_page_row,) = b["pdf_ocr_page"].rows()
    assert pdf_page_row["page"] == 1
    assert len(pdf_page_row["cite"]) == 2
    assert pdf_page_row["cite"][0].ref != pdf_page_row["cite"][1].ref


def test_ligatures_and_line_break_hyphenation_ground_exact_offsets_and_highlights(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str], ocr_engines_used: list[str]
) -> None:
    pdf_path = unicode_pdf(tmp_path / "ligature.pdf", ["The \ufb01nancial audit showed NYPD overtime costs."])
    b.add_files("docs", [pdf_path])

    txt_path = tmp_path / "hyphen.txt"
    txt_body = (
        "Fire officials briefed the department on gear.\n"
        "The \ufb01nancial audit of the depart-\nment showed NYPD overtime costs.\n"
    )
    txt_path.write_text(txt_body, encoding="utf-8")
    b.add_files("txts", [txt_path])

    scan_pdf = make_pdf(tmp_path / "scan_hyph.pdf", [""])
    b.add_files("scans", [scan_pdf])
    ocr_eng = "fm_hyph_ocr"
    ocr_engines_used.append(ocr_eng)

    def ocr_fn(_image: Any) -> list[dict[str, Any]]:
        return [
            {"text": "Fire briefed the department.", "x0": 0.1, "y0": 0.1, "x1": 0.7, "y1": 0.15},
            {"text": "The \ufb01nancial audit of the depart-", "x0": 0.1, "y0": 0.2, "x1": 0.6, "y1": 0.25},
            {"text": "ment showed NYPD costs.", "x0": 0.1, "y0": 0.26, "x1": 0.65, "y1": 0.31},
        ]

    eng_pdf = "fm_ligature_pdf"
    eng_hyph = "fm_ligature_hyphen"
    engines.extend([eng_pdf, eng_hyph])

    laceleaf_tools.register_ocr_engine(ocr_eng, ocr_fn, version="1")
    laceleaf_tools.register_extractor(
        eng_pdf,
        lambda _s, _u: {
            "found": [
                {"quote": "financial audit", "before_context": "The", "after_context": "showed NYPD overtime", "page": 1}
            ]
        },
        version="1",
    )
    laceleaf_tools.register_extractor(
        eng_hyph,
        lambda _s, _u: {
            "found": [
                {"quote": "financial audit", "before_context": "The", "after_context": "of the department", "page": 1},
                {"quote": "the department", "before_context": "financial audit of", "after_context": "showed NYPD", "page": 1},
            ]
        },
        version="1",
    )

    b["docs"].run(laceleaf_tools.find_mentions("NYPD", engine=eng_pdf), into="pdf_lig", strict=True)
    (c_lig,) = b["pdf_lig"].citations()
    assert isinstance(c_lig.location, laceleaf.TextSpan)
    embedded = pdf_page_text(pdf_path, 1)
    assert embedded[c_lig.location.start : c_lig.location.end] == c_lig.quote
    assert len(c_lig.highlights()) >= 1

    b["txts"].run(laceleaf_tools.find_mentions("NYPD", engine=eng_hyph), into="txt_hyph", strict=True)
    c_txt_lig, c_txt_hyph = b["txt_hyph"].citations()
    assert c_txt_lig.quote == "\ufb01nancial audit"
    assert c_txt_hyph.quote == "the depart-\nment"

    laceleaf_tools.read_pages(b, collection="scans", into="scan_pages", ocr=ocr_eng)
    b.pages(b["scan_pages_pending"]).run(laceleaf_tools.ocr_pages(engine=ocr_eng), into="scan_pages_ocr")
    b["scan_pages_ocr"].run(laceleaf_tools.find_mentions("NYPD", engine=eng_hyph), into="ocr_hyph", strict=True)
    c_ocr_lig, c_ocr_hyph = b["ocr_hyph"].citations()
    assert c_ocr_lig.quote == "\ufb01nancial audit"
    assert [bx.rect for bx in c_ocr_lig.highlights()] == [pytest.approx((0.1, 0.2, 0.6, 0.25))]
    assert c_ocr_hyph.quote == "the depart-\nment"
    assert [bx.rect for bx in c_ocr_hyph.highlights()] == [
        pytest.approx((0.1, 0.2, 0.6, 0.25)),
        pytest.approx((0.1, 0.26, 0.65, 0.31)),
    ]


def test_valid_model_bbox_not_overridden_by_identical_text_elsewhere_on_page(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    pdf = _multiline_pdf(
        tmp_path / "region_priority.pdf",
        [
            ["Header: the department published a summary table at top of page."],
            ["Page 2 header: the department published another chart at top of page."],
        ],
    )
    b.add_files("docs", [pdf])
    bottom_box = [0.15, 0.72, 0.55, 0.80]

    eng_doc = "fm_bbox_over_text"
    engines.append(eng_doc)
    laceleaf_tools.register_extractor(
        eng_doc,
        lambda _s, _u: {
            "found": [
                {"quote": "the department", "before_context": "", "after_context": "", "page": 1, "bbox": bottom_box}
            ]
        },
        version="1",
    )

    b["docs"].run(laceleaf_tools.find_mentions("NYPD", input_mode="pdf", engine=eng_doc), into="bbox_doc", strict=True)
    (c_doc,) = b["bbox_doc"].citations()
    assert isinstance(c_doc.location, laceleaf.Box)
    assert c_doc.meta == {"model_page": 1, "grounding": "model_bbox"}
    assert c_doc.highlights()[0].rect == pytest.approx(tuple(bottom_box))

    b.pages("docs").filter("page = 2").run(
        laceleaf_tools.find_mentions("NYPD", input="selection", input_mode="pdf", engine=eng_doc),
        into="bbox_sel",
        strict=True,
    )
    (c_sel,) = b["bbox_sel"].citations()
    assert isinstance(c_sel.location, laceleaf.Box) and c_sel.page == 2
    assert c_sel.meta == {"model_page": 2, "attachment_page": 1, "grounding": "model_bbox"}
    assert c_sel.highlights()[0].rect == pytest.approx(tuple(bottom_box))


def test_grouped_rows_mixed_pages_and_no_cite_none(b: laceleaf.Bucket, engines: list[str]) -> None:
    # 1. Two rows sharing file="a", page=1 with unlocated quote -> cites page-1 rows (never cite=None!)
    b.add_table(
        "same_page_rows",
        [
            {"id": 1, "file": "a", "page": 1, "text": "Alpha"},
            {"id": 2, "file": "a", "page": 1, "text": "Bravo"},
        ],
        key="id",
    )
    eng_unloc = "fm_grp_unloc"
    engines.append(eng_unloc)
    laceleaf_tools.register_extractor(
        eng_unloc,
        lambda _s, _u: {"found": [{"quote": "Charlie", "before_context": "", "after_context": "", "page": 1}]},
        version="1",
    )
    tool_unloc = laceleaf_tools.find_mentions("Charlie", input="selection", source="text", engine=eng_unloc)
    prev = b["same_page_rows"].per("file").run(tool_unloc)
    saved = b["same_page_rows"].per("file").run(tool_unloc, into="hits_same_page", strict=True)
    assert len(prev.rows) == 1 and len(prev.rows[0]["cite"]) == 2
    assert len(saved.rows()) == 1 and len(saved.citations()) == 2
    assert all(
        c.meta == {"grounding": "page", "attempted_quote": "Charlie"} for c in saved.citations()
    )

    # 2. Pageless grouped rows: located quote disambiguates to exact row; unlocated quote never saves cite=None!
    b.add_table(
        "pageless_rows",
        [
            {"id": 1, "g": "x", "text": "One NYPD"},
            {"id": 2, "g": "x", "text": "Two NYPD"},
        ],
        key="id",
    )
    eng_pageless = "fm_grp_pageless"
    engines.append(eng_pageless)
    laceleaf_tools.register_extractor(
        eng_pageless,
        lambda _s, _u: {
            "found": [
                {"quote": "NYPD", "before_context": "Two", "after_context": ""},
                {"quote": "Commissioner", "before_context": "", "after_context": ""},
            ]
        },
        version="1",
    )
    b["pageless_rows"].per("g").run(
        laceleaf_tools.find_mentions("NYPD", input="selection", source="text", engine=eng_pageless),
        into="hits_pageless",
        strict=True,
    )
    prows = b["hits_pageless"].rows()
    assert len(prows) == 1  # unlocated Commissioner dropped cleanly, never saved with cite=None!
    (pc,) = prows[0]["cite"]
    assert pc.unit_ref.endswith("2.0") and pc.quote == "NYPD" and pc.meta["grounding"] == "text_match"

    # 3. Mixed int and None pages: page=7 triggers repair (zero cross-page search!), page=0 matches only pageless row!
    b.add_table(
        "mixed_pages",
        [
            {"id": 1, "file": "a.pdf", "page": 1, "text": "One NYPD"},
            {"id": 2, "file": "a.pdf", "page": None, "text": "Two NYPD"},
        ],
        key="id",
    )
    seen_mixed: list[str] = []
    mixed_replies = [
        {"found": [{"quote": "Two NYPD", "before_context": "", "after_context": "", "page": 7}]},
        {"found": [{"quote": "Two NYPD", "before_context": "", "after_context": "", "page": 0}]},
    ]
    eng_mixed = "fm_mixed_pages"
    engines.append(eng_mixed)
    laceleaf_tools.register_extractor(
        eng_mixed,
        lambda _s, u: (seen_mixed.append(u), mixed_replies.pop(0))[1],
        version="1",
    )
    b["mixed_pages"].per("file").run(
        laceleaf_tools.find_mentions("NYPD", input="selection", source="text", engine=eng_mixed, retries=1),
        into="hits_mixed",
        strict=True,
    )
    assert len(seen_mixed) == 2 and "found[0].page" in seen_mixed[1]
    (mc,) = b["hits_mixed"].citations()
    assert mc.unit_ref.endswith("2.0") and mc.quote == "Two NYPD" and mc.meta["grounding"] == "text_match"


def test_region_and_image_file_inputs_with_context_disambiguation(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    pdf = make_pdf(tmp_path / "memo.pdf", ["Top NYPD first and NYPD second."])
    b.add_files("pdfs", [pdf])

    img_path = tmp_path / "scan.png"
    Image.new("RGB", (200, 200), "white").save(img_path)
    b.add_files("imgs", [img_path])
    img_lines = [{"text": "NYPD briefed NYPD team", "x0": 0.1, "y0": 0.1, "x1": 0.8, "y1": 0.2}]
    b.add_table(
        "img_ocr",
        [{"id": 1, "file": "scan.png", "text": "NYPD briefed NYPD team", "lines": img_lines}],
        key="id",
        types={"lines": LINES_COLUMN_TYPE},
    )

    eng_reg = "fm_region"
    eng_img = "fm_image"
    engines.extend([eng_reg, eng_img])

    laceleaf_tools.register_extractor(
        eng_reg,
        lambda _s, _u: {
            "found": [
                {"quote": "NYPD", "before_context": "", "after_context": "", "bbox": [0.0, 0.0, 0.5, 0.5]},
            ]
        },
        version="1",
    )
    laceleaf_tools.register_extractor(
        eng_img,
        lambda _s, _u: {
            "found": [
                {"quote": "NYPD", "before_context": "NYPD briefed", "after_context": "team", "bbox": []},
            ]
        },
        version="1",
    )

    # Region defaults to input_mode="images" and remaps crop bbox to page coordinates
    reg_rows = b.run(
        laceleaf_tools.find_mentions("NYPD", engine=eng_reg),
        over=b.regions("pdfs", box=(0.5, 0.5, 1.0, 1.0)),
        into="reg_out",
        strict=True,
    ).rows()
    assert len(reg_rows) == 1
    (rc,) = reg_rows[0]["cite"]
    assert rc.meta == {"grounding": "model_bbox"}
    assert rc.highlights()[0].rect == pytest.approx((0.5, 0.5, 0.75, 0.75))

    # Standalone image File defaults to input_mode="images" and disambiguates OCR line via context
    b["imgs"].run(
        laceleaf_tools.find_mentions("NYPD", source=b["img_ocr"], engine=eng_img),
        into="img_out",
        strict=True,
    )
    (ic,) = b["img_out"].citations()
    assert ic.meta == {"grounding": "ocr_match", "ocr_span": [13, 17]}
    assert ic.highlights()[0].rect == pytest.approx((0.1, 0.1, 0.8, 0.2))


def test_selection_nonconsecutive_pages_attachment_map_and_group_by_file(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    pdf = make_pdf(
        tmp_path / "report.pdf",
        ["Cover page", "NYPD budget summary", "Unrelated page", "Unrelated page 4", "NYPD staffing table"],
    )
    b.add_files("docs", [pdf])
    seen_texts: list[str] = []
    calls = 0

    def respond(_sys: str, content: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        seen_texts.append("\n".join(part["text"] for part in content if part["type"] == "text"))
        if calls == 1:
            return {
                "found": [
                    {"quote": "NYPD budget summary", "before_context": "", "after_context": "", "page": 1, "bbox": []},
                    {"quote": "NYPD staffing table", "before_context": "", "after_context": "", "page": 5, "bbox": []},
                ]
            }
        return {
            "found": [
                {"quote": "NYPD budget summary", "before_context": "", "after_context": "", "page": 1, "bbox": []},
                {"quote": "NYPD staffing table", "before_context": "", "after_context": "", "page": 2, "bbox": []},
            ]
        }

    eng = "fm_selected_pages"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, respond, version="1")
    selected = b.pages("docs").filter("page IN (2, 5)")
    selected.run(
        laceleaf_tools.find_mentions("NYPD", granularity="document", input="selection", input_mode="pdf", engine=eng),
        into="sel_doc",
        group_by="file",
        strict=True,
    )
    assert calls == 2
    assert "Attachment page 1 = report.pdf page 2\nAttachment page 2 = report.pdf page 5" in seen_texts[0]
    assert "supply an attachment page from 1 to 2; got 5" in seen_texts[1]
    rows = b["sel_doc"].rows()
    assert len(rows) == 1
    assert [(c.file, c.page, c.meta["model_page"], c.meta["attachment_page"], c.quote) for c in rows[0]["cite"]] == [
        ("report.pdf", 2, 2, 1, "NYPD budget summary"),
        ("report.pdf", 5, 5, 2, "NYPD staffing table"),
    ]


def test_litellm_provider_cost_and_max_cost_cap(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table(
        "notes",
        pa.table({"id": [1, 2, 3], "text": ["NYPD one", "NYPD two", "NYPD three"]}),
        key="id",
    )
    seen_kwargs: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Any:
        seen_kwargs.append(dict(kwargs))
        return _completion(
            json.dumps(
                {
                    "found": [
                        {
                            "reasoning": "Direct mention.",
                            "quote": "NYPD",
                            "before_context": "",
                            "after_context": "",
                            "confidence": 0.99,
                        }
                    ]
                }
            ),
            tokens_in=50,
            tokens_out=25,
            cost=0.002,
        )

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_completion))
    tool = laceleaf_tools.find_mentions(
        "NYPD", model="openrouter/anthropic/claude-haiku-5.5", reasoning=True, confidence=True
    )
    assert tool.paid is True

    res = b["notes"].run(tool, into="mentions_cost", max_cost=0.004, strict=True)
    assert len(seen_kwargs) == 2
    assert all(kw.get("extra_body") == {"usage": {"include": True}} for kw in seen_kwargs)
    assert res.summary.cost == pytest.approx(0.004)
    assert res.summary.cost_limit_reached is True
    assert len(b["mentions_cost"].rows()) == 2


def test_find_mentions_argument_validation_and_early_binary_rejection(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    with pytest.raises(laceleaf.LaceleafError, match="what"):
        laceleaf_tools.find_mentions("   ", model="openai/gpt-4.1-mini")
    with pytest.raises(laceleaf.LaceleafError, match="granularity"):
        laceleaf_tools.find_mentions("NYPD", granularity="paragraph", model="openai/gpt-4.1-mini")  # type: ignore[arg-type]
    with pytest.raises(laceleaf.LaceleafError, match="model="):
        laceleaf_tools.find_mentions("NYPD")
    with pytest.raises(laceleaf.LaceleafError, match="input_mode"):
        laceleaf_tools.find_mentions("NYPD", input_mode="audio", model="openai/gpt-4.1-mini")
    with pytest.raises(laceleaf.LaceleafError, match="retries"):
        laceleaf_tools.find_mentions("NYPD", retries=-1, model="openai/gpt-4.1-mini")
    with pytest.raises(laceleaf.LaceleafError, match="reserved"):
        laceleaf_tools.find_mentions("NYPD", columns={"cite": str}, model="openai/gpt-4.1-mini")
    with pytest.raises(laceleaf.LaceleafError, match="reserved"):
        laceleaf_tools.find_mentions("NYPD", columns={"page": int}, model="openai/gpt-4.1-mini")
    with pytest.raises(laceleaf.LaceleafError, match="unsupported column type"):
        laceleaf_tools.find_mentions("NYPD", columns={"bad": dict[str, Any]}, model="openai/gpt-4.1-mini")

    b.add_files("media", [make_wav(tmp_path / "clip.wav", 0.1)])
    calls: list[Any] = []
    eng = "fm_wav"
    engines.append(eng)
    laceleaf_tools.register_extractor(eng, lambda _s, u: (calls.append(u), {"found": []})[1], version="1")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["media"].run(laceleaf_tools.find_mentions("NYPD", input_mode="pdf", engine=eng), into="bad", strict=True)
    assert exc.value.code == "invalid_argument"
    assert calls == []


@pytest.mark.parametrize("before", ["", "by"])
def test_context_ties_mark_ambiguous(b, before):
    from laceleaf_tools.extraction._evidence import _select_span, _unique_row_cite

    text = "by Acme by Acme"
    miss = {}
    assert _select_span(text, "Acme", before, "", miss=miss) is None
    assert miss == {"grounding_reason": "ambiguous"}
    b.add_table("docs", [{"id": 1, "text": text}], key="id")
    miss = {}
    rows = [(b["docs"].rows()[0], ["text"])]
    assert _unique_row_cite(rows, "Acme", before_context=before, after_context="", miss=miss) is None
    assert miss == {"grounding_reason": "ambiguous"}
