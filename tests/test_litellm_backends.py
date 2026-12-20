"""LiteLLM-backed extraction and embeddings, run offline through LiteLLM's `mock_response` or fake callables."""
from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import litellm
import pyarrow as pa
import pytest
from conftest import flat_reply, make_pdf
from pydantic import BaseModel, Field

import laceleaf
import laceleaf_tools
from laceleaf.search import semantic
from laceleaf_tools import Embedder, embed


class CodeRecord(BaseModel):
    code: str


class OrderRecord(BaseModel):
    name: str
    quantity: int = Field(ge=1)


def _expected_format(*, page: bool, bbox: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "field": {"type": "string", "enum": ["code"]},
        "quote": {"type": "string"},
        "value": {"type": "string"},
    }
    if page:
        entry["page"] = {"type": "integer"}
    if bbox:
        entry["bbox"] = {"type": "array", "items": {"type": "number"}}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "CodeRecord",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"found": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "properties": entry, "required": list(entry),
                }}},
                "required": ["found"],
            },
        },
    }


@pytest.fixture
def completions(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict[str, Any]], list[str]]:
    """Record every `litellm.completion` call and answer it offline with LiteLLM's own `mock_response`."""
    calls: list[dict[str, Any]] = []
    replies: list[str] = []
    real = litellm.completion

    def fake(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return real(**kwargs, mock_response=replies.pop(0) if replies else flat_reply({"code": {"value": "A1", "quote": "A1"}}))

    monkeypatch.setattr(litellm, "completion", fake)
    return calls, replies


def test_extract_text_rows_call_litellm_with_messages_and_response_format(
    b: laceleaf.Bucket, completions: tuple[list[dict[str, Any]], list[str]]
) -> None:
    calls, replies = completions
    b.add_table("items", pa.table({"id": [1], "body": ["Permit code A1 issued"]}), key="id")
    replies.append(flat_reply({"code": {"value": "A1", "quote": "code A1"}}))

    b["items"].run(laceleaf_tools.extract(schema=CodeRecord, source="body", model="openai/gpt-4.1-mini"), into="codes", strict=True)

    assert b.sql("SELECT code FROM codes").fetchall() == [("A1",)]
    cite = b.read(b.sql("SELECT cite FROM codes").fetchone()[0][0])
    assert cite.field == "body" and cite.quote == "A1" and (cite.start, cite.end) == (12, 14)
    assert len(calls) == 1
    call = calls[0]
    assert call["model"] == "openai/gpt-4.1-mini"
    assert [m["role"] for m in call["messages"]] == ["system", "user"]
    assert '"code"' in call["messages"][0]["content"]
    assert call["messages"][1]["content"] == "body:\nPermit code A1 issued"
    assert call["response_format"] == _expected_format(page=False, bbox=False)
    assert call["api_base"] is None and call["api_key"] is None


def test_extract_pdf_file_part_and_page_images(
    b: laceleaf.Bucket, tmp_path: Path, completions: tuple[list[dict[str, Any]], list[str]]
) -> None:
    calls, replies = completions
    pdf_path = make_pdf(tmp_path / "memo.pdf", ["Permit code A1 issued"])
    b.add_files("memos", [pdf_path])
    replies.extend([flat_reply({"code": {"value": "A1", "quote": "code A1", "page": 1}})] * 2)

    b["memos"].run(laceleaf_tools.extract(schema=CodeRecord, input_mode="pdf", model="openai/gpt-4.1-mini"), into="from_pdf", strict=True)
    b["memos"].run(
        laceleaf_tools.extract(schema=CodeRecord, input_mode="images", model="openai/gpt-4.1-mini", dpi=72),
        into="from_images",
        strict=True,
    )

    assert len(calls) == 2
    pdf_b64 = base64.b64encode(pdf_path.read_bytes()).decode("ascii")
    assert calls[0]["messages"][1]["content"] == [
        {"type": "file", "file": {"filename": "memo.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"}}
    ]
    assert calls[0]["response_format"] == _expected_format(page=True, bbox=True)

    image_parts = calls[1]["messages"][1]["content"]
    assert [p["type"] for p in image_parts] == ["text", "image_url"]
    assert image_parts[0] == {"type": "text", "text": "Page 1:"}
    url = image_parts[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n")
    assert calls[1]["response_format"] == _expected_format(page=True, bbox=True)

    assert b.sql("SELECT code FROM from_pdf UNION ALL SELECT code FROM from_images").fetchall() == [("A1",), ("A1",)]
    cite = b.read(b.sql("SELECT cite FROM from_pdf").fetchone()[0][0])
    assert cite.page == 1 and cite.quote == "A1" and (cite.start, cite.end) == (12, 14)


@pytest.mark.parametrize("model", ["gemini/gemini-2.5-flash", "anthropic/claude-sonnet-4-5", "ollama/llama3"])
def test_extract_provider_model_strings_pass_through_unchanged(
    b: laceleaf.Bucket, completions: tuple[list[dict[str, Any]], list[str]], model: str
) -> None:
    calls, _ = completions
    b.add_table("items", pa.table({"id": [1], "body": ["A1"]}), key="id")
    b["items"].run(laceleaf_tools.extract(schema=CodeRecord, source="body", model=model), into="codes", strict=True)
    assert [c["model"] for c in calls] == [model]


def test_extract_api_base_and_api_key_pass_through(
    b: laceleaf.Bucket, completions: tuple[list[dict[str, Any]], list[str]]
) -> None:
    calls, _ = completions
    b.add_table("items", pa.table({"id": [1], "body": ["A1"]}), key="id")
    cfg = laceleaf_tools.extract(
        schema=CodeRecord, source="body", model="ollama/llama3", api_base="http://localhost:11434", api_key="test-key-1"
    )
    b["items"].run(cfg, into="codes", strict=True)
    assert calls[0]["api_base"] == "http://localhost:11434"
    assert calls[0]["api_key"] == "test-key-1"

    # The key is a credential, not a setting: changing it reuses results, and it stays out of reprs.
    assert "test-key-1" not in repr(cfg.settings)
    rotated = laceleaf_tools.extract(
        schema=CodeRecord, source="body", model="ollama/llama3", api_base="http://localhost:11434", api_key="test-key-2"
    )
    assert b["items"].plan(rotated, into="codes").reused == 1
    moved = laceleaf_tools.extract(schema=CodeRecord, source="body", model="ollama/llama3", api_base="http://localhost:8080")
    moved_plan = b["items"].plan(moved, into="codes")
    assert moved_plan.reused == 0 and moved_plan.to_run == 1


def test_extract_bound_engine_ref_keeps_fields_the_caller_does_not_override(
    b: laceleaf.Bucket, completions: tuple[list[dict[str, Any]], list[str]]
) -> None:
    calls, _ = completions
    b.add_table("items", pa.table({"id": [1], "body": ["A1"]}), key="id")
    base = laceleaf_tools.extract(
        schema=CodeRecord, source="body", model="ollama/llama3", api_base="http://localhost:4000", api_key="old-dummy"
    )
    ref = base.settings["engine"]
    b["items"].run(base, into="codes", strict=True)

    rotated = laceleaf_tools.extract(schema=CodeRecord, source="body", model="ollama/llama3", engine=ref, api_key="new-dummy")
    assert rotated.settings["engine"].api_base == "http://localhost:4000"
    assert b["items"].plan(rotated, into="codes").reused == 1
    b["items"].run(rotated, into="rotated", strict=True)
    assert (calls[-1]["api_base"], calls[-1]["api_key"]) == ("http://localhost:4000", "new-dummy")

    moved = laceleaf_tools.extract(schema=CodeRecord, source="body", model="ollama/llama3", engine=ref, api_base="http://localhost:8080")
    assert moved.settings["engine"].api_key == "old-dummy"
    moved_plan = b["items"].plan(moved, into="codes")
    assert moved_plan.reused == 0 and moved_plan.to_run == 1
    b["items"].run(moved, into="moved", strict=True)
    assert (calls[-1]["api_base"], calls[-1]["api_key"]) == ("http://localhost:8080", "old-dummy")


def test_extract_invalid_value_is_null_and_bad_json_is_not_persisted(
    b: laceleaf.Bucket, completions: tuple[list[dict[str, Any]], list[str]]
) -> None:
    _, replies = completions
    b.add_table("items", pa.table({"id": [1], "body": ["Widget x -3"]}), key="id")

    replies.extend([flat_reply({"name": {"value": "Widget"}, "quantity": {"value": -3}})] * 2)
    b["items"].run(laceleaf_tools.extract(schema=OrderRecord, source="body", model="openai/gpt-4.1-mini"), into="orders", strict=True)
    assert b.sql("SELECT name, quantity FROM orders").fetchall() == [("Widget", None)]

    replies.extend(["not json"] * 2)
    res = b["items"].run(laceleaf_tools.extract(schema=OrderRecord, source="body", model="openai/gpt-4.1-mini"), into="orders2")
    assert res.summary.failed == 1
    assert b.sql("SELECT count(*) FROM orders2").fetchone()[0] == 0


def test_extract_default_engine_requires_model() -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf_tools.extract(schema=CodeRecord, source="body")
    assert exc.value.code == "invalid_argument"
    assert laceleaf_tools.extract(schema=CodeRecord, source="body", model="openai/gpt-4.1-mini").settings["engine"].name == "litellm"


def _keyword_vec(text: str) -> list[float]:
    t = text.lower()
    return [1.0 if "bridge" in t else 0.0, 1.0 if "library" in t else 0.0, 0.5]


@pytest.fixture
def embeddings(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return litellm.EmbeddingResponse(
            model=kwargs["model"],
            data=[{"object": "embedding", "index": i, "embedding": _keyword_vec(t)} for i, t in enumerate(kwargs["input"])],
        )

    monkeypatch.setattr(litellm, "embedding", fake)
    return calls


def _docs(b: laceleaf.Bucket) -> None:
    b.add_table(
        "docs",
        [{"id": 1, "text": "Main Street bridge repair"}, {"id": 2, "text": "Library extends evening hours"}],
        key="id",
    )


def test_litellm_embeddings_stored_and_query_reuses_stored_settings(b: laceleaf.Bucket, embeddings: list[dict[str, Any]]) -> None:
    _docs(b)
    b.run(embed(model="openai/text-embedding-3-small", dim=3, api_base="http://localhost:8000/v1"), over="docs", into="vecs")

    stored = {
        "model": "openai/text-embedding-3-small",
        "api_base": "http://localhost:8000/v1",
        "dimensions": 3,
    }
    assert len(embeddings) == 1
    assert {k: embeddings[0][k] for k in stored} == stored
    assert sorted(embeddings[0]["input"]) == ["Library extends evening hours", "Main Street bridge repair"]
    rows = b.sql("SELECT text, vec, embedder FROM vecs ORDER BY id").fetchall()
    assert [r[1] for r in rows] == [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]]
    assert json.loads(rows[0][2]) == {
        "engine": "litellm",
        "model": "openai/text-embedding-3-small",
        "dim": 3,
        "api_base": "http://localhost:8000/v1",
    }

    embeddings.clear()
    top = b["vecs"].similar("bridge", limit=1).project("text").fetchone()
    assert top == ("Main Street bridge repair",)
    assert embeddings == [{**stored, "input": ["bridge"]}]

    embeddings.clear()
    hybrid_top = b["vecs"].similar("library", keywords=True, limit=1).project("text").fetchone()
    assert hybrid_top == ("Library extends evening hours",)
    assert embeddings == [{**stored, "input": ["library"]}]

    # embedder= is an optional override: a matching one works, a different one is refused.
    embeddings.clear()
    same = Embedder(model="openai/text-embedding-3-small", dim=3, api_base="http://localhost:8000/v1")
    assert same.engine == "litellm"
    assert b["vecs"].similar("bridge", limit=1, embedder=same).fetchone() is not None
    assert len(embeddings) == 1
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["vecs"].similar("bridge", embedder=Embedder(model="openai/text-embedding-3-large", dim=3))
    assert exc.value.code == "invalid_argument"


def test_litellm_embedder_requires_model() -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        semantic.encode(semantic.config("litellm", None, None, None), ["hi"])
    assert exc.value.code == "invalid_argument"


def test_hash_semantic_search_stays_offline(b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(**kwargs: Any) -> Any:
        raise AssertionError("hash search must not call litellm")

    monkeypatch.setattr(litellm, "embedding", no_network)
    _docs(b)
    b.run(Embedder("hash", dim=64).tool(), over="docs", into="vecs")
    assert b["vecs"].similar("bridge repair", limit=1).project("text").fetchone() == ("Main Street bridge repair",)
    assert b["vecs"].similar("evening hours", keywords=True, limit=1).project("text").fetchone() == ("Library extends evening hours",)


def test_import_laceleaf_does_not_import_litellm() -> None:
    code = (
        "import sys, laceleaf, laceleaf.search.semantic, laceleaf_tools, laceleaf_tools.extraction.extract, laceleaf_tools.vectors.embed\n"
        "assert 'litellm' not in sys.modules, 'litellm imported eagerly'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def _count_union_nodes(node: Any) -> int:
    if not isinstance(node, dict):
        return 0
    is_union = int("anyOf" in node or "oneOf" in node or isinstance(node.get("type"), list))
    total = is_union
    for key in ("properties", "$defs"):
        for child in node.get(key, {}).values():
            total += _count_union_nodes(child)
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        for child in node.get(key, []):
            total += _count_union_nodes(child)
    if isinstance(node.get("items"), dict):
        total += _count_union_nodes(node["items"])
    if isinstance(node.get("additionalProperties"), dict):
        total += _count_union_nodes(node["additionalProperties"])
    return total


def _assert_strict_closed_objects(node: Any) -> None:
    if not isinstance(node, dict):
        return
    if node.get("type") == "object" and "properties" in node:
        assert node.get("additionalProperties") is False
        assert set(node.get("required", [])) == set(node["properties"])
    for key in ("properties", "$defs"):
        for child in node.get(key, {}).values():
            _assert_strict_closed_objects(child)
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        for child in node.get(key, []):
            _assert_strict_closed_objects(child)
    if isinstance(node.get("items"), dict):
        _assert_strict_closed_objects(node["items"])


@pytest.mark.parametrize("include_page,include_bbox", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("multi", [False, True])
def test_response_format_stays_within_union_limit_and_strict_schema_invariants(
    include_page: bool,
    include_bbox: bool,
    multi: bool,
) -> None:
    from enum import Enum
    from typing import Literal

    from laceleaf_tools.extraction.extract import _response_format

    class RenewalKind(Enum):
        AUTO = "auto"
        MANUAL = "manual"

    class SixFieldContract(BaseModel):
        agreement_title: str | None = None
        auto_renews: bool | None = None
        renewal_term: str | None = None
        cancellation_notice_period: str | None = None
        notice_period_days: int | None = None
        notice_party: str | None = None

    class TwelveFieldContract(SixFieldContract):
        fee_amount: float | None = None
        currency: Literal["USD", "EUR"] | None = None
        renewal_kind: RenewalKind | None = None
        tags: list[str] | None = None
        contract_id: str
        active: bool

    for model_cls in (SixFieldContract, TwelveFieldContract):
        wire = _response_format(model_cls, include_page=include_page, include_bbox=include_bbox, multi=multi)
        root = wire["json_schema"]["schema"]

        # The flat wire has no unions at all, and every object is closed with every key required.
        assert _count_union_nodes(root) == 0
        _assert_strict_closed_objects(root)

        group = root["properties"]["items"]["items"] if multi else root
        props = group["properties"]["found"]["items"]["properties"]
        assert props["field"] == {"type": "string", "enum": list(model_cls.model_fields)}
        assert props["value"] == {"type": "string"}
        assert props["quote"] == {"type": "string"}
        if include_page:
            assert props["page"] == {"type": "integer"}
        else:
            assert "page" not in props
        if include_bbox:
            assert props["bbox"] == {"type": "array", "items": {"type": "number"}}
        else:
            assert "bbox" not in props


def test_pdf_wire_sentinels_null_values_and_location_repair(
    b: laceleaf.Bucket,
    tmp_path: Path,
    completions: tuple[list[dict[str, Any]], list[str]],
) -> None:
    class SixFieldContract(BaseModel):
        agreement_title: str | None = None
        auto_renews: bool | None = None
        renewal_term: str | None = None
        cancellation_notice_period: str | None = None
        notice_period_days: int | None = None
        notice_party: str | None = None

    calls, replies = completions
    pdf_path = make_pdf(
        tmp_path / "msa.pdf",
        ["MASTER SERVICE AGREEMENT auto-renews 12 months", "Cancel with 60 days prior written notice"],
    )
    b.add_files("docs", [pdf_path])

    # 1. Valid response with non-union sentinels: bbox=[] (omitted), list bbox=[...], dict bbox={...},
    #    null field with quote="", page=0, bbox=[], and legacy null quote/page/bbox.
    replies.append(
        flat_reply(
            {
                "agreement_title": {"value": "MASTER SERVICE AGREEMENT", "quote": "MASTER SERVICE AGREEMENT", "page": 1, "bbox": []},
                "auto_renews": {"value": True, "quote": "auto-renews", "page": 1, "bbox": [0.1, 0.2, 0.5, 0.25]},
                "renewal_term": {"value": "12 months", "quote": "12 months", "page": 1, "bbox": {"x0": 0.1, "y0": 0.3, "x1": 0.4, "y1": 0.35}},
                "cancellation_notice_period": {"value": "60 days", "quote": "60 days prior written notice", "page": 2, "bbox": []},
                "notice_period_days": {"value": 60, "quote": "60 days", "page": 2, "bbox": None},
                "notice_party": {"value": None, "quote": "", "page": 0, "bbox": []},
            }
        )
    )
    b["docs"].run(
        laceleaf_tools.extract(schema=SixFieldContract, input_mode="pdf", model="openrouter/anthropic/claude-haiku-5.5"),
        into="terms_ok",
        strict=True,
    )
    assert len(calls) == 1
    row = b["terms_ok"].rows()[0]
    assert (row["agreement_title"], row["auto_renews"], row["notice_period_days"], row["notice_party"]) == (
        "MASTER SERVICE AGREEMENT",
        True,
        60,
        None,
    )
    cites_by_label = {c.label: c for c in row["cite"]}
    assert "notice_party" not in cites_by_label
    assert cites_by_label["agreement_title"].meta == {"model_page": 1, "grounding": "text_match"}
    assert cites_by_label["auto_renews"].bbox == (0.1, 0.2, 0.5, 0.25)
    assert cites_by_label["auto_renews"].meta == {"model_page": 1, "grounding": "model_bbox"}
    assert cites_by_label["renewal_term"].bbox == (0.1, 0.3, 0.4, 0.35)
    assert cites_by_label["renewal_term"].meta == {"model_page": 1, "grounding": "model_bbox"}
    assert cites_by_label["cancellation_notice_period"].page == 2

    # 2. Non-null field with page=0 or malformed non-empty bbox=[0.1, 0.2] MUST still trigger repair.
    calls.clear()
    replies.extend(
        [
            flat_reply(
                {
                    "agreement_title": {"value": "MASTER SERVICE AGREEMENT", "quote": "MASTER SERVICE AGREEMENT", "page": 0, "bbox": []},
                    "auto_renews": {"value": True, "quote": "auto-renews", "page": 1, "bbox": [0.1, 0.2]},
                    "renewal_term": {"value": None, "quote": "", "page": 0, "bbox": []},
                    "cancellation_notice_period": {"value": None, "quote": "", "page": 0, "bbox": []},
                    "notice_period_days": {"value": None, "quote": "", "page": 0, "bbox": []},
                    "notice_party": {"value": None, "quote": "", "page": 0, "bbox": []},
                }
            ),
            flat_reply(
                {
                    "agreement_title": {"value": "MASTER SERVICE AGREEMENT", "quote": "MASTER SERVICE AGREEMENT", "page": 1, "bbox": []},
                    "auto_renews": {"value": True, "quote": "auto-renews", "page": 1, "bbox": []},
                    "renewal_term": {"value": None, "quote": "", "page": 0, "bbox": []},
                    "cancellation_notice_period": {"value": None, "quote": "", "page": 0, "bbox": []},
                    "notice_period_days": {"value": None, "quote": "", "page": 0, "bbox": []},
                    "notice_party": {"value": None, "quote": "", "page": 0, "bbox": []},
                }
            ),
        ]
    )
    b["docs"].run(
        laceleaf_tools.extract(schema=SixFieldContract, input_mode="pdf", model="openrouter/anthropic/claude-haiku-5.5"),
        into="terms_repaired",
        strict=True,
    )
    assert len(calls) == 2
    retry_feedback = calls[1]["messages"][-1]["content"]
    assert "found[0].page" in retry_feedback
    assert "found[1].bbox" in retry_feedback
    assert "notice_party" not in retry_feedback
