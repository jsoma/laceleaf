"""Token usage: each unit's LLM calls are recorded on its status row, and a run's summary totals them by model."""
from __future__ import annotations

import sys
import types
from typing import Any

import pyarrow as pa
import pytest
from pydantic import BaseModel

import laceleaf
import laceleaf_tools


class InvoiceRecord(BaseModel):
    vendor: str
    amount: float


GOOD = '{"found": [{"field": "vendor", "value": "Acme", "quote": null}, {"field": "amount", "value": 1.0, "quote": null}]}'
BAD = '{"found": [{"field": "vendor", "value": "Acme", "quote": null}, {"field": "amount", "value": "$1", "quote": null}]}'


def _completion(content: str, tokens_in: int, tokens_out: int) -> Any:
    msg = types.SimpleNamespace(content=content, refusal=None)
    choice = types.SimpleNamespace(message=msg, finish_reason="stop")
    usage = types.SimpleNamespace(prompt_tokens=tokens_in, completion_tokens=tokens_out, total_tokens=tokens_in + tokens_out)
    return types.SimpleNamespace(choices=[choice], usage=usage)


def _usage_rows(b: laceleaf.Bucket, layer: str) -> dict[str, tuple[Any, ...]]:
    rows = b.sql(f"SELECT unit_ref, tokens_in, tokens_out, model FROM {layer}_status").fetchall()
    return {r[0]: r[1:] for r in rows}


def test_extract_records_per_unit_tokens_including_reask(b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    b.add_table("invoices", pa.table({"id": [1, 2, 3], "body": ["one", "two", "three"]}), key="id")

    def fake_completion(**kwargs: Any) -> Any:
        body = kwargs["messages"][1]["content"]
        if "three" in body and len(kwargs["messages"]) == 2:   # first ask for row 3 fails validation: a re-ask
            return _completion(BAD, 100, 10)
        return _completion(GOOD, 100, 20)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_completion))
    tool = laceleaf_tools.extract(schema=InvoiceRecord, source="body", model="openai/gpt-4.1-mini", retries=1)
    summary = b["invoices"].run(tool, into="parsed", strict=True).summary

    rows = _usage_rows(b, "parsed")
    assert sorted(rows.values()) == [
        (100, 20, "openai/gpt-4.1-mini"),
        (100, 20, "openai/gpt-4.1-mini"),
        (200, 30, "openai/gpt-4.1-mini"),   # re-ask: both calls counted
    ]
    assert b.sql("SELECT sum(tokens_in), sum(tokens_out) FROM parsed_status").fetchone() == (400, 70)
    assert summary.usage == {"openai/gpt-4.1-mini": {"tokens_in": 400, "tokens_out": 70}}
    assert "tokens: 400 in, 70 out (openai/gpt-4.1-mini)" in str(summary).splitlines()


def test_embed_records_prompt_tokens_only(b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["alpha", "beta gamma"]}), key="id")
    calls: list[list[str]] = []

    def fake_embedding(**kwargs: Any) -> Any:
        inputs = list(kwargs["input"])
        calls.append(inputs)
        n = sum(len(text.split()) for text in inputs)
        return types.SimpleNamespace(
            data=[{"embedding": [0.1, 0.2, 0.3]} for _ in inputs],
            usage=types.SimpleNamespace(prompt_tokens=n, completion_tokens=0, total_tokens=n),
        )

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(embedding=fake_embedding))
    summary = b["notes"].run(laceleaf_tools.embed(model="openai/text-embedding-3-small"), into="vecs", strict=True).summary

    assert len(calls) == 1
    assert set(_usage_rows(b, "vecs").values()) == {(None, None, None)}
    assert summary.usage == {"openai/text-embedding-3-small": {"tokens_in": 3}}
    assert "tokens: 3 in (openai/text-embedding-3-small)" in str(summary).splitlines()

    # Single-unit mode (`batch=None`) attributes prompt tokens per unit on `<layer>_status`.
    calls.clear()
    single = b["notes"].run(
        laceleaf_tools.embed(model="openai/text-embedding-3-small", batch=None),
        into="vecs_single",
        strict=True,
    ).summary
    assert len(calls) == 2
    assert sorted(_usage_rows(b, "vecs_single").values()) == [
        (1, None, "openai/text-embedding-3-small"),
        (2, None, "openai/text-embedding-3-small"),
    ]
    assert single.usage == {"openai/text-embedding-3-small": {"tokens_in": 3}}
    assert "tokens: 3 in (openai/text-embedding-3-small)" in str(single).splitlines()


def test_hash_embedder_records_nothing(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["alpha", "beta"]}), key="id")
    summary = b["notes"].run(laceleaf_tools.embed(), into="vecs", strict=True).summary
    assert set(_usage_rows(b, "vecs").values()) == {(None, None, None)}
    assert summary.usage == {}
    assert "tokens" not in str(summary)


@laceleaf.tool(columns={"answer": str})
def my_llm_tool(row: laceleaf.Row) -> dict[str, Any]:
    laceleaf.report_usage("local/my-model", tokens_in=len(row["text"]), tokens_out=7)
    if row["id"] == 2:
        laceleaf.report_usage("local/judge", tokens_in=5)
    return {"answer": row["text"].upper()}


def test_user_tool_reports_usage(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["abc", "defgh"]}), key="id")
    summary = b["notes"].run(my_llm_tool, into="answers", strict=True).summary
    assert sorted(_usage_rows(b, "answers").values()) == [
        (3, 7, "local/my-model"),
        (10, 7, "local/my-model, local/judge"),
    ]
    assert summary.usage == {
        "local/my-model": {"tokens_in": 8, "tokens_out": 14},
        "local/judge": {"tokens_in": 5},
    }
    assert "tokens: 8 in, 14 out (local/my-model); 5 in (local/judge)" in str(summary).splitlines()


def test_report_usage_outside_a_run_does_nothing() -> None:
    laceleaf.report_usage("local/my-model", tokens_in=1, tokens_out=1)


def test_report_usage_rejects_bad_counts() -> None:
    for bad in (-1, 1.5, True, "3"):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            laceleaf.report_usage("m", tokens_in=bad)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"


def test_reused_units_add_no_usage(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["abc", "defgh"]}), key="id")
    b["notes"].run(my_llm_tool, into="answers", strict=True)
    before = _usage_rows(b, "answers")
    again = b["notes"].run(my_llm_tool, into="answers", strict=True).summary
    assert again.reused == 2
    assert again.usage == {}
    assert "tokens" not in str(again)
    assert _usage_rows(b, "answers") == before


def test_failed_call_still_records_its_usage(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"answer": str})
    def flaky(row: laceleaf.Row) -> dict[str, Any]:
        laceleaf.report_usage("local/my-model", tokens_in=4, tokens_out=2)
        raise RuntimeError("model said no")

    b.add_table("notes", pa.table({"id": [1], "text": ["abc"]}), key="id")
    summary = b["notes"].run(flaky, into="answers").summary
    assert list(_usage_rows(b, "answers").values()) == [(4, 2, "local/my-model")]
    assert summary.usage == {"local/my-model": {"tokens_in": 4, "tokens_out": 2}}


def test_batch_tool_reports_usage_per_unit(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"doubled": int})
    def double_batch(batch: laceleaf.Batch) -> list[Any]:
        for u in batch:
            laceleaf.report_usage("local/my-model", tokens_in=u["id"], tokens_out=1, unit=u)
        return [u.result(doubled=u["id"] * 2) for u in batch if u["id"] % 2 == 1]

    b.add_table("items", pa.table({"id": [1, 2, 3]}), key="id")
    summary = b.run(double_batch, over="items", into="batched", batch=3).summary
    assert sorted(_usage_rows(b, "batched").values()) == [
        (1, 1, "local/my-model"), (2, 1, "local/my-model"), (3, 1, "local/my-model"),
    ]
    assert summary.usage == {"local/my-model": {"tokens_in": 6, "tokens_out": 3}}


def test_batch_usage_without_unit_counts_in_the_run_total_only(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"doubled": int})
    def unnamed(batch: laceleaf.Batch) -> list[Any]:
        laceleaf.report_usage("local/my-model", tokens_in=7, tokens_out=1)
        return [u.result(doubled=u["id"] * 2) for u in batch]

    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    summary = b.run(unnamed, over="items", into="batched", batch=2, strict=True).summary
    assert set(_usage_rows(b, "batched").values()) == {(None, None, None)}
    assert summary.usage == {"local/my-model": {"tokens_in": 7, "tokens_out": 1}}


def test_bisected_batch_keeps_the_failed_calls_usage(b: laceleaf.Bucket) -> None:
    calls: list[int] = []

    @laceleaf.tool(columns={"doubled": int})
    def picky(batch: laceleaf.Batch) -> list[Any]:
        calls.append(len(batch))
        for u in batch:
            laceleaf.report_usage("local/my-model", tokens_in=10, tokens_out=1, unit=u)
        if len(batch) > 1:
            raise RuntimeError("too many at once")
        return [u.result(doubled=u["id"] * 2) for u in batch]

    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    summary = b.run(picky, over="items", into="batched", batch=2).summary
    assert calls == [2, 1, 1]
    # each unit was in the failed call of 2 and in its own call of 1
    assert sorted(_usage_rows(b, "batched").values()) == [(20, 2, "local/my-model"), (20, 2, "local/my-model")]
    assert summary.usage == {"local/my-model": {"tokens_in": 40, "tokens_out": 4}}


def test_unsaved_preview_counts_usage_and_a_repeat_does_not(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["abc", "defgh"]}), key="id")
    first = b["notes"].run(my_llm_tool)
    assert first.summary.usage == {
        "local/my-model": {"tokens_in": 8, "tokens_out": 14},
        "local/judge": {"tokens_in": 5},
    }
    line = "tokens: 8 in, 14 out (local/my-model); 5 in (local/judge)"
    assert line in str(first.summary).splitlines()
    assert line in str(first).splitlines()
    again = b["notes"].run(my_llm_tool)
    assert again.reused == 2
    assert again.summary.usage == {}
    assert "tokens" not in str(again)


def test_unsaved_failed_calls_still_count(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"answer": str})
    def flaky(row: laceleaf.Row) -> dict[str, Any]:
        laceleaf.report_usage("local/my-model", tokens_in=4, tokens_out=2)
        if row["id"] == 1:
            raise RuntimeError("model said no")
        return {"no_such_column": 1}   # fails validation after the call

    b.add_table("notes", pa.table({"id": [1, 2], "text": ["abc", "d"]}), key="id")
    result = b["notes"].run(flaky)
    assert len(result.failures) == 2
    assert result.summary.usage == {"local/my-model": {"tokens_in": 8, "tokens_out": 4}}


def test_unsaved_failed_batch_counts_each_units_usage(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"doubled": int})
    def broken(batch: laceleaf.Batch) -> list[Any]:
        for u in batch:
            laceleaf.report_usage("local/my-model", tokens_in=1, unit=u)
        raise RuntimeError("always")

    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    result = b["items"].run(broken, batch=2)
    # the batch of 2 fails, then each half of 1 fails: every unit was in two calls
    assert result.summary.usage == {"local/my-model": {"tokens_in": 4}}


def _fake_embedding(**kwargs: Any) -> Any:
    n = len(kwargs["input"])
    return types.SimpleNamespace(
        data=[{"embedding": [1.0, 0.0, 0.0]} for _ in range(n)],
        usage=types.SimpleNamespace(prompt_tokens=5 * n, completion_tokens=0, total_tokens=5 * n),
    )


def test_query_embedding_inside_a_batch_tool_counts_in_the_run_total(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(embedding=_fake_embedding))
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["alpha", "beta"]}), key="id")
    b["notes"].run(laceleaf_tools.embed(model="openai/text-embedding-3-small"), into="vecs", strict=True)

    @laceleaf.tool(columns={"hits": int})
    def lookup(batch: laceleaf.Batch) -> list[Any]:
        hits = len(batch.reference["vecs"].similar("query", limit=1).fetchall())
        return [u.result(hits=hits) for u in batch]

    summary = b.run(lookup, over="notes", into="looked", reference=["vecs"], batch=2, strict=True).summary
    assert summary.with_results == 2
    assert summary.usage == {"openai/text-embedding-3-small": {"tokens_in": 5}}


def test_promoted_preview_keeps_its_usage_on_the_status_row_but_not_in_the_total(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["abc", "defgh"]}), key="id")
    preview = b["notes"].run(my_llm_tool)
    assert preview.summary.usage
    saved = b["notes"].run(my_llm_tool, into="answers", strict=True).summary
    assert saved.reused_from_preview == 2
    assert saved.usage == {}
    assert sorted(_usage_rows(b, "answers").values()) == [
        (3, 7, "local/my-model"),
        (10, 7, "local/my-model, local/judge"),
    ]


def test_report_usage_checks_unit_and_model(b: laceleaf.Bucket) -> None:
    for bad_model in ("", "   ", None):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            laceleaf.report_usage(bad_model, tokens_in=1)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf.report_usage("m", tokens_in=1, unit="notes:1.0")
    assert exc.value.code == "invalid_argument"

    @laceleaf.tool(columns={"doubled": int})
    def wrong_unit(batch: laceleaf.Batch) -> list[Any]:
        laceleaf.report_usage("m", unit="not a unit")   # checked even with no counts
        return [u.result(doubled=1) for u in batch]

    @laceleaf.tool(columns={"answer": str})
    def foreign(row: laceleaf.Row) -> dict[str, Any]:
        seen.append(row)
        if len(seen) == 2:
            laceleaf.report_usage("m", tokens_in=1, unit=seen[0])   # a unit from an earlier call
        return {"answer": "x"}

    seen: list[Any] = []
    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    s1 = b.run(wrong_unit, over="items", into="w", batch=2).summary
    assert s1.failed == 2
    assert "unit= must be a laceleaf unit" in s1.failures[0][1]
    s2 = b.run(foreign, over="items", into="f").summary
    assert s2.failed == 1
    assert "is not a unit of the running call" in s2.failures[0][1]


def test_summary_html_puts_tokens_on_their_own_line(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1], "text": ["abc"]}), key="id")
    summary = b["notes"].run(my_llm_tool, into="answers", strict=True).summary
    markup = summary._repr_html_()
    bold = markup.split("<strong>", 1)[1].split("</strong>", 1)[0]
    assert "tokens" not in bold
    assert "tokens: 3 in, 7 out (local/my-model)" in markup


@laceleaf.tool(columns={"answer": str})
def stops_after_a_call(row: laceleaf.Row) -> dict[str, Any]:
    laceleaf.report_usage("demo", tokens_in=10, tokens_out=2)
    raise laceleaf.Stop("quota")


def test_stop_after_report_usage_counts_in_a_saved_run(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["a", "b"]}), key="id")
    summary = b["notes"].run(stops_after_a_call, into="answers").summary
    assert any("stopped by the tool" in n for n in summary.notices)
    assert summary.processed == 0
    assert summary.usage == {"demo": {"tokens_in": 10, "tokens_out": 2}}
    # the stopped unit is left unprocessed and runs again next time
    again = b["notes"].run(my_llm_tool, into="answers", strict=True).summary
    assert again.processed == 2


def test_stop_after_report_usage_counts_in_an_unsaved_run(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["a", "b"]}), key="id")
    result = b["notes"].run(stops_after_a_call)
    assert any("stopped by the tool" in n for n in result.notices)
    assert result.processed == 0
    assert result.summary.usage == {"demo": {"tokens_in": 10, "tokens_out": 2}}


def test_stop_in_a_batch_counts_shared_and_per_unit_usage_once(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"doubled": int})
    def stop_batch(batch: laceleaf.Batch) -> list[Any]:
        laceleaf.report_usage("demo", tokens_in=100)
        for u in batch:
            laceleaf.report_usage("demo", tokens_in=1, unit=u)
        raise laceleaf.Stop("quota")

    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    summary = b.run(stop_batch, over="items", into="batched", batch=2).summary
    assert summary.processed == 0
    assert summary.usage == {"demo": {"tokens_in": 102}}
    assert b.sql("SELECT count(*) FROM batched_status").fetchone() == (0,)
