"""Provider-reported paid-tool costs: per-unit status storage, run summaries, LiteLLM/OpenRouter parsing, and max_cost."""
from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path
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


def _completion(
    content: str,
    tokens_in: int = 100,
    tokens_out: int = 20,
    *,
    cost: Any = None,
    usage_kind: str = "attr",
    hidden_params: dict[str, Any] | None = None,
) -> Any:
    msg = types.SimpleNamespace(content=content, refusal=None)
    choice = types.SimpleNamespace(message=msg, finish_reason="stop")
    used: Any
    if usage_kind == "dict":
        used = {"prompt_tokens": tokens_in, "completion_tokens": tokens_out, "total_tokens": tokens_in + tokens_out}
        if cost is not None:
            used["cost"] = cost
    elif usage_kind == "model_extra":
        # Simulate a Pydantic usage object where `cost` is only present in `model_extra`
        class _OnlyModelExtra:
            prompt_tokens = tokens_in
            completion_tokens = tokens_out
            model_extra = {"cost": cost} if cost is not None else {}

        used = _OnlyModelExtra()
    else:
        ns_kwargs: dict[str, Any] = {
            "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        }
        if cost is not None:
            ns_kwargs["cost"] = cost
        used = types.SimpleNamespace(**ns_kwargs)
    resp = types.SimpleNamespace(choices=[choice], usage=used)
    if hidden_params is not None:
        resp._hidden_params = hidden_params
    return resp


def _cost_rows(b: laceleaf.Bucket, layer: str) -> dict[str, tuple[Any, ...]]:
    rows = b.sql(f"SELECT unit_ref, tokens_in, tokens_out, cost, model FROM {layer}_status").fetchall()
    return {r[0]: r[1:] for r in rows}


def test_per_unit_cost_null_vs_zero_and_mixed_summary(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"tag": str})
    def mixed_cost(row: laceleaf.Row) -> dict[str, Any]:
        if row["id"] == 1:
            laceleaf.report_usage("openrouter/model-a", tokens_in=10, tokens_out=5, cost=0.0025)
        elif row["id"] == 2:
            laceleaf.report_usage("openrouter/model-a", tokens_in=10, tokens_out=5, cost=0.0)
        else:
            laceleaf.report_usage("openrouter/model-a", tokens_in=10, tokens_out=5)
        return {"tag": f"r{row['id']}"}

    b.add_table("items", pa.table({"id": [1, 2, 3]}), key="id")
    summary = b["items"].run(mixed_cost, into="out", strict=True).summary

    by_id = {
        r[0]: r[1]
        for r in b.sql(
            "SELECT i.id, s.cost FROM items i JOIN out_status s ON s.unit_ref = i.unit_ref ORDER BY i.id"
        ).fetchall()
    }
    assert by_id[1] == pytest.approx(0.0025)
    assert by_id[2] == 0.0 and by_id[2] is not None
    assert by_id[3] is None
    assert b.sql("SELECT count(*) FROM out_status WHERE cost IS NULL").fetchone() == (1,)
    assert b.sql("SELECT count(*) FROM out_status WHERE cost = 0.0").fetchone() == (1,)

    assert summary.cost == pytest.approx(0.0025)
    assert summary.cost_limit_reached is False
    assert summary.usage == {"openrouter/model-a": {"tokens_in": 30, "tokens_out": 15, "cost": 0.0025}}
    lines = str(summary).splitlines()
    assert "tokens: 30 in, 15 out (openrouter/model-a)" in lines
    assert "cost: $0.0025" in lines
    assert "cost: $0.0025" in summary._repr_html_()


def test_all_null_cost_keeps_none_and_omits_cost_line(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"tag": str})
    def tokens_only(row: laceleaf.Row) -> dict[str, Any]:
        laceleaf.report_usage("openai/gpt-4.1-mini", tokens_in=5, tokens_out=2)
        return {"tag": "ok"}

    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    summary = b["items"].run(tokens_only, into="out", strict=True).summary

    assert summary.cost is None
    assert summary.usage == {"openai/gpt-4.1-mini": {"tokens_in": 10, "tokens_out": 4}}
    assert "cost:" not in str(summary)
    assert "cost:" not in summary._repr_html_()
    assert b.sql("SELECT count(*) FROM out_status WHERE cost IS NULL").fetchone() == (2,)


def test_zero_cost_only_tool_prints_cost_without_empty_tokens_line(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"tag": str})
    def cost_only(row: laceleaf.Row) -> dict[str, Any]:
        laceleaf.report_usage("paid/ocr", cost=0.0 if row["id"] == 1 else 0.0)
        return {"tag": "ok"}

    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    summary = b["items"].run(cost_only, into="out", strict=True).summary

    assert summary.cost == 0.0
    assert summary.usage == {"paid/ocr": {"cost": 0.0}}
    lines = str(summary).splitlines()
    assert "cost: $0.00" in lines
    assert not any(line.startswith("tokens:") for line in lines)
    assert set(_cost_rows(b, "out").values()) == {(None, None, 0.0, "paid/ocr")}


def test_multi_attempt_reask_and_mixed_none_sums_unit_cost(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table("invoices", pa.table({"id": [1, 2, 3], "body": ["one", "two", "three"]}), key="id")

    def fake_completion(**kwargs: Any) -> Any:
        body = kwargs["messages"][1]["content"]
        first_try = len(kwargs["messages"]) == 2
        if "two" in body and first_try:
            # First ask reports cost; re-ask omits cost -> reported cost must not be lost
            return _completion(BAD, 100, 10, cost=0.0015)
        if "two" in body and not first_try:
            return _completion(GOOD, 100, 20, cost=None)
        if "three" in body and first_try:
            return _completion(BAD, 100, 10, cost=0.001)
        if "three" in body and not first_try:
            return _completion(GOOD, 100, 20, cost=0.002)
        return _completion(GOOD, 100, 20, cost=0.0005)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_completion))
    tool = laceleaf_tools.extract(schema=InvoiceRecord, source="body", model="openrouter/openai/gpt-4.1-mini", retries=1)
    summary = b["invoices"].run(tool, into="parsed", strict=True).summary

    by_id = {
        r[0]: (r[1], r[2], r[3])
        for r in b.sql(
            "SELECT i.id, s.tokens_in, s.tokens_out, s.cost "
            "FROM invoices i JOIN parsed_status s ON s.unit_ref = i.unit_ref ORDER BY i.id"
        ).fetchall()
    }
    assert by_id[1] == (100, 20, 0.0005)
    assert by_id[2] == (200, 30, 0.0015)
    assert by_id[3] == (200, 30, 0.003)   # exact Decimal sum avoids 0.0030000000000000005
    assert summary.cost == 0.005
    assert summary.usage == {
        "openrouter/openai/gpt-4.1-mini": {"tokens_in": 500, "tokens_out": 80, "cost": 0.005},
    }


def test_litellm_cost_extraction_shapes_and_no_price_table_fallback(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table("invoices", pa.table({"id": [1, 2, 3, 4], "body": ["attr", "extra", "dict", "missing"]}), key="id")
    seen_kwargs: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Any:
        seen_kwargs.append(dict(kwargs))
        body = kwargs["messages"][1]["content"]
        if "attr" in body:
            return _completion(GOOD, 10, 5, cost=0.001, usage_kind="attr")
        if "extra" in body:
            return _completion(GOOD, 10, 5, cost=0.002, usage_kind="model_extra")
        if "dict" in body:
            return _completion(GOOD, 10, 5, cost=0.0, usage_kind="dict")
        # No usage.cost, even with a LiteLLM _hidden_params response_cost: must stay NULL
        return _completion(GOOD, 10, 5, cost=None, hidden_params={"response_cost": 0.99})

    def fail_completion_cost(*args: Any, **kwargs: Any) -> float:
        raise AssertionError("completion_cost must never be called")

    monkeypatch.setitem(
        sys.modules,
        "litellm",
        types.SimpleNamespace(completion=fake_completion, completion_cost=fail_completion_cost),
    )

    tool_or = laceleaf_tools.extract(schema=InvoiceRecord, source="body", model="openrouter/openai/gpt-4.1-mini")
    summary_or = b["invoices"].run(tool_or, into="parsed_or", strict=True).summary
    assert all(kw.get("extra_body") == {"usage": {"include": True}} for kw in seen_kwargs)
    by_id = {
        r[0]: r[1]
        for r in b.sql(
            "SELECT i.id, s.cost FROM invoices i JOIN parsed_or_status s ON s.unit_ref = i.unit_ref ORDER BY i.id"
        ).fetchall()
    }
    assert by_id == {1: 0.001, 2: 0.002, 3: 0.0, 4: None}
    assert summary_or.cost == 0.003

    # Non-OpenRouter model must NOT receive OpenRouter extra_body
    seen_kwargs.clear()
    tool_oai = laceleaf_tools.extract(schema=InvoiceRecord, source="body", model="openai/gpt-4.1-mini")
    b["invoices"].filter("id = 4").run(tool_oai, into="parsed_oai", strict=True)
    assert len(seen_kwargs) == 1
    assert "extra_body" not in seen_kwargs[0]
    assert b.sql("SELECT cost FROM parsed_oai_status").fetchone() == (None,)


def test_litellm_embed_openrouter_requests_and_records_cost(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table("notes", pa.table({"id": [1, 2], "text": ["alpha", "beta"]}), key="id")
    seen_kwargs: list[dict[str, Any]] = []

    def fake_embedding(**kwargs: Any) -> Any:
        seen_kwargs.append(dict(kwargs))
        n = len(kwargs["input"])
        return types.SimpleNamespace(
            data=[{"embedding": [0.1, 0.2]} for _ in range(n)],
            usage=types.SimpleNamespace(prompt_tokens=n * 4, completion_tokens=0, total_tokens=n * 4, cost=0.0004 * n),
        )

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(embedding=fake_embedding))
    summary_or = b["notes"].run(
        laceleaf_tools.embed(model="openrouter/openai/text-embedding-3-small", batch=None),
        into="vecs_or",
        strict=True,
    ).summary
    assert len(seen_kwargs) == 2
    assert all(kw.get("extra_body") == {"usage": {"include": True}} for kw in seen_kwargs)
    assert summary_or.cost == 0.0008
    assert sorted(r[0] for r in b.sql("SELECT cost FROM vecs_or_status").fetchall()) == [0.0004, 0.0004]

    seen_kwargs.clear()
    b["notes"].run(laceleaf_tools.embed(model="openai/text-embedding-3-small"), into="vecs_oai", strict=True)
    assert len(seen_kwargs) == 1
    assert "extra_body" not in seen_kwargs[0]


def test_report_usage_and_max_cost_reject_invalid_values(b: laceleaf.Bucket) -> None:
    b.add_table("items", pa.table({"id": [1, 2], "grp": ["a", "a"]}), key="id")

    @laceleaf.tool(columns={"v": int})
    def noop(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": row["id"]}

    @laceleaf.tool(columns={"n": int}, input="selection")
    def sel_noop(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(sel)}

    bad_values: list[Any] = [True, False, -0.01, -1, float("nan"), float("inf"), float("-inf"), "0.5"]
    for bad in bad_values:
        with pytest.raises(laceleaf.LaceleafError) as exc:
            laceleaf.report_usage("m", cost=bad)
        assert exc.value.code == "invalid_argument"

        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.run(noop, over="items", into="out", max_cost=bad)
        assert exc.value.code == "invalid_argument"

        with pytest.raises(laceleaf.LaceleafError) as exc:
            b["items"].run(noop, max_cost=bad)
        assert exc.value.code == "invalid_argument"

        with pytest.raises(laceleaf.LaceleafError) as exc:
            b["items"].per("grp").run(sel_noop, into="out_g", max_cost=bad)
        assert exc.value.code == "invalid_argument"


def test_max_cost_serial_stops_and_resumes_and_handles_decimal_boundary(b: laceleaf.Bucket) -> None:
    called: list[int] = []

    @laceleaf.tool(columns={"v": int})
    def priced(row: laceleaf.Row) -> dict[str, Any]:
        called.append(row["id"])
        laceleaf.report_usage("openrouter/m", tokens_in=10, cost=0.1)
        return {"v": row["id"]}

    b.add_table("items", pa.table({"id": list(range(1, 13))}), key="id")

    # 10 * 0.1 == 1.0 exactly (would drift to 0.9999999999999999 under naive float +=)
    s1 = b["items"].run(priced, into="out", max_cost=1.0, strict=True).summary
    assert len(called) == 10
    assert s1.processed == 10
    assert s1.cost == 1.0
    assert s1.cost_limit_reached is True
    assert any("max_cost" in n for n in s1.notices)
    assert b.sql("SELECT count(*) FROM out").fetchone() == (10,)

    # Subsequent run reuses the 10 completed units (0 cost) and finishes the remaining 2
    s2 = b["items"].run(priced, into="out", max_cost=1.0, strict=True).summary
    assert len(called) == 12
    assert s2.reused == 10
    assert s2.processed == 2
    assert s2.cost == 0.2
    assert s2.cost_limit_reached is False
    assert not any("max_cost" in n for n in s2.notices)
    assert b.sql("SELECT count(*) FROM out").fetchone() == (12,)


def test_max_cost_parallel_lets_in_flight_finish_and_stops_new_units(b: laceleaf.Bucket) -> None:
    barrier = threading.Barrier(4, timeout=5.0)
    called: list[int] = []
    lock = threading.Lock()

    @laceleaf.tool(columns={"v": int})
    def wave(row: laceleaf.Row) -> dict[str, Any]:
        with lock:
            called.append(row["id"])
            idx = len(called)
        if idx <= 4:
            barrier.wait()
        laceleaf.report_usage("openrouter/m", tokens_in=5, cost=0.05)
        return {"v": row["id"]}

    b.add_table("items", pa.table({"id": list(range(1, 11))}), key="id")
    s1 = b["items"].run(wave, into="out", parallel=4, max_cost=0.05, strict=True).summary

    assert s1.processed == 4
    assert len(called) == 4
    assert s1.cost == 0.2
    assert s1.cost_limit_reached is True
    assert any("max_cost" in n for n in s1.notices)
    assert b.sql("SELECT count(*) FROM out").fetchone() == (4,)

    # Resume remaining 6 units with no cap
    s2 = b["items"].run(wave, into="out", parallel=4, strict=True).summary
    assert s2.reused == 4
    assert s2.processed == 6
    assert s2.cost == 0.3
    assert s2.cost_limit_reached is False
    assert b.sql("SELECT count(*) FROM out").fetchone() == (10,)


def test_max_cost_none_vs_zero_cost_semantics(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"v": int})
    def no_cost(row: laceleaf.Row) -> dict[str, Any]:
        laceleaf.report_usage("local/m", tokens_in=10)
        return {"v": row["id"]}

    @laceleaf.tool(columns={"v": int})
    def zero_cost(row: laceleaf.Row) -> dict[str, Any]:
        laceleaf.report_usage("openrouter/free", tokens_in=10, cost=0.0)
        return {"v": row["id"]}

    b.add_table("items", pa.table({"id": [1, 2, 3]}), key="id")

    # None cost never trips max_cost=0.0
    s_none = b["items"].run(no_cost, into="out_none", max_cost=0.0, strict=True).summary
    assert s_none.processed == 3
    assert s_none.cost is None
    assert s_none.cost_limit_reached is False

    # Explicit 0.0 reported cost satisfies 0.0 >= 0.0 and stops scheduling after unit 1
    s_zero = b["items"].run(zero_cost, into="out_zero", max_cost=0.0, strict=True).summary
    assert s_zero.processed == 1
    assert s_zero.cost == 0.0
    assert s_zero.cost_limit_reached is True


def test_max_cost_across_entry_points_and_preview_promotion(b: laceleaf.Bucket) -> None:
    @laceleaf.tool(columns={"v": int})
    def priced(row: laceleaf.Row) -> dict[str, Any]:
        laceleaf.report_usage("openrouter/m", cost=0.02)
        return {"v": row["id"]}

    @laceleaf.tool(columns={"cnt": int}, input="selection")
    def priced_group(sel: laceleaf.Selection) -> dict[str, Any]:
        laceleaf.report_usage("openrouter/m", cost=0.03)
        return {"cnt": len(sel)}

    b.add_table("items", pa.table({"id": [1, 2, 3, 4], "grp": ["a", "b", "c", "d"]}), key="id")
    b.save_view("items_view", "SELECT * FROM items ORDER BY id")

    # View.run (saved view Relation)
    s_view = b["items_view"].run(priced, into="from_view", max_cost=0.04, strict=True).summary
    assert s_view.processed == 2
    assert s_view.cost == 0.04
    assert s_view.cost_limit_reached is True

    # Bucket.run
    s_bucket = b.run(priced, over="items", into="from_bucket", max_cost=0.02, strict=True).summary
    assert s_bucket.processed == 1
    assert s_bucket.cost == 0.02
    assert s_bucket.cost_limit_reached is True

    # Groups.run (Selection tool via per().run)
    s_groups = b["items"].per("grp").run(priced_group, into="from_groups", max_cost=0.05, strict=True).summary
    assert s_groups.processed == 2
    assert s_groups.cost == 0.06
    assert s_groups.cost_limit_reached is True

    # Unsaved Preview + promotion (fresh tool so preview caches units 1 & 2 rather than reusing earlier layers)
    @laceleaf.tool(columns={"v": int})
    def priced_preview(row: laceleaf.Row) -> dict[str, Any]:
        laceleaf.report_usage("openrouter/m", cost=0.02)
        return {"v": row["id"] * 10}

    preview = b["items"].run(priced_preview, max_cost=0.04)
    assert preview.processed == 2
    assert preview.cost == 0.04
    assert preview.cost_limit_reached is True
    assert preview.summary.cost == 0.04
    assert preview.summary.cost_limit_reached is True
    assert "cost: $0.04" in str(preview)

    saved = b["items"].run(priced_preview, into="from_preview", max_cost=0.02, strict=True).summary
    # 2 units promoted from preview (0 new spend) + 1 newly run unit ($0.02 >= $0.02)
    assert saved.reused_from_preview == 2
    assert saved.processed == 1
    assert saved.cost == 0.02
    assert saved.cost_limit_reached is True
    assert sorted(r[0] for r in b.sql("SELECT cost FROM from_preview_status").fetchall()) == [0.02, 0.02, 0.02]


def test_failed_unit_and_accept_changes_preserve_cost(b: laceleaf.Bucket, tmp_path: Path) -> None:
    @laceleaf.tool(columns={"word": str})
    def tag_file(f: laceleaf.File) -> dict[str, Any]:
        laceleaf.report_usage("openrouter/m", tokens_in=5, cost=0.007)
        if f.file == "bad.txt":
            raise RuntimeError("boom")
        return {"word": Path(f.path).read_text().strip()}

    p_ok = tmp_path / "ok.txt"
    p_bad = tmp_path / "bad.txt"
    p_ok.write_text("hello")
    p_bad.write_text("oops")
    b.add_files("docs", {"ok.txt": p_ok, "bad.txt": p_bad})

    s1 = b["docs"].run(tag_file, into="tagged").summary
    assert s1.with_results == 1
    assert s1.failed == 1
    assert s1.cost == 0.014
    rows = {r[0]: (r[1], r[2]) for r in b.sql("SELECT file, state, cost FROM tagged_status").fetchall()}
    assert rows["ok.txt"] == ("done", 0.007)
    assert rows["bad.txt"] == ("failed", 0.007)

    # Update ok.txt and accept_changes -> cost is preserved on carried-forward status row
    p_ok.write_text("hello v2")
    b.add_files("docs", {"ok.txt": p_ok})
    acc = b.accept_changes("tagged", files="ok.txt", reason="minor typo")
    assert acc.accepted == 1
    assert b.sql("SELECT cost FROM tagged_status WHERE file = 'ok.txt'").fetchone() == (0.007,)


def test_cli_run_supports_max_cost(tmp_path: Path) -> None:
    from laceleaf import cli

    bucket_path = tmp_path / "story.bucket"
    script_path = tmp_path / "paid_tool.py"
    script_path.write_text(
        "import laceleaf\n"
        "@laceleaf.tool(columns={'v': int})\n"
        "def run_paid(row):\n"
        "    laceleaf.report_usage('openrouter/m', tokens_in=10, cost=0.02)\n"
        "    return {'v': row['id']}\n"
    )
    with laceleaf.open(bucket_path, create=True) as b:
        b.add_table("items", pa.table({"id": [1, 2, 3, 4]}), key="id")

    rc = cli.main(
        ["run", str(bucket_path), f"{script_path}:run_paid", "--over", "items", "--into", "out", "--max-cost", "0.04"]
    )
    assert rc == 0
    with laceleaf.open(bucket_path) as b:
        assert b.sql("SELECT count(*), sum(cost) FROM out_status").fetchone() == (2, pytest.approx(0.04))


def test_real_litellm_usage_object_and_multi_model_summary(b: laceleaf.Bucket) -> None:
    litellm = pytest.importorskip("litellm")
    from laceleaf_tools._common._llm import report_response

    @laceleaf.tool(columns={"v": int})
    def multi(row: laceleaf.Row) -> dict[str, Any]:
        resp = types.SimpleNamespace(
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=0.00125)
        )
        report_response("openrouter/model-a", resp)
        laceleaf.report_usage("paid/judge", cost=0.002)
        laceleaf.report_usage("local/helper", tokens_in=4)
        return {"v": row["id"]}

    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    summary = b["items"].run(multi, into="out", strict=True).summary
    assert summary.cost == 0.0065
    assert summary.usage == {
        "openrouter/model-a": {"tokens_in": 20, "tokens_out": 10, "cost": 0.0025},
        "paid/judge": {"cost": 0.004},
        "local/helper": {"tokens_in": 8},
    }
    lines = str(summary).splitlines()
    assert "tokens: 20 in, 10 out (openrouter/model-a); 8 in (local/helper)" in lines
    assert "cost: $0.0065" in lines


def test_bisected_batch_sums_cost_and_respects_max_cost(b: laceleaf.Bucket) -> None:
    calls: list[int] = []

    @laceleaf.tool(columns={"doubled": int})
    def picky(batch: laceleaf.Batch) -> list[Any]:
        calls.append(len(batch))
        for u in batch:
            laceleaf.report_usage("openrouter/m", tokens_in=10, cost=0.01, unit=u)
        if len(batch) > 1:
            raise RuntimeError("split me")
        return [u.result(doubled=u["id"] * 2) for u in batch]

    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    # Batch of 2 fails ($0.02), then first half of 1 succeeds ($0.01 -> total $0.03 >= $0.03), second half never runs
    summary = b.run(picky, over="items", into="batched", batch=2, max_cost=0.03).summary
    assert calls == [2, 1]
    assert summary.processed == 1
    assert summary.cost == 0.03
    assert summary.cost_limit_reached is True
    assert b.sql("SELECT count(*), sum(cost) FROM batched_status").fetchone() == (1, pytest.approx(0.02))


@pytest.mark.parametrize("saved", [True, False])
def test_max_cost_parallel_closes_admission_immediately_on_report_usage(b: laceleaf.Bucket, saved: bool) -> None:
    b.add_table("items", pa.table({"id": [1, 2, 3, 4]}), key="id")
    both_started = threading.Barrier(2, timeout=5.0)
    ev1, ev2, unit2_done = threading.Event(), threading.Event(), threading.Event()
    started: list[int] = []
    lock = threading.Lock()

    def release_unit1() -> None:
        if unit2_done.wait(5.0):
            time.sleep(0.05)   # let the pool wake from unit 2 finishing while unit 1 is still in flight
        ev2.set()

    @laceleaf.tool(columns={"v": int})
    def gated(row: laceleaf.Row) -> dict[str, Any]:
        uid = row["id"]
        with lock:
            started.append(uid)
        if uid in (1, 2):
            both_started.wait()
        if uid == 1:
            laceleaf.report_usage("openrouter/m", tokens_in=10, tokens_out=5, cost=1.0)
            ev1.set()
            assert ev2.wait(5.0)
        elif uid == 2:
            assert ev1.wait(5.0)
            laceleaf.report_usage("openrouter/m", tokens_in=4)
            unit2_done.set()
        return {"v": uid}

    helper = threading.Thread(target=release_unit1)
    helper.start()
    try:
        into = "out_immediate" if saved else None
        summary = b["items"].order("id").run(gated, into=into, parallel=2, max_cost=1.0, strict=True).summary
    finally:
        ev2.set()
        helper.join(5.0)

    assert sorted(started) == [1, 2]
    assert summary.processed == 2
    assert summary.cost == 1.0
    assert summary.cost_limit_reached is True
    assert summary.usage == {"openrouter/m": {"tokens_in": 14, "tokens_out": 5, "cost": 1.0}}
    if saved:
        by_id = {
            r[0]: (r[1], r[2], r[3])
            for r in b.sql(
                "SELECT i.id, s.tokens_in, s.tokens_out, s.cost "
                "FROM items i JOIN out_immediate_status s ON s.unit_ref = i.unit_ref ORDER BY i.id"
            ).fetchall()
        }
        assert by_id == {1: (10, 5, 1.0), 2: (4, None, None)}


@pytest.mark.parametrize("attributed", [True, False])
@pytest.mark.parametrize("saved", [True, False])
def test_batch_hitting_max_cost_then_raising_surfaces_error_without_bisecting(
    b: laceleaf.Bucket, attributed: bool, saved: bool
) -> None:
    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    calls: list[int] = []

    @laceleaf.tool(columns={"v": int})
    def bad_batch(batch: laceleaf.Batch) -> list[Any]:
        calls.append(len(batch))
        if attributed:
            for u in batch:
                laceleaf.report_usage("openrouter/m", tokens_in=10, cost=0.01, unit=u)
        else:
            laceleaf.report_usage("openrouter/m", tokens_in=20, cost=0.02)
        raise RuntimeError("bad provider output")

    strict_into = "out_batch_strict" if saved else None
    with pytest.raises(laceleaf.LaceleafError, match="bad provider output"):
        b["items"].order("id").run(bad_batch, into=strict_into, batch=2, max_cost=0.02, strict=True)
    assert calls == [2]
    if saved:
        rows = b.sql("SELECT state, message, cost FROM out_batch_strict_status").fetchall()
        assert len(rows) == 1 and rows[0][0] == "failed" and "bad provider output" in rows[0][1]
        assert rows[0][2] == (0.01 if attributed else None)

    calls.clear()
    nonstrict_into = "out_batch_nonstrict" if saved else None
    summary = b["items"].order("id").run(
        bad_batch, into=nonstrict_into, batch=2, max_cost=0.02, strict=False
    ).summary
    assert calls == [2]
    assert (summary.processed, summary.failed, summary.cost, summary.cost_limit_reached) == (2, 2, 0.02, True)
    assert len(summary.failures) == 2 and all("bad provider output" in msg for _, msg in summary.failures)
    assert summary.usage == {"openrouter/m": {"tokens_in": 20, "cost": 0.02}}
    if saved:
        rows = b.sql("SELECT state, message, cost FROM out_batch_nonstrict_status ORDER BY unit_ref").fetchall()
        assert len(rows) == 2 and all(r[0] == "failed" and "bad provider output" in r[1] for r in rows)
        assert [r[2] for r in rows] == ([0.01, 0.01] if attributed else [None, None])


@pytest.mark.parametrize("saved", [True, False])
def test_single_unit_hitting_max_cost_then_raising_surfaces_error_and_stops(
    b: laceleaf.Bucket, saved: bool
) -> None:
    b.add_table("items", pa.table({"id": [1, 2]}), key="id")
    called: list[int] = []

    @laceleaf.tool(columns={"v": int})
    def bad_single(row: laceleaf.Row) -> dict[str, Any]:
        called.append(row["id"])
        laceleaf.report_usage("openrouter/m", tokens_in=10, cost=0.02)
        raise RuntimeError("bad provider output")

    strict_into = "out_single_strict" if saved else None
    with pytest.raises(laceleaf.LaceleafError, match="bad provider output"):
        b["items"].order("id").run(bad_single, into=strict_into, max_cost=0.02, strict=True)
    assert called == [1]
    if saved:
        assert b.sql("SELECT state, message, cost FROM out_single_strict_status").fetchall() == [
            ("failed", "bad provider output", 0.02)
        ]

    called.clear()
    nonstrict_into = "out_single_nonstrict" if saved else None
    summary = b["items"].order("id").run(bad_single, into=nonstrict_into, max_cost=0.02, strict=False).summary
    assert called == [1]
    assert (summary.processed, summary.failed, summary.cost, summary.cost_limit_reached) == (1, 1, 0.02, True)
    assert len(summary.failures) == 1 and "bad provider output" in summary.failures[0][1]
    if saved:
        assert b.sql("SELECT state, message, cost FROM out_single_nonstrict_status").fetchall() == [
            ("failed", "bad provider output", 0.02)
        ]
