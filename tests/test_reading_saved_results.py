"""Saved results read back: a preview reuses them only while the source values match, also in a new process, and
`for_inputs()` picks the results of given rows."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pytest

import laceleaf


@laceleaf.tool(columns={"echo": str})
def echo(row):
    return {"echo": row["sample"]}


def _open(tmp_path: Path) -> laceleaf.Bucket:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("items", pa.table({"id": [1], "val": ["x"]}), key="id")
    return b


def _echo(result) -> list[str]:
    return [r["echo"] for r in result]


def test_preview_does_not_reuse_saved_result_after_source_change(tmp_path: Path) -> None:
    with _open(tmp_path) as b:
        b.sql("SELECT unit_ref, 'A' AS sample FROM items").run(echo, into="out")
        plan = b.sql("SELECT unit_ref, 'B' AS sample FROM items").plan(echo, into="out")
        preview = b.sql("SELECT unit_ref, 'B' AS sample FROM items").run(echo)
        assert _echo(preview) == ["B"]
        assert preview.summary.reused == 0
        assert plan.to_run == 1


def test_preview_does_not_reuse_earlier_preview_after_source_change(tmp_path: Path) -> None:
    with _open(tmp_path) as b:
        assert _echo(b.sql("SELECT unit_ref, 'A' AS sample FROM items").run(echo)) == ["A"]
        preview = b.sql("SELECT unit_ref, 'B' AS sample FROM items").run(echo)
        assert _echo(preview) == ["B"]
        assert preview.summary.reused == 0


def test_preview_reuses_saved_result_when_source_unchanged(tmp_path: Path) -> None:
    with _open(tmp_path) as b:
        b.sql("SELECT unit_ref, 'A' AS sample FROM items").run(echo, into="out")
        preview = b.sql("SELECT unit_ref, 'A' AS sample FROM items").run(echo)
        assert _echo(preview) == ["A"]
        assert preview.summary.reused == 1


def test_over_saved_view_name_and_unsaved_saved_layer_reuse(b):
    """Saved view names work directly in over='view_name', and unsaved .run() reuses compatible saved results."""
    b.add_table(
        "dispatches",
        [
            {"record_id": "D-1", "story": "Bridge contract signed"},
            {"record_id": "D-2", "story": "Empty weather note"},
            {"record_id": "D-3", "story": "New water contract"},
        ],
        key="record_id",
    )
    b.save_view(
        "first_two",
        "SELECT unit_ref, record_id, story FROM dispatches WHERE record_id IN ('D-1', 'D-2') ORDER BY record_id",
    )

    calls: list[str] = []

    @laceleaf.tool(columns={"tag": str})
    def tagger(row, *, mode="v1"):
        calls.append(row["record_id"])
        if "Empty" in row["story"]:
            return []
        return {"tag": f"{mode}:{row['record_id']}", "cite": row.cite(row["story"], field="story")}

    cfg = tagger(mode="v1")

    # 1. Passing saved view name directly as string `over="first_two"` works for plan and run.
    assert b.plan(cfg, over="first_two", into="tags").to_run == 2
    s1 = b.run(cfg, over="first_two", into="tags").summary
    assert s1.with_results == 1 and s1.nothing_found == 1 and sorted(calls) == ["D-1", "D-2"]

    # 2. Three-dispatch sample: D-1 (saved answer), D-2 (saved nothing_found), D-3 (new).
    #    Unsaved .run() reuses D-1 and D-2 from saved layer, makes EXACTLY 1 call (D-3), preserves sample order, and writes nothing!
    calls.clear()
    sample = b.sql("SELECT unit_ref, record_id FROM dispatches ORDER BY record_id DESC")  # D-3, D-2, D-1
    res = sample.run(cfg)
    assert calls == ["D-3"]
    assert res.reused == 2 and res.processed == 1
    assert [(r["record_id"], r["tag"]) for r in res] == [("D-3", "v1:D-3"), ("D-1", "v1:D-1")]
    assert isinstance(res[1]["cite"][0], laceleaf.Citation)
    # Bucket was NOT mutated by unsaved run (D-3 is not saved).
    assert b.sql("SELECT count(*) FROM tags").fetchone() == (1,)

    # 2b. run(..., reuse=False) bypasses saved results and runs all 3 live without mutating the bucket.
    calls.clear()
    res_live = sample.run(cfg, reuse=False)
    assert sorted(calls) == ["D-1", "D-2", "D-3"] and res_live.reused == 0
    assert b.sql("SELECT count(*) FROM tags").fetchone() == (1,)

    # 3. Editing settings gets a fresh unsaved run for all 3 units (no stale hits).
    calls.clear()
    res_v2 = sample.run(tagger(mode="v2"))
    assert sorted(calls) == ["D-1", "D-2", "D-3"]
    assert res_v2.reused == 0
    assert [(r["record_id"], r["tag"]) for r in res_v2] == [("D-3", "v2:D-3"), ("D-1", "v2:D-1")]


def test_restart_reuse_from_saved_layer_and_cold_fresh_process(tmp_path: Path) -> None:
    """A fresh process reuses matching current saved layer on unsaved .run(reuse=True), forces live on reuse=False, and runs cold after unsaved-only."""
    tool_mod = tmp_path / "restart_tool.py"
    tool_mod.write_text(
        "import laceleaf\n"
        "CALLS = []\n"
        "@laceleaf.tool(columns={'val': str})\n"
        "def extract_item(row, *, prompt='v1'):\n"
        "    CALLS.append(row['id'])\n"
        "    return {'val': f'{prompt}:{row[\"txt\"]}', 'cite': row.cite(row['txt'], field='txt')}\n",
        encoding="utf-8",
    )

    bucket_saved = tmp_path / "b_saved"
    bucket_unsaved = tmp_path / "b_unsaved"

    # Process 1: save into bucket_saved, and run unsaved-only on bucket_unsaved
    p1_script = f"""
import sys, pyarrow as pa, laceleaf
sys.path.insert(0, {str(tmp_path)!r})
import restart_tool
with laceleaf.open({str(bucket_saved)!r}, create=True) as b:
    items = b.add_table("items", pa.table({{"id": [1, 2], "txt": ["alpha", "beta"]}}), key="id")
    saved = items.run(restart_tool.extract_item(prompt="v1"), into="extracted")
    assert saved.summary.processed == 2
with laceleaf.open({str(bucket_unsaved)!r}, create=True) as b:
    items = b.add_table("items", pa.table({{"id": [1, 2], "txt": ["alpha", "beta"]}}), key="id")
    res = items.filter("id = 1").run(restart_tool.extract_item(prompt="v1"))
    assert res.processed == 1 and "extracted" not in b.names()
"""
    r1 = subprocess.run([sys.executable, "-c", p1_script], check=True, capture_output=True, text=True)
    assert r1.returncode == 0

    # Process 2: fresh interpreter verifies restart reuse on bucket_saved AND cold run on bucket_unsaved
    p2_script = f"""
import json, sys, laceleaf
sys.path.insert(0, {str(tmp_path)!r})
import restart_tool
out = {{}}
with laceleaf.open({str(bucket_saved)!r}) as b:
    one = b["items"].filter("id = 1")
    res_reused = one.run(restart_tool.extract_item(prompt="v1"))
    out["saved_reused"] = (res_reused.processed, res_reused.reused, len(restart_tool.CALLS), res_reused.rows[0]["val"])
    res_live = one.run(restart_tool.extract_item(prompt="v1"), reuse=False)
    out["saved_live"] = (res_live.processed, res_live.reused, len(restart_tool.CALLS))
restart_tool.CALLS.clear()
with laceleaf.open({str(bucket_unsaved)!r}) as b:
    one = b["items"].filter("id = 1")
    res_cold = one.run(restart_tool.extract_item(prompt="v1"))
    out["unsaved_cold"] = (res_cold.processed, res_cold.reused, len(restart_tool.CALLS))
print(json.dumps(out))
"""
    r2 = subprocess.run([sys.executable, "-c", p2_script], check=True, capture_output=True, text=True)
    got = json.loads(r2.stdout.strip())
    assert got["saved_reused"] == [0, 1, 0, "v1:alpha"]
    assert got["saved_live"] == [1, 0, 1]
    assert got["unsaved_cold"] == [1, 0, 1]


@laceleaf.tool(columns={"value": str})
def amounts(row):
    return [{"value": row["memo"], "cite": row.cite(row["memo"], field="memo", label="amount")}] * 2


def test_for_inputs_picks_the_results_of_the_given_rows(b):
    b.add_table("payments", [{"memo": "first"}, {"memo": "second"}], key="memo")
    source = b["payments"]
    first = source.filter("memo = 'first'")
    second = source.filter("memo = 'second'")
    first.run(amounts, into="amounts")
    second.run(amounts, into="amounts")
    layer = second.run(amounts, into="amounts")
    assert layer.summary.reused == 1
    assert len(layer.fetchall()) == 4
    picked = layer.for_inputs(second.union(second))
    assert picked.project("value").fetchall() == [("second",), ("second",)]
    assert layer.for_inputs(source.limit(0)).fetchall() == []
    ref = picked.project("unit_ref").fetchone()[0]
    result = layer.filter("unit_ref = ?", params=[ref])
    evidence = result.evidence.filter("label = ?", params=["amount"]).rows()
    assert [entry["cite"].quote for entry in evidence] == ["second"]
    with pytest.raises(laceleaf.LaceleafError, match="input_unit_ref"):
        source.for_inputs(second)
    with pytest.raises(laceleaf.LaceleafError, match="unit_ref"):
        layer.for_inputs(second.project("memo"))


def test_results_for_inputs_checks_bucket_identity(b, tmp_path):
    b.add_table("payments", [{"memo": "first"}], key="memo")
    saved = b["payments"].run(amounts, into="amounts")
    with laceleaf.open(b.path) as reopened:
        assert len(saved.for_inputs(reopened["payments"]).fetchall()) == 2
    with laceleaf.open(tmp_path / "different", create=True) as other:
        other.add_table("payments", [{"memo": "wrong"}], key="memo")
        with pytest.raises(laceleaf.LaceleafError, match="same bucket"):
            saved.for_inputs(other["payments"])
