"""Tests for JSON-safe `.to_dict()` serializers on Plan, RecipePlan, RefreshPlan, RunProgress, and Summary."""
from __future__ import annotations

import dataclasses
import json
import pydoc
from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf import LaceleafError, RunProgress, ui
from laceleaf.pipeline.plan import Plan
from laceleaf.pipeline.refresh import RecipePlan, RefreshPlan

NODE = "/usr/bin/node"
ASSETS = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
needs_node = pytest.mark.skipif(not Path(NODE).exists(), reason="node not installed")


def _json_roundtrip(data: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(data)
    decoded: dict[str, Any] = json.loads(encoded)
    assert decoded == data
    return decoded


def _seed_two_files(tmp_path: Path, b: laceleaf.Bucket) -> None:
    src = tmp_path / "docs"
    src.mkdir()
    (src / "good.txt").write_text("alpha report", encoding="utf-8")
    (src / "bad.txt").write_text("FAIL trigger", encoding="utf-8")
    b.add_files("files", [src / "good.txt", src / "bad.txt"], root=src)


@laceleaf.tool(columns={"word_count": int}, paid=True)
def _count_words(file: laceleaf.File, *, mode: str = "v1") -> dict[str, int]:
    text = Path(file.path).read_text(encoding="utf-8")
    if "FAIL" in text:
        raise LaceleafError("parse_error", f"cannot parse {file.file}")
    laceleaf.report_usage("demo/model", 50, 10, cost=0.004, unit=file)
    return {"word_count": len(text.split()) + (0 if mode == "v1" else 10)}


def test_plan_to_dict_initial_scoped_frozenset_rerun_and_preview(tmp_path: Path, b: laceleaf.Bucket) -> None:
    _seed_two_files(tmp_path, b)

    initial_plan = b.plan(_count_words(mode="v1"), over="files", into="counts")
    assert isinstance(initial_plan, Plan)
    plan_dict = _json_roundtrip(initial_plan.to_dict())
    assert set(plan_dict) == {
        "layer",
        "grain",
        "to_run",
        "rerun",
        "reused",
        "waiting",
        "to_remove",
        "reused_from_preview",
        "paid",
        "paid_calls",
        "batch",
        "notices",
    }
    assert plan_dict["layer"] == "counts"
    assert plan_dict["to_run"] == 2
    assert plan_dict["paid"] is True
    assert plan_dict["paid_calls"] == 2
    assert plan_dict["batch"] is None

    # Defensive copy: mutating returned dict never mutates Plan.
    plan_dict["notices"].append("mutated")
    plan_dict["rerun"]["injected"] = 99
    assert initial_plan.notices == []
    assert initial_plan.rerun == {}

    # Run v1, then plan v2 over a saved view so `run_refs` (frozenset) and `rerun` are non-empty.
    b.run(_count_words(mode="v1"), over="files", into="counts")
    b.save_view("all_files", "SELECT * FROM files")
    rerun_plan = b.plan(_count_words(mode="v2"), over="all_files", into="counts")
    assert isinstance(rerun_plan, Plan)
    assert len(rerun_plan.run_refs) == 2
    assert rerun_plan.rerun

    with pytest.raises(TypeError, match="frozenset"):
        json.dumps(dataclasses.asdict(rerun_plan))

    rerun_dict = _json_roundtrip(rerun_plan.to_dict())
    assert rerun_dict["to_run"] == 2
    assert rerun_dict["rerun"] == dict(rerun_plan.rerun)
    assert "run_refs" not in rerun_dict

    # Preview run populates session cache so promoted plan reports `reused_from_preview`.
    preview = b.run(_count_words(mode="v2"), over="files", into=None)
    preview_summary = _json_roundtrip(preview.summary.to_dict())
    assert preview_summary["layer"] == "(preview)"
    assert preview_summary["with_results"] == 1
    assert preview_summary["failed"] == 1

    promoted_plan = b.plan(_count_words(mode="v2"), over="files", into="counts")
    assert isinstance(promoted_plan, Plan)
    assert _json_roundtrip(promoted_plan.to_dict())["reused_from_preview"] == 1


def test_run_progress_and_summary_to_dict_with_partial_failure(tmp_path: Path, b: laceleaf.Bucket) -> None:
    _seed_two_files(tmp_path, b)

    progress_events: list[RunProgress] = []
    rel = b.run(_count_words(mode="v1"), over="files", into="counts", on_progress=progress_events.append)
    assert progress_events

    expected_progress_keys = {
        "layer",
        "total",
        "done",
        "processed",
        "with_results",
        "nothing_found",
        "failed",
        "reused",
        "waiting",
        "committed",
        "elapsed_s",
    }
    for snap in progress_events:
        snap_dict = _json_roundtrip(snap.to_dict())
        assert set(snap_dict) == expected_progress_keys
        assert snap_dict == dataclasses.asdict(snap)

    final_progress = progress_events[-1].to_dict()
    assert final_progress["layer"] == "counts"
    assert (final_progress["done"], final_progress["total"], final_progress["committed"]) == (2, 2, True)
    assert (final_progress["with_results"], final_progress["failed"]) == (1, 1)
    assert final_progress["elapsed_s"] >= 0.0

    summary = rel.summary
    summary_dict = _json_roundtrip(summary.to_dict())
    assert set(summary_dict) == {
        "layer",
        "processed",
        "with_results",
        "nothing_found",
        "failed",
        "reused",
        "waiting",
        "rerun",
        "removed",
        "dropped",
        "failures",
        "notices",
        "reused_from_preview",
        "usage",
        "cost",
        "cost_limit_reached",
        "stopped", "stop_reason",
    }
    assert (summary_dict["layer"], summary_dict["processed"], summary_dict["with_results"], summary_dict["failed"]) == (
        "counts",
        2,
        1,
        1,
    )
    assert summary_dict["cost"] == pytest.approx(0.004)
    assert summary_dict["cost_limit_reached"] is False
    assert summary_dict["usage"] == {"demo/model": {"tokens_in": 50, "tokens_out": 10, "cost": 0.004}}
    assert len(summary_dict["failures"]) == 1
    assert isinstance(summary_dict["failures"][0], list)
    assert "cannot parse bad.txt" in summary_dict["failures"][0][1]

    # Defensive copy on Summary.to_dict()
    summary_dict["failures"].append(["extra", "msg"])
    summary_dict["usage"]["demo/model"]["tokens_in"] = -1
    assert len(summary.failures) == 1
    assert summary.usage["demo/model"]["tokens_in"] == 50


def test_plan_paid_calls_with_batch_and_cost_limit_summary(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")

    @laceleaf.tool(columns={"v": int}, paid=True)
    def batch_paid(batch: laceleaf.Batch) -> list[laceleaf.Result]:
        out: list[laceleaf.Result] = []
        for u in batch:
            laceleaf.report_usage("demo/model", 10, 5, cost=0.05, unit=u)
            assert isinstance(u, laceleaf.Row)
            out.append(u.result(v=int(u["id"])))
        return out

    plan = b.plan(batch_paid, over="items", into="batched", batch=2)
    assert isinstance(plan, Plan)
    plan_dict = _json_roundtrip(plan.to_dict())
    assert (plan_dict["to_run"], plan_dict["batch"], plan_dict["paid"], plan_dict["paid_calls"]) == (3, 2, True, 2)

    @laceleaf.tool(columns={"v": int}, paid=True)
    def pricey(row: laceleaf.Row) -> dict[str, int]:
        laceleaf.report_usage("demo/model", 100, 20, cost=0.05, unit=row)
        return {"v": int(row["id"])}

    rel = b.run(pricey, over="items", into="capped", max_cost=0.05)
    summary_dict = _json_roundtrip(rel.summary.to_dict())
    assert summary_dict["cost_limit_reached"] is True
    assert summary_dict["stopped"] is True and summary_dict["stop_reason"] == "max_cost reached"
    assert summary_dict["cost"] == pytest.approx(0.05)


def test_refresh_plan_and_recipe_plan_to_dict(tmp_path: Path, b: laceleaf.Bucket) -> None:
    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.txt").write_text("hello world", encoding="utf-8")
    (src / "b.txt").write_text("second file", encoding="utf-8")
    b.add_files("files", [src / "a.txt", src / "b.txt"], root=src)

    @laceleaf.tool(columns={"text": str})
    def read_txt(file: laceleaf.File) -> dict[str, str]:
        return {"text": Path(file.path).read_text(encoding="utf-8")}

    @laceleaf.tool(columns={"upper": str}, paid=True)
    def shout(row: laceleaf.Row) -> dict[str, str]:
        return {"upper": str(row["text"]).upper()}

    b.define("raw_text", read_txt, over="files")
    b.define("shouted", shout, over="raw_text")

    rp = b.plan()
    assert isinstance(rp, RefreshPlan)
    rp_dict = _json_roundtrip(rp.to_dict())
    assert set(rp_dict) == {
        "layer",
        "grain",
        "to_run",
        "rerun",
        "reused",
        "waiting",
        "to_remove",
        "reused_from_preview",
        "paid",
        "paid_calls",
        "notices",
        "pending",
        "needs_tool",
        "stages",
    }
    assert (rp_dict["layer"], rp_dict["to_run"], rp_dict["paid"], rp_dict["paid_calls"]) == (
        "raw_text, shouted",
        2,
        True,
        None,
    )
    assert rp_dict["pending"] == ["shouted"]
    assert any("shouted: pending raw_text (paid)" in n for n in rp_dict["notices"])

    raw_stage = _json_roundtrip(rp["raw_text"].to_dict())
    assert (raw_stage["name"], raw_stage["state"], raw_stage["to_run"], raw_stage["paid_calls"]) == (
        "raw_text",
        "planned",
        2,
        0,
    )
    assert isinstance(raw_stage["plan"], dict) and "run_refs" not in raw_stage["plan"]

    shout_stage = _json_roundtrip(rp["shouted"].to_dict())
    assert (shout_stage["state"], shout_stage["pending"], shout_stage["paid"], shout_stage["paid_calls"]) == (
        "pending",
        "raw_text",
        True,
        None,
    )
    assert shout_stage["to_run"] is None and shout_stage["plan"] is None

    single_rp = b.plan("raw_text")
    assert isinstance(single_rp, RefreshPlan)
    single_dict = _json_roundtrip(single_rp.to_dict())
    assert single_dict["layer"] == "raw_text"
    assert single_dict["grain"] == rp["raw_text"].plan.grain  # type: ignore[union-attr]

    b.refresh()
    settled_rp = b.plan()
    assert isinstance(settled_rp, RefreshPlan)
    settled_dict = _json_roundtrip(settled_rp.to_dict())
    assert (settled_dict["to_run"], settled_dict["reused"], settled_dict["paid_calls"], settled_dict["pending"]) == (
        0,
        4,
        0,
        [],
    )


def test_refresh_plan_empty_and_needs_tool_to_dict() -> None:
    empty_dict = _json_roundtrip(RefreshPlan().to_dict())
    assert (empty_dict["layer"], empty_dict["to_run"], empty_dict["paid_calls"], empty_dict["stages"]) == (
        None,
        0,
        0,
        {},
    )

    missing_tool_rp = RefreshPlan({"orphan": RecipePlan("orphan", "_r_orphan", needs_tool=True)})
    missing_dict = _json_roundtrip(missing_tool_rp.to_dict())
    assert missing_dict["needs_tool"] == ["orphan"]
    assert missing_dict["paid_calls"] is None
    assert missing_dict["stages"]["orphan"]["state"] == "needs_tool"


@needs_node
def test_to_dict_shapes_accepted_by_laceleaf_run_panel_helpers(tmp_path: Path, b: laceleaf.Bucket) -> None:
    _seed_two_files(tmp_path, b)

    plan_dict = b.plan(_count_words(mode="v1"), over="files", into="out_layer").to_dict()
    snaps: list[dict[str, Any]] = []
    rel = b.run(
        _count_words(mode="v1"),
        over="files",
        into="out_layer",
        on_progress=lambda p: snaps.append(p.to_dict()),
    )
    summary_dict = rel.summary.to_dict()
    assert plan_dict["to_run"] == 2
    assert len(snaps) >= 1
    assert summary_dict["failed"] == 1
    assert any("cannot parse bad.txt" in str(f) for f in summary_dict["failures"])


def test_help_ui_ceiling() -> None:
    renderer = pydoc.plaintext  # type: ignore[attr-defined]
    ui_doc = pydoc.render_doc(ui, renderer=renderer)
    assert len(ui_doc.splitlines()) < 400


def test_revision_and_cite_columns_follow_visible_data(b):
    items = b.add_table("items", [{"id": 1, "v": "alpha"}], key="id")
    cite = b.core.cite(items.rows()[0]["unit_ref"], "alpha", field="v")
    b.core.write_keyed("notes", [{"id": 1, "cite": cite}], keys=["id"], cite_columns=["cite"])
    assert b["notes"].cite_columns == ("cite",)
    assert b["notes"].project("id").cite_columns == ()
    b.snapshot("before")
    revision = b.revision
    b.add_table("items", [{"id": 2, "v": "beta"}], key="id")
    assert b.revision > revision
    with laceleaf.open(b.path, snapshot="before") as old:
        assert old.revision == revision
