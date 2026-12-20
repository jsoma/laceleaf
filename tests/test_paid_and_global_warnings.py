"""RED/GREEN tests for @laceleaf.tool(paid=True), plan paid-call reporting, and tracked-global mutation warnings."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import found_fields
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.core.spec import Tool, is_paid
from laceleaf_tools.extraction.extract import register_extractor, unregister_extractor


def _load_module(folder: Path, mod_name: str, source: str) -> Any:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{mod_name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def _user_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


# ---- Gap 6: @laceleaf.tool(paid=True) & plan paid-call reporting -----------------------


def test_paid_validation_and_metadata_forwarding() -> None:
    for bad in ("yes", 1, 0, None, []):
        with pytest.raises(laceleaf.LaceleafError) as exc_info:
            @laceleaf.tool(columns={"out": str}, paid=bad)  # type: ignore[arg-type]
            def _bad_tool(row: laceleaf.Row) -> dict[str, str]:
                return {"out": str(row["id"])}

        assert exc_info.value.code == "invalid_argument"
        assert "paid" in str(exc_info.value)

    @laceleaf.tool(columns={"out": str}, paid=True)
    def paid_fn(row: laceleaf.Row, prefix: str = "x") -> dict[str, str]:
        return {"out": f"{prefix}:{row['id']}"}

    @laceleaf.tool(columns={"out": str})
    def free_fn(row: laceleaf.Row, prefix: str = "x") -> dict[str, str]:
        return {"out": f"{prefix}:{row['id']}"}

    cfg_paid = paid_fn(prefix="y")
    cfg_free = free_fn(prefix="y")

    from laceleaf.core.spec import is_paid

    assert paid_fn.paid is True
    assert free_fn.paid is False
    assert cfg_paid.paid is True
    assert cfg_free.paid is False
    assert is_paid(paid_fn) is True
    assert is_paid(cfg_paid) is True
    assert is_paid(free_fn) is False
    assert is_paid(cfg_free) is False
    assert Tool(paid_fn).paid is True
    assert Tool(cfg_paid.fn, cfg_paid.columns, cfg_paid.settings).paid is True
    assert Tool(free_fn).paid is False


def test_plan_paid_calls_on_relation(b: laceleaf.Bucket) -> None:
    b.add_table("episodes", pa.table({"id": [1, 2], "title": ["Alpha", "Beta"]}), key="id")

    @laceleaf.tool(columns={"clean": str})
    def clean_ep(row: laceleaf.Row) -> dict[str, str]:
        return {"clean": row["title"].lower()}

    @laceleaf.tool(columns={"note": str}, paid=True)
    def make_note(row: laceleaf.Row) -> dict[str, str]:
        return {"note": row["title"].upper()}

    # Direct relation plan: paid tool with 2 units (unsaved and saved)
    p_mem = b["episodes"].plan(make_note)
    assert p_mem.paid is True
    assert p_mem.paid_calls == 2
    assert "2 to run (2 paid calls)" in str(p_mem)

    p_saved = b["episodes"].plan(make_note, into="direct_notes")
    assert p_saved.paid is True
    assert p_saved.paid_calls == 2
    assert "2 to run (2 paid calls)" in str(p_saved)

    # Free tool plan: unchanged, zero noise
    p_free = b["episodes"].plan(clean_ep, into="direct_clean")
    assert p_free.paid is False
    assert p_free.paid_calls == 0
    assert "paid" not in str(p_free)

    # Singular paid call (1 unit)
    p_one = b["episodes"].filter("id = 1").plan(make_note, into="direct_notes")
    assert p_one.paid is True
    assert p_one.paid_calls == 1
    assert "1 to run (1 paid call)" in str(p_one)

    # After running all units, paid_calls == 0 and output has zero paid noise
    b["episodes"].run(make_note, into="direct_notes")
    p_reused = b["episodes"].plan(make_note, into="direct_notes")
    assert p_reused.paid is True
    assert p_reused.paid_calls == 0
    assert "paid" not in str(p_reused)
    assert "2 reused" in str(p_reused)


def test_plan_paid_calls_on_recipes(b: laceleaf.Bucket) -> None:
    b.add_table("episodes", pa.table({"id": [1, 2], "title": ["Alpha", "Beta"]}), key="id")

    @laceleaf.tool(columns={"clean": str})
    def clean_ep(row: laceleaf.Row) -> dict[str, str]:
        return {"clean": row["title"].lower()}

    @laceleaf.tool(columns={"note": str}, paid=True)
    def note_from_clean(row: laceleaf.Row) -> dict[str, str]:
        return {"note": row["clean"].upper()}

    # Recipes: upstream free stage + downstream paid stage -> pending shows (paid)
    b.define("clean", clean_ep, over="SELECT * FROM episodes")
    b.define("notes", note_from_clean, over="SELECT * FROM clean")

    rp_pending = b.plan()
    assert rp_pending["clean"].paid is False
    assert rp_pending["clean"].paid_calls == 0
    assert rp_pending["notes"].pending == "clean"
    assert rp_pending["notes"].paid is True
    assert rp_pending["notes"].paid_calls is None
    assert rp_pending.paid_calls is None
    assert str(rp_pending["clean"]) == "clean: 2 to run"
    assert str(rp_pending["notes"]) == "notes: pending clean (paid)"
    assert "notes: pending clean (paid)" in str(rp_pending)

    # Refresh only upstream; now downstream paid stage is planned with 2 paid calls
    b.refresh("clean")
    rp_ready = b.plan()
    assert rp_ready.paid_calls == 2
    assert rp_ready["notes"].paid is True
    assert rp_ready["notes"].paid_calls == 2
    assert str(rp_ready["notes"]) == "notes: 2 to run (2 paid calls)"

    # Refresh downstream; now all reused -> 0 paid calls, zero noise
    b.refresh()
    rp_done = b.plan()
    assert rp_done.paid_calls == 0
    assert rp_done["notes"].paid is True
    assert rp_done["notes"].paid_calls == 0
    assert str(rp_done["notes"]) == "notes: 2 reused"
    assert "paid" not in str(rp_done)

    # Add 1 new episode -> refresh clean -> notes shows 1 paid call, 2 reused
    b.add_table("episodes", pa.table({"id": [3], "title": ["Gamma"]}), key="id")
    b.refresh("clean")
    rp_inc = b.plan()
    assert rp_inc.paid_calls == 1
    assert str(rp_inc["notes"]) == "notes: 1 to run (1 paid call), 2 reused"


def test_batched_paid_calls(b: laceleaf.Bucket) -> None:
    b.add_table(
        "items",
        pa.table({"id": [1, 2, 3, 4, 5], "text": ["t1", "t2", "t3", "t4", "t5"]}),
        key="id",
    )

    direct_calls = 0

    @laceleaf.tool(columns={"out": str}, paid=True)
    def batch_direct(batch: laceleaf.Batch) -> list[Any]:
        nonlocal direct_calls
        direct_calls += 1
        return [u.result(out=u["text"].upper()) for u in batch]

    # 5 units with batch=2 -> 3 planned invocations (both unsaved and saved)
    p_mem = b["items"].plan(batch_direct, batch=2)
    assert (p_mem.to_run, p_mem.paid, p_mem.paid_calls) == (5, True, 3)
    assert "5 to run (3 paid calls)" in str(p_mem)

    p_saved = b["items"].plan(batch_direct, into="batched_out", batch=2)
    assert (p_saved.to_run, p_saved.paid, p_saved.paid_calls) == (5, True, 3)
    assert "5 to run (3 paid calls)" in str(p_saved)

    # Edge cases: 4 with batch=2 -> 2; 1 with batch=4 -> 1; 0 with batch=2 -> 0
    p_four = b["items"].filter("id <= 4").plan(batch_direct, into="batched_out", batch=2)
    assert (p_four.to_run, p_four.paid_calls) == (4, 2)
    assert "4 to run (2 paid calls)" in str(p_four)

    p_one = b["items"].filter("id = 1").plan(batch_direct, into="batched_out", batch=4)
    assert (p_one.to_run, p_one.paid_calls) == (1, 1)
    assert "1 to run (1 paid call)" in str(p_one)

    p_zero = b["items"].filter("id < 0").plan(batch_direct, into="batched_out", batch=2)
    assert (p_zero.to_run, p_zero.paid_calls) == (0, 0)
    assert "paid" not in str(p_zero)

    # Actual first-pass invocations match plan.paid_calls (3 calls for 5 units with batch=2)
    s = b["items"].run(batch_direct, into="batched_out", batch=2).summary
    assert s.processed == 5
    assert direct_calls == p_saved.paid_calls == 3

    p_after = b["items"].plan(batch_direct, into="batched_out", batch=2)
    assert (p_after.to_run, p_after.paid_calls) == (0, 0)
    assert "paid" not in str(p_after)

    # Recipe with batch=2 reports 3 paid calls and runs 3 invocations
    recipe_calls = 0

    @laceleaf.tool(columns={"out": str}, paid=True)
    def batch_recipe(batch: laceleaf.Batch) -> list[Any]:
        nonlocal recipe_calls
        recipe_calls += 1
        return [u.result(out=u["text"].upper()) for u in batch]

    b.define("batched_rec", batch_recipe, over="SELECT * FROM items", batch=2)
    rp = b.plan("batched_rec")
    assert (rp["batched_rec"].to_run, rp["batched_rec"].paid, rp["batched_rec"].paid_calls) == (5, True, 3)
    assert rp.paid_calls == 3
    assert str(rp["batched_rec"]) == "batched_rec: 5 to run (3 paid calls)"
    assert "3 paid calls" in str(rp)

    b.refresh("batched_rec")
    assert recipe_calls == 3


def test_selection_paid_calls(b: laceleaf.Bucket) -> None:
    b.add_table(
        "items",
        pa.table({"id": [1, 2, 3, 4, 5], "grp": ["a", "a", "b", "b", "b"]}),
        key="id",
    )

    sel_calls = 0

    @laceleaf.tool(columns={"cnt": int}, input="selection", paid=True)
    def count_sel(sel: laceleaf.Selection) -> dict[str, int]:
        nonlocal sel_calls
        sel_calls += 1
        return {"cnt": len(list(sel))}

    p_whole = b["items"].plan(count_sel, into="whole_sel")
    assert (p_whole.to_run, p_whole.paid, p_whole.paid_calls) == (1, True, 1)
    assert "1 to run (1 paid call)" in str(p_whole)
    b["items"].run(count_sel, into="whole_sel")
    assert sel_calls == 1

    sel_calls = 0
    p_grp = b["items"].per("grp").plan(count_sel, into="grp_sel")
    assert (p_grp.to_run, p_grp.paid, p_grp.paid_calls) == (2, True, 2)
    assert "2 to run (2 paid calls)" in str(p_grp)
    b["items"].per("grp").run(count_sel, into="grp_sel")
    assert sel_calls == 2


def test_recipe_plan_aggregate_paid_calls_with_pending_paid_downstream(b: laceleaf.Bucket) -> None:
    b.add_table("docs", pa.table({"id": [1, 2], "body": ["one", "two"]}), key="id")

    @laceleaf.tool(columns={"clean": str})
    def prep_doc(row: laceleaf.Row) -> dict[str, str]:
        return {"clean": row["body"].strip()}

    @laceleaf.tool(columns={"summary": str}, paid=True)
    def analyze_doc(row: laceleaf.Row) -> dict[str, str]:
        return {"summary": row["clean"].upper()}

    @laceleaf.tool(columns={"tag": str}, paid=True)
    def tag_doc(row: laceleaf.Row) -> dict[str, str]:
        return {"tag": row["body"][:1]}

    b.define("prep", prep_doc, over="SELECT * FROM docs")
    b.define("analyze", analyze_doc, over="SELECT * FROM prep")

    # Free upstream + pending paid downstream -> aggregate paid_calls is None (not 0)
    rp = b.plan()
    assert rp["prep"].paid is False
    assert rp["prep"].paid_calls == 0
    assert rp["analyze"].paid is True
    assert rp["analyze"].paid_calls is None
    assert "(paid)" in str(rp)
    assert rp.paid_calls is None

    # Adding a known paid stage (2 calls) alongside the pending paid stage still yields None aggregate
    b.define("tag", tag_doc, over="SELECT * FROM docs")
    rp_mixed = b.plan()
    assert rp_mixed["tag"].paid is True
    assert rp_mixed["tag"].paid_calls == 2
    assert rp_mixed["analyze"].paid is True
    assert rp_mixed["analyze"].paid_calls is None
    assert rp_mixed.paid_calls is None

    # Refresh prep only -> analyze becomes known (2 calls), aggregates resolve to exact ints
    b.refresh("prep")
    rp_analyze = b.plan("analyze")
    assert rp_analyze["analyze"].paid_calls == 2
    assert rp_analyze.paid_calls == rp_analyze["analyze"].paid_calls == 2

    rp_all = b.plan()
    assert rp_all["analyze"].paid_calls == 2
    assert rp_all["tag"].paid_calls == 2
    assert rp_all.paid_calls == 4


def test_toggling_paid_does_not_invalidate_fingerprint_or_cache(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("docs", pa.table({"id": [1, 2], "body": ["one", "two"]}), key="id")
    src_paid = """
import laceleaf

@laceleaf.tool(columns={"upper": str}, paid=True)
def up(row):
    return {"upper": row["body"].upper()}
"""
    src_free = src_paid.replace("paid=True", "paid=False")
    m_paid = _load_module(tmp_path / "m_paid", "toggle_paid_mod", src_paid)
    assert b["docs"].run(m_paid.up, into="up_layer").summary.processed == 2

    m_free = _load_module(tmp_path / "m_free", "toggle_paid_mod", src_free)
    assert Tool(m_paid.up).code == Tool(m_free.up).code
    p = b["docs"].plan(m_free.up, into="up_layer")
    assert (p.to_run, p.reused, p.paid, p.paid_calls) == (0, 2, False, 0)
    assert b["docs"].run(m_free.up, into="up_layer").summary.reused == 2


# ---- Gap 5: Tracked-global mutation warnings ----------------------------------------


def test_counter_global_mutation_warns_and_stays_in_fingerprint(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("items", pa.table({"id": ["a"], "text": ["hello"]}), key="id")
    src = """
import laceleaf

CALLS: list[str] = []


@laceleaf.tool(columns={"note": str}, paid=True)
def annotate(row):
    CALLS.append(row["id"])
    return {"note": row["text"].upper()}
"""
    mod = _load_module(tmp_path / "counter_case", "counter_mod_lane_c", src)
    b.define("notes", mod.annotate, over="SELECT * FROM items")

    # First run mutates CALLS -> emits exact UserWarning naming tool and 'CALLS'
    with warnings.catch_warnings(record=True) as caught1:
        warnings.simplefilter("always")
        res1 = b.refresh()
    msgs1 = _user_warnings(caught1)
    expected_msg = (
        "annotate changed the tracked global 'CALLS'. "
        "Its next refresh may rerun. If this is diagnostic state, move it outside the tool. "
        "For a pure helper whose result depends only on its arguments, use functools.cache."
    )
    assert msgs1 == [expected_msg]
    assert res1["notes"].summary.processed == 1
    assert mod.CALLS == ["a"]

    # Global stays in fingerprint: plan after run shows tool changed and 1 paid call
    rp = b.plan()
    assert rp.paid_calls == 1
    assert rp["notes"].rerun == {"tool changed": 1}
    assert "1 to run (1 paid call)" in str(rp["notes"])
    assert "1 rerun (tool changed)" in str(rp["notes"])

    # Second run repeats the paid call once and emits the warning again
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        res2 = b.refresh()
    assert _user_warnings(caught2) == [expected_msg]
    assert res2["notes"].summary.processed == 1
    assert mod.CALLS == ["a", "a"]


def test_alias_dict_setdefault_warns_then_stabilizes_and_detects_later_edit(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    b.add_table("entities", pa.table({"id": [1, 2], "raw": ["IBM", "Acme"]}), key="id")
    src = """
import laceleaf

ALIASES: dict[str, str] = {"IBM": "IBM Corp."}


@laceleaf.tool(columns={"canon": str}, paid=True)
def normalize(row):
    return {"canon": ALIASES.setdefault(row["raw"], row["raw"])}
"""
    mod = _load_module(tmp_path / "alias_case", "alias_mod_lane_c", src)
    b.define("norm", mod.normalize, over="SELECT * FROM entities")

    # First run encounters "Acme" -> mutates ALIASES, emits UserWarning naming 'ALIASES'
    with warnings.catch_warnings(record=True) as caught1:
        warnings.simplefilter("always")
        r1 = b.refresh()
    expected_msg = (
        "normalize changed the tracked global 'ALIASES'. "
        "Its next refresh may rerun. If this is diagnostic state, move it outside the tool. "
        "For a pure helper whose result depends only on its arguments, use functools.cache."
    )
    assert _user_warnings(caught1) == [expected_msg]
    assert r1["norm"].summary.processed == 2
    assert mod.ALIASES == {"IBM": "IBM Corp.", "Acme": "Acme"}

    # Second run with same inputs reruns once (recording the mutated ALIASES) without further mutation -> 0 warnings
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        r2 = b.refresh()
    assert _user_warnings(caught2) == []
    assert r2["norm"].summary.processed == 2

    # Steady state: 0 to run, 0 paid calls, 0 warnings
    rp_steady = b.plan()
    assert rp_steady.paid_calls == 0
    assert rp_steady["norm"].to_run == 0
    assert rp_steady["norm"].reused == 2
    with warnings.catch_warnings(record=True) as caught3:
        warnings.simplefilter("always")
        r3 = b.refresh()
    assert _user_warnings(caught3) == []
    assert (r3["norm"].summary.processed, r3["norm"].summary.reused) == (0, 2)

    # Reporter edits ALIASES between refreshes -> plan detects tool changed and reruns
    mod.ALIASES["IBM"] = "International Business Machines"
    rp_edited = b.plan()
    assert rp_edited.paid_calls == 2
    assert rp_edited["norm"].rerun == {"tool changed": 2}
    with warnings.catch_warnings(record=True) as caught4:
        warnings.simplefilter("always")
        r4 = b.refresh()
    assert _user_warnings(caught4) == []
    assert r4["norm"].summary.processed == 2
    vals = dict(b.sql("SELECT id, canon FROM norm ORDER BY id").fetchall())
    assert vals == {1: "International Business Machines", 2: "Acme"}


def test_readonly_global_no_warning_and_edit_triggers_rerun(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("items", pa.table({"id": [1, 2], "tag": ["a", "z"]}), key="id")
    src = """
import laceleaf

CONST_LIST = ["a", "b"]


@laceleaf.tool(columns={"known": bool})
def check_tag(row):
    return {"known": row["tag"] in CONST_LIST}
"""
    mod = _load_module(tmp_path / "readonly_case", "readonly_mod_lane_c", src)
    b.define("checked", mod.check_tag, over="SELECT * FROM items")

    with warnings.catch_warnings(record=True) as caught1:
        warnings.simplefilter("always")
        r1 = b.refresh()
    assert _user_warnings(caught1) == []
    assert r1["checked"].summary.processed == 2

    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        r2 = b.refresh()
    assert _user_warnings(caught2) == []
    assert (r2["checked"].summary.processed, r2["checked"].summary.reused) == (0, 2)

    # Editing CONST_LIST between refreshes still triggers a rerun
    mod.CONST_LIST.append("z")
    rp = b.plan()
    assert rp["checked"].rerun == {"tool changed": 2}
    with warnings.catch_warnings(record=True) as caught3:
        warnings.simplefilter("always")
        r3 = b.refresh()
    assert _user_warnings(caught3) == []
    assert r3["checked"].summary.processed == 2
    assert dict(b.sql("SELECT id, known FROM checked ORDER BY id").fetchall()) == {1: True, 2: True}


def test_parallel_unsaved_and_partial_failing_runs_warn_once_per_global(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    b.add_table("items", pa.table({"id": [1, 2, 3, 4], "text": ["a", "b", "c", "d"]}), key="id")
    src = """
import threading
import laceleaf

SEEN: list[int] = []
_LOCK = threading.Lock()


@laceleaf.tool(columns={"out": str})
def record_par(row):
    with _LOCK:
        SEEN.append(row["id"])
    return {"out": row["text"]}


@laceleaf.tool(columns={"out": str})
def fail_after_mutating(row):
    with _LOCK:
        SEEN.append(row["id"])
    if row["id"] == 2:
        raise RuntimeError("boom")
    return {"out": row["text"]}
"""
    mod = _load_module(tmp_path / "par_case", "par_mod_lane_c", src)

    # Parallel saved run emits exactly ONE warning for 'SEEN', not 4
    with warnings.catch_warnings(record=True) as caught_par:
        warnings.simplefilter("always")
        s_par = b["items"].run(mod.record_par, into="par_out", parallel=2).summary
    assert s_par.processed == 4
    assert sorted(mod.SEEN) == [1, 2, 3, 4]
    assert _user_warnings(caught_par) == [
        "record_par changed the tracked global 'SEEN'. "
        "Its next refresh may rerun. If this is diagnostic state, move it outside the tool. "
        "For a pure helper whose result depends only on its arguments, use functools.cache."
    ]

    # Unsaved parallel run also warns exactly once
    with warnings.catch_warnings(record=True) as caught_unsaved:
        warnings.simplefilter("always")
        res = b["items"].run(mod.record_par, parallel=2, reuse=False)
    assert res.processed == 4
    assert _user_warnings(caught_unsaved) == [
        "record_par changed the tracked global 'SEEN'. "
        "Its next refresh may rerun. If this is diagnostic state, move it outside the tool. "
        "For a pure helper whose result depends only on its arguments, use functools.cache."
    ]

    # Strict failing run still emits the warning in finally
    with warnings.catch_warnings(record=True) as caught_fail:
        warnings.simplefilter("always")
        with pytest.raises(laceleaf.LaceleafError):
            b["items"].run(mod.fail_after_mutating, into="fail_out", strict=True)
    assert _user_warnings(caught_fail) == [
        "fail_after_mutating changed the tracked global 'SEEN'. "
        "Its next refresh may rerun. If this is diagnostic state, move it outside the tool. "
        "For a pure helper whose result depends only on its arguments, use functools.cache."
    ]


def test_version_pinned_tool_does_not_warn_on_global_mutation(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("items", pa.table({"id": [1], "text": ["a"]}), key="id")
    src = """
import laceleaf

LOG: list[int] = []


@laceleaf.tool(columns={"out": str}, version=1)
def pinned_tool(row):
    LOG.append(row["id"])
    return {"out": row["text"]}
"""
    mod = _load_module(tmp_path / "pinned_case", "pinned_mod_lane_c", src)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = b["items"].run(mod.pinned_tool, into="pinned_out").summary
    assert s.processed == 1
    assert mod.LOG == [1]
    assert _user_warnings(caught) == []


def test_recipe_plan_aggregate_paid_calls_unknown_when_stage_needs_tool(tmp_path: Path) -> None:
    bucket_path = tmp_path / "reopen_paid.bucket"

    with laceleaf.open(bucket_path, create=True) as b:
        b.add_table("items", pa.table({"id": [1], "text": ["hello"]}), key="id")

        @laceleaf.tool(columns={"out": str}, paid=True)
        def local_paid(row: laceleaf.Row) -> dict[str, Any]:
            return {"out": str(row["text"]).upper()}

        b.define("notes", local_paid, over="items")
        rp_open = b.plan()
        assert rp_open["notes"].state == "planned"
        assert rp_open["notes"].paid is True
        assert rp_open["notes"].paid_calls == 1
        assert rp_open.paid_calls == 1

    # Reopen without defining local_paid in this handle: tool is unavailable so aggregate must be unknown (None).
    with laceleaf.open(bucket_path) as b2:
        rp_reopen = b2.plan()
        assert rp_reopen["notes"].state == "needs_tool"
        assert rp_reopen["notes"].paid_calls is None
        assert rp_reopen.paid_calls is None


# ---- Follow-up F1: default warning filter repeat & caller stacklevel ----------------


def test_counter_global_mutation_warns_every_refresh_under_default_filters_at_caller(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    b.add_table("items", pa.table({"id": ["a", "b"], "text": ["hello", "world"]}), key="id")
    src = """
import laceleaf

CALLS: list[str] = []


@laceleaf.tool(columns={"note": str}, paid=True)
def annotate(row):
    CALLS.append(row["id"])
    return {"note": row["text"].upper()}
"""
    mod = _load_module(tmp_path / "f1_counter", "f1_counter_mod", src)
    b.define("notes", mod.annotate, over="SELECT * FROM items")

    # Under default warning filters (no simplefilter("always")), all 4 refreshes warn and point at this file.
    expected_msg = (
        "annotate changed the tracked global 'CALLS'. "
        "Its next refresh may rerun. If this is diagnostic state, move it outside the tool. "
        "For a pure helper whose result depends only on its arguments, use functools.cache."
    )
    with warnings.catch_warnings(record=True) as caught:
        for _ in range(4):
            b.refresh()

    user_w = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(mod.CALLS) == 8
    assert [str(w.message) for w in user_w] == [expected_msg] * 4
    expected_file = Path(__file__).resolve()
    assert all(Path(w.filename).resolve() == expected_file for w in user_w)

    # User-configured ignore filter still silences the warning cleanly.
    with warnings.catch_warnings(record=True) as silenced:
        warnings.filterwarnings("ignore", category=UserWarning)
        b.refresh()
    assert _user_warnings(silenced) == []

    # Fresh Python subprocess with unmodified default warning filters emits all 4 warnings pointing at user script.
    script_path = tmp_path / "f1_script.py"
    script_path.write_text(
        """
import pathlib, pyarrow as pa, laceleaf

CALLS = []


@laceleaf.tool(columns={"note": str}, paid=True)
def annotate(row):
    CALLS.append(row["id"])
    return {"note": row["text"].upper()}


with laceleaf.open(pathlib.Path(__file__).with_name("f1_sub.bucket"), create=True) as b:
    b.add_table("items", pa.table({"id": ["a", "b"], "text": ["one", "two"]}), key="id")
    b.define("notes", annotate, over="SELECT * FROM items")
    for _ in range(4):
        b.refresh()
print("CALL_COUNT:", len(CALLS))
""".lstrip(),
        encoding="utf-8",
    )
    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    env = {**os.environ, "PYTHONPATH": src_dir}
    proc = subprocess.run([sys.executable, str(script_path)], env=env, capture_output=True, text=True, check=True)
    assert "CALL_COUNT: 8" in proc.stdout
    warn_lines = [line for line in proc.stderr.splitlines() if "changed the tracked global 'CALLS'" in line]
    assert len(warn_lines) == 4
    assert all("f1_script.py" in line and "laceleaf/pipeline/run.py" not in line for line in warn_lines)


# ---- Follow-up F2: no redundant re-hashing of read-only tracked globals -------------


def test_tracked_globals_no_redundant_rehash_for_readonly_and_catches_edge_mutations(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import laceleaf.core.spec as tools_mod

    b.add_table("items", pa.table({"id": [1, 2], "tag": ["a", "b"]}), key="id")
    src = """
import laceleaf

LOOKUP = {1: "one", 2: "two", 3: "three"}
TAGS = ["a", "b", "c"]
BIG_RO = {1: "x", 2: "y"}
CALLS: list[int] = []
NESTED: dict[str, list[int]] = {"k": []}
TUP_MUT: tuple[list[int], ...] = ([],)
ALIAS_DICT: dict[int, int] = {}
HELPER_LIST: list[int] = []
SUBSCR_DICT: dict[int, int] = {}
REBOUND_CONST = 1


def _push(target, val):
    target.append(val)


@laceleaf.tool(columns={"out": str})
def ro_tool(row):
    val = LOOKUP.get(row["id"], "")
    val2 = LOOKUP[row["id"]]
    known = row["tag"] in TAGS
    n = len(LOOKUP)
    return {"out": f"{val}:{val2}:{known}:{n}"}


@laceleaf.tool(columns={"out": str})
def mixed_ro_and_mut(row):
    CALLS.append(row["id"])
    return {"out": BIG_RO.get(row["id"], "")}


@laceleaf.tool(columns={"out": str})
def mut_nested(row):
    NESTED["k"].append(row["id"])
    return {"out": "ok"}


@laceleaf.tool(columns={"out": str})
def mut_tuple_inner(row):
    TUP_MUT[0].append(row["id"])
    return {"out": "ok"}


@laceleaf.tool(columns={"out": str})
def mut_alias(row):
    d = ALIAS_DICT
    d[row["id"]] = 1
    return {"out": "ok"}


@laceleaf.tool(columns={"out": str})
def mut_helper(row):
    _push(HELPER_LIST, row["id"])
    return {"out": "ok"}


@laceleaf.tool(columns={"out": str})
def mut_subscr(row):
    SUBSCR_DICT[row["id"]] = 1
    return {"out": "ok"}


@laceleaf.tool(columns={"out": int})
def mut_rebind(row):
    globals()["REBOUND_CONST"] = REBOUND_CONST + 1
    return {"out": REBOUND_CONST}
"""
    mod = _load_module(tmp_path / "f2_case", "f2_mod", src)

    orig_constant = tools_mod._constant
    hashed_ids: list[int] = []

    def spy_constant(value: Any, *args: Any, **kwargs: Any) -> Any:
        hashed_ids.append(id(value))
        return orig_constant(value, *args, **kwargs)

    monkeypatch.setattr(tools_mod, "_constant", spy_constant)

    # Read-only tool hashes LOOKUP and TAGS twice total (Tool.__init__ + single post-run check, no pre-run re-walk).
    with warnings.catch_warnings(record=True) as caught_ro:
        b["items"].run(mod.ro_tool, into="ro_out")
    assert _user_warnings(caught_ro) == []
    assert hashed_ids.count(id(mod.LOOKUP)) == 2
    assert hashed_ids.count(id(mod.TAGS)) == 2

    # Tool with read-only BIG_RO + mutated CALLS skips the duplicate pre-run walk and still warns on CALLS.
    hashed_ids.clear()
    with warnings.catch_warnings(record=True) as caught_mix:
        b["items"].run(mod.mixed_ro_and_mut, into="mix_out")
    assert hashed_ids.count(id(mod.BIG_RO)) == 2
    assert _user_warnings(caught_mix) == [
        "mixed_ro_and_mut changed the tracked global 'CALLS'. "
        "Its next refresh may rerun. If this is diagnostic state, move it outside the tool. "
        "For a pure helper whose result depends only on its arguments, use functools.cache."
    ]

    # All non-read-only mutation patterns still trigger their exact warning.
    for tool_fn, global_name, layer in (
        (mod.mut_nested, "NESTED", "out_nested"),
        (mod.mut_tuple_inner, "TUP_MUT", "out_tup"),
        (mod.mut_alias, "ALIAS_DICT", "out_alias"),
        (mod.mut_helper, "HELPER_LIST", "out_helper"),
        (mod.mut_subscr, "SUBSCR_DICT", "out_subscr"),
        (mod.mut_rebind, "REBOUND_CONST", "out_rebind"),
    ):
        with warnings.catch_warnings(record=True) as caught_edge:
            b["items"].run(tool_fn, into=layer)
        msgs = _user_warnings(caught_edge)
        assert len(msgs) == 1, f"expected 1 warning for {global_name}, got {msgs}"
        assert f"changed the tracked global {global_name!r}" in msgs[0]


def test_bound_method_alias_mutation_and_shared_helper_class_traversal(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    from laceleaf.core.spec import Tool

    b.add_table("items", pa.table({"id": [1]}), key="id")
    src = """
import laceleaf

CALLS: list[int] = []
record = CALLS.append


@laceleaf.tool(columns={"before": int}, paid=True)
def aliased_counter(row):
    before = len(CALLS)
    record(row["id"])
    return {"before": before}


def ahelper(x):
    return x * 2


class z_scale:
    def apply(self, x):
        return ahelper(x) + 1


@laceleaf.tool(columns={"out": int})
def calc(row):
    return {"out": ahelper(row["id"]) + z_scale().apply(row["id"])}
"""
    mod = _load_module(tmp_path / "codex_f2_case", "codex_f2_mod", src)

    # 1. Bound method alias (`record = CALLS.append`) with read-only `len(CALLS)` warns on all 4 refreshes.
    b.define("aliased", mod.aliased_counter, over="items")
    with warnings.catch_warnings(record=True) as caught:
        for _ in range(4):
            b.refresh("aliased")
    assert len(mod.CALLS) == 4
    warn_msgs = _user_warnings(caught)
    assert len(warn_msgs) == 4
    assert all("changed the tracked global 'CALLS'" in m for m in warn_msgs)

    # 2. Shared helper referenced by both tool and class emits 0 false positives before or after run.
    assert Tool(mod.calc).changed_tracked_globals() == []
    with warnings.catch_warnings(record=True) as caught_calc:
        b["items"].run(mod.calc, into="calc_out")
    assert _user_warnings(caught_calc) == []


# ---- Follow-up F3: laceleaf_tools.extract marked paid=True (ignoring params) -----------


def test_extract_is_marked_paid_regardless_of_params(b: laceleaf.Bucket) -> None:
    b.add_table(
        "docs",
        pa.table({"id": [1, 2, 3, 4], "text": ["one", "two", "three", "four"]}),
        key="id",
    )

    class DocFields(BaseModel):
        topic: str

    def _offline_fake(system_prompt: str, user_content: Any, **kwargs: Any) -> dict[str, Any]:
        return found_fields({"topic": {"value": "ok", "quote": None}})

    register_extractor("offline_test_f3", _offline_fake, version="1")
    try:
        hosted = laceleaf_tools.extract(schema=DocFields, model="openai/gpt-4.1-mini")
        local_ollama = laceleaf_tools.extract(schema=DocFields, model="ollama/llama3")
        local_base = laceleaf_tools.extract(
            schema=DocFields, model="openai/local", api_base="http://localhost:11434/v1"
        )
        offline_engine = laceleaf_tools.extract(schema=DocFields, engine="offline_test_f3")

        assert laceleaf_tools.extract.paid is True  # type: ignore[attr-defined]
        assert is_paid(laceleaf_tools.extract) is True
        for cfg in (hosted, local_ollama, local_base, offline_engine):
            assert cfg.paid is True
            assert is_paid(cfg) is True

        p_hosted = b["docs"].plan(hosted, into="hosted_out")
        assert (p_hosted.paid, p_hosted.paid_calls) == (True, 4)
        assert "4 to run (4 paid calls)" in str(p_hosted)

        p_offline = b["docs"].plan(offline_engine, into="offline_out")
        assert (p_offline.paid, p_offline.paid_calls) == (True, 4)
        assert "4 to run (4 paid calls)" in str(p_offline)

        # Running a tagged tool (extract) must not emit false-positive warnings on synthetic 'tag'.
        with warnings.catch_warnings(record=True) as caught_ext:
            b["docs"].run(offline_engine, into="offline_out", strict=True)
        assert _user_warnings(caught_ext) == []
    finally:
        unregister_extractor("offline_test_f3")
