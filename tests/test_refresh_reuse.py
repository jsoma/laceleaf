"""Tests for `reuse=False` on targeted `refresh()`, `plan()`, and saved `run()`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf import LaceleafError


class _State:
    """Mutable test telemetry kept outside plain-container tool code hashing."""

    def __init__(self) -> None:
        self.calls: dict[str, list[Any]] = {}
        self.gen: dict[str, int] = {}
        self.fail_on: set[tuple[str, Any]] = set()

    def reset(self) -> None:
        self.calls.clear()
        self.gen.clear()
        self.fail_on.clear()

    def record(self, name: str, item: Any) -> int:
        self.calls.setdefault(name, []).append(item)
        return self.gen.get(name, 1)

    def count(self, name: str) -> int:
        return len(self.calls.get(name, ()))


STATE = _State()


@laceleaf.tool(columns={"doc": str, "ocr_text": str}, version=1)
def ocr_row(row: Any) -> dict[str, Any]:
    gen = STATE.record("ocr", row["id"])
    return {"doc": str(row["doc"]), "ocr_text": f"{row['text']}@ocr{gen}"}


@laceleaf.tool(columns={"feed_val": str}, version=1)
def feed_row(row: Any) -> dict[str, Any]:
    gen = STATE.record("feed", row["id"])
    if ("feed", row["id"]) in STATE.fail_on:
        raise RuntimeError(f"boom on {row['id']}")
    (ocr_rows,) = row.using.values()
    return {"feed_val": f"{ocr_rows[0]['ocr_text']}|feed{gen}"}


@laceleaf.tool(columns={"down_val": str}, version=1)
def down_row(row: Any) -> dict[str, Any]:
    gen = STATE.record("down", row["id"])
    (feed_rows,) = row.using.values()
    return {"down_val": f"{feed_rows[0]['feed_val']}|down{gen}"}


@laceleaf.tool(columns={"a_val": str}, version=1)
def branch_a(row: Any) -> dict[str, Any]:
    gen = STATE.record("a", row["id"])
    (base_rows,) = row.using.values()
    return {"a_val": f"{base_rows[0]['ocr_text']}|a{gen}"}


@laceleaf.tool(columns={"b_val": str}, version=1)
def branch_b(row: Any) -> dict[str, Any]:
    gen = STATE.record("b", row["id"])
    (base_rows,) = row.using.values()
    return {"b_val": f"{base_rows[0]['ocr_text']}|b{gen}"}


@laceleaf.tool(columns={"summary": str, "n": int}, input="selection", version=1)
def summarize_doc(sel: laceleaf.Selection) -> dict[str, Any]:
    gen = STATE.record("by_doc", sel.group_key)
    joined = ",".join(sorted(str(r["ocr_text"]) for r in sel))
    return {"summary": f"gen{gen}:{joined}", "n": len(sel)}


@laceleaf.tool(columns={"file_ocr": str}, version=1)
def ocr_file(file: laceleaf.File) -> dict[str, Any]:
    gen = STATE.record("file_ocr", file.file)
    return {"file_ocr": f"{file.text().strip()}@ocr{gen}"}


@laceleaf.tool(columns={"file_feed": str}, version=1)
def feed_file(file: laceleaf.File) -> dict[str, Any]:
    gen = STATE.record("file_feed", file.file)
    (ocr_rows,) = file.using.values()
    return {"file_feed": f"{ocr_rows[0]['file_ocr']}|feed{gen}"}


@laceleaf.tool(columns={"val": str}, version=1)
def direct_tool(row: Any) -> dict[str, Any]:
    gen = STATE.record("direct", row["id"])
    return {"val": f"{row['text']}@g{gen}"}


def _seed_docs(b: laceleaf.Bucket) -> None:
    b.add_table(
        "docs",
        [
            {"id": "d1", "doc": "alpha", "text": "one"},
            {"id": "d2", "doc": "alpha", "text": "two"},
            {"id": "d3", "doc": "beta", "text": "three"},
        ],
        key="id",
        mode="replace",
    )


def test_refresh_reuse_false_reruns_target_only_and_keeps_upstream_reused(tmp_path: Path) -> None:
    STATE.reset()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        _seed_docs(b)
        b.define("ocr", ocr_row, over="docs")
        b.define("feed", feed_row, over="docs", using="ocr")
        b.define("down", down_row, over="docs", using="feed")

        b.refresh()
        assert (STATE.count("ocr"), STATE.count("feed"), STATE.count("down")) == (3, 3, 3)

        STATE.calls.clear()
        STATE.gen["ocr"] = 2
        STATE.gen["feed"] = 2
        STATE.gen["down"] = 2

        out = b.refresh("feed", reuse=False)
        assert STATE.count("ocr") == 0
        assert STATE.count("feed") == 3
        assert STATE.count("down") == 0
        assert out["ocr"].summary.processed == 0
        assert out["ocr"].summary.reused == 3
        assert out["feed"].summary.processed == 3
        assert out["feed"].summary.reused == 0
        assert out["feed"].summary.rerun == {"forced": 3}

        feed_vals = sorted(v for v, in b.sql("SELECT feed_val FROM feed").fetchall())
        assert feed_vals == ["one@ocr1|feed2", "three@ocr1|feed2", "two@ocr1|feed2"]

        # Subsequent normal refresh reuses ocr and feed, and downstream reacts to feed's new values.
        STATE.calls.clear()
        out2 = b.refresh()
        assert (STATE.count("ocr"), STATE.count("feed"), STATE.count("down")) == (0, 0, 3)
        assert out2["feed"].summary.reused == 3
        assert out2["down"].summary.processed == 3
        down_vals = sorted(v for v, in b.sql("SELECT down_val FROM down").fetchall())
        assert down_vals == ["one@ocr1|feed2|down2", "three@ocr1|feed2|down2", "two@ocr1|feed2|down2"]


def test_plan_reuse_false_agrees_with_refresh_and_relation_handles(tmp_path: Path) -> None:
    STATE.reset()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        _seed_docs(b)
        b.define("ocr", ocr_row, over="docs")
        b.define("feed", feed_row, over="docs", using="ocr")
        b.refresh()

        STATE.calls.clear()
        STATE.gen["feed"] = 2

        p = b.plan("feed", reuse=False)
        assert list(p) == ["ocr", "feed"]
        assert (p["ocr"].to_run, p["ocr"].reused, p["ocr"].rerun) == (0, 3, {})
        assert (p["feed"].to_run, p["feed"].reused, p["feed"].rerun) == (3, 0, {"forced": 3})
        assert "3 rerun (forced)" in str(p["feed"])
        assert STATE.count("ocr") == 0 and STATE.count("feed") == 0

        # Relation handle plan/refresh matches Bucket plan/refresh.
        p_rel = b["feed"].plan(reuse=False)
        assert (p_rel["ocr"].to_run, p_rel["ocr"].reused) == (0, 3)
        assert (p_rel["feed"].to_run, p_rel["feed"].reused, p_rel["feed"].rerun) == (3, 0, {"forced": 3})

        rel = b["feed"].refresh(reuse=False)
        assert STATE.count("ocr") == 0 and STATE.count("feed") == 3
        assert rel.summary.processed == 3 and rel.summary.reused == 0
        assert rel.summary.rerun == {"forced": 3}


def test_multi_target_refresh_and_plan_reuse_false(tmp_path: Path) -> None:
    STATE.reset()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        _seed_docs(b)
        b.define("base", ocr_row, over="docs")
        b.define("a", branch_a, over="docs", using="base")
        b.define("b_stage", branch_b, over="docs", using="base")
        b.refresh()

        STATE.calls.clear()
        STATE.gen["base"] = 2
        STATE.gen["a"] = 2
        STATE.gen["b"] = 2

        p = b.plan("a", "b_stage", reuse=False)
        assert (p["base"].to_run, p["base"].reused) == (0, 3)
        assert (p["a"].to_run, p["a"].reused, p["a"].rerun) == (3, 0, {"forced": 3})
        assert (p["b_stage"].to_run, p["b_stage"].reused, p["b_stage"].rerun) == (3, 0, {"forced": 3})

        out = b.refresh("a", "b_stage", reuse=False)
        assert (STATE.count("ocr"), STATE.count("a"), STATE.count("b")) == (0, 3, 3)
        assert out["base"].summary.reused == 3
        assert out["a"].summary.processed == 3 and out["a"].summary.rerun == {"forced": 3}
        assert out["b_stage"].summary.processed == 3 and out["b_stage"].summary.rerun == {"forced": 3}
        assert sorted(v for v, in b.sql("SELECT a_val FROM a").fetchall()) == [
            "one@ocr1|a2",
            "three@ocr1|a2",
            "two@ocr1|a2",
        ]
        assert sorted(v for v, in b.sql("SELECT b_val FROM b_stage").fetchall()) == [
            "one@ocr1|b2",
            "three@ocr1|b2",
            "two@ocr1|b2",
        ]


def test_reuse_false_without_targets_raises_invalid_argument(tmp_path: Path) -> None:
    STATE.reset()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        _seed_docs(b)
        b.define("ocr", ocr_row, over="docs")
        b.define("feed", feed_row, over="docs", using="ocr")
        p = b.project("desk")
        empty_proj = b.project("empty")

        for call in (
            lambda: b.refresh(reuse=False),
            lambda: b.plan(reuse=False),
            lambda: p.refresh(reuse=False),
            lambda: p.plan(reuse=False),
            lambda: empty_proj.refresh(reuse=False),
            lambda: empty_proj.plan(reuse=False),
        ):
            with pytest.raises(LaceleafError) as exc:
                call()
            assert exc.value.code == "invalid_argument"


def test_non_bool_reuse_raises_invalid_argument(tmp_path: Path) -> None:
    STATE.reset()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        _seed_docs(b)
        b.define("ocr", ocr_row, over="docs")
        b.define("feed", feed_row, over="docs", using="ocr")
        b.refresh()
        p = b.project("desk")

        for call in (
            lambda: b.refresh("feed", reuse="no"),  # type: ignore[arg-type]
            lambda: b.plan("feed", reuse="no"),  # type: ignore[arg-type]
            lambda: b.refresh(reuse=0),  # type: ignore[arg-type]
            lambda: b.plan(reuse=1),  # type: ignore[arg-type]
            lambda: p.refresh("feed", reuse="no"),  # type: ignore[arg-type]
            lambda: p.plan("feed", reuse="no"),  # type: ignore[arg-type]
            lambda: b["feed"].refresh(reuse="no"),  # type: ignore[arg-type]
            lambda: b["feed"].plan(reuse="no"),  # type: ignore[arg-type]
            lambda: b["docs"].run(direct_tool, into="out", reuse="no"),  # type: ignore[arg-type]
            lambda: b["docs"].plan(direct_tool, into="out", reuse="no"),  # type: ignore[arg-type]
        ):
            with pytest.raises(LaceleafError) as exc:
                call()
            assert exc.value.code == "invalid_argument"


def test_project_scoped_refresh_and_plan_reuse_false(tmp_path: Path) -> None:
    STATE.reset()
    src = tmp_path / "files"
    src.mkdir()
    for name, body in [("a1.txt", "A1"), ("a2.txt", "A2"), ("b1.txt", "B1"), ("b2.txt", "B2")]:
        (src / name).write_text(body)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", list(src.glob("*.txt")), root=src)
        desk = b.project("desk")
        desk.define("ocr", ocr_file, over="docs")
        desk.define("feed", feed_file, over="docs", using="ocr")

        alice = desk.project("alice", files="SELECT file FROM docs WHERE file LIKE 'a%'")
        bob = desk.project("bob", files="SELECT file FROM docs WHERE file LIKE 'b%'")

        alice.refresh()
        bob.refresh()
        assert STATE.count("file_ocr") == 4 and STATE.count("file_feed") == 4

        STATE.calls.clear()
        STATE.gen["file_ocr"] = 2
        STATE.gen["file_feed"] = 2

        ap = alice.plan("feed", reuse=False)
        assert (ap["desk.ocr"].to_run, ap["desk.ocr"].reused) == (0, 2)
        assert (ap["desk.feed"].to_run, ap["desk.feed"].reused, ap["desk.feed"].rerun) == (2, 0, {"forced": 2})

        out = alice.refresh("feed", reuse=False)
        assert STATE.count("file_ocr") == 0
        assert sorted(STATE.calls.get("file_feed", [])) == ["a1.txt", "a2.txt"]
        assert out["desk.alice.feed"].summary.processed == 2
        assert out["desk.alice.feed"].summary.reused == 0
        assert out["desk.alice.feed"].summary.rerun == {"forced": 2}

        assert sorted(v for v, in alice.sql("SELECT file_feed FROM feed").fetchall()) == [
            "A1@ocr1|feed2",
            "A2@ocr1|feed2",
        ]
        # Sibling project bob stayed completely untouched at gen 1.
        assert sorted(v for v, in bob.sql("SELECT file_feed FROM feed").fetchall()) == [
            "B1@ocr1|feed1",
            "B2@ocr1|feed1",
        ]

        # Overlapping project selections both named in b.plan(..., reuse=False) agree with b.refresh(..., reuse=False).
        overlap = desk.project("overlap", files="SELECT file FROM docs WHERE file IN ('a2.txt', 'b1.txt')")
        overlap.refresh()
        STATE.calls.clear()
        STATE.gen["file_feed"] = 3
        p_both = b.plan("desk.alice.feed", "desk.overlap.feed", reuse=False)
        assert p_both["desk.feed"].to_run == 2 and p_both["desk.overlap.feed"].to_run == 2
        out_both = b.refresh("desk.alice.feed", "desk.overlap.feed", reuse=False)
        assert out_both["desk.alice.feed"].summary.processed == 2
        assert out_both["desk.overlap.feed"].summary.processed == 2
        assert STATE.count("file_ocr") == 0
        assert STATE.count("file_feed") == 4


def test_grouped_recipe_refresh_and_plan_reuse_false(tmp_path: Path) -> None:
    STATE.reset()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        _seed_docs(b)
        b.define("ocr", ocr_row, over="docs")
        b.define("by_doc", summarize_doc, over="ocr", group_by="doc")
        b.refresh()
        assert (STATE.count("ocr"), STATE.count("by_doc")) == (3, 2)

        STATE.calls.clear()
        STATE.gen["ocr"] = 2
        STATE.gen["by_doc"] = 2

        p = b.plan("by_doc", reuse=False)
        assert (p["ocr"].to_run, p["ocr"].reused) == (0, 3)
        assert (p["by_doc"].to_run, p["by_doc"].reused, p["by_doc"].rerun) == (2, 0, {"forced": 2})

        out = b.refresh("by_doc", reuse=False)
        assert STATE.count("ocr") == 0
        assert STATE.count("by_doc") == 2
        assert out["by_doc"].summary.processed == 2
        assert out["by_doc"].summary.reused == 0
        assert out["by_doc"].summary.rerun == {"forced": 2}

        rows = {doc: summary for doc, summary in b.sql("SELECT doc, summary FROM by_doc").fetchall()}
        assert rows == {
            "alpha": "gen2:one@ocr1,two@ocr1",
            "beta": "gen2:three@ocr1",
        }


def test_direct_run_plan_session_cache_and_fail_soft_reuse_false(tmp_path: Path) -> None:
    STATE.reset()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        _seed_docs(b)

        # Saved direct run + plan with reuse=False.
        r1 = b["docs"].run(direct_tool, into="direct_out")
        assert r1.summary.processed == 3
        STATE.calls.clear()
        STATE.gen["direct"] = 2

        p_saved = b["docs"].plan(direct_tool, into="direct_out", reuse=False)
        assert (p_saved.to_run, p_saved.reused, p_saved.rerun) == (3, 0, {"forced": 3})

        r2 = b["docs"].run(direct_tool, into="direct_out", reuse=False)
        assert STATE.count("direct") == 3
        assert (r2.summary.processed, r2.summary.reused, r2.summary.rerun) == (3, 0, {"forced": 3})
        assert sorted(v for v, in b.sql("SELECT val FROM direct_out").fetchall()) == [
            "one@g2",
            "three@g2",
            "two@g2",
        ]

        # Populate session cache via unsaved run; reuse=False must bypass session cache for both plan and run.
        STATE.calls.clear()
        STATE.gen["direct"] = 3
        unsaved = b["docs"].run(direct_tool, reuse=False)
        assert unsaved.summary.processed == 3 and unsaved.summary.reused == 0

        p_unsaved_reuse = b["docs"].plan(direct_tool)
        assert p_unsaved_reuse.reused == 3 and p_unsaved_reuse.reused_from_preview == 3
        p_unsaved_forced = b["docs"].plan(direct_tool, reuse=False)
        assert (p_unsaved_forced.to_run, p_unsaved_forced.reused, p_unsaved_forced.reused_from_preview) == (3, 0, 0)

        STATE.calls.clear()
        STATE.gen["direct"] = 4
        p_new_layer = b["docs"].plan(direct_tool, into="direct_out2", reuse=False)
        assert (p_new_layer.to_run, p_new_layer.reused, p_new_layer.reused_from_preview) == (3, 0, 0)
        r3 = b["docs"].run(direct_tool, into="direct_out2", reuse=False)
        assert STATE.count("direct") == 3
        assert (r3.summary.processed, r3.summary.reused, r3.summary.reused_from_preview) == (3, 0, 0)

        # Fail-soft retention when a forced refresh fails on one unit.
        STATE.calls.clear()
        b.define("ocr", ocr_row, over="docs")
        b.define("feed", feed_row, over="docs", using="ocr")
        b.refresh()
        STATE.calls.clear()
        STATE.gen["feed"] = 9
        STATE.fail_on.add(("feed", "d2"))

        out_fail = b.refresh("feed", reuse=False)
        assert out_fail["feed"].summary.processed == 3
        assert out_fail["feed"].summary.failed == 1
        assert out_fail["feed"].summary.with_results == 2
        by_id = {r[0]: r[1] for r in b.sql("SELECT id, feed_val FROM feed").fetchall()}
        assert by_id["d1"].endswith("|feed9")
        assert by_id["d3"].endswith("|feed9")
        assert by_id["d2"].endswith("|feed1")   # prior result retained on failure
