"""Tests for stored natural source keys on layers across tables, files, pages, clips, plugins, and multi-source."""
from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import pytest
from conftest import pdf_bytes

import laceleaf
from laceleaf.errors import LaceleafError


def _make_pdf(path: Path, pages: int) -> Path:
    path.write_bytes(pdf_bytes([b""] * pages, width=200, height=200))
    return path


def _make_wav(path: Path, seconds: int) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * (8000 * seconds))
    return path


def test_table_single_and_composite_natural_keys_and_multi_source(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "dispatches",
        [{"record_id": "D-1", "story": "Bridge contract"}, {"record_id": "D-2", "story": "Park funding"}],
        key="record_id",
    )

    @laceleaf.tool(columns={"topic": str})
    def beat(row: laceleaf.Row) -> dict[str, Any]:
        return {"topic": "contracts" if "contract" in row["story"] else "parks"}

    # Unsaved run carries natural key too.
    preview = b["dispatches"].run(beat)
    assert {r["record_id"] for r in preview} == {"D-1", "D-2"}

    b["dispatches"].run(beat, into="story_beats")
    assert b["story_beats"].columns[0] == "record_id"
    joined = b.sql(
        "SELECT record_id, d.story, sb.topic FROM dispatches d JOIN story_beats sb USING (record_id) ORDER BY record_id"
    ).fetchall()
    assert joined == [("D-1", "Bridge contract", "contracts"), ("D-2", "Park funding", "parks")]

    # Downstream layer running over story_beats inherits record_id too.
    @laceleaf.tool(columns={"flag": bool})
    def flag_contracts(row: laceleaf.Row) -> dict[str, Any]:
        return {"flag": row["topic"] == "contracts"}

    b["story_beats"].run(flag_contracts, into="flags")
    assert b.sql(
        "SELECT record_id, sb.topic, f.flag FROM story_beats sb JOIN flags f USING (record_id) ORDER BY record_id"
    ).fetchall() == [("D-1", "contracts", True), ("D-2", "parks", False)]

    # Codex #2683 multi-source composite key trap: two tables both keyed by (state, id) with overlapping (NY, "007").
    b.add_table("tbl_a", [{"state": "NY", "id": "007"}, {"state": "NJ", "id": "007"}], key=["state", "id"])
    b.add_table("tbl_b", [{"state": "NY", "id": "007"}, {"state": "NJ", "id": "007"}], key=["state", "id"])

    @laceleaf.tool(columns={"slot": int, "out_id": str})
    def emit_two(row: laceleaf.Row) -> list[dict[str, Any]]:
        return [
            {"key": "0", "slot": 0, "out_id": "X0"},
            {"key": "1", "slot": 1, "out_id": "X1"},
        ]

    # Run first over tbl_a (single-source), then add tbl_b to the SAME layer -> multi-source adds `source` cleanly!
    b["tbl_a"].run(emit_two, into="multi_out")
    assert "source" not in b["multi_out"].columns
    b["tbl_b"].run(emit_two, into="multi_out")
    assert b["multi_out"].columns[:3] == ["source", "state", "id"]

    # Earlier tbl_a rows get `source = 'tbl_a'` (never NULL) and self-join on (source, state, id, slot) gives 8, not 16!
    self_join = b.sql(
        "SELECT count(*) FROM multi_out a JOIN multi_out b USING (source, state, id, slot)"
    ).fetchone()
    assert self_join == (8,)
    sources_seen = sorted(r[0] for r in b.sql("SELECT DISTINCT source FROM multi_out").fetchall())
    assert sources_seen == ["tbl_a", "tbl_b"]
    b.close()


def test_rule3_tool_column_name_collision_refused(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("dispatches", [{"record_id": "D-1", "story": "alpha"}], key="record_id")

    @laceleaf.tool(columns={"record_id": str, "val": str})
    def colliding(row: laceleaf.Row) -> dict[str, Any]:
        return {"record_id": "DIFFERENT", "val": "ok"}

    with pytest.raises(LaceleafError) as exc_plan:
        b["dispatches"].plan(colliding, into="bad")
    assert exc_plan.value.code == "name_collision"

    with pytest.raises(LaceleafError) as exc_prev:
        b["dispatches"].run(colliding)
    assert exc_prev.value.code == "name_collision"

    with pytest.raises(LaceleafError) as exc_run:
        b["dispatches"].run(colliding, into="bad")
    assert exc_run.value.code == "name_collision"
    b.close()


def test_file_page_clip_75s_two_window_sizes_and_plugin_keys(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    pdf = _make_pdf(tmp_path / "filing.pdf", 3)
    b.add_files("filings", [pdf])

    @laceleaf.tool(columns={"chars": int})
    def count_chars(page: laceleaf.Page) -> dict[str, Any]:
        return {"chars": len(page.text())}

    @laceleaf.tool(columns={"words": int})
    def count_words(page: laceleaf.Page) -> dict[str, Any]:
        return {"words": len(page.text().split())}

    b.pages("filings").run(count_chars, into="page_chars")
    b.pages("filings").run(count_words, into="page_words")
    assert b["page_chars"].columns[:2] == ["file", "page"]
    page_join = b.sql(
        "SELECT file, page, c.chars, w.words FROM page_chars c JOIN page_words w USING (file, page) ORDER BY page"
    ).fetchall()
    assert [(r[0], r[1]) for r in page_join] == [("filing.pdf", 1), ("filing.pdf", 2), ("filing.pdf", 3)]

    # Codex #2689/#2691 75-second audio test: 30s and 60s windows both produce a 60->75 tail clip!
    wav = _make_wav(tmp_path / "council.wav", 75)
    b.add_files("recordings", [wav])

    @laceleaf.tool(columns={"t0": float, "t1": float, "note": str})
    def mark_clip(clip: laceleaf.Clip) -> dict[str, Any]:
        # Tool can freely declare t0 and t1 because clip natural keys use clip_step, clip_t0, clip_t1!
        return {"t0": clip.t0, "t1": clip.t1, "note": f"{int(clip.step)}s:{int(clip.t0)}-{int(clip.t1)}"}

    b.clips("recordings", seconds=30).run(mark_clip, into="clips_all")
    b.clips("recordings", seconds=60).run(mark_clip, into="clips_all")
    assert b["clips_all"].columns[:4] == ["file", "clip_step", "clip_t0", "clip_t1"]

    rows = b.sql(
        "SELECT clip_t0, clip_t1, clip_step, note FROM clips_all ORDER BY clip_step, clip_t0"
    ).fetchall()
    assert rows == [
        (0.0, 30.0, 30.0, "30s:0-30"),
        (30.0, 60.0, 30.0, "30s:30-60"),
        (60.0, 75.0, 30.0, "30s:60-75"),
        (0.0, 60.0, 60.0, "60s:0-60"),
        (60.0, 75.0, 60.0, "60s:60-75"),
    ]
    # Exact unit identity uses (file, clip_step, clip_t0) -> 5 distinct units (5 rows on self-join).
    assert b.sql("SELECT count(*) FROM clips_all a JOIN clips_all b USING (file, clip_step, clip_t0)").fetchone() == (5,)
    # Matching identical footage across window sizes uses (file, clip_t0, clip_t1) -> matches 60->75 pair!
    same_footage = b.sql(
        "SELECT a.clip_step, b.clip_step, a.clip_t0, a.clip_t1 "
        "FROM clips_all a JOIN clips_all b USING (file, clip_t0, clip_t1) "
        "WHERE a.clip_step < b.clip_step"
    ).fetchall()
    assert same_footage == [(30.0, 60.0, 60.0, 75.0)]

    # Whole-set layers (Rule 5) have NO per-unit natural key columns.
    @laceleaf.tool(columns={"total_files": int}, input="selection")
    def count_all(sel: Any) -> list[dict[str, Any]]:
        return [{"total_files": len(sel)}]

    b["recordings"].run(count_all, into="summary_all")
    assert "file" not in b["summary_all"].columns

    # Plugin units carry (file, unit_id).
    laceleaf.register_unit_adapter(
        "line_unit",
        suffixes=[".txt"],
        enumerate_file=lambda p: [(f"L{i}", {"body": line}) for i, line in enumerate(p.read_text().splitlines(), 1)],
    )
    try:
        txt = tmp_path / "notes.txt"
        txt.write_text("alpha\nbeta\n", encoding="utf-8")
        b.add_files("notes", [txt])

        @laceleaf.tool(columns={"upper": str})
        def shout(u: laceleaf.PluginUnit) -> dict[str, Any]:
            return {"upper": str(u["body"]).upper()}

        b.parts("notes", "line_unit").run(shout, into="shouted")
        assert b["shouted"].columns[:2] == ["file", "unit_id"]
        assert b.sql("SELECT file, unit_id, upper FROM shouted ORDER BY unit_id").fetchall() == [
            ("notes.txt", "L1", "ALPHA"),
            ("notes.txt", "L2", "BETA"),
        ]
    finally:
        laceleaf.unregister_unit_adapter("line_unit")
    b.close()


def test_domain_source_key_and_downstream_inherited_discriminator_survive_reopen(tmp_path: Path) -> None:
    """Codex #2697 probes:
    1. Table `docs` keyed by a domain column named `source` ('city', 'county') preserves domain values.
    2. Multi-source parent (`east`, `west` keyed by `id='007'`) propagates `source` discriminator to child layer.
    Both verified before and after reopening the bucket from disk.
    """
    bucket_path = tmp_path / "b"
    b = laceleaf.open(bucket_path, create=True)

    # Probe 1: single-source table with domain key literally named `source`.
    b.add_table("docs", [{"source": "city", "val": 1}, {"source": "county", "val": 2}], key="source")

    @laceleaf.tool(columns={"doubled": int})
    def double_val(row: laceleaf.Row) -> dict[str, Any]:
        return {"doubled": int(row["val"]) * 2}

    preview = b["docs"].run(double_val)
    assert {r["source"] for r in preview} == {"city", "county"}

    b["docs"].run(double_val, into="docs_doubled")
    joined_before = b.sql(
        "SELECT source, d.val, r.doubled FROM docs d JOIN docs_doubled r USING (source) ORDER BY source"
    ).fetchall()
    assert joined_before == [("city", 1, 2), ("county", 2, 4)]

    # Adding a second table to `docs_doubled` would need synthetic `source` -> refused cleanly with name_collision.
    b.add_table("docs_other", [{"source": "state", "val": 3}], key="source")
    with pytest.raises(LaceleafError) as exc_col:
        b["docs_other"].run(double_val, into="docs_doubled")
    assert exc_col.value.code == "name_collision"

    # Probe 2: multi-source `flags` (`east`, `west` both with id='007') -> downstream child over `flags`.
    b.add_table("east", [{"id": "007", "txt": "e"}], key="id")
    b.add_table("west", [{"id": "007", "txt": "w"}], key="id")

    @laceleaf.tool(columns={"tag": str})
    def make_flag(row: laceleaf.Row) -> dict[str, Any]:
        return {"tag": f"flag_{row['txt']}"}

    b["east"].run(make_flag, into="flags")
    b["west"].run(make_flag, into="flags")
    assert b.sql("SELECT source, id, tag FROM flags ORDER BY source").fetchall() == [
        ("east", "007", "flag_e"),
        ("west", "007", "flag_w"),
    ]

    @laceleaf.tool(columns={"score": int})
    def score_flag(row: laceleaf.Row) -> dict[str, Any]:
        return {"score": 1 if row["tag"] == "flag_e" else 2}

    b["flags"].run(score_flag, into="child_scores")
    assert b["child_scores"].columns[:2] == ["source", "id"]
    parent_child = b.sql(
        "SELECT source, id, f.tag, c.score FROM flags f JOIN child_scores c USING (source, id) ORDER BY source"
    ).fetchall()
    assert parent_child == [("east", "007", "flag_e", 1), ("west", "007", "flag_w", 2)]
    b.close()

    # Reopen from disk and verify both joins remain exact!
    with laceleaf.open(bucket_path) as reopened:
        assert reopened.sql(
            "SELECT source, d.val, r.doubled FROM docs d JOIN docs_doubled r USING (source) ORDER BY source"
        ).fetchall() == [("city", 1, 2), ("county", 2, 4)]
        assert reopened.sql(
            "SELECT source, id, f.tag, c.score FROM flags f JOIN child_scores c USING (source, id) ORDER BY source"
        ).fetchall() == [("east", "007", "flag_e", 1), ("west", "007", "flag_w", 2)]


def test_refuses_mixing_file_unit_kinds_in_one_layer(tmp_path: Path) -> None:
    """Claude #2702: a layer cannot mix file units and page/clip units across runs or in one selection."""
    b = laceleaf.open(tmp_path / "b", create=True)
    pdf = _make_pdf(tmp_path / "doc.pdf", 2)
    b.add_files("filings", [pdf])

    @laceleaf.tool(columns={"tag": str})
    def tag_unit(u: laceleaf.Unit) -> dict[str, Any]:
        return {"tag": type(u).__name__}

    # Run 1 over files -> natural key is (file).
    assert b["filings"].run(tag_unit, into="mixed_guard").summary.with_results == 1
    assert b["mixed_guard"].columns[:1] == ["file"]
    assert "page" not in b["mixed_guard"].columns

    # Run 2 over pages into the SAME layer -> refused cleanly naming both unit kinds; layer stays untouched.
    with pytest.raises(LaceleafError) as exc_cross_run:
        b.pages("filings").run(tag_unit, into="mixed_guard")
    assert exc_cross_run.value.code == "columns_differ"
    assert "file" in str(exc_cross_run.value) and "page" in str(exc_cross_run.value)
    assert b["mixed_guard"].columns[:1] == ["file"]
    assert "page" not in b["mixed_guard"].columns

    # Single mixed selection containing both file refs and page refs -> refused before running.
    mixed_sel = b.sql("SELECT unit_ref FROM filings").union(b.pages("filings").project("unit_ref"))
    with pytest.raises(LaceleafError) as exc_same_run:
        b.run(tag_unit, over=mixed_sel, into="mixed_single")
    assert exc_same_run.value.code == "columns_differ"
    assert "file" in str(exc_same_run.value) and "page" in str(exc_same_run.value)
    assert "mixed_single" not in b.names()

    # An empty/unfilled first run does NOT lock the unit kind: second nonempty run over pages succeeds.
    @laceleaf.tool(columns={"tag": str})
    def empty_then_pages(u: laceleaf.Unit) -> list[dict[str, Any]]:
        return [] if isinstance(u, laceleaf.File) else [{"tag": f"p{u.number}"}]

    assert b["filings"].run(empty_then_pages, into="unfilled_ok").summary.with_results == 0
    assert b.pages("filings").run(empty_then_pages, into="unfilled_ok").summary.with_results == 2
    assert b["unfilled_ok"].columns[:2] == ["file", "page"]
    b.close()


