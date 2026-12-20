"""Focused tests for unsaved runs: Preview, SessionCache, _plan_unsaved, and run_unsaved."""
from __future__ import annotations

import gc
from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError, Stop
from laceleaf.pipeline import calls as run_core
from laceleaf.pipeline import inputs as run_inputs
from laceleaf.pipeline.plan import _PLAIN_SOURCE_SIG, RunOptions, build_spec, check_layer, close_spec, select_units
from laceleaf.pipeline.run import Preview, SessionCache, TrackedGlobalWarning, _cache_key


def _head(b: laceleaf.Bucket) -> int:
    return b.catalog.head_revision()


def test_unsaved_run_no_cap_order_empty_pdf_citations_and_zero_writes(b: laceleaf.Bucket, tmp_path: Path) -> None:
    rows = b.add_table("rows", [{"id": i, "body": f"record {i}"} for i in range(1, 26)], key="id")
    pdf = make_pdf(tmp_path / "filing.pdf", ["Case RV-CV-2026-00418 Complaint"])
    filings = b.add_files("filings", [pdf])
    rev_before = _head(b)

    calls: list[int] = []

    @laceleaf.tool(columns={"val": str})
    def tag(row: laceleaf.Row) -> dict[str, object]:
        calls.append(row["id"])
        return {"val": row["body"], "cite": row.cite(row["body"], field="body")}

    # Whole relation unsaved run has no 20-row cap and writes nothing.
    res_all = rows.run(tag)
    assert isinstance(res_all, Preview)
    assert (res_all.processed, len(res_all), len(calls)) == (25, 25, 25)
    assert res_all.summary.processed == 25 and res_all.summary.with_results == 25
    assert isinstance(res_all[0]["cite"][0], laceleaf.Citation)
    assert res_all[0]["cite"][0].text == res_all[0]["val"]
    assert b.read(res_all[0]["cite"][0].ref).text == res_all[0]["val"]
    assert _head(b) == rev_before

    # Explicit limit + reuse=False bounds work cleanly.
    calls.clear()
    res_3 = rows.limit(3).run(tag, reuse=False)
    assert (res_3.processed, len(res_3), len(calls)) == (3, 3, 3)

    # Ordered SQL selecting only unit_ref still loads full row values and preserves order.
    res_desc = b.sql("SELECT unit_ref FROM rows WHERE id <= 3 ORDER BY id DESC").run(tag, reuse=False)
    assert [r["id"] for r in res_desc] == [3, 2, 1]

    # Empty selection executes zero calls.
    calls.clear()
    res_empty = b.sql("SELECT unit_ref FROM rows WHERE id < 0").run(tag)
    assert (res_empty.processed, len(res_empty), calls) == (0, 0, [])

    # Unsaved run over PDF pages returns resolved Citations with path and highlights, and writes nothing.
    @laceleaf.tool(columns={"case_no": str})
    def find_case(page: laceleaf.Page) -> dict[str, object]:
        return {"case_no": "RV-CV-2026-00418", "cite": page.cite("RV-CV-2026-00418")}

    res_pdf = b.pages(filings).run(find_case)
    assert len(res_pdf) == 1
    cite = res_pdf[0]["cite"][0]
    assert isinstance(cite, laceleaf.Citation) and cite.path is not None and len(cite.highlights()) == 1
    assert _head(b) == rev_before

    with laceleaf.open(b.path) as reopened:
        assert reopened.sql("SELECT count(*) FROM citations").fetchone() == (0,)


def test_session_cache_reuse_empty_paid_entry_pinning_and_promotion_payload(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "empty"}], key="id")
    calls: list[int] = []

    @laceleaf.tool(columns={"out": str, "src": laceleaf.Citation}, paid=True)
    def classify(row: laceleaf.Row):
        calls.append(row["id"])
        laceleaf.report_usage("gpt-test", tokens_in=10, tokens_out=4)
        if row["text"] == "empty":
            return []
        return {"out": row["text"].upper(), "src": row.cite(row["text"], field="text")}

    # Plan before running shows 2 paid calls.
    p0 = b.plan(classify, over="items")
    assert (p0.to_run, p0.paid_calls, p0.reused, p0.reused_from_preview) == (2, 2, 0, 0)

    # First unsaved run processes both (1 with_results, 1 nothing_found) and caches BOTH including empty [].
    r1 = b["items"].run(classify)
    assert (r1.processed, r1.with_results, r1.nothing_found, r1.reused) == (2, 1, 1, 0)
    assert calls == [1, 2]
    assert r1.usage == {"gpt-test": {"tokens_in": 20, "tokens_out": 8}}

    # Unsaved plan AND saved plan now report 0 paid calls (including the empty-output unit!).
    p_unsaved = b.plan(classify, over="items")
    assert (p_unsaved.to_run, p_unsaved.paid_calls, p_unsaved.reused, p_unsaved.reused_from_preview) == (0, 0, 2, 2)
    p_saved = b.plan(classify, over="items", into="classified")
    assert (p_saved.to_run, p_saved.paid_calls, p_saved.reused, p_saved.reused_from_preview) == (0, 0, 2, 2)

    # Repeat unsaved run reuses both with zero tool calls and clones Citations safely.
    calls.clear()
    r2 = b["items"].run(classify)
    assert (r2.processed, r2.reused, calls) == (0, 2, [])
    assert len(r2) == 1 and isinstance(r2[0]["src"], laceleaf.Citation)

    # Inspect cached promotion payload: keeps original Citation values and only tool-declared columns.
    spec = build_spec(b, classify, RunOptions(over="items", into="classified"))
    try:
        select_units(spec)
        check_layer(spec)
        refs = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())
        hit1 = b._session_cache.get(_cache_key(spec, refs[1], "", _PLAIN_SOURCE_SIG))
        hit2 = b._session_cache.get(_cache_key(spec, refs[2], "", _PLAIN_SOURCE_SIG))
        assert hit1 is not None and hit2 is not None
        assert len(hit1.raw_rows) == 1
        assert set(hit1.raw_rows[0]) == {"out", "src"}
        assert isinstance(hit1.raw_rows[0]["src"], laceleaf.Citation)
        assert hit1.ran_at.tzinfo is not None and hit1.usage is not None
        assert hit2.raw_rows == [] and hit2.display_rows == []
    finally:
        close_spec(spec)

    # Pinning keeps entries alive past cache limit while Preview is held, then evicts on GC.
    b._session_cache_limit = 0
    assert len(b._session_cache._entries) == 2
    del r1, r2
    gc.collect()
    assert len(b._session_cache._entries) == 0


def test_unsaved_reuses_compatible_saved_layer(b: laceleaf.Bucket) -> None:
    b.add_table("docs", [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}], key="id")

    @laceleaf.tool(columns={"upper": str}, version=1)
    def up(row: laceleaf.Row) -> dict[str, str]:
        return {"upper": row["text"].upper()}

    b["docs"].run(up, into="saved_up")

    # Unsaved plan and unsaved run must reuse both rows from saved_up with zero tool calls.
    calls: list[int] = []

    @laceleaf.tool(columns={"upper": str}, name="up", version=1)
    def up_spy(row: laceleaf.Row) -> dict[str, str]:
        calls.append(row["id"])
        return {"upper": row["text"].upper()}

    # Match exact function code by calling `up` directly for saved reuse check.
    p = b.plan(up, over="docs")
    assert (p.to_run, p.reused, p.reused_from_preview) == (0, 2, 0)
    res = b["docs"].run(up)
    assert (res.processed, res.reused) == (0, 2)
    assert sorted((r["id"], r["upper"]) for r in res) == [(1, "HELLO"), (2, "WORLD")]


def test_unsaved_references_using_waiting_batch_selection_parallel_strict_and_stop(b: laceleaf.Bucket) -> None:
    b.add_table(
        "items",
        [
            {"id": 1, "grp": "a", "val": "one"},
            {"id": 2, "grp": "a", "val": "two"},
            {"id": 3, "grp": "b", "val": "three"},
        ],
        key="id",
    )
    b.add_table("lookup", [{"grp": "a", "label": "ALPHA"}, {"grp": "b", "label": "BETA"}], key="grp")

    # Reference (whole and keyed) + keyword arg injection + parallel=2.
    @laceleaf.tool(columns={"joined": str})
    def with_ref(row: laceleaf.Row, *, lookup: list[laceleaf.Row]) -> dict[str, str]:
        all_count = row.reference["lookup"].count("*").fetchall()[0][0]
        return {"joined": f"{row['val']}:{lookup[0]['label']}:{all_count}"}

    res_ref = b["items"].run(with_ref, reference={"lookup": "grp"}, parallel=2)
    assert (res_ref.processed, len(res_ref.failures)) == (3, 0)
    assert sorted(r["joined"] for r in res_ref) == ["one:ALPHA:1", "three:BETA:1", "two:ALPHA:1"]

    # Batch tool with unit.result(...).
    @laceleaf.tool(columns={"v": str})
    def batched(batch: laceleaf.Batch) -> list[laceleaf.Result]:
        return [u.result(v=u["val"].upper()) for u in batch]

    res_batch = b["items"].run(batched, batch=2)
    assert (res_batch.processed, len(res_batch)) == (3, 3)
    assert sorted(r["v"] for r in res_batch) == ["ONE", "THREE", "TWO"]

    # Selection tool with group_by.
    @laceleaf.tool(columns={"vals": str}, input="selection")
    def grp_join(sel: laceleaf.Selection) -> dict[str, str]:
        return {"vals": ",".join(sorted(r["val"] for r in sel))}

    res_sel = b["items"].run(grp_join, group_by="grp")
    assert (res_sel.processed, len(res_sel)) == (2, 2)
    assert sorted((r["grp"], r["vals"]) for r in res_sel) == [("a", "one,two"), ("b", "three")]

    # Upstream using= layer with partial completion produces waiting units + notice.
    b.core.save_view("only_one", "SELECT * FROM items WHERE id = 1")

    @laceleaf.tool(columns={"tag": str}, version=1)
    def stage1(row: laceleaf.Row) -> dict[str, str]:
        return {"tag": f"t:{row['val']}"}

    run_core.run(b.core, stage1, over="only_one", into="s1")

    @laceleaf.tool(columns={"out": str})
    def stage2(row: laceleaf.Row) -> dict[str, str]:
        return {"out": row.using["s1"][0]["tag"]}

    res_use = b["items"].run(stage2, using="s1")
    assert (res_use.processed, res_use.waiting) == (1, 2)
    assert [r["out"] for r in res_use] == ["t:one"]
    assert any("waiting" in n for n in res_use.notices)

    # Non-strict vs strict failure handling.
    @laceleaf.tool(columns={"v": int})
    def flaky(row: laceleaf.Row) -> dict[str, int]:
        if row["id"] == 2:
            raise ValueError("bad two")
        return {"v": row["id"]}

    res_soft = b["items"].run(flaky, strict=False)
    assert (res_soft.processed, res_soft.with_results, len(res_soft.failures)) == (3, 2, 1)
    assert "bad two" in str(res_soft)
    with pytest.raises(LaceleafError) as exc_strict:
        b["items"].run(flaky, strict=True, reuse=False)
    assert exc_strict.value.code == "tool_error" and "bad two" in str(exc_strict.value)

    # Stop halts cleanly and adds a notice.
    @laceleaf.tool(columns={"v": int})
    def stopper(row: laceleaf.Row) -> dict[str, int]:
        if row["id"] == 2:
            raise Stop("quota hit")
        return {"v": row["id"]}

    res_stop = b["items"].run(stopper)
    assert len(res_stop) == 1
    assert any("stopped by the tool: quota hit" in n for n in res_stop.notices)


_TRACKED_COUNTER: list[int] = []


def test_unsaved_files_chunks_display_and_tracked_global_warning(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "memo.pdf", ["Hello world from page one"])
    b.add_files("files", [pdf])
    b.add_table("docs", [{"id": 1, "body": "abcdefghij"}], key="id")

    @laceleaf.tool(columns={"name": str, "pages": int})
    def inspect_file(f: laceleaf.File) -> dict[str, object]:
        return {"name": f.file, "pages": f.page_count or 0}

    res_f = b["files"].run(inspect_file)
    assert (res_f.processed, len(res_f)) == (1, 1)
    assert res_f[0]["name"] == "memo.pdf" and res_f[0]["pages"] == 1
    assert "preview: " in str(res_f)
    assert res_f._repr_html_()

    @laceleaf.tool(columns={"piece": str})
    def read_chunk(ch: laceleaf.Chunk) -> dict[str, str]:
        return {"piece": ch.text}

    res_ch = b.chunks("docs", chars=5, field="body").run(read_chunk)
    assert (res_ch.processed, sorted(r["piece"] for r in res_ch)) == (2, ["abcde", "fghij"])

    _TRACKED_COUNTER.clear()

    @laceleaf.tool(columns={"n": int})
    def mutates_global(row: laceleaf.Row) -> dict[str, int]:
        _TRACKED_COUNTER.append(row["id"])
        return {"n": len(_TRACKED_COUNTER)}

    with pytest.warns(TrackedGlobalWarning, match="_TRACKED_COUNTER"):
        b["docs"].run(mutates_global)


def test_unsaved_rejects_wrong_types_and_foreign_citations_without_caching(b: laceleaf.Bucket) -> None:
    items = b.add_table("items", [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}], key="id")
    b.add_table("refs", [{"id": 1, "note": "allowed ref"}], key="id")
    refs = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())

    # 1. Wrong column type fails in non-strict and strict modes, caches nothing, and leaks no citations.
    @laceleaf.tool(columns={"count": int})
    def wrong_type(row: laceleaf.Row):
        return [
            {"count": 1, "cite": row.cite(row["text"], field="text")},
            {"count": {"invalid": "integer"}},
        ]

    res_bad_type = items.filter("id = 1").run(wrong_type, strict=False)
    assert res_bad_type.summary.failed == 1 and len(res_bad_type) == 0
    assert len(b._session_cache._entries) == 0
    assert len(b.core._unsaved_cites) == 0
    # Must not be reused on subsequent plan or run.
    assert b.plan(wrong_type, over=items.filter("id = 1")).to_run == 1
    with pytest.raises(LaceleafError) as exc_type:
        items.filter("id = 1").run(wrong_type, strict=True)
    assert exc_type.value.code == "invalid_result"
    assert len(b._session_cache._entries) == 0

    # 2. Foreign unit citation string is rejected in non-strict and strict modes and never cached.
    @laceleaf.tool(columns={"src": laceleaf.Citation})
    def mismatched_str(row: laceleaf.Row):
        return {"src": f"unit:{refs[2]}"}

    res_bad_cite = items.filter("id = 1").run(mismatched_str, strict=False)
    assert res_bad_cite.summary.failed == 1 and len(res_bad_cite) == 0
    assert len(b._session_cache._entries) == 0
    assert b.plan(mismatched_str, over=items.filter("id = 1")).to_run == 1
    with pytest.raises(LaceleafError) as exc_cite:
        items.filter("id = 1").run(mismatched_str, strict=True)
    assert exc_cite.value.code == "citation_mismatch"
    assert len(b._session_cache._entries) == 0

    # 3. Foreign Citation object (pointing at row 2) is also rejected.
    foreign_cite = b.cite(refs[2], "two", field="text")
    b.core._unsaved_cites.clear()

    @laceleaf.tool(columns={"src": laceleaf.Citation})
    def mismatched_obj(row: laceleaf.Row):
        return {"src": foreign_cite}

    res_bad_obj = items.filter("id = 1").run(mismatched_obj, strict=False)
    assert res_bad_obj.summary.failed == 1 and len(res_bad_obj) == 0
    assert len(b._session_cache._entries) == 0
    assert len(b.core._unsaved_cites) == 0

    # 4. Valid citation from a declared keyed reference succeeds and caches normally.
    @laceleaf.tool(columns={"src": laceleaf.Citation})
    def from_ref(row: laceleaf.Row, *, refs: list[laceleaf.Row]):
        return {"src": refs[0].cite("allowed ref", field="note")}

    res_ok = items.filter("id = 1").run(from_ref, reference={"refs": "id"}, strict=True)
    assert (res_ok.processed, len(res_ok), res_ok.summary.failed) == (1, 1, 0)
    assert isinstance(res_ok[0]["src"], laceleaf.Citation)
    assert b.read(res_ok[0]["src"].ref).text == "allowed ref"


def test_unsaved_rejects_cross_bucket_citation_and_preserves_attached_evidence(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    with laceleaf.open(tmp_path / "other", create=True) as other:
        foreign = other.add_table("items", [{"id": 1, "body": "first"}], key="id")
        local = b.add_table("items", [{"id": 1, "body": "other"}], key="id")

        @laceleaf.tool(columns={"src": laceleaf.Citation})
        def mint(row: laceleaf.Row):
            return {"src": row.cite(row["body"], field="body")}

        foreign_cite = foreign.run(mint)[0]["src"]

        @laceleaf.tool(columns={"src": laceleaf.Citation}, version="1")
        def forward_foreign(row: laceleaf.Row):
            return {"src": foreign_cite}

        res = local.run(forward_foreign)
        assert res.summary.failed == 1 and len(res) == 0
        assert len(b._session_cache._entries) == 0

        # Explicitly attached edition citation carried on this bucket is preserved.
        attached_ref = "edition/ed1/docs:1.0#0-5"
        attached_cite = laceleaf.Citation(
            attached_ref, "docs:1.0", "docs", foreign_cite.location, quote="first", _bucket_id=other.core.bucket_id
        )
        b.core.register_attached_edition("ed1", carried_refs=[attached_ref], resolver=lambda _: attached_cite)

        @laceleaf.tool(columns={"src": laceleaf.Citation}, version="2")
        def forward_attached(row: laceleaf.Row):
            return {"src": attached_cite}

        res_att = local.run(forward_attached, strict=True)
        assert (res_att.processed, len(res_att), res_att.summary.failed) == (1, 1, 0)
        assert res_att[0]["src"].ref == attached_ref


def test_unsaved_unit_build_pages_chunks_clips_and_held_replacement(b: laceleaf.Bucket, tmp_path: Path) -> None:
    from conftest import make_wav

    pdf = make_pdf(tmp_path / "memo.pdf", ["Page one", "Page two"])
    txt = tmp_path / "note.txt"
    txt.write_text("hello world")
    wav = make_wav(tmp_path / "clip.wav", seconds=2.0)
    b.add_files("files", [pdf, txt, wav])
    b.format_views()
    b.add_table("docs", [{"id": 9, "body": "abcdefghij"}], key="id")

    # 1. Pages via unit_build.build_unit
    @laceleaf.tool(columns={"p": int})
    def read_page(page: laceleaf.Page):
        return {"p": page.number, "cite": page.cite()}

    res_p = b.pages("files").run(read_page, strict=True)
    assert sorted((r["file"], r["page"], r["p"]) for r in res_p) == [("memo.pdf", 1, 1), ("memo.pdf", 2, 2)]

    # 2. File and table chunks via unit_build.build_unit (verifying keys + chunk.cite())
    @laceleaf.tool(columns={"piece": str})
    def read_chunk(ch: laceleaf.Chunk):
        return {"piece": ch.text, "cite": ch.cite()}

    res_fc = b.chunks("files", chars=5).run(read_chunk, strict=True)
    assert [(r["file"], r["chunk_field"], r["char_start"], r["char_end"], r["piece"]) for r in res_fc] == [
        ("note.txt", "text", 0, 5, "hello"),
        ("note.txt", "text", 5, 10, " worl"),
        ("note.txt", "text", 10, 11, "d"),
    ]
    assert res_fc[0]["cite"][0].quote == "hello"

    res_tc = b.chunks("docs", chars=5, field="body").run(read_chunk, strict=True)
    assert [(r["id"], r["chunk_field"], r["char_start"], r["char_end"], r["piece"]) for r in res_tc] == [
        (9, "body", 0, 5, "abcde"),
        (9, "body", 5, 10, "fghij"),
    ]

    # 3. Clips via unit_build.build_unit carry clip_step, clip_t0, clip_t1
    @laceleaf.tool(columns={"dur": float})
    def read_clip(clip: laceleaf.Clip):
        return {"dur": clip.duration, "cite": clip.cite()}

    res_c = b.clips("files", seconds=1.0).run(read_clip, strict=True)
    assert [(r["file"], r["clip_step"], r["clip_t0"], r["clip_t1"], r["dur"]) for r in res_c] == [
        ("clip.wav", 1.0, 0.0, 1.0, 1.0),
        ("clip.wav", 1.0, 1.0, 2.0, 1.0),
    ]

    # 4. Held selection stays pinned to its snapshot when another file is added, and refuses stale replaced units.
    held = b["files"].filter("kind = 'text'")
    extra = tmp_path / "extra.txt"
    extra.write_text("second file")
    b.add_files("files", [extra])

    @laceleaf.tool(columns={"content": str})
    def read_text_file(f: laceleaf.File):
        return {"content": Path(f.path).read_text()}

    res_held = held.run(read_text_file, strict=True)
    assert [(r["file"], r["content"]) for r in res_held] == [("note.txt", "hello world")]
    res_head = b["files"].filter("kind = 'text'").run(read_text_file, strict=True)
    assert sorted((r["file"], r["content"]) for r in res_head) == [
        ("extra.txt", "second file"),
        ("note.txt", "hello world"),
    ]

    txt.write_text("NEW CONTENT")
    b.add_files("files", [txt])
    with pytest.raises(LaceleafError) as exc_stale:
        held.run(read_text_file, strict=True)
    assert exc_stale.value.code == "gone"


def test_unsaved_scalar_only_skips_carried_ref_lookups_and_checks_citations_lazily(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table(
        "src",
        [{"id": i, "val": i * 10, "body": f"evidence for row {i}"} for i in range(1, 7)],
        key="id",
    )

    @laceleaf.tool(columns={"val": int})
    def emit_up(row: laceleaf.Row) -> dict[str, object]:
        return {"val": row["val"], "cite": row.cite(row["body"], field="body")}

    b["src"].run(emit_up, into="up", strict=True)
    upstream_cites = dict(b.sql("SELECT id, cite[1] FROM up").fetchall())
    assert len(upstream_cites) == 6

    real_carried = run_inputs._carried_refs_for_units
    carried_calls = 0

    def counting_carried(*args, **kwargs):
        nonlocal carried_calls
        carried_calls += 1
        return real_carried(*args, **kwargs)

    monkeypatch.setattr(run_inputs, "_carried_refs_for_units", counting_carried)

    # Scalar-only tool (with implicit cite column) must perform zero carried-ref lookups.
    @laceleaf.tool(columns={"val": int})
    def scalar_only(row: laceleaf.Row) -> dict[str, int]:
        return {"val": row["val"]}

    res_scalar = b["up"].run(scalar_only, strict=True)
    assert (res_scalar.processed, len(res_scalar), carried_calls) == (6, 6, 0)
    assert sorted((r["id"], r["val"]) for r in res_scalar) == [(i, i * 10) for i in range(1, 7)]
    assert all(r["cite"] is None for r in res_scalar)

    # Forwarding a valid upstream citation resolves allowed refs once per unit and reuses it across records.
    @laceleaf.tool(columns={"val": int})
    def forward_valid(row: laceleaf.Row) -> list[dict[str, object]]:
        return [
            {"val": row["val"], "cite": row["cite"]},
            {"val": row["val"] + 1, "cite": row["cite"]},
        ]

    res_valid = b["up"].run(forward_valid, strict=True)
    assert (res_valid.processed, len(res_valid), carried_calls) == (6, 12, 6)
    for rec in res_valid:
        assert isinstance(rec["cite"][0], laceleaf.Citation)
        assert rec["cite"][0].ref == upstream_cites[rec["id"]]

    # Forwarding a foreign citation from another row still fails with citation_mismatch.
    foreign_cite = upstream_cites[2]

    @laceleaf.tool(columns={"val": int})
    def forward_foreign(row: laceleaf.Row) -> dict[str, object]:
        return {"val": row["val"], "cite": foreign_cite}

    carried_calls = 0
    with pytest.raises(LaceleafError) as exc_foreign:
        b["up"].filter("id = 1").run(forward_foreign, strict=True)
    assert exc_foreign.value.code == "citation_mismatch"
    assert carried_calls == 1
