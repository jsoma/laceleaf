import multiprocessing

import pytest

import laceleaf
from laceleaf.core import bind as core_bind
from laceleaf.core.engine import Core
from laceleaf.pipeline.calls import run
from laceleaf.storage.sqlite import SQLiteCatalog


def desk(path):
    return Core(SQLiteCatalog(path / "catalog"), path)


@laceleaf.tool(columns={"id": int, "answer": str}, version=1)
def summarize(row, *, refs):
    return {"id": row["id"], "answer": row["award"] + refs[0]["label"]}


@laceleaf.tool(columns={"answer": str}, version=1)
def summarize_saved(row):
    return {"answer": row["award"] + row.reference_rows("refs")[0]["label"]}


def worker(path, enter, resume):
    @laceleaf.tool(columns={"answer": str}, name="summarize_saved", version=1)
    def paused(row):
        if row["id"] == 1:
            enter.set()
            assert resume.wait(20)
        return summarize_saved.fn(row)

    with laceleaf.open(path) as b:
        b.run(paused, over="awards", into="answers", reference={"refs": "id"})


@pytest.mark.parametrize("edit", ["source", "reference", "unrelated"])
def test_reporter_mid_call(tmp_path, edit):
    path = tmp_path / "b"
    with laceleaf.open(path, create=True) as b:
        b.add_table("awards", [{"id": i, "award": "old"} for i in (1, 2)], key="id")
        b.add_table("refs", [{"id": i, "label": "A"} for i in (1, 2)], key="id")
    ctx = multiprocessing.get_context("spawn")
    enter, resume = ctx.Event(), ctx.Event()
    p = ctx.Process(target=worker, args=(path, enter, resume))
    p.start()
    with laceleaf.open(path) as b:
        try:
            assert enter.wait(15)
            with pytest.raises(laceleaf.LaceleafError) as busy:
                b.run(summarize_saved, over="awards", into="answers", reference={"refs": "id"})
            assert busy.value.code == "bucket_busy"
            if edit == "source":
                b.add_table("awards", [{"id": 1, "award": "new"}], key="id")
            elif edit == "reference":
                b.add_table("refs", [{"id": 1, "label": "B"}], key="id")
            else:
                b.add_table("decisions", [{"value": "ok"}], key="id", sequence="id")
        finally:
            resume.set()
            p.join(20)
            if p.is_alive():
                p.kill()
                p.join()
        assert p.exitcode == 0
        expected = [(2, "oldA")]
        if edit == "unrelated":
            expected.insert(0, (1, "oldA"))
        assert b.sql("select id, answer from answers order by id").fetchall() == expected
        result = b.run(summarize_saved, over="awards", into="answers", reference={"refs": "id"}).summary
        assert result.reused == len(expected)
        assert result.processed == 2 - len(expected)
        first = {"source": "newA", "reference": "oldB", "unrelated": "oldA"}[edit]
        assert b.sql("select answer from answers order by id").fetchall() == [(first,), ("oldA",)]


def test_interrupted_retry_reuses_empty_and_multirow_units(tmp_path):
    calls = []

    @laceleaf.tool(columns={"n": int}, version=1)
    def extract(row):
        calls.append(row["id"])
        if row["id"] == 1:
            return []
        if row["id"] == 3 and calls.count(3) == 1:
            raise KeyboardInterrupt
        return [{"n": row["id"]}, {"n": row["id"]}]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in (1, 2, 3)], key="id")
        with pytest.raises(KeyboardInterrupt):
            b.run(extract, over="items", into="answers")
        result = b.run(extract, over="items", into="answers").summary
        assert calls == [1, 2, 3, 3]
        assert result.reused == 2
        assert any("interrupted" in notice for notice in result.notices)
        assert b.sql("select n from answers order by n").fetchall() == [(n,) for n in (2, 2, 3, 3)]


def test_unit_dropped_when_its_input_changes_mid_run(tmp_path):
    path = tmp_path / "b"

    @laceleaf.tool(columns={"answer": str}, version=1)
    def answer(row):
        if row["id"] == 1:
            with laceleaf.open(path) as other:
                other.add_table("awards", [{"id": 1, "award": "new"}], key="id")
        return {"answer": row["award"]}

    with laceleaf.open(path, create=True) as b:
        b.add_table("awards", [{"id": i, "award": "old"} for i in (1, 2)], key="id")
        summary = b.run(answer, over="awards", into="answers").summary
        assert (summary.processed, summary.dropped) == (2, 1)
        assert ", 1 dropped (input changed during the run)" in str(summary)
        assert b.sql("select answer from answers").fetchall() == [("old",)]


def slow_worker(path, entered, finished):
    import time

    @laceleaf.tool(columns={"v": int}, version=1)
    def slow(row):
        if row["id"] == 2:
            entered.set()
            time.sleep(2)
            finished.set()
        return {"v": row["id"]}

    run(desk(path), slow, over="items", into="answers", flush_units=1)


def test_first_flush_and_reporter_append_during_two_second_call(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("items", [{"id": 1}, {"id": 2}], keys=["id"])
    ctx = multiprocessing.get_context("spawn")
    entered, finished = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=slow_worker, args=(tmp_path, entered, finished))
    proc.start()
    try:
        assert entered.wait(15)
        assert core.query_rows("select v from answers") == [{"v": 1}]
        core.write_keyed("decisions", [{"id": 1, "note": "reporter"}], keys=["id"])
        assert not finished.is_set()
    finally:
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
    assert proc.exitcode == 0
    assert core.query_rows("select v from answers order by v") == [{"v": 1}, {"v": 2}]


def test_view_data_changes_reuse_by_consumed_value(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("base", [{"id": i, "award": str(i)} for i in (1, 2, 3)], key="id")
        b.save_view("awards", "SELECT * FROM base")
        b.add_table("rules", [{"id": 1, "label": "A"}], key="id")
        b.save_view("refs", "SELECT * FROM rules")

        @laceleaf.tool(columns={"n": int}, version=1)
        def count(row):
            if row["id"] == 1:
                b.add_table("rules", [{"id": 99, "label": "unmatched"}], key="id")
            return {"n": len(row.reference_rows("refs"))}

        opts = dict(over="awards", into="answers", reference={"refs": "id"})
        first = b.run(count, **opts).summary
        assert first.processed == 3
        # No unit was dropped as stale: the mid-run edit touched no row a unit consumed.
        assert b.sql("SELECT count(*) FROM answers").fetchone() == (3,)
        b.add_table("base", [{"id": 2, "award": "edited"}], key="id")
        second = b.run(count, **opts).summary
        assert (second.processed, second.reused) == (1, 2)


@pytest.mark.parametrize("projection", ["NULL::VARCHAR", "42::BIGINT"])
def test_invalid_source_identity_is_reported(tmp_path, projection):
    core = desk(tmp_path)
    core.save_view("bad", f"SELECT 1::{projection.split('::')[1]} AS unit_ref UNION ALL SELECT {projection}")
    with pytest.raises(laceleaf.LaceleafError) as e:
        run(core, lambda row: {}, columns={}, over="bad", into="answer")
    assert e.value.code == "invalid_argument"


def test_reference_projection_without_unit_ref(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("awards", [{"id": 1, "award": "old"}], keys=["id"])
    core.write_keyed("rules", [{"id": 1, "label": "A"}], keys=["id"])
    core.save_view("refs", "SELECT id,label FROM rules")
    assert run(core, summarize, over="awards", into="answers", reference={"refs": "id"}).processed == 1


def test_failed_interrupt_flush_preserves_original(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("items", [{"id": i} for i in (1, 2)], keys=["id"])

    @laceleaf.tool(columns={"v": int}, version=1)
    def interrupt(row):
        if row["id"] == 2:
            core.write_keyed("answers", [{"id": 1}], keys=["id"])
            raise KeyboardInterrupt("operator stopped")
        return {"v": 3}

    with pytest.raises(KeyboardInterrupt, match="operator stopped") as e:
        run(core, interrupt, over="items", into="answers")
    assert isinstance(e.value.__cause__, laceleaf.LaceleafError)
    assert e.value.__cause__.code == "layer_changed"


def test_status_relation_visible_with_empty_outputs_reuse_and_non_strict_failures(tmp_path):
    import datetime

    b = laceleaf.open(tmp_path / "b", create=True)
    core = b.core
    b.add_table("items", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")
    refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM items")}
    fail_ids = {3}

    @laceleaf.tool(columns={"v": int}, version=1)
    def classify(row):
        if row["id"] in fail_ids:
            raise RuntimeError(f"boom {row['id']}")
        if row["id"] == 2:
            return []
        return {"v": row["id"] * 10}

    t0 = datetime.datetime.now(datetime.UTC)
    first = b.run(classify, over="items", into="answers", strict=False).summary
    t1 = datetime.datetime.now(datetime.UTC)

    assert (first.processed, first.with_results, first.nothing_found, first.failed, first.waiting, first.reused) == (
        3, 1, 1, 1, 0, 0
    )
    assert set(core.public_names()) == {"items", "answers"}
    with core.catalog.read() as rev:
        assert "answers_status" in rev.relations
        assert "_status__answers" in rev.relations
        assert rev.relations["answers_status"].meta.get("internal") is True
        assert rev.relations["answers_status"].meta.get("status_for") == "answers"

    expected_cols = {
        "unit_ref", "state", "made_by", "message", "code", "last_attempt",
        "live", "seq", "fn", "recipe_sig", "run_sig", "using_sig",
        "results_sig", "ran_at", "tokens_in", "tokens_out", "model", "file", "page",
    }
    status_rows = {r["unit_ref"]: r for r in core.query_rows("SELECT * FROM answers_status")}
    assert len(status_rows) == 3
    assert expected_cols <= set(status_rows[refs[1]])

    for done_id, expected_state in ((1, "done"), (2, "nothing_found")):
        rec = status_rows[refs[done_id]]
        assert rec["state"] == expected_state
        assert rec["last_attempt"] == expected_state
        assert rec["live"] is not None and rec["live"] == rec["seq"]
        assert rec["made_by"] == "classify"
        assert rec["fn"]
        assert rec["recipe_sig"] and rec["run_sig"]
        assert isinstance(rec["ran_at"], datetime.datetime) and rec["ran_at"].tzinfo is not None
        assert t0 - datetime.timedelta(seconds=2) <= rec["ran_at"].astimezone(datetime.UTC) <= t1 + datetime.timedelta(seconds=2)

    failed_rec = status_rows[refs[3]]
    assert failed_rec["state"] == "failed"
    assert failed_rec["last_attempt"] == "failed"
    assert failed_rec["code"] == "tool_error"
    assert failed_rec["message"] == "boom 3"
    assert failed_rec["live"] is None

    # Fix item 3: items 1 and 2 are reused (must not increment with_results or nothing_found).
    fail_ids.clear()
    second = b.run(classify, over="items", into="answers", strict=False).summary
    assert (second.processed, second.with_results, second.nothing_found, second.failed, second.reused) == (
        1, 1, 0, 0, 2
    )
    status_after = {r["unit_ref"]: r for r in core.query_rows("SELECT * FROM answers_status")}
    assert {r["state"] for r in status_after.values()} == {"done", "nothing_found"}
    assert core.query_rows("SELECT v FROM answers ORDER BY v") == [{"v": 10}, {"v": 30}]

    # Non-strict failure on a rerun preserves prior live output while recording state='out_of_date', last_attempt='failed'.
    fail_ids.add(1)
    third = b.run(classify, over="items", into="answers", strict=False, reuse=False).summary
    assert (third.processed, third.with_results, third.nothing_found, third.failed) == (3, 1, 1, 1)
    assert third.rerun == {"forced": 3}
    r1 = core.query_rows("SELECT state, last_attempt, code, live FROM answers_status WHERE unit_ref = " + f"'{refs[1]}'")[0]
    assert r1["state"] == "out_of_date"
    assert r1["last_attempt"] == "failed"
    assert r1["code"] == "tool_error"
    assert r1["live"] is not None
    b.close()


def test_empty_source_exposes_status_and_matches_recipes_status_view(tmp_path):
    @laceleaf.tool(columns={"v": str}, version=1)
    def noop(row):
        return {"v": str(row["id"])}

    with laceleaf.open(tmp_path / "empty", create=True) as eb:
        eb.core.write_keyed("empty_items", [], keys=["id"], extra_schema={"id": "BIGINT"})
        summary = eb.run(noop, over="empty_items", into="empty_out").summary
        assert (summary.processed, summary.with_results, summary.nothing_found, summary.reused) == (0, 0, 0, 0)
        with eb.core.catalog.read() as rev:
            assert "empty_out" in rev.relations
            assert "empty_out_status" in rev.relations
        assert eb.sql("SELECT unit_ref, state FROM empty_out_status").fetchall() == []

    core = desk(tmp_path)
    core.write_keyed("empty_items", [], keys=["id"], extra_schema={"id": "BIGINT"})
    core_summary = run(core, noop, over="empty_items", into="empty_out")
    assert (core_summary.processed, core_summary.with_results, core_summary.nothing_found) == (0, 0, 0)
    assert core.query_rows("SELECT unit_ref, state FROM empty_out_status") == []

    # Direct Bucket + recipes.status_view_sql consumes run_core's <layer>_status without any stand-in view.
    with laceleaf.open(tmp_path / "b", create=True) as b:
        for name in ("a.txt", "b.txt"):
            (tmp_path / name).write_text(name)
        b.add_files("files", [tmp_path / "a.txt", tmp_path / "b.txt"])
        refs = dict(b.sql("SELECT file, unit_ref FROM files").fetchall())

        @laceleaf.tool(columns={"seen": str}, version=1)
        def skip_b(row):
            return [] if row["file"] == "b.txt" else {"seen": row["file"]}

        run(b.core, skip_b, over="files", into="seen_layer")
        done = sorted(b.status().filter("layer = 'seen_layer'").project("unit_ref, state").fetchall())
        assert done == sorted([(refs["a.txt"], "done"), (refs["b.txt"], "nothing_found")])


def test_internal_layer_metadata_preserved_across_initial_and_repeat_publishes(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("items", [{"id": 1}], keys=["id"])

    @laceleaf.tool(columns={"v": int}, version=1)
    def dbl(row):
        return {"v": row["id"] * 2}

    run(core, dbl, over="items", into="hidden_layer",
        meta_extra={"internal": True, "recipe_layer": True, "owner_tag": "v1"})
    assert "hidden_layer" not in core.public_names()
    with core.catalog.read() as rev:
        assert rev.relations["hidden_layer"].meta["internal"] is True
        assert rev.relations["hidden_layer"].meta["recipe_layer"] is True
        assert rev.relations["hidden_layer"].meta["owner_tag"] == "v1"
        assert rev.relations["hidden_layer_status"].meta.get("recipe_layer") is True

    # Repeat publish without meta_extra preserves all existing descriptor metadata.
    core.write_keyed("items", [{"id": 2}], keys=["id"])
    run(core, dbl, over="items", into="hidden_layer")
    assert "hidden_layer" not in core.public_names()
    with core.catalog.read() as rev:
        meta = rev.relations["hidden_layer"].meta
        assert meta["internal"] is True
        assert meta["recipe_layer"] is True
        assert meta["owner_tag"] == "v1"

    # A run handed no units (as the planner does when every unit is reused) with updated meta_extra
    # merges the new key while preserving existing keys.
    no_units = _make_group_selection(core, [], deps=("items",))
    try:
        res = run(core, dbl, over=no_units, into="hidden_layer", meta_extra={"owner_tag": "v2"})
    finally:
        no_units.con.close()
    assert res.processed == 0
    assert core.query_rows("SELECT count(*) AS n FROM hidden_layer") == [{"n": 2}]
    with core.catalog.read() as rev:
        meta = rev.relations["hidden_layer"].meta
        assert meta["internal"] is True
        assert meta["recipe_layer"] is True
        assert meta["owner_tag"] == "v2"


def test_carry_columns_preserves_time_and_timestamptz_including_empty_selection(tmp_path):
    import datetime

    core = desk(tmp_path)
    core.write_keyed(
        "schedule",
        [
            {"slot": datetime.time(9, 30), "label": "morning"},
            {"slot": datetime.time(14, 15), "label": "afternoon"},
        ],
        keys=["slot"],
        extra_schema={"slot": "TIME", "label": "VARCHAR"},
    )
    t1 = datetime.datetime(2026, 1, 10, 12, 0, tzinfo=datetime.UTC)
    t2 = datetime.datetime(2026, 1, 11, 15, 30, tzinfo=datetime.UTC)
    core.write_keyed(
        "events",
        [{"occurred_at": t1, "note": "a"}, {"occurred_at": t2, "note": "b"}],
        keys=["occurred_at"],
        extra_schema={"occurred_at": "TIMESTAMPTZ", "note": "VARCHAR"},
    )
    core.write_keyed(
        "empty_schedule",
        [],
        keys=["slot"],
        extra_schema={"slot": "TIME", "label": "VARCHAR"},
    )

    @laceleaf.tool(columns={"tag": str}, version=1)
    def tag_slot(row):
        return {"tag": f"{row['slot']}:{row['label']}"}

    @laceleaf.tool(columns={"upper": str}, version=1)
    def up(row):
        return {"upper": str(row["note"]).upper()}

    r1 = run(core, tag_slot, over="schedule", into="tagged", carry_columns=[("slot", "TIME")])
    assert (r1.processed, r1.with_results, r1.nothing_found) == (2, 2, 0)
    assert core.query_rows("SELECT slot, tag FROM tagged ORDER BY slot") == [
        {"slot": datetime.time(9, 30), "tag": "09:30:00:morning"},
        {"slot": datetime.time(14, 15), "tag": "14:15:00:afternoon"},
    ]
    with core.catalog.read() as rev:
        assert rev.relations["tagged"].meta.get("source_keys") == [["slot", "TIME"]]

    r2 = run(core, up, over="events", into="events_up", carry_columns={"occurred_at": "TIMESTAMPTZ"})
    assert r2.processed == 2
    tz_rows = core.query_rows("SELECT occurred_at, upper FROM events_up ORDER BY occurred_at")
    assert [r["upper"] for r in tz_rows] == ["A", "B"]
    assert all(isinstance(r["occurred_at"], datetime.datetime) and r["occurred_at"].tzinfo is not None for r in tz_rows)

    # Empty selection still publishes exact TIME column schema.
    r3 = run(core, tag_slot, over="empty_schedule", into="empty_tagged", carry_columns=[("slot", "TIME")])
    assert r3.processed == 0
    desc_rows = core.query_rows("DESCRIBE SELECT slot, tag FROM empty_tagged")
    assert [(r["column_name"], r["column_type"]) for r in desc_rows] == [("slot", "TIME"), ("tag", "VARCHAR")]

    # Collision with tool columns is refused.
    @laceleaf.tool(columns={"slot": str}, version=1)
    def collide(row):
        return {"slot": "x"}

    with pytest.raises(laceleaf.LaceleafError) as exc:
        run(core, collide, over="schedule", into="bad_carry", carry_columns=[("slot", "TIME")])
    assert exc.value.code == "name_collision"


def test_pinned_selection_reads_held_rows_without_head_fallback_and_uses_invoke(tmp_path):
    from dataclasses import dataclass

    core = desk(tmp_path)
    core.write_keyed("items", [{"id": 1, "val": "v1"}, {"id": 2, "val": "v2"}], keys=["id"])

    @dataclass
    class FakeHandle:
        rev: object

    @dataclass
    class FakeSelection:
        sql: str
        con: object
        handle: object
        revision: int
        deps: tuple[str, ...]
        name: str | None = None
        ordered: bool = False
        rev: object = None

    @laceleaf.tool(columns={"out": str}, version=1)
    def fmt(row, *, prefix="p"):
        return {"out": f"{prefix}:{row['val']}"}

    # Pin at R1 and materialize a held subset into _laceleaf.sel_1 on the pinned connection.
    with core.catalog.read() as r1:
        con = core_bind.bind_connection(core, r1)
        try:
            con.execute("CREATE TABLE _laceleaf.sel_1 AS SELECT * FROM items WHERE id = 1")
            sel = FakeSelection(
                sql="SELECT * FROM _laceleaf.sel_1",
                con=con,
                handle=FakeHandle(rev=r1),
                revision=r1.revision,
                deps=("items",),
                ordered=True,
            )
            # Mutate unrelated row 2 at R2 while R1 selection is held.
            core.write_keyed("items", [{"id": 2, "val": "v2_edited"}], keys=["id"])
            invoked = []

            def custom_invoke(row, sides):
                invoked.append((row["id"], row["val"], sides))
                return {"out": f"wrapped:{row['val']}"}

            res = run(core, fmt, over=sel, into="held_out", settings={"prefix": "p"}, invoke=custom_invoke)
            assert (res.processed, res.with_results, res.dropped) == (1, 1, 0)
            assert invoked == [(1, "v1", {})]
            assert core.query_rows("SELECT out FROM held_out") == [{"out": "wrapped:v1"}]

            # Selection without .rev or .handle.rev must refuse (never fall back to head).
            bad_sel = FakeSelection(
                sql="SELECT * FROM _laceleaf.sel_1",
                con=con,
                handle=object(),
                revision=r1.revision,
                deps=("items",),
            )
            with pytest.raises(laceleaf.LaceleafError) as exc:
                run(core, fmt, over=bad_sel, into="bad_held")
            assert exc.value.code == "invalid_argument"
        finally:
            con.close()


def test_splitter_child_source_refs_and_parent_version_invalidation(tmp_path):
    from laceleaf.core.engine import pin_inputs

    core = desk(tmp_path)
    core.write_keyed("docs", [{"id": 1, "text": "hello world"}], keys=["id"])
    core.write_files(
        "pdfs",
        [{"file": "a.pdf", "sha256": "aaa", "blob": None, "scope": None, "page_count": 2, "duration": 10.0}],
    )
    doc_ref_v0 = core.query_rows("SELECT unit_ref FROM docs")[0]["unit_ref"]
    pdf_ref_v0 = core.query_rows("SELECT unit_ref FROM pdfs")[0]["unit_ref"]
    doc_ent, _, doc_ver = doc_ref_v0.rpartition(".")
    pdf_ent, _, pdf_ver = pdf_ref_v0.rpartition(".")

    with core.catalog.read() as rev:
        doc_pin = pin_inputs(rev, sources=["docs"])
        pdf_pin = pin_inputs(rev, sources=["pdfs"])

    # Valid chunk child of table row publishes and reads back.
    chunk_v0 = f"{doc_ent}~text:0-5.{doc_ver}"
    s_chunk = core.publish_derived(
        "doc_chunks",
        [{"label": "c0", "input_unit_ref": chunk_v0}],
        pin=doc_pin,
        completed_source_refs=[chunk_v0],
    )
    assert (s_chunk.published, s_chunk.stale) == (1, 0)
    assert core.query_rows("SELECT label FROM doc_chunks") == [{"label": "c0"}]

    # Invalid page ref on a non-files keyed table is rejected.
    bad_table_page = f"{doc_ent}p1.{doc_ver}"
    s_bad = core.publish_derived(
        "doc_chunks",
        [{"label": "bad", "input_unit_ref": bad_table_page}],
        pin=doc_pin,
    )
    assert (s_bad.published, s_bad.stale) == (0, 1)

    # Valid page, clip, and plugin children of files collection publish and read back.
    page_v0 = f"{pdf_ent}p1.{pdf_ver}"
    clip_v0 = f"{pdf_ent}c0u5000000.{pdf_ver}"
    plug_v0 = f"{pdf_ent}@face:0.{pdf_ver}"
    s_pdf = core.publish_derived(
        "pdf_parts",
        [
            {"kind": "page", "input_unit_ref": page_v0},
            {"kind": "clip", "input_unit_ref": clip_v0},
            {"kind": "plug", "input_unit_ref": plug_v0},
            {"kind": "bogus", "input_unit_ref": f"{pdf_ent}bogus.{pdf_ver}"},
            {"kind": "wrong_src", "input_unit_ref": f"other:1p1.{pdf_ver}"},
        ],
        pin=pdf_pin,
        completed_source_refs=[page_v0, clip_v0, plug_v0],
    )
    assert (s_pdf.published, s_pdf.stale) == (3, 2)
    assert sorted(r["kind"] for r in core.query_rows("SELECT kind FROM pdf_parts")) == ["clip", "page", "plug"]

    # Replacing parent version invalidates old child rows on read and rejects stale publishes.
    core.write_keyed("docs", [{"id": 1, "text": "updated text"}], keys=["id"])
    core.write_files(
        "pdfs",
        [{"file": "a.pdf", "sha256": "bbb", "blob": None, "scope": None, "page_count": 2, "duration": 10.0}],
    )
    assert core.query_rows("SELECT label FROM doc_chunks") == []
    assert core.query_rows("SELECT kind FROM pdf_parts") == []

    doc_ref_v1 = core.query_rows("SELECT unit_ref FROM docs")[0]["unit_ref"]
    pdf_ref_v1 = core.query_rows("SELECT unit_ref FROM pdfs")[0]["unit_ref"]
    assert doc_ref_v1 != doc_ref_v0 and pdf_ref_v1 != pdf_ref_v0
    doc_ent1, _, doc_ver1 = doc_ref_v1.rpartition(".")
    pdf_ent1, _, pdf_ver1 = pdf_ref_v1.rpartition(".")

    with core.catalog.read() as rev1:
        doc_pin1 = pin_inputs(rev1, sources=["docs"])
        pdf_pin1 = pin_inputs(rev1, sources=["pdfs"])

    assert core.publish_derived(
        "doc_chunks", [{"label": "stale", "input_unit_ref": chunk_v0}], pin=doc_pin1
    ).published == 0
    assert core.publish_derived(
        "pdf_parts", [{"kind": "stale", "input_unit_ref": page_v0}], pin=pdf_pin1
    ).published == 0

    chunk_v1 = f"{doc_ent1}~text:0-7.{doc_ver1}"
    page_v1 = f"{pdf_ent1}p1.{pdf_ver1}"
    assert core.publish_derived(
        "doc_chunks", [{"label": "c1", "input_unit_ref": chunk_v1}], pin=doc_pin1
    ).published == 1
    assert core.publish_derived(
        "pdf_parts", [{"kind": "p1", "input_unit_ref": page_v1}], pin=pdf_pin1
    ).published == 1
    assert core.query_rows("SELECT label FROM doc_chunks") == [{"label": "c1"}]
    assert core.query_rows("SELECT kind FROM pdf_parts") == [{"kind": "p1"}]


def test_drop_derived_cleans_owned_status_atomically_and_respects_dependents(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("items", [{"id": 1}, {"id": 2}], keys=["id"])

    @laceleaf.tool(columns={"v": int}, version=1)
    def inc(row):
        return {"v": row["id"] + 1}

    run(core, inc, over="items", into="answers")
    core.save_view("status_reader", "SELECT unit_ref, state FROM answers_status")

    # External dependent on answers_status blocks drop atomically (nothing dropped).
    with pytest.raises(laceleaf.LaceleafError) as exc:
        core.drop("answers")
    assert exc.value.code == "has_dependents"
    with core.catalog.read() as rev:
        assert {"answers", "answers_status", "_status__answers", "status_reader"} <= set(rev.relations)

    # Once the dependent view is gone, drop removes answers + owned status relations together.
    core.drop("status_reader")
    core.drop("answers")
    with core.catalog.read() as rev:
        assert "answers" not in rev.relations
        assert "answers_status" not in rev.relations
        assert "_status__answers" not in rev.relations

    # Recreating answers starts with a fresh status table (no leftover rows from dropped layer).
    core.write_keyed("items", [{"id": 3}], keys=["id"], mode="replace")
    run(core, inc, over="items", into="answers")
    rows = core.query_rows("SELECT unit_ref, state FROM answers_status")
    assert len(rows) == 1 and rows[0]["state"] == "done"

    # Unrelated view named <layer>_status without status_for marker is not dropped.
    from laceleaf.core.engine import pin_inputs

    with core.catalog.read() as rev:
        pin = pin_inputs(rev, sources=["items"])
    core.publish_derived("manual", [{"v": 1, "input_unit_ref": rows[0]["unit_ref"]}], pin=pin)
    core.save_view("manual_status", "SELECT 1 AS x")
    core.drop("manual")
    with core.catalog.read() as rev:
        assert "manual" not in rev.relations
        assert "manual_status" in rev.relations


def test_occupied_status_companion_names_refused_before_call_and_in_flush(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("items", [{"id": 1}], keys=["id"])
    core.save_view("answers_status", "SELECT id FROM items")
    calls = []

    @laceleaf.tool(columns={"v": int}, version=1)
    def work(row):
        calls.append(row["id"])
        return {"v": row["id"]}

    # Occupied user view answers_status must be refused before any tool call and remain intact.
    with pytest.raises(laceleaf.LaceleafError) as exc:
        run(core, work, over="items", into="answers")
    assert exc.value.code == "name_collision"
    assert calls == []
    assert core.query_rows("SELECT id FROM answers_status") == [{"id": 1}]
    with core.catalog.read() as rev:
        assert "answers" not in rev.relations

    # Occupied unowned backing relation _status__other must also be refused before any tool call.
    core.write_keyed("_status__other", [{"id": 7}], keys=["id"])
    with pytest.raises(laceleaf.LaceleafError) as exc2:
        run(core, work, over="items", into="other")
    assert exc2.value.code == "name_collision"
    assert calls == []
    assert core.query_rows("SELECT id FROM _status__other") == [{"id": 7}]

    # Mid-run creation of unowned raced_status must be refused inside the publication transaction.
    @laceleaf.tool(columns={"v": int}, version=1)
    def racer(row):
        core.save_view("raced_status", "SELECT id FROM items")
        return {"v": row["id"]}

    with pytest.raises(laceleaf.LaceleafError) as exc3:
        run(core, racer, over="items", into="raced")
    assert exc3.value.code == "name_collision"
    assert core.query_rows("SELECT id FROM raced_status") == [{"id": 1}]
    with core.catalog.read() as rev:
        assert "raced" not in rev.relations


def test_using_sigs_invalidates_changed_unit_while_reusing_unchanged_sibling(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("items", [{"id": 1}, {"id": 2}], keys=["id"])
    refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM items")}
    upstream = {1: "first", 2: "steady"}
    called = []

    @laceleaf.tool(columns={"id": int, "val": str}, version=1)
    def combine(row):
        return {"id": row["id"], "val": ""}

    def invoke_with_upstream(row, sides):
        called.append(row["id"])
        return {"id": row["id"], "val": upstream[row["id"]]}

    r1 = run(
        core,
        combine,
        over="items",
        into="answers",
        using_sigs={refs[1]: "first", refs[2]: "steady"},
        invoke=invoke_with_upstream,
    )
    assert r1.processed == 2
    assert called == [1, 2]
    assert core.query_rows("SELECT id, val FROM answers ORDER BY id") == [
        {"id": 1, "val": "first"},
        {"id": 2, "val": "steady"},
    ]

    # Mid-run unrelated source edit still validates pending unit with its using_sig at flush.
    called.clear()
    upstream[1] = "third"

    def invoke_with_mid_edit(row, sides):
        called.append(row["id"])
        core.write_keyed("items", [{"id": 3}], keys=["id"])
        return {"id": row["id"], "val": upstream[row["id"]]}

    r3 = run(
        core,
        combine,
        over="items",
        into="answers",
        using_sigs={refs[1]: "third", refs[2]: "steady"},
        invoke=invoke_with_mid_edit,
    )
    assert (r3.processed, r3.dropped) == (2, 0)
    assert called == [1, 2]
    assert core.query_rows("SELECT id, val FROM answers ORDER BY id") == [
        {"id": 1, "val": "third"},
        {"id": 2, "val": "steady"},
    ]


def test_default_cite_column_single_list_empty_and_validation(tmp_path):
    from conftest import make_pdf

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "filings",
            [
                {"id": "F-1", "body": "Alpha clause and Beta clause"},
                {"id": "F-2", "body": "Undated notice"},
                {"id": "F-3", "body": "Invalid cite list"},
            ],
            key="id",
        )
        pdf = make_pdf(tmp_path / "doc.pdf", ["Page one quote", "Page two quote"])
        b.add_files("pdfs", [pdf])

        # 1. Single default `cite` (generator tool) + `<layer>_evidence` + `b.read()`.
        @laceleaf.tool(columns={"tag": str})
        def gen_cite(page: laceleaf.Page):
            yield {"tag": f"p{page.number}", "cite": page.cite(f"Page {'one' if page.number == 1 else 'two'} quote")}

        rel_p = b.pages("pdfs").run(gen_cite, into="page_tags", strict=True)
        assert {"file", "page", "tag", "cite"} <= set(rel_p.columns)
        rows_p = b.sql("SELECT file, page, tag, cite FROM page_tags ORDER BY page").fetchall()
        assert [(f, p, t) for f, p, t, _ in rows_p] == [("doc.pdf", 1, "p1"), ("doc.pdf", 2, "p2")]
        assert b.read(rows_p[0][3]).quote == "Page one quote"
        assert b.sql("SELECT count(*) FROM page_tags_evidence").fetchone() == (2,)

        # 2. Multi-cite list, empty list -> NULL (0 evidence), and `[None]` -> per-unit citation_mismatch failure.
        @laceleaf.tool(columns={"filed_at": str})
        def multi_cite(row: laceleaf.Row):
            if row["id"] == "F-1":
                return {
                    "filed_at": "2026-01-05",
                    "cite": [
                        row.cite("Alpha clause", field="body", label="a"),
                        row.cite("Beta clause", field="body", label="b"),
                    ],
                }
            if row["id"] == "F-2":
                return {"filed_at": None, "cite": []}
            return {"filed_at": "bad", "cite": [None]}

        out = b["filings"].run(multi_cite, into="dates")
        assert (out.summary.with_results, out.summary.failed) == (2, 1)
        assert b.sql("SELECT code FROM dates_status WHERE last_attempt = 'failed'").fetchone() == ("citation_mismatch",)
        assert b.sql("SELECT count(*) FROM dates_evidence").fetchone() == (2,)
        f2_ref = b.sql("SELECT unit_ref FROM dates WHERE filed_at IS NULL").fetchone()[0]
        assert b.sql("SELECT count(*) FROM dates_evidence WHERE result_ref = ?", [f2_ref]).fetchone() == (0,)

        # 3. Declaring an explicit Citation column disables default `cite`.
        @laceleaf.tool(columns={"src": laceleaf.Citation})
        def explicit_with_default_cite(row: laceleaf.Row):
            c = row.cite(row["body"], field="body")
            return {"src": c, "cite": c}

        with pytest.raises(laceleaf.LaceleafError, match=r"undeclared columns: \['cite'\]") as exc:
            b["filings"].filter("id = 'F-1'").run(explicit_with_default_cite, into="bad_explicit", strict=True)
        assert exc.value.code == "invalid_result"

        @laceleaf.tool(columns={"src": laceleaf.Citation})
        def explicit_only(row: laceleaf.Row):
            return {"src": row.cite("Alpha clause", field="body")}

        declared = b["filings"].filter("id = 'F-1'").run(explicit_only, into="explicit", strict=True)
        assert "cite" not in declared.columns and [r["src"].quote for r in declared.rows()] == ["Alpha clause"]

        # 4. Declaring `cite` itself is refused with the rule.
        @laceleaf.tool(columns={"cite": laceleaf.Citation})
        def declares_cite(row: laceleaf.Row):
            return {"cite": row.cite(field="body")}

        with pytest.raises(laceleaf.LaceleafError, match=r"(?i)default citation column") as exc:
            b["filings"].run(declares_cite, into="bad_declared", strict=True)
        assert exc.value.code == "invalid_argument"


def test_splitter_carried_keys_and_parent_unit_citation_provenance(tmp_path):
    from conftest import make_wav

    with laceleaf.open(tmp_path / "b", create=True) as b:
        (tmp_path / "memo.txt").write_text("abcdefghij")
        wav = make_wav(tmp_path / "call.wav", seconds=2.0)
        b.add_files("files", [tmp_path / "memo.txt", wav])
        b.format_views()
        b.add_table("notes", [{"id": 7, "body": "alpha beta"}], key="id")

        # 1. Saved file chunks carry `file`, `chunk_field`, `char_start`, `char_end` + parent-ref chunk.cite().
        f_out = b.chunks("files", chars=4).run(laceleaf.text_chunks, into="file_chunks", strict=True)
        assert {"file", "chunk_field", "char_start", "char_end", "text", "cite"} <= set(f_out.columns)
        f_rows = b.sql(
            "SELECT file, chunk_field, char_start, char_end, text, cite FROM file_chunks ORDER BY char_start"
        ).fetchall()
        assert [(r[0], r[1], r[2], r[3], r[4]) for r in f_rows] == [
            ("memo.txt", "text", 0, 4, "abcd"),
            ("memo.txt", "text", 4, 8, "efgh"),
            ("memo.txt", "text", 8, 10, "ij"),
        ]
        assert b.read(f_rows[1][5]).quote == "efgh"

        # 2. Saved table chunks carry `id`, `chunk_field`, `char_start`, `char_end` + parent-ref chunk.cite().
        t_out = b.chunks("notes", chars=5, field="body").run(laceleaf.text_chunks, into="table_chunks", strict=True)
        assert {"id", "chunk_field", "char_start", "char_end", "text", "cite"} <= set(t_out.columns)
        t_rows = b.sql(
            "SELECT id, chunk_field, char_start, char_end, text, cite FROM table_chunks ORDER BY char_start"
        ).fetchall()
        assert [(r[0], r[1], r[2], r[3], r[4]) for r in t_rows] == [
            (7, "body", 0, 5, "alpha"),
            (7, "body", 5, 10, " beta"),
        ]
        assert b.read(t_rows[0][5]).quote == "alpha"

        # 3. Saved clips carry `file`, `clip_step`, `clip_t0`, `clip_t1` + parent-ref clip.cite().
        @laceleaf.tool(columns={"len_s": float})
        def measure_clip(clip: laceleaf.Clip):
            return {"len_s": clip.duration, "cite": clip.cite()}

        c_out = b.clips("files", seconds=1.0).run(measure_clip, into="audio_clips", strict=True)
        assert {"file", "clip_step", "clip_t0", "clip_t1", "len_s", "cite"} <= set(c_out.columns)
        c_rows = b.sql(
            "SELECT file, clip_step, clip_t0, clip_t1, len_s, cite FROM audio_clips ORDER BY clip_t0"
        ).fetchall()
        assert [(r[0], r[1], r[2], r[3], r[4]) for r in c_rows] == [
            ("call.wav", 1.0, 0.0, 1.0, 1.0),
            ("call.wav", 1.0, 1.0, 2.0, 1.0),
        ]
        assert b.read(c_rows[0][5]).unit_ref == b.sql("SELECT unit_ref FROM files WHERE file = 'call.wav'").fetchone()[0]

        # 4. Bare `SELECT unit_ref` over chunks still hydrates parent natural key + chunk keys.
        refs = [r[0] for r in b.chunks("notes", chars=5, field="body").project("unit_ref").fetchall()]
        bare = b.sql(f"SELECT unit_ref FROM (VALUES ('{refs[0]}'), ('{refs[1]}')) v(unit_ref)")
        b_out = bare.run(laceleaf.text_chunks, into="bare_chunks", strict=True)
        assert b_out.order("char_start").project("id, chunk_field, char_start, char_end, text").fetchall() == [
            (7, "body", 0, 5, "alpha"),
            (7, "body", 5, 10, " beta"),
        ]


def test_interrupted_generator_keeps_unit_in_journal_and_bad_cite_isolates_unit(tmp_path):
    from laceleaf.pipeline.journal import Journal

    with laceleaf.open(tmp_path / "b", create=True) as b:
        rows = b.add_table("items", [{"id": 1}, {"id": 2}], key="id")

        # 1. Generator interrupted mid-iteration remains recorded in Journal.interrupted().
        @laceleaf.tool(columns={"n": int})
        def interrupted_gen(row: laceleaf.Row):
            yield {"n": row["id"]}
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            rows.filter("id = 1").run(interrupted_gen, into="interrupted_out")
        assert Journal(b.path, "interrupted_out").interrupted() == ["items:1.0"]

        # 2. Invalid cite element ([42]) fails only unit 1 while unit 2 (cite=[]) publishes cleanly.
        @laceleaf.tool(columns={"n": int})
        def bad_cite_elem(row: laceleaf.Row):
            return {"n": row["id"], "cite": [42] if row["id"] == 1 else []}

        out = rows.run(bad_cite_elem, into="isolated_out")
        assert out.summary.failed == 1
        assert b.sql("SELECT n FROM isolated_out").fetchall() == [(2,)]
        assert b.sql("SELECT code FROM isolated_out_status WHERE last_attempt = 'failed'").fetchone() == (
            "citation_mismatch",
        )

        # 3. Non-citation scalar (cite=42) also isolates failure to unit 1 while unit 2 publishes.
        @laceleaf.tool(columns={"n": int})
        def bad_cite_scalar(row: laceleaf.Row):
            return {"n": row["id"], "cite": 42 if row["id"] == 1 else None}

        out2 = rows.run(bad_cite_scalar, into="isolated_scalar")
        assert out2.summary.failed == 1
        assert b.sql("SELECT n FROM isolated_scalar").fetchall() == [(2,)]

        # 4. A single ref and a one-element list save to the same list column across flushes.
        b.add_table("flush_items", [{"id": i} for i in range(1, 4)], key="id")

        @laceleaf.tool(columns={"n": int})
        def mixed_across_flushes(row):
            ref = "unit:" + row["unit_ref"]
            return {"n": row["id"], "cite": [ref] if row["id"] == 2 else ref}

        summary = run(b.core, mixed_across_flushes, over="flush_items", into="flush_out", flush_units=1, strict=False)
        assert summary.failed == 0
        assert b.sql("SELECT n, len(cite) FROM flush_out ORDER BY n").fetchall() == [(1, 1), (2, 1), (3, 1)]


def test_saved_documents_result_keys_isolation_and_supersede(tmp_path):
    from conftest import make_pdf

    with laceleaf.open(tmp_path / "b", create=True) as b:
        pdf1 = make_pdf(tmp_path / "a.pdf", ["Cover A", "Budget A", "Zoning A"])
        pdf2 = make_pdf(tmp_path / "b.pdf", ["Cover B", "Budget B"])
        b.add_files("packets", [pdf1, pdf2])
        b.add_table("items", [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}], key="id")

        # 1. Result "key" stored as VARCHAR; invalid UTF-8 key fails only its unit.
        @laceleaf.tool(columns={"v": int})
        def with_keys(row: laceleaf.Row):
            if row["id"] == 1:
                return {"key": "\ud800", "v": 1}
            return {"key": 42, "v": 2}

        out_k = b["items"].run(with_keys, into="keyed_out")
        assert (out_k.summary.with_results, out_k.summary.failed) == (1, 1)
        assert b.sql("SELECT v, key FROM keyed_out").fetchall() == [(2, "42")]
        assert b.sql("SELECT code FROM keyed_out_status WHERE last_attempt = 'failed'").fetchone() == ("invalid_result",)

        # 2. Non-strict isolation on Document columns: bad unit fails without aborting valid sibling.
        @laceleaf.tool(columns={"kind": str, "doc": laceleaf.Document})
        def mixed_docs(f: laceleaf.File):
            if f.file == "a.pdf":
                return {"key": "bad", "kind": "bad", "doc": f.pages(1, 99)}
            return [
                {"key": "slice", "kind": "pdf", "doc": f.pages(2, 2)},
                {"key": "none_row", "kind": "empty", "doc": None},
            ]

        out_d = b["packets"].run(mixed_docs, into="docs_out")
        assert (out_d.summary.with_results, out_d.summary.failed) == (1, 1)
        assert b.sql('SELECT count(*) FROM "docs_out.doc"').fetchone() == (1,)
        doc_ref = b.sql("SELECT doc FROM docs_out WHERE kind = 'pdf'").fetchone()[0]
        assert b.file_path(doc_ref).is_file()

        # 2b. Public collection accessor b["docs_out.doc"] resolves in owner schema and runs file tools.
        @laceleaf.tool(columns={"seen": int})
        def count_made_pages(f: laceleaf.File):
            return {"seen": f.page_count}

        b["docs_out.doc"].run(count_made_pages, into="made_counts", strict=True)
        assert b.sql("SELECT seen FROM made_counts").fetchall() == [(1,)]
        b.drop("made_counts")

        # 3. Foreign citation on new_document fails only its unit under strict=False.
        other_ref = b.sql("SELECT unit_ref FROM items WHERE id = 2").fetchone()[0]
        foreign_cite = b.cite(other_ref, "two", field="text")

        @laceleaf.tool(columns={"doc": laceleaf.Document})
        def foreign_doc_cite(row: laceleaf.Row):
            if row["id"] == 1:
                return {"doc": row.new_document(b"\x89PNG\r\n\x1a\nfake", name="x.png", cite=foreign_cite)}
            return {"doc": row.new_document(b"\x89PNG\r\n\x1a\nreal", name="ok.png", cite=row.cite("two", field="text"))}

        out_fc = b["items"].run(foreign_doc_cite, into="img_out")
        assert (out_fc.summary.with_results, out_fc.summary.failed) == (1, 1)
        assert b.sql('SELECT count(*) FROM "img_out.doc"').fetchone() == (1,)
        assert b.sql("SELECT code FROM img_out_status WHERE last_attempt = 'failed'").fetchone() == ("citation_mismatch",)

        # 4. Superseding a unit on rerun hides old made document (file_path -> gone).
        @laceleaf.tool(columns={"kind": str, "doc": laceleaf.Document}, version=2)
        def clear_docs(f: laceleaf.File):
            return []

        b["packets"].filter("file = 'b.pdf'").run(clear_docs, into="docs_out", reuse=False)
        assert b.sql('SELECT count(*) FROM "docs_out.doc"').fetchone() == (0,)
        with pytest.raises(laceleaf.LaceleafError) as exc_gone:
            b.file_path(doc_ref)
        assert exc_gone.value.code == "gone"

        # 5. Drop guard on made collection and atomic cleanup on owner drop.
        with pytest.raises(laceleaf.LaceleafError) as exc_drop:
            b.drop("docs_out.doc")
        assert exc_drop.value.code == "invalid_argument"
        b.drop("docs_out")
        with pytest.raises(laceleaf.LaceleafError) as exc_missing:
            b.pages("docs_out.doc")
        assert exc_missing.value.code == "unknown_name"


def test_saved_serial_rerun_reasons_warm_repeat_and_edge_cases(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "x": 1}, {"id": 2, "x": 0}, {"id": 3, "x": 3}], key="id")

        @laceleaf.tool(columns={"v": int}, name="calc")
        def calc_v1(row: laceleaf.Row, *, k: int = 1):
            return {"v": row["x"] * k} if row["x"] > 0 else []

        @laceleaf.tool(columns={"v": int}, name="calc")
        def calc_v2(row: laceleaf.Row, *, k: int = 1):
            return {"v": row["x"] * k + 10} if row["x"] > 0 else []

        # 1. First run has no rerun reason.
        s1 = b["items"].run(calc_v1(k=1), into="out").summary
        assert (s1.processed, s1.with_results, s1.nothing_found, s1.reused) == (3, 2, 1, 0)
        assert s1.rerun == {}

        # 2. Warm repeat (both whole table and filtered subset) reuses with zero rerun reasons.
        s_warm = b["items"].run(calc_v1(k=1), into="out").summary
        assert (s_warm.processed, s_warm.reused, s_warm.rerun) == (0, 3, {})
        s_sub = b["items"].filter("id = 1").run(calc_v1(k=1), into="out").summary
        assert (s_sub.processed, s_sub.reused, s_sub.rerun) == (0, 1, {})

        # 3. Edited row with prior result + edited row with prior empty result + new row + unchanged row.
        b.add_table("items", [{"id": 1, "x": 10}, {"id": 2, "x": -1}, {"id": 4, "x": 4}], key="id")
        s_src = b["items"].run(calc_v1(k=1), into="out").summary
        assert (s_src.processed, s_src.reused) == (3, 1)
        assert s_src.rerun == {"input changed": 2}

        # 4. Settings change reports settings changed, and warm repeat clears it.
        s_set = b["items"].run(calc_v1(k=2), into="out").summary
        assert (s_set.processed, s_set.reused, s_set.rerun) == (4, 0, {"settings changed": 4})
        s_set_warm = b["items"].run(calc_v1(k=2), into="out").summary
        assert (s_set_warm.processed, s_set_warm.reused, s_set_warm.rerun) == (0, 4, {})

        # 5. Code edit under same name reports tool changed + code-change notice.
        s_code = b["items"].run(calc_v2(k=2), into="out").summary
        assert (s_code.processed, s_code.reused, s_code.rerun) == (4, 0, {"tool changed": 4})
        assert any("tool 'calc' has changed" in n for n in s_code.notices)

        # 6. Forced rerun (reuse=False) reports forced.
        s_forced = b["items"].run(calc_v2(k=2), into="out", reuse=False).summary
        assert (s_forced.processed, s_forced.reused, s_forced.rerun) == (4, 0, {"forced": 4})

        # 7. Different tool name with identical pinned version=1 still reruns as tool changed.
        @laceleaf.tool(columns={"v": int}, name="alpha", version=1)
        def pinned_a(row: laceleaf.Row):
            return {"v": row["id"]}

        @laceleaf.tool(columns={"v": int}, name="beta", version=1)
        def pinned_b(row: laceleaf.Row):
            return {"v": row["id"]}

        b["items"].filter("id <= 2").run(pinned_a, into="pinned_out")
        s_renamed = b["items"].filter("id <= 2").run(pinned_b, into="pinned_out").summary
        assert (s_renamed.processed, s_renamed.reused, s_renamed.rerun) == (2, 0, {"tool changed": 2})

        # 8. Retry of a unit that only failed has no rerun reason.
        fail_once = {"hit": True}

        @laceleaf.tool(columns={"v": int}, name="flaky", version=1)
        def flaky(row: laceleaf.Row):
            if row["id"] == 1 and fail_once["hit"]:
                fail_once["hit"] = False
                raise RuntimeError("boom")
            return {"v": row["id"]}

        s_fail = b["items"].filter("id <= 2").run(flaky, into="flaky_out", strict=False).summary
        assert (s_fail.processed, s_fail.failed, s_fail.rerun) == (2, 1, {})
        s_retry = b["items"].filter("id <= 2").run(flaky, into="flaky_out", strict=False).summary
        assert (s_retry.processed, s_retry.reused, s_retry.failed, s_retry.rerun) == (1, 1, 0, {})


def _head_rev(core: Core):
    with core.catalog.read() as rev:
        return rev


def _make_group_selection(core: Core, rows: list[tuple[str, str]], deps: tuple[str, ...]):
    from types import SimpleNamespace

    rev = _head_rev(core)
    con = core_bind.bind_connection(core, rev)
    con.execute("CREATE SCHEMA IF NOT EXISTS _laceleaf")
    con.execute("CREATE TABLE _laceleaf.groups (unit_ref VARCHAR, state VARCHAR)")
    if rows:
        con.executemany("INSERT INTO _laceleaf.groups VALUES (?, ?)", rows)
    return SimpleNamespace(
        sql="SELECT * FROM _laceleaf.groups",
        con=con,
        handle=None,
        rev=rev,
        revision=rev.revision,
        deps=deps,
        name=None,
        ordered=True,
    )


def test_run_core_removed_refs_removal_only_atomic_and_preserves_ref_pin(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("people", [{"id": 1, "state": "NY"}, {"id": 2, "state": "TX"}], keys=["id"])
    core.write_keyed("vendors", [{"vid": "v1", "label": "Acme"}], keys=["vid"])

    calls: list[str] = []

    @laceleaf.tool(columns={"state": str, "vcount": int}, version=1)
    def count_state(row, *, vendors):
        calls.append(row["state"])
        return {"state": row["state"], "vcount": len(vendors)}

    sel1 = _make_group_selection(core, [("_group:gNY.v1", "NY"), ("_group:gTX.v1", "TX")], deps=("people",))
    try:
        s1 = run(
            core,
            count_state,
            over=sel1,
            into="by_state",
            reference={"vendors": None},
            meta_extra={"selection": True, "group_by": ["state"]},
        )
    finally:
        sel1.con.close()
    assert (s1.processed, s1.removed) == (2, 0)
    assert sorted(r["state"] for r in core.query_rows("SELECT state FROM by_state")) == ["NY", "TX"]
    assert set(_head_rev(core).relations["by_state"].dependencies) == {"people", "vendors"}

    # Replace people with an empty table and run a removal-only pass with zero calls to the tool.
    core.write_keyed("people", [], keys=["id"], mode="replace")
    calls.clear()
    rev_before = _head_rev(core).revision
    sel_empty = _make_group_selection(core, [], deps=("people",))
    try:
        s_rem = run(
            core,
            count_state,
            over=sel_empty,
            into="by_state",
            reference={"vendors": None},
            meta_extra={"selection": True, "group_by": ["state"]},
            removed_refs=["_group:gNY.v1", "_group:gTX.v1"],
        )
    finally:
        sel_empty.con.close()

    rev_after = _head_rev(core).revision
    assert calls == []
    assert (s_rem.processed, s_rem.removed) == (0, 2)
    assert rev_after == rev_before + 1
    assert set(_head_rev(core).relations["by_state"].dependencies) == {"people", "vendors"}
    assert core.query_rows("SELECT state FROM by_state") == []
    assert core.query_rows("SELECT unit_ref, state FROM by_state_status") == []
    backing_status = {
        r["input_unit_ref"]: (r["state"], r["last_attempt"], r["live"])
        for r in core.query_rows("SELECT input_unit_ref, state, last_attempt, live FROM _status__by_state")
    }
    assert backing_status == {
        "_group:gNY.v1": ("removed", "removed", None),
        "_group:gTX.v1": ("removed", "removed", None),
    }

    # Refilling people before running CA must NOT resurrect NY or TX.
    core.write_keyed("people", [{"id": 3, "state": "CA"}], keys=["id"], mode="replace")
    assert core.query_rows("SELECT state FROM by_state") == []


def test_run_core_removed_refs_mixed_add_and_remove_in_one_transaction(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("people", [{"id": 1, "state": "NY"}, {"id": 2, "state": "TX"}], keys=["id"])

    @laceleaf.tool(columns={"state": str}, version=1)
    def keep_state(row):
        return {"state": row["state"]}

    sel1 = _make_group_selection(core, [("_group:gNY.v1", "NY"), ("_group:gTX.v1", "TX")], deps=("people",))
    try:
        run(core, keep_state, over=sel1, into="by_state", meta_extra={"selection": True, "group_by": ["state"]})
    finally:
        sel1.con.close()

    core.write_keyed("people", [{"id": 1, "state": "NY"}, {"id": 3, "state": "CA"}], keys=["id"], mode="replace")
    rev_before = _head_rev(core).revision
    sel2 = _make_group_selection(core, [("_group:gCA.v1", "CA")], deps=("people",))
    try:
        s2 = run(
            core,
            keep_state,
            over=sel2,
            into="by_state",
            meta_extra={"selection": True, "group_by": ["state"]},
            removed_refs=["_group:gTX.v1"],
        )
    finally:
        sel2.con.close()

    assert _head_rev(core).revision == rev_before + 1
    assert (s2.processed, s2.removed) == (1, 1)
    assert sorted(r["state"] for r in core.query_rows("SELECT state FROM by_state")) == ["CA", "NY"]
    status = {
        r["unit_ref"]: (r["state"], r["last_attempt"], r["live"] is not None)
        for r in core.query_rows("SELECT unit_ref, state, last_attempt, live FROM by_state_status")
    }
    assert status == {
        "_group:gNY.v1": ("done", "done", True),
        "_group:gCA.v1": ("done", "done", True),
    }
    backing = {
        r["input_unit_ref"]: (r["state"], r["last_attempt"], r["live"])
        for r in core.query_rows("SELECT input_unit_ref, state, last_attempt, live FROM _status__by_state")
    }
    assert backing["_group:gTX.v1"] == ("removed", "removed", None)


def test_run_core_removed_refs_plain_layer_ignores_group_refs_and_removes_live_unit(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("items", [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}], keys=["id"])

    @laceleaf.tool(columns={"v": str}, version=1)
    def copy_v(row):
        return {"v": row["v"]}

    run(core, copy_v, over="items", into="out")
    refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM items")}

    # Synthetic _group: ref on a plain layer is ignored; live unit ref is tombstoned and status cleared.
    sel_empty = _make_group_selection(core, [], deps=("items",))
    try:
        s_rem = run(
            core,
            copy_v,
            over=sel_empty,
            into="out",
            removed_refs=["_group:bogus.1", refs[2]],
        )
    finally:
        sel_empty.con.close()

    assert (s_rem.processed, s_rem.removed) == (0, 1)
    assert [r["v"] for r in core.query_rows("SELECT v FROM out")] == ["a"]
    status = {
        r["unit_ref"]: (r["state"], r["last_attempt"], r["live"])
        for r in core.query_rows("SELECT unit_ref, state, last_attempt, live FROM out_status")
    }
    assert "_group:bogus.1" not in status
    assert refs[2] not in status
    assert status[refs[1]][:2] == ("done", "done") and status[refs[1]][2] is not None
    backing = {
        r["input_unit_ref"]: (r["state"], r["last_attempt"], r["live"])
        for r in core.query_rows("SELECT input_unit_ref, state, last_attempt, live FROM _status__out")
    }
    assert backing[refs[2]] == ("removed", "removed", None)


def test_per_unit_status_view_projects_never_run_bumped_versions_and_preserves_source_changed_plan(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "items",
            [{"id": 1, "val": "alpha"}, {"id": 2, "val": "empty"}, {"id": 3, "val": "gamma"}],
            key="id",
        )

        @laceleaf.tool(columns={"out": str})
        def tag(row):
            if row["val"] == "empty":
                return []
            return {"out": row["val"]}

        b["items"].run(tag, into="tagged")
        assert sorted(b.sql("SELECT unit_ref, state FROM tagged_status").fetchall()) == [
            ("items:1.0", "done"),
            ("items:2.0", "nothing_found"),
            ("items:3.0", "done"),
        ]

        # Edit id=2 (.0 -> .1) and delete id=3: tagged_status projects items:2.1 as never-run out_of_date and drops items:3.0.
        b.add_table(
            "items",
            [{"id": 1, "val": "alpha"}, {"id": 2, "val": "updated"}],
            key="id",
            mode="replace",
        )
        rows = dict(
            (u, (st, att, ran_at))
            for u, st, att, ran_at in b.sql("SELECT unit_ref, state, last_attempt, ran_at FROM tagged_status").fetchall()
        )
        assert set(rows) == {"items:1.0", "items:2.1"}
        assert rows["items:1.0"][:2] == ("done", "done") and rows["items:1.0"][2] is not None
        assert rows["items:2.1"] == ("out_of_date", None, None)

        # Planner still sees the superseded live items:2.0 row and reports rerun={'input changed': 1}.
        p = b["items"].plan(tag, into="tagged")
        assert (p.to_run, p.reused, p.rerun) == (1, 1, {"input changed": 1})

        # Rerun processes only items:2.1 and replaces its never-run out_of_date row with done + ran_at.
        s = b["items"].run(tag, into="tagged").summary
        assert (s.processed, s.reused, s.rerun) == (1, 1, {"input changed": 1})
        after = dict(
            (u, (st, att, ran_at is not None))
            for u, st, att, ran_at in b.sql("SELECT unit_ref, state, last_attempt, ran_at FROM tagged_status").fetchall()
        )
        assert after == {
            "items:1.0": ("done", "done", True),
            "items:2.1": ("done", "done", True),
        }

        # Dropping the layer releases its status view dependency on items.
        b.drop("tagged")
        b.drop("items")


def test_file_chunk_status_survives_bucket_directory_relocation(tmp_path):
    orig = tmp_path / "orig"
    moved = tmp_path / "moved"
    sample = tmp_path / "sample.txt"
    sample.write_text("abcdefgh", encoding="utf-8")

    @laceleaf.tool(columns={"n": int})
    def count_chars(chunk):
        return {"n": len(chunk.text)}

    with laceleaf.open(orig, create=True) as b:
        b.add_files("files", [sample])
        b.chunks("files", chars=4).run(count_chars, into="counts", strict=True)
        before_direct = sorted(b.sql("SELECT unit_ref, state FROM counts_status").fetchall())
        before_bucket = sorted(b.status().filter("layer = 'counts'").project("unit_ref, state").fetchall())
        assert len(before_direct) == 2
        assert all(st == "done" for _, st in before_direct)
        assert before_bucket == before_direct

    orig.rename(moved)

    with laceleaf.open(moved) as b:
        after_direct = sorted(b.sql("SELECT unit_ref, state FROM counts_status").fetchall())
        after_bucket = sorted(b.status().filter("layer = 'counts'").project("unit_ref, state").fetchall())
        assert after_direct == before_direct
        assert after_bucket == before_direct

        # Updating sample.txt after relocation resolves laceleaf_text_chars(p.blob) against moved/blobs.
        sample.write_text("abcd", encoding="utf-8")
        b.add_files("files", [sample])
        shortened_direct = sorted(b.sql("SELECT unit_ref, state, ran_at FROM counts_status").fetchall())
        shortened_bucket = sorted(b.status().filter("layer = 'counts'").project("unit_ref, state, ran_at").fetchall())
        assert len(shortened_direct) == 1
        assert shortened_direct[0][0].endswith("~text:0-4.1")
        assert shortened_direct[0][1:] == ("out_of_date", None)
        assert shortened_bucket == shortened_direct


def test_multi_source_discriminator_edge_cases(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        # 1. Domain key `source` refuses adding a second table keyed by `id` (not `source`).
        b.add_table("docs", [{"source": "city", "val": 1}], key="source")
        b.add_table("other", [{"id": 2, "val": 2}], key="id")

        @laceleaf.tool(columns={"v": int})
        def copy_val(row):
            return {"v": row["val"]}

        b["docs"].run(copy_val, into="domain_out", strict=True)
        with pytest.raises(laceleaf.LaceleafError) as exc_col:
            b["other"].run(copy_val, into="domain_out")
        assert exc_col.value.code == "name_collision"

        # 2. Multi-source tables with a non-key column named `source`: discriminator uses collection name,
        # failed second-source run keeps schema/meta consistent until retry succeeds, and both sources stay depended on.
        b.add_table("feed_a", [{"id": "1", "source": "reuters", "val": 10}], key="id")
        b.add_table("feed_b", [{"id": "1", "source": "ap", "val": 20}], key="id")

        @laceleaf.tool(columns={"v": int})
        def maybe_fail(row, fail=False):
            if fail:
                raise RuntimeError("boom")
            return {"v": row["val"]}

        b["feed_a"].run(maybe_fail, into="feeds_out", strict=True)
        assert b["feeds_out"].columns[:1] == ["id"]

        # Failed second-source run must not leave schema/meta out of sync.
        s_fail = b["feed_b"].run(maybe_fail(fail=True), into="feeds_out").summary
        assert s_fail.failed == 1
        assert "source" not in b["feeds_out"].columns
        assert b.sql("SELECT id, v FROM feeds_out").fetchall() == [("1", 10)]

        # Retry succeeds: `source` discriminator prepends with collection names ('feed_a', 'feed_b'), not 'reuters'/'ap'.
        s_ok = b["feed_b"].run(maybe_fail(fail=False), into="feeds_out", strict=True).summary
        assert s_ok.with_results == 1
        assert b["feeds_out"].columns[:2] == ["source", "id"]
        assert b.sql("SELECT source, id, v FROM feeds_out ORDER BY source").fetchall() == [
            ("feed_a", "1", 10),
            ("feed_b", "1", 20),
        ]

        # Both feed_a and feed_b remain tracked dependencies of feeds_out.
        with pytest.raises(laceleaf.LaceleafError) as exc_dep:
            b.drop("feed_a")
        assert exc_dep.value.code == "has_dependents"


def test_empty_first_source_exposes_source_column_on_first_second_source_run_reuse_and_reopen(tmp_path):
    bucket_path = tmp_path / "b"

    @laceleaf.tool(columns={"label": str})
    def emit_for_beta(row):
        return [] if row["val"] == "empty" else {"label": row["val"]}

    with laceleaf.open(bucket_path, create=True) as b:
        b.add_table("alpha", [{"k": "1", "val": "empty"}], key="k")
        b.add_table("beta", [{"k": "1", "val": "ok"}], key="k")

        # Run 1 over alpha returns [] (unfilled); Run 2 over beta returns 1 row and exposes `source` immediately.
        s1 = b["alpha"].run(emit_for_beta, into="labels", strict=True).summary
        assert s1.with_results == 0
        assert b["labels"].columns[:1] == ["k"]

        s2 = b["beta"].run(emit_for_beta, into="labels", strict=True).summary
        assert s2.with_results == 1
        cols_first = list(b["labels"].columns)
        assert cols_first[:2] == ["source", "k"]
        assert b.sql("SELECT source, k, label FROM labels").fetchall() == [("beta", "1", "ok")]

        # Repeating the identical beta run is a pure reuse with identical column layout and row attribution.
        s3 = b["beta"].run(emit_for_beta, into="labels", strict=True).summary
        assert (s3.processed, s3.reused) == (0, 1)
        assert list(b["labels"].columns) == cols_first
        assert b.sql("SELECT source, k, label FROM labels").fetchall() == [("beta", "1", "ok")]

    with laceleaf.open(bucket_path) as reopened:
        assert list(reopened["labels"].columns) == cols_first
        assert reopened.sql("SELECT source, k, label FROM labels").fetchall() == [("beta", "1", "ok")]


def test_relation_row_errors_file_sha256_ref_project_ref_and_dropped_layer_cite_lifecycle(tmp_path):
    from conftest import make_pdf

    pdf = make_pdf(tmp_path / "doc.pdf", ["Alpha page one", "Beta page two"])
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [pdf])
        f_row = b["files"].rows()[0]
        f_ref, f_sha = f_row["unit_ref"], f_row["sha256"]
        b.add_table("hashes", [{"sha256": f_sha, "note": "matched"}], key="sha256")

        # 1. Input validation and unknown_ref / no_unit_ref errors.
        with pytest.raises(laceleaf.LaceleafError) as exc_empty:
            b["files"].row("")
        assert exc_empty.value.code == "invalid_argument"
        with pytest.raises(laceleaf.LaceleafError) as exc_no_col:
            b.sql("SELECT 1 AS x").row("files:1.0")
        assert exc_no_col.value.code == "no_unit_ref"
        with pytest.raises(laceleaf.LaceleafError) as exc_missing:
            b["files"].row("_files__files:999.0")
        assert exc_missing.value.code == "unknown_ref"

        # 2. File unit resolves keyed reference on non-attribute column `sha256`, and Page.cite persists into a table.
        held_file = b["files"].row(f_ref, reference={"hashes": ("sha256", "sha256")})
        assert [r["note"] for r in held_file.reference_rows("hashes")] == ["matched"]
        p_ref = b.pages("files").filter("page = 1").rows()[0]["unit_ref"]
        c_page = b.pages("files").row(p_ref).cite("Alpha")
        b.add_table("notes", [{"id": 1, "cite": c_page}], key="id", types={"cite": laceleaf.Citation})
        assert b.read(b.sql("SELECT cite FROM notes").fetchone()[0]).quote == "Alpha"

        # 3. Project-scoped Relation.row resolves project-local stage reference.
        b.add_table("raw_items", [{"id": 1, "k": "a"}], key="id")
        b.add_table("raw_meta", [{"k": "a", "tag": "local"}], key="k")
        desk = b.project("desk")

        @laceleaf.tool(columns={"k": str})
        def copy_k(row):
            return {"k": row["k"]}

        @laceleaf.tool(columns={"tag": str})
        def copy_tag(row):
            return {"tag": row["tag"]}

        desk.define("meta", copy_tag, over="raw_meta")
        desk.define("items", copy_k, over="raw_items")
        desk.refresh(strict=True)
        item_ref = desk["items"].rows()[0]["unit_ref"]
        held_item = desk["items"].row(item_ref, reference={"meta": ("k", "k")})
        assert [r["tag"] for r in held_item.reference_rows("meta")] == ["local"]

        # 4. Unreused saved citation becomes gone on drop; reused citation stays readable until source deletion.
        b.add_table("docs", [{"id": 1, "text": "hello world"}], key="id")

        @laceleaf.tool(columns={})
        def mark_word(row):
            return [{"cite": row.cite("hello", field="text")}]

        b["docs"].run(mark_word, into="saved_only")
        saved_ref = b.sql("SELECT cite FROM saved_only").fetchone()[0]
        b.drop("saved_only")
        with pytest.raises(laceleaf.LaceleafError) as exc_gone:
            b.read(saved_ref)
        assert exc_gone.value.code == "gone"

        b["docs"].run(mark_word, into="saved_reused")
        preview = b["docs"].run(mark_word)
        reused_ref = preview.rows[0]["cite"][0].ref
        b.drop("saved_reused")
        assert b.read(reused_ref).quote == "hello"
        b.delete_rows("docs", 1)
        with pytest.raises(laceleaf.LaceleafError) as exc_deleted:
            b.read(reused_ref)
        assert exc_deleted.value.code == "gone"


def test_held_relation_row_reads_row_and_references_at_held_revision(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"k": 1, "text": "old"}], key="k")
        b.add_table("tags", [{"k": 1, "label": "v1"}], key="k")

        rel = b["items"]
        old_ref = rel.fetchall()[0][0]
        assert old_ref == "items:1.0"

        # Mutate both items and tags after holding `rel`.
        b.add_table("items", [{"k": 1, "text": "new"}], key="k")
        b.add_table("tags", [{"k": 1, "label": "v2"}], key="k")

        # Held relation stays pinned at rev 1 for both fetchall() and row(old_ref, reference=...).
        assert rel.fetchall() == [("items:1.0", 1, "old")]
        held_unit = rel.row(old_ref, reference={"tags": ("k", "k")})
        assert held_unit.ref == "items:1.0"
        assert held_unit["text"] == "old"
        assert [r["label"] for r in held_unit.reference_rows("tags")] == ["v1"]
        # Held relation remains usable after row() closes its temporary lookup connection.
        assert rel.fetchall() == [("items:1.0", 1, "old")]

        # Execution over the stale held relation still enforces the currentness check.
        @laceleaf.tool(columns={"out": str})
        def echo(row):
            return {"out": row["text"]}

        with pytest.raises(laceleaf.LaceleafError) as exc_stale:
            rel.run(echo, into="out")
        assert exc_stale.value.code == "gone"

        # Fresh lookup sees rev 2 (new row + new tags) and rejects the old unit_ref.
        fresh = b["items"]
        new_ref = fresh.fetchall()[0][0]
        assert new_ref == "items:1.1"
        fresh_unit = fresh.row(new_ref, reference={"tags": ("k", "k")})
        assert fresh_unit.ref == "items:1.1"
        assert fresh_unit["text"] == "new"
        assert [r["label"] for r in fresh_unit.reference_rows("tags")] == ["v2"]
        with pytest.raises(laceleaf.LaceleafError) as exc_old:
            fresh.row(old_ref)
        assert exc_old.value.code == "unknown_ref"


def test_token_usage_of_each_outcome_reused_units_and_a_stopped_run(tmp_path):
    @laceleaf.tool(columns={"v": str}, version=1)
    def multi_outcome(row):
        laceleaf.report_usage("model/a", tokens_in=row["id"] * 10, tokens_out=row["id"])
        if row["kind"] == "ok":
            laceleaf.report_usage("model/judge", tokens_in=5)
            return {"v": "yes"}
        if row["kind"] == "empty":
            return []
        if row["kind"] == "err":
            laceleaf.report_usage("model/a", tokens_in=7, tokens_out=2)
            raise RuntimeError("boom")
        return {"undeclared": 1}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        kinds = {1: "ok", 2: "empty", 3: "err", 4: "bad_col"}
        b.add_table("items", [{"id": i, "kind": k} for i, k in kinds.items()], key="id")
        refs = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())
        s1 = b.run(multi_outcome, over="items", into="out", strict=False).summary
        assert (s1.with_results, s1.nothing_found, s1.failed) == (1, 1, 2)
        assert s1.usage == {
            "model/a": {"tokens_in": 107, "tokens_out": 12},
            "model/judge": {"tokens_in": 5},
        }
        status = b.sql("SELECT unit_ref, state, tokens_in, tokens_out, model FROM out_status").fetchall()
        assert {ref: rest for ref, *rest in status} == {
            refs[1]: ["done", 15, 1, "model/a, model/judge"],
            refs[2]: ["nothing_found", 20, 2, "model/a"],
            refs[3]: ["failed", 37, 5, "model/a"],
            refs[4]: ["failed", 40, 4, "model/a"],
        }

        # Usage reported before a Stop counts once and writes no status row.
        @laceleaf.tool(columns={"v": str}, version=1)
        def stops(row):
            laceleaf.report_usage("model/stop", tokens_in=12, tokens_out=3)
            raise laceleaf.Stop("quota")

        stopped = b.run(stops, over="items", into="stopped_out", strict=False).summary
        assert (stopped.processed, stopped.usage) == (0, {"model/stop": {"tokens_in": 12, "tokens_out": 3}})
        assert b.sql("SELECT * FROM stopped_out_status").fetchall() == []

        # Reused units add no usage and keep their recorded tokens; the failed units left the table.
        b.add_table("items", [{"id": 1, "kind": "ok"}, {"id": 2, "kind": "empty"}], key="id", mode="replace")
        s_reuse = b.run(multi_outcome, over="items", into="out", strict=False).summary
        assert (s_reuse.processed, s_reuse.reused, s_reuse.usage) == (0, 2, {})
        preserved = {
            u: (t_in, t_out, m)
            for u, t_in, t_out, m in b.sql("SELECT unit_ref, tokens_in, tokens_out, model FROM out_status").fetchall()
        }
        assert preserved[refs[1]] == (15, 1, "model/a, model/judge")
        assert preserved[refs[2]] == (20, 2, "model/a")


def test_filtered_runs_reuse_in_a_full_run_and_a_tables_file_column_counts_as_a_value(tmp_path):
    calls: list[int] = []

    @laceleaf.tool(columns={"upper": str}, version=1)
    def shout(row):
        calls.append(row["id"])
        return {"upper": str(row["body"]).upper()}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("memos", [{"id": 1, "body": "alpha"}, {"id": 2, "body": "beta"}], key="id")

        # 1. Units computed via filtered selections reuse cleanly on a full-table run.
        for row_id in (1, 2):
            s_part = b["memos"].filter(f"id = {row_id}").run(shout, into="shouted").summary
            assert (s_part.processed, s_part.reused) == (1, 0)

        calls.clear()
        s_full = b.run(shout, over="memos", into="shouted").summary
        assert (s_full.processed, s_full.reused) == (0, 2)
        assert calls == []

        # 2. Regular keyed table with a `file` column still hashes `file` (must NOT ignore `file`).
        b.add_table("records", [{"id": 1, "file": "a.txt", "val": "x"}], key="id")
        b.save_view("records_v", "SELECT unit_ref, id, file, val FROM records")
        rec_calls: list[str] = []

        @laceleaf.tool(columns={"seen": str}, version=1)
        def see_file(row):
            rec_calls.append(str(row["file"]))
            return {"seen": str(row["file"])}

        assert b.run(see_file, over="records_v", into="seen_tbl").summary.processed == 1
        assert rec_calls == ["a.txt"]
        # Project a different `file` value on the same `unit_ref` via view: must rerun because `records` is a regular table.
        b.save_view("records_v", "SELECT unit_ref, id, 'renamed.txt' AS file, val FROM records")
        rec_calls.clear()
        s_tbl_rename = b.run(see_file, over="records_v", into="seen_tbl").summary
        assert (s_tbl_rename.processed, s_tbl_rename.reused) == (1, 0)
        assert s_tbl_rename.rerun == {"input changed": 1}
        assert rec_calls == ["renamed.txt"]


def test_run_core_selection_target_allows_member_input_unit_ref_and_rejects_foreign(tmp_path):
    from laceleaf.units import Result

    core = desk(tmp_path)
    core.write_keyed("payments", [{"id": "P-1"}, {"id": "P-2"}], keys=["id"])
    refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM payments")}

    @laceleaf.tool(columns={"pid": str}, version=1)
    def dummy(row):
        return {"pid": row["id"]}

    # 1. Selection target allows member input_unit_ref (dict key + Result), None, and group ref; keeps group ref on row.
    def invoke_valid(row, sides):
        sides["_members"] = [{"unit_ref": refs["P-1"]}, {"unit_ref": refs["P-2"]}]
        res_obj = Result(pid="P-2")
        res_obj.unit_ref = refs["P-2"]
        return [
            {"input_unit_ref": refs["P-1"], "pid": "P-1"},
            res_obj,
            {"input_unit_ref": row["unit_ref"], "pid": "GRP"},
            {"input_unit_ref": None, "pid": "NONE"},
        ]

    sel = _make_group_selection(core, [("_group:g1.v1", "ALL")], deps=("payments",))
    try:
        s1 = run(
            core,
            dummy,
            over=sel,
            into="sel_out",
            invoke=invoke_valid,
            meta_extra={"selection": True, "group_by": []},
        )
    finally:
        sel.con.close()
    assert (s1.processed, s1.with_results, s1.failed) == (1, 1, 0)
    rows = core.query_rows("SELECT input_unit_ref, pid FROM sel_out ORDER BY pid")
    assert rows == [
        {"input_unit_ref": "_group:g1.v1", "pid": "GRP"},
        {"input_unit_ref": "_group:g1.v1", "pid": "NONE"},
        {"input_unit_ref": "_group:g1.v1", "pid": "P-1"},
        {"input_unit_ref": "_group:g1.v1", "pid": "P-2"},
    ]

    # 2. Selection target rejects foreign input_unit_ref and non-str input_unit_ref with `foreign_unit`.
    for bad_src in ("payments:999.0", 42):
        def invoke_bad(row, sides, _bad=bad_src):
            sides["_members"] = [{"unit_ref": refs["P-1"]}]
            return [{"input_unit_ref": _bad, "pid": "P-1"}]

        sel_bad = _make_group_selection(core, [("_group:g1.v2", "ALL")], deps=("payments",))
        try:
            with pytest.raises(laceleaf.LaceleafError) as exc:
                run(
                    core,
                    dummy,
                    over=sel_bad,
                    into="sel_bad",
                    invoke=invoke_bad,
                    strict=True,
                    meta_extra={"selection": True, "group_by": []},
                )
            assert exc.value.code == "foreign_unit"
        finally:
            sel_bad.con.close()

    # 3. Non-selection target still refuses `input_unit_ref`.
    @laceleaf.tool(columns={"pid": str}, version=1)
    def plain_bad(row):
        return {"input_unit_ref": row["unit_ref"], "pid": row["id"]}

    with pytest.raises(laceleaf.LaceleafError) as exc_plain:
        run(core, plain_bad, over="payments", into="plain_bad_out", strict=True)
    assert exc_plain.value.code == "invalid_result"


def test_run_core_status_hides_removed_rows_and_tracks_scope_staleness(tmp_path):
    core = desk(tmp_path)
    core.write_keyed("items", [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}, {"id": 3, "v": "c"}], keys=["id"])
    refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM items")}
    core.save_view("chosen", "SELECT * FROM items")

    @laceleaf.tool(columns={"v": str}, version=1)
    def copy_v(row):
        return {"v": row["v"]}

    # 1. Layer with sources + scopes: narrowing `chosen` marks departed units `out_of_date`,
    #    while another static scope (`adhoc`) keeps its held entity `done`.
    import pyarrow as pa

    from laceleaf.pipeline.scopes import KIND_LAYER, ScopeDelta

    scopes_meta = {
        "sql:chosen": {"sql": 'SELECT * FROM main."chosen"'},
        "adhoc": {"sql": None},
    }
    init_scope_delta = ScopeDelta(
        into="scoped_out",
        delta_table=pa.table({
            "scope_kind": pa.array([KIND_LAYER] * 4, type=pa.string()),
            "owner": pa.array(["sql:chosen", "sql:chosen", "sql:chosen", "adhoc"], type=pa.string()),
            "entity": pa.array(["items:1", "items:2", "items:3", "items:2"], type=pa.string()),
            "_laceleaf_deleted": pa.array([False, False, False, False], type=pa.bool_()),
        }),
        ensure_table=True,
        meta_scopes=scopes_meta,
    )
    run(
        core,
        copy_v,
        over="items",
        into="scoped_out",
        meta_extra={"sources": ["items"], "scopes": scopes_meta},
        scope_delta=init_scope_delta,
    )
    assert {
        r["unit_ref"]: r["state"] for r in core.query_rows("SELECT unit_ref, state FROM scoped_out_status")
    } == {refs[1]: "done", refs[2]: "done", refs[3]: "done"}

    # Narrow chosen to id = 1: items:1 stays done (in chosen), items:2 stays done (in adhoc), items:3 becomes out_of_date.
    core.save_view("chosen", "SELECT * FROM items WHERE id = 1")
    assert {
        r["unit_ref"]: r["state"] for r in core.query_rows("SELECT unit_ref, state FROM scoped_out_status")
    } == {refs[1]: "done", refs[2]: "done", refs[3]: "out_of_date"}

    # Remove items:3: hidden from scoped_out_status (including after editing items:3 -> .1), kept in _status__scoped_out.
    rem_scope_delta = ScopeDelta(
        into="scoped_out",
        delta_table=pa.table({
            "scope_kind": pa.array([KIND_LAYER, KIND_LAYER], type=pa.string()),
            "owner": pa.array(["sql:chosen", "sql:chosen"], type=pa.string()),
            "entity": pa.array(["items:2", "items:3"], type=pa.string()),
            "_laceleaf_deleted": pa.array([True, True], type=pa.bool_()),
        }),
        ensure_table=True,
        meta_scopes=None,
    )
    sel_empty = _make_group_selection(core, [], deps=("items",))
    try:
        s_rem = run(
            core,
            copy_v,
            over=sel_empty,
            into="scoped_out",
            removed_refs=[refs[3]],
            meta_extra={"sources": ["items"], "scopes": scopes_meta},
            scope_delta=rem_scope_delta,
        )
    finally:
        sel_empty.con.close()
    assert s_rem.removed == 1
    assert {
        r["unit_ref"]: r["state"] for r in core.query_rows("SELECT unit_ref, state FROM scoped_out_status")
    } == {refs[1]: "done", refs[2]: "done"}
    backing = {
        r["input_unit_ref"]: r["state"]
        for r in core.query_rows("SELECT input_unit_ref, state FROM _status__scoped_out")
    }
    assert backing[refs[3]] == "removed"

    # Editing removed entity items:3 (.0 -> .1) must NOT resurrect it as out_of_date in scoped_out_status.
    core.write_keyed("items", [{"id": 3, "v": "c_edited"}], keys=["id"])
    assert {
        r["unit_ref"]: r["state"] for r in core.query_rows("SELECT unit_ref, state FROM scoped_out_status")
    } == {refs[1]: "done", refs[2]: "done"}

    # 2. Updating scopes on a run handed no units (every unit reused) rebuilds status view SQL (`status_sql_changed`), even without `sources`.
    core.save_view("only_one", "SELECT * FROM items WHERE id = 1")
    run(core, copy_v, over="items", into="no_sources_scoped")
    assert len(core.query_rows("SELECT unit_ref FROM no_sources_scoped_status")) == 3
    no_units = _make_group_selection(core, [], deps=("items",))
    try:
        s_meta_only = run(
            core,
            copy_v,
            over=no_units,
            into="no_sources_scoped",
            meta_extra={"scopes": {"sql:only_one": {"sql": 'SELECT * FROM main."only_one"'}}},
            scope_delta=ScopeDelta(
                into="no_sources_scoped",
                delta_table=pa.table({
                    "scope_kind": pa.array([KIND_LAYER], type=pa.string()),
                    "owner": pa.array(["sql:only_one"], type=pa.string()),
                    "entity": pa.array(["items:1"], type=pa.string()),
                    "_laceleaf_deleted": pa.array([False], type=pa.bool_()),
                }),
                ensure_table=True,
                meta_scopes={"sql:only_one": {"sql": 'SELECT * FROM main."only_one"'}},
            ),
        )
    finally:
        no_units.con.close()
    assert s_meta_only.processed == 0
    states_no_src = {
        r["unit_ref"]: r["state"] for r in core.query_rows("SELECT unit_ref, state FROM no_sources_scoped_status")
    }
    assert states_no_src[refs[1]] == "done"
    assert states_no_src[refs[2]] == "out_of_date"


def test_run_saved_parity_usage_narrow_hydration_rebind_stage_evidence_and_scopes(tmp_path):
    """End-to-end Bucket.run parity: usage forwarding, narrow SELECT unit_ref Row hydration,
    held Relation rebinding to current revision, scoped recipe stage reference_evidence, and
    saved-view scope metadata + removed count."""
    with laceleaf.open(tmp_path / "b_parity", create=True) as b:
        items = b.add_table(
            "items",
            [{"id": 1, "txt": "alpha", "note": "n1"}, {"id": 2, "txt": "beta", "note": "n2"}],
            key="id",
        )
        # 1. Plain saved run (counts is None) forwards usage and hydrates narrow SELECT unit_ref Rows.
        @laceleaf.tool(columns={"word": str})
        def tag_word(row):
            laceleaf.report_usage("local/m1", tokens_in=len(row["txt"]), tokens_out=1)
            return {"word": row["txt"].upper(), "cite": row.cite(row["txt"], field="txt")}

        s_narrow = b.run(tag_word, over="SELECT unit_ref FROM items WHERE id = 1", into="tags", strict=True).summary
        assert (s_narrow.processed, s_narrow.with_results, s_narrow.failed) == (1, 1, 0)
        assert s_narrow.usage == {"local/m1": {"tokens_in": 5, "tokens_out": 1}}
        assert b.sql("SELECT id, word FROM tags").fetchall() == [(1, "ALPHA")]

        # 2. Held Relation `items` (captured before `tags` existed) rebinds to current revision when referencing `tags`,
        #    and the side-input Summary branch (counts is not None) forwards usage too.
        @laceleaf.tool(columns={"joined": str})
        def with_ref(row):
            laceleaf.report_usage("local/m2", tokens_in=3, tokens_out=2)
            ref_rows = row.reference_rows("tags")
            return {"joined": f"{row['txt']}:{ref_rows[0]['word']}"}

        s_rebind = items.run(with_ref, into="rebound_out", reference="tags", strict=True).summary
        assert (s_rebind.processed, s_rebind.with_results, s_rebind.failed) == (2, 2, 0)
        assert s_rebind.usage == {"local/m2": {"tokens_in": 6, "tokens_out": 4}}
        assert sorted(b.sql("SELECT id, joined FROM rebound_out").fetchall()) == [(1, "alpha:ALPHA"), (2, "beta:ALPHA")]

        # 3. Scoped recipe stage view reference_evidence resolves citations for own rows and blocks sibling rows.
        (tmp_path / "alice.txt").write_text("alice body", encoding="utf-8")
        (tmp_path / "bob.txt").write_text("bob body", encoding="utf-8")
        b.add_files("files", [tmp_path / "alice.txt", tmp_path / "bob.txt"])

        @laceleaf.tool(columns={"tag": str})
        def tag_file(f):
            return {"tag": f.file, "cite": f.cite()}

        alice = b.project("alice", files="SELECT file FROM files WHERE file LIKE 'alice%'")
        bob = b.project("bob", files="SELECT file FROM files WHERE file LIKE 'bob%'")
        alice.define("ftags", tag_file, over="files")
        bob.define("ftags", tag_file, over="files")
        b.refresh(strict=True)
        bob_ref = str(bob["ftags"].project("unit_ref").fetchone()[0])

        @laceleaf.tool(columns={"ev_count": int, "bob_ev_count": int})
        def check_stage_ev(row):
            a_row = row.reference_rows("alice.ftags")[0]
            own_ev = row.evidence("alice.ftags", a_row.ref)
            sib_ev = row.evidence("alice.ftags", bob_ref)
            return {"ev_count": len(own_ev), "bob_ev_count": len(sib_ev), "cite": own_ev}

        mem_ev = b["items"].filter("id = 1").run(check_stage_ev, reference="alice.ftags", strict=True)
        assert [(r["ev_count"], r["bob_ev_count"]) for r in mem_ev] == [(1, 0)]
        b.run(check_stage_ev, over="SELECT unit_ref FROM items WHERE id = 1", into="stage_ev_out",
              reference="alice.ftags", strict=True)
        assert b.sql("SELECT ev_count, bob_ev_count FROM stage_ev_out").fetchall() == [(1, 0)]

        # 4. Saved view scope metadata tracks staleness and reports removed count in Summary.
        b.save_view("chosen", "SELECT * FROM items")
        assert b.run(tag_word, over="chosen", into="scoped_tags", strict=True).summary.processed == 2
        b.save_view("chosen", "SELECT * FROM items WHERE id = 1")
        assert sorted(b.sql("SELECT state FROM scoped_tags_status").fetchall()) == [("done",), ("out_of_date",)]
        p_rem = b.plan(tag_word, over="chosen", into="scoped_tags")
        assert (p_rem.to_run, p_rem.reused, p_rem.to_remove) == (0, 1, 1)
        s_rem = b.run(tag_word, over="chosen", into="scoped_tags", strict=True).summary
        assert s_rem.removed == 1
        assert "1 removed (left the selection)" in str(s_rem)
        assert b.sql("SELECT id, word FROM scoped_tags").fetchall() == [(1, "ALPHA")]
        assert b.sql("SELECT state FROM scoped_tags_status").fetchall() == [("done",)]


def test_run_saved_tracked_global_warning_and_pinned_code_parts_baseline(tmp_path):
    """Saved runs emit TrackedGlobalWarning for unpinned global mutations and preserve pinned code_parts baseline."""
    import importlib.util
    import sys
    import warnings

    mod_path = tmp_path / "run_parity_mod.py"
    mod_path.write_text(
        "import laceleaf\n"
        "SEEN = []\n"
        "PREFIX = 'v1:'\n"
        "@laceleaf.tool(columns={'out': str})\n"
        "def mut_tool(row):\n"
        "    SEEN.append(row['id'])\n"
        "    return {'out': str(row['id'])}\n"
        "@laceleaf.tool(columns={'out': str}, version=1)\n"
        "def pin_tool(row):\n"
        "    return {'out': PREFIX + str(row['id'])}\n",
        encoding="utf-8",
    )
    spec_mod = importlib.util.spec_from_file_location("run_parity_mod", mod_path)
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    sys.modules["run_parity_mod"] = mod
    spec_mod.loader.exec_module(mod)

    with laceleaf.open(tmp_path / "b_warn_pin", create=True) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}], key="id")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            b.run(mod.mut_tool, over="items", into="mut_out", strict=True)
        msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert len(msgs) == 1 and "changed the tracked global 'SEEN'" in msgs[0]

        # Pinned tool records original baseline; editing PREFIX and adding row 3 preserves baseline and pin notice.
        b.run(mod.pin_tool, over="items", into="pin_out", strict=True)
        with b.core.catalog.read() as rev:
            orig_code_parts = dict(rev.relations["pin_out"].meta["code_parts"])

        mod.PREFIX = "v2:"
        b.add_table("items", [{"id": 3}], key="id", mode="append")
        s_grown = b.run(mod.pin_tool, over="items", into="pin_out", strict=True).summary
        assert s_grown.processed == 1
        assert any("pinned at version 1" in n and "PREFIX" in n for n in s_grown.notices)
        with b.core.catalog.read() as rev:
            assert rev.relations["pin_out"].meta["code_parts"] == orig_code_parts
        p_after = b.plan(mod.pin_tool, over="items", into="pin_out")
        assert any("pinned at version 1" in n and "PREFIX" in n for n in p_after.notices)


def test_attached_pin_inputs_mirror_repin_edition_bump_and_detach(tmp_path, monkeypatch):
    import shutil

    import pyarrow as pa
    from conftest import make_pdf

    from laceleaf.core.engine import pin_inputs
    from laceleaf.storage.catalog import RelationDescriptor

    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    remote1 = tmp_path / "remote1"
    mirror = tmp_path / "mirror"

    @laceleaf.tool(columns={"vendor": str, "amount": int})
    def parse_vendor(page):
        words = page.text().split()
        return {"vendor": words[1], "amount": int(words[3]), "cite": page.cite(f"{words[1]} total {words[3]}")}

    with laceleaf.open(tmp_path / "desk", create=True) as a:
        (tmp_path / "v1").mkdir()
        p1 = make_pdf(tmp_path / "v1" / "acme.pdf", ["Vendor Acme total 100"])
        p2 = make_pdf(tmp_path / "v1" / "birch.pdf", ["Vendor Birch total 200"])
        a.add_files("files", [p1, p2], root=tmp_path / "v1")
        a.define("vendors", parse_vendor, over=a.pages("files"))
        a.refresh()
        ed1 = a.publish(remote1.as_uri())["edition"]
        shutil.copytree(remote1, mirror)

        with laceleaf.open(tmp_path / "beat", create=True) as b:
            b.add_table("beat", pa.table({"id": [1, 2], "vendor": ["Acme", "Birch"]}), key="id")
            b.attach("docs", remote1.as_uri())

            # Unknown alias and unknown relation in a pinned edition both raise unknown_name.
            with b.core.catalog.read() as rev:
                with pytest.raises(laceleaf.LaceleafError) as e_alias:
                    pin_inputs(rev, sources=["beat"], references=["missing.vendors"], core=b.core)
                assert e_alias.value.code == "unknown_name"
                with pytest.raises(laceleaf.LaceleafError) as e_rel:
                    pin_inputs(rev, sources=["beat"], references=["docs.no_such_rel"], core=b.core)
                assert e_rel.value.code == "unknown_name"
                pin_v1 = pin_inputs(rev, sources=["beat"], references=["docs.vendors"], core=b.core)
                # Also works without explicit core argument.
                assert pin_inputs(rev, sources=["beat"], references=["docs.vendors"]) == pin_v1

            beat_refs = {r["vendor"]: r["unit_ref"] for r in b.core.query_rows("SELECT vendor, unit_ref FROM beat")}

            # Repinning to a mirror of the same edition keeps identical pin identity and accepts publish_derived.
            assert b.attach("docs", mirror.as_uri())["edition"] == ed1
            with b.core.catalog.read() as rev_mirror:
                pin_mirror = pin_inputs(rev_mirror, sources=["beat"], references=["docs.vendors"], core=b.core)
            assert pin_mirror.pinned_identities == pin_v1.pinned_identities
            pub_mirror = b.core.publish_derived(
                "mirror_hits",
                [{"amount": 100, "input_unit_ref": beat_refs["Acme"]}],
                pin=pin_v1,
                completed_source_refs=[beat_refs["Acme"]],
            )
            assert (pub_mirror.published, pub_mirror.stale) == (1, 0)

            # Republishing a new edition changes the pin identity; old pin marks rows stale.
            (tmp_path / "v2").mkdir()
            p1_v2 = make_pdf(tmp_path / "v2" / "acme.pdf", ["Vendor Acme total 150"])
            a.add_files("files", [p1_v2], root=tmp_path / "v2")
            a.refresh()
            ed2 = a.publish(remote1.as_uri())["edition"]
            assert ed2 != ed1
            b.attach("docs", remote1.as_uri())
            with b.core.catalog.read() as rev_v2:
                pin_v2 = pin_inputs(rev_v2, sources=["beat"], references=["docs.vendors"], core=b.core)
            assert pin_v2.pinned_identities != pin_v1.pinned_identities
            pub_old = b.core.publish_derived(
                "mirror_hits",
                [{"amount": 100, "input_unit_ref": beat_refs["Birch"]}],
                pin=pin_v1,
            )
            assert (pub_old.published, pub_old.stale) == (0, 1)

            # Detaching the alias causes publish_derived and run_core flush to mark rows stale cleanly.
            def detach_docs():
                with b.core.catalog.write() as tx:
                    tx.set_relation(
                        RelationDescriptor(
                            name="_laceleaf_attachments",
                            schema=(),
                            policy="keyed",
                            parts=(),
                            keys=(),
                            meta={"internal": True, "attachments": {}},
                        )
                    )

            @laceleaf.tool(columns={"amount": int})
            def detach_mid_run(row):
                detach_docs()
                return {"amount": 1}

            res_detach = run(
                b.core,
                detach_mid_run,
                over="beat",
                into="detached_hits",
                reference={"docs.vendors": "vendor"},
                invoke=lambda row, sides: detach_mid_run.fn(row),
            )
            assert res_detach.dropped == 2
            pub_detached = b.core.publish_derived(
                "mirror_hits",
                [{"amount": 200, "input_unit_ref": beat_refs["Birch"]}],
                pin=pin_v2,
            )
            assert (pub_detached.published, pub_detached.stale) == (0, 1)


def test_attached_cite_provenance_rejects_cross_unit_and_same_named_local_leaks(tmp_path, monkeypatch):
    import pyarrow as pa
    from conftest import make_pdf

    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    remote_dir = tmp_path / "remote"

    @laceleaf.tool(columns={"vendor": str, "amount": int})
    def parse_vendor(page):
        words = page.text().split()
        return {"vendor": words[1], "amount": int(words[3]), "cite": page.cite(f"{words[1]} total {words[3]}")}

    with laceleaf.open(tmp_path / "desk", create=True) as a:
        (tmp_path / "v1").mkdir()
        p1 = make_pdf(tmp_path / "v1" / "acme.pdf", ["Vendor Acme total 100"])
        p2 = make_pdf(tmp_path / "v1" / "birch.pdf", ["Vendor Birch total 200"])
        a.add_files("files", [p1, p2], root=tmp_path / "v1")
        a.define("vendors", parse_vendor, over=a.pages("files"))
        a.refresh()
        a.publish(remote_dir.as_uri())

    with laceleaf.open(tmp_path / "beat", create=True) as b:
        b.add_table("beat", pa.table({"id": [1, 2], "vendor": ["Acme", "Birch"]}), key="id")
        # Create a LOCAL relation also named `vendors` whose unit_ref prefix (`vendors:1.0`) matches the edition's.
        b.add_table("vendors", pa.table({"id": [1], "note": ["local secret"]}), key="id")
        local_vendor_ref = b.sql("SELECT unit_ref FROM vendors").fetchone()[0]
        b.attach("docs", remote_dir.as_uri())

        cites_by_vendor = {
            v: c for v, c in b.sql("SELECT vendor, cite FROM docs.vendors").fetchall()
        }

        # 1. Forwarding a different unit's attached edition citation is rejected with citation_mismatch.
        @laceleaf.tool(columns={"amount": int})
        def steal_other_row_cite(row):
            other = "Birch" if row["vendor"] == "Acme" else "Acme"
            return {"amount": 1, "cite": cites_by_vendor[other]}

        with pytest.raises(laceleaf.LaceleafError) as e_cross:
            b["beat"].run(
                steal_other_row_cite,
                into="stolen_hits",
                reference={"docs.vendors": "vendor"},
                strict=True,
            )
        assert e_cross.value.code == "citation_mismatch"

        # 2. Referencing `docs.vendors` must NOT allow citing the unrelated local `vendors` table's unit_ref.
        @laceleaf.tool(columns={"amount": int})
        def steal_local_same_name(row):
            return {"amount": 1, "cite": f"unit:{local_vendor_ref}"}

        with pytest.raises(laceleaf.LaceleafError) as e_local:
            b["beat"].run(
                steal_local_same_name,
                into="local_leak_hits",
                reference={"docs.vendors": "vendor"},
                strict=True,
            )
        assert e_local.value.code == "citation_mismatch"


def test_run_core_rejects_attached_driving_source_before_tool_runs(tmp_path):
    """run_core.run must refuse an attached edition relation as over= before executing any tool."""
    import laceleaf
    from laceleaf.errors import LaceleafError
    from laceleaf.pipeline.calls import run as run_core_run

    src = laceleaf.open(tmp_path / "src", create=True)
    src.add_table("items", [{"id": 1, "text": "hello"}], key="id")
    url = f"file://{tmp_path / 'remote'}"
    src.publish(url)
    src.close()

    calls = 0

    def echo(row, sides):
        nonlocal calls
        calls += 1
        return [{"out": row["text"]}]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.attach("src", url)
        b.add_table("local_items", [{"id": 1}], key="id")

        with pytest.raises(LaceleafError) as err:
            run_core_run(b.core, echo, over="src.items", into="r", columns={"out": str})
        assert err.value.code == "invalid_argument"
        assert "reference=" in str(err.value)
        assert calls == 0
        with b.catalog.read() as rev:
            assert "r" not in rev.relations

        # Attached relation as reference= beside a local driving source still succeeds and stays queryable.
        def join_ref(row, items):
            return [{"out": items[0]["text"]}]

        summary = run_core_run(
            b.core,
            join_ref,
            over="local_items",
            into="r",
            reference={"items": ("src.items", "id", "id")},
            columns={"out": str},
        )
        assert summary.processed == 1
        assert summary.with_results == 1
        assert b.sql("SELECT out FROM r").fetchall() == [("hello",)]


def test_unsaved_r8_key_exclusion_and_no_unit_ref_view_reference_citation(tmp_path):
    """Unsaved runs exclude table/source keys from inferred Row.cite() and allow citing the primary unit
    even when a declared reference view has no unit_ref column."""
    with laceleaf.open(tmp_path / "b_unsaved_r8", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": "D-1", "dept_id": 1, "body": "Acme Corp contract"},
                {"id": "D-2", "dept_id": 2, "body": "Bridge repair notice"},
            ],
            key="id",
        )
        b.save_view("dept_totals", "SELECT dept_id, count(*) AS n FROM docs GROUP BY dept_id")

        @laceleaf.tool(columns={"cnt": int})
        def cite_body_with_agg_ref(row):
            n = int(row.reference["dept_totals"].fetchall()[0][1])
            quote = "Acme Corp" if row["id"] == "D-1" else "Bridge repair"
            return {"cnt": n, "cite": row.cite(quote)}

        mem = b["docs"].run(
            cite_body_with_agg_ref,
            reference={"dept_totals": ("dept_id", "dept_id")},
            strict=True,
        )
        assert mem.summary.failed == 0 and len(mem) == 2
        assert [(r["cite"][0].field, r["cite"][0].quote) for r in mem] == [
            ("body", "Acme Corp"),
            ("body", "Bridge repair"),
        ]

        # Calling reference_rows on the same no-unit_ref view still raises no_unit_ref.
        @laceleaf.tool(columns={"n": int})
        def touch_no_ref(row):
            return {"n": len(row.reference_rows("dept_totals"))}

        with pytest.raises(laceleaf.LaceleafError) as exc:
            b["docs"].run(touch_no_ref, reference={"dept_totals": ("dept_id", "dept_id")}, strict=True)
        assert exc.value.code == "no_unit_ref"


def test_reference_row_outer_join_null_unit_ref_raises_unknown_ref(tmp_path):
    """LEFT JOIN reference views with SQL NULL unit_ref must not match reference_row(..., 'None')."""
    with laceleaf.open(tmp_path / "b_outer_ref", create=True) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
        b.add_table("notes", [{"id": 2, "note": "matched"}], key="id")
        b.save_view(
            "optional_match",
            "SELECT n.unit_ref AS unit_ref, i.id AS item_id, n.note AS note "
            "FROM items i LEFT JOIN notes n ON i.id = n.id",
        )
        matched_ref = str(b.sql("SELECT unit_ref FROM notes WHERE id = 2").fetchone()[0])

        @laceleaf.tool(columns={"status": str})
        def check_lookup(row):
            if row["id"] == 1:
                try:
                    row.reference_row("optional_match", "None")
                except laceleaf.LaceleafError as exc:
                    return {"status": exc.code}
                return {"status": "unexpected_hit"}
            found = row.reference_row("optional_match", matched_ref)
            return {"status": f"ok:{found['note']}"}

        # Both saved and unsaved runs must reject "None" with unknown_ref while resolving matched_ref.
        mem = b["items"].run(check_lookup, reference={"optional_match": ("id", "item_id")}, strict=True)
        assert [r["status"] for r in mem] == ["unknown_ref", "ok:matched"]

        b["items"].run(check_lookup, into="checked", reference={"optional_match": ("id", "item_id")}, strict=True)
        assert b.sql("SELECT id, status FROM checked ORDER BY id").fetchall() == [
            (1, "unknown_ref"),
            (2, "ok:matched"),
        ]


def test_selection_made_documents_accept_member_files_and_reject_foreign_files(tmp_path):
    """Selection tools may return made documents from member File units or the Selection, but not foreign units."""
    from conftest import make_pdf, pdf_bytes

    p1 = make_pdf(tmp_path / "p1.pdf", ["Alpha one", "Alpha two"])
    p2 = make_pdf(tmp_path / "p2.pdf", ["Beta one", "Beta two"])
    extra_pdf = pdf_bytes([b"BT /F1 12 Tf 72 720 Td (Generated) Tj ET"])

    with laceleaf.open(tmp_path / "b_sel_docs", create=True) as b:
        b.add_files("packets", [p1, p2], root=tmp_path)

        # Member File.pages() and Selection.new_document() both succeed.
        @laceleaf.tool(columns={"doc": laceleaf.Document}, input="selection")
        def bundle(selection):
            for f in selection:
                yield {"key": f"{f.file}:p1", "doc": f.pages(1, 1)}
            yield {"key": "extra", "doc": selection.new_document(extra_pdf, name="extra.pdf")}

        s1 = b.run(bundle, over=b["packets"].filter("file = 'p1.pdf'"), into="bundled").summary
        assert (s1.processed, s1.with_results, s1.failed) == (1, 1, 0)
        assert sorted(b.sql('SELECT parent, page_count FROM "bundled.doc"').fetchall(), key=lambda r: (r[0] or "", r[1])) == [
            (None, 1),
            (b.sql("SELECT unit_ref FROM packets WHERE file = 'p1.pdf'").fetchone()[0], 1),
        ]

        # Switching which member file produces a pages(1, 1) doc updates results_sig and replaces made docs cleanly.
        @laceleaf.tool(name="pick_one", columns={"doc": laceleaf.Document}, input="selection", version=1)
        def pick_first(selection):
            chosen = sorted(selection, key=lambda f: f.file)[0]
            return {"key": "picked", "doc": chosen.pages(1, 1)}

        @laceleaf.tool(name="pick_one", columns={"doc": laceleaf.Document}, input="selection", version=2)
        def pick_second(selection):
            chosen = sorted(selection, key=lambda f: f.file)[1]
            return {"key": "picked", "doc": chosen.pages(1, 1)}

        s_pick1 = b.run(pick_first, over="packets", into="picked").summary
        assert (s_pick1.with_results, s_pick1.failed) == (1, 0)
        sig1 = b.sql("SELECT results_sig FROM picked_status").fetchone()[0]
        s_pick2 = b.run(pick_second, over="packets", into="picked").summary
        assert (s_pick2.with_results, s_pick2.failed) == (1, 0)
        sig2 = b.sql("SELECT results_sig FROM picked_status").fetchone()[0]
        assert sig1 != sig2
        p2_ref = b.sql("SELECT unit_ref FROM packets WHERE file = 'p2.pdf'").fetchone()[0]
        assert b.sql('SELECT parent, page_count FROM "picked.doc"').fetchall() == [(p2_ref, 1)]

        # A document belonging to a File outside the selection's members is rejected.
        captured_p2: list[laceleaf.File] = []

        @laceleaf.tool(columns={"seen": str}, input="selection")
        def capture(selection):
            captured_p2.extend(list(selection))
            return {"seen": "ok"}

        b.run(capture, over=b["packets"].filter("file = 'p2.pdf'"), into="captured")
        assert len(captured_p2) == 1

        @laceleaf.tool(columns={"doc": laceleaf.Document}, input="selection")
        def smuggle(selection):
            return {"key": "bad", "doc": captured_p2[0].pages(1, 1)}

        s_bad = b.run(smuggle, over=b["packets"].filter("file = 'p1.pdf'"), into="smuggled").summary
        assert (s_bad.with_results, s_bad.failed) == (0, 1)
        assert len(s_bad.failures) == 1
        assert s_bad.failures[0][1].startswith("invalid_result: ")
        assert "does not belong to unit" in s_bad.failures[0][1]
        assert b.sql("SELECT state, code FROM smuggled_status").fetchall() == [("failed", "invalid_result")]

    # A File retained from a different bucket with the same bucket-local unit_ref must also be rejected.
    alpha = tmp_path / "alpha.pdf"
    beta = tmp_path / "beta.pdf"
    make_pdf(alpha, ["Alpha page 1"])
    make_pdf(beta, ["Beta page 1"])
    captured_from_a: list[laceleaf.File] = []

    @laceleaf.tool(columns={"seen": str}, input="selection")
    def capture_a(selection):
        captured_from_a.extend(list(selection))
        return {"seen": "ok"}

    @laceleaf.tool(columns={"doc": laceleaf.Document}, input="selection")
    def smuggle_from_a(selection):
        return {"key": "cross", "doc": captured_from_a[0].pages(1, 1)}

    with laceleaf.open(tmp_path / "bucket_a", create=True) as ba, laceleaf.open(tmp_path / "bucket_b", create=True) as bb:
        ba.add_files("packets", [alpha])
        bb.add_files("packets", [beta])
        ref_a = ba.sql("SELECT unit_ref FROM packets").fetchone()[0]
        ref_b = bb.sql("SELECT unit_ref FROM packets").fetchone()[0]
        assert ref_a == ref_b  # colliding bucket-local unit_ref across distinct buckets

        ba.run(capture_a, over="packets", into="cap_a")
        assert len(captured_from_a) == 1

        s_cross = bb.run(smuggle_from_a, over="packets", into="picked", strict=False).summary
        assert (s_cross.with_results, s_cross.failed) == (0, 1)
        assert len(s_cross.failures) == 1
        assert s_cross.failures[0][1].startswith("invalid_result: ")
        assert "does not belong to this bucket" in s_cross.failures[0][1]
        assert bb.sql("SELECT state, code FROM picked_status").fetchall() == [("failed", "invalid_result")]
        assert bb.sql("SELECT count(*) FROM picked").fetchone() == (0,)


def test_saved_run_failures_prefix_laceleaf_error_code(tmp_path):
    """Saved run summary.failures prefixes LaceleafError entries with '<code: >' while keeping status.message clean."""
    import json

    with laceleaf.open(tmp_path / "b_err_prefix", create=True) as b:
        b.add_table("items", [{"id": 1, "grp": "A"}, {"id": 2, "grp": "B"}, {"id": 3, "grp": "C"}], key="id")
        refs = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())

        @laceleaf.tool(columns={"v": int})
        def mixed(row):
            if row["id"] == 1:
                raise laceleaf.LaceleafError("custom_code", "something broke")
            if row["id"] == 2:
                raise ValueError("plain boom")
            return {"v": row["id"]}

        s = b["items"].run(mixed, into="out", strict=False).summary
        assert (s.with_results, s.failed) == (1, 2)
        failures = dict(s.failures)
        assert failures == {
            refs[1]: "custom_code: something broke",
            refs[2]: "ValueError: plain boom",
        }
        status = {
            ref: (state, code, msg)
            for ref, state, code, msg in b.sql("SELECT unit_ref, state, code, message FROM out_status").fetchall()
        }
        assert status[refs[1]] == ("failed", "custom_code", "something broke")
        assert status[refs[2]] == ("failed", "tool_error", "plain boom")
        assert status[refs[3]] == ("done", None, None)

        # Grouped selection failure preserves the group key JSON prefix before '<code: >'.
        @laceleaf.tool(columns={"n": int}, input="selection")
        def fail_group(selection):
            if selection.keys["grp"] == "A":
                raise laceleaf.LaceleafError("group_bad", "bad group")
            return {"n": len(selection)}

        sg = b["items"].per("grp").run(fail_group, into="grouped_out", strict=False).summary
        assert (sg.with_results, sg.failed) == (2, 1)
        assert len(sg.failures) == 1
        assert sg.failures[0][1] == f'{json.dumps({"grp": "A"})}: group_bad: bad group'


@pytest.mark.parametrize("parallel", [1, 3])
def test_parallel_flush_commit_fault_never_retries_or_duplicates(tmp_path, monkeypatch, parallel):
    """A flush/commit fault must never retry pending commits during calls.drain() in serial or parallel mode."""
    import contextlib

    import pyarrow as pa

    from laceleaf.pipeline import calls as run_core

    with laceleaf.open(tmp_path / f"b_fault_{parallel}", create=True) as b:
        b.add_table("t", pa.table({"id": list(range(1, 7))}), key="id")
        commits = [0]
        real_write = b.core.catalog.write
        real_run = run_core.run

        @contextlib.contextmanager
        def flaky_write():
            commits[0] += 1
            if commits[0] == 2:
                raise OSError("disk full")
            with real_write() as tx:
                yield tx

        def run_flush_1(*args, **kwargs):
            kwargs["flush_units"] = 1
            return real_run(*args, **kwargs)

        monkeypatch.setattr(run_core, "run", run_flush_1)
        monkeypatch.setattr(b.core.catalog, "write", flaky_write)

        with pytest.raises(OSError, match="disk full"):
            b.run(lambda row: {"v": row["id"]}, over="t", into="out", columns={"v": int}, parallel=parallel)
        assert commits[0] == 2

        monkeypatch.undo()
        with laceleaf.open(b.path) as again:
            assert again.sql("SELECT count(*), count(DISTINCT input_unit_ref) FROM out").fetchone() == (1, 1)


def test_saved_summary_first_failure_count_exact_past_cap(tmp_path, monkeypatch):
    """Saved Summary.first_reason_failed tracks matching first-reason failures past run_core._MAX_FAILURES."""
    import pyarrow as pa

    from laceleaf.pipeline import calls as run_core

    monkeypatch.setattr(run_core, "_MAX_FAILURES", 2)

    @laceleaf.tool(columns={"v": int})
    def no_backend(row):
        if row["id"] == 3:
            raise ValueError("bad row")
        raise ModuleNotFoundError("No module named 'litellm'")

    with laceleaf.open(tmp_path / "b_fail_cap", create=True) as b:
        b.add_table("t", pa.table({"id": [1, 2, 3, 4, 5]}), key="id")
        b.add_table("refs", pa.table({"id": [1], "label": ["a"]}), key="id")

        # Direct saved path (counts is None).
        s_plain = b.run(no_backend, over="t", into="v_plain").summary
        assert (s_plain.failed, len(s_plain.failures), s_plain.first_reason_failed) == (5, 2, 4)
        assert (
            str(s_plain).splitlines()[1]
            == "first failure: ModuleNotFoundError: No module named 'litellm' (4 of 5 failed units; see b.errors())"
        )

        # Planned side-input saved path (counts is not None).
        s_ref = b.run(no_backend, over="t", into="v_ref", reference="refs").summary
        assert (s_ref.failed, len(s_ref.failures), s_ref.first_reason_failed) == (5, 2, 4)
        assert (
            str(s_ref).splitlines()[1]
            == "first failure: ModuleNotFoundError: No module named 'litellm' (4 of 5 failed units; see b.errors())"
        )


def test_saved_view_narrow_sql_reuses_bare_view(tmp_path):
    """Narrow SQL projections over a view reuse the bare-view layer (matching plan())."""
    import pyarrow as pa

    with laceleaf.open(tmp_path / "b_view_reuse", create=True) as b:
        b.add_table("items", pa.table({"id": [1, 2], "keep": [True, True]}), key="id")
        b.save_view("kept_items", "SELECT unit_ref, id FROM items WHERE keep")

        @laceleaf.tool(columns={"v": int})
        def emit(row):
            return {"v": row["id"]}

        assert b.run(emit, over="kept_items", into="out").summary.processed == 2

        p_sql = b.plan(emit, over="SELECT unit_ref FROM kept_items", into="out")
        assert (p_sql.to_run, p_sql.reused) == (0, 2)
        s_sql = b.run(emit, over="SELECT unit_ref FROM kept_items", into="out").summary
        assert (s_sql.processed, s_sql.reused) == (0, 2)

        # Base table run and narrowed view WHERE clause also reuse unchanged units.
        s_base = b.run(emit, over="items", into="out").summary
        assert (s_base.processed, s_base.reused) == (0, 2)

        b.save_view("kept_items", "SELECT unit_ref, id FROM items WHERE id = 1")
        p_narrow = b.plan(emit, over="kept_items", into="out")
        assert (p_narrow.to_run, p_narrow.reused) == (0, 1)
        s_narrow = b.run(emit, over="kept_items", into="out").summary
        assert (s_narrow.processed, s_narrow.reused) == (0, 1)


def test_sync_folder_rename_reuses_unchanged_mime_and_reruns_on_mime_change(tmp_path):
    """Align plan and run on file moves: reuse when MIME is unchanged (even across .jpg -> .jpeg), rerun when MIME changes (.txt -> .md)."""
    import shutil

    from PIL import Image

    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "note.txt").write_text("important memo body\n", encoding="utf-8")
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(folder / "photo.jpg", format="JPEG")
    file_calls: list[str] = []

    @laceleaf.tool(columns={"seen": str})
    def seen_mime(f):
        file_calls.append(f.ref)
        return {"seen": str(f.mime), "cite": f.cite()}

    with laceleaf.open(tmp_path / "b_xext", create=True) as b:
        assert b.sync_folder("files", folder).summary.added == 2
        assert b.run(seen_mime, over="files", into="tagged").summary.processed == 2
        assert sorted(b.sql("SELECT seen FROM tagged").fetchall()) == [("image/jpeg",), ("text/plain",)]
        note_ref, note_cite = b.sql("SELECT input_unit_ref, cite FROM tagged WHERE file = 'note.txt'").fetchone()

        # 1. Same-extension move (.txt -> archive/.txt) and cross-extension same-MIME move (.jpg -> archive/.jpeg):
        #    blob suffix changes for .jpg -> .jpeg, MIME is unchanged -> both plan and run reuse all 2 units.
        (folder / "archive").mkdir()
        shutil.move(str(folder / "note.txt"), str(folder / "archive" / "note.txt"))
        shutil.move(str(folder / "photo.jpg"), str(folder / "archive" / "photo.jpeg"))
        s_same = b.sync_folder("files", folder).summary
        assert (s_same.added, s_same.changed, s_same.unchanged, s_same.removed) == (0, 0, 2, 0)

        file_calls.clear()
        p_same = b.plan(seen_mime, over="files", into="tagged")
        assert (p_same.to_run, p_same.reused) == (0, 2)
        s_same_run = b.run(seen_mime, over="files", into="tagged").summary
        assert (s_same_run.processed, s_same_run.reused) == (0, 2)
        assert file_calls == []

        # Narrow SQL projection over the file collection also reuses without rerunning.
        s_sql = b.run(seen_mime, over="SELECT unit_ref FROM files", into="tagged").summary
        assert (s_sql.processed, s_sql.reused) == (0, 2)
        assert file_calls == []

        # 2. Cross-extension different-MIME move (note.txt -> note.md): MIME changes text/plain -> text/markdown.
        #    Both plan and run invalidate only the MIME-changed file (reusing photo.jpeg) and update saved output.
        shutil.move(str(folder / "archive" / "note.txt"), str(folder / "archive" / "note.md"))
        s_diff = b.sync_folder("files", folder).summary
        assert (s_diff.added, s_diff.changed, s_diff.unchanged, s_diff.removed) == (0, 0, 2, 0)
        assert b.sql("SELECT mime FROM files WHERE file = 'archive/note.md'").fetchone() == ("text/markdown",)

        file_calls.clear()
        p_diff = b.plan(seen_mime, over="files", into="tagged")
        assert (p_diff.to_run, p_diff.reused, p_diff.rerun) == (1, 1, {"input changed": 1})

        # Moving it back before a run restores the MIME: nothing to run, and its citation reads under every name.
        assert b.read(note_cite).unit_ref == note_ref
        shutil.move(str(folder / "archive" / "note.md"), str(folder / "note.txt"))
        b.sync_folder("files", folder)
        assert b.plan(seen_mime, over="files", into="tagged").to_run == 0
        assert b.read(note_cite).unit_ref == note_ref
        shutil.move(str(folder / "note.txt"), str(folder / "archive" / "note.md"))
        b.sync_folder("files", folder)
        s_diff_run = b.run(seen_mime, over="files", into="tagged").summary
        assert (s_diff_run.processed, s_diff_run.reused, s_diff_run.rerun) == (1, 1, {"input changed": 1})
        assert len(file_calls) == 1
        assert sorted(b.sql("SELECT seen FROM tagged").fetchall()) == [("image/jpeg",), ("text/markdown",)]

        # Next plan and run reuse both units cleanly.
        file_calls.clear()
        p_after = b.plan(seen_mime, over="files", into="tagged")
        assert (p_after.to_run, p_after.reused) == (0, 2)
        s_after = b.run(seen_mime, over="files", into="tagged").summary
        assert (s_after.processed, s_after.reused) == (0, 2)
        assert file_calls == []

        # Regular keyed tables with `blob` or `mime` columns still hash them (not treated as file collections).
        b.add_table("meta_rows", [{"id": 1, "blob": "a.txt", "mime": "text/plain"}], key="id")
        b.save_view("meta_v", "SELECT unit_ref, id, blob, mime FROM meta_rows")

        @laceleaf.tool(columns={"seen": str})
        def read_meta(row):
            return {"seen": f"{row['blob']}|{row['mime']}"}

        assert b.run(read_meta, over="meta_v", into="meta_out").summary.processed == 1
        b.save_view("meta_v", "SELECT unit_ref, id, 'a.md' AS blob, 'text/markdown' AS mime FROM meta_rows")
        p_meta = b.plan(read_meta, over="meta_v", into="meta_out")
        assert (p_meta.to_run, p_meta.reused, p_meta.rerun) == (1, 0, {"input changed": 1})
        s_meta = b.run(read_meta, over="meta_v", into="meta_out").summary
        assert (s_meta.processed, s_meta.reused, s_meta.rerun) == (1, 0, {"input changed": 1})
        assert b.sql("SELECT seen FROM meta_out").fetchall() == [("a.md|text/markdown",)]




