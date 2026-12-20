"""Saved selection-tool runs, with and without group_by=, run one call per group and rerun only changed groups."""
import pyarrow as pa

import laceleaf

PEOPLE = {"id": [1, 2, 3, 4], "name": ["Ann", "Bo", "Cy", "Di"], "state": ["NY", "TX", "NY", "TX"]}


def _people(b, data=PEOPLE):
    b.add_table("people", pa.table(data), key="id", mode="replace")


def _counter(calls):
    @laceleaf.tool(name="count_names", columns={"n": int, "names": str}, input="selection")
    def count_names(sel):
        names = [r["name"] for r in sel.rows]
        calls.append((dict(sel.keys), names))
        return {"n": len(sel), "names": ",".join(names)}

    return count_names


def test_an_ungrouped_selection_tool_is_called_once_with_every_member(b):
    _people(b)
    calls = []
    s = b.run(_counter(calls), over="people", into="everyone").summary
    assert (s.processed, s.failed) == (1, 0)
    assert calls == [({}, ["Ann", "Bo", "Cy", "Di"])]
    assert b.sql("SELECT n, names FROM everyone").fetchall() == [(4, "Ann,Bo,Cy,Di")]
    assert b.run(_counter(calls), over="people", into="everyone").summary.reused == 1 and len(calls) == 1


def test_a_grouped_run_calls_once_per_group_with_its_keys_and_members_in_order(b):
    _people(b)
    calls = []
    s = b.run(_counter(calls), over="people", into="by_state", group_by=["state"]).summary
    assert (s.processed, s.failed) == (2, 0)
    assert sorted(calls, key=str) == [({"state": "NY"}, ["Ann", "Cy"]), ({"state": "TX"}, ["Bo", "Di"])]
    assert b.sql("SELECT state, n, names FROM by_state ORDER BY state").fetchall() == [
        ("NY", 2, "Ann,Cy"), ("TX", 2, "Bo,Di")]
    # the selection's own order is the members' order
    calls.clear()
    b.run(_counter(calls), over="SELECT * FROM people ORDER BY id DESC", into="by_state_desc", group_by=["state"])
    assert sorted(calls, key=str) == [({"state": "NY"}, ["Cy", "Ann"]), ({"state": "TX"}, ["Di", "Bo"])]


def test_a_group_whose_membership_changes_reruns_alone(b):
    _people(b)
    calls = []
    b.run(_counter(calls), over="people", into="by_state", group_by=["state"])
    calls.clear()
    _people(b, {k: [*v, x] for (k, v), x in zip(PEOPLE.items(), [5, "Ed", "NY"], strict=True)})
    p = b.plan(_counter(calls), over="people", into="by_state", group_by=["state"])
    assert (p.to_run, p.reused, p.rerun) == (1, 1, {"group membership changed": 1})
    s = b.run(_counter(calls), over="people", into="by_state", group_by=["state"]).summary
    assert (s.processed, s.reused, s.rerun) == (1, 1, {"group membership changed": 1})
    assert calls == [({"state": "NY"}, ["Ann", "Cy", "Ed"])]
    assert b.sql("SELECT state, n FROM by_state ORDER BY state").fetchall() == [("NY", 3), ("TX", 2)]


def test_a_group_that_loses_every_member_is_removed(b):
    _people(b)
    calls = []
    b.run(_counter(calls), over="people", into="by_state", group_by=["state"])
    calls.clear()
    _people(b, {"id": [1, 3], "name": ["Ann", "Cy"], "state": ["NY", "NY"]})
    assert b.plan(_counter(calls), over="people", into="by_state", group_by=["state"]).to_remove == 1
    s = b.run(_counter(calls), over="people", into="by_state", group_by=["state"]).summary
    assert (s.processed, s.reused, s.removed) == (0, 1, 1) and calls == []
    assert b.sql("SELECT state, n FROM by_state").fetchall() == [("NY", 2)]
    assert b.plan(_counter(calls), over="people", into="by_state", group_by=["state"]).to_remove == 0


def test_an_emptied_source_removes_every_group_and_a_refill_shows_only_new_groups(b):
    _people(b)
    calls = []
    run = lambda: b.run(_counter(calls), over="people", into="by_state", group_by=["state"]).summary  # noqa: E731
    run()
    _people(b, {"id": pa.array([], pa.int64()), "name": pa.array([], pa.string()), "state": pa.array([], pa.string())})
    calls.clear()
    s = run()
    assert (s.processed, s.removed) == (0, 2) and calls == []
    assert b.sql("SELECT state FROM by_state").fetchall() == []
    assert b.plan(_counter(calls), over="people", into="by_state", group_by=["state"]).to_remove == 0
    _people(b, {"id": [9], "name": ["Flo"], "state": ["CA"]})
    assert b.sql("SELECT state FROM by_state").fetchall() == []
    calls.clear()
    assert run().processed == 1 and calls == [({"state": "CA"}, ["Flo"])]
    assert b.sql("SELECT state FROM by_state").fetchall() == [("CA",)]


def test_a_selection_tool_may_cite_a_member_row(b):
    _people(b)

    @laceleaf.tool(columns={"first": str}, input="selection")
    def first_name(sel):
        row = sel.rows[0]
        return {"first": row["name"], "cite": [row.cite(str(row["name"]), field="name")]}

    s = b.run(first_name, over="people", into="firsts", group_by=["state"]).summary
    assert (s.processed, s.failed) == (2, 0)
    quotes = sorted(b.read(c).quote for c, in b.sql("SELECT cite FROM firsts_evidence").fetchall())
    assert quotes == ["Ann", "Bo"]


def test_a_derived_write_that_invents_a_group_ref_is_rejected(b):
    from laceleaf.core.engine import pin_inputs

    _people(b)
    with b.core.catalog.read() as rev:
        pin = pin_inputs(rev, sources=["people"])
    row = {"input_unit_ref": "_group:gabc123abc123.def456def456", "n": 1}
    plain = b.core.publish_derived("plain", [row], pin=pin, extra_schema={"n": "BIGINT"})
    assert (plain.published, plain.stale) == (0, 1)
    unvalidated = b.core.publish_derived("grouped", [row], pin=pin, extra_schema={"n": "BIGINT"},
                                         meta_extra={"selection": True, "group_by": []})
    assert (unvalidated.published, unvalidated.stale) == (0, 1)


def test_vanished_failed_group_drops_from_diagnostics_while_surviving_failure_stays(b):
    import json

    b.add_table(
        "people",
        [
            {"id": 1, "region": "NY"},
            {"id": 2, "region": "TX"},
            {"id": 3, "region": "WA"},
        ],
        key="id",
    )

    @laceleaf.tool(input="selection", columns={"n": int})
    def count(group):
        if group.keys["region"] in ("TX", "WA"):
            raise ValueError(f"boom {group.keys['region']}")
        return {"n": len(group)}

    s1 = b["people"].per("region").run(count, into="counts").summary
    assert (s1.processed, s1.failed) == (3, 2)
    err_regions = sorted(
        json.loads(raw)["region"]
        for (raw,) in b.errors().filter("layer = 'counts'").project("group_keys").fetchall()
    )
    assert err_regions == ["TX", "WA"]

    # TX vanishes while NY (done) and WA (failed) stay.
    b.add_table("people", [{"id": 1, "region": "NY"}, {"id": 3, "region": "WA"}], key="id", mode="replace")
    assert b["people"].per("region").plan(count, into="counts").to_remove == 1
    s2 = b["people"].per("region").run(count, into="counts").summary
    assert (s2.reused, s2.failed, s2.removed) == (1, 1, 1)
    assert [
        json.loads(raw)["region"]
        for (raw,) in b.errors().filter("layer = 'counts'").project("group_keys").fetchall()
    ] == ["WA"]
    assert sorted(
        (state, json.loads(raw)["region"])
        for state, raw in b.status().filter("layer = 'counts'").project("state, group_keys").fetchall()
    ) == [("done", "NY"), ("failed", "WA")]

    # Second refresh with NY alone retires WA; third refresh is idempotent (to_remove=0, no new status part).
    b.add_table("people", [{"id": 1, "region": "NY"}], key="id", mode="replace")
    assert b["people"].per("region").plan(count, into="counts").to_remove == 1
    s3 = b["people"].per("region").run(count, into="counts").summary
    assert (s3.processed, s3.reused, s3.failed, s3.removed) == (0, 1, 0, 1)
    assert b.errors().filter("layer = 'counts'").fetchall() == []
    assert [
        json.loads(raw)["region"]
        for (raw,) in b.status().filter("layer = 'counts'").project("group_keys").fetchall()
    ] == ["NY"]

    with b.core._read_rev() as rev:
        status_parts = len(rev.relations["_status__counts"].parts)
        layer_parts = len(rev.relations["counts"].parts)
    assert b["people"].per("region").plan(count, into="counts").to_remove == 0
    s4 = b["people"].per("region").run(count, into="counts").summary
    assert (s4.processed, s4.reused, s4.failed, s4.removed) == (0, 1, 0, 0)
    with b.core._read_rev() as rev:
        assert len(rev.relations["_status__counts"].parts) == status_parts
        assert len(rev.relations["counts"].parts) == layer_parts


def test_vanished_waiting_group_drops_from_status_and_second_refresh_is_idempotent(b):
    import json

    b.add_table("items", [{"id": 1, "region": "NY"}, {"id": 2, "region": "NV"}], key="id")

    @laceleaf.tool(columns={"v": int})
    def prep(row):
        return {"v": 1}

    @laceleaf.tool(input="selection", columns={"n": int})
    def count(group):
        return {"n": len(group)}

    b["items"].filter("id = 1").run(prep, into="prepared")
    s1 = b["items"].per("region").run(count, using=["prepared"], into="counts").summary
    assert (s1.processed, s1.waiting) == (1, 1)
    assert sorted(
        (state, json.loads(raw)["region"])
        for state, raw in b.status().filter("layer = 'counts'").project("state, group_keys").fetchall()
    ) == [("done", "NY"), ("waiting", "NV")]

    # NV vanishes before prepared ever covers it.
    b.add_table("items", [{"id": 1, "region": "NY"}], key="id", mode="replace")
    assert b["items"].per("region").plan(count, using=["prepared"], into="counts").to_remove == 1
    s2 = b["items"].per("region").run(count, using=["prepared"], into="counts").summary
    assert (s2.processed, s2.reused, s2.waiting, s2.removed) == (0, 1, 0, 1)
    assert [
        (state, json.loads(raw)["region"])
        for state, raw in b.status().filter("layer = 'counts'").project("state, group_keys").fetchall()
    ] == [("done", "NY")]

    with b.core._read_rev() as rev:
        status_parts = len(rev.relations["_status__counts"].parts)
        layer_parts = len(rev.relations["counts"].parts)
    assert b["items"].per("region").plan(count, using=["prepared"], into="counts").to_remove == 0
    s3 = b["items"].per("region").run(count, using=["prepared"], into="counts").summary
    assert (s3.processed, s3.reused, s3.waiting, s3.removed) == (0, 1, 0, 0)
    with b.core._read_rev() as rev:
        assert len(rev.relations["_status__counts"].parts) == status_parts
        assert len(rev.relations["counts"].parts) == layer_parts


def test_vanished_group_after_failed_membership_revision_tombstones_older_live_output(b):
    b.add_table("people", [{"id": 1, "region": "NY"}, {"id": 2, "region": "TX"}], key="id")

    @laceleaf.tool(input="selection", columns={"n": int})
    def count(group):
        if len(group) > 1:
            raise ValueError("too many members")
        return {"n": len(group)}

    # 1. Both NY and TX succeed with 1 member each.
    s1 = b["people"].per("region").run(count, into="counts").summary
    assert (s1.processed, s1.failed) == (2, 0)
    assert sorted(b.sql("SELECT region, n FROM counts").fetchall()) == [("NY", 1), ("TX", 1)]

    # 2. Add a second TX member: new TX membership revision fails (live=NULL) while older TX output stays live.
    b.add_table(
        "people",
        [{"id": 1, "region": "NY"}, {"id": 2, "region": "TX"}, {"id": 3, "region": "TX"}],
        key="id",
        mode="replace",
    )
    s2 = b["people"].per("region").run(count, into="counts").summary
    assert (s2.reused, s2.failed) == (1, 1)
    assert sorted(b.sql("SELECT region, n FROM counts").fetchall()) == [("NY", 1), ("TX", 1)]

    # 3. Remove both TX members and refresh: TX is tombstoned out of counts and dropped from diagnostics.
    b.add_table("people", [{"id": 1, "region": "NY"}], key="id", mode="replace")
    assert b["people"].per("region").plan(count, into="counts").to_remove == 1
    s3 = b["people"].per("region").run(count, into="counts").summary
    assert (s3.processed, s3.reused, s3.failed, s3.removed) == (0, 1, 0, 1)
    assert b.sql("SELECT region, n FROM counts").fetchall() == [("NY", 1)]
    assert b.errors().filter("layer = 'counts'").fetchall() == []
    assert [r[1] for r in b.status().filter("layer = 'counts'").project("unit_ref, state").fetchall()] == ["done"]

    # Repeat refresh adds no status or output parts.
    with b.core._read_rev() as rev:
        status_parts = len(rev.relations["_status__counts"].parts)
        layer_parts = len(rev.relations["counts"].parts)
    assert b["people"].per("region").plan(count, into="counts").to_remove == 0
    s4 = b["people"].per("region").run(count, into="counts").summary
    assert (s4.processed, s4.reused, s4.failed, s4.removed) == (0, 1, 0, 0)
    with b.core._read_rev() as rev:
        assert len(rev.relations["_status__counts"].parts) == status_parts
        assert len(rev.relations["counts"].parts) == layer_parts


def test_changed_replaced_and_added_group_members_show_out_of_date_before_refresh(b):
    b.add_table(
        "pages",
        [
            {"id": "p1", "doc": "a", "text": "a1"},
            {"id": "p2", "doc": "a", "text": "a2"},
            {"id": "p3", "doc": "b", "text": "b1"},
            {"id": "p4", "doc": "c", "text": "c1"},
        ],
        key="id",
    )

    @laceleaf.tool(input="selection", columns={"joined": str})
    def join_doc(sel):
        return {"joined": "|".join(r["text"] for r in sel.rows)}

    b.run(join_doc, over="pages", into="by_doc", group_by="doc")
    assert dict(b.sql("SELECT doc, state FROM by_doc_status").fetchall()) == {
        "a": "done",
        "b": "done",
        "c": "done",
    }

    # Edit one member of 'a' and the sole member of 'b': both stay visible and show out_of_date before refresh.
    b.add_table(
        "pages",
        [
            {"id": "p1", "doc": "a", "text": "a1 edited"},
            {"id": "p2", "doc": "a", "text": "a2"},
            {"id": "p3", "doc": "b", "text": "b1 edited"},
            {"id": "p4", "doc": "c", "text": "c1"},
        ],
        key="id",
        mode="replace",
    )
    assert sorted(d for d, in b.sql("SELECT doc FROM by_doc").fetchall()) == ["a", "b", "c"]
    assert dict(b.sql("SELECT doc, state FROM by_doc_status").fetchall()) == {
        "a": "out_of_date",
        "b": "out_of_date",
        "c": "done",
    }
    p = b.plan(join_doc, over="pages", into="by_doc", group_by="doc")
    assert (p.to_run, p.reused, p.rerun) == (2, 1, {"group membership changed": 2})

    s2 = b.run(join_doc, over="pages", into="by_doc", group_by="doc").summary
    assert (s2.processed, s2.reused) == (2, 1)
    assert dict(b.sql("SELECT doc, state FROM by_doc_status").fetchall()) == {
        "a": "done",
        "b": "done",
        "c": "done",
    }

    # Replace sole member of 'b' (p3 -> p9) and add p5 to 'c': both show out_of_date while 'a' stays done.
    b.add_table(
        "pages",
        [
            {"id": "p1", "doc": "a", "text": "a1 edited"},
            {"id": "p2", "doc": "a", "text": "a2"},
            {"id": "p9", "doc": "b", "text": "b9"},
            {"id": "p4", "doc": "c", "text": "c1"},
            {"id": "p5", "doc": "c", "text": "c2"},
        ],
        key="id",
        mode="replace",
    )
    assert dict(b.sql("SELECT doc, state FROM by_doc_status").fetchall()) == {
        "a": "done",
        "b": "out_of_date",
        "c": "out_of_date",
    }
    assert sorted(
        (r[1], r[2])
        for r in b.status().filter("layer = 'by_doc'").project("unit_ref, state, group_keys").fetchall()
    ) == [
        ("done", '{"doc":"a"}'),
        ("out_of_date", '{"doc":"b"}'),
        ("out_of_date", '{"doc":"c"}'),
    ]

    # Removing all members of 'c' marks 'c' out_of_date before refresh and drops it from by_doc_status after refresh.
    b.add_table(
        "pages",
        [
            {"id": "p1", "doc": "a", "text": "a1 edited"},
            {"id": "p2", "doc": "a", "text": "a2"},
            {"id": "p9", "doc": "b", "text": "b9"},
        ],
        key="id",
        mode="replace",
    )
    assert dict(b.sql("SELECT doc, state FROM by_doc_status").fetchall()) == {
        "a": "done",
        "b": "out_of_date",
        "c": "out_of_date",
    }
    s3 = b.run(join_doc, over="pages", into="by_doc", group_by="doc").summary
    assert (s3.processed, s3.reused, s3.removed) == (1, 1, 1)
    assert dict(b.sql("SELECT doc, state FROM by_doc_status").fetchall()) == {
        "a": "done",
        "b": "done",
    }
    assert b.plan(join_doc, over="pages", into="by_doc", group_by="doc").to_remove == 0


def test_group_out_of_date_with_state_collision_reopen_and_pdf_splitter(tmp_path):
    from tests.conftest import make_pdf

    @laceleaf.tool(input="selection", columns={"n": int})
    def count_members(sel):
        return {"n": len(sel)}

    bdir = tmp_path / "b1"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("items", [{"id": 1, "state": "ME", "v": 1}, {"id": 2, "state": "NY", "v": 1}], key="id")
        b.run(count_members, over="items", into="counts", group_by="state")
    with laceleaf.open(bdir) as b:
        b.add_table("items", [{"id": 1, "state": "ME", "v": 1}, {"id": 2, "state": "NY", "v": 2}], key="id", mode="replace")
        assert b.sql("SELECT state_1, state FROM counts_status ORDER BY state_1").fetchall() == [
            ("ME", "done"),
            ("NY", "out_of_date"),
        ]
        assert sorted(b.status().filter("layer = 'counts'").project("state, group_keys").fetchall()) == [
            ("done", '{"state":"ME"}'),
            ("out_of_date", '{"state":"NY"}'),
        ]
        b.drop("counts")
        b.drop("items")

    make_pdf(tmp_path / "a.pdf", ["a1", "a2"])
    make_pdf(tmp_path / "b.pdf", ["b1"])
    with laceleaf.open(tmp_path / "b2", create=True) as b:
        b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
        b.format_views()
        b.run(count_members, over=b.pages("pdfs"), into="by_file", group_by="file")
        make_pdf(tmp_path / "b.pdf", ["b1 edited", "b2"])
        b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
        assert b.sql("SELECT file, state FROM by_file_status ORDER BY file").fetchall() == [
            ("a.pdf", "done"),
            ("b.pdf", "out_of_date"),
        ]
        b.drop("by_file")

    bdir3 = tmp_path / "b3"
    with laceleaf.open(bdir3, create=True) as b:
        b.add_table("items", [{"id": i, "doc": "a"} for i in range(1, 10)], key="id")

        @laceleaf.tool(input="selection", columns={"first": int})
        def first_id(sel):
            return {"first": sel.rows[0]["id"]}

        b.run(first_id, over="SELECT * FROM items ORDER BY id DESC", into="desc_sql", group_by="doc")
        b.run(first_id, over=b.sql("SELECT * FROM items ORDER BY id DESC"), into="desc_rel", group_by="doc")
        assert b.sql("SELECT doc, state FROM desc_sql_status").fetchall() == [("a", "done")]
        assert b.sql("SELECT doc, state FROM desc_rel_status").fetchall() == [("a", "done")]
        assert b.sql("SELECT first FROM desc_sql").fetchall() == [(9,)]
    with laceleaf.open(bdir3) as b:
        assert b.sql("SELECT doc, state FROM desc_sql_status").fetchall() == [("a", "done")]
        assert b.sql("SELECT doc, state FROM desc_rel_status").fetchall() == [("a", "done")]


def test_switching_selection_from_catalog_sql_to_arrow_clears_group_current_sql(b):
    b.add_table(
        "people",
        [{"id": i, "region": "NY", "v": i} for i in range(1, 5)],
        key="id",
    )

    @laceleaf.tool(input="selection", columns={"n": int})
    def count(group):
        return {"n": len(group)}

    # 1. Save counts over all four NY rows (catalog SQL), then switch to a 1-row Arrow subset.
    b.run(count, over="people", into="counts", group_by="region")
    with b.core._read_rev() as rev:
        assert isinstance(rev.relations["counts"].meta.get("group_current_sql"), str)

    subset = b.sql("SELECT * FROM people WHERE id < 2 ORDER BY id").to_arrow_table()
    s_arrow = b.run(count, over=subset, into="counts", group_by="region").summary
    assert (s_arrow.processed, s_arrow.reused) == (1, 0)
    assert b.sql("SELECT region, state FROM counts_status").fetchall() == [("NY", "done")]
    with b.core._read_rev() as rev:
        assert rev.relations["counts"].meta.get("group_current_sql") is None

    # 2. Warm reuse where only replayability changes (1-row catalog SQL -> identical 1-row Arrow table).
    b.run(count, over="SELECT * FROM people WHERE id < 2 ORDER BY id", into="warm_counts", group_by="region")
    with b.core._read_rev() as rev:
        assert isinstance(rev.relations["warm_counts"].meta.get("group_current_sql"), str)

    s_warm = b.run(count, over=subset, into="warm_counts", group_by="region").summary
    assert (s_warm.processed, s_warm.reused) == (0, 1)
    with b.core._read_rev() as rev:
        assert rev.relations["warm_counts"].meta.get("group_current_sql") is None
    assert b.sql("SELECT region, state FROM warm_counts_status").fetchall() == [("NY", "done")]

    # Editing people keeps the Arrow run's recorded status until a catalog-backed selection runs again.
    b.add_table("people", [{"id": 1, "region": "NY", "v": 99}], key="id", mode="append")
    assert b.sql("SELECT region, state FROM warm_counts_status").fetchall() == [("NY", "done")]

    # Switching back to catalog SQL restores live pre-refresh staleness tracking.
    b.run(count, over="SELECT * FROM people WHERE id < 2 ORDER BY id", into="warm_counts", group_by="region")
    assert b.sql("SELECT region, state FROM warm_counts_status").fetchall() == [("NY", "done")]
    b.add_table("people", [{"id": 1, "region": "NY", "v": 100}], key="id", mode="append")
    assert b.sql("SELECT region, state FROM warm_counts_status").fetchall() == [("NY", "out_of_date")]


def test_lazy_arrow_dates_live_per_handle_and_repeated_group_retry_failures(b):
    import pyarrow as pa

    # 1. Out-of-range Arrow date32 ingests losslessly, is upsert-idempotent, and fails only groups reading it.
    tbl = pa.table({"id": [1, 2], "grp": ["a", "b"], "day": pa.array([3_000_000, 0], pa.int32()).cast(pa.date32())})
    s_first = b.add_table("raw", tbl, key="id").summary
    assert (s_first.added, s_first.changed, s_first.unchanged) == (2, 0, 0)
    s_same = b.add_table("raw", tbl, key="id").summary
    assert (s_same.added, s_same.changed, s_same.unchanged) == (0, 0, 2)

    @laceleaf.tool(input="selection", columns={"n": int})
    def count_only(sel):
        return {"n": len(sel)}

    @laceleaf.tool(input="selection", columns={"n": int})
    def read_members(sel):
        return {"n": len(list(sel))}

    assert b["raw"].per("grp").run(count_only, into="cnt_only").summary.failed == 0
    assert dict(b.sql("SELECT grp, n FROM cnt_only").fetchall()) == {"a": 1, "b": 1}
    assert b["raw"].per("grp").run(read_members, into="cnt_read").summary.failed == 1
    assert b.sql("SELECT grp, n FROM cnt_read").fetchall() == [("b", 1)]

    # 2. Live Groups handle evaluates membership at call time without disturbing the pinned Relation handle.
    b.add_table(
        "inv",
        [{"id": 1, "v": "Acme", "paid": False}, {"id": 2, "v": "Beta", "paid": False}],
        key="id",
    )
    pinned = b["inv"].filter("paid = false")
    grouped = pinned.per("v")
    assert grouped.run(count_only, into="unpaid").summary.processed == 2
    b.add_table("inv", [{"id": 1, "v": "Acme", "paid": True}], key="id")
    assert len(pinned.fetchall()) == 2  # held Relation stays pinned to its original revision
    assert grouped.plan(count_only, into="unpaid").to_run == 0
    assert grouped.run(count_only, into="unpaid").summary.reused == 1

    # 3. Repeated failed retries across consecutive membership bumps keep prior live group output out_of_date.
    fail_keys: set[str] = set()

    @laceleaf.tool(input="selection", columns={"n": int})
    def maybe_boom(sel):
        if sel.group_key in fail_keys:
            raise RuntimeError("boom")
        return {"n": len(sel)}

    b["inv"].per("v").run(maybe_boom, into="retry_grp")
    fail_keys.add("Acme")
    b.add_table("inv", [{"id": 3, "v": "Acme", "paid": False}], key="id")
    assert b["inv"].per("v").run(maybe_boom, into="retry_grp").summary.failed == 1
    assert b.sql("SELECT state, last_attempt FROM retry_grp_status WHERE v = 'Acme'").fetchone() == ("out_of_date", "failed")
    b.add_table("inv", [{"id": 4, "v": "Acme", "paid": False}], key="id")
    assert b["inv"].per("v").run(maybe_boom, into="retry_grp").summary.failed == 1
    assert b.sql("SELECT state, last_attempt FROM retry_grp_status WHERE v = 'Acme'").fetchone() == ("out_of_date", "failed")
    assert b.sql("SELECT n FROM retry_grp WHERE v = 'Acme'").fetchone() == (1,)
    fail_keys.clear()
    s_rec = b["inv"].per("v").run(maybe_boom, into="retry_grp").summary
    assert (s_rec.processed, s_rec.reused) == (1, 1)
    assert b.sql("SELECT n FROM retry_grp WHERE v = 'Acme'").fetchone() == (3,)
    assert b.sql("SELECT state, last_attempt FROM retry_grp_status WHERE v = 'Acme'").fetchone() == ("done", "done")


def test_out_of_range_arrow_date_as_primary_key_preserves_unit_refs_on_repeat_and_reopen(tmp_path):
    import datetime as dt

    import pyarrow as pa

    rows_d32 = pa.table({"day": pa.array([0, 3_000_000], type=pa.date32()), "n": [1, 2]})
    rows_d64 = pa.table({"day": pa.array([0, 3_000_000 * 86_400_000], type=pa.date64()), "n": [1, 2]})

    # Both date32 and date64 preserve exact refs on repeat, when switching representations, and after reopen.
    for label, initial, alternate in (("d32", rows_d32, rows_d64), ("d64", rows_d64, rows_d32)):
        bucket_path = tmp_path / f"b_{label}"
        with laceleaf.open(bucket_path, create=True) as b:
            s1 = b.add_table("events", initial, key="day").summary
            assert (s1.added, s1.changed, s1.unchanged) == (2, 0, 0)
            refs_first = b.sql("SELECT unit_ref, n FROM events ORDER BY n").fetchall()
            assert refs_first == [("events:1.0", 1), ("events:2.0", 2)]

            s2 = b.add_table("events", initial, key="day").summary
            assert (s2.added, s2.changed, s2.unchanged) == (0, 0, 2)
            assert b.sql("SELECT unit_ref, n FROM events ORDER BY n").fetchall() == refs_first

            s_switch = b.add_table("events", alternate, key="day").summary
            assert (s_switch.added, s_switch.changed, s_switch.unchanged) == (0, 0, 2)
            assert b.sql("SELECT unit_ref, n FROM events ORDER BY n").fetchall() == refs_first

        with laceleaf.open(bucket_path) as reopened:
            s3 = reopened.add_table("events", initial, key="day").summary
            assert (s3.added, s3.changed, s3.unchanged) == (0, 0, 2)
            assert reopened.sql("SELECT unit_ref, n FROM events ORDER BY n").fetchall() == refs_first

            s3_alt = reopened.add_table("events", alternate, key="day").summary
            assert (s3_alt.added, s3_alt.changed, s3_alt.unchanged) == (0, 0, 2)
            assert reopened.sql("SELECT unit_ref, n FROM events ORDER BY n").fetchall() == refs_first

            # Updating the representable 1970 key via a plain Python datetime.date matches the existing key in place.
            s4 = reopened.add_table("events", [{"day": dt.date(1970, 1, 1), "n": 10}], key="day").summary
            assert (s4.added, s4.changed, s4.unchanged) == (0, 1, 0)
            assert reopened.sql("SELECT unit_ref, n FROM events ORDER BY n").fetchall() == [
                ("events:2.0", 2),
                ("events:1.1", 10),
            ]


def test_run_ref_filter_uses_one_shared_table_across_cursors():
    from types import SimpleNamespace

    import duckdb

    from laceleaf.pipeline.run import _run_ref_sql

    with duckdb.connect() as con:
        con.execute("CREATE SCHEMA _laceleaf")
        spec = SimpleNamespace(con=con, ref_key_tables=[])
        refs = ["one's", "二", *map(str, range(10000))]
        query = _run_ref_sql(spec, refs)
        assert len(query) < 100
        with con.cursor() as sibling:
            assert set(sibling.sql(query).fetchall()) == {(ref,) for ref in refs}
        assert _run_ref_sql(spec, ["new"]) == query
        assert con.sql(query).fetchall() == [("new",)]
        assert len(spec.ref_key_tables) == 1
