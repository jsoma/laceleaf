"""Saved serial per-unit runs read `using=` upstream results and `reference=` tables through the unit."""
import pyarrow as pa

import laceleaf


def test_a_keyed_reference_row_is_read_and_its_citation_is_accepted(b):
    b.add_table("docs", pa.table({"id": [1, 2], "vendor_id": ["v1", "v2"]}), key="id")
    b.add_table("vendors", pa.table({"vid": ["v1", "v2", "v3"], "name": ["Acme", "Bolt", "Crux"]}), key="vid")

    @laceleaf.tool(columns={"name": str, "src": laceleaf.Citation})
    def lookup(row):
        (vendor,) = row.reference_rows("vendors")
        assert row.reference_row("vendors", vendor.ref)["name"] == vendor["name"]
        assert [n for n, in row.reference["vendors"].project("name").fetchall()] == [vendor["name"]]
        return {"name": vendor["name"], "src": vendor.cite(field="name")}

    s = b.run(lookup, over="docs", into="named", reference={"vendors": ("vendor_id", "vid")}).summary
    assert (s.processed, s.failed) == (2, 0)
    assert sorted(b.sql("SELECT name FROM named").fetchall()) == [("Acme",), ("Bolt",)]
    quotes = sorted(b.read(c).quote for c, in b.sql("SELECT cite FROM named_evidence").fetchall())
    assert quotes == ["Acme", "Bolt"]


def test_a_unit_whose_using_result_is_missing_waits_and_the_tool_is_not_called(b):
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["cat", "dog"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def tag(row):
        return {"word": row["txt"]}

    seen = []

    @laceleaf.tool(columns={"n": int})
    def count(row):
        seen.append(row["id"])
        return {"n": len(row.using["tags"])}

    b.run(tag, over="SELECT * FROM items WHERE id = 1", into="tags")
    s = b.run(count, over="items", into="counts", using=["tags"]).summary
    assert (s.processed, s.waiting) == (1, 1) and seen == [1]
    assert any("waiting" in n for n in s.notices)
    assert b.sql("SELECT n FROM counts").fetchall() == [(1,)]


def test_a_changed_side_input_reruns_only_the_units_it_affects(b):
    b.add_table("docs", pa.table({"id": [1, 2, 3], "vendor_id": ["v1", "v2", "v2"]}), key="id")
    b.add_table("vendors", pa.table({"vid": ["v1", "v2"], "name": ["Acme", "Bolt"]}), key="vid")
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["cat", "dog"]}), key="id")
    seen = []

    @laceleaf.tool(columns={"name": str})
    def lookup(row):
        seen.append(row["id"])
        return {"name": ",".join(r["name"] for r in row.reference_rows("vendors"))}

    keyed = {"vendors": ("vendor_id", "vid")}
    assert b.run(lookup, over="docs", into="named", reference=keyed).summary.processed == 3
    seen.clear()
    assert b.run(lookup, over="docs", into="named", reference=keyed).summary.reused == 3
    assert seen == []
    b.add_table("vendors", pa.table({"vid": ["v1"], "name": ["Acme2"]}), key="vid", mode="append")
    s = b.run(lookup, over="docs", into="named", reference=keyed).summary
    assert (s.processed, s.reused, s.rerun) == (1, 2, {"reference changed": 1}) and seen == [1]
    assert b.plan(lookup, over="docs", into="named", reference=keyed).to_run == 0

    @laceleaf.tool(columns={"word": str})
    def tag(row, upper=None):
        return {"word": row["txt"].upper() if row["id"] == upper else row["txt"]}

    @laceleaf.tool(columns={"echo": str})
    def echo(row):
        seen.append(row["id"])
        return {"echo": row.using["tags"][0]["word"]}

    b.run(tag, over="items", into="tags")
    seen.clear()
    assert b.run(echo, over="items", into="echoed", using=["tags"]).summary.processed == 2
    b.run(tag(upper=1), over="items", into="tags")   # only id 1's upstream result changes
    seen.clear()
    s = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s.processed, s.reused, s.rerun) == (1, 1, {"using= input changed": 1}) and seen == [1]
    assert sorted(b.sql("SELECT echo FROM echoed").fetchall()) == [("CAT",), ("dog",)]


def test_a_files_run_keys_its_reference_on_a_files_column_the_unit_has_no_attribute_for(b, tmp_path):
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text(f"body of {name}")
    b.add_files("files", [tmp_path / "a.txt", tmp_path / "b.txt"])
    sha = dict(b.sql("SELECT file, sha256 FROM files").fetchall())
    b.add_table("notes", pa.table({"id": ["N1"], "doc_sha": [sha["a.txt"]], "note": ["known"]}), key="id")

    @laceleaf.tool(columns={"note": str})
    def read_note(file):
        rows = file.reference_rows("notes")
        assert len(file.reference["notes"].fetchall()) == len(rows)
        return {"note": rows[0]["note"] if rows else "none"}

    b.run(read_note, over="files", into="noted", reference={"notes": ("sha256", "doc_sha")})
    assert dict(b.sql("SELECT file, note FROM noted").fetchall()) == {"a.txt": "known", "b.txt": "none"}


def test_a_layer_used_and_referenced_whole_gives_the_unit_its_own_results_and_every_row(b):
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["cat", "dog"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def tag(row):
        return {"word": row["txt"]}

    @laceleaf.tool(columns={"mine": str, "n": int})
    def both(row):
        return {"mine": row.using["tags"][0]["word"], "n": len(row.reference_rows("tags"))}

    b.run(tag, over="items", into="tags")
    b.run(both, over="items", into="paired", using=["tags"], reference=["tags"])
    assert sorted(b.sql("SELECT mine, n FROM paired").fetchall()) == [("cat", 2), ("dog", 2)]


def test_a_tool_parameter_named_for_a_reference_receives_its_rows_in_key_order(b):
    b.add_table("items", pa.table({"id": [1]}), key="id")
    b.add_table("vendors", pa.table({"vid": ["v2", "v1"], "name": ["Bolt", "Acme"]}), key="vid")

    @laceleaf.tool(columns={"names": str})
    def names(row, vendors):
        return {"names": ",".join(v["name"] for v in vendors)}

    b.run(names, over="items", into="named", reference=["vendors"])
    assert b.sql("SELECT names FROM named").fetchall() == [("Acme,Bolt",)]


def test_a_layer_used_and_keyed_as_a_reference_gives_both_its_own_result_and_the_matched_row(b):
    # Each item's reference key points at the other item: the tool gets (mine, theirs) = (1, 2) and (2, 1).
    b.add_table("items", [{"id": 1, "other": 2}, {"id": 2, "other": 1}], key="id")

    @laceleaf.tool(columns={"value": int})
    def tag(row):
        return {"value": row["id"]}

    @laceleaf.tool(columns={"mine": int, "theirs": int})
    def compare(row):
        return {"mine": row.using["tags"][0]["value"], "theirs": row.reference_rows("tags")[0]["value"]}

    b.run(tag, over="items", into="tags")
    b.run(compare, over="items", into="pairs", using=["tags"], reference={"tags": ("other", "value")}, strict=True)
    assert b.sql("SELECT mine, theirs FROM pairs ORDER BY mine").fetchall() == [(1, 2), (2, 1)]


def test_a_keyed_reference_to_a_project_table_joins_in_its_schema(b):
    b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
    b.project("desk")
    b.add_table("desk.lookup", [{"id": 1, "label": "one"}, {"id": 2, "label": "two"}], key="id")

    @laceleaf.tool(columns={"label": str})
    def name_it(row):
        return {"label": row.reference_rows("desk.lookup")[0]["label"]}

    b.run(name_it, over="items", into="named", reference={"desk.lookup": ("id", "id")}, strict=True)
    assert b.sql("SELECT label FROM named ORDER BY label").fetchall() == [("one",), ("two",)]


def test_waiting_unit_records_waiting_status_then_runs_once_and_reports_done(b):
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["cat", "dog"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def tag(row):
        return {"word": row["txt"]}

    seen = []

    @laceleaf.tool(columns={"word": str})
    def echo(row):
        seen.append(row["id"])
        return {"word": row.using["tags"][0]["word"].upper()}

    b.run(tag, over="SELECT * FROM items WHERE id = 1", into="tags")
    s1 = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s1.processed, s1.waiting, s1.reused) == (1, 1, 0)
    assert seen == [1]

    by_ref = {
        ref: (state, last_attempt, msg, live, ran_at)
        for ref, state, last_attempt, msg, live, ran_at in b.sql(
            "SELECT unit_ref, state, last_attempt, message, live, ran_at FROM echoed_status"
        ).fetchall()
    }
    id_refs = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())
    assert by_ref[id_refs[1]][:2] == ("done", "done")
    assert by_ref[id_refs[1]][3] is not None and by_ref[id_refs[1]][4] is not None
    assert by_ref[id_refs[2]] == ("waiting", "waiting", "waiting for tags", None, None)
    status_states = {r[1]: r[2] for r in b.status().fetchall() if r[0] == "echoed"}
    assert status_states == {id_refs[1]: "done", id_refs[2]: "waiting"}
    assert [r for r in b.errors().fetchall() if r[0] == "echoed"] == []

    # Repeat while still missing id=2: idempotent and writes no extra status part.
    with b.core._read_rev() as rev:
        parts_before = len(rev.relations["_status__echoed"].parts)
    seen.clear()
    s2 = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s2.processed, s2.waiting, s2.reused) == (0, 1, 1) and seen == []
    with b.core._read_rev() as rev:
        assert len(rev.relations["_status__echoed"].parts) == parts_before

    # Once the missing upstream result arrives, the waiting unit runs once and reports done.
    b.run(tag, over="items", into="tags")
    seen.clear()
    s3 = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s3.processed, s3.waiting, s3.reused, s3.rerun) == (1, 0, 1, {})
    assert seen == [2]
    assert b.sql("SELECT word FROM echoed ORDER BY word").fetchall() == [("CAT",), ("DOG",)]
    done_rows = b.sql("SELECT state, last_attempt, live IS NOT NULL, ran_at IS NOT NULL FROM echoed_status").fetchall()
    assert done_rows == [("done", "done", True, True)] * 2

    # Warm repeat reuses everything.
    seen.clear()
    s4 = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s4.processed, s4.waiting, s4.reused) == (0, 0, 2) and seen == []


def test_all_units_waiting_on_first_run_creates_layer_and_waiting_status(b):
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["cat", "dog"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def tag(row):
        return {"word": row["txt"]}

    seen = []

    @laceleaf.tool(columns={"word": str})
    def echo(row):
        seen.append(row["id"])
        return {"word": row.using["tags"][0]["word"]}

    b.run(tag, over="SELECT * FROM items WHERE false", into="tags")
    s1 = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s1.processed, s1.waiting, s1.reused) == (0, 2, 0) and seen == []
    assert b.sql("SELECT * FROM echoed").fetchall() == []
    assert b.sql("SELECT state, last_attempt, message, live, ran_at FROM echoed_status").fetchall() == [
        ("waiting", "waiting", "waiting for tags", None, None)
    ] * 2
    assert [r for r in b.errors().fetchall() if r[0] == "echoed"] == []

    b.run(tag, over="items", into="tags")
    s2 = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s2.processed, s2.waiting, s2.reused, s2.rerun) == (2, 0, 0, {})
    assert sorted(seen) == [1, 2]
    assert b.sql("SELECT state, last_attempt FROM echoed_status").fetchall() == [("done", "done")] * 2
    assert sorted(b.sql("SELECT word FROM echoed").fetchall()) == [("cat",), ("dog",)]


def test_waiting_unit_with_prior_live_result_keeps_live_state_and_updates_last_attempt(b):
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["cat", "dog"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def tag(row):
        return {"word": row["txt"]}

    @laceleaf.tool(columns={"n": int})
    def score(row):
        return {"n": len(row["txt"])}

    seen = []

    @laceleaf.tool(columns={"out": str})
    def combine(row):
        seen.append(row["id"])
        w = row.using["tags"][0]["word"]
        extra = f":{row.using['scores'][0]['n']}" if "scores" in row.using else ""
        return {"out": f"{w}{extra}"}

    b.run(tag, over="items", into="tags")
    b.run(combine, over="items", into="combined", using=["tags"])
    id_refs = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())
    prior_live = b.sql("SELECT live FROM combined_status WHERE unit_ref = ?", [id_refs[2]]).fetchone()[0]
    assert prior_live is not None

    # Add a second upstream layer covering only id=1: id=2 waits while keeping its prior live result.
    b.run(score, over="SELECT * FROM items WHERE id = 1", into="scores")
    seen.clear()
    s_wait = b.run(combine, over="items", into="combined", using=["tags", "scores"]).summary
    assert (s_wait.processed, s_wait.waiting) == (1, 1) and seen == [1]
    assert sorted(b.sql("SELECT out FROM combined").fetchall()) == [("cat:3",), ("dog",)]
    row2 = b.sql(
        "SELECT state, last_attempt, live, made_by FROM combined_status WHERE unit_ref = ?", [id_refs[2]]
    ).fetchone()
    assert row2 == ("out_of_date", "waiting", prior_live, "combine")
    assert b["combined_status"].filter("last_attempt = 'waiting'").project("state, last_attempt").fetchall() == [
        ("out_of_date", "waiting")
    ]
    assert [r for r in b.errors().fetchall() if r[0] == "combined"] == []

    # Repeat while still waiting writes no additional status part.
    with b.core._read_rev() as rev:
        parts_before = len(rev.relations["_status__combined"].parts)
    seen.clear()
    s_repeat = b.run(combine, over="items", into="combined", using=["tags", "scores"]).summary
    assert (s_repeat.processed, s_repeat.waiting, s_repeat.reused) == (0, 1, 1) and seen == []
    with b.core._read_rev() as rev:
        assert len(rev.relations["_status__combined"].parts) == parts_before

    # Once scores finishes id=2, id=2 runs once and reports done.
    b.run(score, over="items", into="scores")
    seen.clear()
    s_done = b.run(combine, over="items", into="combined", using=["tags", "scores"]).summary
    assert (s_done.processed, s_done.waiting, s_done.reused) == (1, 0, 1) and seen == [2]
    assert sorted(b.sql("SELECT out FROM combined").fetchall()) == [("cat:3",), ("dog:3",)]
    assert b.sql("SELECT state, last_attempt FROM combined_status").fetchall() == [("done", "done")] * 2


def test_edited_source_row_waits_until_upstream_refreshes_then_runs_as_source_changed(b):
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["cat", "dog"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def tag(row):
        return {"word": row["txt"]}

    seen = []

    @laceleaf.tool(columns={"word": str})
    def echo(row):
        seen.append(row["id"])
        return {"word": row.using["tags"][0]["word"].upper()}

    b.run(tag, over="items", into="tags")
    b.run(echo, over="items", into="echoed", using=["tags"])

    # Edit id=2 without refreshing tags yet: the new version (.1) waits.
    b.add_table("items", pa.table({"id": [2], "txt": ["fox"]}), key="id", mode="append")
    id_refs = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())
    assert id_refs[2].endswith(".1")
    seen.clear()
    s_wait = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s_wait.processed, s_wait.waiting, s_wait.reused) == (0, 1, 1) and seen == []
    assert b.sql(
        "SELECT state, last_attempt, live FROM echoed_status WHERE unit_ref = ?", [id_refs[2]]
    ).fetchone() == ("waiting", "waiting", None)
    status_states = {r[1]: r[2] for r in b.status().fetchall() if r[0] == "echoed"}
    assert status_states == {id_refs[1]: "done", id_refs[2]: "waiting"}

    # Refresh tags, then run echoed: id=2 runs once with input changed and reports done.
    b.run(tag, over="items", into="tags")
    seen.clear()
    s_done = b.run(echo, over="items", into="echoed", using=["tags"]).summary
    assert (s_done.processed, s_done.waiting, s_done.reused, s_done.rerun) == (1, 0, 1, {"input changed": 1})
    assert seen == [2]
    assert b.sql(
        "SELECT state, last_attempt, live IS NOT NULL FROM echoed_status WHERE unit_ref = ?", [id_refs[2]]
    ).fetchone() == ("done", "done", True)
    assert sorted(b.sql("SELECT word FROM echoed").fetchall()) == [("CAT",), ("FOX",)]


def test_bucket_getitem_status_lookup_scoped_to_existing_status_views(b):
    import pytest

    b.add_table("items", pa.table({"id": [1], "txt": ["cat"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def tag(row):
        return {"word": row["txt"]}

    with pytest.raises(laceleaf.LaceleafError) as missing:
        _ = b["tags_status"]
    assert missing.value.code == "unknown_name"

    b.run(tag, over="items", into="tags")
    assert b["tags_status"].project("state").fetchall() == [("done",)]

    with pytest.raises(laceleaf.LaceleafError) as internal:
        _ = b["_status__tags"]
    assert internal.value.code == "unknown_name"

    with pytest.raises(laceleaf.LaceleafError) as table_status:
        _ = b["items_status"]
    assert table_status.value.code == "unknown_name"


def test_keyed_reference_bulk_prefetch_unsaved_sparse_named_input_and_null_unit_ref(b, monkeypatch):
    import threading

    import laceleaf.relation as relation_mod

    def track_calls() -> dict[str, int]:
        counts = {"to_arrow_table": 0, "rows_materialized": 0, "filter": 0}
        lock = threading.Lock()
        orig_wrap = relation_mod._wrap_relation_method
        orig_filter = relation_mod.Relation.filter

        def counting_wrap(rel, name, method):
            wrapped = orig_wrap(rel, name, method)
            if name != "to_arrow_table":
                return wrapped

            def counted(*args, **kwargs):
                res = wrapped(*args, **kwargs)
                with lock:
                    counts["to_arrow_table"] += 1
                    counts["rows_materialized"] += res.num_rows
                return res

            return counted

        def counting_filter(self, *args, **kwargs):
            with lock:
                counts["filter"] += 1
            return orig_filter(self, *args, **kwargs)

        monkeypatch.setattr(relation_mod, "_wrap_relation_method", counting_wrap)
        monkeypatch.setattr(relation_mod.Relation, "filter", counting_filter)
        return counts

    # 1. Unsaved run with 60 distinct keys uses windowed bulk prefetch (not 60 queries).
    b.add_table("u_pay", [{"id": f"UP-{i:03d}", "dept": f"D-{i:03d}"} for i in range(60)], key="id")
    b.add_table(
        "u_ref",
        [{"id": f"UR-{i:03d}-{j}", "agency": f"D-{i:03d}", "title": f"T-{i:03d}-{j}"} for i in range(60) for j in (1, 0)],
        key="id",
    )

    @laceleaf.tool(columns={"ids": str, "first_cite": laceleaf.Citation})
    def match_unsaved(row, u_ref):
        return {
            "ids": ",".join(str(r["id"]) for r in u_ref),
            "first_cite": u_ref[0].cite(field="title"),
        }

    c_unsaved = track_calls()
    res_unsaved = b["u_pay"].run(match_unsaved, reference={"u_ref": ("dept", "agency")}, strict=True)
    assert res_unsaved.processed == 60
    assert c_unsaved["to_arrow_table"] == 0
    assert c_unsaved["filter"] == 0
    assert c_unsaved["rows_materialized"] == 0
    by_id = {r["id"]: r for r in res_unsaved}
    # Named input parameter preserves reference key order (UR-...-0 before UR-...-1).
    assert by_id["UP-000"]["ids"] == "UR-000-0,UR-000-1"
    assert by_id["UP-059"]["ids"] == "UR-059-0,UR-059-1"
    assert b.read(by_id["UP-059"]["first_cite"]).quote == "T-059-0"

    # 2. Sparse saved run over a plain table shrinks prefetch instead of scanning all 1,000 keys.
    b.add_table(
        "sp_pay",
        [{"id": f"SP-{i:04d}", "dept": f"SD-{i:04d}", "need": (i % 100 == 0)} for i in range(1000)],
        key="id",
    )
    b.add_table(
        "sp_ref",
        [{"id": f"SR-{i:04d}", "agency": f"SD-{i:04d}", "title": f"Val {i:04d}"} for i in range(1000)],
        key="id",
    )

    @laceleaf.tool(columns={"title": str})
    def match_sparse(row):
        if not row["need"]:
            return {"title": ""}
        scoped = row.reference_rows("sp_ref")
        return {"title": str(scoped[0]["title"]) if scoped else ""}

    c_sparse = track_calls()
    rel_sparse = b["sp_pay"].run(match_sparse, into="sp_out", reference={"sp_ref": ("dept", "agency")}, strict=True)
    assert rel_sparse.summary.processed == 1000 and rel_sparse.summary.failed == 0
    assert c_sparse["rows_materialized"] <= 80
    got_sparse = dict(b.sql("SELECT id, title FROM sp_out WHERE title != ''").fetchall())
    assert len(got_sparse) == 10
    assert got_sparse["SP-0900"] == "Val 0900"

    # 3. Bulk-prefetched LEFT JOIN reference view skips SQL NULL unit_ref in by_ref (#8692).
    b.add_table("oj_items", [{"id": i} for i in range(20)], key="id")
    b.add_table("oj_notes", [{"id": i, "note": f"note-{i}"} for i in range(0, 20, 2)], key="id")
    b.save_view(
        "oj_view",
        "SELECT n.unit_ref AS unit_ref, i.id AS item_id, n.note AS note "
        "FROM oj_items i LEFT JOIN oj_notes n ON i.id = n.id",
    )
    note_refs = {
        int(i): str(u) for i, u in b.sql("SELECT id, unit_ref FROM oj_notes").fetchall()
    }

    @laceleaf.tool(columns={"status": str})
    def check_oj(row):
        item_id = int(row["id"])
        if item_id % 2 == 1:
            try:
                row.reference_row("oj_view", "None")
            except laceleaf.LaceleafError as exc:
                return {"status": exc.code}
            return {"status": "unexpected_hit"}
        found = row.reference_row("oj_view", note_refs[item_id])
        return {"status": str(found["note"])}

    c_oj = track_calls()
    rel_oj = b["oj_items"].run(check_oj, into="oj_out", reference={"oj_view": ("id", "item_id")}, strict=True)
    assert rel_oj.summary.processed == 20 and rel_oj.summary.failed == 0
    assert c_oj["to_arrow_table"] <= 3
    got_oj = dict(b.sql("SELECT id, status FROM oj_out").fetchall())
    for i in range(20):
        assert got_oj[i] == (f"note-{i}" if i % 2 == 0 else "unknown_ref")
