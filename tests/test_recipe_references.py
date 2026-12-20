"""Recipes and tables read through `reference=`: whole, keyed and grouped, by name or by handle, what a change to them
reruns or marks out of date, and how join keys of each type match."""
import pytest

import laceleaf


@laceleaf.tool(columns={"vendor": str, "tier": str}, name="profiles", version=1)
def profiles_v1(row):
    return {"vendor": row["vendor"], "tier": f"v1:{row['tier']}", "cite": row.cite(field="tier")}


@laceleaf.tool(columns={"vendor": str, "tier": str}, name="profiles", version=2)
def profiles_v2(row):
    return {"vendor": row["vendor"], "tier": f"v2:{row['tier']}", "cite": row.cite(field="tier")}


@laceleaf.tool(columns={"tiers": str})
def read_whole(row):
    """Every profile's tier, read as a relation and as rows."""
    tiers = sorted(t for t, in row.reference["profiles"].project("tier").fetchall())
    rows = row.reference_rows("profiles")
    assert sorted(r["tier"] for r in rows) == tiers
    assert row.reference_row("profiles", rows[0].ref).ref == rows[0].ref
    return {"tiers": ",".join(tiers)}


@laceleaf.tool(columns={"tier": str})
def read_keyed(row):
    rows = row.reference_rows("profiles")
    return {"tier": rows[0]["tier"] if rows else "none"}


@laceleaf.tool(columns={"tier": str}, input="selection")
def read_grouped(sel):
    rows = sel.reference_rows("profiles")
    return {"tier": rows[0]["tier"] if rows else "none"}


@laceleaf.tool(columns={"summary": str})
def report_on(row):
    return {"summary": f"report:{row['tiers']}"}


@laceleaf.tool(columns={"summary": str})
def report_using(row):
    (rows,) = row.using.values()
    return {"summary": f"using:{rows[0]['tiers']}"}


BY_VENDOR = {"profiles": ("vendor", "vendor")}


@pytest.fixture
def payments(b):
    b.add_table("contracts", [{"cid": 1, "vendor": "acme", "tier": "gold"}, {"cid": 2, "vendor": "bolt", "tier": "silver"}],
                key="cid")
    b.add_table("payments", [{"pid": 10, "vendor": "acme"}, {"pid": 20, "vendor": "bolt"}, {"pid": 30, "vendor": "other"}],
                key="pid")
    b.define("profiles", profiles_v1, over="contracts")
    b.refresh(strict=True)
    return b


# ---- recipes as references ----------------------------------------------------------------------------------

def test_previews_over_a_recipe_reference_are_reused_by_the_saved_run(payments):
    b = payments
    expected = {10: "v1:gold", 20: "v1:silver", 30: "none"}
    assert b.plan(read_whole, over="payments", reference="profiles").to_run == 3
    assert [r["tiers"] for r in b.run(read_whole, over="payments", reference="profiles")] == ["v1:gold,v1:silver"] * 3
    preview = b.run(read_keyed, over="payments", reference=BY_VENDOR)
    assert {r["pid"]: r["tier"] for r in preview} == expected
    for tool, into, reference in ((read_whole, "whole", "profiles"), (read_keyed, "keyed", BY_VENDOR)):
        plan = b["payments"].plan(tool, into=into, reference=reference)
        assert (plan.reused, plan.reused_from_preview) == (3, 3)
        summary = b["payments"].run(tool, into=into, reference=reference).summary
        assert (summary.reused, summary.reused_from_preview) == (3, 3)
        plan = b["payments"].plan(tool, into=into, reference=reference)
        assert (plan.reused, plan.reused_from_preview) == (3, 0)
    assert b.sql("SELECT tiers FROM whole").fetchall() == [("v1:gold,v1:silver",)] * 3
    assert dict(b.sql("SELECT pid, tier FROM keyed").fetchall()) == expected


def test_recipes_of_projects_are_read_by_their_dotted_names(payments):
    b = payments
    b.project("desk").define("tags", profiles_v1, over="contracts")
    b.project("alice").project("housing").define("parts", profiles_v2, over="contracts", where="cid = 1")
    b.refresh()

    @laceleaf.tool(columns={"tags": int, "part": str})
    def read_both(row):
        return {"tags": len(row.reference_rows("desk.tags")), "part": row.reference_rows("alice.housing.parts")[0]["tier"]}

    b.run(read_both, over="payments", into="out", reference=["desk.tags", "alice.housing.parts"], strict=True)
    assert b.sql("SELECT DISTINCT tags, part FROM out").fetchall() == [(2, "v2:gold")]

    @laceleaf.tool(columns={"tier": str})
    def read_nested(row):
        return {"tier": ",".join(r["tier"] for r in row.reference_rows("alice.housing.parts"))}

    res = b.run(read_nested, over="payments", reference={"alice.housing.parts": ("vendor", "vendor")})
    assert {r["pid"]: r["tier"] for r in res} == {10: "v2:gold", 20: "", 30: ""}


def test_a_recipe_handle_as_a_reference_passes_on_its_citations(payments):
    b = payments

    @laceleaf.tool(columns={"tier": str})
    def cite_profile(row):
        mine = next(r for r in row.reference_rows("profiles") if r["vendor"] == row["vendor"])
        assert row.evidence("profiles", mine.ref) == mine["cite"]
        return {"tier": mine["tier"], "cite": mine["cite"]}

    over = "SELECT * FROM payments WHERE pid < 30"
    b.run(cite_profile, over=over, into="whole", reference=b["profiles"], strict=True)
    assert sorted(b.read(c).quote for c, in b.sql("SELECT cite FROM whole_evidence").fetchall()) == ["gold", "silver"]
    keyed = b.run(cite_profile, over=over, reference={b["profiles"]: ("vendor", "vendor")}, strict=True)
    assert {r["pid"]: r["cite"][0].quote for r in keyed} == {10: "gold", 20: "silver"}

    @laceleaf.tool(columns={"n": int}, input="selection")
    def cite_first(sel):
        rows = sel.reference_rows("profiles")
        return [{"n": len(rows), "cite": rows[0]["cite"]}]

    b["payments"].run(cite_first, into="selection", reference="profiles", strict=True)
    assert b.sql("SELECT count(*) FROM selection_evidence").fetchone() == (1,)

    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.run(cite_profile, over=over, reference=b["profiles"].filter("vendor = 'acme'"))
    assert exc.value.code == "invalid_argument"


def test_a_stage_reference_needs_a_refresh_and_ignores_a_siblings_refresh(b, tmp_path):
    """Projects alice and bob share one layer of `tags`; only alice's own rows count for reference="alice.tags"."""
    def add_file(name):
        (tmp_path / name).write_text(name)
        b.add_files("files", [tmp_path / name])

    add_file("alice1.txt")
    add_file("bob1.txt")
    b.add_table("items", [{"id": 1, "file": "alice1.txt"}, {"id": 2, "file": "bob1.txt"}], key="id")

    @laceleaf.tool(columns={"tag": str})
    def tag_file(file):
        return {"tag": file.file}

    @laceleaf.tool(columns={"summary": str})
    def summarize(row):
        return {"summary": ",".join(sorted(r["tag"] for r in row.reference_rows("alice.tags")))}

    alice = b.project("alice", files="SELECT file FROM files WHERE starts_with(file, 'alice')")
    bob = b.project("bob", files="SELECT file FROM files WHERE starts_with(file, 'bob')")
    for owner in (b, alice, bob):
        owner.define("tags", tag_file, over="files")

    for reference in ("tags", "alice.tags", {"tags": ("file", "file")}):
        for call in (b["items"].plan, b["items"].run):
            for into in (None, "out"):
                with pytest.raises(laceleaf.LaceleafError, match="refresh") as exc:
                    call(summarize, into=into, reference=reference)
                assert exc.value.code == "needs_refresh"
    for refresh in (alice.refresh, bob.refresh):   # using= takes a saved layer, not a recipe, refreshed or not
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b["items"].plan(summarize, into="out", using="alice.tags")
        assert exc.value.code == "unknown_name"
        refresh("tags", strict=True)
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["items"].plan(summarize, into="out", using="alice.tags")
    assert exc.value.code == "unknown_name"

    b["items"].run(summarize, into="out", reference="alice.tags", strict=True)
    add_file("bob2.txt")
    bob.refresh("tags", strict=True)
    plan = b["items"].plan(summarize, into="out", reference="alice.tags")
    assert (plan.reused, plan.to_run) == (2, 0)
    assert b.sql("SELECT state FROM out_status").fetchall() == [("done",)] * 2

    add_file("alice2.txt")
    alice.refresh("tags", strict=True)
    plan = b["items"].plan(summarize, into="out", reference="alice.tags")
    assert (plan.to_run, plan.rerun) == (2, {"reference changed": 2})
    assert b.sql("SELECT state FROM out_status").fetchall() == [("out_of_date",)] * 2


def test_a_changed_stage_marks_only_the_rows_that_read_it_out_of_date_across_a_reopen(payments):
    b = payments
    pids = dict(b.sql("SELECT unit_ref, pid FROM payments").fetchall())
    layers = ("whole", "keyed", "grouped", "report", "report_using")

    def run_consumers(b):
        b.run(read_whole, over="payments", into="whole", reference="profiles", strict=True)
        b.run(read_keyed, over="payments", into="keyed", reference=BY_VENDOR, strict=True)
        b.run(read_grouped, over="payments", into="grouped", group_by="vendor", reference=BY_VENDOR, strict=True)

    def stale(b):
        """The rows of each layer that are not done: payment ids, or vendors for the grouped one."""
        found = {}
        for layer in layers:
            key = "vendor" if layer == "grouped" else "unit_ref"
            rows = b.sql(f"SELECT {key}, state FROM {layer}_status").fetchall()
            assert len(rows) == 3 and {state for _, state in rows} <= {"done", "out_of_date"}
            found[layer] = {pids.get(k, k) for k, state in rows if state == "out_of_date"}
        return found

    run_consumers(b)
    b.define("report", report_on, over="whole")
    b.define("report_using", report_using, over="payments", using="whole")
    b.refresh("report", "report_using", strict=True)
    nothing = {layer: set() for layer in layers}
    assert stale(b) == nothing

    # One contract changes, in the same published layer. `report` reads rows of `whole`, which did not change yet.
    b.add_table("contracts", [{"cid": 1, "vendor": "acme", "tier": "platinum"}], key="cid")
    b.refresh("profiles", strict=True)
    everyone = {10, 20, 30}
    assert stale(b) == {"whole": everyone, "keyed": {10}, "grouped": {"acme"}, "report": set(), "report_using": everyone}
    plan = b.plan(read_keyed, over="payments", into="keyed", reference=BY_VENDOR)
    assert (plan.to_run, plan.reused, plan.rerun) == (1, 2, {"reference changed": 1})

    # A new tool publishes a new layer: every vendor with a profile changed.
    b.define("profiles", profiles_v2, over="contracts")
    b.refresh("profiles", strict=True)
    expected = {"whole": everyone, "keyed": {10, 20}, "grouped": {"acme", "bolt"}, "report": set(), "report_using": everyone}
    assert stale(b) == expected
    b.close()

    with laceleaf.open(b.path) as b:
        assert stale(b) == expected
        states = sorted((layer, state) for layer, _ref, state, *_ in b.status().fetchall())
        assert [s for layer, s in states if layer == "keyed"] == ["done", "out_of_date", "out_of_date"]
        assert [s for layer, s in states if layer == "report_using"] == ["out_of_date"] * 3
        run_consumers(b)
        b.refresh("report", "report_using", strict=True)
        assert stale(b) == nothing
        assert sorted(b.sql("SELECT pid, tier FROM keyed").fetchall()) == [(10, "v2:platinum"), (20, "v2:silver"), (30, "none")]
    with laceleaf.open(b.path) as b:
        assert stale(b) == nothing


# ---- join keys ----------------------------------------------------------------------------------------------

def test_projected_keyed_reference_column_consistency_across_run_plan_and_status(tmp_path):
    """When driving SQL projects a keyed reference column, run/plan/status must all track the projected value."""
    calls = 0

    @laceleaf.tool(columns={"score": int})
    def pick_score(row):
        nonlocal calls
        calls += 1
        rows = row.reference_rows("rates")
        return {"score": int(rows[0]["score"])}

    bdir = tmp_path / "b_projected_key"
    query = "SELECT unit_ref, id, 'B' AS dept FROM items"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("items", [{"id": 1, "dept": "A"}], key="id")
        b.add_table("rates", [{"dept": "A", "score": 2}, {"dept": "B", "score": 7}], key="dept")

        s1 = b.run(pick_score, over=query, into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s1.processed, s1.reused, calls) == (1, 0, 1)
        assert b.sql("SELECT score FROM out").fetchall() == [(7,)]
        assert b.sql("SELECT state FROM out_status").fetchall() == [("done",)]

        # Changing only A (home row's dept) must keep B's saved result done and reusable.
        b.add_table("rates", [{"dept": "A", "score": 99}, {"dept": "B", "score": 7}], key="dept", mode="replace")
        assert b.sql("SELECT state FROM out_status").fetchall() == [("done",)]
        p_same = b.plan(pick_score, over=query, into="out", reference={"rates": ("dept", "dept")})
        assert (p_same.to_run, p_same.reused) == (0, 1)
        s_same = b.run(pick_score, over=query, into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s_same.processed, s_same.reused, calls) == (0, 1, 1)
        assert b.sql("SELECT score FROM out").fetchall() == [(7,)]

        # Changing B (the projected join key) must mark out_status out_of_date, plan a rerun, and update to 9.
        b.add_table("rates", [{"dept": "A", "score": 99}, {"dept": "B", "score": 9}], key="dept", mode="replace")
        assert b.sql("SELECT state FROM out_status").fetchall() == [("out_of_date",)]
        p_changed = b.plan(pick_score, over=query, into="out", reference={"rates": ("dept", "dept")})
        assert (p_changed.to_run, p_changed.reused, p_changed.rerun) == (1, 0, {"reference changed": 1})

    # Verify staleness persists across reopen before rerunning.
    with laceleaf.open(bdir) as b2:
        assert b2.sql("SELECT state FROM out_status").fetchall() == [("out_of_date",)]
        s2 = b2.run(pick_score, over=query, into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s2.processed, s2.reused, calls) == (1, 0, 2)
        assert b2.sql("SELECT score FROM out").fetchall() == [(9,)]
        assert b2.sql("SELECT state FROM out_status").fetchall() == [("done",)]

        # Also verify passing a Relation object (b.sql(...)) with a projected join key stays consistent.
        p_rel = b2.plan(pick_score, over=b2.sql(query), into="out", reference={"rates": ("dept", "dept")})
        assert (p_rel.to_run, p_rel.reused) == (0, 1)
        b2.add_table("rates", [{"dept": "A", "score": 99}, {"dept": "B", "score": 11}], key="dept", mode="replace")
        p_rel2 = b2.plan(pick_score, over=b2.sql(query), into="out", reference={"rates": ("dept", "dept")})
        assert (p_rel2.to_run, p_rel2.reused, p_rel2.rerun) == (1, 0, {"reference changed": 1})
        s3 = b2.run(pick_score, over=b2.sql(query), into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s3.processed, s3.reused, calls) == (1, 0, 3)
        assert b2.sql("SELECT score FROM out").fetchall() == [(11,)]
        assert b2.sql("SELECT state FROM out_status").fetchall() == [("done",)]


def test_projected_keyed_reference_type_change_text_to_int_across_saves(tmp_path):
    """Editing a projected reference join key from text ('1') to integer (2) must save cleanly without Arrow errors."""
    @laceleaf.tool(columns={"score": int})
    def pick_score(row):
        rows = row.reference_rows("rates")
        return {"score": int(rows[0]["score"])}

    for reuse_flag in (True, False):
        with laceleaf.open(tmp_path / f"b_type_edit_{reuse_flag}", create=True) as b:
            b.add_table("items", [{"id": 1, "dept": 1}], key="id")
            b.add_table("rates", [{"dept": 1, "score": 7}, {"dept": 2, "score": 9}], key="dept")

            s1 = b.run(
                pick_score,
                over="SELECT unit_ref, id, '1' AS dept FROM items",
                into="out",
                reference={"rates": ("dept", "dept")},
                reuse=reuse_flag,
                strict=True,
            ).summary
            assert s1.processed == 1
            assert b.sql("SELECT score FROM out").fetchall() == [(7,)]
            assert b.sql("SELECT state FROM out_status").fetchall() == [("done",)]

            s2 = b.run(
                pick_score,
                over="SELECT unit_ref, id, 2 AS dept FROM items",
                into="out",
                reference={"rates": ("dept", "dept")},
                reuse=reuse_flag,
                strict=True,
            ).summary
            assert s2.processed == 1
            assert b.sql("SELECT score FROM out").fetchall() == [(9,)]
            assert b.sql("SELECT state FROM out_status").fetchall() == [("done",)]

            # Updating rate for 1 (old key) keeps status done; updating rate for 2 marks out_of_date.
            b.add_table("rates", [{"dept": 1, "score": 70}, {"dept": 2, "score": 9}], key="dept", mode="replace")
            assert b.sql("SELECT state FROM out_status").fetchall() == [("done",)]
            b.add_table("rates", [{"dept": 1, "score": 70}, {"dept": 2, "score": 12}], key="dept", mode="replace")
            assert b.sql("SELECT state FROM out_status").fetchall() == [("out_of_date",)]


def test_mixed_type_keyed_reference_int_to_zero_padded_text_stays_done_and_reused(tmp_path):
    """Integer key 1 joined to VARCHAR '01' must preserve DuckDB coercion semantics in held status."""
    calls = 0

    @laceleaf.tool(columns={"score": int})
    def pick_score(row):
        nonlocal calls
        calls += 1
        return {"score": int(row.reference_rows("rates")[0]["score"])}

    bdir = tmp_path / "b_mixed_01"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("items", [{"id": 1, "dept": 1}], key="id")
        b.add_table("rates", [{"dept": "01", "score": 7}], key="dept")

        s1 = b.run(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s1.processed, s1.reused, calls) == (1, 0, 1)
        assert b.sql("SELECT score FROM out").fetchall() == [(7,)]
        assert b.sql("SELECT state FROM out_status").fetchall() == [("done",)]

        # Zero edits: plan must reuse and status must stay done.
        p1 = b.plan(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")})
        assert (p1.to_run, p1.reused) == (0, 1)
        s2 = b.run(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s2.processed, s2.reused, calls) == (0, 1, 1)

        # Updating '01' must mark out_status out_of_date and rerun to 15.
        b.add_table("rates", [{"dept": "01", "score": 15}], key="dept", mode="replace")
        assert b.sql("SELECT state FROM out_status").fetchall() == [("out_of_date",)]
        p2 = b.plan(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")})
        assert (p2.to_run, p2.reused, p2.rerun) == (1, 0, {"reference changed": 1})
        s3 = b.run(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s3.processed, s3.reused, calls) == (1, 0, 2)
        assert b.sql("SELECT score FROM out").fetchall() == [(15,)]
        assert b.sql("SELECT state FROM out_status").fetchall() == [("done",)]


def test_blob_keyed_reference_round_trips_warm_reuse_and_invalidation(tmp_path):
    """BLOB join keys (including arbitrary bytes 00 41 FF 5C and b'AB') must round-trip via DuckDB natively."""
    calls = 0

    @laceleaf.tool(columns={"score": int})
    def pick_score(row):
        nonlocal calls
        calls += 1
        return {"score": int(row.reference_rows("rates")[0]["score"])}

    b_raw = b"\x00A\xff\\"
    b_ab = b"AB"
    with laceleaf.open(tmp_path / "b_blob_key", create=True) as b:
        b.add_table("items", [{"id": 1, "dept": b_ab}, {"id": 2, "dept": b_raw}], key="id")
        b.add_table("rates", [{"dept": b_ab, "score": 7}, {"dept": b_raw, "score": 11}], key="dept")

        s1 = b.run(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s1.processed, s1.reused, calls) == (2, 0, 2)
        assert b.sql("SELECT id, score FROM out ORDER BY id").fetchall() == [(1, 7), (2, 11)]
        assert b.sql("SELECT state FROM out_status ORDER BY unit_ref").fetchall() == [("done",), ("done",)]

        # Zero edits: warm reuse, zero extra calls.
        p1 = b.plan(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")})
        assert (p1.to_run, p1.reused) == (0, 2)
        s2 = b.run(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s2.processed, s2.reused, calls) == (0, 2, 2)

        # Edit only b_raw row in rates -> only unit 2 becomes out_of_date and reruns.
        b.add_table("rates", [{"dept": b_ab, "score": 7}, {"dept": b_raw, "score": 22}], key="dept", mode="replace")
        states = dict(b.sql("SELECT unit_ref, state FROM out_status").fetchall())
        u1 = str(b.sql("SELECT unit_ref FROM items WHERE id = 1").fetchone()[0])
        u2 = str(b.sql("SELECT unit_ref FROM items WHERE id = 2").fetchone()[0])
        assert states == {u1: "done", u2: "out_of_date"}

        p2 = b.plan(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")})
        assert (p2.to_run, p2.reused, p2.rerun) == (1, 1, {"reference changed": 1})
        s3 = b.run(pick_score, over="items", into="out", reference={"rates": ("dept", "dept")}, strict=True).summary
        assert (s3.processed, s3.reused, calls) == (1, 1, 3)
        assert b.sql("SELECT id, score FROM out ORDER BY id").fetchall() == [(1, 7), (2, 22)]
        assert b.sql("SELECT state FROM out_status ORDER BY unit_ref").fetchall() == [("done",), ("done",)]
