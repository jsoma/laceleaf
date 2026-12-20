"""Reviews: verdicts on a layer's results, whether they still apply after reruns, scorecards and the check before a rerun."""

import json

import pytest

import laceleaf

COLUMNS = {"name": str, "role": str}


def _people(role):
    def people(row):
        return [{"name": w, "role": role} for w in row["t"].split()]
    people.__name__ = f"people_{role}"
    return people


@pytest.fixture
def staffed(b):
    b.add_table("src", [{"id": 1, "t": "ann bob"}, {"id": 2, "t": "cat"}, {"id": 3, "t": ""}], key="id")
    b.run(_people("staff"), over="src", into="ex", columns=COLUMNS)
    return b


def _item(b, name):
    return b.sql("SELECT unit_ref FROM ex WHERE name = ?", params=[name]).fetchone()[0]


def _state(b):
    return {
        (r[0], r[1], r[2]): r[3:]
        for r in b.sql(
            "SELECT unit, aspect, reviewer, match, outcome, current_item FROM ex_reviews ORDER BY review_id"
        ).fetchall()
    }


def test_a_review_of_one_column_follows_its_value_across_a_rerun(staffed):
    b = staffed
    cat = _item(b, "cat")
    b.review("ex", cat, "correct", aspect="name", reviewer="ana")       # src:2.0 has one row
    b.review("ex", _item(b, "bob"), "correct", reviewer="ana")          # the whole row, in a two-person unit
    b.review("ex", "src:3.0", "correct", reviewer="ana")                # nothing found, and that is right
    assert {k: v[:2] for k, v in _state(b).items()} == {
        ("src:2.0", "name", "ana"): ("current", "correct"),
        ("src:1.0", "", "ana"): ("current", "correct"),
        ("src:3.0", "", "ana"): ("current", "correct"),
    }

    b.run(_people("board"), over="src", into="ex", columns=COLUMNS)   # every role changes, no name does
    state = _state(b)
    assert state[("src:2.0", "name", "ana")][:2] == ("carried", "correct")
    assert state[("src:2.0", "name", "ana")][2] == _item(b, "cat") != cat
    assert state[("src:1.0", "", "ana")][:2] == ("needs_recheck", None)
    assert state[("src:3.0", "", "ana")][:2] == ("carried", "correct")


def test_a_unit_review_needs_a_recheck_when_the_units_output_changes(staffed):
    b = staffed
    b.review("ex", "src:2.0", "incorrect", aspect="completeness")
    b.run(_people("staff"), over="src", into="ex", columns=COLUMNS)
    assert _state(b)[("src:2.0", "completeness", "")][0] == "current"
    b.add_table("src", [{"id": 2, "t": "cat dan"}])
    b.run(_people("staff"), over="src", into="ex", columns=COLUMNS)
    assert _state(b)[("src:2.0", "completeness", "")][0] == "gone"   # the source row was edited: src:2.1 now


def test_reviewers_disagreeing_is_disputed_and_clearing_withdraws(staffed):
    b = staffed
    cat = _item(b, "cat")
    b.review("ex", cat, "incorrect", reviewer="ana", note="no such person")
    b.review("ex", cat, "correct", reviewer="ben")
    assert {v[1] for v in _state(b).values()} == {"disputed"}
    b.review("ex", cat, "cleared", reviewer="ana")
    assert {k: v[1] for k, v in _state(b).items()} == {("src:2.0", "", "ben"): "correct"}
    assert b.sql("SELECT count(*) FROM reviews").fetchone()[0] == 3   # nothing overwritten


def test_reviewing_again_keeps_history_and_the_view_shows_the_latest(staffed):
    b = staffed
    cat = _item(b, "cat")
    first = b.review("ex", cat, "uncertain")
    second = b.review("ex", cat, "correct")
    assert second > first
    assert [r[0] for r in b.sql("SELECT verdict FROM ex_reviews").fetchall()] == ["correct"]
    assert [r[0] for r in b.sql("SELECT verdict FROM reviews ORDER BY review_id").fetchall()] == ["uncertain", "correct"]


def test_scorecard_counts_found_and_nothing_found_apart_and_reports_sample_size(staffed):
    b = staffed
    empty_cols = list(b.scorecard("ex").columns)
    assert empty_cols == [
        "tool", "fn", "run_sig", "state", "sample", "drawn", "population",
        "reviewed", "correct", "incorrect", "uncertain", "disputed", "needs_recheck",
    ]
    sample = b.review_sample("ex", 3, seed=0)
    drawn = dict(b.sql("SELECT unit, state FROM review_samples WHERE sample = ?", params=[sample]).fetchall())
    assert drawn == {"src:1.0": "done", "src:2.0": "done", "src:3.0": "nothing_found"}
    b.review("ex", "src:1.0", "correct", sample=sample)
    b.review("ex", "src:3.0", "incorrect", sample=sample)
    b.review("ex", _item(b, "cat"), "incorrect")                      # ad hoc
    rows = {(r["state"], r["sample"]): r for r in b.scorecard("ex").to_records()}
    assert {k: (r["drawn"], r["population"], r["reviewed"], r["correct"], r["incorrect"], r["uncertain"]) for k, r in rows.items()} == {
        ("done", None): (0, 0, 1, 0, 1, 0),
        ("done", sample): (2, 2, 1, 1, 0, 0),
        ("nothing_found", sample): (1, 1, 1, 0, 1, 0),
    }


def test_scorecard_counts_a_changed_result_under_the_version_it_judged(staffed):
    b = staffed
    b.review("ex", _item(b, "cat"), "correct")
    before = b.sql("SELECT made_by FROM ex_status WHERE unit_ref = 'src:2.0'").fetchone()[0]
    b.run(_people("board"), over="src", into="ex", columns=COLUMNS)
    [row] = b.scorecard("ex").to_records()
    assert (row["tool"], row["reviewed"], row["needs_recheck"]) == (before, 0, 1)


def test_check_reviews_predicts_a_rerun_and_the_saved_run_reuses_it(staffed):
    b = staffed
    b.review("ex", _item(b, "ann"), "correct", aspect="name")
    b.review("ex", _item(b, "cat"), "correct")
    calls = []

    def renamed(row):
        calls.append(row["id"])
        return [{"name": w.upper() if w == "cat" else w, "role": "staff"} for w in row["t"].split()]

    checked = b.check_reviews("ex", laceleaf.tool(columns=COLUMNS)(renamed), over="src")
    assert [(c["unit"], c["aspect"], c["now"]) for c in checked] == [("src:1.0", "name", "same"), ("src:2.0", "", "changed")]
    assert sorted(calls) == [1, 2]
    assert b.sql("SELECT count(*) FROM ex WHERE name = 'CAT'").fetchone()[0] == 0   # nothing saved

    calls.clear()
    b.run(laceleaf.tool(columns=COLUMNS)(renamed), over="src", into="ex")
    assert calls == [3]
    assert {k[:2]: v[0] for k, v in _state(b).items()} == {("src:1.0", "name"): "carried", ("src:2.0", ""): "needs_recheck"}


def test_check_reviews_over_a_sample_runs_only_its_units(staffed):
    b = staffed
    sample = b.review_sample("ex", 1, seed=3)
    [unit] = [r[0] for r in b.sql("SELECT unit FROM review_samples").fetchall()]
    b.review("ex", unit, "correct", sample=sample)
    seen = []

    def again(row):
        seen.append(f"src:{row['id']}.0")
        return [{"name": w, "role": "staff"} for w in row["t"].split()]

    assert [c["now"] for c in b.check_reviews("ex", laceleaf.tool(columns=COLUMNS)(again), over="src", sample=sample)] == ["same"]
    assert seen == [unit]


def test_dropping_the_layer_drops_its_review_view_and_keeps_the_reviews(staffed):
    b = staffed
    b.review("ex", "src:2.0", "correct")
    b.drop("ex")
    assert "ex_reviews" not in b.names()
    assert b.sql("SELECT count(*) FROM reviews").fetchone()[0] == 1


def test_reviews_are_published_with_the_bucket(staffed, tmp_path):
    b = staffed
    b.review("ex", _item(b, "cat"), "incorrect", note="typo")
    b.publish((tmp_path / "pub").as_uri())
    [manifest] = [p for p in (tmp_path / "pub" / "manifests").glob("*.json") if not p.name.startswith("source-")]
    relations = json.loads(manifest.read_text())["read"]["relations"]
    assert {"reviews", "ex_reviews"} <= set(relations)


@pytest.mark.parametrize(
    ("call", "code"),
    [
        (lambda b: b.review("src", "src:1.0", "correct"), "invalid_argument"),
        (lambda b: b.review("ex", "src:1.0", "fine"), "invalid_argument"),
        (lambda b: b.review("ex", "src:1.0", "ok"), "invalid_argument"),
        (lambda b: b.review("ex", "src:1.0", "wrong"), "invalid_argument"),
        (lambda b: b.review("ex", "src:1.0", "unsure"), "invalid_argument"),
        (lambda b: b.review("ex", "src:1.0", "retracted"), "invalid_argument"),
        (lambda b: b.review("ex", "nope:1.0", "correct"), "not_found"),
        (lambda b: b.review_sample("ex", 0), "invalid_argument"),
    ],
)
def test_refused_reviews(staffed, call, code):
    with pytest.raises(laceleaf.LaceleafError) as e:
        call(staffed)
    assert e.value.code == code


def test_a_table_of_the_users_named_reviews_is_not_taken_over(staffed):
    b = staffed
    b.add_table("reviews", [{"restaurant": "x", "stars": 3}])
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.review("ex", "src:1.0", "correct")
    assert "rename it" in str(e.value)


def test_a_reviewers_new_verdict_on_a_carried_item_replaces_the_old_one(staffed):
    b = staffed
    b.review("ex", _item(b, "cat"), "correct", aspect="name", reviewer="ana")
    b.run(_people("board"), over="src", into="ex", columns=COLUMNS)
    b.review("ex", _item(b, "cat"), "incorrect", aspect="name", reviewer="ana")
    assert [(v[1], v[2]) for v in _state(b).values()] == [("incorrect", _item(b, "cat"))]
    b.review("ex", _item(b, "cat"), "cleared", aspect="name", reviewer="ana")
    assert _state(b) == {}   # the older correct verdict does not come back


def test_a_shared_value_never_moves_a_review_to_another_person(b):
    """Ann and Bob are both staff; after Ann's role changes, the one remaining staff row is Bob's, not Ann's."""
    b.add_table("src", [{"id": 1, "t": "ann bob"}], key="id")

    def roles(ann, bob):
        def people(row):
            return [{"name": "ann", "role": ann}, {"name": "bob", "role": bob}]
        people.__name__ = f"roles_{ann}_{bob}"
        return people

    b.run(roles("staff", "staff"), over="src", into="ex", columns=COLUMNS)
    b.review("ex", _item(b, "ann"), "correct", aspect="role", reviewer="ana")
    b.review("ex", _item(b, "bob"), "correct", aspect="role", reviewer="ben")
    b.run(roles("board", "staff"), over="src", into="ex", columns=COLUMNS)
    state = {k[2]: (v[0], v[2]) for k, v in _state(b).items()}
    assert state == {"ana": ("needs_recheck", None), "ben": ("carried", _item(b, "bob"))}   # bob's row is unchanged


def test_a_review_outside_its_sample_is_refused(staffed):
    b = staffed
    sample = b.review_sample("ex", 1, seed=3)
    [unit] = [r[0] for r in b.sql("SELECT unit FROM review_samples").fetchall()]
    other = next(u for u in ("src:1.0", "src:2.0", "src:3.0") if u != unit)
    with pytest.raises(laceleaf.LaceleafError, match="not in the review sample"):
        b.review("ex", other, "correct", sample=sample)


def test_check_reviews_refuses_into_and_saves_nothing(staffed):
    b = staffed
    b.review("ex", "src:2.0", "correct")
    with pytest.raises(laceleaf.LaceleafError, match="never saves"):
        b.check_reviews("ex", _people("x"), over="src", columns=COLUMNS, into="unexpected")
    assert "unexpected" not in b.names()


def test_check_reviews_refuses_failed_runs_and_missing_units(staffed):
    b = staffed
    b.review("ex", "src:2.0", "correct")
    b.review("ex", "src:3.0", "correct")

    def broken(row):
        raise RuntimeError("model down")

    with pytest.raises(laceleaf.LaceleafError, match="model down"):
        b.check_reviews("ex", broken, over="src", columns=COLUMNS)
    with pytest.raises(laceleaf.LaceleafError, match="does not contain"):
        b.check_reviews("ex", _people("staff"), over=b["src"].filter("id = 2"), columns=COLUMNS)


def test_recipe_layers_and_foreign_review_views_are_refused_before_writing(staffed):
    b = staffed
    b.save_view("ex_reviews", "SELECT id FROM src")
    with pytest.raises(laceleaf.LaceleafError, match="rename it"):
        b.review("ex", "src:2.0", "correct")
    assert "reviews" not in b.names()
    b.define("recipe", laceleaf.tool(columns=COLUMNS)(_people("staff")), over="src")
    b.refresh()
    with pytest.raises(laceleaf.LaceleafError, match="recipe layer"):
        b.review("recipe", "src:1.0", "correct")
    assert "reviews" not in b.names()


def test_an_empty_column_value_is_judged_as_that_column(b):
    b.add_table("src", [{"id": 1, "t": "x"}], key="id")

    def v(note, role):
        def tool(row):
            return [{"name": note, "role": role}]
        tool.__name__ = f"v_{role}"
        return tool

    b.run(v(None, "staff"), over="src", into="ex", columns=COLUMNS)
    b.review("ex", b.sql("SELECT unit_ref FROM ex").fetchone()[0], "correct", aspect="name")
    assert b.sql("SELECT seen FROM reviews").fetchone()[0] == "null"
    b.run(v(None, "board"), over="src", into="ex", columns=COLUMNS)
    assert b.sql("SELECT match FROM ex_reviews").fetchone()[0] == "carried"


def test_check_reviews_sees_points_and_timestamps_as_unchanged(b):
    import datetime as dt

    b.add_table("src", [{"id": 1}], key="id")
    when = dt.datetime(2024, 5, 1, 12, 30, tzinfo=dt.UTC)
    import pyarrow as pa

    cols = {"where": laceleaf.Point, "when": pa.timestamp("us", tz="UTC")}

    @laceleaf.tool(columns=cols)
    def placed(row):
        return [{"where": laceleaf.Point(40.7, -74.0), "when": when}]

    b.run(placed, over="src", into="ex")
    b.review("ex", "src:1.0", "correct")
    b.review("ex", b.sql("SELECT unit_ref FROM ex").fetchone()[0], "correct", aspect="where")
    assert [c["now"] for c in b.check_reviews("ex", placed, over="src")] == ["same", "same"]


def test_scorecard_shows_sample_strata_with_no_reviews_yet_and_saves_nothing(staffed):
    b = staffed
    sample = b.review_sample("ex", 3, seed=0)
    b.review("ex", "src:1.0", "correct", sample=sample)
    b.drop_view("ex_reviews")
    rows = {(r["state"], r["sample"]): (r["drawn"], r["reviewed"]) for r in b.scorecard("ex").to_records()}
    assert rows == {("done", sample): (2, 1), ("nothing_found", sample): (1, 0)}
    assert "ex_reviews" not in b.names()


def test_a_refused_drop_keeps_the_review_view(staffed):
    b = staffed
    b.review("ex", "src:2.0", "correct")
    b.save_view("names", "SELECT name FROM ex")
    with pytest.raises(laceleaf.LaceleafError):
        b.drop("ex")
    assert "ex_reviews" in b.names()


def test_a_sample_shows_on_the_scorecard_before_any_review(staffed):
    b = staffed
    sample = b.review_sample("ex", 3, seed=0)
    rows = {(r["state"], r["sample"]): (r["drawn"], r["reviewed"]) for r in b.scorecard("ex").to_records()}
    assert rows == {("done", sample): (2, 0), ("nothing_found", sample): (1, 0)}


def test_check_reviews_works_without_the_saved_view(staffed):
    b = staffed
    sample = b.review_sample("ex", 3, seed=0)
    b.review("ex", "src:3.0", "correct", sample=sample)
    b.drop_view("ex_reviews")
    assert [(c["unit"], c["now"]) for c in b.check_reviews("ex", _people("staff"), over="src", columns=COLUMNS)] == [("src:3.0", "same")]
    assert [c["unit"] for c in b.check_reviews("ex", _people("staff"), over="src", columns=COLUMNS, sample=sample)] == ["src:3.0"]


def test_a_cleared_verdict_stays_cleared_after_the_item_disappears(b):
    b.add_table("src", [{"id": 1, "t": "ann"}], key="id")

    def keyed(version):
        def tool(row):
            return [{"key": "k1", "name": row["t"], "role": ""}]
        tool.__name__ = f"keyed_{version}"
        return tool

    b.run(keyed(1), over="src", into="kx", columns=COLUMNS)
    first = b.sql("SELECT unit_ref FROM kx").fetchone()[0]
    b.review("kx", first, "incorrect", reviewer="A")
    b.run(keyed(2), over="src", into="kx", columns=COLUMNS)
    second = b.sql("SELECT unit_ref FROM kx").fetchone()[0]
    assert second != first
    b.review("kx", second, "cleared", reviewer="A")
    assert b.sql("SELECT count(*) FROM kx_reviews").fetchone()[0] == 0
    b.add_table("src", [{"id": 1, "t": "bea"}], key="id", mode="replace")
    b.run(keyed(2), over="src", into="kx", columns=COLUMNS)
    assert b.sql("SELECT count(*) FROM kx_reviews").fetchone()[0] == 0
    assert all(r["incorrect"] == 0 for r in b.scorecard("kx").to_records())


def test_a_drop_refused_for_a_status_dependent_keeps_the_review_view(staffed):
    b = staffed
    b.review("ex", "src:2.0", "correct")
    b.save_view("v_on_status", "SELECT * FROM ex_status")
    with pytest.raises(laceleaf.LaceleafError):
        b.drop("ex")
    assert "ex_reviews" in b.names()
