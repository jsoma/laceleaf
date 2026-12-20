"""Review patches: export one bucket's verdicts and table edits as laceleaf-patch@2 and replay them into another."""

import json

import pytest

import laceleaf


def _people(row):
    return [{"name": w} for w in row["t"].split()]


def _bucket(path):
    b = laceleaf.open(path, create=True)
    b.add_table("src", [{"id": 1, "t": "ann bob"}, {"id": 2, "t": "cat"}, {"id": 3, "t": ""}], key="id")
    b.run(_people, over="src", into="ex", columns={"name": str})
    return b


def _ref(b, name):
    return b.sql("SELECT unit_ref FROM ex WHERE name = ?", params=[name]).fetchone()[0]


def test_a_peers_patch_lands_beside_my_verdicts_and_disagreement_is_disputed(tmp_path):
    alice = _bucket(tmp_path / "alice.bucket")
    alice.review("ex", _ref(alice, "cat"), "incorrect", note="cat is a pet", reviewer="alice")
    alice.review("ex", _ref(alice, "ann"), "correct", reviewer="alice")
    alice.review("ex", "src:3.0", "correct", reviewer="alice")
    patch = alice.export_reviews(reviewer="alice")
    assert patch["format"] == "laceleaf-patch@2"
    assert {(r["target"], r["verdict"]) for r in patch["reviews"]} == {
        (_ref(alice, "cat"), "incorrect"), (_ref(alice, "ann"), "correct"), ("src:3.0", "correct")}

    mine = _bucket(tmp_path / "mine.bucket")
    mine.review("ex", _ref(mine, "cat"), "correct", reviewer="soma")
    assert mine.apply_patch(json.loads(json.dumps(patch))) == {"applied": 3, "skipped": 0, "unmatched": [], "conflicts": []}
    outcome = dict(mine.sql("SELECT reviewer, outcome FROM ex_reviews WHERE unit = 'src:2.0'").fetchall())
    assert outcome == {"soma": "disputed", "alice": "disputed"}
    note = mine.sql("SELECT note FROM ex_reviews WHERE reviewer = 'alice' AND unit = 'src:2.0'").fetchone()[0]
    assert note == "cat is a pet"


def test_applying_the_same_patch_again_changes_nothing(tmp_path):
    alice = _bucket(tmp_path / "alice.bucket")
    alice.review("ex", _ref(alice, "bob"), "correct", reviewer="alice")
    patch = alice.export_reviews()
    mine = _bucket(tmp_path / "mine.bucket")
    assert mine.apply_patch(patch)["applied"] == 1
    before = mine.sql("SELECT count(*) FROM reviews").fetchone()[0]
    assert mine.apply_patch(patch) == {"applied": 0, "skipped": 1, "unmatched": [], "conflicts": []}
    assert mine.sql("SELECT count(*) FROM reviews").fetchone()[0] == before


def test_only_the_latest_verdict_per_reviewer_is_exported_and_a_cleared_verdict_travels(tmp_path):
    alice = _bucket(tmp_path / "alice.bucket")
    bob = _ref(alice, "bob")
    alice.review("ex", bob, "correct", reviewer="alice")
    alice.review("ex", bob, "cleared", reviewer="alice")
    assert [r["verdict"] for r in alice.export_reviews()["reviews"]] == ["cleared"]

    mine = _bucket(tmp_path / "mine.bucket")
    mine.review("ex", _ref(mine, "bob"), "correct", reviewer="alice")
    assert mine.sql("SELECT verdict FROM ex_reviews WHERE reviewer = 'alice'").fetchall() == [("correct",)]
    assert mine.apply_patch(alice.export_reviews())["applied"] == 1
    assert mine.sql("SELECT verdict FROM ex_reviews WHERE reviewer = 'alice'").fetchall() == []


def test_a_patch_file_round_trips_and_keeps_when_each_review_was_made(tmp_path):
    alice = _bucket(tmp_path / "alice.bucket")
    alice.review("ex", _ref(alice, "cat"), "uncertain", aspect="name", reviewer="alice")
    patch = alice.export_reviews()
    path = tmp_path / "alice.laceleaf-patch.json"
    path.write_text(json.dumps(patch), encoding="utf-8")

    mine = _bucket(tmp_path / "mine.bucket")
    assert mine.apply_patch(path)["applied"] == 1
    got = mine.sql("SELECT aspect, verdict, reviewed_at FROM reviews").fetchone()
    assert got == ("name", "uncertain", patch["reviews"][0]["reviewed_at"])


def test_targets_this_bucket_lacks_are_reported_not_fatal(tmp_path):
    mine = _bucket(tmp_path / "mine.bucket")
    patch = {"format": "laceleaf-patch@2", "reviewer": "alice", "reviews": [
        {"layer": "ex", "target": "src:99.0", "verdict": "correct"},
        {"layer": "ex", "target": _ref(mine, "ann"), "verdict": "correct"},
    ]}
    result = mine.apply_patch(patch)
    assert result["applied"] == 1 and result["skipped"] == 0
    assert [(u["target"], u["reviewer"]) for u in result["unmatched"]] == [("src:99.0", "alice")]


@pytest.mark.parametrize("bad", [{}, {"format": "other", "reviews": []}, {"format": "laceleaf-patch@2"}])
def test_something_that_is_not_a_patch_is_refused(tmp_path, bad):
    mine = _bucket(tmp_path / "mine.bucket")
    with pytest.raises(laceleaf.LaceleafError) as e:
        mine.apply_patch(bad)
    assert e.value.code == "invalid_argument"


def _staff(role):
    def people(row):
        return [{"name": w, "role": role} for w in row["t"].split()]
    people.__name__ = f"people_{role}"
    return people


def _rerun_bucket(path, role):
    b = laceleaf.open(path, create=True)
    b.add_table("src", [{"id": 1, "t": "ann bob"}, {"id": 2, "t": "cat"}, {"id": 3, "t": ""}], key="id")
    b.run(_staff(role), over="src", into="ex", columns={"name": str, "role": str})
    return b


def test_a_carried_item_exports_once_after_its_verdict_changes(tmp_path):
    b = _rerun_bucket(tmp_path / "a.bucket", "staff")
    b.review("ex", _ref(b, "cat"), "correct", aspect="name", reviewer="alice")
    b.run(_staff("board"), over="src", into="ex", columns={"name": str, "role": str})
    b.review("ex", _ref(b, "cat"), "incorrect", aspect="name", reviewer="alice")
    assert [(r["target"], r["verdict"]) for r in b.export_reviews()["reviews"]] == [(_ref(b, "cat"), "incorrect")]
    b.review("ex", _ref(b, "cat"), "cleared", aspect="name", reviewer="alice")
    assert [r["verdict"] for r in b.export_reviews()["reviews"]] == ["cleared"]


def test_reconfirming_a_unit_that_needs_a_recheck_is_applied(tmp_path):
    mine = _rerun_bucket(tmp_path / "mine.bucket", "staff")
    mine.review("ex", "src:1.0", "correct", reviewer="alice")
    mine.run(_staff("board"), over="src", into="ex", columns={"name": str, "role": str})
    assert mine.sql("SELECT match FROM ex_reviews").fetchall() == [("needs_recheck",)]
    patch = {"format": "laceleaf-patch@2", "reviews": [{"layer": "ex", "target": "src:1.0", "verdict": "correct", "reviewer": "alice"}]}
    assert mine.apply_patch(patch)["applied"] == 1
    assert mine.sql("SELECT match FROM ex_reviews").fetchall() == [("current",)]


@pytest.mark.parametrize("entry", [
    {"layer": "ex", "target": "", "verdict": "correct"},
    {"layer": "ex", "target": 123, "verdict": "correct"},
    {"layer": "ex", "target": "src:1.0", "verdict": "fine"},
    {"layer": "ex", "target": "src:1.0", "verdict": "ok"},
    {"layer": "ex", "target": "src:1.0", "verdict": "wrong"},
    {"layer": "ex", "target": "src:1.0", "verdict": "unsure"},
    {"layer": "ex", "target": "src:1.0", "verdict": "retracted"},
    {"layer": "ex", "target": "src:1.0", "verdict": "correct", "reviewed_at": 1766000000000},
    {"layer": "ex", "target": "src:1.0", "verdict": "correct", "aspect": 0},
    {"layer": "ex", "target": "src:1.0", "verdict": "correct", "note": False},
    {"layer": "ex", "target": "src:1.0", "verdict": "correct", "reviewer": []},
])
def test_a_malformed_entry_refuses_the_whole_patch_before_writing(tmp_path, entry):
    mine = _bucket(tmp_path / "mine.bucket")
    good = {"layer": "ex", "target": _ref(mine, "ann"), "verdict": "correct", "reviewer": "alice"}
    with pytest.raises(laceleaf.LaceleafError) as e:
        mine.apply_patch({"format": "laceleaf-patch@2", "reviews": [good, entry]})
    assert e.value.code == "invalid_argument"
    assert "reviews" not in mine.names()


def _people_table(b):
    b.add_table("people", [{"id": "p1", "name": "Ann"}, {"id": "p2", "name": "Bo"}], key="id")
    return {r["id"]: r["unit_ref"] for r in b["people"].rows()}


def _edit(rows=(), delete_keys=(), expected=(), partial=False, table="people", key=("id",)):
    return {"table": table, "key": list(key), "rows": list(rows), "partial": partial, "delete_keys": list(delete_keys),
            "expected_unit_refs": [list(p) for p in expected], "reviewer": "sam", "edited_at": "2026-12-20T12:00:00Z"}


def _patch(edits=(), reviews=()):
    return {"format": "laceleaf-patch@2", "reviewer": "sam", "edits": list(edits), "reviews": list(reviews)}


def test_table_edits_insert_change_and_delete_and_applying_again_changes_nothing(tmp_path):
    b = _bucket(tmp_path / "b.bucket")
    refs = _people_table(b)
    b.add_table("labels", [{"page": 7, "code": "old", "label": "old"}], key=["page", "code"])
    patch = _patch([
        _edit([{"id": "p1", "name": "Ann Lee"}, {"id": "p3", "name": "Cy"}], ["p2"],
              [("p1", refs["p1"]), ("p3", None), ("p2", refs["p2"])]),
        _edit([{"page": 7, "code": "007", "label": "Café"}], [[7, "old"]], [([7, "007"], None), ([7, "old"], "labels:1.0")],
              table="labels", key=("page", "code")) | {"extra": {"kept": True}},
    ])
    assert b.apply_patch(json.loads(json.dumps(patch))) == {"applied": 5, "skipped": 0, "unmatched": [], "conflicts": []}
    assert sorted(b.sql("SELECT id, name FROM people").fetchall()) == [("p1", "Ann Lee"), ("p3", "Cy")]
    assert b.sql("SELECT page, code, label FROM labels").fetchall() == [(7, "007", "Café")]
    assert b.apply_patch(patch) == {"applied": 0, "skipped": 5, "unmatched": [], "conflicts": []}


def test_a_changed_row_is_a_conflict_and_the_other_keys_still_apply(tmp_path):
    b = _bucket(tmp_path / "b.bucket")
    refs = _people_table(b)
    b.add_table("people", [{"id": "p2", "name": "Bob"}], key="id")
    b.add_table("people", [{"id": "p4", "name": "Di"}], key="id")
    patch = _patch([_edit([{"id": "p1", "name": "Ann Lee"}, {"id": "p2", "name": "Bo Diaz"}, {"id": "p4", "name": "Dee"}],
                          expected=[("p1", refs["p1"]), ("p2", refs["p2"]), ("p4", None)])])
    result = b.apply_patch(patch)
    assert result["applied"] == 1
    assert [(c["key"], c["expected_unit_ref"], c["current_row"]["name"], c["proposed_row"]["name"], c["reviewer"])
            for c in result["conflicts"]] == [("p2", refs["p2"], "Bob", "Bo Diaz", "sam"), ("p4", None, "Di", "Dee", "sam")]
    assert sorted(b.sql("SELECT id, name FROM people").fetchall()) == [("p1", "Ann Lee"), ("p2", "Bob"), ("p4", "Di")]


def test_a_partial_edit_changes_only_its_columns_and_is_skipped_once_there(tmp_path):
    b = _bucket(tmp_path / "b.bucket")
    b.add_table("people", [{"id": "p1", "name": "Ann", "desk": "metro"}], key="id")
    ref = b["people"].rows()[0]["unit_ref"]
    patch = _patch([_edit([{"id": "p1", "name": "Ann Lee"}], expected=[("p1", ref)], partial=True)])
    assert b.apply_patch(patch)["applied"] == 1
    assert b.sql("SELECT name, desk FROM people").fetchall() == [("Ann Lee", "metro")]
    assert b.apply_patch(patch)["skipped"] == 1


def test_dry_run_reports_without_writing(tmp_path):
    alice = _bucket(tmp_path / "alice.bucket")
    alice.review("ex", _ref(alice, "ann"), "correct", reviewer="alice")
    mine = _bucket(tmp_path / "mine.bucket")
    refs = _people_table(mine)
    patch = alice.export_reviews() | {"edits": [_edit([{"id": "p1", "name": "Ann Lee"}], expected=[("p1", refs["p1"])])]}
    assert mine.apply_patch(patch, dry_run=True) == {"applied": 2, "skipped": 0, "unmatched": [], "conflicts": []}
    assert "reviews" not in mine.names()
    assert mine.sql("SELECT name FROM people WHERE id = 'p1'").fetchone() == ("Ann",)
    assert mine.apply_patch(patch)["applied"] == 2


def test_a_unit_review_whose_results_changed_since_needs_a_recheck_as_if_made_here(tmp_path):
    alice = _rerun_bucket(tmp_path / "alice.bucket", "staff")
    alice.review("ex", "src:1.0", "correct", reviewer="alice")
    alice.review("ex", "src:3.0", "correct", reviewer="alice")
    patch = alice.export_reviews()
    assert {r["target"]: r["expected_results_sig"] for r in patch["reviews"]}["src:3.0"] == ""

    mine = _rerun_bucket(tmp_path / "mine.bucket", "staff")
    mine.review("ex", "src:1.0", "correct", reviewer="soma")
    mine.run(_staff("board"), over="src", into="ex", columns={"name": str, "role": str})
    assert mine.apply_patch(patch)["applied"] == 2
    got = mine.sql("SELECT unit, reviewer, match FROM ex_reviews ORDER BY unit, reviewer").fetchall()
    assert got == [("src:1.0", "alice", "needs_recheck"), ("src:1.0", "soma", "needs_recheck"), ("src:3.0", "alice", "current")]
    before = mine.sql("SELECT count(*) FROM reviews").fetchone()[0]
    assert mine.apply_patch(patch) == {"applied": 0, "skipped": 2, "unmatched": [], "conflicts": []}
    assert mine.sql("SELECT count(*) FROM reviews").fetchone()[0] == before


def test_an_edit_to_a_table_this_bucket_lacks_creates_it_as_a_live_save_would(tmp_path):
    b = _bucket(tmp_path / "b.bucket")
    patch = _patch([_edit([{"id": "p1", "name": "Ann"}], expected=[("p1", None)])])
    assert b.apply_patch(patch, dry_run=True)["applied"] == 1 and "people" not in b.names()
    assert b.apply_patch(patch) == {"applied": 1, "skipped": 0, "unmatched": [], "conflicts": []}
    assert b.sql("SELECT id, name FROM people").fetchall() == [("p1", "Ann")]
    assert b.apply_patch(patch)["skipped"] == 1


def test_an_edit_to_a_relation_that_is_not_a_keyed_table_is_reported_not_fatal(tmp_path):
    b = _bucket(tmp_path / "b.bucket")
    result = b.apply_patch(_patch([_edit([{"id": "p1", "name": "Ann"}], expected=[("p1", None)], table="ex")]))
    assert result["applied"] == 0 and [u["table"] for u in result["unmatched"]] == ["ex"]


@pytest.mark.parametrize("edit", [
    {"table": "people", "key": [], "rows": []},
    {"table": "people", "key": ["id"], "rows": [{"name": "no key"}]},
    {"table": "people", "key": ["id"], "rows": "p1"},
    {"table": "", "key": ["id"]},
    {"table": "people", "key": ["id"], "rows": [{"id": "p2", "name": "B"}], "delete_keys": ["p2"]},
    {"table": "people", "key": ["id"], "delete_keys": ["p2", "p2"]},
    {"table": "people", "key": ["id"], "rows": [{"id": ["x"], "name": "B"}]},
    {"table": "people", "key": ["id"], "rows": [], "reviewer": 0},
])
def test_a_malformed_edit_refuses_the_whole_patch_before_writing(tmp_path, edit):
    b = _bucket(tmp_path / "b.bucket")
    _people_table(b)
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.apply_patch(_patch([_edit([{"id": "p1", "name": "X"}], expected=[("p1", None)]), edit]))
    assert e.value.code == "invalid_argument"
    assert b.sql("SELECT name FROM people WHERE id = 'p1'").fetchone() == ("Ann",)


def _names(found):
    def names(row):
        return [{"name": n} for n in found] if row["id"] == 3 else [{"name": w} for w in row["t"].split()]
    names.__name__ = "names_" + "_".join(found or ["none"])
    return names


def test_a_stale_imported_unit_review_checks_previews_against_what_the_reviewer_saw(tmp_path):
    alice = laceleaf.open(tmp_path / "alice.bucket", create=True)
    alice.add_table("src", [{"id": 3, "t": ""}], key="id")
    alice.run(_names([]), over="src", into="ex", columns={"name": str})
    alice.review("ex", "src:1.0", "correct", reviewer="alice")
    patch = alice.export_reviews()

    mine = laceleaf.open(tmp_path / "mine.bucket", create=True)
    mine.add_table("src", [{"id": 3, "t": ""}], key="id")
    mine.run(_names([]), over="src", into="ex", columns={"name": str})
    mine.review("ex", "src:1.0", "correct", reviewer="soma")
    mine.run(_names(["Ann", "Bob"]), over="src", into="ex", columns={"name": str})
    assert mine.apply_patch(patch)["applied"] == 1
    mine.run(_names([]), over="src", into="ex", columns={"name": str})
    assert {m for _, m in mine.sql("SELECT reviewer, match FROM ex_reviews").fetchall()} <= {"current", "carried"}

    for found, now in (([], "same"), (["Ann", "Bob"], "changed")):
        checked = mine.check_reviews("ex", laceleaf.tool(columns={"name": str})(_names(found)), over="src")
        assert {c["reviewer"]: c["now"] for c in checked} == {"alice": now, "soma": now}


def test_dry_run_reports_what_a_real_apply_would_for_a_review_outside_its_sample(tmp_path):
    mine = _bucket(tmp_path / "mine.bucket")
    patch = _patch(reviews=[{"layer": "ex", "target": "src:1.0", "verdict": "correct", "sample": "missing"},
                            {"layer": "ex", "target": _ref(mine, "ann"), "verdict": "correct", "sample": "missing"}])
    dry = mine.apply_patch(patch, dry_run=True)
    real = mine.apply_patch(patch)
    assert dry == real and real["applied"] == 0 and len(real["unmatched"]) == 2
