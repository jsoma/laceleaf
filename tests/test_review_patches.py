"""Review patches: export one bucket's verdicts as laceleaf-patch@1 and replay them into another."""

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
    assert patch["format"] == "laceleaf-patch@1"
    assert {(r["target"], r["verdict"]) for r in patch["reviews"]} == {
        (_ref(alice, "cat"), "incorrect"), (_ref(alice, "ann"), "correct"), ("src:3.0", "correct")}

    mine = _bucket(tmp_path / "mine.bucket")
    mine.review("ex", _ref(mine, "cat"), "correct", reviewer="soma")
    assert mine.apply_patch(json.loads(json.dumps(patch))) == {"applied": 3, "skipped": 0, "unmatched": []}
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
    assert mine.apply_patch(patch) == {"applied": 0, "skipped": 1, "unmatched": []}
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
    patch = {"format": "laceleaf-patch@1", "reviewer": "alice", "reviews": [
        {"layer": "ex", "target": "src:99.0", "verdict": "correct"},
        {"layer": "ex", "target": _ref(mine, "ann"), "verdict": "correct"},
    ]}
    result = mine.apply_patch(patch)
    assert result["applied"] == 1 and result["skipped"] == 0
    assert [(u["target"], u["reviewer"]) for u in result["unmatched"]] == [("src:99.0", "alice")]


@pytest.mark.parametrize("bad", [{}, {"format": "other", "reviews": []}, {"format": "laceleaf-patch@1"}])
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
    patch = {"format": "laceleaf-patch@1", "reviews": [{"layer": "ex", "target": "src:1.0", "verdict": "correct", "reviewer": "alice"}]}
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
])
def test_a_malformed_entry_refuses_the_whole_patch_before_writing(tmp_path, entry):
    mine = _bucket(tmp_path / "mine.bucket")
    good = {"layer": "ex", "target": _ref(mine, "ann"), "verdict": "correct", "reviewer": "alice"}
    with pytest.raises(laceleaf.LaceleafError) as e:
        mine.apply_patch({"format": "laceleaf-patch@1", "reviews": [good, entry]})
    assert e.value.code == "invalid_argument"
    assert "reviews" not in mine.names()
