"""Tests for `ran_at` (TIMESTAMPTZ, UTC) on layer status views, `b.status()`, and `project.status()`."""
from __future__ import annotations

import datetime
import time

import pr3_fakes as fakes
from conftest import make_pdf

import laceleaf


def _assert_utc_ts(value: object, low: datetime.datetime, high: datetime.datetime) -> datetime.datetime:
    assert isinstance(value, datetime.datetime), f"expected datetime, got {value!r}"
    assert value.tzinfo is not None, f"expected timezone-aware datetime, got {value!r}"
    utc_val = value.astimezone(datetime.UTC)
    # Allow small clock/microsecond slack around bounds
    assert low - datetime.timedelta(seconds=2) <= utc_val <= high + datetime.timedelta(seconds=2), (
        f"{utc_val!r} outside [{low!r}, {high!r}]"
    )
    return utc_val


@laceleaf.tool(columns={"out": str})
def outcome_tool(row, fail_ids=()):
    if row["id"] in fail_ids:
        raise RuntimeError(f"boom on {row['id']}")
    if row["val"] == "empty":
        return []
    return {"out": f"{row['val']}!"}


@laceleaf.tool(columns={"out": str})
def downstream_tool(row):
    return {"out": f"seen:{len(row.using['first'])}"}


@laceleaf.tool(columns={"summary": str}, input="selection")
def group_tool(selection):
    rows = list(selection)
    grp = rows[0]["grp"]
    if grp == "fail":
        raise RuntimeError("group boom")
    if grp == "empty":
        return []
    return {"summary": ",".join(sorted(r["val"] for r in rows))}


def test_status_ran_at_populated_across_outcomes_waiting_and_never_run(b):
    b.add_table(
        "items",
        [
            {"id": 1, "val": "alpha"},
            {"id": 2, "val": "empty"},
            {"id": 3, "val": "gamma"},
        ],
        key="id",
    )

    t0 = datetime.datetime.now(datetime.UTC)
    b["items"].run(outcome_tool(fail_ids=(3,)), into="first")
    t1 = datetime.datetime.now(datetime.UTC)

    status_rel = b["first_status"]
    col_types = dict(zip(status_rel.columns, map(str, status_rel.types), strict=True))
    assert col_types["ran_at"] == "TIMESTAMP WITH TIME ZONE"

    rows = {
        ref: (state, last_attempt, ran_at)
        for ref, state, last_attempt, ran_at in b.sql(
            "SELECT unit_ref, state, last_attempt, ran_at FROM first_status"
        ).fetchall()
    }
    assert len(rows) == 3
    by_state = {state: (ref, last_attempt, ran_at) for ref, (state, last_attempt, ran_at) in rows.items()}
    assert set(by_state) == {"done", "nothing_found", "failed"}
    done_ref, _, done_ran_at = by_state["done"]
    _assert_utc_ts(done_ran_at, t0, t1)
    _assert_utc_ts(by_state["nothing_found"][2], t0, t1)
    _assert_utc_ts(by_state["failed"][2], t0, t1)

    # Failed rerun keeping prior live results records the newer attempt's ran_at
    time.sleep(0.02)
    t2 = datetime.datetime.now(datetime.UTC)
    b["items"].filter("id = 1").run(outcome_tool(fail_ids=(1,)), into="first")
    t3 = datetime.datetime.now(datetime.UTC)
    state, last_attempt, failed_rerun_at = b.sql(
        "SELECT state, last_attempt, ran_at FROM first_status WHERE unit_ref = ?", [done_ref]
    ).fetchone()
    assert (state, last_attempt) == ("out_of_date", "failed")
    assert _assert_utc_ts(failed_rerun_at, t2, t3) > done_ran_at.astimezone(datetime.UTC)

    # Waiting row (downstream using `first`, where id=3 failed upstream) has ran_at = NULL
    b["items"].run(downstream_tool, into="second", using="first")
    second_rows = {
        state: ran_at
        for state, ran_at in b.sql("SELECT state, ran_at FROM second_status").fetchall()
    }
    assert "waiting" in second_rows
    assert second_rows["waiting"] is None
    assert second_rows["done"] is not None

    # Never-run out_of_date row (after updating id=2 so its new version .1 has never been executed)
    b.add_table("items", [{"id": 2, "val": "updated"}], key="id")
    ood_rows = b.sql(
        "SELECT unit_ref, state, ran_at FROM first_status WHERE state = 'out_of_date' AND unit_ref <> ?", [done_ref]
    ).fetchall()
    assert len(ood_rows) == 1
    assert ood_rows[0][0].endswith(".1")
    assert ood_rows[0][2] is None

    # Batch nothing_found fast path also records UTC ran_at
    @laceleaf.tool(columns={"out": str})
    def batch_empty(batch):
        return []

    tb0 = datetime.datetime.now(datetime.UTC)
    b["items"].run(batch_empty, into="batch_nf", batch=2)
    tb1 = datetime.datetime.now(datetime.UTC)
    batch_rows = b.sql("SELECT state, ran_at FROM batch_nf_status").fetchall()
    assert len(batch_rows) == 3
    for state, ran_at in batch_rows:
        assert state == "nothing_found"
        _assert_utc_ts(ran_at, tb0, tb1)


def test_least_recently_updated_query_workflow(b):
    b.add_table(
        "docs",
        [
            {"id": 1, "val": "one"},
            {"id": 2, "val": "two"},
            {"id": 3, "val": "three"},
        ],
        key="id",
    )

    # Run unit 1 first, then unit 2 later, then unit 3 later
    b["docs"].filter("id = 1").run(outcome_tool, into="out")
    time.sleep(0.02)
    b["docs"].filter("id = 2").run(outcome_tool, into="out")
    time.sleep(0.02)
    b["docs"].filter("id = 3").run(outcome_tool, into="out")

    # Update unit 3 so its new version (.1) is never-run out_of_date (ran_at IS NULL)
    b.add_table("docs", [{"id": 3, "val": "three_v2"}], key="id")

    ordered = b.sql(
        "SELECT unit_ref, state, ran_at FROM out_status ORDER BY ran_at ASC NULLS FIRST"
    ).fetchall()
    assert len(ordered) == 3
    # Never-run out_of_date unit comes first (NULLS FIRST), then unit 1 before unit 2
    assert ordered[0][1] == "out_of_date" and ordered[0][2] is None
    assert ordered[1][2] < ordered[2][2]
    ref_u1, ref_u2 = ordered[1][0], ordered[2][0]

    # Run the never-run unit 3, then update & rerun unit 1 so unit 2 becomes least recently updated
    time.sleep(0.02)
    b["docs"].filter("id = 3").run(outcome_tool, into="out")
    time.sleep(0.02)
    b.add_table("docs", [{"id": 1, "val": "one_v2"}], key="id")
    b["docs"].filter("id = 1").run(outcome_tool, into="out")

    oldest_ref = b.sql(
        "SELECT unit_ref FROM out_status ORDER BY ran_at ASC NULLS FIRST LIMIT 1"
    ).fetchone()[0]
    assert oldest_ref == ref_u2
    assert oldest_ref != ref_u1


def test_selection_grouped_layer_populates_ran_at(b):
    b.add_table(
        "items",
        [
            {"id": 1, "grp": "ok", "val": "a"},
            {"id": 2, "grp": "ok", "val": "b"},
            {"id": 3, "grp": "empty", "val": "c"},
            {"id": 4, "grp": "fail", "val": "d"},
        ],
        key="id",
    )

    t0 = datetime.datetime.now(datetime.UTC)
    b["items"].per("grp").run(group_tool, into="grouped")
    t1 = datetime.datetime.now(datetime.UTC)

    rel = b["grouped_status"]
    col_types = dict(zip(rel.columns, map(str, rel.types), strict=True))
    assert col_types["ran_at"] == "TIMESTAMP WITH TIME ZONE"

    rows = b.sql("SELECT state, ran_at FROM grouped_status").fetchall()
    by_state = {state: ran_at for state, ran_at in rows}
    assert set(by_state) == {"done", "nothing_found", "failed"}
    for ran_at in by_state.values():
        _assert_utc_ts(ran_at, t0, t1)

    # Persists across close / reopen
    root = b.store.root
    b.close()
    reopened = laceleaf.open(root)
    try:
        reopened_rows = dict(reopened.sql("SELECT state, ran_at FROM grouped_status").fetchall())
        assert reopened_rows == by_state
    finally:
        reopened.close()


def test_cold_vs_warm_recipe_status_parity_and_reopen_persistence(b, tmp_path):
    make_pdf(tmp_path / "a.pdf", 2)
    b.add_files("files", [tmp_path / "a.pdf"])
    b.format_views()
    fakes.CALLS.clear()

    alice = b.project("alice")
    alice.define("ocr", fakes.ocr(engine="rapidocr"), over=b.pages("pdfs"))

    cold_rel = alice["ocr_status"]
    cold_shape = [(c, str(t)) for c, t in zip(cold_rel.columns, cold_rel.types, strict=True)]
    assert cold_shape == [
        ("unit_ref", "VARCHAR"),
        ("state", "VARCHAR"),
        ("made_by", "VARCHAR"),
        ("message", "VARCHAR"),
        ("last_attempt", "VARCHAR"),
        ("code", "VARCHAR"),
        ("ran_at", "TIMESTAMP WITH TIME ZONE"),
        ("tokens_in", "BIGINT"),
        ("tokens_out", "BIGINT"),
        ("cost", "DOUBLE"),
        ("model", "VARCHAR"),
        ("settings", "VARCHAR"),
        ("file", "VARCHAR"),
        ("page", "BIGINT"),
    ]
    assert cold_rel.fetchall() == []

    t0 = datetime.datetime.now(datetime.UTC)
    alice["ocr"].refresh()
    t1 = datetime.datetime.now(datetime.UTC)

    warm_rel = alice["ocr_status"]
    warm_shape = [(c, str(t)) for c, t in zip(warm_rel.columns, warm_rel.types, strict=True)]
    assert warm_shape == cold_shape

    warm_rows = warm_rel.fetchall()
    assert len(warm_rows) == 2
    for row in warm_rows:
        _assert_utc_ts(row[warm_rel.columns.index("ran_at")], t0, t1)

    root = b.store.root
    b.close()
    reopened = laceleaf.open(root)
    try:
        reopened_rel = reopened.project("alice")["ocr_status"]
        reopened_shape = [(c, str(t)) for c, t in zip(reopened_rel.columns, reopened_rel.types, strict=True)]
        assert reopened_shape == cold_shape
        assert reopened_rel.fetchall() == warm_rows
    finally:
        reopened.close()


def test_session_cache_promotion_preserves_original_ran_at(b):
    b.add_table(
        "items",
        [
            {"id": 1, "val": "alpha"},
            {"id": 2, "val": "empty"},
        ],
        key="id",
    )

    calls: list[int] = []

    @laceleaf.tool(columns={"out": str})
    def echo(row):
        calls.append(row["id"])
        if row["val"] == "empty":
            return []
        return {"out": row["val"]}

    t_before_preview = datetime.datetime.now(datetime.UTC)
    preview = b["items"].run(echo)
    t_after_preview = datetime.datetime.now(datetime.UTC)
    assert preview.processed == 2
    assert sorted(calls) == [1, 2]

    time.sleep(0.05)

    promoted = b["items"].run(echo, into="notes")
    assert promoted.summary.processed == 0
    assert promoted.summary.reused == 2
    assert promoted.summary.reused_from_preview == 2
    assert sorted(calls) == [1, 2]

    promoted_rows = b.sql("SELECT unit_ref, state, ran_at FROM notes_status ORDER BY unit_ref").fetchall()
    assert {state for _, state, _ in promoted_rows} == {"done", "nothing_found"}
    for _, _, ran_at in promoted_rows:
        utc_ts = _assert_utc_ts(ran_at, t_before_preview, t_after_preview)
        assert t_before_preview <= utc_ts <= t_after_preview

    # Subsequent reuse of saved layer keeps ran_at unchanged
    time.sleep(0.05)
    reused = b["items"].run(echo, into="notes")
    assert reused.summary.processed == 0
    assert reused.summary.reused == 2
    after_reuse_rows = b.sql("SELECT unit_ref, state, ran_at FROM notes_status ORDER BY unit_ref").fetchall()
    assert after_reuse_rows == promoted_rows

    # Selection/grouped tool session-cache promotion also preserves original ran_at (done & nothing_found)
    b.add_table(
        "g_items",
        [
            {"id": 1, "grp": "ok", "val": "a"},
            {"id": 2, "grp": "empty", "val": "b"},
        ],
        key="id",
    )
    group_calls: list[str] = []

    @laceleaf.tool(columns={"summary": str}, input="selection")
    def group_echo(selection):
        rows = list(selection)
        grp = rows[0]["grp"]
        group_calls.append(grp)
        if grp == "empty":
            return []
        return {"summary": ",".join(r["val"] for r in rows)}

    tg_before = datetime.datetime.now(datetime.UTC)
    g_preview = b["g_items"].per("grp").run(group_echo)
    tg_after = datetime.datetime.now(datetime.UTC)
    assert g_preview.processed == 2
    assert sorted(group_calls) == ["empty", "ok"]

    time.sleep(0.05)

    g_promoted = b["g_items"].per("grp").run(group_echo, into="grouped_notes")
    assert g_promoted.summary.processed == 0
    assert g_promoted.summary.reused == 2
    assert g_promoted.summary.reused_from_preview == 2
    assert sorted(group_calls) == ["empty", "ok"]

    g_rows = b.sql("SELECT unit_ref, state, ran_at FROM grouped_notes_status ORDER BY unit_ref").fetchall()
    assert {state for _, state, _ in g_rows} == {"done", "nothing_found"}
    for _, _, ran_at in g_rows:
        utc_ts = _assert_utc_ts(ran_at, tg_before, tg_after)
        assert tg_before <= utc_ts <= tg_after

