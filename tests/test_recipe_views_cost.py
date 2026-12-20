"""A broken project recipe view fails on its own, and refresh cost stays linear in projects x stages."""
from collections import Counter

import pyarrow as pa
import pytest

import laceleaf
from laceleaf.core import bind as core_bind
from laceleaf.core import dep_cache as core_dep_cache
from laceleaf.core.engine import Core
from laceleaf.errors import LaceleafError
from laceleaf.pipeline import recipes


@laceleaf.tool(columns={"lead": str})
def lead(row):
    return {"lead": str(row["memo"])}


@laceleaf.tool(columns={"lead2": str})
def lead2(row):
    return {"lead2": "x"}


def _flagged(b):
    b.add_table("t", pa.table({"id": [1, 2], "memo": ["a", "b"], "flag": [1, 0]}), key="id")
    b.save_view("v", "SELECT * FROM t")
    desk = b.project("desk")
    desk.define("names", lead, over="v", where="flag = 1")
    desk.define("caps", lead2, over="SELECT * FROM names")
    b.project("news").define("names", lead, over="t")
    b.refresh()


def _raises_bad_sql(fn, *names):
    with pytest.raises(LaceleafError) as e:
        fn()
    assert e.value.code == "invalid_sql"
    for name in names:
        assert name in str(e.value)


def test_broken_project_view_raises_and_leaves_the_rest_usable(b):
    _flagged(b)
    assert b.sql("SELECT count(*) FROM desk.names").fetchall() == [(1,)]
    b.save_view("v", "SELECT id, memo, unit_ref FROM t")

    # Reading a broken stage returns its last published rows; other stages stay usable.
    assert len(b["desk.names"].rows()) == 1
    assert b.sql("SELECT count(*) FROM desk.names").fetchall() == [(1,)]
    assert b.sql("SELECT count(*) FROM desk.caps").fetchall() == [(1,)]
    assert b.sql("SELECT count(*) FROM news.names").fetchall() == [(2,)]
    assert b.sql("SELECT count(*) FROM news.names_status WHERE state = 'done'").fetchall() == [(2,)]

    # status() reports the broken stage failed with invalid_sql naming the missing column.
    rows = b.status().fetchall()
    assert sum(1 for r in rows if r[0] == "news.names" and r[2] == "done") == 2
    broken = [r for r in rows if r[0] == "desk.names"]
    assert len(broken) == 1
    assert (broken[0][2], broken[0][4]) == ("failed", "invalid_sql")
    assert "flag" in broken[0][3]
    desk_rows = {r[0]: r for r in b.project("desk").status().fetchall()}
    assert set(desk_rows) == {"names", "caps"}
    assert (desk_rows["names"][2], desk_rows["names"][4]) == ("failed", "invalid_sql")
    assert "flag" in desk_rows["names"][3]

    # plan() and refresh() raise naming the broken recipe and missing column.
    for op in (
        b.plan,
        lambda: b.plan("desk.names"),
        lambda: b.plan("desk.caps"),
        b.refresh,
        lambda: b.refresh("desk.names"),
    ):
        _raises_bad_sql(op, "desk.names", "flag")

    with laceleaf.open(b.path) as reopened:
        assert reopened.sql("SELECT count(*) FROM desk.names").fetchall() == [(1,)]
        assert reopened.sql("SELECT count(*) FROM news.names").fetchall() == [(2,)]
        _raises_bad_sql(lambda: reopened.plan("desk.names"), "desk.names", "flag")

    b.save_view("v", "SELECT * FROM t")
    assert b.sql("SELECT count(*) FROM desk.names").fetchall() == [(1,)]
    assert b.sql("SELECT count(*) FROM desk.caps").fetchall() == [(1,)]
    assert {r[2] for r in b.status().fetchall() if r[0].startswith("desk.")} == {"done"}


def test_broken_root_recipe_view_raises_and_status_survives(b):
    b.add_table("t", pa.table({"id": [1, 2], "memo": ["a", "b"], "flag": [1, 0]}), key="id")
    b.save_view("v", "SELECT * FROM t")
    b.define("names", lead, over="v", where="flag = 1")
    b.refresh()
    b.save_view("v", "SELECT id, memo, unit_ref FROM t")

    assert len(b["names"].rows()) == 1
    assert b.sql("SELECT count(*) FROM names").fetchall() == [(1,)]
    broken = [r for r in b.status().fetchall() if r[0] == "names"]
    assert len(broken) == 1
    assert (broken[0][2], broken[0][4]) == ("failed", "invalid_sql")
    assert "flag" in broken[0][3]
    _raises_bad_sql(b.plan, "names", "flag")
    _raises_bad_sql(b.refresh, "names", "flag")

    b.save_view("v", "SELECT * FROM t")
    assert len(b["names"].rows()) == 1
    assert b.sql("SELECT count(*) FROM names").fetchall() == [(1,)]
    assert [(r[0], r[2]) for r in b.status().fetchall() if r[0] == "names"] == [("names", "done")]


# ---- refresh cost, as counts --------------------------------------------------------------------------------

@pytest.fixture
def counts(monkeypatch):
    seen: Counter = Counter()

    def wrap(mod, attr, key):
        orig = getattr(mod, attr)

        def counted(*a, **k):
            seen[key] += 1
            return orig(*a, **k)
        monkeypatch.setattr(mod, attr, counted)

    wrap(recipes, "digest", "digest")
    wrap(core_bind, "_bind_relation_view", "bind_view")
    wrap(core_bind, "bind_connection", "bind_conn")
    wrap(core_dep_cache, "new_dep_con", "new_dep_con")
    wrap(laceleaf.core.engine, "new_dep_con", "new_dep_con")
    wrap(core_dep_cache, "sync_dep_stubs", "dep_stubs")
    wrap(Core, "save_view", "save_view")
    return seen


def _chains(b, n_projects, n_stages):
    b.add_table("t", pa.table({"id": list(range(5)), "memo": ["a"] * 5}), key="id")
    for p in range(n_projects):
        pr = b.project(f"p{p}")
        pr.define("s0", lead, over="t")
        for k in range(1, n_stages):
            pr.define(f"s{k}", lead2, over=f"SELECT * FROM s{k - 1}")


def test_one_digest_per_binding_per_operation(b, counts):
    _chains(b, 3, 4)
    b.refresh()
    counts.clear()
    b.plan()
    assert counts["digest"] == 12
    counts.clear()
    b.status().fetchall()
    assert counts["digest"] == 0


def test_unchanged_views_are_not_recreated_and_the_mirror_is_kept(b, counts):
    _chains(b, 3, 4)
    b.refresh()
    # Warm both the bucket SQL handle and the core warm read cursor on the settled revision.
    assert b.sql("SELECT count(*) FROM p0.s3").fetchall() == [(5,)]
    with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
        assert con.execute("SELECT count(*) FROM p0.s3").fetchall() == [(5,)]
    counts.clear()
    for proj in ("p0", "p1", "p2"):
        assert b.sql(f"SELECT count(*) FROM {proj}.s3").fetchall() == [(5,)]
    with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
        assert con.execute("SELECT count(*) FROM p2.s3").fetchall() == [(5,)]
    with recipes.writing(b):
        pass
    assert counts["bind_view"] == 0
    assert counts["bind_conn"] == 0
    assert counts["save_view"] == 0
    assert counts["new_dep_con"] == 0


def test_refresh_cost_is_linear_in_stages(tmp_path, counts):
    def refresh_counts(n_projects, n_stages):
        bucket = laceleaf.open(tmp_path / f"b{n_projects}", create=True)
        _chains(bucket, n_projects, n_stages)
        counts.clear()
        bucket.refresh()
        bucket.close()
        return dict(counts)

    # Every project's chain shares the same 3 layers: the warm dependency connection is reused across the
    # refresh, and view saves / connection binds / stub syncs scale linearly with projects x stages.
    small, large = refresh_counts(2, 3), refresh_counts(4, 3)
    assert small.get("new_dep_con", 0) == 0 and large.get("new_dep_con", 0) == 0
    assert large["save_view"] <= 2.5 * small["save_view"], (small, large)
    assert large["bind_conn"] <= 2.5 * small["bind_conn"], (small, large)
    assert large["dep_stubs"] <= 2.5 * small["dep_stubs"], (small, large)


def test_broken_project_view_keeps_shadowing_the_ancestors_name(b):
    _flagged(b)
    b.define("names", lead2, over="t")
    b.refresh()
    desk = b.project("desk")
    before = desk.sql("SELECT * FROM names")
    assert "lead" in before.columns and len(before.fetchall()) == 1

    b.save_view("v", "SELECT id, memo, unit_ref FROM t")
    # Desk's broken stage view keeps shadowing root's `names` with its last published rows.
    during = desk.sql("SELECT * FROM names")
    assert "lead" in during.columns and len(during.fetchall()) == 1
    assert len(desk.sql("SELECT * FROM main.names").fetchall()) == 2
    assert b.sql("SELECT count(*) FROM news.names").fetchall() == [(2,)]
    assert {r[0] for r in b.status().fetchall() if r[2] == "failed"} == {"desk.names"}
    assert {(r[0], r[2], r[4]) for r in desk.status().fetchall() if r[0] == "names"} == {
        ("names", "failed", "invalid_sql")
    }
    _raises_bad_sql(desk.plan, "desk.names", "flag")
    _raises_bad_sql(desk.refresh, "desk.names", "flag")

    b.save_view("v", "SELECT * FROM t")
    after = desk.sql("SELECT * FROM names")
    assert "lead" in after.columns and len(after.fetchall()) == 1
    assert {(r[0], r[2]) for r in desk.status().fetchall() if r[0] == "names"} == {("names", "done")}


def test_view_sync_is_skipped_until_the_relations_or_attachments_change(b, monkeypatch):
    _flagged(b)
    calls = Counter()
    real = recipes._sync_views

    def spy(ctx, tx):
        calls["sync"] += 1
        return real(ctx, tx)

    monkeypatch.setattr(recipes, "_sync_views", spy)
    b.refresh()
    assert calls["sync"] == 0
    b.project("desk").define("extra", lead2, over="SELECT * FROM names")
    b.refresh()
    assert calls["sync"] >= 1
    assert b.sql("SELECT lead2 FROM desk.extra").fetchall() == [("x",)]
    calls.clear()
    b.refresh()
    assert calls["sync"] == 0
