"""Tests for Relation.filter(..., params=...) on offline buckets and chained temp-view lifetime."""
from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf.errors import LaceleafError


def _make_offline_bucket(tmp_path: Path) -> laceleaf.Bucket:
    b = laceleaf.open(tmp_path / "b", create=True, offline=True)
    b.add_table(
        "items",
        [
            {"id": 1, "cat": "a", "name": "alpha", "score": 10},
            {"id": 2, "cat": "a", "name": "beta", "score": 20},
            {"id": 3, "cat": "b", "name": "gamma", "score": 30},
            {"id": 4, "cat": "b", "name": "delta", "score": 40},
        ],
        key="id",
    )
    b.add_table(
        "tags",
        [
            {"id": 1, "tag": "red"},
            {"id": 2, "tag": "blue"},
            {"id": 3, "tag": "red"},
        ],
        key="id",
    )
    return b


def test_offline_filter_positional_and_named_params(tmp_path: Path) -> None:
    with _make_offline_bucket(tmp_path) as b:
        r_pos = b["items"].filter("cat = ? AND score >= ?", params=["a", 15])
        assert [row["name"] for row in r_pos.rows()] == ["beta"]

        r_named = b["items"].filter("cat = $c AND score < $s", params={"c": "b", "s": 35})
        assert [row["name"] for row in r_named.rows()] == ["gamma"]


def test_offline_filter_chained_with_gc_between_steps(tmp_path: Path) -> None:
    with _make_offline_bucket(tmp_path) as b:
        r1 = b["items"].filter("score >= ?", params=[20])
        r2 = r1.project("id, cat, name, score")
        r3 = r2.filter("cat = ?", params=["b"])
        r4 = r3.filter("name != ?", params=["delta"])
        del r1, r2, r3
        gc.collect()
        assert [row["name"] for row in r4.rows()] == ["gamma"]


def test_offline_filter_groupby_and_join_survive_gc(tmp_path: Path) -> None:
    with _make_offline_bucket(tmp_path) as b:
        r1 = b["items"].filter("score >= ?", params=[20])
        grp = r1.groupby("cat")
        del r1
        gc.collect()
        agg = grp.agg("count(*) AS n").order("cat")
        del grp
        gc.collect()
        assert agg.rows() == [{"cat": "a", "n": 1}, {"cat": "b", "n": 2}]

        left = b["items"].filter("score >= ?", params=[10])
        right = b["tags"].filter("tag = ?", params=["red"])
        joined = left.join(right, "id").order("id")
        del left, right
        gc.collect()
        assert [row["id"] for row in joined.rows()] == [1, 3]


def test_offline_for_inputs_and_grouped_run(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"label": str})
    def tag_row(row: Any) -> dict[str, Any]:
        return {"label": f"{row['cat']}:{row['name']}"}

    @laceleaf.tool(input="selection", columns={"n": int})
    def count_group(group: Any) -> dict[str, Any]:
        return {"n": len(group.rows)}

    with _make_offline_bucket(tmp_path) as b:
        layer = b["items"].run(tag_row, into="tagged")
        subset = b["items"].filter("cat = ?", params=["a"])
        matched = layer.for_inputs(subset).order("label")
        assert [row["label"] for row in matched.rows()] == ["a:alpha", "a:beta"]

        grouped = b["items"].filter("score >= ?", params=[20]).per("cat").run(count_group, into="counts")
        got = sorted((row["cat"], row["n"]) for row in grouped.rows())
        assert got == [("a", 1), ("b", 2)]


def test_offline_filter_error_scrubs_internal_name_and_unregisters(tmp_path: Path) -> None:
    with _make_offline_bucket(tmp_path) as b:
        base = b["items"]
        cur = base._con
        with pytest.raises(LaceleafError) as exc_info:
            base.filter("no_such_col = ?", params=[1])
        assert exc_info.value.code == "invalid_sql"
        assert "_laceleaf_filter_src" not in str(exc_info.value)

        leftover = cur.execute(
            "SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_laceleaf_filter_src_%'"
        ).fetchall()
        assert leftover == []


def test_offline_filter_unregisters_temp_view_after_gc(tmp_path: Path) -> None:
    with _make_offline_bucket(tmp_path) as b:
        base = b["items"]
        cur = base._con
        r1 = base.filter("score >= ?", params=[20])
        r2 = r1.filter("cat = ?", params=["b"])
        assert [row["id"] for row in r2.rows()] == [3, 4]

        active = cur.execute(
            "SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_laceleaf_filter_src_%'"
        ).fetchall()
        assert len(active) == 2

        del r1, r2
        gc.collect()
        leftover = cur.execute(
            "SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_laceleaf_filter_src_%'"
        ).fetchall()
        assert leftover == []


def test_offline_filter_cross_thread_gc_defers_unregister_safely(tmp_path: Path) -> None:
    with _make_offline_bucket(tmp_path) as b:
        base = b["items"]
        cur = base._con
        holder: list[Any] = [base.filter("score >= ?", params=[20])]
        assert len(holder[0].rows()) == 3

        def _drop_on_worker() -> None:
            holder.clear()
            gc.collect()

        t = threading.Thread(target=_drop_on_worker)
        t.start()
        t.join()

        # Next filter call on the owning thread drains deferred unregisters safely.
        r_next = base.filter("cat = ?", params=["a"])
        assert len(r_next.rows()) == 2
        active = cur.execute(
            "SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_laceleaf_filter_src_%'"
        ).fetchall()
        assert len(active) == 1
        del r_next
        gc.collect()
        leftover = cur.execute(
            "SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_laceleaf_filter_src_%'"
        ).fetchall()
        assert leftover == []
