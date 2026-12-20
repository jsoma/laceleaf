"""A selection's members hash in a stable order, so an unchanged multi-part source plans as reused."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import laceleaf


@laceleaf.tool(columns={"grp": str, "val": int})
def emit_rows(row: Any) -> dict[str, Any]:
    return {"grp": row["grp"], "val": row["val"]}


@laceleaf.tool(columns={"total": int}, input="selection")
def sum_group(sel: laceleaf.Selection) -> dict[str, Any]:
    return {"total": sum(r["val"] for r in sel)}


def _many_parts(bucket_dir: Path) -> None:
    with laceleaf.open(bucket_dir, create=True) as b:
        for batch in range(4):
            rows = [{"id": batch * 20 + i, "grp": f"g{i % 4}", "val": batch * 20 + i} for i in range(20)]
            b.add_table("raw", rows, key="id")
            if batch == 0:
                b.define("mid", emit_rows, over="raw")
            b.refresh()


def _overs(b: laceleaf.Bucket) -> dict[str, Any]:
    return {
        "recipe_name": "mid",
        "recipe_handle": b["mid"],
        "recipe_filtered": b["mid"].filter("val >= 0"),
        "recipe_sql": "SELECT * FROM mid WHERE val >= 0",
        "recipe_ordered": b["mid"].order("id"),
        "recipe_ordered_filtered": b["mid"].order("id").filter("val >= 0"),
        "subquery_order_only": "SELECT * FROM mid WHERE val >= (SELECT val FROM mid ORDER BY val LIMIT 1)",
        "layer_name": "raw",
    }


def test_group_by_over_unchanged_multi_part_sources_is_reused(tmp_path: Path) -> None:
    bucket_dir = tmp_path / "b"
    _many_parts(bucket_dir)
    with laceleaf.open(bucket_dir) as b:
        for label, over in _overs(b).items():
            b.run(sum_group, over=over, group_by="grp", into=f"sums_{label}")
    for _ in range(2):
        with laceleaf.open(bucket_dir) as b:
            for label, over in _overs(b).items():
                p = b.plan(sum_group, over=over, group_by="grp", into=f"sums_{label}")
                assert (label, p.to_run, p.reused) == (label, 0, 4), str(p)


def test_selection_members_keep_their_own_order_or_come_in_a_stable_one(tmp_path: Path) -> None:
    bucket_dir = tmp_path / "b"
    _many_parts(bucket_dir)
    seen: list[list[int]] = []

    @laceleaf.tool(columns={"n": int}, input="selection")
    def record(sel: laceleaf.Selection) -> dict[str, Any]:
        seen.append([int(r["val"]) for r in sel])
        return {"n": len(sel)}

    orders = []
    for _ in range(3):
        with laceleaf.open(bucket_dir) as b:
            seen.clear()
            b.run(record, over="mid", group_by="grp", reuse=False)
            orders.append(sorted(seen))
    assert orders[0] == orders[1] == orders[2]
    with laceleaf.open(bucket_dir) as b:
        seen.clear()
        b.run(record, over=b["mid"].order("id DESC"), group_by="grp", reuse=False)
        assert len(seen) == 4 and all(vals == sorted(vals, reverse=True) for vals in seen)
        seen.clear()
        b.run(record, over=b["mid"].order("id DESC").filter("val >= 0"), group_by="grp", reuse=False)
        assert len(seen) == 4 and all(vals == sorted(vals, reverse=True) for vals in seen)
        seen.clear()
        b.run(record, over="SELECT * FROM mid ORDER BY id", group_by="grp", reuse=False)
        assert len(seen) == 4 and all(vals == sorted(vals) for vals in seen)


def test_a_cte_named_in_any_case_keeps_its_order(tmp_path: Path) -> None:
    bucket_dir = tmp_path / "b"
    _many_parts(bucket_dir)
    seen: list[list[int]] = []

    @laceleaf.tool(columns={"n": int}, input="selection")
    def record(sel: laceleaf.Selection) -> dict[str, Any]:
        seen.append([int(r["val"]) for r in sel])
        return {"n": len(sel)}

    runs = []
    with laceleaf.open(bucket_dir) as b:
        for sql in ("WITH Ranked AS (SELECT * FROM mid ORDER BY id DESC) SELECT * FROM Ranked",
                    "WITH Ranked AS (SELECT * FROM mid ORDER BY id DESC) SELECT * FROM ranked",
                    "WITH ranked AS (SELECT * FROM mid ORDER BY id DESC) SELECT * FROM RANKED"):
            seen.clear()
            b.run(record, over=sql, group_by="grp", reuse=False)
            assert len(seen) == 4 and all(vals == sorted(vals, reverse=True) for vals in seen), sql
            runs.append(sorted(seen))
    assert runs[0] == runs[1] == runs[2]


def test_cte_names_fold_only_ascii_case_as_duckdb_does(tmp_path: Path) -> None:
    bucket_dir = tmp_path / "b"
    _many_parts(bucket_dir)
    seen: list[list[int]] = []

    @laceleaf.tool(columns={"n": int}, input="selection")
    def record(sel: laceleaf.Selection) -> dict[str, Any]:
        seen.append([int(r["val"]) for r in sel])
        return {"n": len(sel)}

    # "Ä" and "ä" are two CTEs to DuckDB: selecting from the unordered one must not borrow the other's ORDER BY.
    sql = 'WITH "ä" AS (SELECT * FROM mid), "Ä" AS (SELECT * FROM mid ORDER BY id DESC) SELECT * FROM "ä"'
    with laceleaf.open(bucket_dir) as b:
        b.run(record, over=sql, group_by="grp", into="x")
    for _ in range(2):
        with laceleaf.open(bucket_dir) as b:
            assert "4 reused" in str(b.plan(record, over=sql, group_by="grp", into="x"))
