"""Grouped selection calls read their members in a few queries, whatever the number of groups."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pytest

import laceleaf
from laceleaf import LaceleafError


@laceleaf.tool(columns={"grp": str, "val": int, "text": str})
def emit(row: Any) -> dict[str, Any]:
    return {"grp": row["grp"], "val": row["val"], "text": f"value {row['val']}"}


class _Seen:
    """Members each call saw (not a plain container, so tool fingerprinting ignores it)."""

    def __init__(self) -> None:
        self.calls: dict[Any, list[int]] = {}


SEEN = _Seen()


@laceleaf.tool(columns={"n": int}, input="selection")
def record(sel: laceleaf.Selection) -> dict[str, Any]:
    rows = list(sel)
    SEEN.calls[sel.group_key] = [int(r["val"]) for r in rows]
    return {"n": len(rows), "cite": rows[0].cite(field="text", start=0, end=5)}


def _bucket(path: Path, sizes: list[int]) -> laceleaf.Bucket:
    b = laceleaf.open(path, create=True)
    rows, at = [], 0
    for g, size in enumerate(sizes):
        for _ in range(size):
            rows.append({"id": at, "grp": f"g{g:03d}", "val": (at * 7919) % 1000})
            at += 1
    b.add_table("raw", rows, key="id")
    b.define("mid", emit, over="raw")
    b.refresh("mid")
    return b


def _reads_during_refresh(monkeypatch: pytest.MonkeyPatch, b: laceleaf.Bucket, name: str) -> int:
    count = 0
    original = duckdb.DuckDBPyRelation.to_arrow_reader

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal count
        count += 1
        return original(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(duckdb.DuckDBPyRelation, "to_arrow_reader", counting)
        out = b.refresh(name)
    assert out[name].summary.failed == 0
    return count


def test_streamed_reads_do_not_grow_with_the_number_of_groups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    counts = {}
    for groups in (4, 40):
        with _bucket(tmp_path / f"b{groups}", [3] * groups) as b:
            b.define("sums", record, over="mid", group_by="grp")
            counts[groups] = _reads_during_refresh(monkeypatch, b, "sums")
            assert b.sql("SELECT count(*) FROM sums").fetchone() == (groups,)
    assert counts[40] - counts[4] < 4, counts


def _expected(b: laceleaf.Bucket) -> dict[str, list[int]]:
    want: dict[str, list[int]] = {}
    for grp, val in b.sql("SELECT grp, val FROM mid").fetchall():
        want.setdefault(grp, []).append(val)
    return want


@pytest.mark.parametrize("window", [None, 5])
def test_members_and_their_order_across_read_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: int | None
) -> None:
    """Groups larger than a read window stream on their own; the rest are read a window at a time."""
    if window is not None:
        monkeypatch.setattr("laceleaf.pipeline.run._WINDOW_ROWS", window, raising=False)
    sizes = [3, 2, 7, 1, 5, 6, 2, 2, 9, 1]
    SEEN.calls.clear()
    with _bucket(tmp_path / "b", sizes) as b:
        b.define("sums", record, over="SELECT * FROM mid ORDER BY val DESC", group_by="grp")
        out = b.refresh("sums")
        assert out["sums"].summary.processed == len(sizes)
        want = {g: sorted(v, reverse=True) for g, v in _expected(b).items()}
        assert SEEN.calls == want
        assert dict(b.sql("SELECT grp, n FROM sums").fetchall()) == {g: len(v) for g, v in want.items()}
        p = b.plan("sums")
        assert (p["sums"].to_run, p["sums"].reused) == (0, len(sizes))
        refs = sorted(r for r, in b.sql("SELECT unit_ref FROM sums_status").fetchall())

    SEEN.calls.clear()
    with laceleaf.open(tmp_path / "b") as b:   # rerunning every group gives the same group refs
        b.run(record, over=b["mid"].order("val DESC"), group_by="grp", into="again", reuse=False)
        assert SEEN.calls == want
        assert sorted(r for r, in b.sql("SELECT unit_ref FROM again_status").fetchall()) == refs


def test_group_column_in_columns_names_the_recipe(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"grp": str, "n": int}, input="selection")
    def keyed(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"grp": sel.group_key, "n": len(sel)}

    with _bucket(tmp_path / "b", [2, 2]) as b:
        b.define("spans", keyed, over="mid", group_by="grp")
        with pytest.raises(LaceleafError) as err:
            b.refresh("spans")
        assert err.value.code == "name_collision"
        assert "'spans'" in str(err.value)
        assert "spans_" not in str(err.value)


def test_len_alone_does_not_convert_unused_member_values(tmp_path: Path) -> None:
    """A member column Python cannot hold (a date past year 9999) fails no call that never reads it."""
    import pyarrow as pa

    @laceleaf.tool(columns={"n": int}, input="selection")
    def count(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(sel)}

    table = pa.table({"id": [1, 2], "grp": ["a", "b"], "day": pa.array([3_000_000, 0], pa.int32()).cast(pa.date32())})
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("raw", table, key="id")
        b.define("counts", count, over="raw", group_by="grp")
        out = b.refresh("counts")
        assert out["counts"].summary.failed == 0
        assert dict(b.sql("SELECT grp, n FROM counts").fetchall()) == {"a": 1, "b": 1}


def test_a_value_error_fails_only_the_group_that_reads_it(tmp_path: Path) -> None:
    import pyarrow as pa

    @laceleaf.tool(columns={"n": int}, input="selection")
    def read_all(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(list(sel))}

    table = pa.table({"id": [1, 2], "grp": ["a", "b"], "day": pa.array([3_000_000, 0], pa.int32()).cast(pa.date32())})
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("raw", table, key="id")
        b.define("counts", read_all, over="raw", group_by="grp")
        out = b.refresh("counts")
        assert out["counts"].summary.failed == 1
        assert b.sql("SELECT grp, n FROM counts").fetchall() == [("b", 1)]


def test_each_pass_over_a_selection_reads_fresh_member_values(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"n": int}, input="selection")
    def two_passes(sel: laceleaf.Selection) -> dict[str, Any]:
        for row in sel:
            row["tags"].clear()
        return {"n": sum(len(row["tags"]) for row in sel)}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("raw", [{"id": 1, "grp": "a", "tags": ["aa"]}], key="id")
        b.define("counts", two_passes, over="raw", group_by="grp")
        assert b.refresh("counts")["counts"].summary.failed == 0
        assert b.sql("SELECT grp, n FROM counts").fetchall() == [("a", 1)]


def test_large_group_selection_relation_and_citations_avoid_giant_in_sql(tmp_path: Path) -> None:
    big_n = 5500
    small_n = 5
    rows = [
        {"id": i, "grp": "big", "val": i, "text": f"big row {i}"}
        for i in range(big_n)
    ] + [
        {"id": big_n + i, "grp": "small", "val": i, "text": f"small row {i}"}
        for i in range(small_n)
    ]

    @laceleaf.tool(
        columns={
            "n_rows": int,
            "n_rel": int,
            "n_filt": int,
            "n_param_filt": int,
            "top_val": int,
            "arrow_rows": int,
            "rec_sample": int,
        },
        input="selection",
    )
    def inspect_large_group(sel: laceleaf.Selection) -> dict[str, Any]:
        rel = sel.relation
        sql = rel.sql_query()
        assert len(sql) < 1000, f"expected parameterized query, got {len(sql)} chars"
        assert "unnest(" in sql.lower()
        members = list(sel.rows)
        top_row = rel.project("id, val").order("val DESC").limit(1).fetchone()
        assert top_row is not None
        return {
            "n_rows": len(members),
            "n_rel": rel.count(),
            "n_filt": rel.filter("val >= 5000").count(),
            "n_param_filt": rel.filter("val >= ?", params=[5000]).count(),
            "top_val": int(top_row[1]),
            "arrow_rows": rel.to_arrow_table().num_rows,
            "rec_sample": len(rel.limit(3).to_records()),
            "cite": [
                members[0].cite(field="text"),
                members[-1].cite(field="text"),
            ],
        }

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", rows, key="id")
        out = b["items"].per("grp").run(inspect_large_group, into="summary", parallel=2, strict=True)
        assert out.summary.failed == 0
        got = {r["grp"]: r for r in out.rows()}
        assert got["big"]["n_rows"] == big_n
        assert got["big"]["n_rel"] == big_n
        assert got["big"]["n_filt"] == big_n - 5000
        assert got["big"]["n_param_filt"] == big_n - 5000
        assert got["big"]["top_val"] == big_n - 1
        assert got["big"]["arrow_rows"] == big_n
        assert got["big"]["rec_sample"] == 3
        assert got["small"]["n_rows"] == small_n
        assert got["small"]["n_rel"] == small_n
        assert got["small"]["n_filt"] == 0
        assert got["small"]["n_param_filt"] == 0
        assert got["small"]["top_val"] == small_n - 1
        assert got["small"]["arrow_rows"] == small_n
        assert got["small"]["rec_sample"] == 3
        cites = out.citations()
        assert len(cites) == 4
        assert {c.quote for c in cites} == {
            "big row 0",
            f"big row {big_n - 1}",
            "small row 0",
            f"small row {small_n - 1}",
        }


def test_large_region_group_expands_target_refs_with_parameterized_unnest(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "sheet.png"
    Image.new("RGB", (64, 64), "white").save(img_path)

    n = 5000
    boxes = [
        {
            "box_id": f"b{i:04d}",
            "grp": "big",
            "file": img_path.name,
            "x0": 0.1,
            "y0": 0.1,
            "x1": 0.5,
            "y1": 0.5,
        }
        for i in range(n)
    ]

    @laceleaf.tool(columns={"n": int, "filt": int, "first_id": str}, input="selection")
    def summarize_regions(sel: laceleaf.Selection) -> dict[str, Any]:
        rel = sel.relation
        sql = rel.sql_query()
        assert len(sql) < 1000, f"expected parameterized query, got {len(sql)} chars"
        assert "unnest(" in sql.lower()
        first = sel.rows[0]
        first_proj = rel.project("box_id").order("box_id").fetchone()
        assert first_proj is not None
        return {
            "n": rel.count(),
            "filt": rel.filter("box_id = ?", params=["b0000"]).count(),
            "first_id": str(first_proj[0]),
            "cite": first.cite(quote="region 0"),
        }

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [img_path])
        b.add_table("boxes", boxes, key="box_id")
        out = b.run(summarize_regions, over=b.regions("boxes"), group_by="grp", into="reg_summary", strict=True)
        assert out.summary.failed == 0
        got = out.rows()
        assert len(got) == 1
        assert (got[0]["grp"], got[0]["n"], got[0]["filt"], got[0]["first_id"]) == ("big", n, 1, "b0000")
        cites = out.citations()
        assert len(cites) == 1
        assert cites[0].file == img_path.name
        assert cites[0].quote == "region 0"
