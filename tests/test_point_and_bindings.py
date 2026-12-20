"""Tests for laceleaf.Point, table/view/layer bindings metadata, and CLI --split-points CSV export."""
from __future__ import annotations

import csv
import io
import json
import math
import subprocess
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import laceleaf
from laceleaf.cli import main as cli_main
from laceleaf.core.spec import fingerprint
from laceleaf.errors import LaceleafError
from laceleaf.schema import POINT_ARROW_TYPE, POINT_DUCK_TYPE, normalize_bindings

# ---------------------------------------------------------------------------
# laceleaf.Point validation & core semantics
# ---------------------------------------------------------------------------


def test_point_validation_and_helpers() -> None:
    assert laceleaf.Point is laceleaf.units.Point

    p = laceleaf.Point(40.7128, -74.006)
    assert p.lat == 40.7128
    assert p.lon == -74.006
    assert p.to_dict() == {"lat": 40.7128, "lon": -74.006}
    assert p.__laceleaf_fingerprint__() == ("Point", 40.7128, -74.006)
    assert fingerprint(p) == fingerprint(laceleaf.Point(40.7128, -74.006))

    # Integers coerce to float; exact poles and antimeridian are allowed.
    p_int = laceleaf.Point(90, -180)
    assert type(p_int.lat) is float and type(p_int.lon) is float
    assert (p_int.lat, p_int.lon) == (90.0, -180.0)
    assert laceleaf.Point(-90, 180) == laceleaf.Point(-90.0, 180.0)

    # -0.0 normalizes to +0.0.
    p_zero = laceleaf.Point(-0.0, -0.0)
    assert math.copysign(1.0, p_zero.lat) == 1.0
    assert math.copysign(1.0, p_zero.lon) == 1.0
    assert p_zero == laceleaf.Point(0.0, 0.0)
    assert hash(p_zero) == hash(laceleaf.Point(0.0, 0.0))

    # Frozen / immutable.
    with pytest.raises((FrozenInstanceError, AttributeError)):
        p.lat = 0.0  # type: ignore[misc]

    # Invalid inputs raise LaceleafError("invalid_argument", ...).
    bad_args: list[tuple[Any, Any]] = [
        (float("nan"), 0.0),
        (0.0, float("nan")),
        (float("inf"), 0.0),
        (0.0, float("-inf")),
        (True, 0.0),
        (0.0, False),
        ("40.7", -74.0),
        (40.7, "-74.0"),
        (None, 0.0),
        (0.0, None),
        (1 + 2j, 0.0),
        (-90.0001, 0.0),
        (90.0001, 0.0),
        (0.0, -180.0001),
        (0.0, 180.0001),
    ]
    for lat, lon in bad_args:
        with pytest.raises(LaceleafError) as exc:
            laceleaf.Point(lat, lon)
        assert exc.value.code == "invalid_argument", f"expected invalid_argument for ({lat!r}, {lon!r})"


# ---------------------------------------------------------------------------
# add_table, SQL, hydration, to_records with Point
# ---------------------------------------------------------------------------


def test_point_table_explicit_types_sql_hydration_and_records(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        nyc = laceleaf.Point(40.7128, -74.006)
        la = laceleaf.Point(34.0522, -118.2437)
        s = b.add_table(
            "places",
            [
                {"id": "nyc", "loc": nyc, "stops": [nyc, la]},
                {"id": "la", "loc": {"lat": 34.0522, "lon": -118.2437}, "stops": [None, la]},
                {"id": "none", "loc": None, "stops": []},
                {"id": "null_list", "loc": None, "stops": None},
            ],
            key="id",
            types={"loc": laceleaf.Point | None, "stops": list[laceleaf.Point]},
        ).summary
        assert s.added == 4

        with b.catalog.read() as rev:
            schema = dict(rev.relations["places"].schema)
            assert schema["loc"] == POINT_DUCK_TYPE
            assert schema["stops"] == f"{POINT_DUCK_TYPE}[]"

        # SQL field access and typeof().
        assert b.sql("SELECT loc.lat, loc.lon, typeof(loc), typeof(stops) FROM places WHERE id = 'nyc'").fetchone() == (
            40.7128,
            -74.006,
            POINT_DUCK_TYPE,
            f"{POINT_DUCK_TYPE}[]",
        )

        # Relation.rows() hydrates Point and list[Point].
        rows = b["places"].order("id").rows()
        by_id = {r["id"]: r for r in rows}
        assert by_id["nyc"]["loc"] == nyc and isinstance(by_id["nyc"]["loc"], laceleaf.Point)
        assert by_id["nyc"]["stops"] == [nyc, la]
        assert all(isinstance(pt, laceleaf.Point) for pt in by_id["nyc"]["stops"])
        assert by_id["la"]["loc"] == la and isinstance(by_id["la"]["loc"], laceleaf.Point)
        assert by_id["la"]["stops"] == [None, la]
        assert by_id["none"]["loc"] is None and by_id["none"]["stops"] == []
        assert by_id["null_list"]["stops"] is None

        # Ad-hoc SQL and resolve_citations=False also hydrate Point.
        sql_rows = b.sql("SELECT id, loc FROM places WHERE id = 'nyc'").rows(resolve_citations=False)
        assert sql_rows == [{"id": "nyc", "loc": nyc}]

        # Out-of-range ad-hoc DuckDB struct does not crash rows().
        raw_struct = b.sql("SELECT {'lat': 999.0::DOUBLE, 'lon': 0.0::DOUBLE} AS bad").rows()
        assert raw_struct == [{"bad": {"lat": 999.0, "lon": 0.0}}]

        # Relation.to_records() produces plain JSON-serializable dicts.
        recs = b["places"].order("id").to_records()
        encoded = json.dumps(recs)
        decoded = {r["id"]: r for r in json.loads(encoded)}
        assert decoded["nyc"]["loc"] == {"lat": 40.7128, "lon": -74.006}
        assert decoded["nyc"]["stops"] == [{"lat": 40.7128, "lon": -74.006}, {"lat": 34.0522, "lon": -118.2437}]
        assert decoded["la"]["stops"] == [None, {"lat": 34.0522, "lon": -118.2437}]
        assert decoded["none"]["loc"] is None
    finally:
        b.close()


def test_point_table_inferred_without_types_append_and_rejections(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        p1 = laceleaf.Point(40.7, -74.0)
        p2 = laceleaf.Point(51.5074, -0.1278)
        p3 = laceleaf.Point(35.6762, 139.6503)

        # Inferred from dict table without types= (including None and list[Point]).
        s1 = b.add_table(
            "sites",
            [
                {"id": 1, "loc": p1, "path": [p1, None]},
                {"id": 2, "loc": None, "path": []},
            ],
            key="id",
        ).summary
        assert s1.added == 2
        with b.catalog.read() as rev:
            schema = dict(rev.relations["sites"].schema)
            assert schema["loc"] == POINT_DUCK_TYPE
            assert schema["path"] == f"{POINT_DUCK_TYPE}[]"

        # Appending identical Point row without repeating types= is unchanged (matching _row_hash).
        s_same = b.add_table(
            "sites",
            [{"id": 1, "loc": laceleaf.Point(40.7, -74.0), "path": [p1, None]}],
            key="id",
            mode="append",
        ).summary
        assert (s_same.added, s_same.changed, s_same.unchanged) == (0, 0, 1)

        # Appending a new Point row without types= works.
        s_add = b.add_table(
            "sites",
            [{"id": 3, "loc": p2, "path": [p2, p3]}],
            key="id",
            mode="append",
        ).summary
        assert s_add.added == 1

        # Partial append updating Point without types= works.
        s_partial = b.add_table(
            "sites",
            [{"id": 2, "loc": p3}],
            key="id",
            mode="append",
            partial=True,
        ).summary
        assert (s_partial.changed, s_partial.unchanged) == (1, 0)
        by_id = {r["id"]: r for r in b["sites"].order("id").rows()}
        assert by_id[2]["loc"] == p3
        assert by_id[2]["path"] == []

        # Ambiguous tuples/lists and invalid dicts are rejected on both explicit types= and untyped appends.
        for bad_loc in [(40.7, -74.0), [40.7, -74.0], {"lat": 95.0, "lon": 0.0}, {"lat": 1.0, "lon": 2.0, "z": 3}]:
            with pytest.raises(LaceleafError) as exc_app:
                b.add_table("sites", [{"id": 9, "loc": bad_loc, "path": []}], key="id", mode="append")
            assert exc_app.value.code == "type_mismatch"

            with pytest.raises(LaceleafError) as exc_new:
                b.add_table("bad_pts", [{"id": 1, "loc": bad_loc}], key="id", types={"loc": laceleaf.Point})
            assert exc_new.value.code == "type_mismatch"

        # Mixing Point with a non-Point in an untyped table raises type_mismatch.
        with pytest.raises(LaceleafError) as exc_mix:
            b.add_table("mixed", [{"id": 1, "loc": p1}, {"id": 2, "loc": (1.0, 2.0)}], key="id")
        assert exc_mix.value.code == "type_mismatch"

        # Empty table created with types={"loc": "point"} accepts later Point appends without types=.
        b.add_table("empty_pts", [], key="id", types={"id": int, "loc": "point"})
        b.add_table("empty_pts", [{"id": 1, "loc": p1}], key="id", mode="append")
        assert b["empty_pts"].rows()[0]["loc"] == p1
    finally:
        b.close()


# ---------------------------------------------------------------------------
# @laceleaf.tool with Point + Preview + bindings
# ---------------------------------------------------------------------------


def test_tool_with_point_preview_and_bindings(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table(
            "cities",
            [
                {"id": "nyc", "lat": 40.7128, "lon": -74.006, "region": "east"},
                {"id": "sf", "lat": 37.7749, "lon": -122.4194, "region": "west"},
            ],
            key="id",
        )

        calls: list[str] = []

        @laceleaf.tool(
            columns={"point": laceleaf.Point, "label": str},
            bindings=lambda s: {"point": "point", "tag": s.get("prefix", "default")},
        )
        def make_point(row: laceleaf.Row, prefix: str = "city") -> dict[str, Any]:
            calls.append(str(row["id"]))
            if row["id"] == "nyc":
                return {"point": laceleaf.Point(row["lat"], row["lon"]), "label": f"{prefix}:nyc"}
            return {"point": {"lat": row["lat"], "lon": row["lon"]}, "label": f"{prefix}:sf"}

        # Preview hydrates Point instances.
        prev = b["cities"].run(make_point(prefix="p"))
        assert len(prev.rows) == 2
        prev_by_id = {r["id"]: r for r in prev.rows}
        assert prev_by_id["nyc"]["point"] == laceleaf.Point(40.7128, -74.006)
        assert isinstance(prev_by_id["nyc"]["point"], laceleaf.Point)
        assert prev_by_id["sf"]["point"] == laceleaf.Point(37.7749, -122.4194)
        assert isinstance(prev_by_id["sf"]["point"], laceleaf.Point)
        assert len(calls) == 2

        # Saving promotes preview cache (0 new calls), stores tool-declared dynamic bindings.
        rel = b["cities"].run(make_point(prefix="p"), into="geo", strict=True)
        assert len(calls) == 2
        assert rel.summary.reused_from_preview == 2
        assert b.bindings("geo") == {"point": "point", "tag": "p"}
        assert rel.bindings == {"point": "point", "tag": "p"}
        saved_by_id = {r["id"]: r for r in b["geo"].rows()}
        assert saved_by_id["nyc"]["point"] == laceleaf.Point(40.7128, -74.006)
        assert isinstance(saved_by_id["sf"]["point"], laceleaf.Point)
        assert b["geo"].order("id").to_records()[0]["point"] == {"lat": 40.7128, "lon": -74.006}

        # Preview reusing saved layer rows also hydrates Point.
        prev2 = b["cities"].run(make_point(prefix="p"))
        assert all(isinstance(r["point"], laceleaf.Point) for r in prev2.rows)

        # Call-site bindings override tool-declared bindings WITHOUT rerunning any units (excluded from sigs).
        rel2 = b["cities"].run(
            make_point(prefix="p"),
            into="geo",
            bindings={"point": {"kind": "point", "column": "point"}, "override": True},
            strict=True,
        )
        assert len(calls) == 2
        assert rel2.summary.processed == 0
        assert rel2.summary.reused == 2
        assert b.bindings("geo") == {"point": {"kind": "point", "column": "point"}, "override": True}
        assert rel2.bindings == {"point": {"kind": "point", "column": "point"}, "override": True}
        # Old held Relation stays pinned to its original revision's bindings.
        assert rel.bindings == {"point": "point", "tag": "p"}

        # Call-site bindings={} clears bindings without rerunning any units.
        rel3 = b.run(make_point(prefix="p"), over="cities", into="geo", bindings={}, strict=True)
        assert len(calls) == 2
        assert rel3.summary.processed == 0
        assert b.bindings("geo") == {}
        assert rel3.bindings == {}

        # Invalid column ref in call-site bindings fails fast before running the tool.
        with pytest.raises(LaceleafError) as exc_bad_bind:
            b.run(make_point(prefix="p"), over="cities", into="geo_bad", bindings={"point": "missing_col"})
        assert exc_bad_bind.value.code == "invalid_argument"
        assert "geo_bad" not in b.names()

        # Ambiguous tuple returned by tool for Point column fails unit with invalid_result.
        @laceleaf.tool(columns={"point": laceleaf.Point})
        def bad_tuple_tool(row: laceleaf.Row) -> dict[str, Any]:
            return {"point": (row["lat"], row["lon"])}

        with pytest.raises(LaceleafError) as exc_tuple:
            b["cities"].run(bad_tuple_tool, into="bad_geo", strict=True)
        assert exc_tuple.value.code == "invalid_result"

        # Groups.run also forwards call-site bindings.
        @laceleaf.tool(input="selection", columns={"center": laceleaf.Point}, bindings={"point": "center"})
        def region_center(sel: laceleaf.Selection) -> dict[str, Any]:
            rows = list(sel)
            lat = sum(float(r["lat"]) for r in rows) / len(rows)
            lon = sum(float(r["lon"]) for r in rows) / len(rows)
            return {"center": laceleaf.Point(lat, lon)}

        g_rel = b["cities"].per("region").run(region_center, into="regions", bindings={"point": "center", "g": 1})
        assert b.bindings("regions") == {"point": "center", "g": 1}
        assert g_rel.bindings == {"point": "center", "g": 1}
        assert all(isinstance(r["center"], laceleaf.Point) for r in b["regions"].rows())
    finally:
        b.close()


# ---------------------------------------------------------------------------
# normalize_bindings, set_bindings, views, snapshots, downstream non-invalidation
# ---------------------------------------------------------------------------


def test_normalize_bindings_validation() -> None:
    assert normalize_bindings(None) == {}
    assert normalize_bindings({}) == {}
    norm = normalize_bindings({"point": "loc", "zoom": 10, "ratio": -0.0, "nested": {"k": [1, True, None, "ok"]}})
    assert norm == {"point": "loc", "zoom": 10, "ratio": 0.0, "nested": {"k": [1, True, None, "ok"]}}
    assert math.copysign(1.0, norm["ratio"]) == 1.0

    # Deep copy check.
    src: dict[str, Any] = {"nested": {"a": [1]}}
    out = normalize_bindings(src)
    src["nested"]["a"].append(2)
    assert out["nested"]["a"] == [1]

    # Column validation.
    assert normalize_bindings({"point": "loc"}, columns=["id", "loc"]) == {"point": "loc"}
    assert normalize_bindings({"geo": {"kind": "point", "column": "loc"}}, columns=["id", "loc"]) == {
        "geo": {"kind": "point", "column": "loc"}
    }
    with pytest.raises(LaceleafError) as e_pt:
        normalize_bindings({"point": "missing"}, columns=["id", "loc"])
    assert e_pt.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as e_kind:
        normalize_bindings({"geo": {"kind": "point", "column": "missing"}}, columns=["id", "loc"])
    assert e_kind.value.code == "invalid_argument"

    # Invalid shapes/values.
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    for bad in [
        "not-a-dict",
        [("point", "loc")],
        {"": "loc"},
        {"   ": "loc"},
        {123: "loc"},
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": b"bytes"},
        {"x": {1, 2}},
        {"x": laceleaf.Point(1.0, 2.0)},
        cyclic,
    ]:
        with pytest.raises(LaceleafError) as exc:
            normalize_bindings(bad)
        assert exc.value.code == "invalid_argument", f"expected invalid_argument for {bad!r}"


def test_bindings_lifecycle_tables_views_snapshots_and_no_downstream_invalidation(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        p1 = laceleaf.Point(40.7128, -74.006)
        p2 = laceleaf.Point(34.0522, -118.2437)

        # Invalid bindings on add_table fails atomically without creating the table.
        with pytest.raises(LaceleafError) as exc_bad:
            b.add_table("places", [{"id": 1, "loc": p1}], key="id", bindings={"point": "nope"})
        assert exc_bad.value.code == "invalid_argument"
        assert "places" not in b.names()

        # Create with bindings.
        rel = b.add_table(
            "places",
            [{"id": 1, "name": "NYC", "loc": p1}],
            key="id",
            bindings={"point": "loc", "title": "Sites"},
        )
        assert b.bindings("places") == {"point": "loc", "title": "Sites"}
        assert rel.bindings == {"point": "loc", "title": "Sites"}

        # Returned dict is a deep copy.
        got = b.bindings("places")
        got["title"] = "mutated"
        assert b.bindings("places")["title"] == "Sites"

        # Preserved across append & partial append when bindings=None.
        b.add_table("places", [{"id": 2, "name": "LA", "loc": p2}], key="id", mode="append")
        b.add_table("places", [{"id": 2, "name": "Los Angeles"}], key="id", mode="append", partial=True)
        assert b.bindings("places") == {"point": "loc", "title": "Sites"}

        # Build a downstream layer so we can verify set_bindings does NOT invalidate it.
        @laceleaf.tool(columns={"upper": str})
        def upper_name(row: laceleaf.Row) -> dict[str, str]:
            return {"upper": str(row["name"]).upper()}

        b["places"].run(upper_name, into="upper_places", strict=True)
        assert b.plan(upper_name, over="places", into="upper_places").to_run == 0

        # Snapshot with initial bindings.
        b.snapshot("v1")

        # set_bindings bumps head_revision() (so tile caches auto-bust) without invalidating downstream layers.
        rev_before = b.revision
        updated = b.set_bindings("places", {"point": {"kind": "point", "column": "loc"}, "color": "blue"})
        assert updated == {"point": {"kind": "point", "column": "loc"}, "color": "blue"}
        assert b.revision > rev_before
        assert b.bindings("places") == updated
        assert b["places"].bindings == updated
        # Downstream layer is still fully up to date (0 to run, 2 reused).
        plan_after = b.plan(upper_name, over="places", into="upper_places")
        assert plan_after.to_run == 0
        assert plan_after.reused == 2

        # No-op set_bindings does NOT bump revision.
        rev_same = b.revision
        assert b.set_bindings("places", {"point": {"kind": "point", "column": "loc"}, "color": "blue"}) == updated
        assert b.revision == rev_same

        # Clearing with {} on add_table removes "bindings" from meta even though keyed_meta copies existing.meta.
        b.add_table("places", [], key="id", mode="append", bindings={})
        assert b.bindings("places") == {}
        with b.catalog.read() as rev:
            assert "bindings" not in rev.relations["places"].meta

        # Clearing again with set_bindings(None) is a no-op.
        rev_cleared = b.revision
        assert b.set_bindings("places", None) == {}
        assert b.revision == rev_cleared

        # Ad-hoc queries return {} for .bindings.
        assert b.sql("SELECT * FROM places").bindings == {}
        assert b["places"].filter("id = 1").bindings == {}

        # Unknown / internal names raise unknown_name.
        for bad_name in ("does_not_exist", "_laceleaf_citations", "_status__upper_places"):
            with pytest.raises(LaceleafError) as exc_u1:
                b.bindings(bad_name)
            assert exc_u1.value.code == "unknown_name"
            with pytest.raises(LaceleafError) as exc_u2:
                b.set_bindings(bad_name, {"a": 1})
            assert exc_u2.value.code == "unknown_name"

        # Views: bindings set, preserved, updated, cleared, and atomic rejection on invalid column.
        with pytest.raises(LaceleafError) as exc_vbad:
            b.save_view("bad_view", "SELECT id, name FROM places", bindings={"point": "loc"})
        assert exc_vbad.value.code == "invalid_argument"
        assert "bad_view" not in b.names()

        v_rel = b.save_view("v_places", "SELECT id, loc FROM places", bindings={"point": "loc"})
        assert b.bindings("v_places") == {"point": "loc"}
        assert v_rel.bindings == {"point": "loc"}
        # Re-saving identical view with same bindings is a no-op.
        rev_v = b.revision
        b.save_view("v_places", "SELECT id, loc FROM places", bindings={"point": "loc"})
        assert b.revision == rev_v
        # Re-saving view with bindings=None preserves existing bindings.
        b.save_view("v_places", "SELECT id, name, loc FROM places")
        assert b.bindings("v_places") == {"point": "loc"}
        # Clearing view bindings with {}.
        b.save_view("v_places", "SELECT id, name, loc FROM places", bindings={})
        assert b.bindings("v_places") == {}

        # Snapshot open (read-only) and restore preserve bindings.
        with laceleaf.open(tmp_path / "b", snapshot="v1") as snap:
            assert snap.bindings("places") == {"point": "loc", "title": "Sites"}
            assert snap["places"].bindings == {"point": "loc", "title": "Sites"}
            with pytest.raises(LaceleafError) as exc_ro:
                snap.set_bindings("places", {})
            assert exc_ro.value.code == "read_only"

        b.restore("v1")
        assert b.bindings("places") == {"point": "loc", "title": "Sites"}
        assert b["places"].bindings == {"point": "loc", "title": "Sites"}
    finally:
        b.close()


# ---------------------------------------------------------------------------
# CLI sql --csv --split-points
# ---------------------------------------------------------------------------


def test_cli_sql_csv_split_points(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bpath = tmp_path / "cli.bucket"
    with laceleaf.open(bpath, create=True) as b:
        b.add_table(
            "stops",
            [
                {"id": 1, "point": laceleaf.Point(40.7128, -74.006), "alt": laceleaf.Point(34.0522, -118.2437)},
                {"id": 2, "point": None, "alt": None},
            ],
            key="id",
        )

    # Default --csv does NOT split Point columns.
    rc = cli_main(["sql", str(bpath), "SELECT id, point, alt FROM stops ORDER BY id", "--csv"])
    assert rc == 0
    rows_default = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert rows_default[0] == ["id", "point", "alt"]
    assert len(rows_default) == 3

    # --csv --split-points expands EVERY Point column to <column>_lat, <column>_lon (including `point`).
    rc = cli_main(["sql", str(bpath), "SELECT id, point, alt FROM stops ORDER BY id", "--csv", "--split-points"])
    assert rc == 0
    rows_split = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert rows_split == [
        ["id", "point_lat", "point_lon", "alt_lat", "alt_lon"],
        ["1", "40.7128", "-74.006", "34.0522", "-118.2437"],
        ["2", "", "", "", ""],
    ]

    # --split-points without --csv fails cleanly with invalid_argument.
    rc_bad = cli_main(["sql", str(bpath), "SELECT id, point FROM stops", "--split-points"])
    assert rc_bad == 1
    assert "invalid_argument" in capsys.readouterr().err


def test_cli_sql_csv_split_points_header_collision_and_list_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bpath = tmp_path / "collide.bucket"
    with laceleaf.open(bpath, create=True) as b:
        b.add_table(
            "items",
            [
                {
                    "id": 1,
                    "point": laceleaf.Point(10.0, 20.0),
                    "point_lat": 11,
                    "stops": [laceleaf.Point(1.0, 2.0), laceleaf.Point(3.0, 4.0)],
                }
            ],
            key="id",
        )
        b.add_table(
            "items2",
            [
                {
                    "id": 1,
                    "point": laceleaf.Point(10.0, 20.0),
                    "point_lat": 11,
                    "laceleaf_point_lon": 99,
                }
            ],
            key="id",
        )

    rc = cli_main(
        ["sql", str(bpath), "SELECT id, point, point_lat, stops FROM items", "--csv", "--split-points"]
    )
    assert rc == 0
    rows = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert rows[0] == ["id", "laceleaf_point_lat", "laceleaf_point_lon", "point_lat", "stops"]
    assert rows[1][:4] == ["1", "10.0", "20.0", "11"]
    assert json.loads(rows[1][4]) == [{"lat": 1.0, "lon": 2.0}, {"lat": 3.0, "lon": 4.0}]

    # When laceleaf_point_lon is also already taken, both headers advance evenly to laceleaf_2_.
    rc2 = cli_main(
        ["sql", str(bpath), "SELECT id, point, point_lat, laceleaf_point_lon FROM items2", "--csv", "--split-points"]
    )
    assert rc2 == 0
    rows2 = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert rows2 == [
        ["id", "laceleaf_2_point_lat", "laceleaf_2_point_lon", "point_lat", "laceleaf_point_lon"],
        ["1", "10.0", "20.0", "11", "99"],
    ]


# ---------------------------------------------------------------------------
# Tool input hydration (Row, Selection, Batch), recipe stages, view pruning,
# Arrow/Parquet validation, Point key rejection, plan() bindings, laceleaf-table
# ---------------------------------------------------------------------------


def test_tool_inputs_hydrate_point_on_row_selection_and_batch(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        p1 = laceleaf.Point(40.7128, -74.006)
        p2 = laceleaf.Point(34.0522, -118.2437)
        b.add_table(
            "places",
            [
                {"id": "nyc", "grp": "us", "loc": p1, "path": [p1, None]},
                {"id": "la", "grp": "us", "loc": p2, "path": [p2]},
            ],
            key="id",
        )

        # 1. Per-unit Row tool.
        @laceleaf.tool(columns={"lat": float, "path_len": int})
        def read_row(row: laceleaf.Row) -> dict[str, Any]:
            assert isinstance(row["loc"], laceleaf.Point)
            assert isinstance(row["path"], list)
            assert all(item is None or isinstance(item, laceleaf.Point) for item in row["path"])
            return {"lat": row["loc"].lat, "path_len": len(row["path"])}

        r_row = b["places"].run(read_row, into="row_out", strict=True)
        assert sorted((r["id"], r["lat"], r["path_len"]) for r in r_row.rows()) == [
            ("la", 34.0522, 1),
            ("nyc", 40.7128, 2),
        ]

        # 2. Batch tool.
        @laceleaf.tool(columns={"lat": float})
        def read_batch(batch: laceleaf.Batch) -> list[laceleaf.Result]:
            out = []
            for row in batch:
                assert isinstance(row["loc"], laceleaf.Point)
                out.append(row.result(lat=row["loc"].lat))
            return out

        r_batch = b["places"].run(read_batch, into="batch_out", batch=2, strict=True)
        assert sorted((r["id"], r["lat"]) for r in r_batch.rows()) == [
            ("la", 34.0522),
            ("nyc", 40.7128),
        ]

        # 3. Selection tool (grouped and ungrouped) + reference_rows.
        @laceleaf.tool(input="selection", columns={"sum_lat": float})
        def read_sel(sel: laceleaf.Selection) -> dict[str, float]:
            total = 0.0
            for row in sel:
                assert isinstance(row["loc"], laceleaf.Point)
                assert all(item is None or isinstance(item, laceleaf.Point) for item in row["path"])
                total += row["loc"].lat
            ref_rows = sel.reference_rows("places")
            assert len(ref_rows) == 2 and all(isinstance(rr["loc"], laceleaf.Point) for rr in ref_rows)
            return {"sum_lat": round(total, 4)}

        r_sel = b["places"].per("grp").run(read_sel, into="sel_out", reference="places", strict=True)
        assert r_sel.rows()[0]["sum_lat"] == round(40.7128 + 34.0522, 4)

        # 4. Relation.row() also hydrates Point.
        ref = b["places"].order("id").rows()[0]["unit_ref"]
        single = b["places"].row(ref)
        assert isinstance(single["loc"], laceleaf.Point)
        assert single["loc"] == p2
    finally:
        b.close()


def test_recipe_stage_propagates_tool_bindings_on_refresh(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table("raw_places", [{"id": 1, "lat": 40.7128, "lon": -74.006}], key="id")

        @laceleaf.tool(
            columns={"point": laceleaf.Point},
            bindings={"geo": {"kind": "geo", "column": "point"}},
        )
        def make_geo(row: laceleaf.Row) -> dict[str, Any]:
            return {"point": laceleaf.Point(row["lat"], row["lon"])}

        b.define("geostage", make_geo, over="raw_places")
        b.refresh()

        assert b.bindings("geostage") == {"geo": {"kind": "geo", "column": "point"}}
        assert b["geostage"].bindings == {"geo": {"kind": "geo", "column": "point"}}
        assert b["geostage"].rows()[0]["point"] == laceleaf.Point(40.7128, -74.006)
    finally:
        b.close()


def test_view_resave_and_dependent_view_resync_prune_stale_bindings(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table(
            "commuters",
            [
                {
                    "id": 1,
                    "home": laceleaf.Point(40.7, -74.0),
                    "work": laceleaf.Point(34.0, -118.2),
                }
            ],
            key="id",
        )
        b.save_view("v", "SELECT id, home, work FROM commuters", bindings={"point": "home", "title": "Commutes"})
        b.save_view("v_child", "SELECT * FROM v", bindings={"geo": {"kind": "geo", "column": "home"}})
        assert b.bindings("v") == {"point": "home", "title": "Commutes"}
        assert b.bindings("v_child") == {"geo": {"kind": "geo", "column": "home"}}

        # Re-saving `v` without `home` (bindings=None) prunes stale "point" binding on `v` AND on dependent `v_child`.
        b.save_view("v", "SELECT id, work FROM commuters")
        assert b.bindings("v") == {"title": "Commutes"}
        assert b.bindings("v_child") == {}
        with b.catalog.read() as rev:
            assert "bindings" not in rev.relations["v_child"].meta
    finally:
        b.close()


def test_untyped_arrow_parquet_point_validation_point_key_rejection_and_plan_bindings(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        # 1. Untyped Arrow and Parquet STRUCT(lat DOUBLE, lon DOUBLE) reject out-of-range and NaN coordinates.
        for bad_val in ({"lat": 999.0, "lon": 0.0}, {"lat": float("nan"), "lon": 0.0}):
            bad_tbl = pa.table({"id": [1], "loc": pa.array([bad_val], type=POINT_ARROW_TYPE)})
            with pytest.raises(LaceleafError) as exc_arr:
                b.add_table("bad_arr", bad_tbl, key="id")
            assert exc_arr.value.code == "invalid_argument"
            assert "bad_arr" not in b.names()

            pq_path = tmp_path / f"bad_{abs(hash(str(bad_val)))}.parquet"
            pq.write_table(bad_tbl, pq_path)
            with pytest.raises(LaceleafError) as exc_pq:
                b.add_table("bad_pq", pq_path, key="id")
            assert exc_pq.value.code == "invalid_argument"
            assert "bad_pq" not in b.names()

        # 2. Point-typed column cannot be used as key=.
        with pytest.raises(LaceleafError) as exc_key:
            b.add_table("pt_key", [{"loc": laceleaf.Point(1.0, 2.0), "v": 1}], key="loc")
        assert exc_key.value.code == "invalid_argument"
        assert "pt_key" not in b.names()

        b.add_table("keyless_pt", [{"loc": laceleaf.Point(1.0, 2.0), "v": 1}])
        with pytest.raises(LaceleafError) as exc_adopt:
            b.add_table("keyless_pt", [{"loc": laceleaf.Point(3.0, 4.0), "v": 2}], key="loc")
        assert exc_adopt.value.code == "invalid_argument"

        # 3. Bucket.plan, Relation.plan, and Groups.plan accept optional bindings= cleanly.
        b.add_table("src", [{"id": 1, "grp": "a", "lat": 10.0, "lon": 20.0}], key="id")

        @laceleaf.tool(columns={"loc": laceleaf.Point})
        def to_pt(row: laceleaf.Row) -> dict[str, Any]:
            return {"loc": laceleaf.Point(row["lat"], row["lon"])}

        @laceleaf.tool(input="selection", columns={"loc": laceleaf.Point})
        def grp_pt(sel: laceleaf.Selection) -> dict[str, Any]:
            r = list(sel)[0]
            return {"loc": laceleaf.Point(r["lat"], r["lon"])}

        assert b.plan(to_pt, over="src", into="pts", bindings={"point": "loc"}).to_run == 1
        assert b["src"].plan(to_pt, into="pts", bindings={"point": "loc"}).to_run == 1
        assert b["src"].per("grp").plan(grp_pt, into="gpts", bindings={"point": "loc"}).to_run == 1

        with pytest.raises(LaceleafError) as exc_bad_plan:
            b.plan(to_pt, over="src", into="pts", bindings={"point": "nonexistent"})
        assert exc_bad_plan.value.code == "invalid_argument"
    finally:
        b.close()


def test_laceleaf_table_js_formats_point_and_point_list() -> None:
    asset = Path(__file__).resolve().parents[1] / "src/laceleaf/ui/assets/laceleaf-table.js"
    js_check = (
        f'import {{ bind }} from {json.dumps(asset.as_uri())};\n'
        'function mkEl(dataset) {\n'
        '  return { dataset, textContent: "", closest: () => null, querySelectorAll: () => [] };\n'
        '}\n'
        'const tdPt = mkEl({ text: "loc" });\n'
        'const tdList = mkEl({ text: "stops" });\n'
        'const tdNull = mkEl({ text: "empty" });\n'
        'const root = { dataset: {}, closest: () => null, querySelectorAll: (sel) => sel === "*" ? [tdPt, tdList, tdNull] : [] };\n'
        'bind(root, {\n'
        '  loc: { lat: 40.7128, lon: -74.006 },\n'
        '  stops: [{ lat: 40.7128, lon: -74.006 }, { lat: 34.0522, lon: -118.2437 }],\n'
        '  empty: null,\n'
        '});\n'
        'console.log(JSON.stringify({ pt: tdPt.textContent, list: tdList.textContent, empty: tdNull.textContent }));\n'
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_check],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out == {
        "pt": "40.7128, -74.0060",
        "list": "40.7128, -74.0060; 34.0522, -118.2437",
        "empty": "",
    }
