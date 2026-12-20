"""Tests for extensible location & unit plugin protocols, OpaqueLocation fallback, and Citation label/meta."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import laceleaf


@dataclass(frozen=True, slots=True)
class DummyCoord:
    x: float
    y: float
    crs: str = "EPSG:4326"

    kind = "dummy_coord"
    version = 1

    def to_record(self) -> dict[str, Any]:
        return {"x": self.x, "y": self.y, "crs": self.crs}

    @classmethod
    def from_record(cls, data: dict[str, Any], version: int = 1) -> "DummyCoord":
        assert version == 1
        return cls(float(data["x"]), float(data["y"]), str(data["crs"]))


def test_plugin_location_roundtrip_opaque_fallback_and_label_meta(tmp_path):
    bucket_path = tmp_path / "geo.bucket"
    laceleaf.register_location(DummyCoord)
    laceleaf.register_display("dummy_coord", lambda c: f"MAP:{c.label}:{c.location.x},{c.location.y}")
    try:
        with laceleaf.open(bucket_path, create=True) as b:
            b.add_table(
                "parcels",
                [{"id": "P1", "name": "River Lot"}],
                key="id",
            )

            @laceleaf.tool(columns={"zone_cite": laceleaf.Citation, "cross_cite": laceleaf.Citation})
            def locate_parcel(row):
                return {
                    "zone_cite": row.cite(
                        quote="River Lot",
                        location=DummyCoord(-83.743, 42.280),
                        label="flood_zone",
                        meta={"edition": "2026-Q1", "crs": "EPSG:4326"},
                    ),
                    "cross_cite": row.cite(
                        quote="River Lot",
                        location=DummyCoord(-83.743, 42.280),
                        label="route_intersection",
                        meta={"edition": "2026-Q1", "route": "US-23"},
                    ),
                }

            s = b.run(locate_parcel, over="parcels", into="located").summary
            assert s.with_results == 1
            z_ref, c_ref = b.sql("SELECT zone_cite, cross_cite FROM located").fetchone()
            assert z_ref != c_ref  # distinct labels/meta produce distinct citation refs

            z_cite = b.read(z_ref)
            assert isinstance(z_cite.location, DummyCoord)
            assert z_cite.label == "flood_zone"
            assert z_cite.meta == {"edition": "2026-Q1", "crs": "EPSG:4326"}
            assert z_cite.show() == "MAP:flood_zone:-83.743,42.28"

            # Unregister plugin -> reopening returns OpaqueLocation with label/meta/fallback intact
            laceleaf.unregister_location("dummy_coord")
            laceleaf.unregister_display("dummy_coord")

            opaque = b.read(z_ref)
            assert isinstance(opaque.location, laceleaf.OpaqueLocation)
            assert opaque.location.kind == "dummy_coord"
            assert opaque.location.version == 1
            assert opaque.location.payload == {"crs": "EPSG:4326", "x": -83.743, "y": 42.28}
            assert opaque.label == "flood_zone"
            assert opaque.meta == {"edition": "2026-Q1", "crs": "EPSG:4326"}
            fallback_html = opaque.show()._repr_html_()
            assert "flood_zone" in fallback_html and "dummy_coord" in fallback_html

            # Re-registering restores typed location + map display on the exact same ref
            laceleaf.register_location(DummyCoord)
            laceleaf.register_display("dummy_coord", lambda c: f"MAP:{c.label}:{c.location.x},{c.location.y}")
            restored = b.read(z_ref)
            assert isinstance(restored.location, DummyCoord)
            assert restored.show() == "MAP:flood_zone:-83.743,42.28"

            # Changing source row makes the plugin citation gone (even when plugin is uninstalled!)
            b.add_table("parcels", [{"id": "P1", "name": "River Lot Amended"}], key="id")
            laceleaf.unregister_location("dummy_coord")
            with pytest.raises(laceleaf.LaceleafError) as exc:
                b.read(z_ref)
            assert exc.value.code == "gone"
    finally:
        laceleaf.unregister_location("dummy_coord")
        laceleaf.unregister_display("dummy_coord")


def test_builtin_citation_label_and_meta_distinct_refs(b):
    b.add_table("notes", [{"id": 1, "body": "Flood zone intersects Main St"}], key="id")

    @laceleaf.tool(columns={"c1": laceleaf.Citation, "c2": laceleaf.Citation})
    def tag(row):
        return {
            "c1": row.cite("Flood zone", field="body", label="hazard", meta={"severity": "high"}),
            "c2": row.cite("Flood zone", field="body", label="mention"),
        }

    assert b.run(tag, over="notes", into="tagged").summary.with_results == 1
    r1, r2 = b.sql("SELECT c1, c2 FROM tagged").fetchone()
    assert r1 != r2
    c1, c2 = b.read(r1), b.read(r2)
    assert c1.label == "hazard" and c1.meta == {"severity": "high"}
    assert c2.label == "mention" and c2.meta is None


def test_unit_adapter_plugin_end_to_end_and_staleness(b, tmp_path):
    items_file = tmp_path / "parcels.jsonitems"
    items_file.write_text(
        json.dumps([
            {"id": "p1", "owner": "Alice", "x": -83.74, "y": 42.28},
            {"id": "p2", "owner": "Bob", "x": -83.75, "y": 42.29},
        ]),
        encoding="utf-8",
    )

    def enum_items(path: Path):
        return [(item["id"], item) for item in json.loads(path.read_text(encoding="utf-8"))]

    laceleaf.register_location(DummyCoord)
    laceleaf.register_unit_adapter("json_item", suffixes=[".jsonitems"], enumerate_file=enum_items)
    try:
        b.add_files("maps", [items_file])
        units_rel = b.parts("maps", "json_item")
        assert units_rel.count("*").fetchall()[0][0] == 2

        @laceleaf.tool(columns={"owner": str})
        def inspect_item(unit: laceleaf.PluginUnit):
            return {
                "owner": unit["owner"],
                "cite": unit.cite(
                    quote=unit["owner"],
                    location=DummyCoord(unit["x"], unit["y"]),
                    label="feature",
                ),
            }

        assert b.run(inspect_item, over=units_rel, into="inspected").summary.with_results == 2
        rows = b.sql("SELECT owner, cite FROM inspected ORDER BY owner").fetchall()
        assert [r[0] for r in rows] == ["Alice", "Bob"]
        alice_cite = b.read(rows[0][1])
        assert isinstance(alice_cite.location, DummyCoord) and alice_cite.label == "feature"

        # Reuse on unchanged rerun
        assert b.plan(inspect_item, over=b.parts("maps", "json_item"), into="inspected").reused == 2

        # Replacing the file makes old plugin-unit citations gone and exposes new versioned units
        items_file.write_text(
            json.dumps([
                {"id": "p1", "owner": "Alice Revised", "x": -83.74, "y": 42.28},
                {"id": "p2", "owner": "Bob", "x": -83.75, "y": 42.29},
            ]),
            encoding="utf-8",
        )
        assert b.add_files("maps", [items_file]).summary.changed == 1
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.read(rows[0][1])
        assert exc.value.code == "gone"
        assert b.run(inspect_item, over=b.parts("maps", "json_item"), into="inspected").summary.with_results == 2
    finally:
        laceleaf.unregister_unit_adapter("json_item")
        laceleaf.unregister_location("dummy_coord")


def test_unit_adapter_duplicate_id_rejected_and_bounded_enumeration_count(b, tmp_path):
    # 1. Duplicate unit_id within one file is rejected; same unit_id across two files is allowed
    dup_file = tmp_path / "dup.jsonitems"
    dup_file.write_text(
        json.dumps([{"id": "same", "value": 1}, {"id": "same", "value": 2}]),
        encoding="utf-8",
    )
    a_file = tmp_path / "a.jsonitems"
    b_file = tmp_path / "b.jsonitems"
    a_file.write_text(json.dumps([{"id": "same", "value": 10}]), encoding="utf-8")
    b_file.write_text(json.dumps([{"id": "same", "value": 20}]), encoding="utf-8")

    # 2. 50-feature file must NOT be re-enumerated once per feature during a run
    many_file = tmp_path / "many.jsonitems"
    many_file.write_text(
        json.dumps([{"id": f"f{i}", "value": i} for i in range(50)]),
        encoding="utf-8",
    )
    enum_calls: list[str] = []

    def counting_enum(path: Path):
        enum_calls.append(path.name)
        return [(item["id"], item) for item in json.loads(path.read_text(encoding="utf-8"))]

    laceleaf.register_unit_adapter("json_item", suffixes=[".jsonitems"], enumerate_file=counting_enum)
    try:
        b.add_files("dups", [dup_file])
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.parts("dups", "json_item")
        assert exc.value.code == "duplicate_key"

        b.add_files("pair", [a_file, b_file])
        pair_units = b.parts("pair", "json_item")
        assert pair_units.count("*").fetchall()[0][0] == 2

        @laceleaf.tool(columns={"val": int})
        def read_val(unit: laceleaf.PluginUnit):
            return {"val": unit["value"]}

        assert b.run(read_val, over=pair_units, into="pair_vals").summary.with_results == 2
        assert sorted(r[0] for r in b.sql("SELECT val FROM pair_vals").fetchall()) == [10, 20]

        b.add_files("many", [many_file])
        many_units = b.parts("many", "json_item")
        enum_calls.clear()
        assert b.run(read_val, over=many_units, into="many_vals").summary.with_results == 50
        # 1 enumeration in _verify_current_refs + 1 enumeration in _plugin_units_table (not 50!)
        assert len(enum_calls) <= 2, f"expected bounded enumerations, got {len(enum_calls)}"
        assert b.sql("SELECT count(*), sum(val) FROM many_vals").fetchone() == (50, sum(range(50)))
    finally:
        laceleaf.unregister_unit_adapter("json_item")



@pytest.mark.parametrize("ref_only", [False, True])
@pytest.mark.parametrize("previous", ["saved", "preview", "group"])
def test_plugin_part_reuse_tracks_enumerated_data(b, tmp_path, ref_only, previous):
    path = tmp_path / "owners.demo"
    path.write_text("unchanged bytes")
    b.add_files("maps", [path])
    owners = {"1": "Alice", "2": "Casey"}

    def enumerate_parts(path):
        return [(key, {"nested": {"owner": value}}) for key, value in owners.items()]

    @laceleaf.tool(columns={"observed": str})
    def report(unit: laceleaf.PluginUnit):
        return {"observed": unit["nested"]["owner"]}

    @laceleaf.tool(columns={"observed": str}, input="selection")
    def grouped(units: laceleaf.Selection):
        return {"observed": ",".join(sorted(unit["nested"]["owner"] for unit in units))}

    def selection():
        parts = b.parts("maps", "demo")
        return parts.project("unit_ref") if ref_only else parts

    tool = grouped if previous == "group" else report
    laceleaf.register_unit_adapter("demo", suffixes=[".demo"], enumerate_file=enumerate_parts)
    try:
        before = selection()
        refs = before.project("unit_ref").fetchall()
        b.run(tool, over=before, into=None if previous == "preview" else "reported", strict=True)
        owners["1"] = "Bob"
        after = selection()
        assert after.project("unit_ref").fetchall() == refs
        plan = b.plan(tool, over=after, into="reported")
        assert (plan.to_run, plan.reused) == (1, 0 if previous == "group" else 1)
        result = b.run(tool, over=after, into="reported", strict=True).summary
        assert result.processed == 1
        assert result.reused_from_preview == int(previous == "preview")
        assert b.sql("SELECT observed FROM reported ORDER BY observed").fetchall() == (
            [("Bob,Casey",)] if previous == "group" else [("Bob",), ("Casey",)]
        )
        assert b.plan(tool, over=after, into="reported").to_run == 0
    finally:
        laceleaf.unregister_unit_adapter("demo")
