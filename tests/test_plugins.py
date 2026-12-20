"""Tests for extensible location & unit plugin protocols, OpaqueLocation fallback, and Citation label/meta."""
import dataclasses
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


def _assert_opaque_raster_v2(
    cite: laceleaf.Citation,
    expected_ref: str,
    expected_bytes: bytes,
) -> None:
    assert isinstance(cite.location, laceleaf.OpaqueLocation)
    assert cite.location.kind == "raster_region"
    assert cite.location.version == 2
    assert cite.location.payload == {"band": "nir", "x": 30, "y": 40}
    assert cite.ref == expected_ref
    assert cite.found_in == "tile.png"
    assert cite.label == "patch_v2"
    assert cite.meta == {"schema": "v2"}
    assert cite.path is not None
    assert Path(cite.path).read_bytes() == expected_bytes


def test_plugin_location_version_downgrade_opaque_and_multiversion_upgrade(tmp_path: Path) -> None:
    """Newer-version plugin citations degrade to OpaqueLocation under v1-only plugins and decode under v1+v2 plugins."""

    @dataclass(frozen=True, slots=True)
    class RasterRegionV1:
        x: int
        y: int
        kind = "raster_region"
        version = 1

        def to_record(self) -> dict[str, Any]:
            return {"x": self.x, "y": self.y}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> "RasterRegionV1":
            if version != 1:
                raise ValueError(f"v1 plugin cannot decode version {version}")
            return cls(int(data["x"]), int(data["y"]))

    @dataclass(frozen=True, slots=True)
    class RasterRegionV2:
        x: int
        y: int
        band: str = "rgb"
        kind = "raster_region"
        version = 2
        versions = (1, 2)

        def to_record(self) -> dict[str, Any]:
            return {"x": self.x, "y": self.y, "band": self.band}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 2) -> "RasterRegionV2":
            if version == 1:
                return cls(int(data["x"]), int(data["y"]), band="legacy")
            if version == 2:
                return cls(int(data["x"]), int(data["y"]), band=str(data["band"]))
            raise ValueError(f"unsupported version {version}")

    # Minimal valid 1x1 PNG bytes so the file is ingested as an image file
    img_bytes = (
        b"\x89PNG\r\n\x1a\n"
        b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
        b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    img_path = tmp_path / "tile.png"
    img_path.write_bytes(img_bytes)
    bucket_path = tmp_path / "raster.bucket"

    try:
        with laceleaf.open(bucket_path, create=True) as b:
            b.add_files("rasters", [img_path])
            file_ref = b.sql("SELECT unit_ref FROM rasters").fetchone()[0]

            # Write a v1 citation with v1 plugin
            laceleaf.register_location(RasterRegionV1)
            c_v1 = b.cite(
                file_ref,
                quote="old patch",
                location=RasterRegionV1(10, 20),
                label="patch_v1",
                meta={"schema": "v1"},
            )
            b.add_table("cites_v1", [{"id": 1, "cite": c_v1}], key="id", types={"cite": laceleaf.Citation})

            # Upgrade to v2 plugin and write a v2 citation
            laceleaf.register_location(RasterRegionV2)
            c_v2 = b.cite(
                file_ref,
                quote="nir patch",
                location=RasterRegionV2(30, 40, band="nir"),
                label="patch_v2",
                meta={"schema": "v2"},
            )
            b.add_table("cites_v2", [{"id": 1, "cite": c_v2}], key="id", types={"cite": laceleaf.Citation})

            # 1. Read with NO plugin registered -> OpaqueLocation, original file still readable
            laceleaf.unregister_location("raster_region")
            _assert_opaque_raster_v2(b.read(c_v2.ref), c_v2.ref, img_bytes)

            # 2. Register v1-only plugin (whose from_record rejects v2) -> v2 STILL degrades to OpaqueLocation
            laceleaf.register_location(RasterRegionV1)
            assert b.read(c_v1.ref).location == RasterRegionV1(10, 20)
            _assert_opaque_raster_v2(b.read(c_v2.ref), c_v2.ref, img_bytes)

            # 3. Register v2 plugin declaring versions=(1, 2) -> decodes BOTH v1 and v2 cleanly
            laceleaf.register_location(RasterRegionV2)
            decoded_v1 = b.read(c_v1.ref)
            assert decoded_v1.location == RasterRegionV2(10, 20, band="legacy")
            assert b.read(c_v2.ref).location == RasterRegionV2(30, 40, band="nir")

            # 4. Saving the v2-decoded v1 Citation into another table preserves the original v1 ref & payload
            assert decoded_v1.record()[3:6] == ("raster_region", 1, '{"x":10,"y":20}')
            b.add_table("copy_v1", [{"id": 1, "cite": decoded_v1}], key="id", types={"cite": laceleaf.Citation})
            copied_ref = b.sql("SELECT cite FROM copy_v1").fetchone()[0]
            assert copied_ref == c_v1.ref

            # Drop original carrier and switch back to v1-only -> copy_v1 still decodes cleanly as v1
            b.drop("cites_v1")
            laceleaf.unregister_location("raster_region")
            laceleaf.register_location(RasterRegionV1)
            assert b.read(copied_ref).location == RasterRegionV1(10, 20)
    finally:
        laceleaf.unregister_location("raster_region")


def test_multiversion_plugin_rejects_tampered_and_bounds_failed_citations(b) -> None:
    """Tampered location/ref/label or failing `readable_against` on a decoded v1 citation still fails with citation_mismatch."""

    @dataclass(frozen=True, slots=True)
    class PatchV1:
        slot: int
        kind = "patch_ver_loc"
        version = 1

        def to_record(self) -> dict[str, Any]:
            return {"slot": self.slot}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> "PatchV1":
            return cls(int(data["slot"]))

    @dataclass(frozen=True, slots=True)
    class PatchV2:
        slot: int
        mode: str = "v2"
        kind = "patch_ver_loc"
        version = 2
        versions = (1, 2)

        def to_record(self) -> dict[str, Any]:
            return {"slot": self.slot, "mode": self.mode}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 2) -> "PatchV2":
            if version == 1:
                return cls(int(data["slot"]), mode="legacy")
            return cls(int(data["slot"]), mode=str(data["mode"]))

    allow_bounds = True
    try:
        b.add_table("rows", [{"id": "r1", "max_slot": 10}], key="id")
        uref = b.sql("SELECT unit_ref FROM rows").fetchone()[0]

        laceleaf.register_location(PatchV1)
        c_v1 = b.cite(uref, quote="slot 3", location=PatchV1(3), label="orig")
        b.add_table("src_cites", [{"id": 1, "cite": c_v1}], key="id", types={"cite": laceleaf.Citation})

        laceleaf.register_location(
            PatchV2,
            readable_against=lambda loc, unit, is_files: allow_bounds and (not is_files) and loc.slot < int(unit["max_slot"]),
        )
        decoded = b.read(c_v1.ref)
        assert decoded.location == PatchV2(3, mode="legacy")

        bad_ref = decoded.ref[:-1] + ("0" if decoded.ref[-1] != "0" else "1")
        for idx, mutated in enumerate(
            [
                dataclasses.replace(decoded, location=PatchV2(99, mode="legacy")),
                dataclasses.replace(decoded, ref=bad_ref),
                dataclasses.replace(decoded, label="tampered"),
            ]
        ):
            with pytest.raises(laceleaf.LaceleafError) as exc:
                b.add_table(f"bad_{idx}", [{"id": 1, "cite": mutated}], key="id", types={"cite": laceleaf.Citation})
            assert exc.value.code == "citation_mismatch"

        allow_bounds = False
        with pytest.raises(laceleaf.LaceleafError) as exc_bounds:
            b.add_table("bad_bounds", [{"id": 1, "cite": decoded}], key="id", types={"cite": laceleaf.Citation})
        assert exc_bounds.value.code == "citation_mismatch"
    finally:
        laceleaf.unregister_location("patch_ver_loc")


def test_plugin_bounds_check_failure_raises_citation_mismatch_not_gone(b) -> None:
    """Plugin `readable_against` failure raises `citation_mismatch`, distinct from `gone` on deleted source."""
    allow_read = True

    @dataclass(frozen=True, slots=True)
    class BoundedLoc:
        slot: int
        kind = "bounded_plugin_loc"
        version = 1

        def to_record(self) -> dict[str, Any]:
            return {"slot": self.slot}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> "BoundedLoc":
            return cls(int(data["slot"]))

    laceleaf.register_location(
        BoundedLoc,
        readable_against=lambda loc, unit, is_files: allow_read and (not is_files) and loc.slot < int(unit["limit"]),
    )
    try:
        b.add_table("items", [{"id": "a", "limit": 5}], key="id")
        uref = b.sql("SELECT unit_ref FROM items").fetchone()[0]
        cite = b.cite(uref, quote="slot 2", location=BoundedLoc(2))
        b.add_table("refs", [{"id": 1, "cite": cite}], key="id", types={"cite": laceleaf.Citation})

        assert b.read(cite.ref).location == BoundedLoc(2)

        # Bounds check now returns False while source row is still live -> citation_mismatch
        allow_read = False
        with pytest.raises(laceleaf.LaceleafError) as exc_bounds:
            b.read(cite.ref)
        assert exc_bounds.value.code == "citation_mismatch"

        # Bounds check raising an exception also yields citation_mismatch
        def _boom(_loc: Any, _unit: Any, _is_files: bool) -> bool:
            raise RuntimeError("bounds exploded")

        laceleaf.register_location(BoundedLoc, readable_against=_boom)
        with pytest.raises(laceleaf.LaceleafError) as exc_boom:
            b.read(cite.ref)
        assert exc_boom.value.code == "citation_mismatch"

        # Deleting the target source row still raises gone (not citation_mismatch)
        allow_read = True
        laceleaf.register_location(
            BoundedLoc,
            readable_against=lambda loc, unit, is_files: (not is_files) and loc.slot < int(unit["limit"]),
        )
        b.delete_rows("items", keys=["a"])
        with pytest.raises(laceleaf.LaceleafError) as exc_gone:
            b.read(cite.ref)
        assert exc_gone.value.code == "gone"
    finally:
        laceleaf.unregister_location("bounded_plugin_loc")


def test_register_location_rejects_invalid_versions() -> None:
    @dataclass(frozen=True, slots=True)
    class VersionedLoc:
        v: int
        kind = "bad_versions_loc"
        version = 2

        def to_record(self) -> dict[str, Any]:
            return {"v": self.v}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 2) -> "VersionedLoc":
            return cls(int(data["v"]))

    bad_cases: list[Any] = [
        [],
        (),
        "2",
        b"2",
        {2},
        2,
        [0, 2],
        [-1, 2],
        [True, 2],
        [2.0],
        ["2"],
        [None, 2],
        [1, 3],  # missing resolved version=2
    ]
    try:
        for bad in bad_cases:
            with pytest.raises(laceleaf.LaceleafError) as exc:
                laceleaf.register_location(VersionedLoc, versions=bad)
            assert exc.value.code == "invalid_argument", f"expected invalid_argument for versions={bad!r}"

        # Also validate class-level `versions` attribute
        @dataclass(frozen=True, slots=True)
        class BadAttrLoc(VersionedLoc):
            versions = (1,)

        with pytest.raises(laceleaf.LaceleafError) as exc_attr:
            laceleaf.register_location(BadAttrLoc)
        assert exc_attr.value.code == "invalid_argument"
    finally:
        laceleaf.unregister_location("bad_versions_loc")
