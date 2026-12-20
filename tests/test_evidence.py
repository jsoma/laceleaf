"""Tests for multi-citation result evidence, <layer>_evidence views, liveness, and grouped display."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf.errors import LaceleafError


@dataclass(frozen=True, slots=True)
class MapPin:
    kind = "map_pin"
    version = 1
    crs: str
    x: float
    y: float

    def to_record(self) -> dict[str, Any]:
        return {"crs": self.crs, "x": self.x, "y": self.y}

    @classmethod
    def from_record(cls, data: Mapping[str, Any], version: int) -> MapPin:
        return cls(crs=str(data["crs"]), x=float(data["x"]), y=float(data["y"]))


@dataclass(frozen=True, slots=True)
class MapZone:
    kind = "map_zone"
    version = 1
    crs: str
    ring: tuple[tuple[float, float], ...]

    def to_record(self) -> dict[str, Any]:
        return {"crs": self.crs, "ring": [list(pt) for pt in self.ring]}

    @classmethod
    def from_record(cls, data: Mapping[str, Any], version: int) -> MapZone:
        return cls(crs=str(data["crs"]), ring=tuple((float(p[0]), float(p[1])) for p in data["ring"]))


@pytest.fixture()
def map_plugins():
    laceleaf.register_location(MapPin)
    laceleaf.register_location(MapZone)
    try:
        yield
    finally:
        laceleaf.unregister_location("map_pin")
        laceleaf.unregister_location("map_zone")
        laceleaf.unregister_display((MapPin, MapZone))
        laceleaf.unregister_display("citations")


def test_same_label_multiple_citations_empty_list_and_validation(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "filings",
        [
            {"id": "F-1", "body": "Caption filed Jan 5, 2026. Clerk stamp Jan 5, 2026."},
            {"id": "F-2", "body": "Undated notice."},
            {"id": "F-3", "body": "Bad cite list."},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"filed_at": str})
    def extract_date(row: laceleaf.Row) -> dict[str, Any]:
        if row["id"] == "F-1":
            return {
                "filed_at": "2026-01-05",
                "cite": [
                    row.cite("Caption filed Jan 5, 2026", field="body", label="filed_at", meta={"role": "caption"}),
                    row.cite("Clerk stamp Jan 5, 2026", field="body", label="filed_at", meta={"role": "clerk_stamp"}),
                ],
            }
        if row["id"] == "F-2":
            return {"filed_at": None, "cite": []}
        return {"filed_at": "bad", "cite": [None]}

    summary = b["filings"].run(extract_date, into="dates").summary
    assert summary.with_results == 2
    assert summary.failed == 1
    assert b.sql("SELECT code FROM dates_status WHERE last_attempt = 'failed'").fetchone() == ("citation_mismatch",)

    # F-1 has two distinct citations under the same label 'filed_at'.
    f1_ev = b["dates"].filter("filed_at = '2026-01-05'").evidence.citations()
    assert len(f1_ev) == 2
    assert [c.label for c in f1_ev] == ["filed_at", "filed_at"]
    assert {c.meta["role"] for c in f1_ev if c.meta} == {"caption", "clerk_stamp"}

    # F-2 has 0 evidence links and remains visible in the layer.
    f2_ref = b.sql("SELECT unit_ref FROM dates WHERE filed_at IS NULL").fetchone()
    assert f2_ref is not None
    assert b.sql("SELECT count(*) FROM dates_evidence WHERE result_ref = ?", [f2_ref[0]]).fetchone() == (0,)

    # Name collision protects <layer>_evidence.
    with pytest.raises(LaceleafError) as exc_info:
        b.add_table("dates_evidence", [{"id": 1}], key="id")
    assert exc_info.value.code == "name_collision"
    b.close()


def test_whole_set_multi_citation_and_downstream_pass_through(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "docs",
        [{"id": "D-1", "text": "Alpha clause and Beta clause"}],
        key="id",
    )

    @laceleaf.tool(columns={"tag": str}, input="selection")
    def emit_pairs(sel: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for unit in sel:
            c1 = unit.cite("Alpha clause", field="text", label="a")
            c2 = unit.cite("Beta clause", field="text", label="b")
            # Emit two results with identical (source, key) to exercise occurrence renaming!
            rows.append(unit.result(tag="first", cite=[c1, c2]))
            rows.append(unit.result(tag="second", cite=[c2]))
        return rows

    b["docs"].run(emit_pairs, into="pairs")
    assert b.sql("SELECT count(*) FROM pairs").fetchone() == (2,)
    assert b.sql("SELECT count(*) FROM pairs_evidence").fetchone() == (3,)
    first_cites = b["pairs"].filter("tag = 'first'").evidence.citations()
    second_cites = b["pairs"].filter("tag = 'second'").evidence.citations()
    assert {c.label for c in first_cites} == {"a", "b"}
    assert [c.label for c in second_cites] == ["b"]

    # Downstream tool can pass on a citation carried in pairs_evidence.
    @laceleaf.tool(columns={"summary": str})
    def keep_evidence(row: laceleaf.Row) -> dict[str, Any]:
        cites = [r[0] for r in b.sql("SELECT cite FROM pairs_evidence WHERE result_ref = ?", [row.ref]).fetchall()]
        return {"summary": f"{row['tag']}:{len(cites)}", "cite": cites}

    b["pairs"].run(keep_evidence, into="rolled")
    assert b.sql("SELECT count(*) FROM rolled_evidence").fetchone() == (3,)
    b.close()


def test_unsaved_run_preserves_multi_citation_list(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("docs", [{"id": "D-1", "text": "One and Two"}], key="id")

    @laceleaf.tool(columns={"ok": bool})
    def two_cites(row: laceleaf.Row) -> dict[str, Any]:
        return {
            "ok": True,
            "cite": [
                row.cite("One", field="text", label="first"),
                row.cite("Two", field="text", label="second"),
            ],
        }

    res = b["docs"].run(two_cites)
    assert len(res) == 1
    assert isinstance(res[0]["cite"], list)
    assert [c.label for c in res[0]["cite"]] == ["first", "second"]
    b.close()


def test_grouped_display_cross_kind_and_surface_fallback(tmp_path: Path, map_plugins: None) -> None:
    """Single-tier display registry supports per-location tuple keys and batch `'citations'` grouping."""
    calls: list[tuple[str, list[str | None]]] = []

    def render_shared_map(cites: Sequence[laceleaf.Citation]) -> laceleaf.DisplayView:
        crs = cites[0].location.crs
        labels = [c.label for c in cites]
        calls.append((crs, labels))
        return laceleaf.DisplayView(f"MAP({crs}): {labels}", f"<svg data-crs='{crs}'>{len(cites)}</svg>")

    def render_mixed_citations(cites: Sequence[laceleaf.Citation]) -> laceleaf.DisplayView:
        geo_by_crs: dict[str, list[laceleaf.Citation]] = {}
        others: list[laceleaf.Citation] = []
        for cite in cites:
            if isinstance(cite.location, (MapPin, MapZone)):
                geo_by_crs.setdefault(cite.location.crs, []).append(cite)
            else:
                others.append(cite)
        views = [render_shared_map(group) for group in geo_by_crs.values()]
        views.extend(laceleaf.units.display.as_display_view(laceleaf.show(c)) for c in others)
        return laceleaf.DisplayView("\n\n".join(v.text for v in views), "".join(v.markup for v in views))

    laceleaf.register_display((MapPin, MapZone), lambda cite: render_shared_map([cite]))
    laceleaf.register_display("citations", render_mixed_citations)

    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("items", [{"id": "I-1", "text": "hello world"}], key="id")

    @laceleaf.tool(columns={"name": str})
    def multi_surface(row: laceleaf.Row) -> dict[str, Any]:
        return {
            "name": "mixed",
            "cite": [
                row.cite(location=MapPin("EPSG:4326", -74.0, 40.7), label="p1"),
                row.cite(
                    location=MapZone("EPSG:4326", ((-74.1, 40.6), (-73.9, 40.6), (-73.9, 40.8), (-74.1, 40.6))),
                    label="z1",
                ),
                row.cite(location=MapPin("EPSG:3857", 100.0, 200.0), label="p_mercator"),
                row.cite("hello", field="text", label="quote"),
            ],
        }

    b["items"].run(multi_surface, into="mixed")
    view = b["mixed"].evidence.show()
    # Two map calls: EPSG:4326 combined MapPin + MapZone into ONE call; EPSG:3857 got its own; TextSpan fell back.
    assert len(calls) == 2
    by_crs = {crs: set(labels) for crs, labels in calls}
    assert by_crs == {"EPSG:4326": {"p1", "z1"}, "EPSG:3857": {"p_mercator"}}
    assert "data-crs='EPSG:4326'" in view._repr_html_()
    assert "data-crs='EPSG:3857'" in view._repr_html_()
    assert "hello" in view._repr_html_()

    # Single citation .show() uses the per-location tuple renderer seamlessly.
    calls.clear()
    single = b["mixed"].evidence.filter("label = 'p1'").citations()[0]
    single_view = single.show()
    assert calls == [("EPSG:4326", ["p1"])]
    assert "MAP(EPSG:4326): ['p1']" in str(single_view)

    # laceleaf.show(c1, c2) combines arguments directly.
    calls.clear()
    all_cites = b["mixed"].evidence.citations()
    geo_4326 = [c for c in all_cites if c.label in ("p1", "z1")]
    combined = laceleaf.show(*geo_4326)
    assert len(calls) == 1
    assert set(calls[0][1]) == {"p1", "z1"}
    assert "data-crs='EPSG:4326'" in combined._repr_html_()
    b.close()


def test_location_readable_against_and_method_show(tmp_path: Path) -> None:
    @dataclass(frozen=True, slots=True)
    class CustomLoc:
        kind = "custom_badge"
        version = 1
        tag: str

        def to_record(self) -> dict[str, Any]:
            return {"tag": self.tag}

        @classmethod
        def from_record(cls, data: Mapping[str, Any], version: int) -> CustomLoc:
            return cls(tag=str(data["tag"]))

        def show(self, citation: laceleaf.Citation) -> laceleaf.DisplayView:
            return laceleaf.DisplayView(f"BADGE:{self.tag}:{citation.label}", f"<span>{self.tag}</span>")

    laceleaf.register_location(CustomLoc, readable_against=lambda loc, unit, is_files: loc.tag != "stale")
    try:
        b = laceleaf.open(tmp_path / "b", create=True)
        b.add_table("rows", [{"id": "1"}], key="id")

        @laceleaf.tool(columns={"v": str})
        def tagger(row: laceleaf.Row) -> dict[str, Any]:
            return {"v": "ok", "cite": row.cite(location=CustomLoc("good"), label="badge")}

        b["rows"].run(tagger, into="tagged")
        cite = b["tagged"].evidence.citations()[0]
        shown = cite.show()
        assert str(shown) == "BADGE:good:badge"
        b.close()
    finally:
        laceleaf.unregister_location("custom_badge")


def test_relation_citations_and_evidence_show_with_installed_table_renderer(
    tmp_path: Path,
    map_plugins: None,
) -> None:
    """Two-citation result works with .citations(), .evidence.show() even when a 'relation' table renderer is installed, and laceleaf.render()."""
    table_calls: list[list[str]] = []
    map_calls: list[list[str | None]] = []

    def fake_table_renderer(relation: laceleaf.Relation, **_kwargs: Any) -> laceleaf.DisplayView:
        cols = list(relation.columns)
        table_calls.append(cols)
        return laceleaf.DisplayView("TABLE", "<table class='custom-nb'></table>")

    def fake_map_renderer(cites: Sequence[laceleaf.Citation]) -> laceleaf.DisplayView:
        labels = [c.label for c in cites]
        map_calls.append(labels)
        return laceleaf.DisplayView(f"GROUPMAP:{labels}", f"<svg class='shared-map'>{len(cites)}</svg>")

    laceleaf.register_display("relation", fake_table_renderer)
    laceleaf.register_display("citations", fake_map_renderer)
    try:
        b = laceleaf.open(tmp_path / "b", create=True)
        b.add_table("parcels", [{"id": "P-1"}], key="id")

        @laceleaf.tool(columns={"parcel_id": str})
        def tag(row: laceleaf.Row) -> dict[str, Any]:
            return {
                "parcel_id": row["id"],
                "cite": [
                    row.cite(location=MapPin("EPSG:4326", -74.0, 40.7), label="route_intersection"),
                    row.cite(
                        location=MapZone("EPSG:4326", ((-74.1, 40.6), (-73.9, 40.6), (-73.9, 40.8), (-74.1, 40.6))),
                        label="flood_zone",
                    ),
                ],
            }

        b["parcels"].run(tag, into="parcel_geo")

        # 1. Relation.citations() returns a CitationList (plain list subclass with .show()/.render()).
        layer_cites = b["parcel_geo"].citations()
        filtered_cites = b["parcel_geo"].filter("parcel_id = 'P-1'").citations()
        assert isinstance(layer_cites, list) and isinstance(layer_cites, laceleaf.CitationList)
        assert {c.label for c in layer_cites} == {"route_intersection", "flood_zone"}
        assert {c.label for c in filtered_cites} == {"route_intersection", "flood_zone"}
        assert "<svg class='shared-map'>2</svg>" in layer_cites.show()._repr_html_()
        assert "<svg class='shared-map'>2</svg>" in str(layer_cites.render(format="html"))
        map_calls.clear()

        # 2. Installed 'relation' table renderer handles b["parcel_geo"].show()
        #    but does NOT disable grouped b["parcel_geo"].evidence.show()!
        tbl_view = b["parcel_geo"].show()
        assert "<table class='custom-nb'>" in tbl_view._repr_html_()
        assert len(table_calls) == 1

        ev_view = b["parcel_geo"].evidence.show()
        assert "<svg class='shared-map'>2</svg>" in ev_view._repr_html_()
        assert len(map_calls) == 1 and set(map_calls[0]) == {"route_intersection", "flood_zone"}
        assert len(table_calls) == 1  # table callback was NOT called for .evidence.show()

        # Explicit as_table=True still opts into table view when desired.
        as_tbl = b["parcel_geo"].evidence.show(as_table=True)
        assert "<table class='custom-nb'>" in as_tbl._repr_html_()
        assert len(table_calls) == 2

        # 3. laceleaf.render() uses the exact same renderer pipeline for external HTML/text/bundle export.
        html_out = laceleaf.render(b["parcel_geo"].evidence, format="html")
        text_out = laceleaf.render(*layer_cites, format="text")
        bundle_out = laceleaf.render(layer_cites, format="bundle")
        assert isinstance(html_out, str) and "<svg class='shared-map'>2</svg>" in html_out
        assert isinstance(text_out, str) and "GROUPMAP:" in text_out
        assert isinstance(bundle_out, dict) and "<svg class='shared-map'>2</svg>" in bundle_out["text/html"]

        saved = ev_view.save(tmp_path / "out" / "evidence.html")
        saved_text = saved.read_text(encoding="utf-8")
        assert saved_text.startswith("<!doctype html>") and "<svg class='shared-map'>2</svg>" in saved_text
        b.close()
    finally:
        laceleaf.unregister_display("relation")
        laceleaf.unregister_display("citations")


def test_pydantic_model_settings_track_the_public_json_schema(tmp_path: Path) -> None:
    from pydantic import BaseModel, field_validator

    class ModelA(BaseModel):
        tag: str

        @field_validator("tag")
        @classmethod
        def _clean(cls, v: str) -> str:
            return v.strip().lower()

    class ModelB(BaseModel):
        tag: str

        @field_validator("tag")
        @classmethod
        def _clean(cls, v: str) -> str:
            return v.strip().upper()

    ModelB.__name__ = "ModelA"
    assert ModelA.model_json_schema() == ModelB.model_json_schema()

    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("items", [{"id": "1", "val": "  AbC  "}], key="id")

    @laceleaf.tool(columns={"tag": str})
    def normalize(row: laceleaf.Row, *, schema: type[BaseModel]) -> dict[str, Any]:
        return {"tag": schema.model_validate({"tag": row["val"]}).tag}

    assert b["items"].run(normalize(schema=ModelA), into="norm").summary.with_results == 1
    assert b.sql("SELECT tag FROM norm").fetchone() == ("abc",)

    assert b["items"].run(normalize(schema=ModelB), into="norm").summary.reused == 1

    class Expanded(ModelA):
        extra: int = 0

    Expanded.__name__ = ModelA.__name__
    assert b["items"].plan(normalize(schema=Expanded), into="norm").rerun == {"settings changed": 1}
    b.close()


def test_pydantic_computed_field_fingerprint_stable_across_fresh_processes(tmp_path: Path) -> None:
    """An unchanged Pydantic BaseModel with @computed_field @property produces identical fingerprints across processes."""
    import os
    import subprocess
    import sys

    script = (
        "from functools import cached_property\n"
        "from pydantic import BaseModel, computed_field, field_validator\n"
        "from laceleaf.core.spec import digest, fingerprint\n"
        "class Item(BaseModel):\n"
        "    name: str\n"
        "    @field_validator('name', mode='after')\n"
        "    @classmethod\n"
        "    def _clean(cls, v: str) -> str:\n"
        "        return v.strip()\n"
        "    @computed_field\n"
        "    @property\n"
        "    def upper_name(self) -> str:\n"
        "        return self.name.upper()\n"
        "    @computed_field\n"
        "    @cached_property\n"
        "    def lower_name(self) -> str:\n"
        "        return self.name.lower()\n"
        "print(digest(fingerprint(Item)))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    p1 = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True)
    p2 = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True)
    assert p1.stdout.strip() == p2.stdout.strip() and len(p1.stdout.strip()) == 16

    # The schema stays identical when only the computed property body changes.
    changed_script = script.replace("return self.name.upper()", "return self.name.title()")
    p3 = subprocess.run([sys.executable, "-c", changed_script], capture_output=True, text=True, env=env, check=True)
    assert p3.stdout.strip() == p1.stdout.strip()


