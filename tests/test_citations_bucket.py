"""Citations through `Core`: registry storage and packing, the checks a citation passes before it is saved, which
units may forward which citations, and how chains and pages resolve across layers, attached editions and close."""
from __future__ import annotations

import dataclasses
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, make_wav

import laceleaf
from laceleaf.citations import CITATION_REGISTRY_NAME
from laceleaf.core.engine import Core, pin_inputs
from laceleaf.errors import LaceleafError
from laceleaf.pipeline import calls as run_core
from laceleaf.sources import files as file_sources
from laceleaf.storage.sqlite import SQLiteCatalog
from laceleaf.units import Box, Citation, TextSpan, TimeRange, WholeFile, WholeUnit


@pytest.fixture
def core(tmp_path: Path) -> Core:
    root = tmp_path / "bucket"
    return Core(SQLiteCatalog(root), root)


def _tiny_png(width: int, height: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def test_citation_list_column_evidence_view_and_registry_compaction(core: Core) -> None:
    cols = [r["column_name"] for r in core.query_rows("DESCRIBE SELECT * FROM citations")]
    assert cols == ["cite", "unit_ref", "source", "kind", "version", "location_json", "quote", "label", "meta_json"]

    core.write_keyed("docs", [{"id": i, "text": f"alpha-{i} signal-{i}"} for i in range(1, 37)], keys=["id"])
    doc_refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM docs")}
    c1 = core.cite(doc_refs[1], "alpha-1", field="text", label="primary")
    c2 = core.cite(doc_refs[1], "signal-1", field="text", label="secondary")

    with core.catalog.read() as rev:
        pin = pin_inputs(rev, sources=["docs"])
    core.publish_derived("findings", [{"input_unit_ref": doc_refs[1], "finding": "f1", "cite": [c1, c2]}], pin=pin, cite_columns=["cite"])
    f_row = core.query_rows("SELECT unit_ref, cite FROM findings")[0]
    assert f_row["cite"] == [c1.ref, c2.ref]
    assert core.query_rows("SELECT result_ref, label, cite FROM findings_evidence ORDER BY label") == [
        {"result_ref": f_row["unit_ref"], "label": "primary", "cite": c1.ref},
        {"result_ref": f_row["unit_ref"], "label": "secondary", "cite": c2.ref},
    ]

    # 35 separate appends trigger `_laceleaf_citations` compaction past MAX_PARTS=32
    for idx in range(2, 37):
        ci = core.cite(doc_refs[idx], f"alpha-{idx}", field="text")
        core.write_keyed("notes", [{"id": idx, "cite": ci}], keys=["id"], cite_columns=["cite"] if idx == 2 else ())
    with core.catalog.read() as rev:
        assert len(rev.relations[CITATION_REGISTRY_NAME].parts) <= 32
        assert CITATION_REGISTRY_NAME not in core.public_relation_names(rev)
    counts = core.query_rows("SELECT cite, count(*) AS n FROM citations GROUP BY cite")
    assert all(r["n"] == 1 for r in counts) and len(counts) == 37


def test_registry_packing_bounds_versions_of_one_citation(core: Core, monkeypatch):
    import pyarrow.parquet as pq

    from laceleaf.core import engine as core_module

    monkeypatch.setattr(core_module, "MAX_PARTS", 3)
    core.write_keyed("docs", [{"id": 1, "text": "example"}], keys=["id"])
    target = core.query_rows("SELECT unit_ref FROM docs")[0]["unit_ref"]
    cite = core.cite(target, "example", field="text")
    for i in range(10):
        core.write_keyed(
            "notes", [{"id": i, "cite": dataclasses.replace(cite, found_in=f"source{i}")}], keys=["id"], cite_columns=["cite"]
        )

    with core.catalog.read() as rev:
        parts = rev.relations[CITATION_REGISTRY_NAME].parts
        assert sum(pq.read_metadata(core.data_dir / p).num_rows for p in parts) <= 3
    assert core.query_rows("SELECT source FROM _laceleaf_citations") == [{"source": "source9"}]


def test_restoring_a_snapshot_removes_later_citations_and_frees_their_registry_parts(core: Core) -> None:
    core.write_keyed("docs", [{"id": 1, "text": "hello world"}], keys=["id"])
    doc_ref = core.query_rows("SELECT unit_ref FROM docs")[0]["unit_ref"]
    core.snapshot("before_cites")

    c = core.cite(doc_ref, "hello", field="text")
    assert core.read(c.ref).quote == "hello"

    core.write_keyed("t1", [{"id": 1, "cite": c}], keys=["id"], cite_columns=["cite"])

    with core.catalog.read() as pinned:
        reg_parts = list(pinned.relations[CITATION_REGISTRY_NAME].parts)
        core.restore("before_cites")
        assert core.query_rows("SELECT * FROM citations") == []
        with pytest.raises(LaceleafError) as exc_restored:
            core.read(c.ref)
        assert exc_restored.value.code == "gone"
        unlinked_during: list[str] = []
        core.catalog.reclaim(reg_parts, unlink=unlinked_during.append)
        assert unlinked_during == []

    unlinked_after: list[str] = []
    core.catalog.reclaim(reg_parts, unlink=unlinked_after.append)
    assert set(unlinked_after) == set(reg_parts)


def test_name_guards_on_citation_relations_and_saved_views(core: Core) -> None:
    core.write_keyed("notes", [{"id": 1, "body": "Example note"}], keys=["id"])
    ref = core.query_rows("SELECT unit_ref FROM notes")[0]["unit_ref"]
    core.write_keyed("carriers", [{"id": 1, "cite": core.cite(ref, "Example")}], keys=["id"], cite_columns=["cite"])

    for protected in ("citations", CITATION_REGISTRY_NAME):
        with pytest.raises(LaceleafError) as exc_drop:
            core.drop(protected)
        assert exc_drop.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc_self:
        core.save_view("v_self", "SELECT 1 AS x", dependencies=["v_self"])
    assert exc_self.value.code == "cycle"
    with pytest.raises(LaceleafError) as exc_dang:
        core.save_view("v_dang", "SELECT 1 AS x", dependencies=["does_not_exist"])
    assert exc_dang.value.code == "unknown_name"
    with pytest.raises(LaceleafError) as exc_case:
        core.save_view("Notes", "SELECT 1 AS x")
    assert exc_case.value.code == "name_collision"

    core.write_keyed("other_evidence", [{"id": 1}], keys=["id"])
    with pytest.raises(LaceleafError) as exc_ev2:
        core.write_keyed("other", [{"id": 1, "cite": None}], keys=["id"], cite_columns=["cite"])
    assert exc_ev2.value.code == "name_collision"


def test_stale_publish_derived_never_aborts_live_units_or_evicts_unsaved(core: Core) -> None:
    core.write_keyed("docs", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}], keys=["id"])
    core.write_keyed("rules", [{"id": 1, "v": "v1"}], keys=["id"])
    rows = core.query_rows("SELECT id, unit_ref FROM docs ORDER BY id")
    u1, u2 = rows[0]["unit_ref"], rows[1]["unit_ref"]

    with core.catalog.read() as rev1:
        pin1 = pin_inputs(rev1, sources=["docs"])
    c1 = core.cite(u1, "alpha", field="text")
    c2 = core.cite(u2, "beta", field="text")
    core.write_keyed("docs", [{"id": 2, "text": "beta-edited"}], keys=["id"])

    pub = core.publish_derived(
        "answers",
        [{"input_unit_ref": u1, "val": "ok1", "cite": c1}, {"input_unit_ref": u2, "val": "stale2", "cite": c2}],
        pin=pin1,
        cite_columns=["cite"],
    )
    assert (pub.published, pub.stale) == (1, 1)
    assert core.query_rows("SELECT val, cite FROM answers") == [{"val": "ok1", "cite": c1.ref}]
    assert [r["cite"] for r in core.query_rows("SELECT cite FROM citations")] == [c1.ref]

    with core.catalog.read() as rev2:
        pin2 = pin_inputs(rev2, sources=["docs"], references=["rules"])
    c_fresh = core.cite(u1, "alpha", field="text", label="still_unsaved")
    core.write_keyed("rules", [{"id": 1, "v": "v2"}], keys=["id"])
    pub_stale = core.publish_derived("ref_answers", [{"input_unit_ref": u1, "val": "stale", "cite": c_fresh}], pin=pin2, cite_columns=["cite"])
    assert (pub_stale.published, pub_stale.stale) == (0, 1)
    assert core.read(c_fresh.ref).quote == "alpha"

    # Aborting an outer transaction (both raw catalog.write() and core.transaction()) never evicts unsaved citations (#7795)
    with core.catalog.read() as rev3:
        pin3 = pin_inputs(rev3, sources=["docs"])
    c_abort = core.cite(u1, "alpha", field="text", label="abort_test")
    for ctx_factory in (core.catalog.write, core.transaction):
        with pytest.raises(RuntimeError, match="abort"):
            with ctx_factory() as tx:
                core.publish_derived(
                    "aborted_out",
                    [{"input_unit_ref": u1, "val": "x", "cite": c_abort}],
                    pin=pin3,
                    cite_columns=["cite"],
                    _transaction=tx,
                )
                raise RuntimeError("abort")
        core.write_keyed("unrelated_bump", [{"id": 1, "v": str(ctx_factory.__name__)}], keys=["id"])
        assert core.read(c_abort.ref).quote == "alpha"


def test_files_add_and_refresh_probes_preserve_file_and_page_citations(core: Core, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end integration with Step 3 Files+Probe (`file_sources`): citations survive `refresh_probes` cleanly."""
    src_dir = tmp_path / "inbox"
    src_dir.mkdir(exist_ok=True)
    pdf_path = make_pdf(src_dir / "filing.pdf", ["Page one text.", "Page two text."])

    file_sources.add_files(core, "pdfs", [pdf_path], root=src_dir)
    file_row = core.query_rows("SELECT unit_ref, file, page_count FROM pdfs")[0]
    assert file_row["page_count"] == 2
    file_ref = file_row["unit_ref"]
    page2_ref = file_ref.replace(".0", "p2.0")

    c_file = core.cite(file_ref)
    c_page2 = core.cite(page2_ref, bbox=(0.1, 0.1, 0.8, 0.3), label="box_p2")
    core.write_keyed("notes", [{"id": 1, "cite_file": c_file, "cite_page": c_page2}], keys=["id"], cite_columns=["cite_file", "cite_page"])
    assert {r["cite"] for r in core.query_rows("SELECT cite FROM citations")} == {c_file.ref, c_page2.ref}
    assert core.query_rows("SELECT cite_page(cite_page) AS p FROM notes") == [{"p": 2}]

    monkeypatch.setattr(file_sources, "PROBE_VERSION", file_sources.PROBE_VERSION + 1)
    assert file_sources.refresh_probes(core, "pdfs").refreshed == 1
    assert core.query_rows("SELECT unit_ref FROM pdfs")[0]["unit_ref"] == file_ref
    assert core.read(c_file.ref).unit_ref == file_ref and core.read(c_page2.ref).page == 2
    assert {r["cite"] for r in core.query_rows("SELECT cite FROM citations")} == {c_file.ref, c_page2.ref}


def test_file_text_span_derives_quote_from_retained_bytes_and_rejects_conflict(core: Core, tmp_path: Path) -> None:
    """Codex #7791 + Claude #7793: CSV and PDF text spans resolve against retained bytes and reject conflicting quotes."""
    src_dir = tmp_path / "inbox"
    src_dir.mkdir(exist_ok=True)
    csv_path = src_dir / "awards.csv"
    csv_path.write_text("id,vendor\n1,old\n", encoding="utf-8")
    pdf_path = make_pdf(src_dir / "filing.pdf", ["Alpha contract filing.", "Beta transit budget.", ""])

    file_sources.add_files(core, "raw", [csv_path, pdf_path], root=src_dir)
    rows = {r["file"]: r["unit_ref"] for r in core.query_rows("SELECT file, unit_ref FROM raw")}
    csv_ref = rows["awards.csv"]
    pdf_page1 = rows["filing.pdf"].replace(".0", "p1.0")

    # Exact #7791 case 1: `core.cite(csv_ref, "old")` finds characters 12-15 in retained CSV
    c_old = core.cite(csv_ref, "old")
    assert isinstance(c_old.location, TextSpan) and (c_old.start, c_old.end) == (12, 15)
    assert c_old.quote == "old" and c_old.text == "id,vendor\n1,old\n"
    core.write_keyed("awards", [{"id": 1, "vendor": "old", "cite": c_old}], keys=["id"], cite_columns=["cite"])
    assert core.read(c_old.ref).quote == "old"

    # Exact #7791 case 2: conflicting explicit quote against location=TextSpan(12, 15) is rejected BEFORE saving
    with pytest.raises(LaceleafError) as exc_conflict:
        core.cite(csv_ref, "XYZ", location=TextSpan(12, 15))
    assert exc_conflict.value.code == "citation_mismatch"

    # Direct TextSpan(12, 15) without explicit quote derives "old" from retained bytes
    c_span = core.cite(csv_ref, location=TextSpan(12, 15))
    assert c_span.quote == "old"

    # PDF page text span resolves via page_text, rejects conflicting quote, and rejects page disagreements (#7795)
    c_pdf_text = core.cite(pdf_page1, "Alpha contract")
    assert c_pdf_text.quote == "Alpha contract" and c_pdf_text.page == 1
    core.write_keyed("pdf_notes", [{"id": 1, "cite": c_pdf_text}], keys=["id"], cite_columns=["cite"])
    assert core.read(c_pdf_text.ref).quote == "Alpha contract"
    with pytest.raises(LaceleafError) as exc_pdf_bad:
        core.cite(pdf_page1, "WRONG", location=TextSpan(0, 5, page=1))
    assert exc_pdf_bad.value.code == "citation_mismatch"
    with pytest.raises(LaceleafError) as exc_wrong_page:
        core.cite(pdf_page1, "Beta ", location=TextSpan(0, 5, page=2))
    assert exc_wrong_page.value.code == "citation_mismatch"
    with pytest.raises(LaceleafError) as exc_wrong_box_page:
        core.cite(pdf_page1, location=Box(0.1, 0.1, 0.5, 0.5, page=2))
    assert exc_wrong_box_page.value.code == "citation_mismatch"
    c_norm = core.cite(pdf_page1, location=TextSpan(0, 5))
    assert c_norm.page == 1 and c_norm.quote == "Alpha"

    # A page with no text (a scan) can still be cited by its empty span.
    blank = core.cite(rows["filing.pdf"].replace(".0", "p3.0"), location=TextSpan(0, 0))
    assert blank.quote == "" and blank.page == 3
    core.write_keyed("blank_notes", [{"id": 1, "cite": blank}], keys=["id"], cite_columns=["cite"])


def test_row_cite_defaults_to_the_text_column_and_covers_several_pieces(core: Core) -> None:
    core.write_keyed("docs", [{"id": 1, "text": "doc-1 alpha beta", "note": "x"}], keys=["id"])
    ref = core.query_rows("SELECT unit_ref FROM docs")[0]["unit_ref"]
    assert core.cite(ref, "alpha").location.field == "text"
    with pytest.raises(LaceleafError) as exc_at:
        core.cite(ref, field="text", at=0)
    assert exc_at.value.code == "citation_mismatch"

    c_multi = core.cite(ref, field="text", spans=[(0, 5), (12, 16)])
    assert c_multi.quote == "doc-1 beta"
    core.write_keyed("spans_rel", [{"id": 1, "cite": c_multi}], keys=["id"], cite_columns=["cite"])
    assert core.read(c_multi.ref).location == c_multi.location


def test_boxes_and_time_ranges_with_different_quotes_are_different_citations(core: Core, tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "page.pdf", ["Box content."])
    wav_path = make_wav(tmp_path / "clip.wav", 3.0)
    file_sources.add_files(core, "media", [pdf_path, wav_path], root=tmp_path)
    refs = {r["file"]: r["unit_ref"] for r in core.query_rows("SELECT file, unit_ref FROM media")}
    page1_ref = refs["page.pdf"].replace(".0", "p1.0")

    cites = [
        core.cite(page1_ref, "A", bbox=(0.1, 0.1, 0.5, 0.5)),
        core.cite(page1_ref, "B", bbox=(0.1, 0.1, 0.5, 0.5)),
        core.cite(refs["clip.wav"], "A", t0=1.0, t1=2.0),
        core.cite(refs["clip.wav"], "B", t0=1.0, t1=2.0),
    ]
    core.write_keyed("media_notes", [{"id": i, "cite": c} for i, c in enumerate(cites)], keys=["id"], cite_columns=["cite"])
    assert [core.read(c.ref).quote for c in cites] == ["A", "B", "A", "B"]


def test_plugin_location_on_a_file_round_trips(core: Core, tmp_path: Path) -> None:
    @dataclasses.dataclass(frozen=True, slots=True)
    class MapPoint:
        x: float
        y: float
        kind = "bucket_test_map_point"
        version = 1

        def to_record(self) -> dict[str, Any]:
            return {"x": self.x, "y": self.y}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> MapPoint:
            return cls(data["x"], data["y"])

    txt = tmp_path / "geo.txt"
    txt.write_text("parcel map", encoding="utf-8")
    file_sources.add_files(core, "maps", [txt], root=tmp_path)
    ref = core.query_rows("SELECT unit_ref FROM maps")[0]["unit_ref"]
    laceleaf.register_location(MapPoint)
    try:
        c = core.cite(ref, "parcel", location=MapPoint(-83.743, 42.28), label="pin")
        core.write_keyed("map_pins", [{"id": 1, "cite": c}], keys=["id"], cite_columns=["cite"])
        assert core.read(c.ref).location == MapPoint(-83.743, 42.28)
    finally:
        laceleaf.unregister_location(MapPoint.kind)


def test_locations_a_file_does_not_support_are_refused(core: Core, tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "doc.pdf", ["Alpha page one.", "Bravo page two."])
    wav_path = make_wav(tmp_path / "clip.wav", 3.0)
    txt_path = tmp_path / "note.txt"
    txt_path.write_text("plain text body", encoding="utf-8")
    png_path = tmp_path / "dot.png"
    png_path.write_bytes(_tiny_png(1, 1))
    file_sources.add_files(core, "media", [pdf_path, wav_path, txt_path, png_path], root=tmp_path)
    refs = {r["file"]: r["unit_ref"] for r in core.query_rows("SELECT file, unit_ref FROM media")}
    pdf_ref, wav_ref, txt_ref, png_ref = (refs[n] for n in ("doc.pdf", "clip.wav", "note.txt", "dot.png"))
    page1_ref = pdf_ref.replace(".0", "p1.0")
    clip1_ref = wav_ref.replace(".0", "c1u1000000.0")  # [1.0, 2.0] of the 3.0s WAV

    for bad_call in (
        lambda: core.cite(pdf_ref, bbox=(0.1, 0.1, 0.5, 0.5)),
        lambda: core.cite(pdf_ref, location=Box(0.1, 0.1, 0.5, 0.5, page=None)),
        lambda: core.cite(txt_ref, bbox=(0.1, 0.1, 0.5, 0.5)),
        lambda: core.cite(txt_ref, location=Box(0.1, 0.1, 0.5, 0.5)),
        lambda: core.cite(wav_ref, bbox=(0.1, 0.1, 0.5, 0.5)),
        lambda: core.cite(png_ref, page=1, bbox=(0.1, 0.1, 0.5, 0.5)),
        lambda: core.cite(page1_ref, bbox=(0.1, 0.1, 0.5, 0.5), at=0),
        lambda: core.cite(wav_ref, "hi", t0=0.0, t1=1.0, at=0),
        lambda: core.cite(page1_ref, location=Box(0.1, 0.1, 0.5, 0.5, page=1), at=0),
        lambda: core.cite(clip1_ref, t0=0.5, t1=1.5),
        lambda: core.cite(pdf_ref, "%PDF"),  # never a span of the raw bytes
        lambda: core.cite(png_ref, start=0, end=4),
    ):
        with pytest.raises(LaceleafError) as exc_b2:
            bad_call()
        assert exc_b2.value.code == "citation_mismatch"
    with pytest.raises(LaceleafError) as exc_clip_gone:
        core.cite(wav_ref.replace(".0", "c9u1000000.0"))
    assert exc_clip_gone.value.code == "gone"

    # An image box takes no page; a clip citation points into the file over the clip's window.
    c_img_box = core.cite(png_ref, bbox=(0.0, 0.0, 1.0, 1.0))
    assert isinstance(c_img_box.location, Box) and c_img_box.page is None
    c_clip = core.cite(clip1_ref, "mid")
    assert (c_clip.unit_ref, c_clip.t0, c_clip.t1) == (wav_ref, 1.0, 2.0)


def test_unit_cite_and_bucket_cite_make_the_same_refs(tmp_path: Path) -> None:
    """`unit.cite(...)` and `b.cite(ref, ...)` are separate code, so one citation could get two refs."""
    pdf = make_pdf(tmp_path / "doc.pdf", ["Alpha beta gamma."])
    wav = make_wav(tmp_path / "clip.wav", 3.0)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("media", [pdf, wav])
        b.add_table("awards", [{"id": 1, "vendor": "Acme Corp"}], key="id")
        refs = dict(b.sql("SELECT file, unit_ref FROM media").fetchall())
        row = b["awards"].row(b.sql("SELECT unit_ref FROM awards").fetchone()[0])
        page = b.pages("media").row(refs["doc.pdf"].replace(".0", "p1.0"))
        doc, audio = b["media"].row(refs["doc.pdf"]), b["media"].row(refs["clip.wav"])
        clip = b.clips("media", seconds=1).row(refs["clip.wav"].replace(".0", "c1u1000000.0"))

        box, spans = (0.1, 0.2, 0.5, 0.4), ((0, 4), (5, 9))
        cases: list[tuple[Any, dict[str, Any]]] = [
            (row, {"quote": "Acme", "field": "vendor", "label": "v", "meta": {"k": 1}}),
            (row, {"field": "vendor", "spans": spans}),
            (page, {"quote": "hdr", "bbox": box, "label": "h", "meta": {"n": 2}}),
            (doc, {"label": "wf", "meta": {"m": 1}}),
            (audio, {}),
            (audio, {"quote": "hello"}),
            (audio, {"quote": "spoken", "t0": 0.5, "t1": 1.5, "label": "seg"}),
            (clip, {"quote": "mid"}),
            (clip, {"quote": "part", "t0": 1.2, "t1": 1.8}),
        ]
        cites = [unit.cite(**kwargs) for unit, kwargs in cases]
        assert [c.ref for c in cites] == [b.cite(unit.ref, **kwargs).ref for unit, kwargs in cases]
        b.add_table("checked", [{"id": i, "cite": c} for i, c in enumerate(cites)], key="id")
        assert [b.read(c.ref).location for c in cites] == [c.location for c in cites]

        # A built-in `location=` gives the same ref as the matching keyword arguments.
        assert row.cite("Acme Corp", location=TextSpan(0, 9, field="vendor", spans=spans)).ref == cites[1].ref
        assert page.cite("hdr", location=Box(*box, page=1)).ref == page.cite("hdr", bbox=box).ref
        assert audio.cite("spoken", location=TimeRange(0.5, 1.5)).ref == audio.cite("spoken", t0=0.5, t1=1.5).ref
        assert audio.cite(location=WholeFile()).ref == f"{audio.ref}#file"


def test_citation_meta_detaches_caller_container_subclasses(core: Core) -> None:
    """Codex #11146: Citation.meta detaches caller-owned list/dict/tuple subclasses and blocks mutation."""
    import json

    class Tags(list):
        pass

    class MetaDict(dict):
        pass

    class MetaTuple(tuple):
        pass

    deep_tags = Tags(["draft"])
    inner_dict = MetaDict({"labels": deep_tags})
    nested_tuple = MetaTuple([inner_dict])
    tags = Tags(["alpha"])
    meta = MetaDict({"tags": tags, "nested": nested_tuple})

    cite = Citation("unit:t:1", "t:1", "t", WholeUnit(), meta=meta)
    tags.append("changed")
    deep_tags.append("mutated")
    inner_dict["extra"] = True
    meta["injected"] = 1

    assert cite.meta == {"tags": ["alpha"], "nested": [{"labels": ["draft"]}]}
    assert isinstance(cite.meta, dict)
    assert isinstance(cite.meta["tags"], list)
    assert isinstance(cite.meta["nested"], list)
    assert json.loads(json.dumps(cite.meta)) == {"tags": ["alpha"], "nested": [{"labels": ["draft"]}]}

    with pytest.raises(TypeError):
        cite.meta["x"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        cite.meta["tags"].append("nope")  # type: ignore[index]
    with pytest.raises(TypeError):
        cite.meta["nested"][0]["labels"].append("nope")  # type: ignore[index]
    with pytest.raises(TypeError):
        cite.meta["nested"][0]["x"] = 1  # type: ignore[index]

    core.write_keyed("docs", [{"id": 1, "text": "hello world"}], keys=["id"])
    u1 = core.query_rows("SELECT unit_ref FROM docs")[0]["unit_ref"]
    c_tags = Tags(["orig"])
    c_meta = MetaDict({"tags": c_tags})
    c2 = core.cite(u1, "hello", field="text", meta=c_meta)
    c_tags.append("after")
    c_meta["added"] = "bad"
    assert c2.meta == {"tags": ["orig"]}
    assert core.read(c2.ref).meta == {"tags": ["orig"]}
    with pytest.raises(TypeError):
        c2.meta["tags"].append("nope")  # type: ignore[index]


def test_cached_page_size_gives_the_same_box_refs_without_reading_the_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from laceleaf_tools.extraction._evidence import _cite_on_page
    from laceleaf_tools.pdfs.ocr import _page_bbox_cite

    class CachedSize:
        def page_size(self, _page: int) -> tuple[float, float]:
            return (612.0, 792.0)

    box = (-0.0, 0.1, 0.5, 0.4)
    pdf = make_pdf(tmp_path / "scan.pdf", ["Page one text", "Page two text"])
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("scans", [pdf])
        doc = b["scans"].row(b.sql("SELECT unit_ref FROM scans").fetchone()[0])
        page = doc.page(2)
        cached = _page_bbox_cite(page, box, (612.0, 792.0))
        assert "-0.0" not in cached.ref and cached.ref == _page_bbox_cite(page, box, None).ref
        for unit in (page, doc):
            cached, uncached = (
                _cite_on_page(unit, "q", 2, bbox=box, label="lbl", meta={"m": 1}, cache=cache)
                for cache in (CachedSize(), None)
            )
            assert "-0.0" not in cached.ref and cached.ref == uncached.ref

        monkeypatch.setattr("laceleaf.units.page_size", lambda *_: pytest.fail("read the page size again"))
        assert _page_bbox_cite(page, box, (612.0, 792.0))._bucket_id == b.core.bucket_id
        for unit in (page, doc):
            assert _cite_on_page(unit, "q", 2, bbox=box, label="lbl", meta={"m": 1}, cache=CachedSize())._bucket_id == b.core.bucket_id


def test_tampered_citations_are_rejected(core: Core) -> None:
    core.write_keyed("docs", [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}], keys=["id"])
    refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM docs")}
    c1 = core.cite(refs[1], "hello", field="text")
    c2 = core.cite(refs[2], "world", field="text")
    core.write_keyed("legit", [{"id": 1, "cite": c1}], keys=["id"], cite_columns=["cite"])
    for bad in (
        dataclasses.replace(c2, ref=c1.ref),
        dataclasses.replace(c2, ref=f"{refs[2]}#text:0-3"),
        dataclasses.replace(c2, ref=f"{refs[2]}#text:0-99", location=TextSpan(0, 99, field="text"), quote="FABRICATED"),
        dataclasses.replace(c2, quote="FABRICATED"),
    ):
        with pytest.raises(LaceleafError) as exc:
            core.write_keyed("bad_claims", [{"id": 1, "cite": bad}], keys=["id"], cite_columns=["cite"])
        assert exc.value.code == "citation_mismatch"
    assert core.read(c1.ref).quote == "hello"


def test_b1_b2_run_core_enforces_per_unit_forwarding_for_refs_and_citation_objects(core: Core) -> None:
    """B1 + B2 + #7800: run_core enforces per-unit provenance on BOTH str refs and Citation objects within one flush."""
    core.write_keyed("foreign_src", [{"id": 99, "text": "secret"}], keys=["id"])
    f_ref = core.query_rows("SELECT unit_ref FROM foreign_src")[0]["unit_ref"]
    c_foreign = core.cite(f_ref, "secret", field="text")
    core.write_keyed("foreign_carrier", [{"id": 99, "cite": c_foreign}], keys=["id"], cite_columns=["cite"])

    core.write_keyed("docs", [{"id": 1, "group_k": "g1", "text": "alpha"}, {"id": 2, "group_k": "g2", "text": "beta"}], keys=["id"])
    core.write_keyed("rules", [{"group_k": "g1", "rule": "rule-one"}, {"group_k": "g2", "rule": "rule-two"}], keys=["group_k"])
    r_refs = {r["group_k"]: r["unit_ref"] for r in core.query_rows("SELECT group_k, unit_ref FROM rules")}
    c_r1 = core.cite(r_refs["g1"], "rule-one", field="rule")
    c_r2 = core.cite(r_refs["g2"], "rule-two", field="rule")
    core.write_keyed(
        "rule_notes",
        [{"group_k": "g1", "note": "n1", "cite": c_r1}, {"group_k": "g2", "note": "n2", "cite": c_r2}],
        keys=["group_k"],
        cite_columns=["cite"],
    )

    # B1: foreign str ref rejected in run_core
    with pytest.raises(LaceleafError) as exc_b1:
        run_core.run(
            core,
            lambda row: {"val": "x", "evidence": c_foreign.ref},
            over="docs",
            into="out_b1",
            columns={"val": str, "evidence": Citation},
        )
    assert exc_b1.value.code == "citation_mismatch"

    # B2: foreign Citation object rejected in run_core (cannot bypass forwarding check)
    with pytest.raises(LaceleafError) as exc_b2:
        run_core.run(
            core,
            lambda row: {"val": "x", "evidence": c_foreign},
            over="docs",
            into="out_b2",
            columns={"val": str, "evidence": Citation},
        )
    assert exc_b2.value.code == "citation_mismatch"

    # #7800: two source units in the SAME flush with different joined references cannot cross-authorize each other's evidence
    with pytest.raises(LaceleafError) as exc_swap_str:
        run_core.run(
            core,
            lambda row, rule_notes: {"val": str(row["id"]), "evidence": c_r2.ref if row["id"] == 1 else c_r1.ref},
            over="docs",
            into="out_swap_str",
            reference={"rule_notes": ("group_k", "group_k")},
            columns={"val": str, "evidence": Citation},
            flush_units=10,
        )
    assert exc_swap_str.value.code == "citation_mismatch"

    with pytest.raises(LaceleafError) as exc_swap_obj:
        run_core.run(
            core,
            lambda row, rule_notes: {"val": str(row["id"]), "evidence": c_r2 if row["id"] == 1 else c_r1},
            over="docs",
            into="out_swap_obj",
            reference={"rule_notes": ("group_k", "group_k")},
            columns={"val": str, "evidence": Citation},
            flush_units=10,
        )
    assert exc_swap_obj.value.code == "citation_mismatch"

    # Legitimate per-unit forwarding of own joined reference's carried citation succeeds in the same flush!
    ok = run_core.run(
        core,
        lambda row, rule_notes: {"val": str(row["id"]), "evidence": rule_notes[0]["cite"]},
        over="docs",
        into="out_ok",
        reference={"rule_notes": ("group_k", "group_k")},
        columns={"val": str, "evidence": Citation},
        flush_units=10,
    )
    assert (ok.processed, ok.dropped) == (2, 0)
    assert {r["evidence"] for r in core.query_rows("SELECT evidence FROM out_ok")} == {c_r1.ref, c_r2.ref}


def test_publish_derived_refuses_another_units_forwarded_citation(core: Core) -> None:
    core.write_keyed("docs", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}], keys=["id"])
    d1, d2 = (r["unit_ref"] for r in core.query_rows("SELECT unit_ref FROM docs ORDER BY id"))
    c1, c2 = core.cite(d1, "alpha"), core.cite(d2, "beta")
    core.write_keyed("upstream", [{"id": 1, "cite": c1}, {"id": 2, "cite": c2}], keys=["id"], cite_columns=["cite"])
    up1, up2 = (r["unit_ref"] for r in core.query_rows("SELECT unit_ref FROM upstream ORDER BY id"))
    with core.catalog.read() as rev:
        pin = pin_inputs(rev, sources=["upstream"])

    def publish(cite: Citation | str) -> Any:
        rows = [{"input_unit_ref": up1, "val": "x", "cite": cite}]
        allowed = {up1: {c1.ref}, up2: {c2.ref}}
        return core.publish_derived("downstream", rows, pin=pin, cite_columns=["cite"], allowed_forwarded_refs=allowed)

    for stolen in (c2, c2.ref):
        with pytest.raises(LaceleafError) as exc:
            publish(stolen)
        assert exc.value.code == "citation_mismatch"
    assert publish(c1.ref).published == 1


def test_7804_view_forwarding_checks_actual_unit_carried_refs_not_column_aliases(core: Core) -> None:
    """Codex #7804: aliasing plain text as `cite` in a view never authorizes it; renaming declared `cite` still passes."""
    core.write_keyed("src", [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}], keys=["id"])
    s_refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM src")}
    c1 = core.cite(s_refs[1], "one", field="text")
    c2 = core.cite(s_refs[2], "two", field="text")

    # Each note carries its OWN declared `cite`, while plain column `plain` holds the OTHER note's cite ref
    core.write_keyed(
        "notes",
        [
            {"id": 1, "k": "a", "plain": c2.ref, "cite": c1},
            {"id": 2, "k": "b", "plain": c1.ref, "cite": c2},
        ],
        keys=["id"],
        cite_columns=["cite"],
    )
    core.save_view("v_aliased_plain", "SELECT unit_ref, id, k, plain AS cite FROM notes")
    core.save_view("v_renamed_cite", "SELECT unit_ref, id, k, cite AS kept_ref FROM notes")

    # 1. Driving view: `plain AS cite` must be REJECTED
    with pytest.raises(LaceleafError) as exc_over_alias:
        run_core.run(
            core,
            lambda row: {"val": str(row["id"]), "evidence": row["cite"]},
            over="v_aliased_plain",
            into="out_over_bad",
            columns={"val": str, "evidence": Citation},
        )
    assert exc_over_alias.value.code == "citation_mismatch"

    # 2. Driving view: legitimate declared cite renamed as `kept_ref` must SUCCEED
    ok_over = run_core.run(
        core,
        lambda row: {"val": str(row["id"]), "evidence": row["kept_ref"]},
        over="v_renamed_cite",
        into="out_over_ok",
        columns={"val": str, "evidence": Citation},
    )
    assert (ok_over.processed, ok_over.dropped) == (2, 0)
    assert {r["evidence"] for r in core.query_rows("SELECT evidence FROM out_over_ok")} == {c1.ref, c2.ref}

    # 3. Reference view: `plain AS cite` must be REJECTED, while `cite AS kept_ref` must SUCCEED
    core.write_keyed("jobs", [{"id": 1, "k": "a"}, {"id": 2, "k": "b"}], keys=["id"])
    with pytest.raises(LaceleafError) as exc_ref_alias:
        run_core.run(
            core,
            lambda row, v_aliased_plain: {"val": str(row["id"]), "evidence": v_aliased_plain[0]["cite"]},
            over="jobs",
            into="out_ref_bad",
            reference={"v_aliased_plain": ("k", "k")},
            columns={"val": str, "evidence": Citation},
        )
    assert exc_ref_alias.value.code == "citation_mismatch"

    ok_ref = run_core.run(
        core,
        lambda row, v_renamed_cite: {"val": str(row["id"]), "evidence": v_renamed_cite[0]["kept_ref"]},
        over="jobs",
        into="out_ref_ok",
        reference={"v_renamed_cite": ("k", "k")},
        columns={"val": str, "evidence": Citation},
    )
    assert (ok_ref.processed, ok_ref.dropped) == (2, 0)
    assert {r["evidence"] for r in core.query_rows("SELECT evidence FROM out_ref_ok")} == {c1.ref, c2.ref}


def test_citations_limit_stops_before_a_gone_citation_and_ignores_cite_aliases(core: Core) -> None:
    core.write_keyed("docs", [{"id": i, "text": f"doc-{i} alpha"} for i in (1, 2)], keys=["id"])
    refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM docs")}
    c_live = core.cite(refs[1], "alpha", field="text")
    c_doomed = core.cite(refs[2], "alpha", field="text")
    core.write_keyed(
        "notes",
        [{"id": 1, "cite": None}, {"id": 2, "cite": c_live}, {"id": 3, "cite": c_doomed}],
        keys=["id"],
        cite_columns=["cite"],
    )

    # A literal aliased to `cite` is not a citation; the row's own declared one is used, if it has any.
    assert core.citations(f"SELECT '{c_live.ref}' AS cite FROM docs") == []
    assert [c.ref for c in core.citations("SELECT unit_ref, 'reviewed' AS cite FROM notes WHERE id = 2")] == [c_live.ref]

    core.delete_rows("docs", keys=[2])
    assert [c.ref for c in core.citations("SELECT cite FROM notes ORDER BY id", limit=1)] == [c_live.ref]
    with pytest.raises(LaceleafError) as exc:
        core.citations("SELECT cite FROM notes ORDER BY id", limit=2)
    assert exc.value.code == "gone"


def test_deep_derived_chain_linear_scan_and_carried_citation_checks(tmp_path: Path) -> None:
    """Deep derived chains avoid 2^N scan binding and preserve exact carried-citation checks."""
    pdf = make_pdf(tmp_path / "doc.pdf", ["Page 1 intro", "Page 2 delta payment"])
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])

        @laceleaf.tool(columns={"text": str})
        def seed(unit: Any) -> dict[str, Any]:
            return {"text": "seed delta payment", "cite": unit.cite("delta payment", page=2)}

        b.run(seed, over="docs", into="layer0")
        for depth in range(1, 11):
            @laceleaf.tool(columns={"text": str})
            def step(unit: Any, n: int = depth) -> dict[str, Any]:
                return {"text": f"layer {n} delta", "cite": unit.cite("delta", field="text")}

            step.__name__ = f"step_{depth}"
            b.run(step, over=f"layer{depth - 1}", into=f"layer{depth}")

        rows = b["layer10"].rows()
        assert len(rows) == 1
        c_row = rows[0]["cite"][0]
        c_read = b.read(c_row.ref)
        c_stream = b["layer10"].citations()
        assert c_row.page == 2 and c_read.page == 2 and c_stream[0].page == 2
        assert len(c_row.chain()) == 11 and len(c_read.chain()) == 11

        # Forwarded string citation validation: accepted while carried, rejected once carrier is emptied
        b.add_table("src", [{"id": 1, "text": "alpha beta"}], key="id")
        src_ref = b.sql("SELECT unit_ref FROM src").fetchone()[0]
        c_src = b.cite(src_ref, "alpha", field="text")
        b.add_table("carrier", [{"id": 1, "text": "wrap", "cite": c_src}], key="id", types={"cite": Citation})
        b.add_table("fwd_ok", [{"id": 1, "cite": c_src.ref}], key="id", types={"cite": Citation})
        assert b.read(c_src.ref).quote == "alpha"

        carrier_ref = b.sql("SELECT unit_ref FROM carrier").fetchone()[0]
        c_on_carrier = b.cite(carrier_ref, "wrap", field="text")
        b.add_table("outer_carrier", [{"id": 1, "cite": c_on_carrier}], key="id", types={"cite": Citation})
        c_outer = b.read(c_on_carrier.ref)
        assert len(c_outer.chain()) == 2

        # Remove both carriers of c_src while src row remains live
        b.add_table("fwd_ok", [], key="id", mode="replace", types={"cite": Citation})
        b.add_table("carrier", [{"id": 1, "text": "wrap", "cite": None}], key="id", types={"cite": Citation})
        with pytest.raises(LaceleafError) as exc_gone:
            b.read(c_src.ref)
        assert exc_gone.value.code == "gone"
        with pytest.raises(LaceleafError) as exc_fwd:
            b.add_table("fwd_bad", [{"id": 1, "cite": c_src.ref}], key="id", types={"cite": Citation})
        assert exc_fwd.value.code == "citation_mismatch"
        # A citation read earlier no longer chains to the dropped one.
        assert c_outer.chain() == (c_outer,)

    # Cached page on deep chain survives close
    assert c_row.page == 2 and c_read.page == 2


def test_shared_ancestor_metadata_is_isolated_across_rows_and_citations(tmp_path: Path) -> None:
    """Distinct or duplicate child citations sharing a cached ancestor must not alias ancestor.meta."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("src", [{"id": 1, "text": "parent evidence text"}], key="id")
        src_ref = b.sql("SELECT unit_ref FROM src").fetchone()[0]
        c_parent = b.cite(src_ref, "parent evidence", field="text", meta={"labels": ["original"]})
        b.add_table("carrier", [{"id": 1, "text": "red and blue", "cite": c_parent}], key="id", types={"cite": Citation})
        carrier_ref = b.sql("SELECT unit_ref FROM carrier").fetchone()[0]
        c_red = b.cite(carrier_ref, "red", field="text")
        c_blue = b.cite(carrier_ref, "blue", field="text")
        b.add_table(
            "out",
            [
                {"id": 1, "cite": c_red},
                {"id": 2, "cite": c_blue},
                {"id": 3, "cite": c_red},
            ],
            key="id",
            types={"cite": Citation},
        )

        # Distinct child refs ("red" vs "blue") and duplicate child refs through rows() have read-only ancestor meta
        rows = b["out"].order("id").rows()
        with pytest.raises(TypeError):
            rows[0]["cite"].chain()[1].meta["labels"].append("edited_rows")
        assert rows[1]["cite"].chain()[1].meta["labels"] == ["original"]
        assert rows[2]["cite"].chain()[1].meta["labels"] == ["original"]

        # Distinct child refs ("red" vs "blue") and duplicate child refs through citations() have read-only ancestor meta
        for cites in (list(b["out"].citations()), list(b["out"].order("id").citations())):
            with pytest.raises(TypeError):
                cites[0].chain()[1].meta["labels"].append("edited_citations")
            assert cites[1].chain()[1].meta["labels"] == ["original"]
            assert cites[2].chain()[1].meta["labels"] == ["original"]


def test_surface_page_stops_at_first_file_citation_for_image_box_and_downstream_rows(tmp_path: Path) -> None:
    """`surface_page` stops at the first citation with `path is not None`, so an image Box whose parent is a PDF page keeps `page=None` across read(), chain(), rows(), close(), and SQL `cite_page()`."""
    pdf = make_pdf(tmp_path / "packet.pdf", ["Agenda cover", "Item A budget", "Item B zoning"])
    crop_bytes = _tiny_png(160, 120)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("packets", [pdf])

        @laceleaf.tool(columns={"kind": str, "doc": laceleaf.Document})
        def split(file: Any) -> Any:
            yield {"key": "slice", "kind": "pdf", "doc": file.pages(2, 3)}
            yield {
                "key": "crop",
                "kind": "png",
                "doc": file.new_document(crop_bytes, name="crop.png", cite=file.cite("Agenda cover", page=1)),
            }

        assert b.run(split, over="packets", into="items", strict=True).summary.with_results == 1

        @laceleaf.tool(columns={"label": str})
        def box_png(file: Any) -> Any:
            if file.file.endswith(".png"):
                return {"label": "made_png_box", "cite": file.cite(quote="Stamp", bbox=(0.2, 0.2, 0.6, 0.8))}
            return []

        @laceleaf.tool(columns={"label": str})
        def box_pdf(page: Any) -> Any:
            if page.number == 1:
                return {"label": "made_pdf_box", "cite": page.cite(quote="Line item", bbox=(0.1, 0.3, 0.9, 0.4))}
            return []

        @laceleaf.tool(columns={"note": str})
        def summarize(row: Any) -> dict[str, Any]:
            return {"note": row["label"], "cite": row.cite(row["label"], field="label")}

        assert b.run(box_png, over="items.doc", into="png_boxes", strict=True).summary.with_results == 1
        assert b.run(summarize, over="png_boxes", into="png_notes", strict=True).summary.with_results == 1
        assert b.run(box_pdf, over=b.pages("items.doc"), into="pdf_boxes", strict=True).summary.with_results == 1
        assert b.run(summarize, over="pdf_boxes", into="pdf_notes", strict=True).summary.with_results == 1

        png_ref = b.sql("SELECT cite FROM png_boxes").fetchone()[0]
        ev_png = b.read(png_ref)
        assert ev_png.page is None
        assert [c.page for c in ev_png.chain()] == [None, 1]
        assert ev_png.page_image() == Path(ev_png.path)  # type: ignore[arg-type]
        png_row_cite = b["png_boxes"].rows(resolve_citations=True)[0]["cite"][0]
        assert png_row_cite.page is None
        assert [c.page for c in png_row_cite.chain()] == [None, 1]
        assert b.sql("SELECT cite_page(cite) FROM png_boxes").fetchone()[0] is None

        png_note_ref = b.sql("SELECT cite FROM png_notes").fetchone()[0]
        ev_png_note = b.read(png_note_ref)
        assert ev_png_note.page is None
        assert [c.page for c in ev_png_note.chain()] == [None, None, 1]
        png_note_row_cite = b["png_notes"].rows(resolve_citations=True)[0]["cite"][0]
        assert png_note_row_cite.page is None
        assert [c.page for c in png_note_row_cite.chain()] == [None, None, 1]
        assert b.sql("SELECT cite_page(cite) FROM png_notes").fetchone()[0] is None

        # Made PDF page 1 (sliced from parent PDF page 2) stops at the made PDF's own page 1
        pdf_note_ref = b.sql("SELECT cite FROM pdf_notes").fetchone()[0]
        ev_pdf_note = b.read(pdf_note_ref)
        assert ev_pdf_note.page == 1
        assert [c.page for c in ev_pdf_note.chain()] == [1, 1, 2]
        pdf_note_row_cite = b["pdf_notes"].rows(resolve_citations=True)[0]["cite"][0]
        assert pdf_note_row_cite.page == 1
        assert b.sql("SELECT cite_page(cite) FROM pdf_boxes").fetchone()[0] == 1
        assert b.sql("SELECT cite_page(cite) FROM pdf_notes").fetchone()[0] == 1

    # Surface pages persist identically after the bucket is closed
    assert ev_png.page is None
    assert png_row_cite.page is None
    assert ev_png_note.page is None
    assert png_note_row_cite.page is None
    assert ev_pdf_note.page == 1
    assert pdf_note_row_cite.page == 1


def test_local_citation_chained_through_attached_edition_reaches_pdf_and_respects_surface_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex #8774: a local citation over a row carrying an attached citation extends chain() through the edition, reaches page_image(), isolates meta, and respects surface_page."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    remote_url = (tmp_path / "remote_ed").as_uri()
    pdf = make_pdf(tmp_path / "invoice.pdf", ["Vendor Acme Corp total 100"])
    crop_bytes = _tiny_png(120, 80)

    # Bucket A: PDF -> page_text -> vendors (remote row -> PDF page 1), plus PNG box -> png_notes (surface_page boundary)
    with laceleaf.open(tmp_path / "bucket_a", create=True) as a:
        a.add_files("files", [pdf])

        @laceleaf.tool(columns={"text": str})
        def read_page(page: Any) -> dict[str, Any]:
            txt = page.text().strip()
            return {"text": txt, "cite": page.cite(txt, meta={"tags": ["pdf_src"]})}

        @laceleaf.tool(columns={"vendor": str})
        def extract_vendor(row: Any) -> dict[str, Any]:
            return {"vendor": "Acme Corp", "cite": row.cite("Acme Corp", field="text", meta={"tags": ["remote_row"]})}

        a.pages("files").run(read_page, into="page_text", strict=True)
        a.run(extract_vendor, over="page_text", into="vendors", strict=True)

        @laceleaf.tool(columns={"doc": laceleaf.Document})
        def make_crop(file: Any) -> dict[str, Any]:
            return {"doc": file.new_document(crop_bytes, name="crop.png", cite=file.cite("Acme Corp", page=1))}

        @laceleaf.tool(columns={"label": str})
        def box_png(file: Any) -> dict[str, Any]:
            return {"label": "stamp", "cite": file.cite(quote="Stamp", bbox=(0.2, 0.2, 0.6, 0.8))}

        @laceleaf.tool(columns={"note": str})
        def note_png(row: Any) -> dict[str, Any]:
            return {"note": row["label"], "cite": row.cite("stamp", field="label")}

        a.run(make_crop, over="files", into="crops", strict=True)
        a.run(box_png, over="crops.doc", into="png_boxes", strict=True)
        a.run(note_png, over="png_boxes", into="png_notes", strict=True)

        a.publish(remote_url)

    # Bucket B: attaches A, saves local rows carrying the attached citations, then cites text fields of those local rows
    with laceleaf.open(tmp_path / "bucket_b", create=True) as b:
        b.attach("docs", remote_url)
        b.add_table("seeds", [{"id": 1, "vendor": "Acme Corp"}], key="id")

        @laceleaf.tool(columns={"vendor": str})
        def carry_vendor(row: Any) -> dict[str, Any]:
            (v_cite,) = row.reference["docs.vendors"].project("cite").fetchone()
            return {"vendor": row["vendor"], "cite": v_cite}

        @laceleaf.tool(columns={"summary": str})
        def cite_local(row: Any) -> dict[str, Any]:
            return {"summary": row["vendor"], "cite": row.cite("Acme Corp", field="vendor")}

        b.run(carry_vendor, over="seeds", reference="docs.vendors", into="local_vendors", strict=True)
        b.run(cite_local, over="local_vendors", into="local_summaries", strict=True)

        attached_ref = b.sql("SELECT cite[1] FROM local_vendors").fetchone()[0]
        ed_cite = b.read(attached_ref)
        assert ed_cite.page == 1
        assert ed_cite.page_image().is_file()

        local_ref = b.sql("SELECT cite FROM local_summaries").fetchone()[0]
        local_cite = b.read(local_ref)
        local_row_cite = b["local_summaries"].rows(resolve_citations=True)[0]["cite"][0]
        local_stream_cite = b["local_summaries"].citations()[0]
        local_direct_cite = b.cite(b.sql("SELECT unit_ref FROM local_vendors").fetchone()[0], "Acme Corp", field="vendor")

        for c in (local_cite, local_row_cite, local_stream_cite, local_direct_cite):
            assert c.page == 1
            chain = c.chain()
            assert len(chain) == 3
            assert chain[1].ref == attached_ref
            assert chain[2].path is not None and chain[2].page == 1
            assert [node.page for node in chain] == [1, 1, 1]
            img = c.page_image()
            assert img.is_file() and img.suffix == ".png"
            assert "<img" in c.show().markup

        # Attached ancestor metadata is read-only across reads/rows
        c1_chain = local_cite.chain()
        with pytest.raises(TypeError):
            c1_chain[1].meta["tags"].append("mutated_remote")  # type: ignore[index]
        with pytest.raises(TypeError):
            c1_chain[2].meta["tags"].append("mutated_pdf")  # type: ignore[index]
        c2_chain = local_row_cite.chain()
        assert c2_chain[1].meta["tags"] == ["remote_row"]  # type: ignore[index]
        assert c2_chain[2].meta["tags"] == ["pdf_src"]  # type: ignore[index]

        # Surface-page boundary through attached edition: attached_row -> made_png_box -> source_pdf_page
        @laceleaf.tool(columns={"tag": str})
        def carry_png(row: Any) -> dict[str, Any]:
            (p_cite,) = row.reference["docs.png_notes"].project("cite").fetchone()
            return {"tag": "stamp", "cite": p_cite}

        @laceleaf.tool(columns={"out": str})
        def cite_local_png(row: Any) -> dict[str, Any]:
            return {"out": row["tag"], "cite": row.cite("stamp", field="tag")}

        b.run(carry_png, over="seeds", reference="docs.png_notes", into="local_pngs", strict=True)
        b.run(cite_local_png, over="local_pngs", into="local_png_notes", strict=True)

        local_png_ref = b.sql("SELECT cite FROM local_png_notes").fetchone()[0]
        local_png_cite = b.read(local_png_ref)
        assert local_png_cite.page is None
        png_chain = local_png_cite.chain()
        assert len(png_chain) == 4
        assert [node.page for node in png_chain] == [None, None, None, 1]
        assert png_chain[2].path is not None and png_chain[2].path.endswith(".png")
        assert local_png_cite.page_image() == Path(png_chain[2].path)

        # Stub attached citation with no further parents does not error
        stub_ref = "edition/stub_ed/items:1.0#0-4"
        b.core.register_attached_edition("stub_ed", carried_refs={stub_ref})
        b.core.write_keyed("stub_carrier", [{"id": 1, "txt": "hello", "cite": stub_ref}], keys=["id"], cite_columns=["cite"])
        stub_row_ref = b.sql("SELECT unit_ref FROM stub_carrier").fetchone()[0]
        local_stub_cite = b.cite(stub_row_ref, "hello", field="txt")
        assert local_stub_cite.page is None
        assert [node.ref for node in local_stub_cite.chain()] == [local_stub_cite.ref, stub_ref]

    # After close: resolved surface pages persist and closed-bucket guards hold
    assert local_cite.page == 1
    assert local_row_cite.page == 1
    assert local_png_cite.page is None
    assert local_cite.chain() == (local_cite,)
    with pytest.raises(LaceleafError) as exc_closed:
        local_cite.page_image()
    assert exc_closed.value.code == "closed"
    assert local_cite.highlights() == ()

    # A citation that never came from a bucket has no page to draw.
    with pytest.raises(LaceleafError) as exc_detached:
        dataclasses.replace(local_cite, _bucket=None).page_image()
    assert exc_detached.value.code == "invalid_argument"


def test_7875_b7_attached_citation_object_unresolvable_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B7 (edition Citation accepted + unresolvable attached ref rejected)."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    desk_dir = tmp_path / "desk_remote"
    desk_url = desk_dir.as_uri()
    pdf_a = make_pdf(tmp_path / "a.pdf", ["Acme total 100"])

    with laceleaf.open(tmp_path / "desk", create=True) as desk:
        desk.add_files("files", [pdf_a])
        acme_ref = desk.sql("SELECT unit_ref FROM files WHERE file = 'a.pdf'").fetchone()[0]
        c_live = desk.cite(acme_ref, "Acme total 100", page=1)
        desk.add_table("vendors", [{"id": 1, "vendor": "Acme", "cite": c_live}], key="id", types={"cite": Citation})
        ed1 = desk.publish(desk_url)["edition"]

    # Second remote where `items` row 2 carries a dangling citation whose target row was deleted before publish!
    dead_dir = tmp_path / "dead_remote"
    with laceleaf.open(tmp_path / "desk_dead", create=True) as d2:
        d2.add_table("src", [{"id": 1, "text": "live text"}, {"id": 2, "text": "doomed text"}], key="id")
        s_refs = {r[0]: r[1] for r in d2.sql("SELECT id, unit_ref FROM src").fetchall()}
        cl = d2.cite(s_refs[1], "live text", field="text")
        cd = d2.cite(s_refs[2], "doomed text", field="text")
        d2.add_table("items", [{"id": 1, "cite": cl}, {"id": 2, "cite": cd}], key="id", types={"cite": Citation})
        d2.core.delete_rows("src", keys=[2])
        ed_dead = d2.publish(dead_dir.as_uri())["edition"]

    with laceleaf.open(tmp_path / "beat", create=True) as beat:
        beat.attach("docs", desk_url)
        beat.attach("source", dead_dir.as_uri())
        live_ref = f"edition/{ed1}/{c_live.ref}"
        dangling_ref = f"edition/{ed_dead}/{cd.ref}"
        live_d2_ref = f"edition/{ed_dead}/{cl.ref}"

        # Unresolvable edition ref present in attached view `source.items` MUST be rejected!
        with pytest.raises(LaceleafError) as exc_dangling:
            beat.add_table("bad_hits", [{"id": 1, "cite": dangling_ref}], key="id", types={"cite": Citation})
        assert exc_dangling.value.code == "citation_mismatch"

        # Valid attached ref accepted, then read back as a Citation object and stored again (B7)!
        beat.add_table("hits_str", [{"id": 1, "cite": live_ref}], key="id", types={"cite": Citation})
        ed_cite_obj = beat.read(live_ref)
        assert isinstance(ed_cite_obj, Citation) and ed_cite_obj.ref == live_ref
        beat.add_table("hits_obj", [{"id": 1, "cite": ed_cite_obj}], key="id", types={"cite": Citation})
        beat.add_table("hits_list", [{"id": 1, "cites": [ed_cite_obj]}], key="id", types={"cites": list[Citation]})
        assert beat.read(beat.sql("SELECT cite FROM hits_obj").fetchone()[0]).quote == "Acme total 100"
        assert beat.read(beat.sql("SELECT cites[1] FROM hits_list").fetchone()[0]).quote == "Acme total 100"

        # Forged edition Citation object MUST still be rejected
        forged_obj = dataclasses.replace(ed_cite_obj, ref=f"edition/{ed1}/forged:1.0#0-1")
        with pytest.raises(LaceleafError) as exc_forged:
            beat.add_table("forged_hits", [{"id": 1, "cite": forged_obj}], key="id", types={"cite": Citation})
        assert exc_forged.value.code == "citation_mismatch"

        # Live ref from `source.items` (where src id=1 still exists) succeeds
        beat.add_table("good_d2", [{"id": 1, "cite": live_d2_ref}], key="id", types={"cite": Citation})
        assert beat.read(live_d2_ref).quote == "live text"


def test_attached_reference_define_retries_after_transient_outage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient upstream outage does not poison attach.require() on the same open bucket handle."""
    import shutil

    remote_dir = tmp_path / "remote_ed"
    aside_dir = tmp_path / "remote_ed_aside"
    url = remote_dir.as_uri()
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache1"))

    with laceleaf.open(tmp_path / "src_bucket", create=True) as src:
        src.add_table("vendors", [{"id": 1, "vendor": "Acme"}], key="id")
        src.publish(url)

    beat_path = tmp_path / "beat_bucket"
    with laceleaf.open(beat_path, create=True) as beat:
        beat.add_table("items", [{"id": 1, "vendor": "Acme"}], key="id")
        beat.attach("docs", url)

    # Reopen with a cold remote cache while the published edition is temporarily unreachable
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache2"))
    shutil.move(remote_dir, aside_dir)

    @laceleaf.tool(columns={"matched": str})
    def match_vendor(row: Any) -> dict[str, Any]:
        return {"matched": str(row["vendor"])}

    with laceleaf.open(beat_path) as beat:
        with pytest.raises(LaceleafError) as exc_down1:
            beat.define("matches", match_vendor, over="items", reference={"docs.vendors": "vendor"})
        assert exc_down1.value.code == "unreachable"

        # Still down -> still unreachable
        with pytest.raises(LaceleafError) as exc_down2:
            beat.define("matches", match_vendor, over="items", reference={"docs.vendors": "vendor"})
        assert exc_down2.value.code == "unreachable"

        # Restore upstream edition and retry on the exact same open handle
        shutil.move(aside_dir, remote_dir)
        beat.define("matches", match_vendor, over="items", reference={"docs.vendors": "vendor"})
        assert "matches" in beat.names()

        # Unknown relation on restored edition raises unknown_name, not unreachable
        with pytest.raises(LaceleafError) as exc_unknown:
            beat.define("bad_matches", match_vendor, over="items", reference={"docs.missing": "vendor"})
        assert exc_unknown.value.code == "unknown_name"


def test_evidence_relation_preserves_citation_resolution_on_row_preserving_methods(tmp_path: Path) -> None:
    """Row-preserving DuckDB methods like sort()/head() keep evidence citation resolution; column-replacing ones clear it."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("src", [{"id": 1, "text": "alpha beta"}], key="id")
        src_ref = b.sql("SELECT unit_ref FROM src").fetchone()[0]
        c = b.cite(src_ref, "alpha", field="text")
        b.add_table("hits", [{"id": 1, "cite": c}], key="id", types={"cite": Citation})

        ev = b["hits"].evidence
        ordered = ev.order("cite").rows()[0]["cite"]
        sorted_c = ev.sort("cite").rows()[0]["cite"]
        headed_c = ev.head(1).rows()[0]["cite"]
        assert isinstance(ordered, Citation)
        assert isinstance(sorted_c, Citation) and sorted_c.quote == "alpha" and sorted_c.ref == ordered.ref
        assert isinstance(headed_c, Citation) and headed_c.quote == "alpha" and headed_c.ref == ordered.ref

        # Column-replacing operations clear evidence flag (no citation resolution attempted)
        counted = ev.count("cite").rows()[0]
        assert list(counted.values()) == [1]
        agg_alias = ev.aggregate("count(*) AS cite").rows()[0]["cite"]
        assert agg_alias == 1
