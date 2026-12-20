"""Tests for Friction #3: top-level `surface` on search hits and pre-filtered search (`where=` / `files=`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, pdf_bytes
from PIL import Image, ImageDraw

import laceleaf
import laceleaf.search.fts as fts_mod
import laceleaf.search.fts_index as fts_index_mod
import laceleaf_tools
from laceleaf import LaceleafError


def _make_image(path: Path, text: str = "harbor") -> Path:
    img = Image.new("RGB", (300, 120), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill="black")
    img.save(path)
    return path


def test_surface_on_pdf_view_and_persisted_layer_shares_cite_with_highlights(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = tmp_path / "minutes.pdf"
    pdf.write_bytes(pdf_bytes([
        b"BT /F1 12 Tf 72 700 Td (Page one covers water main repairs.) Tj ET",
        b"BT /F1 12 Tf 72 700 Td (Page two covers sewer upgrades.) Tj ET",
    ]))
    b.add_files("files", [pdf])
    laceleaf_tools.read_pages(b, "files", ocr=None)

    # Off by default on both view and persisted layer
    assert "surface" not in b["page_text"].search("water").columns
    assert "surface" not in b["page_text_embedded"].search("water").columns
    assert b["page_text_embedded"].search("nothing", surface=True).columns[-1] == "surface"

    # surface=True alone (without snippets or highlights)
    (hit_only,) = b["page_text_embedded"].search("water", surface=True).rows()
    assert hit_only["surface"] is not None
    assert hit_only["surface"]["page"] == 1
    assert isinstance(hit_only["surface"]["unit_ref"], str)
    assert b.core._unsaved_cites == {}

    # Matches Citation.to_dict()["surface"] and renders via render_surface()
    cite = b.cite(hit_only["unit_ref"], quote="water")
    assert hit_only["surface"] == cite.to_dict()["surface"]
    png = b.render_surface(hit_only["surface"]["unit_ref"], page=hit_only["surface"]["page"])
    assert png.is_file() and png.suffix == ".png"

    # surface=True + highlights=True shares ONE bucket.cite() lookup per hit
    cite_calls = 0
    orig_cite = laceleaf.Bucket.cite

    def spy_cite(self: laceleaf.Bucket, *args: Any, **kwargs: Any) -> Any:
        nonlocal cite_calls
        cite_calls += 1
        return orig_cite(self, *args, **kwargs)

    monkeypatch.setattr(laceleaf.Bucket, "cite", spy_cite)

    cite_calls = 0
    (hit_both,) = b["page_text"].search('"water main"', highlights=True, surface=True).rows()
    assert cite_calls == 1
    assert len(hit_both["highlights"]) == 1
    assert hit_both["surface"] == hit_only["surface"]
    # Search evicted its own temporary cite while leaving the caller's earlier unsaved cite intact
    assert set(b.core._unsaved_cites) == {cite.ref}

    # JSON-ready via to_records()
    recs = b["page_text_embedded"].search("water", highlights=True, surface=True).to_records()
    assert json.loads(json.dumps(recs)) == recs
    assert recs[0]["surface"] == hit_only["surface"]


def test_surface_on_image_and_plain_table_and_multi_relation_search(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "memo.pdf", ["Dredging of the harbor begins in March"])
    img = _make_image(tmp_path / "photo.png")
    b.add_files("files", [pdf, img], root=tmp_path)
    laceleaf_tools.read_pages(b, "files", ocr=None)

    @laceleaf.tool(columns={"text": str})
    def stub_img_ocr(f: laceleaf.File) -> dict[str, Any] | list[Any]:
        if f.kind != "image":
            return []
        return {"text": "Photo showing harbor dredging barge", "cite": f.cite()}

    b.run(stub_img_ocr, over="files", into="img_text", strict=True)
    b.add_table("notes", [{"id": 1, "text": "Call harbor master about dredging"}], key="id")

    # Standalone image hit gets surface with page=None and renders cleanly via render_surface()
    (img_hit,) = b["img_text"].search("dredging", surface=True).rows()
    assert img_hit["surface"] is not None
    assert img_hit["surface"]["page"] is None
    img_png = b.render_surface(img_hit["surface"]["unit_ref"], page=img_hit["surface"]["page"])
    assert img_png.is_file()

    # Plain table hit gets surface=None
    (note_hit,) = b["notes"].search("dredging", surface=True).rows()
    assert note_hit["surface"] is None
    assert b.core._unsaved_cites == {}

    # Multi-relation search across PDF + image + plain table (both persisted and view)
    for pdf_side in ("page_text_embedded", "page_text"):
        rel = b.search([pdf_side, "img_text", "notes"], "dredging", highlights=True, surface=True)
        assert rel.columns[-2:] == ["highlights", "surface"]
        by_src = {r["found_in"]: r for r in rel.rows()}
        assert by_src[pdf_side]["surface"] is not None and by_src[pdf_side]["surface"]["page"] == 1
        assert by_src["img_text"]["surface"] is not None and by_src["img_text"]["surface"]["page"] is None
        assert by_src["notes"]["surface"] is None

    # Validation: non-bool surface and column collision
    with pytest.raises(LaceleafError) as exc_bool:
        b["notes"].search("dredging", surface="yes")  # type: ignore[arg-type]
    assert exc_bool.value.code == "invalid_argument"

    b.add_table("has_surface", [{"id": 1, "text": "dredging", "surface": "x"}], key="id")
    with pytest.raises(LaceleafError) as exc_col:
        b["has_surface"].search("dredging", surface=True)
    assert exc_col.value.code == "invalid_argument"


def _install_fts_spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {"ephem": 0, "rebuild": 0, "snippet": 0, "cite": 0}
    orig_ephem = fts_mod._open_ephemeral_context
    orig_disk = fts_index_mod._build_tantivy_on_disk
    orig_mem = fts_index_mod._build_tantivy_in_memory
    orig_snippet = fts_mod._snippet_for_text
    orig_cite = laceleaf.Bucket.cite

    def spy_ephem(*args: Any, **kwargs: Any) -> Any:
        counts["ephem"] += 1
        return orig_ephem(*args, **kwargs)

    def spy_disk(*args: Any, **kwargs: Any) -> Any:
        counts["rebuild"] += 1
        return orig_disk(*args, **kwargs)

    def spy_mem(*args: Any, **kwargs: Any) -> Any:
        counts["rebuild"] += 1
        return orig_mem(*args, **kwargs)

    def spy_snippet(*args: Any, **kwargs: Any) -> Any:
        counts["snippet"] += 1
        return orig_snippet(*args, **kwargs)

    def spy_cite(self: laceleaf.Bucket, *args: Any, **kwargs: Any) -> Any:
        counts["cite"] += 1
        return orig_cite(self, *args, **kwargs)

    monkeypatch.setattr(fts_mod, "_open_ephemeral_context", spy_ephem)
    monkeypatch.setattr(fts_index_mod, "_build_tantivy_on_disk", spy_disk)
    monkeypatch.setattr(fts_index_mod, "_build_tantivy_in_memory", spy_mem)
    monkeypatch.setattr(fts_mod, "_snippet_for_text", spy_snippet)
    monkeypatch.setattr(laceleaf.Bucket, "cite", spy_cite)
    return counts


def test_prefiltered_search_avoids_crowding_out_reuses_persisted_index_and_stays_lazy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bdir = tmp_path / "filter_bucket"
    long_filler = " ".join(f"background{i}" for i in range(40))
    # 10 high-scoring pages in doc_a.pdf, 4 lower-scoring pages in doc_b.pdf, 2 in doc_c.pdf
    make_pdf(tmp_path / "doc_a.pdf", [f"budget budget budget item {i}" for i in range(10)])
    make_pdf(tmp_path / "doc_b.pdf", [f"budget report section {i} {long_filler}" for i in range(1, 5)])
    make_pdf(tmp_path / "doc_c.pdf", [f"budget memo annex {i} {long_filler}" for i in range(1, 3)])

    with laceleaf.open(bdir, create=True) as b:
        b.add_files("files", [tmp_path / "doc_a.pdf", tmp_path / "doc_b.pdf", tmp_path / "doc_c.pdf"], root=tmp_path)
        laceleaf_tools.read_pages(b, "files", ocr=None)

        # Warm the persisted Tantivy index on page_text_embedded; doc_a.pdf crowds out doc_b.pdf at limit=1
        assert len(b["page_text_embedded"].search("budget").rows()) == 16
        assert b["page_text_embedded"].search("budget", limit=1).rows()[0]["file"] == "doc_a.pdf"

        counts = _install_fts_spies(monkeypatch)

        # 1. Single filename files= with limit=1 finds doc_b.pdf, zero rebuilds, only 1 snippet + 1 cite
        hits_b1 = b["page_text_embedded"].search(
            "budget", files="doc_b.pdf", limit=1, snippets=True, highlights=True, surface=True,
        ).rows()
        assert len(hits_b1) == 1 and hits_b1[0]["file"] == "doc_b.pdf"
        assert hits_b1[0]["surface"] is not None and hits_b1[0]["surface"]["page"] == hits_b1[0]["page"]
        assert counts == {"ephem": 0, "rebuild": 0, "snippet": 1, "cite": 1}

        # 2. Sequence of filenames + chained .limit(2) + where/params
        counts["snippet"] = counts["cite"] = 0
        hits_bc = (
            b["page_text_embedded"]
            .search("budget", files=["doc_b.pdf", "doc_c.pdf"], where="page >= ?", params=[2], snippets=True, surface=True)
            .limit(2)
            .rows()
        )
        assert len(hits_bc) == 2
        assert all(h["file"] in ("doc_b.pdf", "doc_c.pdf") and h["page"] >= 2 for h in hits_bc)
        assert counts == {"ephem": 0, "rebuild": 0, "snippet": 2, "cite": 2}

        # 3. files= as a Relation with a `file` column + named params in where=
        rel_filter = b["files"].filter("file = 'doc_b.pdf'")
        hits_rel = b["page_text_embedded"].search(
            "budget", files=rel_filter, where="page = $p", params={"p": 3}, limit=1,
        ).rows()
        assert len(hits_rel) == 1 and (hits_rel[0]["file"], hits_rel[0]["page"]) == ("doc_b.pdf", 3)
        assert counts["ephem"] == 0 and counts["rebuild"] == 0

        # 4. Empty files=[] or empty Relation returns typed empty relation with 0 rebuilds/ephemeral
        empty_rel = b["page_text_embedded"].search("budget", files=[], surface=True)
        assert empty_rel.rows() == [] and "surface" in empty_rel.columns
        assert b["page_text_embedded"].search("budget", files=b["files"].filter("false")).rows() == []
        assert counts["ephem"] == 0 and counts["rebuild"] == 0

        # 5. Saved view (ephemeral path) also supports where=/params=/files= before limit=1
        view_hits = b["page_text"].search(
            "budget", files="doc_b.pdf", where="page = ?", params=[4], limit=1, surface=True,
        ).rows()
        assert len(view_hits) == 1 and (view_hits[0]["file"], view_hits[0]["page"]) == ("doc_b.pdf", 4)
        assert view_hits[0]["surface"]["page"] == 4 and counts["ephem"] == 1


def test_prefiltered_multi_relation_search_and_validation_errors(b: laceleaf.Bucket, tmp_path: Path) -> None:
    long_filler = " ".join(f"filler{i}" for i in range(40))
    make_pdf(tmp_path / "a.pdf", ["dredging dredging dredging"])
    make_pdf(tmp_path / "b.pdf", [f"dredging harbor {long_filler}"])
    b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"], root=tmp_path)
    laceleaf_tools.read_pages(b, "files", ocr=None)
    b.add_table(
        "notes",
        [
            {"id": 1, "file": "b.pdf", "text": f"dredging note {long_filler}"},
            {"id": 2, "file": "a.pdf", "text": "dredging dredging note"},
        ],
        key="id",
    )
    b.add_table("plain", [{"id": 1, "text": "dredging without file col"}], key="id")

    # Multi-relation persisted search with files= and limit=1
    multi_hits = b.search(["page_text_embedded", "notes"], "dredging", files="b.pdf", limit=1).rows()
    assert len(multi_hits) == 1
    assert multi_hits[0]["file"] == "b.pdf"

    # Multi-relation search with where= filtering on found_in and file
    only_notes = b.search(
        ["page_text_embedded", "notes"], "dredging", where="found_in = ? AND file = ?", params=["notes", "b.pdf"], limit=1,
    ).rows()
    assert len(only_notes) == 1
    assert (only_notes[0]["found_in"], only_notes[0]["file"]) == ("notes", "b.pdf")

    # Multi-relation ephemeral view search with files=
    view_multi = b.search(["page_text", "plain"], "dredging", files="b.pdf", limit=1).rows()
    assert len(view_multi) == 1
    assert (view_multi[0]["found_in"], view_multi[0]["file"]) == ("page_text", "b.pdf")

    # Validation errors
    with pytest.raises(LaceleafError) as exc_no_file:
        b["plain"].search("dredging", files="a.pdf")
    assert exc_no_file.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc_multi_no_file:
        b.search(["plain"], "dredging", files="a.pdf")
    assert exc_multi_no_file.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc_bad_rel:
        b["page_text_embedded"].search("dredging", files=b["plain"])
    assert exc_bad_rel.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc_params_no_where:
        b["page_text_embedded"].search("dredging", params=[1])
    assert exc_params_no_where.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc_sqli:
        b["page_text_embedded"].search("dredging", where="1 = 1; DROP TABLE notes")
    assert exc_sqli.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_bad_col:
        b["page_text_embedded"].search("dredging", where="nonexistent_col = 1")
    assert exc_bad_col.value.code == "invalid_sql"

    # Ad-hoc filtered Relation (ephemeral) also supports where= and files=
    ad_hoc = b["notes"].filter("id >= 1")
    ad_hoc_hits = ad_hoc.search("dredging", files="b.pdf", limit=1).rows()
    assert len(ad_hoc_hits) == 1 and ad_hoc_hits[0]["id"] == 1
