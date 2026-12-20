"""Lane B: pages()/clips()/frames()/chunks()/units() and show() over the relation model.

These are the public assertions of the kept tests in test_pr2_splitters_views.py and
test_cite_show_highlights.py that need neither `run`/`define` (lane A) nor `format_views` (B1).
A saved view stands in for each format view.
"""
from __future__ import annotations

import base64
import io
import re

import numpy as np
import pytest
from conftest import make_pdf, make_wav
from PIL import Image, TiffImagePlugin

import laceleaf

_PNG = re.compile(r'<img\b[^>]*\bsrc="data:image/png;base64,([A-Za-z0-9+/=]+)"')


def _pngs(markup):
    out = []
    for match in _PNG.finditer(markup):
        with Image.open(io.BytesIO(base64.b64decode(match.group(1)))) as img:
            out.append(img.convert("RGB"))
    return out


def _amber_inside(img, box):
    w, h = img.size
    arr = np.asarray(img, dtype=np.float64)[int(box.y0 * h):int(box.y1 * h) + 1, int(box.x0 * w):int(box.x1 * w) + 1]
    r, _, blue = arr.mean(axis=(0, 1))
    return r - blue > 30.0


def _pdf_files(b, tmp_path):
    make_pdf(tmp_path / "a.pdf", ["Opposed: Rivera, Saka", "a two"])
    make_pdf(tmp_path / "b.pdf", ["b one"])
    (tmp_path / "n.txt").write_text("notes")
    b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf", tmp_path / "n.txt"])
    b.save_view("pdfs", "SELECT * FROM files WHERE kind = 'pdf'")
    b.save_view("texts", "SELECT * FROM files WHERE kind = 'text'")


def test_pages_over_names_views_filters_and_selects(b, tmp_path):
    _pdf_files(b, tmp_path)

    def pages(target):
        return sorted(b.pages(target).project("file, page").fetchall())

    everything = [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)]
    assert pages("files") == pages("pdfs") == pages(b["pdfs"]) == everything
    assert pages(b["files"].filter("file = 'a.pdf'")) == [("a.pdf", 1), ("a.pdf", 2)]
    assert pages("SELECT * FROM files WHERE file = 'b.pdf'") == [("b.pdf", 1)]
    assert pages(b.sql("SELECT unit_ref FROM pdfs WHERE file = 'a.pdf'")) == [("a.pdf", 1), ("a.pdf", 2)]
    assert pages(b.pages("pdfs").filter("page = 2")) == [("a.pdf", 2)]
    assert pages(b["texts"]) == []
    assert b.pages("files").columns == ["unit_ref", "file", "page", "page_count"]
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.pages("no_such_view")
    assert exc.value.code == "unknown_name"
    b.add_table("notes", [{"id": 1, "text": "x"}], key="id")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.pages("notes")
    assert exc.value.code == "invalid_argument" and "notes" in str(exc.value)


def test_a_page_unit_ref_is_citable_and_reads_back(b, tmp_path):
    _pdf_files(b, tmp_path)
    ref = b.pages(b["files"].filter("file = 'a.pdf'")).filter("page = 1").project("unit_ref").fetchone()[0]
    cite = b.cite(ref, "Rivera")
    assert (cite.unit_ref, cite.page, cite.quote, cite.found_in) == (ref, 1, "Rivera", "a.pdf")
    assert b.read(cite.ref).quote == "Rivera"


def test_clips_and_frames_over_views_and_filters(b, tmp_path):
    make_wav(tmp_path / "long.wav", 1.0)
    make_wav(tmp_path / "short.wav", 0.5)
    b.add_files("files", [tmp_path / "long.wav", tmp_path / "short.wav"])
    b.save_view("audio", "SELECT * FROM files WHERE kind = 'audio'")
    assert len(b.clips("audio", seconds=0.5).fetchall()) == 3
    picked = b.clips(b["audio"].filter("file = 'short.wav'"), seconds=0.25)
    assert sorted(picked.project("file, t0, t1").fetchall()) == [("short.wav", 0.0, 0.25), ("short.wav", 0.25, 0.5)]
    for bad in (None, 0, -1, True, float("nan"), "1"):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.clips("files", seconds=bad)
        assert exc.value.code == "invalid_argument", bad
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.frames("files", every=0.5)
    assert exc.value.code == "invalid_argument" and "long.wav" in str(exc.value)


def test_chunks_of_text_files_tables_and_refused_sources(b, tmp_path):
    (tmp_path / "memo.txt").write_text("añb€cdefgh", encoding="utf-8")
    make_pdf(tmp_path / "a.pdf", ["x"])
    b.add_files("files", [tmp_path / "memo.txt", tmp_path / "a.pdf"])
    rel = b.chunks("files", chars=4)
    assert rel.columns == ["unit_ref", "parent_ref", "chunk_field", "char_start", "char_end", "text"]
    assert rel.order("char_start").project("text, char_start, char_end").fetchall() == [
        ("añb€", 0, 4), ("cdef", 4, 8), ("gh", 8, 10)]
    parent = b.sql("SELECT unit_ref FROM files WHERE file = 'memo.txt'").fetchone()[0]
    assert {(p, f) for p, f in rel.project("parent_ref, chunk_field").fetchall()} == {(parent, "text")}
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.chunks(b.pages("files"), chars=4)
    assert exc.value.code == "invalid_argument" and "ocr_pages" in str(exc.value)

    b.add_table("docs", [{"id": 1, "text": "abc"}, {"id": 2, "text": "abcdef"}], key="id")
    b.save_view("loud", "SELECT unit_ref, upper(text) AS text FROM docs")
    assert sorted(t for t, in b.chunks("docs", chars=3, where="id > 1").project("text").fetchall()) == ["abc", "def"]
    for source in ("SELECT * FROM docs", "loud", b["loud"], b["docs"].filter("id > 1"), b.sql("SELECT unit_ref FROM docs")):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.chunks(name=source, chars=3)
        assert exc.value.code == "invalid_argument" and "where=" in str(exc.value), source
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.chunks("docs", field="unit_ref", chars=3)
    assert exc.value.code == "invalid_argument" and "'text'" in str(exc.value)
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.chunks("docs", chars=3, where="no_such_column = 1")
    assert exc.value.code == "invalid_sql"
    with pytest.raises(laceleaf.LaceleafError):
        b.chunks("docs", chars=3, where="true); DROP TABLE docs; SELECT (1")
    assert "docs" in b.names()


def test_units_match_extensionless_tiff_by_mime_through_a_filtered_view(b, tmp_path):
    def tiles(path):
        with Image.open(path) as image:
            tie = image.tag_v2.get(33922)
        return [] if tie is None else [("tile-0", {"west": float(tie[3]), "north": float(tie[4])})]

    def geotiff(path):
        tags = TiffImagePlugin.ImageFileDirectory_v2()
        tags[33550] = (1.0, 1.0, 0.0)
        tags[33922] = (0.0, 0.0, 0.0, 10.0, 42.0, 0.0)
        Image.new("L", (8, 4)).save(path, format="TIFF", tiffinfo=tags)

    laceleaf.register_unit_adapter("test_tile", suffixes=[".tif"], enumerate_file=tiles)
    try:
        geotiff(tmp_path / "scan")
        geotiff(tmp_path / "other.tif")
        make_pdf(tmp_path / "a.pdf", ["x"])
        b.add_files("files", [tmp_path / "scan", tmp_path / "other.tif", tmp_path / "a.pdf"])
        b.save_view("images", "SELECT * FROM files WHERE kind = 'image'")
        picked = b.parts(b["images"].filter("file = 'scan'"), "test_tile")
        assert picked.project("file, unit_id, west, north").fetchall() == [("scan", "tile-0", 10.0, 42.0)]
        assert sorted(f for f, in b.parts("images", "test_tile").project("file").fetchall()) == ["other.tif", "scan"]
        assert b.parts("SELECT * FROM files WHERE kind = 'pdf'", "test_tile").fetchall() == []
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.parts("files", "no_such_adapter")
        assert exc.value.code == "invalid_argument"
    finally:
        laceleaf.unregister_unit_adapter("test_tile")


def test_relation_show_and_repr_html(b):
    b.add_table("notes", [{"id": i, "text": f"<n{i}>"} for i in range(3)], key="id")
    shown = b["notes"].order("id").show(limit=2)
    assert isinstance(shown, laceleaf.DisplayView)
    assert str(shown).splitlines()[0] == "unit_ref | id | text" and len(str(shown).splitlines()) == 4
    assert "&lt;n0&gt;" in shown.html and "<n2>" not in str(shown)
    assert b["notes"].order("id")._repr_html_() == b["notes"].order("id").show().html
    assert b["notes"].show(limit=0).html.count("<tr>") == 1
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["notes"].show(limit=-1)
    assert exc.value.code == "invalid_argument"


def test_pdf_page_citation_shows_a_highlighted_page(b, tmp_path):
    _pdf_files(b, tmp_path)
    ref = b.pages("files").filter("file = 'a.pdf' AND page = 1").project("unit_ref").fetchone()[0]
    cite = b.read(b.cite(ref, "Rivera").ref)
    (box,) = cite.highlights()
    view = cite.show(dpi=150)
    assert "a.pdf" in str(view) and "Rivera" in str(view) and "data:image" not in str(view)
    (png,) = _pngs(view.html)
    assert _amber_inside(png, box)
    (bigger,) = _pngs(cite.show(dpi=200).html)
    assert bigger.width > png.width
    assert cite._repr_html_() == view.html
    with pytest.raises(laceleaf.LaceleafError) as exc:
        cite.show(dpi=0)
    assert exc.value.code == "invalid_argument"


def test_image_box_text_file_and_table_citations_show(b, tmp_path):
    Image.new("RGB", (200, 100), "white").save(tmp_path / "photo.png")
    (tmp_path / "memo.txt").write_text("The council voted 5-2 to approve.")
    b.add_files("files", [tmp_path / "photo.png", tmp_path / "memo.txt"])
    photo, memo = (b.sql(f"SELECT unit_ref FROM files WHERE file = '{f}'").fetchone()[0] for f in ("photo.png", "memo.txt"))

    boxed = b.cite(photo, bbox=(0.1, 0.1, 0.5, 0.5))
    (png,) = _pngs(boxed.show().html)
    assert png.size == (200, 100) and _amber_inside(png, boxed.location)

    text = b.cite(memo, "voted 5-2")
    shown = text.show()
    assert "<mark>voted 5-2</mark>" in shown.html and "<img" not in shown.html

    b.add_table("awards", [{"id": 1, "text": "Acme won $5"}], key="id")
    row = b.cite("awards:1.0", "Acme", field="text")
    shown = row.show()
    assert "Acme" in str(shown) and "<img" not in shown.html

    both = laceleaf.show([text, boxed])
    assert len(_pngs(both.html)) == 1 and "<mark>voted 5-2</mark>" in both.html


# ---- review fixes (Gemini, B2 at 3ccec85) -----------------------------------------------------------------

def test_splitters_and_display_import_no_run_modules():
    # `import laceleaf.sources.splitters` loads laceleaf/__init__, which loads bucket -> recipes -> views, so a sys.modules
    # check cannot isolate these two files: read the imports they name instead.
    import ast
    from pathlib import Path

    forbidden = {"views", "manifest", "scopes", "plan", "attach"}
    for name in ("sources/splitters", "units/display"):
        tree = ast.parse((Path(laceleaf.__file__).parent / f"{name}.py").read_text())
        named = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                named |= {*(node.module or "").split("."), *(a.name for a in node.names)}
            elif isinstance(node, ast.Import):
                named |= {part for a in node.names for part in a.name.split(".")}
        assert not named & forbidden, (name, named & forbidden)


def _page_cite(bucket):
    ref = bucket.pages("files").filter("file = 'a.pdf' AND page = 1").project("unit_ref").fetchone()[0]
    return bucket.cite(ref, "Rivera")


def _tree(root):
    return {p.relative_to(root) for p in root.rglob("*")}


def test_a_snapshot_shows_a_page_without_writing_under_the_bucket(tmp_path):
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        _pdf_files(b, tmp_path)
        b.snapshot("s")
    root = tmp_path / "bucket"
    with laceleaf.open(root, snapshot="s") as snap:
        before = _tree(root)
        view = _page_cite(snap).show(dpi=150)
        assert len(_pngs(view.html)) == 1
        assert not {p for p in _tree(root) - before if "cache" in p.parts}


def test_a_bucket_that_cannot_be_written_still_shows_the_page(b, tmp_path):
    _pdf_files(b, tmp_path)
    cite = _page_cite(b)
    root = tmp_path / "bucket"
    root.chmod(0o500)
    try:
        assert len(_pngs(cite.show(dpi=150).html)) == 1
    finally:
        root.chmod(0o700)


def test_a_closed_bucket_shows_its_citations_as_text(b, tmp_path):
    _pdf_files(b, tmp_path)
    cite = _page_cite(b)
    b.close()
    view = cite.show()
    assert "<img" not in view.html and "Rivera" in view.html and "a.pdf" in str(view)


def test_a_relation_is_split_at_its_own_revision_and_project(b, tmp_path):
    _pdf_files(b, tmp_path)
    desk = b.project("desk")
    b.save_view("desk.pdfs", "SELECT * FROM files WHERE file = 'b.pdf'")
    assert b.pages(desk.sql("SELECT * FROM pdfs")).project("file").fetchall() == [("b.pdf",)]
    held = b["files"].filter("file = 'a.pdf'")
    make_pdf(tmp_path / "a.pdf", ["one page now"])
    b.add_files("files", [tmp_path / "a.pdf"])
    assert sorted(b.pages(held).project("page").fetchall()) == [(1,), (2,)]
    assert b.pages(b["files"].filter("file = 'a.pdf'")).project("page").fetchall() == [(1,)]


def test_frames_of_a_clip_selection_still_refuse_audio(b, tmp_path):
    make_wav(tmp_path / "talk.wav", 1.0)
    b.add_files("files", tmp_path / "talk.wav")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.frames(b.clips("files", seconds=0.5), every=0.5)
    assert exc.value.code == "invalid_argument" and "talk.wav" in str(exc.value)


def test_an_unknown_split_declaration_is_refused(b):
    from laceleaf.sources import splitters

    empty = "SELECT NULL::VARCHAR AS unit_ref WHERE false"   # frames() would accept it
    with pytest.raises(laceleaf.LaceleafError) as exc:
        splitters.from_declaration(b, {"split": "slices", "source": empty, "seconds": 1.0})
    assert exc.value.code == "invalid_argument"


def test_chunks_filter_non_stored_text_fields_and_status_marks_changed_parents_out_of_date(b, tmp_path):
    b.add_table("docs", [{"slug": "city-budget", "body": "alpha beta"}, {"slug": "parks", "body": "gamma"}], key="slug")

    @laceleaf.tool(columns={"v": str, "doc": laceleaf.Document})
    def emit_with_doc(row):
        return {"v": row["body"], "doc": row.new_document(b"\x89PNG\r\n\x1a\nfake", name="p.png")}

    b.run(emit_with_doc, over="docs", into="notes", strict=True)
    b.define("later", emit_with_doc, over="docs")

    # Carried key (`slug`), made-document column (`doc`), and laceleaf fixed columns are refused for chunks().
    for source, field in (("notes", "slug"), ("notes", "doc"), ("notes", "unit_ref"), ("notes", "key"), ("later", "slug")):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.chunks(name=source, field=field, chars=4)
        assert exc.value.code == "invalid_argument" and "'v'" in str(exc.value)

    # b.status() skips made-document collections and flags changed chunk parents as out_of_date when windows still fit.
    b.chunks("docs", field="body", chars=5).run(laceleaf.text_chunks, into="pieces", strict=True)
    assert {s for s, in b.sql("SELECT state FROM pieces_status").fetchall()} == {"done"}
    assert "notes.doc" not in {r[0] for r in b.status().project("layer").fetchall()}

    # Lengthening parent keeps both [0,5) and [5,10) windows as out_of_date with the new parent version.
    doc1_ent = b.sql("SELECT unit_ref FROM docs WHERE slug = 'city-budget'").fetchone()[0].rpartition(".")[0]
    doc2_ent = b.sql("SELECT unit_ref FROM docs WHERE slug = 'parks'").fetchone()[0].rpartition(".")[0]
    b.add_table("docs", [{"slug": "city-budget", "body": "alpha delta"}], key="slug")
    states = dict(b.status().filter("layer = 'pieces'").project("unit_ref, state").fetchall())
    assert states[f"{doc1_ent}~body:0-5.1"] == "out_of_date"
    assert states[f"{doc1_ent}~body:5-10.1"] == "out_of_date"
    assert states[f"{doc2_ent}~body:0-5.0"] == "done"

    # Shortening parent drops windows past the new length while keeping the window that still fits.
    b.add_table("docs", [{"slug": "city-budget", "body": "alpha"}], key="slug")
    states2 = dict(b.status().filter("layer = 'pieces'").project("unit_ref, state").fetchall())
    assert states2.get(f"{doc1_ent}~body:0-5.2") == "out_of_date"
    assert f"{doc1_ent}~body:5-10.2" not in states2

    # Rerunning after editing parent clears stale status (no duplicate out_of_date + done rows).
    b.chunks("docs", field="body", chars=5).run(laceleaf.text_chunks, into="pieces", strict=True)
    after_rerun = b.status().filter("layer = 'pieces'").project("unit_ref, state").fetchall()
    assert sorted(after_rerun) == sorted([(f"{doc1_ent}~body:0-5.2", "done"), (f"{doc2_ent}~body:0-5.0", "done")])

    # Replacing a 10-char ASCII file with 5 multi-byte UTF-8 chars (10 bytes) drops the 5-10 window.
    story = tmp_path / "story.txt"
    story.write_text("abcdefghij")
    b.add_files("files", [story])
    b.chunks("files", chars=5).run(laceleaf.text_chunks, into="file_pieces", strict=True)
    story.write_text("ééééé")
    b.add_files("files", [story])
    file_states = b.status().filter("layer = 'file_pieces'").project("unit_ref, state").fetchall()
    assert len(file_states) == 1 and "~text:0-5." in file_states[0][0] and file_states[0][1] == "out_of_date"
