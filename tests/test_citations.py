"""Citations, forwarding, liveness (gone/unknown_ref), spatial bbox citations, and SQL ref macros."""
import struct
import zlib
from pathlib import Path

import pyarrow as pa
import pytest
from conftest import make_pdf, make_wav

import laceleaf


def _make_png(width, height):
    """Build a minimal valid RGB PNG of the given dimensions using only stdlib."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def _make_jpeg(width, height):
    """Build a minimal JPEG header containing an APP0 segment and SOF0 marker with (width, height)."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def test_row_citations_disambiguation_and_gone_on_change(b):
    b.add_table("notes", pa.table({
        "id": [1, 2],
        "body": ["alarm once", "alarm twice alarm"],
    }), key="id")

    @laceleaf.tool(columns={"hit": str})
    def find_ambiguous(row):
        return {"hit": "a", "cite": row.cite("alarm", field="body")}

    s = b.run(find_ambiguous, over="notes", into="hits").summary
    assert (s.with_results, s.failed) == (1, 1)
    assert b.sql("SELECT code FROM hits_status WHERE last_attempt = 'failed'").fetchone()[0] == "citation_ambiguous"

    # Disambiguate repeated quote with at=
    @laceleaf.tool(columns={"hit": str})
    def find_exact(row):
        return {"hit": "a", "cite": row.cite("alarm", field="body", at=0)}

    b.run(find_exact, over="notes", into="exact")
    cite1 = b.sql("SELECT h.cite FROM exact h JOIN notes n ON n.unit_ref = h.input_unit_ref WHERE n.id = 1").fetchone()[0]
    ev = b.read(cite1)
    assert (ev.found_in, ev.field, ev.quote, ev.text) == ("notes", "body", "alarm", "alarm once")

    # Updating the cited row immediately makes the old citation read 'gone'
    b.add_table("notes", pa.table({"id": [1], "body": ["no alert here"]}), key="id")
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.read(cite1)
    assert e.value.code == "gone"

    with pytest.raises(laceleaf.LaceleafError) as e:
        b.read("not-a-citation")
    assert e.value.code == "unknown_ref"


def test_forwarded_citations_and_foreign_rejection(b):
    b.add_table("notes", pa.table({"id": [1, 2], "body": ["one", "two"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def stage1(row):
        return {"word": row["body"], "cite": row.cite(row["body"], field="body")}

    @laceleaf.tool(columns={"upper": str})
    def from_using(row):
        upstream = row.using["s1"][0]
        return {"upper": upstream["word"].upper(), "cite": upstream["cite"]}

    @laceleaf.tool(columns={"tag": str})
    def from_layer(unit):
        return {"tag": unit["word"] + "!", "cite": unit["cite"]}

    b.run(stage1, over="notes", into="s1")
    assert b.run(from_using, over="notes", into="s2", using=["s1"]).summary.with_results == 2
    assert b.run(from_layer, over="s1", into="s3").summary.with_results == 2

    cites = [c for c, in b.sql("SELECT cite FROM s1 ORDER BY word").fetchall()]
    assert b.read(cites[0]).quote == "one"

    # Passing a foreign citation string fails that unit with citation_mismatch
    foreign = cites[1]

    @laceleaf.tool(columns={"bad": str})
    def forge(row):
        return {"bad": "x", "cite": foreign}

    sf = b.run(forge, over="SELECT unit_ref FROM notes WHERE id = 1", into="forged", using=["s1"]).summary
    assert sf.failed == 1
    assert b.sql("SELECT code FROM forged_status").fetchone()[0] == "citation_mismatch"


def test_pdf_page_citations_and_sql_macros(b, tmp_path):
    pdf = make_pdf(tmp_path / "minutes.pdf", ["Bill 121215 introduced", "Vote passed unanimously"])
    b.add_files("minutes", [pdf])

    @laceleaf.tool(columns={"found": str})
    def scan(page):
        text = page.text()
        if "121215" in text:
            return {"found": "121215", "cite": page.cite("121215")}
        return {"found": "page", "cite": page.cite()}

    b.run(scan, over=b.pages("minutes"), into="mentions")
    file_ref = b.sql("SELECT unit_ref FROM minutes").fetchone()[0]

    rows = b.sql(
        "SELECT found, file_ref(input_unit_ref), page_of(input_unit_ref), file_ref(cite), page_of(cite) "
        "FROM mentions ORDER BY page_of(input_unit_ref)"
    ).fetchall()
    assert rows == [
        ("121215", file_ref, 1, file_ref, 1),
        ("page", file_ref, 2, file_ref, 2),
    ]

    c1 = b.sql("SELECT cite FROM mentions WHERE found = '121215'").fetchone()[0]
    ev = b.read(c1)
    assert (ev.page, ev.quote) == (1, "121215")
    assert b.sql("SELECT file_ref('not_a_ref'), page_of('not_a_ref')").fetchone() == (None, None)


def test_pdf_bbox_citations_sql_macros_and_gone(b, tmp_path):
    pdf = make_pdf(tmp_path / "budget.pdf", ["Scanned table cover", "Notes appendix"])
    b.add_files("budgets", [pdf])

    @laceleaf.tool(columns={"label": str})
    def box_page(page):
        if page.number == 1:
            return {"label": "total", "cite": page.cite(quote="Total $4.2M", bbox=(0.1, 0.2, 0.8, 0.35))}
        return {"label": "unquoted", "cite": page.cite(bbox=[0.0, 0.25, 1.0, 0.75])}

    assert b.run(box_page, over=b.pages("budgets"), into="boxes").summary.with_results == 2
    file_ref = b.sql("SELECT unit_ref FROM budgets").fetchone()[0]

    rows = b.sql(
        "SELECT label, file_ref(cite), page_of(cite), cite[1] FROM boxes ORDER BY page_of(input_unit_ref)"
    ).fetchall()
    assert [(r[0], r[1], r[2]) for r in rows] == [
        ("total", file_ref, 1),
        ("unquoted", file_ref, 2),
    ]
    cite1, cite2 = rows[0][3], rows[1][3]
    assert "#b:0.1,0.2,0.8,0.35:" in cite1

    ev1 = b.read(cite1)
    assert ev1.bbox == (0.1, 0.2, 0.8, 0.35)
    assert (ev1.page, ev1.width, ev1.height, ev1.quote, ev1.text) == (1, 612.0, 792.0, "Total $4.2M", None)
    assert Path(ev1.path).is_file()

    ev2 = b.read(cite2)
    assert ev2.bbox == (0.0, 0.25, 1.0, 0.75)
    assert (ev2.page, ev2.width, ev2.height, ev2.quote, ev2.text) == (2, 612.0, 792.0, None, None)

    # File.cite(..., page=1, bbox=...) works on PDF files too
    @laceleaf.tool(columns={"label": str})
    def box_file(file):
        return {"label": "from_file", "cite": file.cite(quote="Header", page=1, bbox=(0.05, 0.05, 0.95, 0.15))}

    assert b.run(box_file, over="budgets", into="file_boxes").summary.with_results == 1
    fcite = b.sql("SELECT cite FROM file_boxes").fetchone()[0]
    fev = b.read(fcite)
    assert (fev.bbox, fev.page, fev.width, fev.height, fev.quote) == ((0.05, 0.05, 0.95, 0.15), 1, 612.0, 792.0, "Header")

    # Redoing the carrying layer without that citation makes it gone
    @laceleaf.tool(columns={"label": str})
    def box_file_empty(file):
        return []

    b.run(box_file_empty, over="budgets", into="file_boxes")
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.read(fcite)
    assert e.value.code == "gone"

    # Replacing the PDF makes existing bbox citations gone
    make_pdf(pdf, ["Updated scanned table cover", "Notes appendix"])
    b.add_files("budgets", [pdf])
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.read(cite1)
    assert e.value.code == "gone"


def test_image_bbox_citations_png_and_jpeg(b, tmp_path):
    png = tmp_path / "stamp.png"
    png.write_bytes(_make_png(320, 200))
    jpg = tmp_path / "photo.jpg"
    jpg.write_bytes(_make_jpeg(640, 480))
    b.add_files("scans", [png, jpg])

    @laceleaf.tool(columns={"name": str})
    def detect(file):
        if file.file.endswith(".png"):
            return {"name": "stamp", "cite": file.cite(quote="Signature stamp", bbox=(0.25, 0.5, 0.75, 0.9))}
        return {"name": "photo", "cite": file.cite(quote="Seal", bbox=(0.1, 0.1, 0.4, 0.4))}

    assert b.run(detect, over="scans", into="detections").summary.with_results == 2

    png_ref, png_cite, png_fref, png_page = b.sql(
        "SELECT input_unit_ref, cite, file_ref(cite), page_of(cite) FROM detections WHERE name = 'stamp'"
    ).fetchone()
    assert png_fref == png_ref and png_page is None
    ev_png = b.read(png_cite)
    assert ev_png.bbox == (0.25, 0.5, 0.75, 0.9)
    assert (ev_png.page, ev_png.width, ev_png.height, ev_png.quote, ev_png.text) == (None, 320.0, 200.0, "Signature stamp", None)
    assert Path(ev_png.path).is_file()

    jpg_cite = b.sql("SELECT cite FROM detections WHERE name = 'photo'").fetchone()[0]
    ev_jpg = b.read(jpg_cite)
    assert (ev_jpg.bbox, ev_jpg.page, ev_jpg.width, ev_jpg.height, ev_jpg.quote) == ((0.1, 0.1, 0.4, 0.4), None, 640.0, 480.0, "Seal")

    # Dropping the image makes its bbox citation gone (not unknown_ref)
    b.drop_files("scans", "stamp.png")
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.read(png_cite)
    assert e.value.code == "gone"


def test_made_documents_bbox_citations_resolve_parent(b, tmp_path):
    pdf = make_pdf(tmp_path / "packet.pdf", ["Agenda cover", "Item A budget", "Item B zoning"])
    b.add_files("packets", [pdf])
    crop_bytes = _make_png(160, 120)

    @laceleaf.tool(columns={"kind": str, "doc": laceleaf.Document})
    def split(file):
        yield {"key": "slice", "kind": "pdf", "doc": file.pages(2, 3)}
        yield {"key": "crop", "kind": "png", "doc": file.new_document(
            crop_bytes, name="crop.png", cite=file.cite("Agenda cover", page=1))}

    assert b.run(split, over="packets", into="items").summary.with_results == 1

    # Made PDF page bbox citation resolves c.parent back to parent PDF page 2
    @laceleaf.tool(columns={"label": str})
    def box_made_pdf(page):
        if page.number == 1:
            return {"label": "made_pdf_box", "cite": page.cite(quote="Line item", bbox=(0.1, 0.3, 0.9, 0.4))}
        return []

    assert b.run(box_made_pdf, over=b.pages("items.doc"), into="pdf_boxes").summary.with_results == 1
    pdf_cite = b.sql("SELECT cite FROM pdf_boxes").fetchone()[0]
    ev_pdf = b.read(pdf_cite)
    assert (ev_pdf.bbox, ev_pdf.page, ev_pdf.width, ev_pdf.height, ev_pdf.quote) == (
        (0.1, 0.3, 0.9, 0.4), 1, 612.0, 792.0, "Line item")
    parent_pdf = b.read(ev_pdf.parent)
    assert parent_pdf.page == 2 and "Item A budget" in parent_pdf.text

    # Made PNG image bbox citation resolves c.parent back to the cite passed to new_document
    @laceleaf.tool(columns={"label": str})
    def box_made_png(file):
        if file.file.endswith(".png"):
            return {"label": "made_png_box", "cite": file.cite(quote="Stamp", bbox=(0.2, 0.2, 0.6, 0.8))}
        return []

    assert b.run(box_made_png, over="items.doc", into="png_boxes").summary.with_results == 1
    png_cite = b.sql("SELECT cite FROM png_boxes").fetchone()[0]
    ev_png = b.read(png_cite)
    assert (ev_png.bbox, ev_png.page, ev_png.width, ev_png.height, ev_png.quote) == (
        (0.2, 0.2, 0.6, 0.8), None, 160.0, 120.0, "Stamp")
    parent_png = b.read(ev_png.parent)
    assert parent_png.page == 1 and parent_png.quote == "Agenda cover"


def test_invalid_bbox_citations_fail_with_citation_mismatch(b, tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["Hello world"])
    png = tmp_path / "img.png"
    png.write_bytes(_make_png(50, 50))
    txt = tmp_path / "note.txt"
    txt.write_text("plain text")
    wav = make_wav(tmp_path / "clip.wav", 1.0)
    b.add_files("docs", [pdf, png, txt, wav])

    bad_page_cases = [
        ("neg", dict(bbox=(-0.1, 0.2, 0.8, 0.5))),
        ("over_one", dict(bbox=(0.1, 0.2, 1.1, 0.5))),
        ("reversed_x", dict(bbox=(0.8, 0.2, 0.1, 0.5))),
        ("equal_y", dict(bbox=(0.1, 0.5, 0.8, 0.5))),
        ("bool_coord", dict(bbox=(False, 0.2, 0.8, 0.5))),
        ("nan_coord", dict(bbox=(0.1, float("nan"), 0.8, 0.5))),
        ("inf_coord", dict(bbox=(0.1, 0.2, float("inf"), 0.5))),
        ("wrong_len", dict(bbox=(0.1, 0.2, 0.8))),
        ("with_at", dict(quote="Hello", bbox=(0.1, 0.2, 0.8, 0.5), at=0)),
        ("with_span", dict(bbox=(0.1, 0.2, 0.8, 0.5), start=0, end=5)),
        ("with_field", dict(bbox=(0.1, 0.2, 0.8, 0.5), field="body")),
        ("non_str_quote", dict(quote=123, bbox=(0.1, 0.2, 0.8, 0.5))),
    ]
    for name, kwargs in bad_page_cases:
        @laceleaf.tool(columns={"v": str})
        def bad_page(page, kw=kwargs):
            return {"v": "x", "cite": page.cite(**kw)}

        s = b.run(bad_page, over=b.pages("docs"), into=f"bad_p_{name}").summary
        assert s.failed == 1, name
        assert b.sql(f"SELECT code FROM bad_p_{name}_status").fetchone()[0] == "citation_mismatch", name

    bad_file_cases = [
        ("pdf_no_page", "doc.pdf", dict(bbox=(0.1, 0.2, 0.8, 0.5))),
        ("pdf_with_t0", "doc.pdf", dict(page=1, bbox=(0.1, 0.2, 0.8, 0.5), t0=0.0, t1=1.0)),
        ("png_with_page", "img.png", dict(page=1, bbox=(0.1, 0.2, 0.8, 0.5))),
        ("png_with_at", "img.png", dict(bbox=(0.1, 0.2, 0.8, 0.5), at=0)),
        ("txt_unsupported", "note.txt", dict(bbox=(0.1, 0.2, 0.8, 0.5))),
        ("wav_unsupported", "clip.wav", dict(bbox=(0.1, 0.2, 0.8, 0.5))),
    ]
    for name, fname, kwargs in bad_file_cases:
        @laceleaf.tool(columns={"v": str})
        def bad_file(file, kw=kwargs):
            return {"v": "x", "cite": file.cite(**kw)}

        s = b.run(bad_file, over=f"SELECT unit_ref FROM docs WHERE file = '{fname}'", into=f"bad_f_{name}").summary
        assert s.failed == 1, name
        assert b.sql(f"SELECT code FROM bad_f_{name}_status").fetchone()[0] == "citation_mismatch", name


def test_citation_location_types_frozen_and_hand_built_rejection(b, tmp_path):
    from dataclasses import FrozenInstanceError

    png = tmp_path / "still.png"
    png.write_bytes(_make_png(120, 80))
    wav = make_wav(tmp_path / "audio.wav", 1.5)
    b.add_files("media", [png, wav])

    @laceleaf.tool(columns={"kind": str})
    def cite_media(file):
        if file.file.endswith(".png"):
            return {"kind": "whole", "cite": file.cite()}
        return {"kind": "audio", "cite": file.cite("spoken words", t0=0.2, t1=0.8)}

    assert b.run(cite_media, over="media", into="media_cites").summary.with_results == 2
    by_kind = dict(b.sql("SELECT kind, cite[1] FROM media_cites").fetchall())

    assert by_kind["whole"].endswith("#file")
    whole_ev = b.read(by_kind["whole"])
    assert isinstance(whole_ev.location, laceleaf.WholeFile)
    assert whole_ev.quote is None and whole_ev.text is None
    assert whole_ev.highlights() == ()

    audio_ev = b.read(by_kind["audio"])
    assert isinstance(audio_ev.location, laceleaf.TimeRange)
    assert (audio_ev.t0, audio_ev.t1, audio_ev.quote) == (0.2, 0.8, "spoken words")
    with pytest.raises(FrozenInstanceError):
        audio_ev.quote = "mutated"

    # Hand-built invalid Citations are rejected at construction with citation_mismatch
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf.Citation("r", "u", "s", laceleaf.TimeRange(2.0, 1.0))
    assert exc.value.code == "citation_mismatch"
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf.Citation("r", "u", "s", laceleaf.WholeFile(), quote="disallowed")
    assert exc.value.code == "citation_mismatch"
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf.Citation("r", "u", "s", laceleaf.TextSpan(0, 3, field="body"), quote=None)
    assert exc.value.code == "citation_mismatch"


def test_ocr_layer_citation_parent_traces_to_page_box(b, tmp_path):
    pdf = make_pdf(tmp_path / "scan.pdf", ["STATE OF WASHINGTON - KING COUNTY"])
    b.add_files("scans", [pdf])

    @laceleaf.tool(columns={"text": str})
    def ocr_lines(page):
        return {
            "text": "STATE OF WASHINGTON - KING COUNTY",
            "cite": page.cite(quote="STATE OF WASHINGTON - KING COUNTY", bbox=(0.12, 0.08, 0.78, 0.12)),
        }

    @laceleaf.tool(columns={"county": str})
    def find_county(row):
        return {"county": "KING COUNTY", "cite": row.cite("KING COUNTY", field="text")}

    assert b.run(ocr_lines, over=b.pages("scans"), into="ocr").summary.with_results == 1
    assert b.run(find_county, over="ocr", into="hits").summary.with_results == 1

    hit_cite = b.sql("SELECT cite FROM hits").fetchone()[0]
    ev = b.read(hit_cite)
    assert isinstance(ev.location, laceleaf.TextSpan)
    assert (ev.field, ev.quote, ev.text) == ("text", "KING COUNTY", "STATE OF WASHINGTON - KING COUNTY")
    assert ev.parent is not None

    parent_ev = b.read(ev.parent)
    assert isinstance(parent_ev.location, laceleaf.Box)
    assert parent_ev.page == 1
    assert parent_ev.bbox == (0.12, 0.08, 0.78, 0.12)
    assert parent_ev.highlights() == (parent_ev.location,)
    assert Path(parent_ev.path).is_file()

    # Re-running OCR with changed text makes the downstream hit citation gone
    @laceleaf.tool(columns={"text": str})
    def ocr_lines_updated(page):
        return {
            "text": "STATE OF WASHINGTON - PIERCE COUNTY",
            "cite": page.cite(quote="STATE OF WASHINGTON - PIERCE COUNTY", bbox=(0.12, 0.08, 0.78, 0.12)),
        }

    b.run(ocr_lines_updated, over=b.pages("scans"), into="ocr")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.read(hit_cite)
    assert exc.value.code == "gone"


def test_pdf_text_citation_highlights(b, tmp_path):
    pdf = make_pdf(tmp_path / "minutes.pdf", ["Opposed: 4 - Hollingsworth, Juarez, Rivera, Saka"])
    b.add_files("minutes", [pdf])

    @laceleaf.tool(columns={"vote": str})
    def extract(page):
        return {"vote": "opposed", "cite": page.cite("Hollingsworth, Juarez, Rivera, Saka")}

    assert b.run(extract, over=b.pages("minutes"), into="votes").summary.with_results == 1
    cite = b.sql("SELECT cite FROM votes").fetchone()[0]
    ev = b.read(cite)
    assert isinstance(ev.location, laceleaf.TextSpan)
    assert ev.page == 1
    boxes = ev.highlights()
    assert len(boxes) == 1
    assert isinstance(boxes[0], laceleaf.Box)
    assert boxes[0].page == 1
    assert 0.0 <= boxes[0].x0 < boxes[0].x1 <= 1.0
    assert 0.0 <= boxes[0].y0 < boxes[0].y1 <= 1.0


def test_pdf_text_citation_highlights_disambiguates_repeated_words(b, tmp_path):
    pdf = make_pdf(tmp_path / "repeat.pdf", ["Paid   then   Paid"])
    b.add_files("docs", [pdf])
    immediate = {}

    @laceleaf.tool(columns={"which": str})
    def cite_both(page):
        text = page.text()
        first_at = text.find("Paid")
        second_at = text.find("Paid", first_at + 1)
        c1 = page.cite("Paid", at=first_at)
        c2 = page.cite("Paid", at=second_at)
        immediate["first"] = c1.highlights()
        immediate["second"] = c2.highlights()
        yield {"key": "first", "which": "first", "cite": c1}
        yield {"key": "second", "which": "second", "cite": c2}

    assert b.run(cite_both, over=b.pages("docs"), into="paid").summary.with_results == 1
    by_which = dict(b.sql("SELECT which, cite FROM paid").fetchall())
    ev1 = b.read(by_which["first"])
    ev2 = b.read(by_which["second"])
    assert ev1.start != ev2.start
    h1 = ev1.highlights()
    h2 = ev2.highlights()
    assert len(h1) == 1 and len(h2) == 1
    assert h2[0].x0 > h1[0].x1
    assert immediate["first"] == h1
    assert immediate["second"] == h2


def test_pdf_text_citation_highlights_spaced_occurrences(b, tmp_path):
    from dataclasses import replace
    # The second printed occurrence has unusually wide character spacing.
    stream = b"BT /F1 12 Tf 72 720 Td (Paid) Tj 0 -48 Td 5 Tc (Paid) Tj ET"
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(stream)).encode() + b" >> stream\n" + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    pdf = tmp_path / "spaced.pdf"
    pdf.write_bytes(bytes(out))
    b.add_files("spaced", [pdf])
    immediate = {}

    @laceleaf.tool(columns={"which": str})
    def cite_both(page):
        text = page.text()
        first_at = text.find("Paid")
        second_at = text.find("Paid", first_at + 1)
        assert first_at >= 0 and second_at > first_at
        c1 = page.cite("Paid", at=first_at)
        c2 = page.cite("Paid", at=second_at)
        immediate["first"] = c1.highlights()
        immediate["second"] = c2.highlights()
        yield {"key": "first", "which": "first", "cite": c1}
        yield {"key": "second", "which": "second", "cite": c2}

    assert b.run(cite_both, over=b.pages("spaced"), into="paid_spaced").summary.with_results == 1
    by_which = dict(b.sql("SELECT which, cite FROM paid_spaced").fetchall())
    ev1 = b.read(by_which["first"])
    ev2 = b.read(by_which["second"])
    first, = ev1.highlights()
    second, = ev2.highlights()
    assert immediate["first"] == (first,) and immediate["second"] == (second,)
    assert second.y0 > first.y1
    # If the text layer counts an extra occurrence, do not attribute a rectangle by guesswork.
    assert replace(ev2, _text=(ev2.text or "") + " Paid").highlights() == ()
