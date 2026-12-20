from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import pytest
from conftest import found_fields, make_pdf

import laceleaf
import laceleaf_tools

ENGINE = "test_read_pages_ocr"


@pytest.fixture
def ocr_calls():  # type: ignore[no-untyped-def]
    calls: list[tuple[int, int]] = []
    texts = ["SCANNED CONTRACT BODY", "REPLACED LEASE TERMS"]

    def engine(image: Any) -> list[dict[str, Any]]:
        text = texts[min(len(calls), len(texts) - 1)]
        calls.append(image.size)
        return [{"text": text, "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}]

    laceleaf_tools.register_ocr_engine(ENGINE, engine, version="1")
    try:
        yield calls
    finally:
        laceleaf_tools.unregister_ocr_engine(ENGINE)


def _add(b: laceleaf.Bucket, src: Path) -> None:
    b.add_files("files", str(src / "*.pdf"), root=str(src))


def _coverage(b: laceleaf.Bucket) -> dict[str, int]:
    (row,) = b["page_text_coverage"].rows()
    return dict(row)


@pytest.fixture
def src(tmp_path: Path) -> Path:
    src = tmp_path / "drop"
    src.mkdir()
    make_pdf(src / "memo.pdf", ["Harbor Pumps invoice total 420"])
    make_pdf(src / "scan.pdf", [""])
    return src


def test_one_call_reads_embedded_text_and_ocrs_flagged_pages(
    b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    _add(b, src)
    pages = laceleaf_tools.read_pages(b, ocr=ENGINE)

    rows = sorted(pages.rows(), key=lambda r: r["file"])
    assert [(r["file"], r["page"], r["method"], r["text"]) for r in rows] == [
        ("memo.pdf", 1, "embedded", "Harbor Pumps invoice total 420"),
        ("scan.pdf", 1, f"ocr:{ENGINE}", "SCANNED CONTRACT BODY"),
    ]
    assert b["page_text_pending"].rows() == []
    assert _coverage(b) == {"pages": 2, "embedded": 1, "ocr_done": 1, "pending": 0}
    assert len(ocr_calls) == 1

    progress: list[laceleaf.RunProgress] = []
    laceleaf_tools.read_pages(b, ocr=ENGINE, on_progress=progress.append)
    assert len(ocr_calls) == 1
    assert [(p.total, p.processed) for p in progress if p.layer == "page_text_ocr" and p.committed] == [(0, 0)]


def test_rows_cite_and_search_over_both_sides(b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]]) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=ENGINE)

    @laceleaf.tool(columns={"word": str})
    def find(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        for word in ("CONTRACT", "Pumps"):
            if word in row["text"]:
                yield {"word": word, "cite": row.cite(word, field="text")}

    b.run(find, over="page_text", into="hits")
    cites = {h["word"]: h["cite"][0] for h in b["hits"].rows()}

    ocr_cite = cites["CONTRACT"]
    assert (ocr_cite.file, ocr_cite.page, ocr_cite.quote) == ("scan.pdf", 1, "CONTRACT")
    (box,) = ocr_cite.highlights()
    assert (box.x0, box.y0, box.x1, box.y1) == pytest.approx((0.1, 0.2, 0.8, 0.25))

    embedded_cite = cites["Pumps"]
    assert (embedded_cite.file, embedded_cite.page, embedded_cite.quote) == ("memo.pdf", 1, "Pumps")
    (box,) = embedded_cite.highlights()
    assert 0 < box.x0 < box.x1 < 1

    found = b.search(["page_text"], "harbor OR contract").rows()
    assert {r["text"] for r in found} == {"Harbor Pumps invoice total 420", "SCANNED CONTRACT BODY"}
    assert {r["text"] for r in b["page_text"].search("scanned").rows()} == {"SCANNED CONTRACT BODY"}


def test_row_cite_outside_a_tool_resolves_like_read(b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]]) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=ENGINE)

    @laceleaf.tool(columns={"word": str})
    def find(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        for word in ("CONTRACT", "Pumps"):
            if word in row["text"]:
                yield {"word": word, "cite": row.cite(word, field="text")}

    b.run(find, over="page_text", into="hits")
    in_tool = {h["word"]: h["cite"][0] for h in b["hits"].rows()}

    for layer, word in (("page_text_ocr", "CONTRACT"), ("page_text_embedded", "Pumps")):
        (ref,) = b.sql(f"SELECT unit_ref FROM {layer}").fetchone()
        outside = b[layer].row(ref).cite(word, field="text")
        read = b.read(outside.ref)
        assert outside.page == read.page == 1
        assert outside.highlights() == read.highlights() != ()
        assert outside.ref == in_tool[word].ref
        assert (in_tool[word].page, in_tool[word].highlights()) == (read.page, read.highlights())


def test_replaced_pdf_drops_old_ocr_and_reruns_only_its_pages(
    b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=ENGINE)
    assert len(ocr_calls) == 1

    scan = src / "scan.pdf"
    make_pdf(scan, ["", "second scan page"])
    os.utime(scan, (scan.stat().st_atime, scan.stat().st_mtime + 10))
    _add(b, src)
    progress: list[laceleaf.RunProgress] = []
    pages = laceleaf_tools.read_pages(b, ocr=ENGINE, on_progress=progress.append)

    gate = [p for p in progress if p.layer == "page_text_embedded"]
    assert (gate[-1].processed, gate[-1].reused) == (2, 1)
    assert [p.processed for p in progress if p.layer == "page_text_ocr"][-1] == 1
    assert len(ocr_calls) == 2
    texts = {(r["file"], r["page"]): r["text"] for r in pages.rows()}
    assert texts == {
        ("memo.pdf", 1): "Harbor Pumps invoice total 420",
        ("scan.pdf", 1): "REPLACED LEASE TERMS",
        ("scan.pdf", 2): "second scan page",
    }
    assert "SCANNED CONTRACT BODY" not in texts.values()
    assert _coverage(b) == {"pages": 3, "embedded": 2, "ocr_done": 1, "pending": 0}


def test_without_ocr_sets_up_only_the_embedded_side(b: laceleaf.Bucket, src: Path) -> None:
    _add(b, src)
    pages = laceleaf_tools.read_pages(b, ocr=None)

    assert b.sql("SELECT count(*) FROM page_text_ocr").fetchone() == (0,)
    assert [(r["file"], r["method"]) for r in pages.rows()] == [("memo.pdf", "embedded")]
    (lines, words) = b.sql('SELECT lines, words FROM "page_text"').fetchone()
    assert lines is None
    assert [w["text"] for w in words] == ["Harbor", "Pumps", "invoice", "total", "420"]
    assert [(r["file"], r["page"]) for r in b["page_text_pending"].rows()] == [("scan.pdf", 1)]
    assert _coverage(b) == {"pages": 2, "embedded": 1, "ocr_done": 0, "pending": 1}




OTHER = "test_read_pages_other_ocr"


@pytest.fixture
def other_engine():  # type: ignore[no-untyped-def]
    laceleaf_tools.register_ocr_engine(OTHER, lambda _image: [{"text": "OTHER ENGINE TEXT", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}], version="1")
    try:
        yield OTHER
    finally:
        laceleaf_tools.unregister_ocr_engine(OTHER)


def _texts(b: laceleaf.Bucket) -> dict[str, tuple[str, str]]:
    return {r["file"]: (r["method"], r["text"]) for r in b["page_text"].rows()}


def test_another_engine_named_replaces_saved_ocr(
    b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]], other_engine: str
) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=ENGINE)

    laceleaf_tools.read_pages(b, ocr=other_engine)

    assert _texts(b)["scan.pdf"] == (f"ocr:{other_engine}", "OTHER ENGINE TEXT")
    assert _coverage(b) == {"pages": 2, "embedded": 1, "ocr_done": 1, "pending": 0}


def test_saved_ocr_is_redone_after_the_engine_version_changes(
    b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=ENGINE)
    laceleaf_tools.register_ocr_engine(ENGINE, lambda _image: [{"text": "VERSION TWO TEXT", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}], version="2")

    laceleaf_tools.read_pages(b, ocr=ENGINE)

    assert _texts(b)["scan.pdf"] == (f"ocr:{ENGINE}", "VERSION TWO TEXT")
    assert _coverage(b) == {"pages": 2, "embedded": 1, "ocr_done": 1, "pending": 0}


def test_another_engine_redoes_every_flagged_page(
    b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]], other_engine: str
) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=ENGINE)
    make_pdf(src / "scan2.pdf", [""])
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=other_engine)

    assert b["page_text_pending"].rows() == []
    texts = _texts(b)
    assert texts["scan.pdf"] == (f"ocr:{other_engine}", "OTHER ENGINE TEXT")
    assert texts["scan2.pdf"] == (f"ocr:{other_engine}", "OTHER ENGINE TEXT")
    assert len(ocr_calls) == 1
    assert _coverage(b) == {"pages": 3, "embedded": 1, "ocr_done": 2, "pending": 0}


def test_explicit_redo_replaces_saved_ocr_with_the_new_engine(
    b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]], other_engine: str
) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=ENGINE)

    ocred = b["page_text_ocr"].project("input_unit_ref AS unit_ref")
    b.pages(ocred).run(laceleaf_tools.ocr_pages(engine=other_engine), into="page_text_ocr")

    assert _texts(b)["scan.pdf"] == (f"ocr:{other_engine}", "OTHER ENGINE TEXT")
    assert _texts(b)["memo.pdf"] == ("embedded", "Harbor Pumps invoice total 420")
    assert _coverage(b) == {"pages": 2, "embedded": 1, "ocr_done": 1, "pending": 0}


def test_explicit_redo_includes_pages_where_ocr_found_no_text(
    b: laceleaf.Bucket, src: Path, other_engine: str
) -> None:
    blank = "blank_engine"
    laceleaf_tools.register_ocr_engine(blank, lambda _image: [], version="1")
    try:
        _add(b, src)
        laceleaf_tools.read_pages(b, ocr=blank)
        assert "scan.pdf" not in _texts(b)
        assert _coverage(b) == {"pages": 2, "embedded": 1, "ocr_done": 1, "pending": 0}

        ocred = b["page_text_ocr"].project("input_unit_ref AS unit_ref")
        b.pages(ocred).run(laceleaf_tools.ocr_pages(engine=other_engine), into="page_text_ocr")

        assert _texts(b)["scan.pdf"] == (f"ocr:{other_engine}", "OTHER ENGINE TEXT")
    finally:
        laceleaf_tools.unregister_ocr_engine(blank)


def test_extract_over_page_text_cites_ocr_boxes_on_scanned_pages(
    b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    from pydantic import BaseModel

    class Body(BaseModel):
        body: str | None = None

    name = "test_read_pages_extract"
    reply = found_fields({"body": {"value": "contract", "quote": "SCANNED CONTRACT BODY", "page": 1}})
    laceleaf_tools.register_extractor(name, lambda _sys, _user: reply, version="1")
    try:
        _add(b, src)
        laceleaf_tools.read_pages(b, ocr=ENGINE)
        assert {r["file"]: r["lines"] is None for r in b["page_text"].rows()} == {"memo.pdf": True, "scan.pdf": False}

        b["files"].filter("file = 'scan.pdf'").run(
            laceleaf_tools.extract(schema=Body, engine=name, source=b["page_text"]), into="found", strict=True
        )
        (cite,) = b["found"].citations()
        assert cite.page == 1
        assert cite.meta["grounding"] == "ocr_match"
    finally:
        laceleaf_tools.unregister_extractor(name)


def test_read_pages_exposes_words_column_for_both_ocr_and_embedded(b: laceleaf.Bucket, src: Path) -> None:
    word_engine = "test_read_pages_words_ocr"
    expected_words = [
        {"text": "SCANNED", "x0": 0.1, "y0": 0.2, "x1": 0.35, "y1": 0.25},
        {"text": "CONTRACT", "x0": 0.38, "y0": 0.2, "x1": 0.65, "y1": 0.25},
        {"text": "BODY", "x0": 0.68, "y0": 0.2, "x1": 0.8, "y1": 0.25},
    ]

    def engine(_image: Any) -> list[dict[str, Any]]:
        return [
            {
                "text": "SCANNED CONTRACT BODY",
                "x0": 0.1,
                "y0": 0.2,
                "x1": 0.8,
                "y1": 0.25,
                "words": expected_words,
            }
        ]

    laceleaf_tools.register_ocr_engine(word_engine, engine, version="1")
    try:
        _add(b, src)
        laceleaf_tools.read_pages(b, ocr=word_engine)
        # In page_text_embedded, needs_ocr=True pages store words=[], while usable embedded pages carry word boxes.
        emb_by_file = {r["file"]: r for r in b["page_text_embedded"].rows()}
        assert emb_by_file["scan.pdf"]["needs_ocr"] is True
        assert emb_by_file["scan.pdf"]["words"] == []
        assert emb_by_file["memo.pdf"]["needs_ocr"] is False
        assert [w["text"] for w in emb_by_file["memo.pdf"]["words"]] == ["Harbor", "Pumps", "invoice", "total", "420"]

        by_file = {r["file"]: r for r in b["page_text"].rows()}
        assert by_file["memo.pdf"]["lines"] is None
        memo_words = by_file["memo.pdf"]["words"]
        assert [w["text"] for w in memo_words] == ["Harbor", "Pumps", "invoice", "total", "420"]
        for wb in memo_words:
            assert 0.0 <= wb["x0"] < wb["x1"] <= 1.0
            assert 0.0 <= wb["y0"] < wb["y1"] <= 1.0
        for left, right in zip(memo_words, memo_words[1:], strict=False):
            assert left["x1"] < right["x0"]

        assert by_file["scan.pdf"]["lines"] == [
            {"text": "SCANNED CONTRACT BODY", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}
        ]
        assert by_file["scan.pdf"]["words"] == expected_words
        unnested = b.sql(
            "SELECT file, w.text FROM page_text, unnest(words) AS t(w) ORDER BY file, w.x0"
        ).fetchall()
        assert unnested == [
            ("memo.pdf", "Harbor"),
            ("memo.pdf", "Pumps"),
            ("memo.pdf", "invoice"),
            ("memo.pdf", "total"),
            ("memo.pdf", "420"),
            ("scan.pdf", "SCANNED"),
            ("scan.pdf", "CONTRACT"),
            ("scan.pdf", "BODY"),
        ]
    finally:
        laceleaf_tools.unregister_ocr_engine(word_engine)


def _make_geometry_pdf(
    path: Path,
    *,
    mediabox: tuple[int, int, int, int],
    cropbox: tuple[int, int, int, int] | None = None,
    rotate: int = 0,
) -> Path:
    stream = b"BT /F1 12 Tf 100 500 Td (Harbor Pumps 420) Tj 0 -20 Td (Second Row) Tj ET"
    page_dict = f"<< /Type /Page /Parent 2 0 R /MediaBox [{mediabox[0]} {mediabox[1]} {mediabox[2]} {mediabox[3]}]"
    if cropbox is not None:
        page_dict += f" /CropBox [{cropbox[0]} {cropbox[1]} {cropbox[2]} {cropbox[3]}]"
    if rotate:
        page_dict += f" /Rotate {rotate}"
    page_dict += " /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        page_dict.encode("ascii"),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets: list[int] = []
    for num, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (num, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
    return path


@pytest.mark.parametrize(
    ("name", "mediabox", "cropbox", "rotate"),
    [
        ("rot0", (0, 0, 612, 792), None, 0),
        ("rot90", (0, 0, 612, 792), None, 90),
        ("rot180", (0, 0, 612, 792), None, 180),
        ("rot270", (0, 0, 612, 792), None, 270),
        ("crop", (0, 0, 612, 792), (50, 100, 500, 700), 0),
        ("crop_rot90", (0, 0, 612, 792), (50, 100, 500, 700), 90),
        ("offset_media", (-20, 30, 592, 822), None, 0),
        ("offset_crop_rot270", (-20, 30, 592, 822), (40, 80, 540, 720), 270),
    ],
)
def test_embedded_words_affine_matches_pdfium_across_rotations_cropbox_and_offset_mediabox(
    tmp_path: Path,
    name: str,
    mediabox: tuple[int, int, int, int],
    cropbox: tuple[int, int, int, int] | None,
    rotate: int,
) -> None:
    import math
    from contextlib import closing

    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    from laceleaf.media.blobs import pdfium_text, pdfium_text_units
    from laceleaf.pdfs.words import _extract_open_page_chars, group_chars_to_words
    from laceleaf.units.pdf_geometry import PageChar, _char_font_size, _rect_to_box
    from laceleaf_tools.pdfs._pdf import inspect_page_for_text

    pdf = _make_geometry_pdf(tmp_path / f"{name}.pdf", mediabox=mediabox, cropbox=cropbox, rotate=rotate)
    decision, fast_words = inspect_page_for_text(str(pdf), 1)
    assert decision.needs_ocr is False
    assert {w["text"] for w in fast_words} == {"Harbor", "Pumps", "420", "Second", "Row"}

    with closing(pdfium.PdfDocument(str(pdf))) as doc, closing(doc[0]) as page, closing(page.get_textpage()) as tp:
        raw, text = pdfium_text(tp)
        pw, ph = page.get_size()
        dev_w, dev_h = max(1, round(pw * 10)), max(1, round(ph * 10))
        page_rot = int(page.get_rotation())
        units = pdfium_text_units(raw)
        ref_chars: list[PageChar] = []
        ref_dirs: list[int] = []
        for offset, ch in enumerate(text):
            if ch.isspace():
                continue
            ci = pdfium_c.FPDFText_GetCharIndexFromTextIndex(tp, units[offset])
            if ci < 0 or pdfium_c.FPDFText_IsGenerated(tp, ci) == 1:
                continue
            left, bottom, right, top = tp.get_charbox(ci)
            box = _rect_to_box(
                page,
                left,
                bottom,
                right,
                top,
                dev_w=dev_w,
                dev_h=dev_h,
                page_number=1,
                page_w=float(pw),
                page_h=float(ph),
            )
            if box is not None:
                ref_chars.append(PageChar(offset, ch, box, _char_font_size(tp, ci)))
                rad = float(pdfium_c.FPDFText_GetCharAngle(tp.raw, ci))
                deg = math.degrees(rad) if math.isfinite(rad) else 0.0
                ref_dirs.append((round((page_rot + deg) / 90.0) * 90) % 360)
        canon_chars, canon_dirs, ref_spans, _cw, _ch = _extract_open_page_chars(page, tp, 1, raw, text)
        assert (list(canon_chars), list(canon_dirs)) == (ref_chars, ref_dirs)
        ref_words = group_chars_to_words(
            text, ref_chars, float(pw), float(ph), directions=ref_dirs, spans=ref_spans
        )

    assert fast_words == ref_words


def test_inspect_page_groups_words_outside_pdfium_lock_and_skips_char_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from laceleaf.media.blobs import PDFIUM_LOCK
    from laceleaf.media.byte_facts import BYTE_FACTS
    from laceleaf_tools.pdfs import _pdf as _ocr_pdf

    pdf = make_pdf(tmp_path / "lock_check.pdf", ["Harbor Pumps invoice total 420"])
    BYTE_FACTS.clear()

    lock_free_observations: list[bool] = []
    real_group = _ocr_pdf._group_raw_chars_to_words

    def spy_group(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        acquired_by_peer: list[bool] = []

        def probe() -> None:
            got = PDFIUM_LOCK.acquire(blocking=False)
            if got:
                PDFIUM_LOCK.release()
            acquired_by_peer.append(got)

        t = threading.Thread(target=probe)
        t.start()
        t.join()
        lock_free_observations.append(acquired_by_peer[0])
        return real_group(*args, **kwargs)

    monkeypatch.setattr(_ocr_pdf, "_group_raw_chars_to_words", spy_group)

    decision, words = _ocr_pdf.inspect_page_for_text(str(pdf), 1)
    assert decision.needs_ocr is False
    assert [w["text"] for w in words] == ["Harbor", "Pumps", "invoice", "total", "420"]
    cached_kinds = {key[6] for key in BYTE_FACTS._entries if isinstance(key, tuple) and len(key) >= 7}
    assert "chars" not in cached_kinds
    assert "char_layout" not in cached_kinds

    prep = _ocr_pdf.inspect_page_for_ocr(str(pdf), 1, dpi=72)
    assert prep.embedded_words == words
    assert lock_free_observations == [True, True]


def test_region_embedded_words_cold_warm_matches_public_chars_geometry(tmp_path: Path) -> None:
    from laceleaf.media.byte_facts import BYTE_FACTS, blob_fact
    from laceleaf.units import Box
    from laceleaf.units.pdf_geometry import pdf_page_chars
    from laceleaf.units.region_geometry import CHAR_CONTAINMENT_EPS
    from laceleaf_tools.pdfs import _pdf as _ocr_pdf

    pdf = make_pdf(tmp_path / "region_edge.pdf", ["visitor ledger 12345"])
    path = str(pdf)

    BYTE_FACTS.clear()
    canonical_chars = pdf_page_chars(path, 1)
    visitor_chars = canonical_chars[:7]
    assert "".join(c.char for c in visitor_chars) == "visitor"
    # Place the region left edge right at the first char's exact containment boundary so any
    # 1-dev-pixel geometry drift between cold and warm caches would clip the leading 'v'.
    vx0 = min(c.box.x0 for c in visitor_chars)
    vy0 = min(c.box.y0 for c in visitor_chars)
    vx1 = max(c.box.x1 for c in visitor_chars)
    vy1 = max(c.box.y1 for c in visitor_chars)
    tight_box = Box(
        vx0 + CHAR_CONTAINMENT_EPS * 0.5,
        max(0.0, vy0 - 0.002),
        min(1.0, vx1 + 0.002),
        min(1.0, vy1 + 0.002),
        page=1,
    )

    # Case 1: Page.chars() seeds "chars" first; cold "char_layout" vs warm "char_layout" must agree.
    BYTE_FACTS.clear()
    seeded_chars = blob_fact(path, 1, "chars", lambda: pdf_page_chars(path, 1))
    seeded_first = _ocr_pdf.extract_region_embedded_words(path, 1, tight_box)
    seeded_second = _ocr_pdf.extract_region_embedded_words(path, 1, tight_box)
    assert [w["text"] for w in seeded_first] == ["visitor"]
    assert seeded_first == seeded_second

    # Case 2: Cold cache -> warm cache must agree with each other and with canonical Page.chars().
    BYTE_FACTS.clear()
    cold_first = _ocr_pdf.extract_region_embedded_words(path, 1, tight_box)
    cold_second = _ocr_pdf.extract_region_embedded_words(path, 1, tight_box)
    cached_chars = blob_fact(path, 1, "chars", lambda: ())
    assert cold_first == cold_second == seeded_first
    assert cached_chars == seeded_chars


def test_read_pages_ocrs_an_image_only_pdf_with_rapidocr_once(tmp_path: Path) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    from PIL import Image, ImageDraw, ImageFont

    src = tmp_path / "drop"
    src.mkdir()
    img = Image.new("RGB", (1600, 500), "white")
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    font = ImageFont.truetype(str(font_path), 48) if font_path.is_file() else ImageFont.load_default(size=48)
    ImageDraw.Draw(img).text((80, 200), "Harbor lease terms", fill="black", font=font)
    img.save(src / "scan.pdf", "PDF", resolution=150.0)
    make_pdf(src / "memo.pdf", ["Harbor Pumps invoice total 420"])

    with laceleaf.open(tmp_path / "b", create=True) as b:
        _add(b, src)
        first: list[laceleaf.RunProgress] = []
        pages = laceleaf_tools.read_pages(b, ocr="rapidocr", on_progress=first.append)

        assert [(p.total, p.processed) for p in first if p.layer == "page_text_ocr" and p.committed] == [(1, 1)]
        by_file = {r["file"]: r for r in pages.rows()}
        assert by_file["scan.pdf"]["method"] == "ocr:rapidocr"
        assert "lease" in by_file["scan.pdf"]["text"].lower()
        assert _coverage(b) == {"pages": 2, "embedded": 1, "ocr_done": 1, "pending": 0}

        progress: list[laceleaf.RunProgress] = []
        laceleaf_tools.read_pages(b, ocr="rapidocr", on_progress=progress.append)
        assert [(p.total, p.processed) for p in progress if p.layer == "page_text_ocr" and p.committed] == [(0, 0)]
        assert b.sql("SELECT count(*) FROM page_text_ocr").fetchone() == (1,)


def test_read_pages_without_ocr_leaves_scanned_pages_pending(b: laceleaf.Bucket, src: Path) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=None)
    laceleaf_tools.read_pages(b, ocr=None)

    assert b.sql("SELECT count(*) FROM page_text_ocr").fetchone() == (0,)
    assert [(r["file"], r["page"]) for r in b["page_text_pending"].rows()] == [("scan.pdf", 1)]


AUTO_ENGINE = "test_auto_ocr"
# What the fake engine reads on a page (by gray level, see conftest.scan_page_number) with each lang.
_AUTO_READS = {
    1: {"cyrillic": "Закон о труде статья", None: "3akoh o tpyde"},
    2: {"cyrillic": "Глава вторая", None: "Fjiaba"},
    5: {"ar": "قانون العمل الأردني", "cyrillic": "Тест", None: "gaiwu"},
}


def _gray_pdf(path: Path, levels: list[int]) -> Path:
    from conftest import pdf_bytes

    path.write_bytes(pdf_bytes([b"%.2f g 0 0 10000 10000 re f" % (1 - 0.02 * n) for n in levels]))
    return path


@pytest.fixture
def auto_calls():  # type: ignore[no-untyped-def]
    from conftest import scan_page_number

    calls: list[tuple[int, str | None]] = []

    def engine(image: Any, lang: str | None = None) -> list[dict[str, Any]]:
        n = scan_page_number(image)
        calls.append((n, lang))
        text = _AUTO_READS.get(n, {}).get(lang, "")
        return [{"text": text, "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}] if text else []

    laceleaf_tools.register_ocr_engine(AUTO_ENGINE, engine, version="1")
    try:
        yield calls
    finally:
        laceleaf_tools.unregister_ocr_engine(AUTO_ENGINE)


def test_auto_engine_picks_the_model_per_file_by_own_script_letters(
    b: laceleaf.Bucket, tmp_path: Path, auto_calls: list[tuple[int, str | None]], caplog: pytest.LogCaptureFixture
) -> None:
    src = tmp_path / "drop"
    src.mkdir()
    _gray_pdf(src / "ru.pdf", [1, 2])
    _gray_pdf(src / "jo.pdf", [5])
    _gray_pdf(src / "blank.pdf", [9])
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=None)

    with caplog.at_level("INFO", logger="laceleaf"):
        laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto")

    methods = {(r["file"], r["page"]): r["method"] for r in b["page_text_ocr"].project("file, page, method").rows()}
    assert methods == {
        ("ru.pdf", 1): f"ocr:{AUTO_ENGINE}:cyrillic",
        ("ru.pdf", 2): f"ocr:{AUTO_ENGINE}:cyrillic",
        ("jo.pdf", 1): f"ocr:{AUTO_ENGINE}:ar",
        ("blank.pdf", 1): f"ocr:{AUTO_ENGINE}",  # no letters with any model: the default
    }
    texts = {(r["file"], r["page"]): r["text"] for r in b["page_text"].rows()}
    assert texts[("ru.pdf", 2)] == "Глава вторая"
    # one sample page per file: page 1 of ru.pdf is probed, page 2 is only read
    assert {lang for n, lang in auto_calls if n == 2} == {"cyrillic"}
    assert f"ocr: ru.pdf -> {AUTO_ENGINE}:cyrillic (17 vs 10 letters)" in caplog.text
    assert f"ocr: jo.pdf -> {AUTO_ENGINE}:ar (17 vs 5 letters)" in caplog.text
    assert f"ocr: blank.pdf -> {AUTO_ENGINE} (no letters from any model)" in caplog.text

    # reuse: pages with OCR rows are neither probed nor read again
    auto_calls.clear()
    laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto")
    assert auto_calls == []
    # pages= picks what to probe; reuse=False reads those pages again
    laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto", pages=b["files"].filter("file = 'jo.pdf'"), reuse=False)
    assert {n for n, _ in auto_calls} == {5}


def test_auto_engine_needs_an_engine_that_takes_lang(b: laceleaf.Bucket, src: Path, ocr_calls: list[tuple[int, int]]) -> None:
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=None)
    with pytest.raises(laceleaf.LaceleafError, match="takes lang="):
        laceleaf_tools.ocr(b, "files", engine=f"{ENGINE}:auto")


def _rapidocr_has(*langs: str) -> bool:
    try:
        from laceleaf_tools.pdfs.read_pages import _auto_langs

        return set(langs) <= set(_auto_langs("rapidocr"))
    except Exception:
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _rapidocr_has("cyrillic"), reason="RapidOCR default and cyrillic models are not installed")
def test_rapidocr_auto_reads_a_cyrillic_scan_with_the_cyrillic_model(b: laceleaf.Bucket, tmp_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if not font_path.is_file():
        pytest.skip("DejaVuSans font not found")
    img = Image.new("RGB", (1240, 400), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(font_path), 40)
    for i, line in enumerate(["Министерство науки и высшего", "образования Российской Федерации"]):
        draw.text((60, 60 + 80 * i), line, fill="black", font=font)
    src = tmp_path / "drop"
    src.mkdir()
    img.save(src / "ru_scan.pdf", "PDF", resolution=150)
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=None)
    laceleaf_tools.ocr(b, "files", engine="rapidocr:auto")
    (row,) = b["page_text"].rows()
    assert row["method"] == "ocr:rapidocr:cyrillic"
    assert "Министерство" in row["text"]


def _text_layer_pdf(path: Path, text: str) -> Path:
    """A one-page PDF whose text layer is `text`, in DejaVu Sans (Greek and other non-Latin-1 letters)."""
    import ctypes

    import pypdfium2 as pdfium
    from pypdfium2 import raw

    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if not font_path.is_file():
        pytest.skip("DejaVuSans font not found")
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    data = font_path.read_bytes()
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    font = raw.FPDFText_LoadFont(pdf, buf, len(data), raw.FPDF_FONT_TRUETYPE, True)
    obj = raw.FPDFPageObj_CreateTextObj(pdf, font, 12.0)
    wide = ctypes.create_string_buffer((text + "\0").encode("utf-16-le"))
    raw.FPDFText_SetText(obj, ctypes.cast(wide, ctypes.POINTER(raw.FPDF_WCHAR)))
    raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 72, 720)
    raw.FPDFPage_InsertObject(page, obj)
    raw.FPDFPage_GenerateContent(page)
    pdf.save(str(path))
    return path


def test_auto_engine_keeps_a_text_layer_no_model_reads(
    b: laceleaf.Bucket, tmp_path: Path, auto_calls: list[tuple[int, str | None]], caplog: pytest.LogCaptureFixture
) -> None:
    src = tmp_path / "drop"
    src.mkdir()
    hebrew = "החוק בדבר חופש המידע נכנס לתוקף היום בכל משרדי הממשלה"
    _text_layer_pdf(src / "he.pdf", hebrew)
    _gray_pdf(src / "ru.pdf", [1])
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=None)

    with caplog.at_level("INFO", logger="laceleaf"):
        laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto", pages=b["files"])

    assert "ocr: he.pdf -> kept its text layer (Hebrew; no installed OCR model reads it)" in caplog.text
    assert {n for n, _ in auto_calls} == {1}  # he.pdf was neither probed nor read
    rows = {r["file"]: r for r in b["page_text"].rows()}
    assert rows["he.pdf"]["method"] == "embedded"
    assert rows["ru.pdf"]["method"] == f"ocr:{AUTO_ENGINE}:cyrillic"
    # a script with a model in the candidates (Greek: el) is probed, not kept
    from laceleaf_tools.pdfs.read_pages import _auto_langs, _unread_script

    assert _unread_script("Ο νόμος για την πρόσβαση στην πληροφορία", _auto_langs(AUTO_ENGINE)) is None


def test_auto_takes_the_model_from_the_stored_texts_script_without_probing(
    b: laceleaf.Bucket, tmp_path: Path, auto_calls: list[tuple[int, str | None]], caplog: pytest.LogCaptureFixture
) -> None:
    src = tmp_path / "drop"
    src.mkdir()
    _text_layer_pdf(src / "ru.pdf", "Федеральный закон о труде вступает в силу с первого января следующего года")
    _text_layer_pdf(src / "en.pdf", "The council approved the water main replacement contract on Tuesday night")
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=None)

    with caplog.at_level("INFO", logger="laceleaf"):
        laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto", pages=b["files"].filter("file = 'ru.pdf'"))
    assert f"ocr: ru.pdf -> {AUTO_ENGINE}:cyrillic (its stored text is mostly Cyrillic)" in caplog.text
    assert {lang for _n, lang in auto_calls} == {"cyrillic"}  # read once with the chosen model; no other model tried

    # Latin stored text says nothing (a broken layer often shows another script as Latin): the file is probed
    auto_calls.clear()
    laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto", pages=b["files"].filter("file = 'en.pdf'"))
    assert {lang for _n, lang in auto_calls} >= {None, "ar", "cyrillic"}


def test_auto_rereads_pages_read_pages_ocred_with_the_default_model(
    b: laceleaf.Bucket, tmp_path: Path, auto_calls: list[tuple[int, str | None]]
) -> None:
    """The documented sequence: read_pages OCRs a scan with the default model, then auto re-reads it in its language."""
    src = tmp_path / "drop"
    src.mkdir()
    _gray_pdf(src / "ru.pdf", [1, 2])
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=AUTO_ENGINE)
    assert {r["method"] for r in b["page_text"].rows()} == {f"ocr:{AUTO_ENGINE}"}

    laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto", pages=b["files"])
    rows = {r["page"]: r for r in b["page_text"].rows()}
    assert {p: (r["method"], r["text"]) for p, r in rows.items()} == {
        1: (f"ocr:{AUTO_ENGINE}:cyrillic", "Закон о труде статья"),
        2: (f"ocr:{AUTO_ENGINE}:cyrillic", "Глава вторая"),
    }
    assert [r["choice"] for r in b["page_text_auto"].rows()] == [f"{AUTO_ENGINE}:cyrillic"]

    # a rerun with nothing changed: no probes and no OCR
    auto_calls.clear()
    laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto", pages=b["files"])
    assert auto_calls == []


def test_auto_gives_two_files_with_the_same_content_one_choice(
    b: laceleaf.Bucket, tmp_path: Path, auto_calls: list[tuple[int, str | None]]
) -> None:
    src = tmp_path / "drop"
    src.mkdir()
    _gray_pdf(src / "ru.pdf", [1])
    (src / "copy.pdf").write_bytes((src / "ru.pdf").read_bytes())
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=None)

    laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto")
    assert {r["file"]: r["method"] for r in b["page_text"].rows()} == {
        "ru.pdf": f"ocr:{AUTO_ENGINE}:cyrillic", "copy.pdf": f"ocr:{AUTO_ENGINE}:cyrillic",
    }
    assert len(b["page_text_auto"].rows()) == 1
    assert len([c for c in auto_calls if c[1] is None]) == 1  # one probe for the shared content


def test_auto_with_no_usable_model_raises_the_loaders_error(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model the loader refuses is skipped as a candidate; with none left, the OCR call's own error surfaces."""
    refused = laceleaf.LaceleafError("offline", "RapidOCR models are not cached locally; run `laceleaf models prefetch`")

    def engine(image: Any, lang: str | None = None) -> list[dict[str, Any]]:
        raise refused

    laceleaf_tools.register_ocr_engine("test_refusing_ocr", engine, version="1")
    try:
        src = tmp_path / "drop"
        src.mkdir()
        _gray_pdf(src / "ru.pdf", [1])
        _add(b, src)
        laceleaf_tools.read_pages(b, ocr=None)
        laceleaf_tools.ocr(b, "files", engine="test_refusing_ocr:auto")  # must not raise IndexError
        assert b["page_text_ocr"].rows() == []
        assert "prefetch" in b.errors().rows()[0]["message"]
    finally:
        laceleaf_tools.unregister_ocr_engine("test_refusing_ocr")


def test_rapidocr_discovery_offline_matches_the_loader(tmp_path: Path) -> None:
    """Offline with an empty models directory: discovery lists nothing (the loader would refuse every model)."""
    import importlib

    from laceleaf import offline as offline_mod

    pytest.importorskip("rapidocr")
    rp = importlib.import_module("laceleaf_tools.pdfs.read_pages")
    models = tmp_path / "models"
    (models / "rapidocr").mkdir(parents=True)
    with offline_mod.offline_scope(True, models_dir=models):
        assert rp._auto_langs("rapidocr") == {}


def test_auto_runs_under_the_buckets_offline_and_models_dir(
    tmp_path: Path, auto_calls: list[tuple[int, str | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    from laceleaf import offline as offline_mod

    rp = importlib.import_module("laceleaf_tools.pdfs.read_pages")
    seen: list[tuple[bool, Any]] = []
    real = rp._auto_langs

    def spy(name: str) -> Any:
        seen.append((offline_mod.is_offline(), offline_mod.model_dir("rapidocr")))
        return real(name)

    monkeypatch.setattr(rp, "_auto_langs", spy)
    models = tmp_path / "models"
    (models / "rapidocr").mkdir(parents=True)
    src = tmp_path / "drop"
    src.mkdir()
    _gray_pdf(src / "ru.pdf", [1])
    with laceleaf.open(tmp_path / "bucket", create=True, offline=True, models_dir=models) as b:
        _add(b, src)
        laceleaf_tools.read_pages(b, ocr=None)
        laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto")
    assert seen == [(True, (models / "rapidocr").resolve())]


def test_installed_rapidocr_models_follow_the_loaders_models_dir(tmp_path: Path) -> None:
    rapidocr = pytest.importorskip("rapidocr")
    from laceleaf import offline as offline_mod
    _ocr = importlib.import_module("laceleaf_tools.pdfs.ocr")
    from laceleaf_tools.pdfs.read_pages import _auto_langs

    package = _ocr._rapidocr_package_models_dir(rapidocr)
    specs = _ocr._default_rapidocr_specs(rapidocr)
    ar = _ocr._rapidocr_rec_spec_for_lang(rapidocr, "arabic")
    names = [Path(str(specs[role]["model_dir"])).name for role in ("Det", "Cls", "Rec")]
    ar_dict = ar.get("default_dict_url") or ar.get("dict_url")
    names += [Path(str(ar["model_dir"])).name, *([Path(str(ar_dict)).name] if ar_dict else [])]
    if package is None or not all((package / n).is_file() for n in names):
        pytest.skip("RapidOCR default and Arabic model files are not in the package directory")
    root = tmp_path / "models"
    (root / "rapidocr").mkdir(parents=True)
    for n in names:
        (root / "rapidocr" / n).symlink_to(package / n)
    with offline_mod.offline_scope(True, models_dir=root):
        assert _ocr.installed_rapidocr_model("ar") == names[3]
        assert _ocr.installed_rapidocr_model("cyrillic") is None  # not in the models directory: the loader refuses it
        assert set(_auto_langs("rapidocr")) == {None, "ar"}


def test_auto_with_many_files_logs_a_summary_not_a_line_per_file(
    b: laceleaf.Bucket, tmp_path: Path, auto_calls: list[tuple[int, str | None]], caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    rp = importlib.import_module("laceleaf_tools.pdfs.read_pages")

    monkeypatch.setattr(rp, "_AUTO_PER_FILE_LINES", 2)
    src = tmp_path / "drop"
    src.mkdir()
    for i in range(3):
        _text_layer_pdf(src / f"ru{i}.pdf", f"Федеральный закон о труде вступает в силу с первого января, часть {i}")
    _add(b, src)
    laceleaf_tools.read_pages(b, ocr=None)

    with caplog.at_level("INFO", logger="laceleaf"):
        laceleaf_tools.ocr(b, "files", engine=f"{AUTO_ENGINE}:auto", pages=b["files"])
    assert "ocr: ru0.pdf ->" not in caplog.text  # per-file lines are debug past the threshold
    assert f"ocr: models chosen: {AUTO_ENGINE}:cyrillic for 3 files" in caplog.text
    assert "choosing a model for 3 of them" in caplog.text
