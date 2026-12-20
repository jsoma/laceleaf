"""Tests for Perf #12 (`ocr_pages` single-open PDFium reuse) and Perf #7 (`extract` grounding + Jinja2/schema caching)."""
from __future__ import annotations

import gc
import importlib
import json
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pypdfium2 as pdfium
import pytest
from conftest import found_fields, make_pdf, pdf_bytes, scan_page_number, scan_pdf
from PIL import Image
from pydantic import BaseModel
from test_ocr_images import _make_digital_pdf_with_rasters

import laceleaf
import laceleaf_tools
from laceleaf.media.blobs import pdf_page_ocr_gate, pdf_page_size
from laceleaf.media.byte_facts import BYTE_FACTS
from laceleaf.pdfs import ops as pdf_ops
from laceleaf_tools.pdfs._pdf import inspect_page_for_ocr

ocr_pdf_mod = importlib.import_module("laceleaf_tools.pdfs._pdf")
ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")
from laceleaf_tools.extraction._evidence import Shape  # noqa: E402

extract_mod = importlib.import_module("laceleaf_tools.extraction.extract")
evidence_mod = importlib.import_module("laceleaf_tools.extraction._evidence")


class _LedgerRow(BaseModel):
    vendor: str
    date: str
    category: str
    amount: float


class _NoteRow(BaseModel):
    title: str
    summary: str


def _count_pdf_opens(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    opened: list[str] = []
    real_cls = pdfium.PdfDocument

    class CountingPdfDocument(real_cls):
        def __init__(self, input_data: Any, *args: Any, **kwargs: Any) -> None:
            opened.append(str(input_data))
            super().__init__(input_data, *args, **kwargs)

    pdf_ops.close_pdf_docs()
    monkeypatch.setattr(pdfium, "PdfDocument", CountingPdfDocument)
    return opened


def _stub_rapidocr(monkeypatch: pytest.MonkeyPatch, fn: Callable[[Any], Any]) -> None:
    monkeypatch.setattr(ocr_mod, "_get_rapidocr", lambda *_args, **_kwargs: (lambda img, **_kw: fn(img)))


def test_ocr_pages_text_only_opens_pdf_once_per_page_and_skips_image_regions(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = [f"Page {i}: Municipal contract record with clean embedded text." for i in range(1, 7)]
    pdf = make_pdf(tmp_path / "six_pages.pdf", pages)
    b.add_files("docs", [pdf])

    region_calls: list[int] = []
    real_regions = ocr_pdf_mod._image_regions

    def spy_regions(*args: Any, **kwargs: Any) -> list[tuple[float, float, float, float]]:
        region_calls.append(1)
        return real_regions(*args, **kwargs)

    monkeypatch.setattr(ocr_pdf_mod, "_image_regions", spy_regions)

    opens = _count_pdf_opens(monkeypatch)
    b.pages("docs").run(laceleaf_tools.ocr_pages(images=False), into="ocr_off", strict=True)
    assert len(opens) == 1, f"expected 1 PdfDocument open for the file, got {len(opens)}"
    assert region_calls == []

    opens.clear()
    b.pages("docs").run(laceleaf_tools.ocr_pages(images=True), into="ocr_on", strict=True)
    assert opens == [], "the second run reuses the open document"
    assert region_calls == [], "image_coverage == 0.0 must skip image region scan"

    rows_off = b.sql("SELECT page, text, method, lines, cite FROM ocr_off ORDER BY page").fetchall()
    rows_on = b.sql("SELECT page, text, method, lines, cite FROM ocr_on ORDER BY page").fetchall()
    assert rows_off == rows_on
    assert len(rows_off) == 6
    for idx, (page_num, text, method, lines, cite_ref) in enumerate(rows_off, 1):
        assert page_num == idx
        assert method == "embedded"
        assert lines == []
        assert f"Page {idx}:" in text
        ev = b.read(cite_ref)
        assert ev.page == idx
        assert ev.quote == text


def test_ocr_pages_text_and_image_opens_pdf_once_per_page_with_exact_parity(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_rapidocr(image: Any) -> Any:
        w, h = image.size
        return SimpleNamespace(
            boxes=[[(w * 0.1, h * 0.3), (w * 0.9, h * 0.3), (w * 0.9, h * 0.6), (w * 0.1, h * 0.6)]],
            txts=["Embedded Total $12,345"],
        )

    _stub_rapidocr(monkeypatch, fake_rapidocr)

    table_img = Image.new("RGB", (400, 200), color=(240, 240, 240))
    tiny_logo = Image.new("RGB", (48, 48), color=(30, 60, 120))
    pdf_with_table = _make_digital_pdf_with_rasters(
        tmp_path / "with_table.pdf",
        text_lines=[
            "City of Glendale Pricing Schedule",
            "Pursuant to our recent conversation, please review the embedded pricing table.",
        ],
        rasters=[(table_img, (80, 200, 452, 220))],
    )
    pdf_with_logo = _make_digital_pdf_with_rasters(
        tmp_path / "with_logo.pdf",
        text_lines=[
            "City of Glendale Cover Memo",
            "Standard municipal procurement notice with a small header logo only.",
        ],
        rasters=[(tiny_logo, (54, 740, 24, 24))],
    )
    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(pdf_bytes([b""]))

    b.add_files("docs", [pdf_with_table, pdf_with_logo, scanned_pdf], root=tmp_path)

    opens = _count_pdf_opens(monkeypatch)
    b.pages("docs").run(laceleaf_tools.ocr_pages(images=True), into="ocr_img", strict=True)
    # 3 distinct files (text+table, text+tiny logo, scanned): exactly 1 PdfDocument open each.
    assert len(opens) == 3, f"expected 3 PdfDocument opens (1/file), got {len(opens)}: {opens}"

    by_file = {
        file: (text, method, lines, cite_ref)
        for file, text, method, lines, cite_ref in b.sql("SELECT file, text, method, lines, cite FROM ocr_img").fetchall()
    }
    tbl_text, tbl_method, tbl_lines, tbl_cite = by_file["with_table.pdf"]
    assert tbl_method == "embedded+ocr:rapidocr"
    assert "City of Glendale Pricing Schedule" in tbl_text
    assert "Embedded Total $12,345" in tbl_text
    assert "\n".join(ln["text"] for ln in tbl_lines) == tbl_text
    assert b.read(tbl_cite).page == 1

    logo_text, logo_method, logo_lines, _ = by_file["with_logo.pdf"]
    assert logo_method == "embedded"
    assert logo_lines == []
    assert "Cover Memo" in logo_text

    scan_text, scan_method, scan_lines, scan_cite = by_file["scanned.pdf"]
    assert scan_method == "ocr:rapidocr"
    assert scan_text == "Embedded Total $12,345"
    assert len(scan_lines) == 1
    scan_ev = b.read(scan_cite)
    assert isinstance(scan_ev.location, laceleaf.Box)
    expected_w, expected_h = pdf_page_size(str(scanned_pdf), 1)
    assert (scan_ev.location.width, scan_ev.location.height) == (expected_w, expected_h)

    # force=True reuses the open documents, except the one whose images-only render stripped its text in memory
    opens.clear()
    b.pages("docs").run(laceleaf_tools.ocr_pages(force=True), into="ocr_forced", strict=True)
    assert len(opens) == 1, f"expected 1 reopen for force=True, got {opens}"

    # Direct single-open helper matches the standalone public gate and finds the one table image
    opens.clear()
    prep = inspect_page_for_ocr(str(pdf_with_table), 1, dpi=72, include_regions=True)
    assert len(opens) == 1  # the source path, not the bucket blob
    assert prep.decision == pdf_page_ocr_gate(str(pdf_with_table), 1)
    assert len(prep.regions) == 1
    assert prep.image is not None


def _fake_ocr_10_lines(image: Image.Image) -> list[dict[str, Any]]:
    page = scan_page_number(image)
    lines = []
    for idx in range(10):
        y0 = round(0.06 + idx * 0.08, 5)
        y1 = round(y0 + 0.05, 5)
        lines.append({
            "text": f"Vendor{page:02d}_{idx:02d} 2026-02-{idx + 1:02d} Cat{page:02d}_{idx:02d} ${200 + idx}.00",
            "x0": 0.08,
            "y0": y0,
            "x1": 0.92,
            "y1": y1,
        })
    return lines


def _extract_vendor_lines(_sys: str, user: str, *, include_page: bool = False) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    cur_page = 1
    for raw in user.splitlines():
        if raw.startswith("--- PAGE "):
            cur_page = int(raw.split()[2])
            continue
        if not raw.startswith("Vendor"):
            continue
        v, dt, cat, amt = raw.split()
        extra = {"page": cur_page} if include_page else {}
        items.append(found_fields({
            "vendor": {"value": v, "quote": v, **extra},
            "date": {"value": dt, "quote": f"{v} {dt}", **extra},
            "category": {"value": cat, "quote": cat, **extra},
            "amount": {"value": float(amt.lstrip("$")), "quote": f"{cat} {amt}", **extra},
        }))
    return {"items": items}


def test_extract_multi_ocr_pages_reuses_pdf_and_prepared_lines_with_exact_parity(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scan = scan_pdf(tmp_path / "ledger_5p.pdf", 5)
    b.add_files("scans", [scan])

    laceleaf_tools.register_ocr_engine("test_perf_ocr10", _fake_ocr_10_lines, version="1")
    laceleaf_tools.register_extractor("test_perf_multi10", _extract_vendor_lines, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="test_perf_ocr10"), into="ocr_p", strict=True)

        prepare_calls: list[int] = []
        real_prepare = evidence_mod.prepare_ocr_lines

        def spy_prepare(lines: Any, page_num: int) -> Any:
            prepare_calls.append(page_num)
            return real_prepare(lines, page_num)

        monkeypatch.setattr(evidence_mod, "prepare_ocr_lines", spy_prepare)
        # Clear cached page sizes seeded by ocr_pages so this exercises cold-cache single-open reuse.
        BYTE_FACTS.clear()
        opens = _count_pdf_opens(monkeypatch)

        b.pages("scans").run(
            laceleaf_tools.extract(
                schema=_LedgerRow,
                multi=True,
                key="vendor",
                source=b["ocr_p"],
                engine="test_perf_multi10",
            ),
            into="items_page",
            strict=True,
        )

        # 5 pages x 10 items x 4 fields = 200 OCR bbox citations -> 1 open for the file.
        assert len(opens) == 1, f"expected 1 PdfDocument open, got {len(opens)}"
        assert sorted(prepare_calls) == [1, 2, 3, 4, 5], f"expected 1 OCR line prep per page, got {prepare_calls}"

        rows = b.sql("SELECT page, vendor, date, category, amount FROM items_page ORDER BY page, vendor").fetchall()
        assert len(rows) == 50
        cites = b["items_page"].citations()
        assert len(cites) == 200
        expected_w, expected_h = pdf_page_size(str(scan), 1)
        for ev in cites:
            assert ev.meta == {"model_page": None, "grounding": "ocr_match"}
            assert isinstance(ev.location, laceleaf.Box)
            assert (ev.location.width, ev.location.height) == (expected_w, expected_h)
            assert ev.bbox is not None and ev.bbox[0] == pytest.approx(0.08) and ev.bbox[2] == pytest.approx(0.92)

        first_cites = {c.label: c for c in b["items_page"].filter("vendor = 'Vendor01_00'").citations()}
        assert set(first_cites) == {"vendor", "date", "category", "amount"}
        assert first_cites["vendor"].bbox == (0.08, 0.06, 0.92, 0.11)
        assert first_cites["vendor"].quote == "Vendor01_00"
        assert first_cites["date"].quote == "Vendor01_00 2026-02-01"
    finally:
        laceleaf_tools.unregister_ocr_engine("test_perf_ocr10")
        laceleaf_tools.unregister_extractor("test_perf_multi10")


def test_extract_multi_ocr_whole_file_opens_pdf_once(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scan = scan_pdf(tmp_path / "ledger_file_5p.pdf", 5)
    b.add_files("scans", [scan])

    def file_multi_extractor(sys_p: str, user: str) -> dict[str, Any]:
        return _extract_vendor_lines(sys_p, user, include_page=True)

    laceleaf_tools.register_ocr_engine("test_perf_ocr10_file", _fake_ocr_10_lines, version="1")
    laceleaf_tools.register_extractor("test_perf_file_multi", file_multi_extractor, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="test_perf_ocr10_file"), into="ocr_p", strict=True)

        prepare_calls: list[int] = []
        real_prepare = evidence_mod.prepare_ocr_lines

        def spy_prepare(lines: Any, page_num: int) -> Any:
            prepare_calls.append(page_num)
            return real_prepare(lines, page_num)

        monkeypatch.setattr(evidence_mod, "prepare_ocr_lines", spy_prepare)
        # Clear cached page sizes seeded by ocr_pages so this exercises cold-cache single-open reuse.
        BYTE_FACTS.clear()
        opens = _count_pdf_opens(monkeypatch)

        b["scans"].run(
            laceleaf_tools.extract(
                schema=_LedgerRow,
                multi=True,
                key="vendor",
                source=b["ocr_p"],
                engine="test_perf_file_multi",
            ),
            into="items_file",
            strict=True,
        )
        assert len(opens) == 1, f"expected 1 PdfDocument open for whole-File extraction, got {len(opens)}"
        assert sorted(prepare_calls) == [1, 2, 3, 4, 5]
        file_cites = b["items_file"].citations()
        assert len(file_cites) == 200
        assert {c.page for c in file_cites} == {1, 2, 3, 4, 5}
    finally:
        laceleaf_tools.unregister_ocr_engine("test_perf_ocr10_file")
        laceleaf_tools.unregister_extractor("test_perf_file_multi")


def test_extract_multi_ocr_pages_warm_byte_facts_skips_pdf_open(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `ocr_pages` already seeded `BYTE_FACTS` page sizes in-process, `extract` needs 0 PDF opens."""
    scan = scan_pdf(tmp_path / "ledger_warm_5p.pdf", 5)
    b.add_files("scans", [scan])

    laceleaf_tools.register_ocr_engine("test_perf_ocr10_warm", _fake_ocr_10_lines, version="1")
    laceleaf_tools.register_extractor("test_perf_multi10_warm", _extract_vendor_lines, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="test_perf_ocr10_warm"), into="ocr_p", strict=True)
        opens = _count_pdf_opens(monkeypatch)
        b.pages("scans").run(
            laceleaf_tools.extract(
                schema=_LedgerRow,
                multi=True,
                key="vendor",
                source=b["ocr_p"],
                engine="test_perf_multi10_warm",
            ),
            into="items_warm",
            strict=True,
        )
        assert len(opens) == 0, f"expected 0 PdfDocument opens with warm BYTE_FACTS, got {len(opens)}"
        assert len(b["items_warm"].citations()) == 200
    finally:
        laceleaf_tools.unregister_ocr_engine("test_perf_ocr10_warm")
        laceleaf_tools.unregister_extractor("test_perf_multi10_warm")


def test_extract_images_model_bbox_reuses_page_size_across_items(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = make_pdf(tmp_path / "vision.pdf", ["Header text only."])
    b.add_files("docs", [pdf])

    def vision_multi(_sys: str, _user: Any, *, input_mode: str) -> dict[str, Any]:
        assert input_mode == "images"
        return {
            "items": [
                found_fields({
                    "vendor": {"value": f"V{i}", "quote": f"Handwritten V{i}", "bbox": {"x0": 0.1, "y0": 0.1 + i * 0.1, "x1": 0.3, "y1": 0.15 + i * 0.1}},
                    "date": {"value": f"2026-03-0{i + 1}", "quote": f"Handwritten D{i}", "bbox": {"x0": 0.35, "y0": 0.1 + i * 0.1, "x1": 0.55, "y1": 0.15 + i * 0.1}},
                    "category": {"value": f"C{i}", "quote": f"Handwritten C{i}", "bbox": {"x0": 0.6, "y0": 0.1 + i * 0.1, "x1": 0.75, "y1": 0.15 + i * 0.1}},
                    "amount": {"value": 10.0 + i, "quote": f"Handwritten A{i}", "bbox": {"x0": 0.8, "y0": 0.1 + i * 0.1, "x1": 0.95, "y1": 0.15 + i * 0.1}},
                })
                for i in range(5)
            ]
        }

    laceleaf_tools.register_extractor("test_perf_vision_multi", vision_multi, version="1")
    try:
        opens = _count_pdf_opens(monkeypatch)
        b.pages("docs").run(
            laceleaf_tools.extract(
                schema=_LedgerRow,
                multi=True,
                key="vendor",
                input_mode="images",
                dpi=72,
                engine="test_perf_vision_multi",
            ),
            into="vis_items",
            strict=True,
        )
        # render, grounding text+size and 20 model_bbox cites share 1 open.
        assert len(opens) == 1, f"expected 1 PdfDocument open, got {len(opens)}"
        cites = b["vis_items"].citations()
        assert len(cites) == 20
        assert all(c.meta == {"model_page": None, "grounding": "model_bbox"} for c in cites)
    finally:
        laceleaf_tools.unregister_extractor("test_perf_vision_multi")


def test_extract_caches_jinja_template_with_response_format_isolation_and_parity(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b.add_table(
        "notes",
        [{"id": i, "tag": f"t{i % 3}", "body": f"Item {i}: alpha beta"} for i in range(25)],
        key="id",
    )

    evidence_mod._compile_jinja_template.cache_clear()
    compile_calls: list[str] = []
    real_from_string = evidence_mod._JINJA_ENV.from_string

    def spy_from_string(source: str, *args: Any, **kwargs: Any) -> Any:
        compile_calls.append(source)
        return real_from_string(source, *args, **kwargs)

    monkeypatch.setattr(evidence_mod._JINJA_ENV, "from_string", spy_from_string)

    class IsolatedSchema(BaseModel):
        title: str
        summary: str

    rendered_seen: list[str] = []
    rf_seen: list[dict[str, Any]] = []

    def spy_backend(
        _sys: str,
        user: str,
        *,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rendered_seen.append(user)
        assert response_format is not None
        assert "mutated_by_caller" not in response_format
        assert response_format["json_schema"]["name"] == "IsolatedSchema"
        rf_seen.append(response_format)
        # Mutate returned response_format in place to verify per-row dicts are isolated.
        response_format["mutated_by_caller"] = True
        response_format["json_schema"]["name"] = "CORRUPTED"
        return found_fields({
            "title": {"value": "ok", "quote": None},
            "summary": {"value": user.splitlines()[0], "quote": None},
        })

    tpl_a = laceleaf_tools.Template("Doc {{ id }} [{{ tag }}]: {{ body }}")
    tpl_b = laceleaf_tools.Template("Alt {{ id }} -> {% for w in body.split() %}<{{ w }}>{% endfor %}")

    laceleaf_tools.register_extractor("test_perf_tpl_cache", spy_backend, version="1")
    try:
        b["notes"].run(
            laceleaf_tools.extract(schema=IsolatedSchema, source=tpl_a, engine="test_perf_tpl_cache"),
            into="out_a",
            strict=True,
        )
        assert len(compile_calls) == 1, f"expected 1 Jinja compile across 25 rows, got {len(compile_calls)}"
        # Every row renders once; the run does not promise to call the extractor in key order.
        assert len(rendered_seen) == 25
        assert set(rendered_seen) == {f"Doc {i} [t{i % 3}]: Item {i}: alpha beta" for i in range(25)}

        # Second distinct template compiles once more.
        rendered_seen.clear()
        b["notes"].run(
            laceleaf_tools.extract(schema=IsolatedSchema, source=tpl_b, engine="test_perf_tpl_cache"),
            into="out_b",
            strict=True,
        )
        assert len(compile_calls) == 2
        assert len(rendered_seen) == 25 and "Alt 0 -> <Item><0:><alpha><beta>" in rendered_seen

        # Different schema (_NoteRow) produces its own schema & response_format without colliding.
        rf_note = extract_mod._response_format(_NoteRow, include_page=True, include_bbox=True, multi=True)
        assert rf_note["json_schema"]["name"] == "_NoteRow"
        assert "items" in rf_note["json_schema"]["schema"]["properties"]
        assert laceleaf_tools.extract_columns(IsolatedSchema) == {"title": str, "summary": str}
        assert laceleaf_tools.extract_columns(_NoteRow) == {"title": str, "summary": str}
    finally:
        laceleaf_tools.unregister_extractor("test_perf_tpl_cache")


def test_pdf_extract_reads_many_pages_once_and_keeps_reported_page_on_miss(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page_count = 60
    pdf = make_pdf(tmp_path / "many_pages.pdf", [f"Page {i}: standard municipal record." for i in range(1, page_count + 1)])
    b.add_files("docs", [pdf])

    # 1. End-to-end whole-File extract with a hinted absent quote across 60 pages:
    # must open the PDF once and keep candidate-page scans linear (O(P), not O(P^2)).
    def absent_quote_extractor(_sys: str, _user: str) -> dict[str, Any]:
        return found_fields({
            "title": {"value": "Unmatched Title", "quote": "quote that never appears in any page", "page": 1},
            "summary": {"value": "Unmatched Summary", "quote": "another absent verbatim excerpt", "page": 1},
        })

    load_scanned_pages: list[int] = []
    real_prewarm_pages = evidence_mod._PdfGroundingCache.prewarm_pages

    def spy_prewarm_pages(self: Any, page_nums: Sequence[int]) -> None:
        load_scanned_pages.append(len(page_nums))
        real_prewarm_pages(self, page_nums)

    monkeypatch.setattr(evidence_mod._PdfGroundingCache, "prewarm_pages", spy_prewarm_pages)
    opens = _count_pdf_opens(monkeypatch)
    laceleaf_tools.register_extractor("test_perf_absent_quote", absent_quote_extractor, version="1")
    try:
        b["docs"].run(
            laceleaf_tools.extract(schema=_NoteRow, engine="test_perf_absent_quote"),
            into="absent_out",
            strict=True,
        )
        assert len(opens) == 1, f"expected 1 PdfDocument open across {page_count} pages, got {len(opens)}"
        # Preload once + at most linear prewarm checks (no O(P^2) per-page re-scan of page_nums).
        assert sum(load_scanned_pages) <= 4 * page_count, (
            f"expected O(P) scanned pages, got {sum(load_scanned_pages)} across {len(load_scanned_pages)} calls"
        )
        absent_cites = b["absent_out"].citations()
        assert len(absent_cites) == 2
        assert all(isinstance(c.location, laceleaf.WholeFile) and c.page == 1 for c in absent_cites)
        assert {c.meta["grounding"] for c in absent_cites if c.meta} == {"page"}
    finally:
        laceleaf_tools.unregister_extractor("test_perf_absent_quote")

def test_schema_cache_preserves_declaration_order_and_invalidates_on_model_rebuild() -> None:
    class OrderedSchema(BaseModel):
        z: int
        a: int

    def entry(rf: dict[str, Any], multi: bool) -> dict[str, Any]:
        root = rf["json_schema"]["schema"]
        group = root["properties"]["items"]["items"] if multi else root
        return group["properties"]["found"]["items"]

    def prompt(schema: type[BaseModel]) -> str:
        return extract_mod._extract_spec(schema, "").system_prompt(Shape(page=False, bbox=False))

    rf_single = extract_mod._response_format(OrderedSchema, include_page=False, include_bbox=False, multi=False)
    assert entry(rf_single, False)["properties"]["field"]["enum"] == ["z", "a"]
    rf_multi = extract_mod._response_format(OrderedSchema, include_page=True, include_bbox=True, multi=True)
    assert entry(rf_multi, True)["properties"]["field"]["enum"] == ["z", "a"]

    assert laceleaf_tools.extract_columns(OrderedSchema) == {"z": int, "a": int}
    prompt_before = prompt(OrderedSchema)
    assert '"a": {"title": "A", "type": "integer"}' in prompt_before

    # Mutate field `a` from int -> str and force rebuild: all cached views must invalidate!
    OrderedSchema.__annotations__["a"] = str
    OrderedSchema.model_fields["a"].annotation = str
    OrderedSchema.model_rebuild(force=True)

    cols_after = laceleaf_tools.extract_columns(OrderedSchema)
    assert list(cols_after) == ["z", "a"]
    assert cols_after["z"] is int
    assert cols_after["a"] is str

    prompt_after = prompt(OrderedSchema)
    assert '"a": {"title": "A", "type": "string"}' in prompt_after
    assert '"a": {"title": "A", "type": "integer"}' not in prompt_after

    rf_after = extract_mod._response_format(OrderedSchema, include_page=False, include_bbox=False, multi=False)
    assert entry(rf_after, False)["properties"]["field"]["enum"] == ["z", "a"]
    assert entry(rf_after, False)["properties"]["value"] == {"type": "string"}

    # Also verify exact JSON serialization order parity with uncached model_json_schema(by_alias=False)
    expected_props = list(OrderedSchema.model_json_schema(by_alias=False)["properties"])
    assert expected_props == ["z", "a"]
    assert json.loads(json.dumps(rf_after)) == rf_after

    # Temporary BaseModel subclasses remain garbage-collectible with zero global schema cache.
    def _make_ephemeral() -> weakref.ref[type[BaseModel]]:
        class _Ephemeral(BaseModel):
            z: int
            a: str

        extract_mod._response_format(_Ephemeral, include_page=False, include_bbox=False, multi=False)
        laceleaf_tools.extract_columns(_Ephemeral)
        return weakref.ref(_Ephemeral)

    ephemeral_ref = _make_ephemeral()
    gc.collect()
    assert ephemeral_ref() is None


def test_configured_extract_reflects_model_rebuild_in_prompt_and_response_format(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "body": "Total amount is forty-two dollars."}], key="id")

    class DynamicAmount(BaseModel):
        amount: int

    seen_prompts: list[str] = []
    seen_types: list[str] = []

    def schema_following_backend(
        system_prompt: str,
        _user: str,
        *,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        seen_prompts.append(system_prompt)
        assert response_format is not None
        val_type = "string" if '"amount": {"title": "Amount", "type": "string"}' in system_prompt else "integer"
        seen_types.append(val_type)
        if val_type == "string":
            return found_fields({"amount": {"value": "forty-two", "quote": "forty-two"}})
        return found_fields({"amount": {"value": 42, "quote": "forty-two"}})

    laceleaf_tools.register_extractor("test_rebuilt_configured_tool", schema_following_backend, version="1")
    try:
        # Configure extract() BEFORE rebuilding DynamicAmount from int -> str.
        tool = laceleaf_tools.extract(schema=DynamicAmount, source="body", engine="test_rebuilt_configured_tool")

        DynamicAmount.__annotations__["amount"] = str
        DynamicAmount.model_fields["amount"].annotation = str
        DynamicAmount.model_rebuild(force=True)

        b["notes"].run(tool, into="rebuilt_out", strict=True)
        assert seen_types == ["string"]
        assert '"amount": {"title": "Amount", "type": "string"}' in seen_prompts[0]
        assert '"amount": {"title": "Amount", "type": "integer"}' not in seen_prompts[0]
        assert b.sql("SELECT amount FROM rebuilt_out").fetchall() == [("forty-two",)]
    finally:
        laceleaf_tools.unregister_extractor("test_rebuilt_configured_tool")


@pytest.mark.parametrize("multi", [False, True])
def test_wire_schema_closes_envelopes_boxes_and_referenced_objects(multi):
    class Detail(BaseModel):
        name: str

    class Record(BaseModel):
        details: list[Detail] | None
        labels: dict[str, str]

    wire = extract_mod._response_format(Record, include_page=True, include_bbox=True, multi=multi)
    root = wire["json_schema"]["schema"]
    group = root["properties"]["items"]["items"] if multi else root
    entry = group["properties"]["found"]["items"]
    assert entry["properties"]["bbox"] == {"type": "array", "items": {"type": "number"}}
    assert entry["properties"]["field"]["enum"] == ["details", "labels"]
    assert "$defs" not in json.dumps(root)
    for obj in (root, group, entry):
        assert obj["additionalProperties"] is False
    assert "additionalProperties" not in Record.model_json_schema()["$defs"]["Detail"]
