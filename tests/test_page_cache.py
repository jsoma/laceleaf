"""OCR renders pages in memory; only `render_page` caches PNGs, and garbage collection removes a dropped file's."""
from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any

from conftest import make_pdf

import laceleaf
import laceleaf_tools

ocr = importlib.import_module("laceleaf_tools.pdfs.ocr")


def _pngs(b: laceleaf.Bucket) -> list[str]:
    return sorted(p.name for p in (b.store.root / "cache" / "pages").rglob("*.png"))


def test_ocr_writes_no_page_png_and_render_page_still_caches(b, tmp_path, monkeypatch):
    seen: list[tuple[int, int]] = []

    def fake_engine(image: Any, **_kw: Any) -> Any:   # stands in for RapidOCR on the rendered page
        seen.append(image.size)
        w, h = image.size
        return SimpleNamespace(boxes=[[(0, 0), (w / 2, 0), (w / 2, h / 4), (0, h / 4)]], txts=["SCANNED"])

    monkeypatch.setattr(ocr, "_get_rapidocr", lambda cpu_threads=None: fake_engine)
    b.add_files("scans", [make_pdf(tmp_path / "scan.pdf", ["", ""])])
    b.pages("scans").run(laceleaf_tools.ocr_pages(force=True), into="ocr")
    assert b.sql("SELECT text, method FROM ocr").fetchall() == [("SCANNED", "ocr:rapidocr")] * 2
    assert len(seen) == 2
    assert _pngs(b) == []

    ref = b.sql("SELECT unit_ref FROM scans").fetchone()[0]
    png = b.render_page(ref, dpi=50, page=1)
    assert png.is_file() and _pngs(b) == [png.name]


def test_existing_flat_page_is_reused_alongside_sharded_pages(b, tmp_path):
    b.add_files("scans", [make_pdf(tmp_path / "scan.pdf", ["first", "second"])])
    ref = b.sql("SELECT unit_ref FROM scans").fetchone()[0]
    pages = b.path / "cache" / "pages"
    first = b.render_page(ref, dpi=50, page=1)
    flat = first.rename(pages / first.name)
    assert b.render_page(ref, dpi=50, page=1) == flat
    second = b.render_page(ref, dpi=50, page=2)
    assert second.parent == pages / second.name[0] / second.name[1]
    assert b.gc().pages == 0
    assert flat.is_file() and second.is_file()
