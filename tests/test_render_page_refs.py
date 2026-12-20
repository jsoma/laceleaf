"""`render_page`, `render_surface` and the `/laceleaf/page/<ref>?page=` route take a page ref with a matching `page=`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from conftest import make_pdf, scan_pdf

import laceleaf
import laceleaf_tools
from laceleaf.ui import dispatch

ENGINE = "test_render_page_refs_ocr"


@pytest.fixture
def pages(b: laceleaf.Bucket, tmp_path: Path) -> list[dict[str, Any]]:
    laceleaf_tools.register_ocr_engine(
        ENGINE, lambda _image: [{"text": "SCANNED BODY", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}], version="1"
    )
    try:
        src = tmp_path / "src"
        src.mkdir()
        make_pdf(src / "minutes.pdf", ["Agenda first page", "Agenda second page"])
        scan_pdf(src / "scan.pdf", 2)
        b.add_files("files", str(src / "*.pdf"), root=str(src))
        rows = laceleaf_tools.read_pages(b, "files", ocr=ENGINE).rows()
    finally:
        laceleaf_tools.unregister_ocr_engine(ENGINE)
    assert sorted((r["file"], r["page"], r["method"]) for r in rows) == [
        ("minutes.pdf", 1, "embedded"),
        ("minutes.pdf", 2, "embedded"),
        ("scan.pdf", 1, f"ocr:{ENGINE}"),
        ("scan.pdf", 2, f"ocr:{ENGINE}"),
    ]
    return rows


def _route(b: laceleaf.Bucket, ref: str, page: int) -> Any:
    resp = dispatch(b, "GET", f"/laceleaf/page/{quote(ref, safe='')}", f"page={page}&dpi=72")
    assert resp is not None
    return resp


def test_page_refs_with_their_own_page_render(b: laceleaf.Bucket, pages: list[dict[str, Any]]) -> None:
    for row in pages:
        want = b.render_page(row["input_unit_ref"], dpi=72)
        for ref in (row["unit_ref"], row["input_unit_ref"]):
            assert b.render_page(ref, dpi=72, page=row["page"]) == want
            assert b.render_surface(ref, dpi=72, page=row["page"]) == want
            assert _route(b, ref, row["page"]).status == 200
    for query in ("Agenda", "SCANNED"):
        for hit in b["page_text"].search(query).rows():
            assert b.render_page(hit["unit_ref"], page=hit["page"]).is_file()


def test_page_ref_with_another_page_names_both(b: laceleaf.Bucket, pages: list[dict[str, Any]]) -> None:
    for row in (r for r in pages if r["page"] == 1):
        for ref in (row["unit_ref"], row["input_unit_ref"]):
            for render in (b.render_page, b.render_surface):
                with pytest.raises(laceleaf.LaceleafError) as exc:
                    render(ref, page=2)
                assert exc.value.code == "invalid_argument"
                message = str(exc.value)
                assert f"{ref!r} is page 1, not page 2" in message
                # says how to get page 2 instead of only refusing
                assert "page 2's own unit_ref" in message
            resp = _route(b, ref, 2)
            assert resp.status == 400
            err = json.loads(resp.to_bytes())["error"]
            assert err["code"] == "invalid_argument"
            assert "is page 1, not page 2" in err["message"]
