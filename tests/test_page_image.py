"""`Page.image()` renders a PDF page under laceleaf's PDFium lock, so tools can call it in parallel."""
import pytest
from conftest import make_pdf

import laceleaf


@laceleaf.tool(columns={"w": int, "h": int, "dark": int})
def render(page):
    img = page.image(dpi=36).convert("L")
    return {"w": img.width, "h": img.height, "dark": sum(1 for v in img.getdata() if v < 128)}


def test_page_image_renders_every_page_from_a_parallel_tool(b, tmp_path):
    paths = [make_pdf(tmp_path / f"doc{i}.pdf", [f"Page {n} of doc {i}" for n in range(1, 7)]) for i in range(3)]
    b.add_files("docs", paths, root=tmp_path)
    summary = b.run(render, over=b.pages("docs"), into="renders", parallel=8).summary
    assert (summary.processed, summary.with_results, summary.failed) == (18, 18, 0)
    rows = b.sql("SELECT DISTINCT w, h FROM renders").fetchall()
    assert len(rows) == 1 and rows[0][0] > 0 and rows[0][1] > 0
    assert b.sql("SELECT min(dark) FROM renders").fetchone()[0] > 0


def test_page_image_refuses_a_bad_dpi(b, tmp_path):
    b.add_files("docs", [make_pdf(tmp_path / "one.pdf", ["x"])], root=tmp_path)
    pages = b.pages("docs")
    page = pages.row(pages.project("unit_ref").fetchone()[0])
    with pytest.raises(laceleaf.LaceleafError, match="dpi"):
        page.image(dpi=0)
