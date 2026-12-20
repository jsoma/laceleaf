"""A citation into a layer row reports the PDF page its chain lands on, the page show() and highlights() draw."""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pyarrow as pa
from conftest import make_pdf, scan_page_number, scan_pdf

import laceleaf
import laceleaf_tools


def _engine(image: Any) -> list[dict[str, Any]]:
    page = scan_page_number(image)
    return [
        {"text": f"HEADER {page}", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2},
        {"text": "Signed by Harbor Pumps" if page == 3 else f"filler {page}", "x0": 0.1, "y0": 0.3, "x1": 0.9, "y1": 0.5},
    ]


_CHECK = textwrap.dedent(
    """
    import json, sys
    import laceleaf
    from laceleaf.units import display
    b = laceleaf.open(sys.argv[1])
    ref = b.sql("SELECT cite FROM found").fetchone()[0]
    cite = b.read(ref)
    (row,) = list(b["found"].rows())
    markup = display.as_display_view(cite.show()).markup
    print(json.dumps({
        "start": cite.start, "end": cite.end, "quote": cite.quote,
        "page": cite.page, "row_page": row["cite"][0].page,
        "highlight_pages": [box.page for box in cite.highlights()],
        "surface_page": cite._surface().page,
        "alt_page_3": 'page 3"' in markup,
        "sql_page": b.sql("SELECT cite_page(cite) FROM found").fetchone()[0],
        "page_of": b.sql("SELECT page_of(cite) FROM found").fetchone()[0],
    }))
    b.close()
    """
)


def test_ocr_layer_citation_reports_its_pdf_page_in_a_fresh_process(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    b = laceleaf.open(root, create=True)
    b.add_files("scans", [scan_pdf(tmp_path / "scan.pdf", 4)])
    laceleaf_tools.register_ocr_engine("page_chain_ocr", _engine, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="page_chain_ocr"), into="page_text")
    finally:
        laceleaf_tools.unregister_ocr_engine("page_chain_ocr")

    @laceleaf.tool(columns={"who": str})
    def find(row: laceleaf.Row) -> list[dict[str, Any]]:
        if "Harbor Pumps" not in row["text"]:
            return []
        return [{"who": "Harbor Pumps", "cite": row.cite("Harbor Pumps", field="text")}]

    assert b.run(find, over="page_text", into="found", strict=True).summary.with_results == 1
    b.close()

    out = subprocess.run(
        [sys.executable, "-c", _CHECK, str(root)], capture_output=True, text=True, check=True
    ).stdout
    got = json.loads(out)
    text = "HEADER 3\nSigned by Harbor Pumps"
    # The span stays local to the page_text row's text.
    assert (got["start"], got["end"]) == (text.index("Harbor"), len(text))
    assert got["quote"] == "Harbor Pumps"
    assert got["surface_page"] == 3
    assert got["highlight_pages"] == [3]
    assert got["alt_page_3"] is True
    assert got["page"] == 3
    assert got["row_page"] == 3
    assert got["sql_page"] == 3
    # page_of() reads only the ref, and an OCR row's ref names no page.
    assert got["page_of"] is None


def test_plain_table_row_citation_has_no_page(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": [1], "body": ["Harbor Pumps won the bid"]}), key="id")

    @laceleaf.tool(columns={"who": str})
    def find(row: laceleaf.Row) -> dict[str, Any]:
        return {"who": "x", "cite": row.cite("Harbor Pumps", field="body")}

    b.run(find, over="notes", into="found", strict=True)
    cite = b.read(b.sql("SELECT cite FROM found").fetchone()[0])
    assert cite.page is None
    assert [r["cite"][0].page for r in b["found"].rows()] == [None]
    assert b.sql("SELECT page_of(cite), cite_page(cite) FROM found").fetchone() == (None, None)


def test_direct_pdf_page_citation_keeps_its_page(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_files("docs", [make_pdf(tmp_path / "doc.pdf", ["first", "Harbor Pumps second"])])

    @laceleaf.tool(columns={"who": str})
    def find(page: laceleaf.Page) -> list[dict[str, Any]]:
        if "Harbor" not in page.text():
            return []
        return [{"who": "x", "cite": page.cite("Harbor Pumps")}]

    b.run(find, over=b.pages("docs"), into="found", strict=True)
    ref = b.sql("SELECT cite FROM found").fetchone()[0]
    assert b.read(ref).page == 2
    assert b.sql("SELECT page_of(cite), cite_page(cite) FROM found").fetchone() == (2, 2)


def _hits_engine(image: Any) -> list[dict[str, Any]]:
    page = scan_page_number(image)
    text = {1: "Harbor Pumps", 2: "nothing", 3: "Harbor Pumps and Harbor Pumps", 4: "Harbor Pumps"}[page]
    return [{"text": text, "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]


def test_cite_page_follows_layer_rows_to_the_pdf_page(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    b = laceleaf.open(root, create=True)
    b.add_files("scans", [scan_pdf(tmp_path / "scan.pdf", 4)])
    laceleaf_tools.register_ocr_engine("page_of_hits", _hits_engine, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="page_of_hits"), into="page_text")
    finally:
        laceleaf_tools.unregister_ocr_engine("page_of_hits")

    @laceleaf.tool(columns={"who": str})
    def find(row: laceleaf.Row) -> list[dict[str, Any]]:
        text = row["text"]
        starts = [i for i in range(len(text)) if text.startswith("Harbor", i)]
        return [{"who": "Harbor", "cite": row.cite("Harbor", at=i, field="text")} for i in starts]

    @laceleaf.tool(columns={"again": str})
    def again(row: laceleaf.Row) -> dict[str, Any]:
        return {"again": row["who"], "cite": row.cite(row["who"], field="who")}

    b.run(find, over="page_text", into="found", strict=True)
    b.run(again, over="found", into="again", strict=True)
    b.close()

    with laceleaf.open(root) as b:
        by_macro = b.sql("SELECT cite_page(cite) AS p, count(*) FROM found GROUP BY p ORDER BY p").fetchall()
        by_join = b.sql(
            "SELECT t.page AS p, count(*) FROM found f JOIN page_text t ON f.input_unit_ref = t.unit_ref "
            "GROUP BY p ORDER BY p"
        ).fetchall()
        assert by_macro == by_join == [(1, 1), (3, 2), (4, 1)]
        assert b.sql("SELECT DISTINCT page_of(cite) FROM found").fetchall() == [(None,)]
        # On direct page refs cite_page() is page_of().
        assert b.sql(
            "SELECT count(*) FROM page_text WHERE cite_page(cite) IS NOT DISTINCT FROM page_of(cite)"
        ).fetchone() == (4,)
        # A citation into a row of a layer over `found` follows both rows to the page, as Python's .page does.
        pages = b.sql("SELECT cite, cite_page(cite) FROM again").fetchall()
        assert sorted(page for _, page in pages) == [1, 3, 3, 4]
        assert all(b.read(ref).page == page for ref, page in pages)


def test_page_follows_a_long_relay_of_layers_and_survives_close(tmp_path: Path) -> None:
    root = tmp_path / "bucket"

    @laceleaf.tool(columns={"who": str})
    def relay(row: laceleaf.Row) -> dict[str, Any]:
        field = "text" if "text" in row else "who"
        return {"who": row[field], "cite": row.cite(row[field], field=field)}

    with laceleaf.open(root, create=True) as b:
        b.add_files("scans", [scan_pdf(tmp_path / "scan.pdf", 2)])
        laceleaf_tools.register_ocr_engine("page_of_relay", _hits_engine, version="1")
        try:
            b.pages("scans").run(laceleaf_tools.ocr_pages(engine="page_of_relay"), into="page_text")
        finally:
            laceleaf_tools.unregister_ocr_engine("page_of_relay")
        source = "page_text"
        for i in range(18):
            b.run(relay, over=source, into=f"relay_{i}", strict=True)
            source = f"relay_{i}"
        by_sql = b.sql("SELECT cite, cite_page(cite) FROM relay_17 ORDER BY who").fetchall()
        assert [page for _, page in by_sql] == [1, 2]
        read_while_open = [b.read(ref) for ref, _ in by_sql]
        assert [c.page for c in read_while_open] == [1, 2]

    # No page is read before this handle closes.
    with laceleaf.open(root) as b:
        groups = [read_while_open]
        for layer in ("relay_0", "relay_17"):
            groups.append([r["cite"][0] for r in b[layer].rows()])
            groups.append([b.read(ref) for (ref,) in b.sql(f"SELECT cite[1] FROM {layer}").fetchall()])
    for cites in groups:
        assert {c.quote: c.page for c in cites} == {"Harbor Pumps": 1, "nothing": 2}
