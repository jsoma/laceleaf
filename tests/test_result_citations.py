"""Citations on run results: bad ones fail only their unit, highlights land on the ink, foreign handles are refused, and
`show()` uses the registered display."""
from __future__ import annotations

import builtins
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import make_pdf, pdf_bytes
from PIL import Image

import laceleaf
import laceleaf_tools
from laceleaf.errors import LaceleafError
from laceleaf.units import Citation


def _seed_multi_cite_upstream(b: laceleaf.Bucket, count: int) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Seed `docs` with `count` rows and upstream layer `s1` with 2 citations per row."""
    b.add_table(
        "docs",
        [
            {
                "id": f"D-{i:03d}",
                "grp": f"G-{i // 5}",
                "body": f"Alpha-{i:03d} and Beta-{i:03d}",
            }
            for i in range(count)
        ],
        key="id",
    )

    @laceleaf.tool(columns={"doc_id": str, "grp": str})
    def extract_two(row: laceleaf.Row) -> dict[str, Any]:
        num = row["id"].split("-")[1]
        return {
            "doc_id": row["id"],
            "grp": row["grp"],
            "cite": [
                row.cite(f"Alpha-{num}", field="body", label="alpha"),
                row.cite(f"Beta-{num}", field="body", label="beta"),
            ],
        }

    s = b["docs"].run(extract_two, into="s1", strict=True).summary
    assert s.with_results == count
    assert b.sql("SELECT count(*) FROM s1_evidence").fetchone() == (count * 2,)

    cites_by_s1_ref: dict[str, list[str]] = {}
    for res_ref, _label, cite in b.sql(
        "SELECT result_ref, label, cite FROM s1_evidence ORDER BY result_ref, label"
    ).fetchall():
        cites_by_s1_ref.setdefault(str(res_ref), []).append(str(cite))

    doc_to_s1: dict[str, str] = {
        str(src_ref): str(u_ref)
        for u_ref, src_ref in b.sql("SELECT unit_ref, input_unit_ref FROM s1").fetchall()
    }
    return cites_by_s1_ref, doc_to_s1


def _ink_box(img: Image.Image) -> tuple[float, float, float, float]:
    arr = np.array(img.convert("L"))
    ys, xs = np.where(arr < 200)
    h, w = arr.shape
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


def _assert_box_on_ink(png: Path, box: laceleaf.Box, tol_px: float = 3.0) -> None:
    with Image.open(png) as im:
        w, h = im.size
        ink = _ink_box(im)
    for got, want, scale in zip(box.rect, ink, (w, h, w, h), strict=True):
        assert abs(got - want) * scale <= tol_px, (box.rect, ink)


def _cropped_pdf(path: Path, rotate: int) -> Path:
    content = b"BT /F1 12 Tf 72 720 Td (BUDGET) Tj ET BT /F1 12 Tf 72 500 Td (OUTSIDE) Tj ET"
    path.write_bytes(pdf_bytes([content], cropbox=[60, 600, 360, 760], rotate=rotate))
    return path


def test_unpaired_surrogate_citation_fails_only_bad_unit_across_batch_modes(b: laceleaf.Bucket) -> None:
    cites_by_s1_ref, _ = _seed_multi_cite_upstream(b, 10)
    ordered_refs = [str(r[0]) for r in b.sql("SELECT unit_ref FROM s1 ORDER BY doc_id").fetchall()]
    ref0_cite = cites_by_s1_ref[ordered_refs[0]][0]

    @laceleaf.tool(columns={"doc_id": str})
    def one_good_one_surrogate(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        units = list(batch)
        assert len(units) == 2
        return [
            units[0].result(doc_id=units[0]["doc_id"], cite=cites_by_s1_ref[units[0].ref][0]),
            units[1].result(doc_id=units[1]["doc_id"], cite=chr(0xD800)),
        ]

    # 1. Saved batch run (strict=False): unit 0 commits, unit 1 fails with citation_mismatch.
    saved = b["s1"].order("doc_id").limit(2).run(one_good_one_surrogate, into="surrogate_saved", batch=2).summary
    assert (saved.with_results, saved.failed) == (1, 1)
    assert b.sql("SELECT count(*) FROM surrogate_saved").fetchone() == (1,)
    assert b.sql("SELECT code FROM surrogate_saved_status WHERE last_attempt = 'failed'").fetchall() == [
        ("citation_mismatch",)
    ]

    # 2. Unsaved batch run (strict=False): unit 0 returned in memory, unit 1 recorded in failures.
    mem = b["s1"].order("doc_id").limit(2).run(one_good_one_surrogate, batch=2, reuse=False)
    assert len(mem) == 1
    assert len(mem.failures) == 1
    assert isinstance(mem[0]["cite"][0], laceleaf.Citation)
    assert "citation_mismatch" in mem.failures[0][1] or "is not a citation" in mem.failures[0][1]

    # 3. Explicit Citation columns with using= layer and batch=2.
    @laceleaf.tool(columns={"doc_id": str, "c1": laceleaf.Citation, "c2": laceleaf.Citation})
    def surrogate_in_explicit_col(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        units = list(batch)
        assert len(units) == 2
        u0_s1 = str(units[0].using["s1"][0]["unit_ref"])
        u1_s1 = str(units[1].using["s1"][0]["unit_ref"])
        return [
            units[0].result(doc_id=units[0]["id"], c1=cites_by_s1_ref[u0_s1][0], c2=cites_by_s1_ref[u0_s1][1]),
            units[1].result(doc_id=units[1]["id"], c1=cites_by_s1_ref[u1_s1][0], c2=chr(0xD800)),
        ]

    saved_cols = (
        b["docs"].order("id").limit(2).run(surrogate_in_explicit_col, into="surrogate_cols", using=["s1"], batch=2).summary
    )
    assert (saved_cols.with_results, saved_cols.failed) == (1, 1)
    assert b.sql("SELECT code FROM surrogate_cols_status WHERE last_attempt = 'failed'").fetchall() == [
        ("citation_mismatch",)
    ]

    # 4. batch=None mixed valid, forged, swapped, partial swap, None-in-list, and unpaired surrogate.
    @laceleaf.tool(columns={"doc_id": str})
    def mixed_one(row: laceleaf.Row) -> dict[str, Any]:
        idx = int(row["doc_id"].split("-")[1])
        own = cites_by_s1_ref[row.ref]
        bad_cites: dict[int, Any] = {
            1: "forged:not-a-cite",
            2: ref0_cite,
            3: [own[0], ref0_cite],
            4: [own[0], None],
            5: chr(0xD800),
        }
        return {"doc_id": row["doc_id"], "cite": bad_cites.get(idx, own)}

    s_none = b["s1"].order("doc_id").run(mixed_one, into="mixed_none").summary
    assert (s_none.with_results, s_none.failed) == (5, 5)
    ok_ids = sorted(d for (d,) in b.sql("SELECT doc_id FROM mixed_none").fetchall())
    assert ok_ids == ["D-000", "D-006", "D-007", "D-008", "D-009"]
    codes = [c for (c,) in b.sql("SELECT code FROM mixed_none_status WHERE last_attempt = 'failed'").fetchall()]
    assert codes == ["citation_mismatch"] * 5


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_rotated_cropped_pdf_highlights_and_page_boxes_land_on_ink(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rotate: int
) -> None:
    """Citation highlights, `page_boxes` and stored OCR lines land on the ink of a cropped page at every rotation."""
    real_import = builtins.__import__

    def _block_pdfplumber(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pdfplumber" or name.startswith("pdfplumber."):
            raise ImportError("pdfplumber blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pdfplumber)

    pdf = _cropped_pdf(tmp_path / f"crop_{rotate}.pdf", rotate)
    b.add_files("inbox", [pdf], root=tmp_path)

    def ink_engine(image: Image.Image) -> list[dict[str, Any]]:
        x0, y0, x1, y1 = _ink_box(image)
        return [{"text": "BUDGET", "x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1)}]

    engine_name = f"cite_boxes_ink_{rotate}"
    laceleaf_tools.register_ocr_engine(engine_name, ink_engine, version="1")
    try:
        b.pages("inbox").run(laceleaf_tools.ocr_pages, into="embedded")
        b.pages("inbox").run(laceleaf_tools.ocr_pages(engine=engine_name, force=True), into="scanned")
    finally:
        laceleaf_tools.unregister_ocr_engine(engine_name)

    method, stored_lines = b.sql("SELECT method, lines FROM embedded").fetchone()
    assert method == "embedded"
    assert stored_lines == []

    page_ref = b.pages("inbox").project("unit_ref").fetchall()[0][0]
    file_ref = b.sql("SELECT unit_ref FROM inbox").fetchone()[0]
    blob_path = b.file_path(file_ref)

    # Text outside CropBox must not produce a visible highlight box.
    assert laceleaf_tools.page_boxes(blob_path, "OUTSIDE", page=1) == []

    # Embedded + scanned OCR citations both land within 4px of rendered ink at 144 dpi.
    @laceleaf.tool(columns={"hit": str})
    def find(row: laceleaf.Row) -> dict[str, Any]:
        return {"hit": "budget", "cite": row.cite("BUDGET", field="text")}

    for layer in ("embedded", "scanned"):
        b.run(find, over=layer, into=f"{layer}_hits", strict=True)
        ev = b.read(b.sql(f"SELECT cite FROM {layer}_hits").fetchone()[0])
        (box,) = ev.highlights()
        assert box.page == 1
        png144 = ev.page_image(dpi=144)
        assert png144 == b.render_page(page_ref, dpi=144)
        _assert_box_on_ink(png144, box, tol_px=4.0)

    # Direct page citation matches page_boxes and lands within 3px of ink at 72 dpi.
    @laceleaf.tool(columns={"evidence": laceleaf.Citation})
    def find_budget(page: laceleaf.Page) -> dict[str, Any]:
        return {"evidence": page.cite("BUDGET")}

    b.pages("inbox").run(find_budget, into="budget_refs", strict=True)
    direct_ref = b.sql("SELECT evidence FROM budget_refs").fetchone()[0]

    hits = laceleaf_tools.page_boxes(blob_path, "BUDGET", page=1)
    assert len(hits) == 1
    direct_box = hits[0]
    assert b.read(direct_ref).highlights() == (direct_box,)

    png72 = b.render_page(page_ref, dpi=72)
    with Image.open(png72) as im:
        assert (direct_box.width, direct_box.height) == im.size
    _assert_box_on_ink(png72, direct_box)


def test_cite_rejects_foreign_unit_handle_and_row_dict(tmp_path: Path) -> None:
    src = tmp_path / "memo.txt"
    src.write_text("Vendor: Parkland Supply", encoding="utf-8")
    other_src = tmp_path / "other.txt"
    other_src.write_text("Vendor: Other Corp", encoding="utf-8")

    with (
        laceleaf.open(tmp_path / "ref.bucket", create=True) as b,
        laceleaf.open(tmp_path / "other.bucket", create=True) as b_other,
    ):
        b.add_files("files", [src])
        f_ref = b["files"].rows()[0]["unit_ref"]
        c = b.cite(f_ref, "Parkland Supply")
        b.add_table("awards", [{"id": 1, "note": "awarded", "evidence": c}], key="id", types={"evidence": Citation})
        b.add_table("plain", [{"id": 1, "cite": c.ref}], key="id")
        b.add_table("items", [{"id": 10, "name": "x"}], key="id")

        @laceleaf.tool(columns={"tag": str})
        def unit_ref_cite(row: laceleaf.Row, awards: Any) -> list[dict[str, Any]]:
            return [{"tag": row["name"], "cite": awards[0]["evidence"]}]

        b.run(unit_ref_cite, over="items", reference="awards", into="u_out", strict=True)
        out_rows = b["u_out"].rows()
        assert len(out_rows) == 1
        assert isinstance(out_rows[0]["cite"][0], Citation)
        assert out_rows[0]["cite"][0].quote == "Parkland Supply"

        # Relation.citations() respects declared Citation columns and ignores plain VARCHAR cite.
        assert [x.quote for x in b["awards"].citations()] == ["Parkland Supply"]
        assert list(b["plain"].citations()) == []

        # b.cite() rejects a foreign Unit handle and a row dict with invalid_argument.
        b_other.add_files("files", [other_src])
        other_row = b_other["files"].rows()[0]
        other_unit = b_other["files"].row(other_row["unit_ref"])

        with pytest.raises(LaceleafError) as exc_unit:
            b.cite(other_unit, start=0, end=6)  # type: ignore[arg-type]
        assert exc_unit.value.code == "invalid_argument"

        with pytest.raises(LaceleafError) as exc_dict:
            b.cite(other_row, start=0, end=6)  # type: ignore[arg-type]
        assert exc_dict.value.code == "invalid_argument"


def test_user_tables_named_like_internal_locals_do_not_shadow_citations(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "body": "hello world"}], key="id")

    @laceleaf.tool(columns={"words": int})
    def count_words(row: laceleaf.Row) -> dict[str, Any]:
        return {"words": len(str(row["body"]).split()), "cite": row.cite("hello", field="body")}

    b["items"].run(count_words, into="notes", strict=True)
    expected_ref = b.sql("SELECT cite[1] FROM notes").fetchone()[0]
    assert [c.ref for c in b["notes"].citations(limit=1)] == [expected_ref]

    for tbl_name, row_id in (("projected", 92), ("rel", 93), ("reader", 94), ("batch", 95)):
        b.add_table(tbl_name, [{"id": row_id, "other": "unrelated"}], key="id")

    cites = b["notes"].citations(limit=1)
    assert [c.ref for c in cites] == [expected_ref]
    assert b.read(cites[0]) == cites[0]
    assert b.sql("SELECT count(*) FROM projected").fetchone() == (1,)


def test_display_hooks_show_and_citation_chain(tmp_path):
    pdf = make_pdf(tmp_path / "case.pdf", ["Alpha beta gamma"])
    bucket_path = tmp_path / "show.bucket"
    b = laceleaf.open(bucket_path, create=True)
    b.add_files("filings", [pdf])

    @laceleaf.tool(columns={"body": str})
    def read_page(page):
        return {"body": page.text(), "cite": page.cite("Alpha beta")}

    @laceleaf.tool(columns={"hit": str})
    def pick_word(row):
        return {"hit": "Alpha", "cite": row.cite("Alpha", field="body")}

    b.run(read_page, over=b.pages("filings"), into="page_rows")
    b.run(pick_word, over="page_rows", into="hits")

    # Built-in fallbacks work with no display plugin registered
    rel = b.sql("SELECT hit, cite FROM hits")
    assert isinstance(rel, laceleaf.Relation)
    fallback_rel = rel.show()
    assert isinstance(fallback_rel, laceleaf.DisplayView)
    assert "Alpha" in fallback_rel._repr_html_()
    plan = b.plan(pick_word, over="page_rows", into="hits")
    for obj in (plan, b["hits"], b["hits"].citations()):
        assert "<" in obj._repr_html_()
    assert "<tr>" not in rel.show(limit=0)._repr_html_().split("<tbody>", 1)[1]

    cite_ref = b.sql("SELECT cite FROM hits").fetchone()[0]
    cite = b.read(cite_ref)
    chain = cite.chain()
    assert len(chain) == 2
    assert chain[0] == cite
    assert chain[1].ref == cite.parent
    assert "Alpha beta" in cite.show()._repr_html_()

    # Unsaved run citation has no bucket, returns (self,) for chain(), and Preview.show() works with limit=0
    prev = b.pages("filings").run(read_page, reuse=False)
    assert prev[0]["cite"][0].chain() == (prev[0]["cite"][0],)
    assert "Alpha beta" in prev.show()._repr_html_()
    assert "<tr>" not in prev.show(limit=0)._repr_html_().split("<tbody>", 1)[1]

    # Registered display renderers receive exact callback signatures and return their displayable object
    seen: list[tuple[str, object]] = []
    try:
        laceleaf.register_display("citation", lambda c, **kw: (seen.append(("citation", c.chain())), ("CITE", c.ref, kw))[1])
        laceleaf.register_display(laceleaf.Box, lambda c, **kw: ("BOX", c.ref))
        laceleaf.register_display("relation", lambda r, *, bucket, limit, **kw: ("REL", bucket, limit, list(r.columns), kw))
        laceleaf.register_display("run_result", lambda p, *, limit, **kw: ("RUN", len(p), limit, kw))

        assert cite.show(mode="compact") == ("CITE", cite.ref, {"mode": "compact"})
        assert seen[-1][0] == "citation" and len(seen[-1][1]) == 2
        assert rel.show(limit=0, extra=True) == ("REL", b, 0, ["hit", "cite"], {"extra": True})
        assert prev.show(limit=1) == ("RUN", 1, 1, {})

        # Location-specific renderer takes precedence over general 'citation'
        box_cite = laceleaf.Citation("filings:0.0#p1@0.1,0.1,0.5,0.5", "filings:0.0", "case.pdf", laceleaf.Box(0.1, 0.1, 0.5, 0.5, page=1))
        assert box_cite.show() == ("BOX", box_cite.ref)

        # When weak bucket reference expires, Relation.show() passes bucket=None while relation remains readable
        b_ref_rel = b.sql("SELECT hit FROM hits")
        del cite, chain, rel, prev
        del b
        gc.collect()
        assert b_ref_rel.show(limit=5) == ("REL", None, 5, ["hit"], {})
        assert b_ref_rel.fetchall() == [("Alpha",)]
    finally:
        for key in ("citation", laceleaf.Box, "relation", "run_result"):
            laceleaf.unregister_display(key)
