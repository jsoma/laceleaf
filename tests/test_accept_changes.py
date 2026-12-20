"""Tests for per-layer `Bucket.accept_changes(...)`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.pipeline.plan import Plan


def _states(b: laceleaf.Bucket, layer: str) -> list[str]:
    return sorted(
        str(r[0])
        for r in b.sql(f"SELECT state FROM {layer}_status").fetchall()
    )


def _scalar(b: laceleaf.Bucket, sql: str, params: list[Any] | None = None) -> str:
    row = b.sql(sql, params).fetchone() if params is not None else b.sql(sql).fetchone()
    assert row is not None
    return str(row[0])


def _make_extract_tool() -> Any:
    @laceleaf.tool(columns={"value": str})
    def extract(file: laceleaf.File) -> dict[str, Any]:
        text = file.text().strip()
        return {"value": text, "cite": file.cite(text)}

    return extract


def _assert_gone(b: laceleaf.Bucket, ref: str) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc_info:
        b.read(ref)
    assert exc_info.value.code == "gone"


def test_accept_changes_codex_10033_contract(tmp_path: Path) -> None:
    """Exact #10033 acceptance contract: per-layer accept, reopen, rerun, original .0 cite, second-edit invalidation."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("a original", encoding="utf-8")
    (src / "b.txt").write_text("b original", encoding="utf-8")
    extract = _make_extract_tool()

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("docs", src)
        b["docs"].run(extract, into="quotes")
        b["docs"].run(extract, into="index_entries")

        orig_rows = {row["value"]: row for row in b["quotes"].rows()}
        citation_ref = orig_rows["a original"]["cite"][0].ref
        orig_unit_ref = orig_rows["a original"]["unit_ref"]
        b_orig_cite = orig_rows["b original"]["cite"][0].ref

        (src / "a.txt").write_text("a edited", encoding="utf-8")
        (src / "b.txt").write_text("b edited", encoding="utf-8")
        b.sync_folder("docs", src)

        assert _states(b, "quotes") == ["out_of_date", "out_of_date"]
        assert _states(b, "index_entries") == ["out_of_date", "out_of_date"]

        summary = b.accept_changes("quotes", files=["a.txt"])
        assert isinstance(summary, laceleaf.AcceptSummary)
        assert (summary.layer, summary.accepted, summary.files) == ("quotes", 1, ("a.txt",))
        assert len(summary.units) == 1 and summary.units[0].endswith(".1")
        _assert_gone(b, b_orig_cite)
        root = b.core.root

    with laceleaf.open(root) as reopened:
        assert _states(reopened, "quotes") == ["done", "out_of_date"]
        assert _states(reopened, "index_entries") == ["out_of_date", "out_of_date"]

        result = reopened["docs"].run(extract, into="quotes")
        assert (result.summary.reused, result.summary.processed) == (1, 1)

        records = {row["value"]: row for row in reopened["quotes"].rows()}
        assert set(records) == {"a original", "b edited"}
        assert records["a original"]["unit_ref"] == orig_unit_ref
        assert records["a original"]["cite"][0].ref == citation_ref
        assert reopened.read(citation_ref).quote == "a original"
        assert reopened.read(citation_ref).file == "a.txt"

        pub_cites = {str(r[0]) for r in reopened.sql("SELECT cite FROM citations").fetchall()}
        assert citation_ref in pub_cites
        assert {c.ref: c for c in reopened["quotes"].citations()}[citation_ref].quote == "a original"

        (src / "a.txt").write_text("a edited again", encoding="utf-8")
        reopened.sync_folder("docs", src)
        assert _states(reopened, "quotes") == ["done", "out_of_date"]
        _assert_gone(reopened, citation_ref)


def _write_pdf(path: Path, pages: list[str]) -> Path:
    return Path(make_pdf(path, pages))  # type: ignore[no-untyped-call]


def test_accept_changes_pdf_pages_same_and_increased_page_count(tmp_path: Path) -> None:
    """PDF page-level layer: accept existing pages, leave new page 3 unrun, keep .0 page_image/quote alive."""
    src = tmp_path / "src"
    src.mkdir()
    pdf_path = _write_pdf(src / "doc.pdf", ["Original page one", "Original page two"])
    calls: list[int] = []

    @laceleaf.tool(columns={"text": str})
    def ocr_page(page: laceleaf.Page) -> dict[str, Any]:
        calls.append(page.number)
        txt = page.text().strip()
        return {"text": txt, "cite": page.cite(txt)}

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("pdfs", src)
        b.run(ocr_page, over=b.pages("pdfs"), into="page_text")
        assert calls == [1, 2]
        orig_by_page = {int(r["page"]): r for r in b["page_text"].rows()}
        p1_cite_ref, p2_cite_ref = orig_by_page[1]["cite"][0].ref, orig_by_page[2]["cite"][0].ref

        # First edit: same page count (2 pages).
        _write_pdf(pdf_path, ["Edited v1 page one", "Edited v1 page two"])
        b.sync_folder("pdfs", src)
        assert _states(b, "page_text") == ["out_of_date", "out_of_date"]

        s1 = b.accept_changes("page_text", files="doc.pdf")
        assert (s1.accepted, s1.files) == (2, ("doc.pdf",))
        c1 = b.read(p1_cite_ref)
        assert (c1.page, c1.file, c1.quote) == (1, "doc.pdf", "Original page one")
        assert c1.page_image().is_file()

        # Second edit: increased page count (2 -> 3 pages).
        _write_pdf(pdf_path, ["Edited v2 page one", "Edited v2 page two", "Brand new page three"])
        b.sync_folder("pdfs", src)
        assert b.accept_changes("page_text", files=["doc.pdf"]).accepted == 2

        calls.clear()
        res = b.run(ocr_page, over=b.pages("pdfs"), into="page_text")
        assert (res.summary.reused, res.summary.processed, calls) == (2, 1, [3])

        rows_by_page = {int(r["page"]): r for r in b["page_text"].rows()}
        assert {p: r["text"] for p, r in rows_by_page.items()} == {
            1: "Original page one",
            2: "Original page two",
            3: "Brand new page three",
        }
        assert (rows_by_page[1]["cite"][0].ref, rows_by_page[2]["cite"][0].ref) == (p1_cite_ref, p2_cite_ref)

        for pno, cref, expected_quote in [(1, p1_cite_ref, "Original page one"), (2, p2_cite_ref, "Original page two")]:
            resolved = b.read(cref)
            assert (resolved.page, resolved.file, resolved.quote) == (pno, "doc.pdf", expected_quote)
            assert resolved.page_image().is_file()

        pub_cites = {str(r[0]) for r in b.sql("SELECT cite FROM citations").fetchall()}
        assert {p1_cite_ref, p2_cite_ref} <= pub_cites


def test_accept_changes_gc_reclaim_safety_and_cleanup(tmp_path: Path) -> None:
    """`b.gc()` keeps accepted .0 blobs alive until the layer is freshly re-run (`reuse=False`) or dropped."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("a original", encoding="utf-8")
    extract = _make_extract_tool()

    with laceleaf.open(tmp_path / "bucket1", create=True) as b:
        b.sync_folder("docs", src)
        orig_blob = _scalar(b, "SELECT blob FROM docs")
        b["docs"].run(extract, into="quotes")
        cite_ref = b["quotes"].rows()[0]["cite"][0].ref

        (src / "a.txt").write_text("a edited", encoding="utf-8")
        b.sync_folder("docs", src)
        b.accept_changes("quotes")

        b.gc()
        assert (b.path / "blobs" / orig_blob).is_file()
        assert b.read(cite_ref).quote == "a original"

        b["docs"].run(extract, into="quotes", reuse=False)
    with laceleaf.open(tmp_path / "bucket1") as b:
        assert (b.path / "blobs" / orig_blob).is_file()
        assert b.gc().blobs >= 1
        assert not (b.path / "blobs" / orig_blob).exists()

    (src / "a.txt").write_text("a original", encoding="utf-8")
    with laceleaf.open(tmp_path / "bucket2", create=True) as b:
        b.sync_folder("docs", src)
        orig_blob = _scalar(b, "SELECT blob FROM docs")
        b["docs"].run(extract, into="quotes")

        (src / "a.txt").write_text("a edited", encoding="utf-8")
        b.sync_folder("docs", src)
        b.accept_changes("quotes")
        b.gc()
        assert (b.path / "blobs" / orig_blob).is_file()

        b.drop("quotes")
    with laceleaf.open(tmp_path / "bucket2") as b:
        assert (b.path / "blobs" / orig_blob).is_file()
        assert b.gc().blobs >= 1
        assert not (b.path / "blobs" / orig_blob).exists()


def test_accept_changes_downstream_layer_and_chained_citations(tmp_path: Path) -> None:
    """Accepting changes on `quotes` keeps downstream `summaries` settled with 0 tool calls and live citation chains."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("a original", encoding="utf-8")
    extract = _make_extract_tool()
    summary_calls = 0

    @laceleaf.tool(columns={"summary": str})
    def summarize(row: laceleaf.Row) -> dict[str, Any]:
        nonlocal summary_calls
        summary_calls += 1
        val = str(row["value"])
        return {"summary": f"sum:{val}", "cite": row.cite(val, field="value")}

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("docs", src)
        b["docs"].run(extract, into="quotes")
        b["quotes"].run(summarize, into="summaries")
        assert summary_calls == 1

        (src / "a.txt").write_text("a edited", encoding="utf-8")
        b.sync_folder("docs", src)
        assert _states(b, "quotes") == ["out_of_date"]

        b.accept_changes("quotes")
        assert _states(b, "quotes") == ["done"]
        assert _states(b, "summaries") == ["done"]

        summary_calls = 0
        res = b["quotes"].run(summarize, into="summaries")
        assert (res.summary.reused, res.summary.processed, summary_calls) == (1, 0, 0)

        sum_rows = b["summaries"].rows()
        assert len(sum_rows) == 1
        sum_cite = sum_rows[0]["cite"][0]
        assert sum_cite.file == "a.txt"
        chain = sum_cite.chain()
        assert len(chain) == 2
        assert (chain[0].quote, chain[1].quote, chain[1].file) == ("a original", "a original", "a.txt")

        pub_cites = {str(r[0]) for r in b.sql("SELECT cite FROM citations").fetchall()}
        assert {sum_cite.ref, chain[1].ref} <= pub_cites


def test_accept_changes_nothing_found_carry_forward(tmp_path: Path) -> None:
    """`nothing_found` units (0 output rows) carry forward cleanly and reuse with 0 tool calls."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "empty.txt").write_text("nothing interesting", encoding="utf-8")
    calls = 0

    @laceleaf.tool(columns={"hit": str})
    def find_secret(file: laceleaf.File) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if "SECRET" in file.text():
            return [{"hit": "SECRET", "cite": file.cite("SECRET")}]
        return []

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("docs", src)
        b["docs"].run(find_secret, into="hits")
        assert (calls, _states(b, "hits")) == (1, ["nothing_found"])

        (src / "empty.txt").write_text("still edited text", encoding="utf-8")
        b.sync_folder("docs", src)
        assert _states(b, "hits") == ["out_of_date"]

        assert b.accept_changes("hits").accepted == 1
        assert _states(b, "hits") == ["nothing_found"]

        calls = 0
        res = b["docs"].run(find_secret, into="hits")
        assert (res.summary.reused, res.summary.processed, calls) == (1, 0, 0)
        assert b["hits"].rows() == []


def test_accept_changes_recipe_stage_and_redefined_rejected(tmp_path: Path) -> None:
    """Recipe stages work when published == current, respect project files, and reject unrefreshed/redefined stages."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("a original", encoding="utf-8")
    (src / "b.txt").write_text("b original", encoding="utf-8")
    calls = 0

    @laceleaf.tool(columns={"value": str})
    def extract_v1(file: laceleaf.File) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        txt = file.text().strip()
        return {"value": txt, "cite": file.cite(txt)}

    @laceleaf.tool(columns={"value": str})
    def extract_v2(file: laceleaf.File) -> dict[str, Any]:
        txt = file.text().strip().upper()
        return {"value": txt, "cite": file.cite(file.text().strip())}

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("docs", src)
        b.define("stage", extract_v1, over="docs")

        with pytest.raises(laceleaf.LaceleafError) as unref_exc:
            b.accept_changes("stage")
        assert unref_exc.value.code == "invalid_argument"

        b.refresh("stage")
        assert calls == 2

        desk = b.project("desk", files="SELECT 'a.txt' AS file")
        desk.define("stage", extract_v1, over="docs")
        b.refresh("desk.stage")

        (src / "a.txt").write_text("a edited", encoding="utf-8")
        (src / "b.txt").write_text("b edited", encoding="utf-8")
        b.sync_folder("docs", src)

        proj_acc = b.accept_changes("desk.stage")
        assert (proj_acc.layer, proj_acc.accepted, proj_acc.files) == ("desk.stage", 1, ("a.txt",))

        root_acc = b.accept_changes("stage")
        assert (root_acc.layer, root_acc.accepted, root_acc.files) == ("stage", 1, ("b.txt",))

        calls = 0
        refreshed = b.refresh("stage")
        assert (refreshed["stage"].summary.processed, calls) == (0, 0)

        b.define("stage", extract_v2, over="docs")
        with pytest.raises(laceleaf.LaceleafError) as redef_exc:
            b.accept_changes("stage")
        assert redef_exc.value.code == "invalid_argument"


def test_accept_changes_chained_acceptances(tmp_path: Path) -> None:
    """Chained acceptances (1.0 -> 1.1 -> 1.2) keep the original .0 citation live and .0 blob protected."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("a original", encoding="utf-8")
    extract = _make_extract_tool()

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("docs", src)
        orig_blob = _scalar(b, "SELECT blob FROM docs")
        b["docs"].run(extract, into="quotes")
        orig_cite = b["quotes"].rows()[0]["cite"][0].ref

        (src / "a.txt").write_text("a v1", encoding="utf-8")
        b.sync_folder("docs", src)
        assert b.accept_changes("quotes").accepted == 1
        assert b.read(orig_cite).quote == "a original"

        (src / "a.txt").write_text("a v2", encoding="utf-8")
        b.sync_folder("docs", src)
        assert _states(b, "quotes") == ["out_of_date"]
        _assert_gone(b, orig_cite)

        assert b.accept_changes("quotes").accepted == 1
        assert _states(b, "quotes") == ["done"]
        assert b.read(orig_cite).quote == "a original"
        assert orig_cite in {str(r[0]) for r in b.sql("SELECT cite FROM citations").fetchall()}

        b.gc()
        assert (b.path / "blobs" / orig_blob).is_file()
        assert b.read(orig_cite).quote == "a original"


def test_accept_changes_units_reason_noop_and_tool_change_not_hidden(tmp_path: Path) -> None:
    """`units=` scoping, `reason=` message, no-op revision invariance, and tool-change visibility."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("a original", encoding="utf-8")
    (src / "b.txt").write_text("b original", encoding="utf-8")
    extract = _make_extract_tool()

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("docs", src)
        b["docs"].run(extract, into="quotes")

        (src / "a.txt").write_text("a edited", encoding="utf-8")
        (src / "b.txt").write_text("b edited", encoding="utf-8")
        b.sync_folder("docs", src)

        a_new_ref = _scalar(b, "SELECT unit_ref FROM docs WHERE file = 'a.txt'")
        s = b.accept_changes("quotes", units=[a_new_ref], reason="formatting only")
        assert (s.accepted, s.units, s.files) == (1, (a_new_ref,), ("a.txt",))

        msg = _scalar(b, "SELECT message FROM quotes_status WHERE unit_ref = ?", [a_new_ref])
        assert "accepted from" in msg and "formatting only" in msg

        rev_before = b.catalog.head_revision()
        noop = b.accept_changes("quotes", files=["a.txt"])
        assert noop == laceleaf.AcceptSummary(layer="quotes", accepted=0, units=(), files=())
        assert b.catalog.head_revision() == rev_before

        @laceleaf.tool(columns={"value": str})
        def extract_changed(file: laceleaf.File) -> dict[str, Any]:
            txt = file.text().strip()
            return {"value": f"v2:{txt}", "cite": file.cite(txt)}

        plan = b.plan(extract_changed, over="docs", into="quotes")
        assert isinstance(plan, Plan)
        assert plan.to_run == 2


def test_accept_changes_validation_and_access_checks(tmp_path: Path) -> None:
    """Missing/non-derived/selection layers, invalid arguments, snapshot read-only, and closed buckets are rejected."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("a original", encoding="utf-8")
    extract = _make_extract_tool()

    @laceleaf.tool(columns={"n": int}, input="selection")
    def count_all(selection: Any) -> dict[str, Any]:
        return {"n": len(list(selection))}

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("docs", src)
        b.add_table("items", pa.table({"id": [1], "txt": ["hello"]}), key="id")
        b.save_view("docs_view", "SELECT * FROM docs")
        b["docs"].run(extract, into="quotes")
        b.run(count_all, over="docs", into="whole_counts")

        with pytest.raises(laceleaf.LaceleafError) as e:
            b.accept_changes("missing_layer")
        assert e.value.code == "unknown_name"

        for bad_layer in ("items", "docs", "docs_view", "whole_counts"):
            with pytest.raises(laceleaf.LaceleafError) as e:
                b.accept_changes(bad_layer)
            assert e.value.code == "invalid_argument"

        bad_calls: list[dict[str, Any]] = [
            {"layer": ""},
            {"layer": 123},
            {"layer": "quotes", "files": ""},
            {"layer": "quotes", "files": [123]},
            {"layer": "quotes", "units": ""},
            {"layer": "quotes", "units": [None]},
            {"layer": "quotes", "reason": 42},
        ]
        for kwargs in bad_calls:
            with pytest.raises(laceleaf.LaceleafError) as e:
                b.accept_changes(**kwargs)
            assert e.value.code == "invalid_argument"

        b.snapshot("snap1")
        root = b.core.root

    with laceleaf.open(root, snapshot="snap1") as ro:
        with pytest.raises(laceleaf.LaceleafError) as ro_exc:
            ro.accept_changes("quotes")
        assert ro_exc.value.code == "read_only"

    closed_b = laceleaf.open(root)
    closed_b.close()
    with pytest.raises(laceleaf.LaceleafError) as closed_exc:
        closed_b.accept_changes("quotes")
    assert closed_exc.value.code == "closed"


def test_accept_files_separately_across_two_revisions(tmp_path: Path) -> None:
    """Accepting `a.txt` first across a second edit keeps `b.txt`'s historical record for its later acceptance,
    while `b.read()` still treats `b.txt`'s original citation as `gone` until `b.txt` is accepted."""
    src = tmp_path / "inputs"
    src.mkdir()
    extract = _make_extract_tool()

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        original: dict[str, str] = {}
        for version in range(3):
            for name in ("a", "b"):
                (src / f"{name}.txt").write_text(f"{name} version {version}", encoding="utf-8")
            b.sync_folder("docs", src)
            if version == 0:
                b["docs"].run(extract, into="quotes")
                original = {r["value"]: r["cite"][0].ref for r in b["quotes"].rows()}
            else:
                assert b.accept_changes("quotes", files="a.txt").accepted == 1
                assert b.read(original["a version 0"]).quote == "a version 0"
                with pytest.raises(laceleaf.LaceleafError) as exc:
                    b.read(original["b version 0"])
                assert exc.value.code == "gone"
                assert b.accept_changes("quotes", files="b.txt").accepted == 1
        for quote, ref in original.items():
            assert b.read(ref).quote == quote
