"""Tests verifying that SQL `main.citations` exposes only current, readable citations."""
from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf


def _sql_cites(b: laceleaf.Bucket) -> set[str]:
    return {str(r[0]) for r in b.sql("SELECT cite FROM citations").fetchall()}


def _assert_all_sql_cites_readable(b: laceleaf.Bucket) -> set[str]:
    cites = _sql_cites(b)
    for ref in cites:
        b.read(ref)
    return cites


def test_sql_citations_excludes_edited_removed_and_deleted_input_citations(tmp_path: Path) -> None:
    """Edited results, removed results, and deleted/edited inputs drop superseded rows from `main.citations`."""
    bdir = tmp_path / "cites_bucket"
    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha municipal contract filing."])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta transit budget filing."])

    mode = "v1"
    drop_d2 = False

    @laceleaf.tool(columns={"finding": str}, tag=lambda _s: f"{mode}:{drop_d2}")
    def extract_findings(row: laceleaf.Row):
        if drop_d2 and row["id"] == "d2":
            return []
        needle = "alpha" if mode == "v1" else "signal"
        return {
            "finding": f"{mode}:{row['id']}",
            "cite": [
                row.cite(needle, field="text", label="primary"),
                row.cite(f"{row['id'][1]}", field="id", label="row_id"),
            ],
        }

    @laceleaf.tool(columns={"summary": str})
    def cite_page(page: laceleaf.Page):
        return {"summary": page.text()[:20], "cite": page.cite()}

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def emit_note(row: laceleaf.Row):
        return {
            "doc": row.new_document(
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde",
                name=f"{row['id']}.png",
                cite=row.cite("one", field="text", at=6),
            )
        }

    with laceleaf.open(bdir, create=True) as b:
        # Empty bucket has zero SQL citations.
        assert _sql_cites(b) == set()

        b.add_table(
            "docs",
            pa.table({
                "id": ["d1", "d2", "d3"],
                "text": [
                    "alpha one signal one",
                    "alpha two signal two",
                    "alpha three signal three",
                ],
            }),
            key="id",
        )
        b.add_files("pdfs", [pdf_a, pdf_b], root=tmp_path)

        b["docs"].run(extract_findings, into="findings", strict=True)
        b.pages("pdfs").run(cite_page, into="page_cites", strict=True)
        b["docs"].filter("id = 'd1'").run(emit_note, into="made_notes", strict=True)

        # Record a review referencing d1's first primary citation and save a view checking `citations`.
        c_d1_v1 = str(
            b.sql("SELECT cite FROM findings_evidence WHERE result_ref IN (SELECT unit_ref FROM findings WHERE id = 'd1') AND label = 'primary'").fetchone()[0]
        )
        c_d2_v1 = str(
            b.sql("SELECT cite FROM findings_evidence WHERE result_ref IN (SELECT unit_ref FROM findings WHERE id = 'd2') AND label = 'primary'").fetchone()[0]
        )
        c_d3_v1 = str(
            b.sql("SELECT cite FROM findings_evidence WHERE result_ref IN (SELECT unit_ref FROM findings WHERE id = 'd3') AND label = 'primary'").fetchone()[0]
        )
        c_pdf_a = str(b.sql("SELECT cite[1] FROM page_cites WHERE file = 'a.pdf'").fetchone()[0])
        c_pdf_b = str(b.sql("SELECT cite[1] FROM page_cites WHERE file = 'b.pdf'").fetchone()[0])
        c_made = str(b.sql('SELECT cite FROM "made_notes.doc"').fetchone()[0])

        b.add_table("reviews", [{"id": "d1", "reviewed_cite": c_d1_v1}], key="id")
        b.save_view(
            "review_status",
            "SELECT r.id, (r.reviewed_cite IN (SELECT cite FROM citations)) AS is_current FROM reviews r",
        )

        initial = _assert_all_sql_cites_readable(b)
        assert {c_d1_v1, c_d2_v1, c_d3_v1, c_pdf_a, c_pdf_b, c_made}.issubset(initial)
        assert b.sql("SELECT is_current FROM review_status WHERE id = 'd1'").fetchone() == (True,)

        # 1. Edited result (overwrite=True): old citations vanish from SQL and raise `gone`; new ones appear.
        mode = "v2"
        b["docs"].run(extract_findings, into="findings", strict=True)
        c_d1_v2 = str(
            b.sql("SELECT cite FROM findings_evidence WHERE result_ref IN (SELECT unit_ref FROM findings WHERE id = 'd1') AND label = 'primary'").fetchone()[0]
        )
        c_d2_v2 = str(
            b.sql("SELECT cite FROM findings_evidence WHERE result_ref IN (SELECT unit_ref FROM findings WHERE id = 'd2') AND label = 'primary'").fetchone()[0]
        )
        c_d3_v2 = str(
            b.sql("SELECT cite FROM findings_evidence WHERE result_ref IN (SELECT unit_ref FROM findings WHERE id = 'd3') AND label = 'primary'").fetchone()[0]
        )
        assert c_d1_v2 != c_d1_v1

        after_edit = _assert_all_sql_cites_readable(b)
        assert c_d1_v1 not in after_edit
        assert c_d2_v1 not in after_edit
        assert c_d3_v1 not in after_edit
        assert {c_d1_v2, c_d2_v2, c_d3_v2, c_made}.issubset(after_edit)
        assert b.sql("SELECT is_current FROM review_status WHERE id = 'd1'").fetchone() == (False,)
        with pytest.raises(laceleaf.LaceleafError) as exc_gone:
            b.read(c_d1_v1)
        assert exc_gone.value.code == "gone"

        # 2. Removed result (rerun returns [] for d2): d2's citation disappears immediately.
        drop_d2 = True
        b["docs"].run(extract_findings, into="findings", strict=True)
        after_remove = _assert_all_sql_cites_readable(b)
        assert c_d2_v2 not in after_remove
        assert {c_d1_v2, c_d3_v2, c_made}.issubset(after_remove)
        with pytest.raises(laceleaf.LaceleafError) as exc_removed:
            b.read(c_d2_v2)
        assert exc_removed.value.code == "gone"

        # 3. Deleted inputs (table row d3 + PDF file a.pdf): their citations disappear immediately.
        b.delete_rows("docs", ["d3"])
        b.drop_files("pdfs", ["a.pdf"])
        after_delete = _assert_all_sql_cites_readable(b)
        assert c_d3_v2 not in after_delete
        assert c_pdf_a not in after_delete
        assert {c_d1_v2, c_pdf_b, c_made}.issubset(after_delete)

        # 4. Dropping a layer removes its made-document citation too.
        b.drop("made_notes")
        after_drop = _assert_all_sql_cites_readable(b)
        assert c_made not in after_drop
        assert {c_d1_v2, c_pdf_b}.issubset(after_drop)

    # Reopen bucket: SQL `citations` and saved view remain exact across reopen.
    with laceleaf.open(bdir) as b2:
        reopened = _assert_all_sql_cites_readable(b2)
        assert c_d1_v1 not in reopened
        assert c_d2_v2 not in reopened
        assert c_d3_v2 not in reopened
        assert c_pdf_a not in reopened
        assert c_made not in reopened
        assert {c_d1_v2, c_pdf_b}.issubset(reopened)
        assert b2.sql("SELECT is_current FROM review_status WHERE id = 'd1'").fetchone() == (False,)


@pytest.mark.parametrize("layer_on_layer", [False, True])   # a layer over a layer builds `citations` with other SQL
def test_sql_citations_drops_deleted_reference_or_whole_set_target_before_rerun(tmp_path: Path, layer_on_layer: bool) -> None:
    """A whole-set or reference citation pointing to a deleted/edited input disappears from `main.citations` before rerun."""
    bdir = tmp_path / "ref_cites_bucket"

    @laceleaf.tool(columns={"pair": str})
    def link_contract(row: laceleaf.Row):
        refs = list(row.reference_rows("contracts"))
        return {
            "pair": f"{row['id']}:{refs[0]['id']}",
            "cite": refs[0].cite(field="vendor"),
        }

    @laceleaf.tool(columns={"winner": str}, input="selection")
    def pick_first(selection: laceleaf.Selection):
        rows = list(selection)
        return [{"winner": rows[0]["id"], "cite": rows[0].cite(field="vendor")}]

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("payments", [{"id": "p1", "vendor": "Acme"}], key="id")
        b.add_table("contracts", [{"id": "c1", "vendor": "Acme"}, {"id": "c2", "vendor": "Beta"}], key="id")

        b["payments"].run(link_contract, into="links", reference={"contracts": ("vendor", "vendor")}, strict=True)
        b["contracts"].run(pick_first, into="top_contract", strict=True)
        if layer_on_layer:
            b["links"].run(laceleaf.tool(columns={"n": int})(lambda row: {"n": len(row["pair"])}), into="lengths", strict=True)

        c_link = str(b.sql("SELECT cite[1] FROM links").fetchone()[0])
        c_whole = str(b.sql("SELECT cite[1] FROM top_contract").fetchone()[0])
        assert {c_link, c_whole}.issubset(_assert_all_sql_cites_readable(b))

        # Edit/delete c1 in `contracts` WITHOUT rerunning `links` or `top_contract` yet!
        b.delete_rows("contracts", ["c1"])
        after = _assert_all_sql_cites_readable(b)
        assert c_link not in after
        assert c_whole not in after
        with pytest.raises(laceleaf.LaceleafError) as exc1:
            b.read(c_link)
        assert exc1.value.code == "gone"
        with pytest.raises(laceleaf.LaceleafError) as exc2:
            b.read(c_whole)
        assert exc2.value.code == "gone"


def test_saved_view_over_citations_invalidates_downstream_reference_and_reopens(tmp_path: Path) -> None:
    """Codex #3840: a layer with reference='view_over_citations' recomputes on input delete/edit and reopens cleanly."""
    bdir = tmp_path / "view_ref_cites"

    @laceleaf.tool(columns={"n": int})
    def collect(row: laceleaf.Row):
        return {"n": 1, "cite": row.cite(field="value")}

    @laceleaf.tool(columns={"n": int})
    def count_quotes(row: laceleaf.Row):
        return {"n": len(row.reference["current_quotes"].fetchall())}

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("notes", [{"id": 1, "value": "Example"}], key="id")
        b["notes"].run(collect, into="source_notes", strict=True)
        b.save_view("current_quotes", "SELECT cite, quote FROM citations")
        b.add_table("dashboard", [{"id": 1}], key="id")

        r1 = b["dashboard"].run(count_quotes, reference="current_quotes", into="counts", strict=True)
        assert (r1.summary.processed, r1.summary.reused) == (1, 0)
        assert b.sql("SELECT n FROM counts").fetchall() == [(1,)]

        # Unchanged rerun reuses.
        r_same = b["dashboard"].run(count_quotes, reference="current_quotes", into="counts", strict=True)
        assert (r_same.summary.processed, r_same.summary.reused) == (0, 1)

        # Delete the cited notes row -> status marks out_of_date, rerun recomputes to 0.
        b.delete_rows("notes", [1])
        assert b.sql("SELECT count(*) FROM current_quotes").fetchone() == (0,)
        assert b.sql("SELECT state FROM counts_status").fetchall() == [("out_of_date",)]
        r2 = b["dashboard"].run(count_quotes, reference="current_quotes", into="counts", strict=True)
        assert (r2.summary.processed, r2.summary.reused) == (1, 0)
        assert b.sql("SELECT n FROM counts").fetchall() == [(0,)]

    # Reopen bucket: counts and counts_status bind cleanly after main.citations exists.
    with laceleaf.open(bdir) as b2:
        assert b2.sql("SELECT n FROM counts").fetchall() == [(0,)]
        assert b2.sql("SELECT state FROM counts_status").fetchall() == [("done",)]


def test_citation_sql_macros_preserve_stored_citations_on_layer_named_unit(tmp_path: Path) -> None:
    """SQL citation macros and `_laceleaf.cite_pages` distinguish stored `unit:...#...` citations from synthetic `unit:` refs."""
    import duckdb

    from laceleaf.citations.sql import _CITE_PAGES, install_citation_macros

    con = duckdb.connect()
    try:
        install_citation_macros(con)
        con.execute(f"CREATE OR REPLACE VIEW {_CITE_PAGES} AS SELECT 'unit:1.0'::VARCHAR AS unit_ref, 7::BIGINT AS page")

        cases = [
            # (ref, expected_file_ref, expected_page_of, expected_chunk_parent, expected_cite_page)
            ("unit:1.0#unit~834bb388", "unit:1.0", None, None, 7),
            ("unit:1p1.0#unit~834bb388", "unit:1.0", 1, None, 1),
            ("unit:unit:1.0", "unit:1.0", None, None, 7),
            ("unit:unit:1p2.0", "unit:1.0", 2, None, 2),
            ("unit:docs:1p2.0", "docs:1.0", 2, None, 2),
            ("unit:1~body:0-5.0#0-5~834bb388", None, None, "unit:1.0", None),
            ("unit:unit:1~body:0-5.0", None, None, "unit:1.0", None),
            (None, None, None, None, None),
        ]
        for ref, exp_file, exp_page, exp_chunk, exp_cite_page in cases:
            row = con.execute(
                "SELECT file_ref($1), page_of($1), chunk_parent($1), cite_page($1)",
                [ref],
            ).fetchone()
            assert row == (exp_file, exp_page, exp_chunk, exp_cite_page), f"failed for {ref!r}: got {row!r}"

        # Also verify correlated column evaluation (not just constant parameters).
        con.execute("CREATE TEMP TABLE refs(idx INT, ref VARCHAR)")
        con.executemany("INSERT INTO refs VALUES (?, ?)", [(i, c[0]) for i, c in enumerate(cases)])
        rows = con.execute(
            "SELECT file_ref(ref), page_of(ref), chunk_parent(ref), cite_page(ref) FROM refs ORDER BY idx"
        ).fetchall()
        assert rows == [c[1:] for c in cases]
    finally:
        con.close()

    # End-to-end propagation through a real layer named `unit` citing a PDF page.
    pdf = make_pdf(tmp_path / "p.pdf", ["Page one.", "Page two."])

    @laceleaf.tool(columns={"excerpt": str})
    def take_page(page: laceleaf.Page):
        if page.number != 2:
            return []
        return {"excerpt": page.text(), "cite": page.cite()}

    @laceleaf.tool(columns={"note": str})
    def cite_unit_row(row: laceleaf.Row):
        return {"note": row["excerpt"], "cite": row.cite(field="excerpt")}

    with laceleaf.open(tmp_path / "unit_layer_bucket", create=True) as b:
        b.add_files("pdfs", [pdf], root=tmp_path)
        b.pages("pdfs").run(take_page, into="unit", strict=True)
        b["unit"].run(cite_unit_row, into="downstream", strict=True)

        stored_cite = str(b.sql("SELECT cite[1] FROM downstream").fetchone()[0])
        assert stored_cite.startswith("unit:") and "#" in stored_cite
        assert b.sql(
            "SELECT file_ref(cite), page_of(cite), cite_page(cite) FROM downstream"
        ).fetchone() == (stored_cite.split("#", 1)[0], None, 2)


def test_a_saved_citation_cannot_be_reused_after_its_row_is_deleted(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "body": "hello there"}], key="id")
        cite = b.cite(b.sql("SELECT unit_ref FROM docs").fetchone()[0], "hello", field="body")
        b.add_table("first", [{"id": 1, "cite": cite}], key="id", types={"cite": laceleaf.Citation})
    with laceleaf.open(tmp_path / "b") as b:
        b.delete_rows("docs", [1])
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.add_table("second", [{"id": 1, "cite": cite.ref}], key="id", types={"cite": laceleaf.Citation})
        assert exc.value.code == "citation_mismatch"
