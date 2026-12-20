"""What a citation covers by default: the one text column a quote is looked up in, the OCR row behind a scanned page, and
no citation at all for a result whose tool gives none."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf, make_wav

import laceleaf
import laceleaf_tools
from laceleaf.errors import LaceleafError
from laceleaf.units import Row, Shape


def test_row_cite_omits_field_only_for_single_text_column_schema(b: laceleaf.Bucket) -> None:
    b.add_table(
        "single_text",
        pa.table({
            "id": pa.array([1, 2], type=pa.int64()),
            "amount": pa.array([50.0, 75.5], type=pa.float64()),
            "paid": pa.array([True, False], type=pa.bool_()),
            "body": pa.array(["Paid to Acme LLC on May 1", "Repeat Repeat phrase"], type=pa.string()),
        }),
        key="id",
    )

    @laceleaf.tool(columns={"kind": str})
    def cite_variants(row: laceleaf.Row) -> list[dict[str, Any]]:
        if row["id"] == 1:
            return [
                {"key": "quote", "kind": "quote", "cite": row.cite("Acme LLC")},
                {"key": "span", "kind": "span", "cite": row.cite(start=0, end=4)},
                {"key": "whole", "kind": "whole", "cite": row.cite()},
            ]
        return [{"key": "at", "kind": "at", "cite": row.cite("Repeat", at=7)}]

    res = b["single_text"].run(cite_variants, into="single_cites")
    assert res.summary.failed == 0
    assert res.summary.with_results == 2

    by_kind = dict(b.sql("SELECT kind, cite FROM single_cites").fetchall())
    c_quote = b.read(by_kind["quote"])
    assert isinstance(c_quote.location, laceleaf.TextSpan)
    assert (c_quote.field, c_quote.quote, c_quote.start, c_quote.end) == ("body", "Acme LLC", 8, 16)

    c_span = b.read(by_kind["span"])
    assert (c_span.field, c_span.quote, c_span.start, c_span.end) == ("body", "Paid", 0, 4)

    c_whole = b.read(by_kind["whole"])
    assert (c_whole.field, c_whole.quote) == ("body", "Paid to Acme LLC on May 1")

    c_at = b.read(by_kind["at"])
    assert (c_at.field, c_at.quote, c_at.start, c_at.end) == ("body", "Repeat", 7, 13)

    # Also works on a downstream layer row that has literally 1 text column (system cols excluded).
    @laceleaf.tool(columns={"score": int, "summary": str})
    def make_one_text_layer(row: laceleaf.Row) -> dict[str, Any]:
        return {"score": int(row["id"]), "summary": f"Note: {row['body']}"}

    b["single_text"].run(make_one_text_layer, into="one_text_layer")

    @laceleaf.tool(columns={"tag": str})
    def cite_from_layer(row: laceleaf.Row) -> dict[str, Any]:
        return {"tag": "ok", "cite": row.cite("Note:")}

    s_layer = b["one_text_layer"].run(cite_from_layer, into="from_layer").summary
    assert s_layer.failed == 0 and s_layer.with_results == 2
    layer_cites = b["from_layer"].citations()
    assert len(layer_cites) == 2
    assert all(c.field == "summary" and c.quote == "Note:" for c in layer_cites)


def test_row_cite_rejects_omitted_field_for_multi_text_even_when_other_is_null(b: laceleaf.Bucket) -> None:
    # Row 1 has title=None, body="Acme LLC" — schema STILL has 2 text columns, so field= is required!
    b.add_table(
        "two_text",
        pa.table({
            "id": pa.array([1, 2], type=pa.int64()),
            "title": pa.array([None, "Header"], type=pa.string()),
            "body": pa.array(["Acme LLC", "Beta Corp"], type=pa.string()),
        }),
        key="id",
    )

    @laceleaf.tool(columns={"hit": str})
    def omit_field(row: laceleaf.Row) -> dict[str, Any]:
        return {"hit": "x", "cite": row.cite("Acme LLC")}

    s_fail = b["two_text"].run(omit_field, into="two_text_fail").summary
    assert s_fail.failed == 2
    codes_and_msgs = b.sql("SELECT code, message FROM two_text_fail_status").fetchall()
    assert all(code == "citation_mismatch" for code, _ in codes_and_msgs)
    assert all("title" in msg and "body" in msg for _, msg in codes_and_msgs)

    # Explicit field= continues to work on multi-text-column rows.
    @laceleaf.tool(columns={"hit": str})
    def explicit_field(row: laceleaf.Row) -> dict[str, Any]:
        return {"hit": "ok", "cite": row.cite(row["body"], field="body")}

    s_ok = b["two_text"].run(explicit_field, into="two_text_ok").summary
    assert s_ok.failed == 0 and s_ok.with_results == 2


def test_row_cite_rejects_zero_text_columns_and_file_keyed_layer_requires_field(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    # 0 text columns: omit field= fails with citation_mismatch; explicit field="id" still works.
    b.add_table(
        "numeric_only",
        pa.table({
            "id": pa.array([101], type=pa.int64()),
            "amount": pa.array([42.5], type=pa.float64()),
            "active": pa.array([True], type=pa.bool_()),
        }),
        key="id",
    )

    @laceleaf.tool(columns={"v": str})
    def omit_on_numeric(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": "x", "cite": row.cite("101")}

    s_num_fail = b["numeric_only"].run(omit_on_numeric, into="num_fail").summary
    assert s_num_fail.failed == 1
    assert b.sql("SELECT code FROM num_fail_status").fetchone() == ("citation_mismatch",)

    @laceleaf.tool(columns={"v": str})
    def explicit_on_numeric(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": "ok", "cite": row.cite("101", field="id")}

    assert b["numeric_only"].run(explicit_on_numeric, into="num_ok").summary.with_results == 1

    # File-derived layer carries `file` (inherited source key, excluded from auto-inference) + `text` (1 non-key text col)
    # -> row.cite(quote) infers `text`; a layer with >1 non-key text columns (`text`, `method`) still requires field=.
    pdf = make_pdf(tmp_path / "memo.pdf", ["Acme LLC contract"])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"text": str})
    def ocr_page(page: laceleaf.Page) -> dict[str, Any]:
        return {"text": page.text(), "cite": page.cite()}

    b.pages("pdfs").run(ocr_page, into="ocr")

    @laceleaf.tool(columns={"org": str})
    def omit_on_ocr(row: laceleaf.Row) -> dict[str, Any]:
        return {"org": "Acme", "cite": row.cite("Acme LLC")}

    s_ocr_ok = b["ocr"].run(omit_on_ocr, into="ocr_inferred").summary
    assert s_ocr_ok.failed == 0 and s_ocr_ok.with_results == 1
    assert b["ocr_inferred"].citations()[0].field == "text"

    @laceleaf.tool(columns={"text": str, "method": str})
    def ocr_page_with_method(page: laceleaf.Page) -> dict[str, Any]:
        return {"text": page.text(), "method": "pdfium", "cite": page.cite()}

    b.pages("pdfs").run(ocr_page_with_method, into="ocr_multi")
    s_ocr_fail = b["ocr_multi"].run(omit_on_ocr, into="ocr_fail").summary
    assert s_ocr_fail.failed == 1
    code, msg = b.sql("SELECT code, message FROM ocr_fail_status").fetchone()
    assert code == "citation_mismatch"
    assert "text" in msg and "method" in msg


def test_row_cite_reference_rows_and_standalone_shape(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}], key="id")
    b.add_table(
        "lookup_one",
        pa.table({"id": pa.array([10], type=pa.int64()), "note": pa.array(["Reference text"], type=pa.string())}),
        key="id",
    )
    b.add_table(
        "lookup_two",
        pa.table({
            "id": pa.array([10, 11], type=pa.int64()),
            "a": pa.array([None, "Other"], type=pa.string()),
            "b": pa.array(["Reference text", "Second text"], type=pa.string()),
        }),
        key="id",
    )

    @laceleaf.tool(columns={"ok": bool})
    def cite_ref_one(row: laceleaf.Row) -> dict[str, Any]:
        ref_row = row.reference_rows("lookup_one")[0]
        return {"ok": True, "cite": ref_row.cite("Reference")}

    s1 = b["items"].run(cite_ref_one, into="ref_one_out", reference="lookup_one").summary
    assert s1.failed == 0 and s1.with_results == 1
    assert b["ref_one_out"].citations()[0].field == "note"

    @laceleaf.tool(columns={"ok": bool})
    def cite_ref_two(row: laceleaf.Row) -> dict[str, Any]:
        ref_row = row.reference_rows("lookup_two")[0]
        return {"ok": True, "cite": ref_row.cite("Reference")}

    s2 = b["items"].run(cite_ref_two, into="ref_two_out", reference="lookup_two").summary
    assert s2.failed == 1
    assert b.sql("SELECT code FROM ref_two_out_status").fetchone() == ("citation_mismatch",)

    # Standalone Row constructed directly in unit tests without explicit text_fields still works cleanly.
    row = Row.__new__(Row)
    row.ref = "t:1.0"
    row._shape = Shape("t", ["id", "body"])
    row._values = (1, "hello world")
    c = row.cite("hello")
    assert c.field == "body" and c.quote == "hello"


def test_omitted_cite_zero_storage_and_on_demand_fallback_for_table_and_files(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    # (a) Table rows
    b.add_table(
        "notes",
        [
            {"id": 1, "body": "alpha one"},
            {"id": 2, "body": "bravo two three"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"words": int})
    def count_words(row: laceleaf.Row) -> dict[str, Any]:
        return {"words": len(str(row["body"]).split())}

    b["notes"].run(count_words, into="note_counts")

    assert b.sql("SELECT count(*) FROM citations").fetchone() == (0,)
    assert b.sql("SELECT count(*) FROM note_counts_evidence").fetchone() == (0,)
    assert b["note_counts"].evidence.fetchall() == []
    assert b["note_counts"].evidence.citations() == []
    assert b.sql("SELECT count(*) FROM note_counts WHERE cite IS NOT NULL").fetchone() == (0,)

    # No fallback: a result whose tool supplied no cite has no citation, and reading writes nothing.
    uncited = b["note_counts"].order("id").citations()
    assert isinstance(uncited, laceleaf.CitationList)
    assert uncited == []
    assert b["note_counts"].show() is not None
    assert b["note_counts"].filter("words > 2").citations(limit=1) == []
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (0,)
    assert b.sql("SELECT count(*) FROM note_counts_evidence").fetchone() == (0,)

    # The same tool citing its whole row gets one citation per result, back to that source row.
    @laceleaf.tool(columns={"words": int})
    def count_words_cited(row: laceleaf.Row) -> dict[str, Any]:
        return {"words": len(str(row["body"]).split()), "cite": row.cite()}

    b["notes"].run(count_words_cited, into="cited_counts")
    cites = b["cited_counts"].order("id").citations()
    assert isinstance(cites, laceleaf.CitationList)
    assert len(cites) == 2
    expected_refs = [r[0] for r in b.sql("SELECT unit_ref FROM notes ORDER BY id").fetchall()]
    assert [c.unit_ref for c in cites] == expected_refs
    assert all(c.found_in == "notes" and isinstance(c.location, laceleaf.TextSpan) for c in cites)
    assert [c.quote for c in cites] == ["alpha one", "bravo two three"]
    assert all(c.show() is not None and "notes" in str(c.show()) and repr(c) for c in cites)
    assert b["cited_counts"].show() is not None
    assert b.sql("SELECT count(*) FROM cited_counts_evidence").fetchone() == (2,)

    # Filter + limit + projection without input_unit_ref
    filtered = b["cited_counts"].filter("words > 2").citations(limit=1)
    assert len(filtered) == 1 and filtered[0].unit_ref == expected_refs[1]
    assert b["cited_counts"].citations(limit=0) == []
    projected = b["cited_counts"].order("id").project("unit_ref, words").citations(limit=1)
    assert len(projected) == 1 and projected[0].unit_ref == expected_refs[0]

    # (b) Imported PDF + text files
    pdf = make_pdf(tmp_path / "report.pdf", ["Page one text", "Page two text"])
    txt = tmp_path / "memo.txt"
    txt.write_text("plain note text", encoding="utf-8")
    b.add_files("docs", [pdf, txt])
    cites_before = b.sql("SELECT count(*) FROM citations").fetchone()

    @laceleaf.tool(columns={"size_hint": int})
    def inspect_file(f: laceleaf.File) -> dict[str, Any]:
        return {"size_hint": Path(f.path).stat().st_size}

    b["docs"].run(inspect_file, into="doc_sizes")
    assert b.sql("SELECT count(*) FROM citations").fetchone() == cites_before
    assert b.sql("SELECT count(*) FROM doc_sizes_evidence").fetchone() == (0,)
    assert b["doc_sizes"].evidence.citations() == []
    assert b["doc_sizes"].order("file").citations() == []

    @laceleaf.tool(columns={"size_hint": int})
    def inspect_file_cited(f: laceleaf.File) -> dict[str, Any]:
        return {"size_hint": Path(f.path).stat().st_size, "cite": f.cite()}

    b["docs"].run(inspect_file_cited, into="cited_sizes")
    doc_cites = b["cited_sizes"].order("file").citations()
    assert len(doc_cites) == 2
    assert [c.found_in for c in doc_cites] == ["memo.txt", "report.pdf"]
    assert all(isinstance(c.location, laceleaf.WholeFile) and c.path and Path(c.path).is_file() for c in doc_cites)
    assert all(c.show() is not None for c in doc_cites)


def test_omitted_cite_on_demand_fallback_for_pages_and_clips(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    # (c) PDF pages
    pdf = make_pdf(tmp_path / "minutes.pdf", ["Council agenda page 1", "Budget vote page 2"])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"chars": int})
    def page_chars(page: laceleaf.Page) -> dict[str, Any]:
        return {"chars": len(page.text())}

    b.pages("pdfs").run(page_chars, into="page_stats")
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (0,)
    assert b.sql("SELECT count(*) FROM page_stats_evidence").fetchone() == (0,)
    assert b["page_stats"].evidence.citations() == []
    assert b["page_stats"].order("page").citations() == []   # no fallback to the page
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (0,)

    @laceleaf.tool(columns={"chars": int})
    def page_chars_cited(page: laceleaf.Page) -> dict[str, Any]:
        return {"chars": len(page.text()), "cite": page.cite()}

    b.pages("pdfs").run(page_chars_cited, into="cited_pages")
    page_cites = b["cited_pages"].order("page").citations()
    assert len(page_cites) == 2
    assert [c.page for c in page_cites] == [1, 2]
    assert all(c.found_in == "minutes.pdf" and isinstance(c.location, laceleaf.TextSpan) for c in page_cites)
    assert page_cites[0].quote == "Council agenda page 1"
    img_path = page_cites[0].page_image()
    assert img_path.is_file()
    assert page_cites[0].show() is not None

    # (d) Media clips
    wav = make_wav(tmp_path / "hearing.wav", 2.5)
    b.add_files("audio", [wav])
    cites_before = b.sql("SELECT count(*) FROM citations").fetchone()

    @laceleaf.tool(columns={"dur": float})
    def clip_dur(clip: laceleaf.Clip) -> dict[str, Any]:
        return {"dur": clip.duration}

    b.clips("audio", seconds=1.0).run(clip_dur, into="clip_stats")
    assert b.sql("SELECT count(*) FROM citations").fetchone() == cites_before
    assert b.sql("SELECT count(*) FROM clip_stats_evidence").fetchone() == (0,)
    assert b["clip_stats"].order("clip_t0").citations() == []

    @laceleaf.tool(columns={"dur": float})
    def clip_dur_cited(clip: laceleaf.Clip) -> dict[str, Any]:
        return {"dur": clip.duration, "cite": clip.cite()}

    b.clips("audio", seconds=1.0).run(clip_dur_cited, into="cited_clips")
    clip_cites = b["cited_clips"].order("clip_t0").citations()
    assert len(clip_cites) == 3
    assert [
        (round(c.t0 if c.t0 is not None else -1.0, 2), round(c.t1 if c.t1 is not None else -1.0, 2))
        for c in clip_cites
    ] == [
        (0.0, 1.0),
        (1.0, 2.0),
        (2.0, 2.5),
    ]
    assert all(c.found_in == "hearing.wav" and isinstance(c.location, laceleaf.TimeRange) for c in clip_cites)
    assert all(c.path and Path(c.path).is_file() and c.show() is not None for c in clip_cites)


def test_omitted_cite_on_demand_fallback_for_upstream_layers(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    pdf = make_pdf(tmp_path / "minutes.pdf", ["Council agenda page 1", "Budget vote page 2"])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"chars": int})
    def page_chars(page: laceleaf.Page) -> dict[str, Any]:
        return {"chars": len(page.text())}

    b.pages("pdfs").run(page_chars, into="page_stats")

    # (e1) upstream layer WITHOUT cite -> downstream omits cite: no citation at either level.
    @laceleaf.tool(columns={"doubled": int})
    def double_chars(row: laceleaf.Row) -> dict[str, Any]:
        return {"doubled": int(row["chars"]) * 2}

    b["page_stats"].run(double_chars, into="page_stats_2")
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (0,)
    assert b["page_stats_2"].order("page").citations() == []

    # A downstream row citing the uncited upstream row points at that row and has no parent.
    @laceleaf.tool(columns={"doubled": int})
    def double_chars_cited(row: laceleaf.Row) -> dict[str, Any]:
        return {"doubled": int(row["chars"]) * 2, "cite": row.cite(field="chars")}

    b["page_stats"].run(double_chars_cited, into="page_stats_3")
    up_cites = b["page_stats_3"].order("page").citations()
    assert len(up_cites) == 2
    assert all(c.found_in == "page_stats" and c.field == "chars" and c.parent is None for c in up_cites)

    # (e2) upstream layer WITH explicit page cite -> downstream cites the upstream row -> parent chain & page_image() work.
    @laceleaf.tool(columns={"text": str})
    def ocr_with_cite(page: laceleaf.Page) -> dict[str, Any]:
        return {"text": page.text(), "cite": page.cite()}

    b.pages("pdfs").run(ocr_with_cite, into="ocr")
    cite_count_before = b.sql("SELECT count(*) FROM citations").fetchone()[0]

    @laceleaf.tool(columns={"words": int})
    def count_ocr(row: laceleaf.Row) -> dict[str, Any]:
        return {"words": len(str(row["text"]).split())}

    b["ocr"].run(count_ocr, into="ocr_counts")
    assert b.sql("SELECT count(*) FROM ocr_counts_evidence").fetchone() == (0,)
    assert b.sql("SELECT count(*) FROM citations").fetchone()[0] == cite_count_before
    assert b["ocr_counts"].order("page").citations() == []   # no fallback through the upstream layer

    @laceleaf.tool(columns={"words": int})
    def count_ocr_cited(row: laceleaf.Row) -> dict[str, Any]:
        return {"words": len(str(row["text"]).split()), "cite": row.cite(field="text")}

    b["ocr"].run(count_ocr_cited, into="ocr_cited")
    ocr_cites = b["ocr_cited"].order("page").citations()
    assert len(ocr_cites) == 2
    assert ocr_cites[0].found_in == "ocr"
    assert isinstance(ocr_cites[0].location, laceleaf.TextSpan)
    assert ocr_cites[0].parent is not None
    chain = ocr_cites[0].chain()
    assert len(chain) == 2 and chain[1].found_in == "minutes.pdf" and chain[1].page == 1
    assert ocr_cites[0].page_image().is_file()


def test_mixed_layer_explicit_and_omitted_cite(b: laceleaf.Bucket) -> None:
    b.add_table(
        "notes",
        [
            {"id": 1, "body": "Explicit Acme LLC quote"},
            {"id": 2, "body": "Omitted cite row"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"tag": str})
    def mixed_tool(row: laceleaf.Row) -> dict[str, Any]:
        if row["id"] == 1:
            return {"tag": "cited", "cite": row.cite("Acme LLC")}
        return {"tag": "uncited"}

    b["notes"].run(mixed_tool, into="mixed")

    # Only the explicit row is stored in citations and _evidence.
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (1,)
    assert b.sql("SELECT count(*) FROM mixed_evidence").fetchone() == (1,)
    assert len(b["mixed"].evidence.citations()) == 1
    assert b["mixed"].evidence.citations()[0].quote == "Acme LLC"
    assert b.sql("SELECT tag FROM mixed WHERE cite IS NULL").fetchall() == [("uncited",)]

    # .citations() returns row 1's explicit citation only; row 2 has none.
    all_cites = b["mixed"].order("id").citations()
    assert len(all_cites) == 1
    assert isinstance(all_cites[0].location, laceleaf.TextSpan) and all_cites[0].quote == "Acme LLC"
    assert all_cites[0].unit_ref == b.sql("SELECT unit_ref FROM notes WHERE id = 1").fetchone()[0]

    # Filtering to each row independently works as expected.
    only_cited = b["mixed"].filter("tag = 'cited'").citations()
    assert len(only_cited) == 1 and only_cited[0].quote == "Acme LLC"
    assert b["mixed"].filter("tag = 'uncited'").citations() == []
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (1,)


def test_selection_layers_omitted_cite_full_source_recorded_and_ungrouped(b: laceleaf.Bucket) -> None:
    b.add_table(
        "invoices",
        [
            {"id": 1, "vendor": "Acme", "paid": False, "total": 100.0},
            {"id": 2, "vendor": "Acme", "paid": True, "total": 50.0},
            {"id": 3, "vendor": "Beta", "paid": False, "total": 20.0},
            {"id": 4, "vendor": None, "paid": False, "total": 5.0},
            {"id": 5, "vendor": "null", "paid": False, "total": 7.0},
        ],
        key="id",
    )
    refs_by_id = dict(b.sql("SELECT id, unit_ref FROM invoices").fetchall())

    @laceleaf.tool(columns={"n": int, "sum_total": float}, input="selection")
    def sum_group(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(sel), "sum_total": sum(float(r["total"]) for r in sel)}

    # A selection tool that omits cite gets no citation: laceleaf infers none from the group's members.
    b["invoices"].per("vendor").run(sum_group, into="uncited_by_vendor")
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (0,)
    assert b.sql("SELECT count(*) FROM uncited_by_vendor_evidence").fetchone() == (0,)
    assert b["uncited_by_vendor"].evidence.citations() == []
    assert b["uncited_by_vendor"].citations() == []

    # A group row cites the members that contributed to it.
    @laceleaf.tool(columns={"n": int, "sum_total": float}, input="selection")
    def sum_group_cited(sel: laceleaf.Selection) -> dict[str, Any]:
        return {
            "n": len(sel),
            "sum_total": sum(float(r["total"]) for r in sel),
            "cite": [r.cite(field="id") for r in sel],
        }

    # (a) Whole-source per("vendor")
    b["invoices"].per("vendor").run(sum_group_cited, into="by_vendor")
    assert b.sql("SELECT count(*) FROM by_vendor_evidence").fetchone() == (5,)

    acme_cites = b["by_vendor"].filter("vendor = 'Acme'").citations()
    assert [c.unit_ref for c in acme_cites] == [refs_by_id[1], refs_by_id[2]]
    assert all(c.found_in == "invoices" and isinstance(c.location, laceleaf.TextSpan) for c in acme_cites)

    null_cites = b["by_vendor"].filter("vendor IS NULL").citations()
    assert [c.unit_ref for c in null_cites] == [refs_by_id[4]]
    lit_null_cites = b["by_vendor"].filter("vendor = 'null'").citations()
    assert [c.unit_ref for c in lit_null_cites] == [refs_by_id[5]]

    # Multi-column per("vendor", "paid")
    b["invoices"].per("vendor", "paid").run(sum_group_cited, into="by_vp")
    acme_paid = b["by_vp"].filter("vendor = 'Acme' AND paid = true").citations()
    assert [c.unit_ref for c in acme_paid] == [refs_by_id[2]]

    # limit= respected across contributing members
    limited = b["by_vendor"].order("vendor NULLS LAST").citations(limit=2)
    assert len(limited) == 2

    # (b) Filtered selection: each group cites only the members inside the filter.
    b["invoices"].filter("paid = false").per("vendor").run(sum_group_cited, into="unpaid_by_vendor")
    assert b.sql("SELECT count(*) FROM unpaid_by_vendor_evidence").fetchone() == (4,)

    unpaid_acme = b["unpaid_by_vendor"].filter("vendor = 'Acme'").citations()
    assert [c.unit_ref for c in unpaid_acme] == [refs_by_id[1]]
    all_unpaid = b["unpaid_by_vendor"].citations()
    assert {c.unit_ref for c in all_unpaid} == {refs_by_id[1], refs_by_id[3], refs_by_id[4], refs_by_id[5]}

    # (c) Ungrouped selection tool (whole source and empty filtered)
    b["invoices"].run(sum_group_cited, into="all_totals")
    all_cites = b["all_totals"].citations()
    assert [c.unit_ref for c in all_cites] == [refs_by_id[i] for i in range(1, 6)]

    b["invoices"].filter("total > 9999").run(sum_group_cited, into="empty_totals")
    assert b["empty_totals"].citations() == []

    # (d) Selection tool naming a specific member via unit.result(...)
    @laceleaf.tool(columns={"top_total": float}, input="selection")
    def pick_max(sel: laceleaf.Selection) -> list[dict[str, Any]]:
        rows = list(sel)
        best = max(rows, key=lambda r: float(r["total"]))
        return [best.result(top_total=float(best["total"]), cite=best.cite(field="id"))]

    b["invoices"].per("vendor").run(pick_max, into="top_per_vendor")
    top_acme = b["top_per_vendor"].filter("vendor = 'Acme'").citations()
    assert [c.unit_ref for c in top_acme] == [refs_by_id[1]]

    # Every layer above cites the same 5 member spans, so the citation registry holds 5 rows.
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (5,)


def test_omitted_cite_persists_across_reopen_projects_and_handles_removed_units(tmp_path: Path) -> None:
    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha project page"])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Bravo project page"])
    bucket_dir = tmp_path / "bucket"

    @laceleaf.tool(columns={"words": int})
    def count_page_words(page: laceleaf.Page) -> dict[str, Any]:
        return {"words": len(page.text().split()), "cite": page.cite()}

    @laceleaf.tool(columns={"n": int}, input="selection")
    def count_group(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(sel), "cite": [r.cite(field="id") for r in sel]}

    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_files("files", [pdf_a, pdf_b])
        b.pages("files").run(count_page_words, into="page_counts")
        b.add_table("items", [{"id": 1, "cat": "x"}, {"id": 2, "cat": "x"}], key="id")
        b["items"].per("cat").run(count_group, into="cat_counts")

        proj = b.project("desk", files="SELECT 'a.pdf' AS file")
        proj.define("pcounts", count_page_words, over=b.pages("files"))
        b.refresh("desk.pcounts")

        persisted = b.sql("SELECT count(*) FROM citations").fetchone()
        assert persisted == (4,)   # 2 page citations + 2 item citations; the recipe reuses the page citation
        proj_cites = proj["pcounts"].citations()
        assert len(proj_cites) == 1
        assert proj_cites[0].found_in == "a.pdf" and proj_cites[0].page == 1
        assert proj_cites[0].page_image().is_file()
        assert proj["pcounts_evidence"].citations() == proj_cites

    # Reopen bucket in a fresh handle: the stored citations read back identically.
    with laceleaf.open(bucket_dir) as b:
        assert b.sql("SELECT count(*) FROM citations").fetchone() == persisted
        reopened_pages = b["page_counts"].order("file").citations()
        assert [c.found_in for c in reopened_pages] == ["a.pdf", "b.pdf"]
        assert reopened_pages[0].page_image().is_file()

        reopened_group = b["cat_counts"].citations()
        assert len(reopened_group) == 2

        proj = b.project("desk")
        reopened_proj = proj["pcounts"].citations()
        assert len(reopened_proj) == 1 and reopened_proj[0].found_in == "a.pdf"
        assert b.sql("SELECT count(*) FROM citations").fetchone() == persisted

        # Removing a member the group cited makes that group out_of_date and its citation gone.
        b.delete_rows("items", 2)
        assert b.status().filter("layer = 'cat_counts'").project("state").fetchall() == [("out_of_date",)]
        with pytest.raises(LaceleafError) as exc:
            b["cat_counts"].citations()
        assert exc.value.code == "gone"


def test_stale_selection_never_cites_non_contributing_rows(b: laceleaf.Bucket) -> None:
    b.add_table(
        "items",
        [{"id": 1, "team": "blue", "active": True, "val": "v1"}],
        key="id",
    )
    orig_ref = b.sql("SELECT unit_ref FROM items WHERE id = 1").fetchone()[0]

    @laceleaf.tool(columns={"n": int}, input="selection")
    def count_team(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(sel), "cite": [r.cite(field="val") for r in sel]}

    # 1. Whole-source grouping: 1 blue row -> run
    b["items"].per("team").run(count_team, into="full_counts")
    assert [c.unit_ref for c in b["full_counts"].citations()] == [orig_ref]

    # 2. Filtered grouping: 1 active blue row -> run
    b["items"].filter("active = true").per("team").run(count_team, into="rec_counts")
    assert [c.unit_ref for c in b["rec_counts"].citations()] == [orig_ref]

    # Append a 2nd blue row without rerunning either layer: both groups go out_of_date and still cite
    # only the row that contributed, never the new one.
    b.add_table("items", [{"id": 2, "team": "blue", "active": True, "val": "v2"}], key="id")
    states = b.status().filter("layer IN ('full_counts', 'rec_counts')").project("state").fetchall()
    assert states == [("out_of_date",), ("out_of_date",)]
    assert [c.unit_ref for c in b["full_counts"].citations()] == [orig_ref]
    assert [c.unit_ref for c in b["rec_counts"].citations()] == [orig_ref]

    # 3. Same-key edit: run over current items, then edit id=1 (.0 -> .1) without rerun.
    b["items"].per("team").run(count_team, into="edit_counts")
    assert len(b["edit_counts"].citations()) == 2
    b.add_table("items", [{"id": 1, "team": "blue", "active": True, "val": "v1-edited"}], key="id")
    # The citation of the edited row is gone, so the group cannot be cited as it was computed.
    with pytest.raises(LaceleafError) as exc:
        b["edit_counts"].citations()
    assert exc.value.code == "gone"
    new_ref = b.sql("SELECT unit_ref FROM items WHERE id = 1").fetchone()[0]
    stored = b.sql("SELECT cite FROM edit_counts").fetchone()[0]
    assert all(not str(r).startswith(new_ref + "#") for r in stored)


def _assert_read_gone(b: laceleaf.Bucket, *cites: laceleaf.Citation) -> None:
    for stale in cites:
        for target in (stale, stale.ref):
            with pytest.raises(LaceleafError) as exc:
                b.read(target)
            assert exc.value.code == "gone"


def test_on_demand_citations_round_trip_through_bucket_read_with_liveness(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    # Set up table, PDF file + pages, audio clip, and an upstream layer; each tool cites its own unit.
    b.add_table("notes", [{"id": 1, "body": "original note"}, {"id": 2, "body": "to delete"}], key="id")
    pdf = make_pdf(tmp_path / "doc.pdf", ["Page one body", "Page two body"])
    wav = make_wav(tmp_path / "clip.wav", 2.0)
    b.add_files("files", [pdf, wav])

    @laceleaf.tool(columns={"v": int})
    def tag_row(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": int(row["id"]), "cite": row.cite()}

    @laceleaf.tool(columns={"v": int})
    def tag_any(u: Any) -> dict[str, Any]:
        return {"v": 1, "cite": u.cite()}

    @laceleaf.tool(columns={"text": str})
    def ocr_page(p: laceleaf.Page) -> dict[str, Any]:
        return {"text": p.text(), "cite": p.cite()}

    @laceleaf.tool(columns={"words": int})
    def count_ocr(row: laceleaf.Row) -> dict[str, Any]:
        return {"words": len(str(row["text"]).split()), "cite": row.cite(field="text")}

    b["notes"].run(tag_row, into="note_tags")
    b["files"].run(tag_any, into="file_tags")
    b.pages("files").run(tag_any, into="page_tags")
    b.clips("files", seconds=1.0).run(tag_any, into="clip_tags")

    # Round-trip b.read(c) and b.read(c.ref) for table row, file, page, clip
    row_c, del_row_c = b["note_tags"].order("id").citations()
    file_c = b["file_tags"].filter("file = 'doc.pdf'").citations()[0]
    page_c = b["page_tags"].order("page").citations()[0]
    clip_c = b["clip_tags"].order("clip_t0").citations()[0]

    for cite in (row_c, file_c, page_c, clip_c):
        assert b.read(cite) == cite and b.read(cite.ref) == cite
    assert b.read(page_c.ref).page_image().is_file()

    # Upstream layer row round-trip (with parent chain)
    b.pages("files").run(ocr_page, into="ocr")
    cites_before = b.sql("SELECT count(*) FROM citations").fetchone()[0]
    b["ocr"].run(count_ocr, into="ocr_counts")
    up_c = b["ocr_counts"].order("page").citations()[0]
    up_read = b.read(up_c.ref)
    assert up_read == up_c and b.read(up_c) == up_c
    assert up_read.parent is not None and len(up_read.chain()) == 2 and up_read.page_image().is_file()
    assert b.sql("SELECT count(*) FROM citations").fetchone()[0] == cites_before + 2   # one per OCR row cited

    # Bogus whole-unit ref raises unknown_ref
    with pytest.raises(LaceleafError) as exc:
        b.read("unit:nonexistent:1.0")
    assert exc.value.code == "unknown_ref"

    # Liveness: replacing or deleting each source invalidates b.read(c) and b.read(c.ref)
    b.add_table("notes", [{"id": 1, "body": "updated note"}], key="id")
    b.delete_rows("notes", 2)
    _assert_read_gone(b, row_c, del_row_c)

    make_pdf(pdf, ["Replaced page one", "Replaced page two"])
    make_wav(wav, 1.5)
    b.add_files("files", [pdf, wav])
    _assert_read_gone(b, file_c, page_c, clip_c, up_c)


def test_citations_limit_streams_bounded_batches_and_skips_empty_leading_rows(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table(
        "many",
        [{"id": i, "grp": f"g{i:03d}", "body": f"row {i}"} for i in range(500)],
        key="id",
    )

    @laceleaf.tool(columns={"v": int})
    def tag(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": int(row["id"]), "cite": row.cite(field="body")}

    b["many"].run(tag, into="many_out")

    # Calling .citations(limit=1) must stream in bounded batches, NOT call Relation.fetchall() over all 500 rows.
    fetchall_calls: list[int] = []
    orig_fetchall = laceleaf.Relation.fetchall

    def spy_fetchall(self: laceleaf.Relation) -> list[tuple[Any, ...]]:
        rows = orig_fetchall(self)
        fetchall_calls.append(len(rows))
        return rows

    monkeypatch.setattr(laceleaf.Relation, "fetchall", spy_fetchall)
    one = b["many_out"].order("id").citations(limit=1)
    assert len(one) == 1
    assert fetchall_calls == []
    monkeypatch.undo()

    # When the first 5 groups have no citation and group 6 has one, limit=1 skips to group 6.
    b.add_table(
        "teams",
        [{"id": i, "team": f"t{i:02d}", "note": "signed roster" if i == 5 else None} for i in range(6)],
        key="id",
    )

    @laceleaf.tool(columns={"n": int}, input="selection")
    def count_team(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(sel), "cite": [r.cite(field="note") for r in sel if r["note"] is not None]}

    b["teams"].per("team").run(count_team, into="team_counts")
    assert b.sql("SELECT count(*) FROM team_counts WHERE len(cite) > 0").fetchone() == (1,)
    t05_ref = b.sql("SELECT unit_ref FROM teams WHERE team = 't05'").fetchone()[0]
    got = b["team_counts"].order("team").citations(limit=1)
    assert [c.unit_ref for c in got] == [t05_ref]

    # SQL over a private relation (tables={...}) also streams cleanly with limit=.
    aliased = b.sql("SELECT * FROM m ORDER BY id", tables={"m": b["many_out"]}).citations(limit=2)
    assert len(aliased) == 2


ENGINE = "cite_defaults_ocr"


@pytest.fixture
def pages(b: laceleaf.Bucket, tmp_path: Path):  # type: ignore[no-untyped-def]
    def engine(_image: Any) -> list[dict[str, Any]]:
        return [{"text": "WATER QUALITY CERTIFICATION ORDER", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}]

    laceleaf_tools.register_ocr_engine(ENGINE, engine, version="1")
    src = tmp_path / "drop"
    src.mkdir()
    make_pdf(src / "memo.pdf", ["Silt has reduced the channel depth"])
    make_pdf(src / "scan.pdf", [""])
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    try:
        yield laceleaf_tools.read_pages(b, ocr=ENGINE)
    finally:
        laceleaf_tools.unregister_ocr_engine(ENGINE)


def _row(b: laceleaf.Bucket, file: str) -> dict[str, Any]:
    (row,) = [r for r in b["page_text"].rows() if r["file"] == file]
    return row


def test_quote_on_a_page_text_row_defaults_to_its_text_column(b: laceleaf.Bucket, pages: laceleaf.Relation) -> None:
    for file, quote in (("memo.pdf", "reduced the channel"), ("scan.pdf", "QUALITY CERTIFICATION")):
        row = _row(b, file)
        cite = b.cite(row["unit_ref"], quote=quote)
        assert cite.quote == quote
        assert cite.location.field == "text"
        d = cite.to_dict()
        assert (d["file"], d["page"]) == (file, 1)
        assert d["highlights"], d


def test_relation_without_a_text_column_still_asks_for_field(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"title": "Harbor", "body": "Dredging begins in March"}], key="title")
    with pytest.raises(LaceleafError, match=r"2 text column\(s\); pass field="):
        b.cite(b.sql("SELECT unit_ref FROM notes").fetchone()[0], quote="Dredging")


def test_quote_on_a_scanned_page_ref_is_cited_through_its_ocr_row(b: laceleaf.Bucket, pages: laceleaf.Relation) -> None:
    row = _row(b, "scan.pdf")
    page_ref = row["input_unit_ref"]
    cite = b.cite(page_ref, quote="QUALITY CERTIFICATION")
    assert cite.unit_ref == row["unit_ref"]
    assert cite.ref == b.cite(row["unit_ref"], quote="QUALITY CERTIFICATION").ref
    d = cite.to_dict()
    assert (d["file"], d["page"], d["quote"]) == ("scan.pdf", 1, "QUALITY CERTIFICATION")
    assert d["highlights"]
    assert b.read(cite.ref).quote == "QUALITY CERTIFICATION"

    file_ref = b.sql("SELECT unit_ref FROM files WHERE file = 'scan.pdf'").fetchone()[0]
    assert b.cite(file_ref, quote="QUALITY CERTIFICATION", page=1).ref == cite.ref


def test_scanned_page_ref_is_not_rerouted_for_a_missing_quote_or_an_offset(b: laceleaf.Bucket, pages: laceleaf.Relation) -> None:
    page_ref = _row(b, "scan.pdf")["input_unit_ref"]
    with pytest.raises(LaceleafError) as exc:
        b.cite(page_ref, quote="not anywhere")
    assert exc.value.code == "citation_mismatch"
    with pytest.raises(LaceleafError):
        b.cite(page_ref, quote="QUALITY", at=0)


def test_ambiguous_quote_in_the_ocr_row_names_the_row_call(b: laceleaf.Bucket, tmp_path: Path) -> None:
    laceleaf_tools.register_ocr_engine(ENGINE, lambda _image: [
        {"text": "permit permit", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25},
    ], version="1")
    try:
        make_pdf(tmp_path / "scan.pdf", [""])
        b.add_files("files", [tmp_path / "scan.pdf"])
        laceleaf_tools.read_pages(b, ocr=ENGINE)
    finally:
        laceleaf_tools.unregister_ocr_engine(ENGINE)
    row = _row(b, "scan.pdf")
    with pytest.raises(LaceleafError) as exc:
        b.cite(row["input_unit_ref"], quote="permit")
    assert exc.value.code == "citation_ambiguous"
    assert f"b.cite({row['unit_ref']!r}, quote='permit', at=" in exc.value.message
