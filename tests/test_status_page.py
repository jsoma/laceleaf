"""Tests for the `<layer>_status` `page` column across direct runs, downstream layers, groups, and recipes."""
from __future__ import annotations

import pyarrow as pa
from conftest import make_pdf

import laceleaf
from laceleaf.pipeline import status as run_status


def test_page_level_layer_status_carries_file_and_page_across_states(b, tmp_path):
    make_pdf(tmp_path / "a.pdf", ["a1", "a2", "a3"])
    make_pdf(tmp_path / "b.pdf", ["b1", "b2"])
    b.add_files("pdfs", [tmp_path / "a.pdf", tmp_path / "b.pdf"])

    fail_pages = {("a.pdf", 3), ("b.pdf", 2)}

    @laceleaf.tool(columns={"text": str}, version=1)
    def ocr_page(page):
        key = (page.file, page.number)
        if key in fail_pages:
            raise RuntimeError(f"failed {page.file}:{page.number}")
        if key == ("a.pdf", 2):
            return []
        return {"text": f"{page.file}:p{page.number}"}

    res1 = b.pages("pdfs").run(ocr_page, into="ocr", strict=False)
    assert (res1.summary.with_results, res1.summary.nothing_found, res1.summary.failed) == (2, 1, 2)

    rows1 = {(r["file"], r["page"]): (r["state"], r["last_attempt"]) for r in b["ocr_status"].rows()}
    assert rows1 == {
        ("a.pdf", 1): ("done", "done"),
        ("a.pdf", 2): ("nothing_found", "nothing_found"),
        ("a.pdf", 3): ("failed", "failed"),
        ("b.pdf", 1): ("done", "done"),
        ("b.pdf", 2): ("failed", "failed"),
    }
    assert all(type(r["page"]) is int for r in b["ocr_status"].rows())

    # Downstream waiting unit via using= on a page-level source preserves 1-based page even before first run.
    @laceleaf.tool(columns={"len": int}, version=1)
    def measure(page):
        used = page.using["ocr"].rows()
        if not used:
            return []
        return {"len": len(used[0]["text"])}

    wait_res = b.pages("pdfs").run(measure, using="ocr", into="measured", strict=False)
    assert wait_res.summary.waiting == 2
    waiting_rows = [r for r in b["measured_status"].rows() if r["state"] == "waiting"]
    assert sorted(r["page"] for r in waiting_rows) == [2, 3]

    # Fix a.pdf page 3 and rerun: previously settled pages are reused and keep their file & page.
    fail_pages.remove(("a.pdf", 3))
    res2 = b.pages("pdfs").run(ocr_page, into="ocr", strict=False)
    assert res2.summary.reused == 3
    assert res2.summary.with_results == 1
    assert res2.summary.failed == 1

    rows2 = {(r["file"], r["page"]): (r["state"], r["last_attempt"]) for r in b["ocr_status"].rows()}
    assert rows2 == {
        ("a.pdf", 1): ("done", "done"),
        ("a.pdf", 2): ("nothing_found", "nothing_found"),
        ("a.pdf", 3): ("done", "done"),
        ("b.pdf", 1): ("done", "done"),
        ("b.pdf", 2): ("failed", "failed"),
    }


def test_downstream_layer_over_page_layer_carries_file_and_page(b, tmp_path):
    make_pdf(tmp_path / "memo.pdf", ["first", "second", "third"])
    b.add_files("pdfs", [tmp_path / "memo.pdf"])

    @laceleaf.tool(columns={"text": str}, version=1)
    def ocr_page(page):
        return {"text": f"body-{page.number}"}

    b.pages("pdfs").run(ocr_page, into="ocr")

    @laceleaf.tool(columns={"label": str}, version=1)
    def extract(row):
        if row["text"] == "body-2":
            return []
        if row["text"] == "body-3":
            raise ValueError("bad row")
        return {"label": row["text"].upper()}

    # Downstream over layer `ocr`: unit_refs are `ocr:<id>.0` (no `p<N>` suffix).
    b["ocr"].run(extract, into="extract", strict=False)
    ext_rows = b["extract_status"].rows()
    assert len(ext_rows) == 3
    assert all(r["unit_ref"].startswith("ocr:") and "p" not in r["unit_ref"] for r in ext_rows)
    assert {(r["file"], r["page"]): r["state"] for r in ext_rows} == {
        ("memo.pdf", 1): "done",
        ("memo.pdf", 2): "nothing_found",
        ("memo.pdf", 3): "failed",
    }

    # Narrow SQL selection omitting `page` from SELECT still hydrates `page` via carried_vals.
    b.sql("SELECT unit_ref, text FROM ocr").run(extract, into="extract_narrow", strict=False)
    narrow_rows = b["extract_narrow_status"].rows()
    assert {(r["file"], r["page"]): r["state"] for r in narrow_rows} == {
        ("memo.pdf", 1): "done",
        ("memo.pdf", 2): "nothing_found",
        ("memo.pdf", 3): "failed",
    }


def test_file_level_and_table_layers_have_null_page(b, tmp_path):
    make_pdf(tmp_path / "report.pdf", ["one", "two"])
    b.add_files("docs", [tmp_path / "report.pdf"])
    b.add_table("items", [{"id": 1, "val": "x"}, {"id": 2, "val": "y"}], key="id")
    b.add_table("bool_page", [{"id": 1, "page": True}, {"id": 2, "page": False}], key="id")
    b.add_table("str_page", [{"id": 1, "page": "cover"}], key="id")

    @laceleaf.tool(columns={"tag": str}, version=1)
    def tag_file(f):
        return {"tag": f.file}

    @laceleaf.tool(columns={"out": str}, version=1)
    def tag_row(row):
        return {"out": str(row["id"])}

    b["docs"].run(tag_file, into="doc_tags")
    doc_rows = b["doc_tags_status"].rows()
    assert [(r["file"], r["page"], r["state"]) for r in doc_rows] == [("report.pdf", None, "done")]

    b["items"].run(tag_row, into="item_tags")
    item_rows = b["item_tags_status"].rows()
    assert [(r["file"], r["page"], r["state"]) for r in item_rows] == [(None, None, "done"), (None, None, "done")]

    # Boolean or string `page` columns on user tables must not coerce into BIGINT page status.
    b["bool_page"].run(tag_row, into="bool_tags")
    assert [r["page"] for r in b["bool_tags_status"].rows()] == [None, None]

    b["str_page"].run(tag_row, into="str_tags")
    assert [r["page"] for r in b["str_tags_status"].rows()] == [None]


def test_group_by_page_and_file_page_no_duplicate_columns(b, tmp_path):
    make_pdf(tmp_path / "a.pdf", ["a1", "a2"])
    make_pdf(tmp_path / "b.pdf", ["b1", "b2"])
    b.add_files("pdfs", [tmp_path / "a.pdf", tmp_path / "b.pdf"])

    @laceleaf.tool(columns={"n": int}, input="selection", version=1)
    def count_group(sel):
        return {"n": len(sel.rows)}

    b.pages("pdfs").run(count_group, into="by_page", group_by="page")
    by_page_st = b["by_page_status"]
    assert len(by_page_st.columns) == len(set(by_page_st.columns))
    assert by_page_st.columns.count("page") == 1
    assert by_page_st.columns.count("file") == 1
    assert sorted((r["page"], r["state"]) for r in by_page_st.rows()) == [(1, "done"), (2, "done")]

    b.pages("pdfs").run(count_group, into="by_file", group_by="file")
    by_file_st = b["by_file_status"]
    assert len(by_file_st.columns) == len(set(by_file_st.columns))
    assert by_file_st.columns.count("file") == 1
    assert by_file_st.columns.count("page") == 1
    assert sorted((r["file"], r["page"], r["state"]) for r in by_file_st.rows()) == [
        ("a.pdf", None, "done"),
        ("b.pdf", None, "done"),
    ]

    b.pages("pdfs").run(count_group, into="by_file_page", group_by=["file", "page"])
    by_fp_st = b["by_file_page_status"]
    assert len(by_fp_st.columns) == len(set(by_fp_st.columns))
    assert by_fp_st.columns.count("file") == 1
    assert by_fp_st.columns.count("page") == 1
    assert sorted((r["file"], r["page"], r["state"]) for r in by_fp_st.rows()) == [
        ("a.pdf", 1, "done"),
        ("a.pdf", 2, "done"),
        ("b.pdf", 1, "done"),
        ("b.pdf", 2, "done"),
    ]


def test_recipe_status_view_exposes_page_and_grouped_recipe_no_duplicates(b, tmp_path):
    make_pdf(tmp_path / "doc.pdf", ["p1", "p2", "p3"])
    b.add_files("pdfs", [tmp_path / "doc.pdf"])

    @laceleaf.tool(columns={"text": str}, version=1)
    def ocr_page(page):
        return {"text": f"p{page.number}"}

    @laceleaf.tool(columns={"upper": str}, version=1)
    def upcase(row):
        return {"upper": row["text"].upper()}

    @laceleaf.tool(columns={"n": int}, input="selection", version=1)
    def count_group(sel):
        return {"n": len(sel.rows)}

    b.define("ocr", ocr_page, over=b.pages("pdfs"))
    b.define("clean", upcase, over="ocr")
    b.define("by_page", count_group, over=b.pages("pdfs"), group_by="page")
    b.define("by_fp", count_group, over=b.pages("pdfs"), group_by=["file", "page"])

    assert "page" in b["ocr_status"].columns
    assert b["ocr_status"].rows() == []

    b.refresh()

    assert sorted((r["file"], r["page"], r["state"]) for r in b["ocr_status"].rows()) == [
        ("doc.pdf", 1, "done"),
        ("doc.pdf", 2, "done"),
        ("doc.pdf", 3, "done"),
    ]
    assert sorted((r["file"], r["page"], r["state"]) for r in b["clean_status"].rows()) == [
        ("doc.pdf", 1, "done"),
        ("doc.pdf", 2, "done"),
        ("doc.pdf", 3, "done"),
    ]

    for stage_name in ("by_page_status", "by_fp_status"):
        rel = b[stage_name]
        assert len(rel.columns) == len(set(rel.columns))
        assert rel.columns.count("page") == 1
        assert rel.columns.count("file") == 1
    assert sorted((r["page"], r["state"]) for r in b["by_page_status"].rows()) == [
        (1, "done"),
        (2, "done"),
        (3, "done"),
    ]
    assert sorted((r["file"], r["page"], r["state"]) for r in b["by_fp_status"].rows()) == [
        ("doc.pdf", 1, "done"),
        ("doc.pdf", 2, "done"),
        ("doc.pdf", 3, "done"),
    ]


def test_rerun_refresh_and_out_of_date_status_with_page(b, tmp_path):
    pdf_a = make_pdf(tmp_path / "a.pdf", ["v1-p1", "v1-p2"])
    b.add_files("pdfs", [pdf_a])

    @laceleaf.tool(columns={"text": str}, version=1)
    def ocr_v1(page):
        return {"text": f"v1:{page.number}"}

    @laceleaf.tool(columns={"text": str}, version=2, name="ocr_v1")
    def ocr_v2(page):
        return {"text": f"v2:{page.number}"}

    # Direct run: overwrite a.pdf so per_unit_current_sql projects `.1` out_of_date rows via UNION ALL.
    b.pages("pdfs").run(ocr_v1, into="ocr")
    make_pdf(pdf_a, ["v2-p1", "v2-p2"])
    pdf_c = make_pdf(tmp_path / "c.pdf", ["c-p1"])
    b.add_files("pdfs", [pdf_a, pdf_c])

    ood_rows = b["ocr_status"].rows()
    assert len(ood_rows) == 2
    assert all(r["state"] == "out_of_date" and r["unit_ref"].endswith(".1") for r in ood_rows)
    expected_pages = {
        r["unit_ref"]: r["page"]
        for r in b.pages("pdfs").rows()
        if r["file"] == "a.pdf"
    }
    assert sorted((r["unit_ref"], r["page"]) for r in ood_rows) == sorted(expected_pages.items())
    assert sorted(r["page"] for r in ood_rows) == [1, 2]

    # File-level out_of_date rows keep NULL page.
    txt_f = tmp_path / "note.txt"
    txt_f.write_text("v1", encoding="utf-8")
    b.add_files("notes", [txt_f])

    @laceleaf.tool(columns={"n": int}, version=1)
    def count_chars(f):
        return {"n": len(f.text())}

    b["notes"].run(count_chars, into="note_counts")
    txt_f.write_text("v2 updated", encoding="utf-8")
    b.add_files("notes", [txt_f])
    file_ood = b["note_counts_status"].rows()
    assert len(file_ood) == 1
    assert file_ood[0]["state"] == "out_of_date" and file_ood[0]["page"] is None

    # Keyed table row whose `page` changed from 9 to 2 must report NULL while out_of_date, not stale 9.
    b.add_table("pages_tbl", [{"id": 1, "page": 9, "body": "old"}], key="id")

    @laceleaf.tool(columns={"len": int}, version=1)
    def body_len(row):
        return {"len": len(row["body"])}

    b["pages_tbl"].run(body_len, into="tbl_len")
    assert b["tbl_len_status"].rows()[0]["page"] == 9
    b.add_table("pages_tbl", [{"id": 1, "page": 2, "body": "new"}], key="id", mode="replace")
    tbl_ood = b["tbl_len_status"].rows()
    assert len(tbl_ood) == 1
    assert tbl_ood[0]["state"] == "out_of_date" and tbl_ood[0]["page"] is None
    b["pages_tbl"].run(body_len, into="tbl_len")
    assert b["tbl_len_status"].rows()[0]["page"] == 2

    # Rerun refreshes modified pages and adds new file's page with exact page numbers.
    b.pages("pdfs").run(ocr_v1, into="ocr")
    assert sorted((r["file"], r["page"], r["state"]) for r in b["ocr_status"].rows()) == [
        ("a.pdf", 1, "done"),
        ("a.pdf", 2, "done"),
        ("c.pdf", 1, "done"),
    ]

    # Recipe redefinition marks held layer rows out_of_date while preserving `page`.
    b.define("rec_ocr", ocr_v1, over=b.pages("pdfs"))
    b.refresh("rec_ocr")
    b.define("rec_ocr", ocr_v2, over=b.pages("pdfs"))
    held_rows = b["rec_ocr_status"].rows()
    assert sorted((r["file"], r["page"], r["state"]) for r in held_rows) == [
        ("a.pdf", 1, "out_of_date"),
        ("a.pdf", 2, "out_of_date"),
        ("c.pdf", 1, "out_of_date"),
    ]
    b.refresh("rec_ocr")
    assert sorted((r["file"], r["page"], r["state"]) for r in b["rec_ocr_status"].rows()) == [
        ("a.pdf", 1, "done"),
        ("a.pdf", 2, "done"),
        ("c.pdf", 1, "done"),
    ]


def test_legacy_status_backing_without_page_column_remains_compatible(b, tmp_path):
    """Older `_status__<layer>` parts lacking `page` stay readable when updated or queried."""
    make_pdf(tmp_path / "a.pdf", ["p1", "p2"])
    b.add_files("pdfs", [tmp_path / "a.pdf"])

    @laceleaf.tool(columns={"text": str}, version=1)
    def ocr_page(page):
        return {"text": f"p{page.number}"}

    b.pages("pdfs").run(ocr_page, into="ocr")

    # Rewrite `_status__ocr` part and catalog descriptor to drop `page`, simulating a pre-upgrade bucket.
    core = b.core
    with core.transaction() as tx:
        desc = tx.relations["_status__ocr"]
        legacy_schema = tuple((c, t) for c, t in desc.schema if c != "page")
        rows = core.query_rows('SELECT * EXCLUDE (page) FROM main."_status__ocr"', rev=tx)
        legacy_part_cols = tuple((c, t) for c, t in run_status._STATUS_PART_COLS if c != "page")
        arrays = {
            c: pa.array(
                [
                    (r.get(c) if c in r else ("" if c == "_laceleaf_hash" else (0 if c == "_laceleaf_seq" else False)))
                    for r in rows
                ],
                type=pa.string() if t == "VARCHAR" else (
                    pa.int64() if t == "BIGINT" else (
                        pa.bool_() if t == "BOOLEAN" else pa.timestamp("us", tz="UTC")
                    )
                ),
            )
            for c, t in legacy_part_cols
        }
        promoted = core._stage_and_promote("_status__ocr", pa.table(arrays))
        tx.set_relation(
            laceleaf.storage.catalog.RelationDescriptor(
                name=desc.name,
                schema=legacy_schema,
                policy=desc.policy,
                parts=(promoted,),
                keys=desc.keys,
                meta=desc.meta,
            )
        )
        # Re-run _write_status_tx with no new entries (schema upgrade path) to ensure view still binds.
        run_status._write_status_tx(
            core,
            tx,
            "ocr",
            [],
            reset=False,
            target_meta=tx.relations["ocr"].meta,
        )

    upgraded_rows = b["ocr_status"].rows()
    assert len(upgraded_rows) == 2
    assert all(r["page"] is None and r["file"] == "a.pdf" for r in upgraded_rows)

    # Adding a new PDF appends new rows with exact `page` alongside legacy NULL rows.
    make_pdf(tmp_path / "b.pdf", ["bp1"])
    b.add_files("pdfs", [tmp_path / "b.pdf"])
    b.pages("pdfs").run(ocr_page, into="ocr")
    assert sorted(
        (r["file"], r["page"], r["state"]) for r in b["ocr_status"].rows()
    ) == [
        ("a.pdf", None, "done"),
        ("a.pdf", None, "done"),
        ("b.pdf", 1, "done"),
    ]
