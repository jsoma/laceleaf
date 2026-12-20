"""Tests that `<layer>_status.file` stays populated from live source rows on `out_of_date` transitions."""
from __future__ import annotations

from conftest import make_pdf

import laceleaf
import laceleaf_tools


def _status_tuples(b: laceleaf.Bucket, status_view: str) -> list[tuple[str, str | None, int | None]]:
    rows = b.sql(
        f'SELECT state, file, page FROM "{status_view}" ORDER BY file NULLS LAST, page NULLS LAST, unit_ref'
    ).rows()
    return [(r["state"], r["file"], r["page"]) for r in rows]


def test_copy_false_pdf_edit_sync_folder_preserves_status_file_before_and_after_accept_and_rerun(b, tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    doc_pdf = make_pdf(folder / "doc.pdf", ["doc page 1 v1", "doc page 2 v1"])
    make_pdf(folder / "keep.pdf", ["keep page 1"])

    b.sync_folder("files", folder, copy=False)
    b.pages("files").run(laceleaf_tools.page_text(), into="page_text")

    assert _status_tuples(b, "page_text_status") == [
        ("done", "doc.pdf", 1),
        ("done", "doc.pdf", 2),
        ("done", "keep.pdf", 1),
    ]

    # Edit linked PDF on disk and sync with reprobe=True -> bumps files version (.0 -> .1).
    make_pdf(doc_pdf, ["doc page 1 v2", "doc page 2 v2"])
    b.sync_folder("files", folder, copy=False, reprobe=True)

    ood_rows = b["page_text_status"].rows()
    assert _status_tuples(b, "page_text_status") == [
        ("out_of_date", "doc.pdf", 1),
        ("out_of_date", "doc.pdf", 2),
        ("done", "keep.pdf", 1),
    ]
    assert all(r["unit_ref"].endswith(".1") for r in ood_rows if r["file"] == "doc.pdf")
    assert all(r["unit_ref"].endswith(".0") for r in ood_rows if r["file"] == "keep.pdf")

    # Reopen bucket and query status view so dep_cache parses and caches the status SQL cleanly.
    reopened = laceleaf.open(b.core.root)
    assert _status_tuples(reopened, "page_text_status") == [
        ("out_of_date", "doc.pdf", 1),
        ("out_of_date", "doc.pdf", 2),
        ("done", "keep.pdf", 1),
    ]
    reopened.close()

    # accept_changes carries settled results forward to .1 and restores `done` with `file` and `page`.
    acc = b.accept_changes("page_text", files="doc.pdf")
    assert acc.accepted == 2
    assert acc.files == ("doc.pdf",)
    assert _status_tuples(b, "page_text_status") == [
        ("done", "doc.pdf", 1),
        ("done", "doc.pdf", 2),
        ("done", "keep.pdf", 1),
    ]

    # Edit doc.pdf again to fewer pages (2 -> 1) -> .2 out_of_date keeps surviving page 1 with file, drops page 2.
    make_pdf(doc_pdf, ["doc page 1 v3 only"])
    b.sync_folder("files", folder, copy=False, reprobe=True)
    assert _status_tuples(b, "page_text_status") == [
        ("out_of_date", "doc.pdf", 1),
        ("done", "keep.pdf", 1),
    ]
    doc_v2 = [r for r in b["page_text_status"].rows() if r["file"] == "doc.pdf"]
    assert len(doc_v2) == 1 and doc_v2[0]["unit_ref"].endswith(".2")

    # Re-running refreshes doc.pdf back to `done` with exact file and page.
    b.pages("files").run(laceleaf_tools.page_text(), into="page_text")
    assert _status_tuples(b, "page_text_status") == [
        ("done", "doc.pdf", 1),
        ("done", "keep.pdf", 1),
    ]

    # Recipe stage over linked files preserves file and page on out_of_date too.
    b.define("rec_page_text", laceleaf_tools.page_text(), over=b.pages("files"))
    b.refresh("rec_page_text")
    assert _status_tuples(b, "rec_page_text_status") == [
        ("done", "doc.pdf", 1),
        ("done", "keep.pdf", 1),
    ]
    make_pdf(doc_pdf, ["doc page 1 v4"])
    b.sync_folder("files", folder, copy=False, reprobe=True)
    assert _status_tuples(b, "rec_page_text_status") == [
        ("out_of_date", "doc.pdf", 1),
        ("done", "keep.pdf", 1),
    ]


def test_copy_true_file_replacement_preserves_status_file_for_pages_direct_chunks_and_removed(b, tmp_path):
    folder = tmp_path / "src"
    folder.mkdir()
    pdf_a = make_pdf(folder / "a.pdf", ["a1", "a2"])
    pdf_b = make_pdf(folder / "b.pdf", ["b1"])
    b.sync_folder("files", folder, copy=True)

    @laceleaf.tool(columns={"tag": str}, version=1)
    def tag_file(f):
        return {"tag": f"{f.file}:{f.page_count}"}

    fail_b = True

    @laceleaf.tool(columns={"text": str}, version=1)
    def ocr_page(page):
        if fail_b and page.file == "b.pdf":
            raise RuntimeError("transient error")
        return {"text": f"{page.file}:p{page.number}"}

    b["files"].run(tag_file, into="file_tags")
    b.pages("files").run(ocr_page, into="page_ocr", strict=False)

    assert _status_tuples(b, "file_tags_status") == [
        ("done", "a.pdf", None),
        ("done", "b.pdf", None),
    ]
    assert _status_tuples(b, "page_ocr_status") == [
        ("done", "a.pdf", 1),
        ("done", "a.pdf", 2),
        ("failed", "b.pdf", 1),
    ]

    # Replace both a.pdf and b.pdf via sync_folder with copy=True.
    make_pdf(pdf_a, ["a1-new", "a2-new"])
    make_pdf(pdf_b, ["b1-new"])
    b.sync_folder("files", folder, copy=True)

    assert _status_tuples(b, "file_tags_status") == [
        ("out_of_date", "a.pdf", None),
        ("out_of_date", "b.pdf", None),
    ]
    assert _status_tuples(b, "page_ocr_status") == [
        ("out_of_date", "a.pdf", 1),
        ("out_of_date", "a.pdf", 2),
        ("out_of_date", "b.pdf", 1),
    ]

    # Dropping b.pdf removes it from status views while keeping a.pdf out_of_date with its file.
    b.drop_files("files", ["b.pdf"])
    assert _status_tuples(b, "file_tags_status") == [("out_of_date", "a.pdf", None)]
    assert _status_tuples(b, "page_ocr_status") == [
        ("out_of_date", "a.pdf", 1),
        ("out_of_date", "a.pdf", 2),
    ]

    # Re-running restores done state with file preserved.
    fail_b = False
    b["files"].run(tag_file, into="file_tags")
    b.pages("files").run(ocr_page, into="page_ocr")
    assert _status_tuples(b, "file_tags_status") == [("done", "a.pdf", None)]
    assert _status_tuples(b, "page_ocr_status") == [
        ("done", "a.pdf", 1),
        ("done", "a.pdf", 2),
    ]

    # Manual add_files(..., copy=True) replacement on its own collection preserves file and page too.
    manual_dir = tmp_path / "manual_src"
    manual_dir.mkdir()
    pdf_m = make_pdf(manual_dir / "m.pdf", ["m1", "m2"])
    b.add_files("manual_files", [pdf_m], root=manual_dir, copy=True)
    b["manual_files"].run(tag_file, into="manual_tags")
    b.pages("manual_files").run(ocr_page, into="manual_ocr")
    make_pdf(pdf_m, ["m1-new", "m2-new"])
    b.add_files("manual_files", [pdf_m], root=manual_dir, copy=True)
    assert _status_tuples(b, "manual_tags_status") == [("out_of_date", "m.pdf", None)]
    assert _status_tuples(b, "manual_ocr_status") == [("out_of_date", "m.pdf", 1), ("out_of_date", "m.pdf", 2)]

    # Chunk splitter over a text collection also preserves file on out_of_date rows.
    note = tmp_path / "note.txt"
    note.write_text("alpha beta gamma " * 20, encoding="utf-8")
    b.add_files("notes", [note], root=tmp_path)

    @laceleaf.tool(columns={"n": int}, version=1)
    def chunk_len(chunk):
        return {"n": len(chunk.text)}

    b.chunks("notes", chars=100).run(chunk_len, into="note_chunks")
    note.write_text("delta epsilon zeta " * 25, encoding="utf-8")
    b.add_files("notes", [note], root=tmp_path)
    chunk_ood = b["note_chunks_status"].rows()
    assert chunk_ood
    assert all(r["state"] == "out_of_date" and r["file"] == "note.txt" and r["page"] is None for r in chunk_ood)


def test_keyed_table_edit_and_group_by_file_status_rows(b, tmp_path):
    # Keyed table with VARCHAR `file` column: out_of_date reflects current live `file`, never stale `_active`.
    b.add_table("docs_tbl", [{"id": 1, "file": "old.pdf", "body": "v1"}], key="id")

    @laceleaf.tool(columns={"n": int}, version=1)
    def body_len(row):
        return {"n": len(row["body"])}

    b["docs_tbl"].run(body_len, into="tbl_len")
    assert _status_tuples(b, "tbl_len_status") == [("done", "old.pdf", None)]

    b.add_table("docs_tbl", [{"id": 1, "file": "new.pdf", "body": "v2"}], key="id", mode="replace")
    assert _status_tuples(b, "tbl_len_status") == [("out_of_date", "new.pdf", None)]

    b.add_table("docs_tbl", [{"id": 1, "file": None, "body": "v3"}], key="id", mode="replace")
    assert _status_tuples(b, "tbl_len_status") == [("out_of_date", None, None)]

    b["docs_tbl"].run(body_len, into="tbl_len")
    assert _status_tuples(b, "tbl_len_status") == [("done", None, None)]

    # Keyed table with non-VARCHAR `file` column must stay NULL in status (no cast/type error).
    b.add_table("int_file_tbl", [{"id": 1, "file": 42, "body": "v1"}], key="id")
    b["int_file_tbl"].run(body_len, into="int_file_len")
    assert _status_tuples(b, "int_file_len_status") == [("done", None, None)]
    b.add_table("int_file_tbl", [{"id": 1, "file": 99, "body": "v2"}], key="id", mode="replace")
    assert _status_tuples(b, "int_file_len_status") == [("out_of_date", None, None)]

    # Keyed table without `file` column stays NULL in status.
    b.add_table("plain_tbl", [{"id": 1, "body": "v1"}], key="id")
    b["plain_tbl"].run(body_len, into="plain_len")
    b.add_table("plain_tbl", [{"id": 1, "body": "v2"}], key="id", mode="replace")
    assert _status_tuples(b, "plain_len_status") == [("out_of_date", None, None)]

    # Grouped layer (`group_by="file"`) preserves `file` across edit -> out_of_date -> rerun.
    pdf_a = make_pdf(tmp_path / "a.pdf", ["a1", "a2"])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["b1"])
    b.add_files("pdfs", [pdf_a, pdf_b], root=tmp_path)

    @laceleaf.tool(columns={"pages": int}, input="selection", version=1)
    def count_pages(sel):
        return {"pages": len(sel.rows)}

    b.pages("pdfs").run(count_pages, into="by_file", group_by="file")
    assert _status_tuples(b, "by_file_status") == [
        ("done", "a.pdf", None),
        ("done", "b.pdf", None),
    ]

    make_pdf(pdf_a, ["a1-edited", "a2-edited"])
    b.add_files("pdfs", [pdf_a], root=tmp_path)
    assert _status_tuples(b, "by_file_status") == [
        ("out_of_date", "a.pdf", None),
        ("done", "b.pdf", None),
    ]

    b.pages("pdfs").run(count_pages, into="by_file", group_by="file")
    assert _status_tuples(b, "by_file_status") == [
        ("done", "a.pdf", None),
        ("done", "b.pdf", None),
    ]


def test_additive_replace_file_column_visible_before_rerun_and_across_reopen(b):
    """Codex #10293: additive `file` VARCHAR via `add_table(..., mode='replace')` shows on `out_of_date` before rerun."""
    b.add_table("docs_tbl", [{"id": 1, "body": "v1"}], key="id")

    @laceleaf.tool(columns={"n": int}, version=1)
    def body_len(row):
        return {"n": len(row["body"])}

    b["docs_tbl"].run(body_len, into="tbl_len")
    assert b.sql("SELECT state, file FROM tbl_len_status").fetchall() == [("done", None)]

    # Replace the same id with a new body and an additive VARCHAR `file` column.
    b.add_table(
        "docs_tbl",
        [{"id": 1, "body": "v2", "file": "updated.pdf"}],
        key="id",
        mode="replace",
    )
    assert b.sql("SELECT state, file FROM tbl_len_status").fetchall() == [("out_of_date", "updated.pdf")]

    # Still visible after reopening on a fresh connection.
    reopened = laceleaf.open(b.core.root)
    try:
        assert reopened.sql("SELECT state, file FROM tbl_len_status").fetchall() == [("out_of_date", "updated.pdf")]
    finally:
        reopened.close()

    # Rerunning settles the row to `done` with the new filename.
    b["docs_tbl"].run(body_len, into="tbl_len")
    assert b.sql("SELECT state, file FROM tbl_len_status").fetchall() == [("done", "updated.pdf")]


def test_additive_file_on_chunks_views_null_promotion_two_hop_and_using(b):
    @laceleaf.tool(columns={"n": int}, version=1)
    def body_len(row):
        return {"n": len(row["body"])}

    @laceleaf.tool(columns={"n": int}, version=1)
    def chunk_len(chunk):
        return {"n": len(chunk.text)}

    # 1. Additive `file` on keyed table feeding `b.chunks(...)` and a `SELECT *` view.
    b.add_table("chunk_tbl", [{"id": 1, "body": "alpha beta " * 15}], key="id")
    b.save_view("chunk_view", "SELECT * FROM chunk_tbl")
    b.chunks("chunk_tbl", chars=50, field="body").run(chunk_len, into="tbl_chunks")
    b["chunk_view"].run(body_len, into="view_len")
    assert all(r["state"] == "done" and r["file"] is None for r in b["tbl_chunks_status"].rows())
    assert b.sql("SELECT state, file FROM view_len_status").fetchall() == [("done", None)]

    b.add_table(
        "chunk_tbl",
        [{"id": 1, "body": "gamma delta " * 15, "file": "updated.pdf"}],
        key="id",
        mode="replace",
    )
    chunk_rows = b["tbl_chunks_status"].rows()
    assert chunk_rows
    assert all(r["state"] == "out_of_date" and r["file"] == "updated.pdf" for r in chunk_rows)
    assert b.sql("SELECT state, file FROM view_len_status").fetchall() == [("out_of_date", "updated.pdf")]

    # Dropping `file` from the view does not break `view_len_status` (source `chunk_tbl` still carries live `file`).
    b.save_view("chunk_view", "SELECT unit_ref, id, body FROM chunk_tbl")
    assert b.sql("SELECT state, file FROM view_len_status").fetchall() == [("out_of_date", "updated.pdf")]
    b.save_view("chunk_view", "SELECT * FROM chunk_tbl")
    b["chunk_view"].run(body_len, into="view_len")
    assert b.sql("SELECT state, file FROM view_len_status").fetchall() == [("done", "updated.pdf")]

    # 2. NULL-typed `file` column promoted to VARCHAR on replace.
    b.add_table("null_file_tbl", [{"id": 1, "file": None, "body": "v1"}], key="id")
    b["null_file_tbl"].run(body_len, into="null_file_len")
    assert b.sql("SELECT state, file FROM null_file_len_status").fetchall() == [("done", None)]
    b.add_table("null_file_tbl", [{"id": 1, "file": "promoted.pdf", "body": "v2"}], key="id", mode="replace")
    assert b.sql("SELECT state, file FROM null_file_len_status").fetchall() == [("out_of_date", "promoted.pdf")]

    # 3. 2-hop `using=` chain: `hop_src` -> `hop1`, and `hop2` over `hop_src` with `using="hop1"`.
    b.add_table("hop_src", [{"id": 1, "body": "v1"}], key="id")

    @laceleaf.tool(columns={"body": str}, version=1)
    def hop1_fn(row):
        return {"body": row["body"].upper()}

    @laceleaf.tool(columns={"n": int}, version=1)
    def hop2_fn(row):
        return {"n": len(row["body"]) + len(row.using["hop1"][0]["body"])}

    b["hop_src"].run(hop1_fn, into="hop1")
    b["hop_src"].run(hop2_fn, using="hop1", into="hop2")
    assert b.sql("SELECT state, file FROM hop1_status").fetchall() == [("done", None)]
    assert b.sql("SELECT state, file FROM hop2_status").fetchall() == [("done", None)]

    b.add_table("hop_src", [{"id": 1, "body": "v2", "file": "hop.pdf"}], key="id", mode="replace")
    assert b.sql("SELECT state, file FROM hop1_status").fetchall() == [("out_of_date", "hop.pdf")]
    assert b.sql("SELECT state, file FROM hop2_status").fetchall() == [("out_of_date", "hop.pdf")]
    b["hop_src"].run(hop1_fn, into="hop1")
    assert b.sql("SELECT state, file FROM hop1_status").fetchall() == [("done", "hop.pdf")]
    assert b.sql("SELECT state, file FROM hop2_status").fetchall() == [("out_of_date", "hop.pdf")]
    b["hop_src"].run(hop2_fn, using="hop1", into="hop2")
    assert b.sql("SELECT state, file FROM hop2_status").fetchall() == [("done", "hop.pdf")]

    # 4. Combined `reference=` staleness overlay + additive live `file` overlay on the same status view.
    b.add_table("ref_cfg", [{"k": 1, "v": "a"}], key="k")
    b.add_table("u_tbl", [{"id": 1, "body": "stay"}, {"id": 2, "body": "edit"}], key="id")

    @laceleaf.tool(columns={"n": int}, version=1)
    def with_ref(row):
        return {"n": len(row["body"]) + len(row.reference["ref_cfg"])}

    b["u_tbl"].run(with_ref, reference="ref_cfg", into="u_len")
    b.add_table("ref_cfg", [{"k": 1, "v": "b"}], key="k", mode="replace")
    b.add_table(
        "u_tbl",
        [{"id": 1, "body": "stay", "file": None}, {"id": 2, "body": "edited", "file": "both.pdf"}],
        key="id",
        mode="replace",
    )
    assert _status_tuples(b, "u_len_status") == [
        ("out_of_date", "both.pdf", None),
        ("out_of_date", None, None),
    ]
