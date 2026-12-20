"""Lane L4 tests: B9 Relation wrapping, R8 source-key cite exclusion, R9 Relation similar_each,
narrow broken-stage LaceleafError translation, and R7 saved-view chunks() error guidance.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError

# ---------------------------------------------------------------------------
# 1. B9: Wrap relation-returning DuckDB methods + sel.relation / *.reference
# ---------------------------------------------------------------------------


def test_b9_relation_aggregate_and_duckdb_methods_return_laceleaf_relation(b: laceleaf.Bucket) -> None:
    b.add_table(
        "t",
        [
            {"id": 1, "grp": "a", "val": 10},
            {"id": 2, "grp": "a", "val": 20},
            {"id": 3, "grp": "b", "val": 5},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"doubled": int})
    def dbl(row: laceleaf.Row) -> dict[str, Any]:
        return {"doubled": int(row["val"]) * 2}

    b["t"].run(dbl, into="doubled_out")

    max_ran = b.status().aggregate("max(ran_at)").fetchone()
    assert max_ran is not None and max_ran[0] is not None

    cnt = b["t"].count("*").fetchone()
    assert cnt == (3,)

    assert b["t"].sum("val").fetchone() == (35,)
    assert b["t"].min("val").fetchone() == (5,)
    assert b["t"].max("val").fetchone() == (20,)

    grouped = b["t"].group_by("grp").agg("count(*) AS n").order("grp")
    assert isinstance(grouped, laceleaf.Relation)
    assert grouped.fetchone() == ("a", 2)

    # Aggregate has NO stale collection/recipe lineage: .run() refuses cleanly with no_unit_ref.
    agg = b["t"].aggregate("count(*) AS n")
    assert isinstance(agg, laceleaf.Relation)
    assert agg.name is None
    assert agg.fetchone() == (3,)
    with pytest.raises(LaceleafError) as exc:
        agg.run(dbl, into="should_fail")
    assert exc.value.code == "no_unit_ref"


def test_b9_sel_relation_and_reference_relations_support_fetchone_and_nearest(b: laceleaf.Bucket) -> None:
    b.add_table(
        "left_items",
        [
            {"id": "L1", "grp": "g1", "vec": [1.0, 0.0]},
            {"id": "L2", "grp": "g1", "vec": [0.0, 1.0]},
        ],
        key="id",
    )
    b.add_table(
        "right_items",
        [
            {"id": "R1", "grp": "g1", "label": "east", "vec": [1.0, 0.0]},
            {"id": "R2", "grp": "g1", "label": "north", "vec": [0.0, 1.0]},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"first_label": str, "arrow_count": int})
    def inspect_row_ref(row: laceleaf.Row) -> dict[str, Any]:
        ref_rel = row.reference["right_items"]
        assert isinstance(ref_rel, laceleaf.Relation)
        first = ref_rel.order("id").project("label").fetchone()
        all_rows = ref_rel.fetchall()
        tbl = ref_rel.to_arrow_table()
        assert len(all_rows) == tbl.num_rows
        return {"first_label": str(first[0]) if first else "", "arrow_count": tbl.num_rows}

    out_row = b["left_items"].run(inspect_row_ref, into="row_ref_out", reference="right_items")
    assert out_row.summary.failed == 0
    assert sorted(out_row.project("id, first_label, arrow_count").fetchall()) == [
        ("L1", "east", 2),
        ("L2", "east", 2),
    ]

    # Keyed reference also stays wrapped in laceleaf.Relation
    out_keyed = b["left_items"].run(
        inspect_row_ref,
        into="keyed_ref_out",
        reference={"right_items": ("grp", "grp")},
    )
    assert out_keyed.summary.failed == 0
    assert sorted(out_keyed.project("id, first_label, arrow_count").fetchall()) == [
        ("L1", "east", 2),
        ("L2", "east", 2),
    ]

    @laceleaf.tool(input="selection", columns={"sel_first": str, "ref_first": str, "best_match": str})
    def inspect_selection(sel: laceleaf.Selection) -> dict[str, Any]:
        s_rel = sel.relation
        r_rel = sel.reference["right_items"]
        assert isinstance(s_rel, laceleaf.Relation)
        assert isinstance(r_rel, laceleaf.Relation)
        s_first = s_rel.order("id").project("id").fetchone()
        r_first = r_rel.order("id").project("label").fetchone()
        matches = laceleaf.nearest(s_rel, r_rel, left_vec="vec", right_vec="vec", left_key="id", right_key="id", k=1)
        best = matches.best_by_left()["L1"].right_key
        return {
            "sel_first": str(s_first[0]) if s_first else "",
            "ref_first": str(r_first[0]) if r_first else "",
            "best_match": str(best),
        }

    out_sel = b["left_items"].run(inspect_selection, into="sel_ref_out", reference="right_items")
    assert out_sel.summary.failed == 0
    assert out_sel.project("sel_first, ref_first, best_match").fetchall() == [("L1", "east", "R1")]


# ---------------------------------------------------------------------------
# 2. R8: Exclude inherited/table source key columns from Row.cite() inference
# ---------------------------------------------------------------------------


def test_r8_row_cite_excludes_table_and_layer_source_key_columns(b: laceleaf.Bucket, tmp_path: Path) -> None:
    # (a) Keyed table with string key `id` + single non-key text column `body`
    b.add_table(
        "docs",
        [
            {"id": "DOC-001", "body": "Contract awarded to Acme Corp"},
            {"id": "DOC-002", "body": "Bridge repair scheduled"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"tag": str})
    def cite_inferred(row: laceleaf.Row) -> dict[str, Any]:
        quote = "Acme Corp" if row["id"] == "DOC-001" else "Bridge repair"
        return {"tag": "ok", "cite": row.cite(quote)}

    res_docs = b["docs"].run(cite_inferred, into="docs_inferred")
    assert res_docs.summary.failed == 0 and res_docs.summary.with_results == 2
    cites_docs = b["docs_inferred"].order("id").citations()
    assert [(c.field, c.quote) for c in cites_docs] == [("body", "Acme Corp"), ("body", "Bridge repair")]

    # Explicit field="id" still works!
    @laceleaf.tool(columns={"tag": str})
    def cite_explicit_id(row: laceleaf.Row) -> dict[str, Any]:
        return {"tag": "id", "cite": row.cite(row["id"], field="id")}

    res_id = b["docs"].run(cite_explicit_id, into="docs_explicit_id")
    assert res_id.summary.failed == 0
    assert [(c.field, c.quote) for c in b["docs_explicit_id"].order("id").citations()] == [
        ("id", "DOC-001"),
        ("id", "DOC-002"),
    ]

    # Reference rows from keyed table also infer `body`
    @laceleaf.tool(columns={"ok": bool})
    def cite_ref_doc(row: laceleaf.Row) -> dict[str, Any]:
        ref_row = [r for r in row.reference_rows("docs") if r["id"] == "DOC-001"][0]
        return {"ok": True, "cite": ref_row.cite("Acme Corp")}

    b.add_table("triggers", [{"tid": 1}], key="tid")
    res_ref = b["triggers"].run(cite_ref_doc, into="ref_doc_cite", reference="docs")
    assert res_ref.summary.failed == 0
    assert b["ref_doc_cite"].citations()[0].field == "body"

    # (b) File-derived layer with `file` (VARCHAR source key) + single content column `summary`
    pdf = make_pdf(tmp_path / "memo.pdf", ["Acme LLC contract signed"])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"summary": str})
    def summarize_page(page: laceleaf.Page) -> dict[str, Any]:
        return {"summary": page.text(), "cite": page.cite()}

    b.pages("pdfs").run(summarize_page, into="page_summaries")

    @laceleaf.tool(columns={"org": str})
    def cite_summary(row: laceleaf.Row) -> dict[str, Any]:
        return {"org": "Acme", "cite": row.cite("Acme LLC")}

    res_sum = b["page_summaries"].run(cite_summary, into="summary_cites")
    assert res_sum.summary.failed == 0 and res_sum.summary.with_results == 1
    assert b["summary_cites"].citations()[0].field == "summary"

    # Explicit field="file" still works on file-derived layer!
    @laceleaf.tool(columns={"org": str})
    def cite_explicit_file(row: laceleaf.Row) -> dict[str, Any]:
        return {"org": "Acme", "cite": row.cite("memo.pdf", field="file")}

    res_file = b["page_summaries"].run(cite_explicit_file, into="file_explicit_cites")
    assert res_file.summary.failed == 0
    assert b["file_explicit_cites"].citations()[0].field == "file"

    # (c) Multi-non-key text table (id, headline, body) STILL requires field=
    b.add_table(
        "articles",
        [{"id": "A1", "headline": "City Bridge", "body": "Acme LLC contract"}],
        key="id",
    )

    @laceleaf.tool(columns={"org": str})
    def omit_on_multi(row: laceleaf.Row) -> dict[str, Any]:
        return {"org": "Acme", "cite": row.cite("Acme LLC")}

    s_multi = b["articles"].run(omit_on_multi, into="articles_fail").summary
    assert s_multi.failed == 1
    code, msg = b.sql("SELECT code, message FROM articles_fail_status").fetchone()
    assert code == "citation_mismatch"
    assert "headline" in msg and "body" in msg and "'id'" not in msg

    # (d) File-derived layer with >1 non-key text columns (file, text, method) STILL requires field=
    @laceleaf.tool(columns={"text": str, "method": str})
    def ocr_like(page: laceleaf.Page) -> dict[str, Any]:
        return {"text": page.text(), "method": "pdfium", "cite": page.cite()}

    b.pages("pdfs").run(ocr_like, into="ocr_two_text")
    s_ocr = b["ocr_two_text"].run(omit_on_multi, into="ocr_two_fail").summary
    assert s_ocr.failed == 1
    ocr_code, ocr_msg = b.sql("SELECT code, message FROM ocr_two_fail_status").fetchone()
    assert ocr_code == "citation_mismatch"
    assert "text" in ocr_msg and "method" in ocr_msg and "'file'" not in ocr_msg


# ---------------------------------------------------------------------------
# 3. R9: Relation.similar_each() accepts a Relation as `examples`
# ---------------------------------------------------------------------------


def test_r9_similar_each_accepts_relation_matches_dict_and_validates(b: laceleaf.Bucket) -> None:
    b.add_table(
        "left_emb",
        [
            {"lid": "q_east", "vector": [1.0, 0.0, 0.0]},
            {"lid": "q_north", "vector": [0.0, 1.0, 0.0]},
            {"lid": "q_diag", "vector": [0.7, 0.7, 0.0]},
        ],
        key="lid",
    )
    b.add_table(
        "right_emb",
        [
            {"rid": "r1", "label": "east", "vector": [1.0, 0.0, 0.0]},
            {"rid": "r2", "label": "north", "vector": [0.0, 1.0, 0.0]},
            {"rid": "r3", "label": "up", "vector": [0.0, 0.0, 1.0]},
            {"rid": "r4", "label": "east_tie", "vector": [1.0, 0.0, 0.0]},
        ],
        key="rid",
    )

    # 1. Relation-based similar_each matches dict-based similar_each scores & ordering identically
    via_rel = b["right_emb"].similar_each(b["left_emb"], limit=2)
    assert isinstance(via_rel, laceleaf.Relation)
    rel_rows = via_rel.project("query_id, unit_ref, rid, score").fetchall()

    left_dict = {
        str(uref): np.asarray(vec, dtype=np.float64)
        for uref, vec in b["left_emb"].project("unit_ref, vector").fetchall()
    }
    dict_rows = b["right_emb"].similar_each(left_dict, limit=2).project("query_id, unit_ref, rid, score").fetchall()
    assert len(rel_rows) == len(dict_rows) == 6
    for (q1, u1, r1, s1), (q2, u2, r2, s2) in zip(rel_rows, dict_rows, strict=True):
        assert (q1, u1, r1) == (q2, u2, r2)
        assert s1 == pytest.approx(s2)

    # 2. Empty examples Relation returns typed empty Relation with expected schema
    empty_ex = b["left_emb"].filter("false")
    empty_res = b["right_emb"].similar_each(empty_ex, limit=2)
    assert empty_res.columns == ["query_id", *b["right_emb"].columns, "score"]
    assert empty_res.fetchall() == []

    # 3. Custom query_id_column present on examples uses that column directly
    by_lid = b["right_emb"].similar_each(b["left_emb"], limit=1, query_id_column="lid")
    assert by_lid.project("lid, rid").fetchall() == [
        ("q_diag", "r1"),
        ("q_east", "r1"),
        ("q_north", "r2"),
    ]

    # 4. Custom query_id_column NOT present on examples falls back to examples' unit_ref
    by_renamed = b["right_emb"].similar_each(b["left_emb"], limit=1, query_id_column="left_ref")
    assert [r[0] for r in by_renamed.project("left_ref").fetchall()] == sorted(left_dict.keys())

    # 5. Missing vector column on examples raises cleanly
    b.add_table("no_vec", [{"id": "x", "text": "hello"}], key="id")
    with pytest.raises(LaceleafError) as exc_novec:
        b["right_emb"].similar_each(b["no_vec"], limit=1)
    assert exc_novec.value.code == "invalid_argument"

    # 6. Ambiguous vector columns on examples raises unless examples_vector_column= is passed
    b.add_table(
        "two_vecs",
        [{"id": "a", "v1": [1.0, 0.0, 0.0], "v2": [0.0, 1.0, 0.0]}],
        key="id",
    )
    with pytest.raises(LaceleafError) as exc_amb:
        b["right_emb"].similar_each(b["two_vecs"], limit=1)
    assert exc_amb.value.code == "invalid_argument"
    picked_v2 = b["right_emb"].similar_each(b["two_vecs"], limit=1, examples_vector_column="v2")
    assert picked_v2.project("rid").fetchone() == ("r2",)

    # 7. Examples relation without query_id_column or unit_ref raises cleanly
    no_key_ex = b.sql("SELECT vector FROM left_emb")
    with pytest.raises(LaceleafError) as exc_nokey:
        b["right_emb"].similar_each(no_key_ex, limit=1)
    assert exc_nokey.value.code == "invalid_argument"


# ---------------------------------------------------------------------------
# 4. Narrow Broken-Stage LaceleafError Translation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 5. R7: Clearer error message when b.chunks() refuses a saved view
# ---------------------------------------------------------------------------


def test_r7_chunks_saved_view_error_names_stored_source(b: laceleaf.Bucket, tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello world from text file", encoding="utf-8")
    b.add_files("files", [tmp_path / "note.txt"])
    b.format_views()

    for target in ("text", b["text"]):
        with pytest.raises(LaceleafError) as exc:
            b.chunks(target, chars=10)
        assert exc.value.code == "invalid_argument"
        msg = str(exc.value)
        assert "'files'" in msg and "where=" in msg, msg

    # Also works for a saved view over a stored table
    b.add_table("docs", [{"id": 1, "text": "alpha beta"}], key="id")
    b.save_view("recent_docs", "SELECT * FROM docs WHERE id > 0")
    with pytest.raises(LaceleafError) as exc_tbl:
        b.chunks("recent_docs", chars=5)
    assert exc_tbl.value.code == "invalid_argument"
    msg_tbl = str(exc_tbl.value)
    assert "'docs'" in msg_tbl and "where=" in msg_tbl, msg_tbl


# ---------------------------------------------------------------------------
# 6. Codex #5024 review regressions
# ---------------------------------------------------------------------------


def test_b9_bracket_getitem_projection_preserves_laceleaf_relation_without_stale_lineage(b: laceleaf.Bucket) -> None:
    b.add_table("docs", [{"id": "d1", "body": "hello"}], key="id")

    @laceleaf.tool(columns={"v": str})
    def dummy(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": "x"}

    col_attr = b["docs"].id
    col_item = b["docs"]["id"]
    assert isinstance(col_attr, laceleaf.Relation)
    assert isinstance(col_item, laceleaf.Relation)
    assert col_item.name is None
    assert col_attr.fetchone() == ("d1",)
    assert col_item.fetchone() == ("d1",)

    with pytest.raises(LaceleafError) as exc:
        col_item.run(dummy, into="should_not_run")
    assert exc.value.code == "no_unit_ref"


def test_r8_joined_reference_view_does_not_exclude_other_tables_key_column(b: laceleaf.Bucket) -> None:
    b.add_table("docs", [{"id": "k1", "body": "critical evidence text"}], key="id")
    b.add_table("tags", [{"body": "k1"}], key="body")
    b.save_view("quotes", "SELECT d.unit_ref, d.body FROM docs d JOIN tags t ON d.id = t.body")
    b.add_table("triggers", [{"tid": 1}], key="tid")

    @laceleaf.tool(columns={"ok": bool})
    def cite_joined_quote(row: laceleaf.Row) -> dict[str, Any]:
        ref_row = row.reference_rows("quotes")[0]
        return {"ok": True, "cite": ref_row.cite("evidence")}

    unsaved = b["triggers"].run(cite_joined_quote, reference="quotes")
    assert unsaved.summary.failed == 0 and len(unsaved) == 1
    cited = unsaved[0]["cite"][0]
    assert isinstance(cited, laceleaf.Citation)
    assert cited.field == "body" and cited.quote == "evidence"

    out = b["triggers"].run(cite_joined_quote, into="joined_quote_cites", reference="quotes")
    assert out.summary.failed == 0
    assert out.project("cite").fetchone() == ([str(cited)],)


