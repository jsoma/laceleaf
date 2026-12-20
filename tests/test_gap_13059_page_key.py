"""Regression tests for #13059: page_text and ocr_pages reuse page entities across PDF edits."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from conftest import make_pdf, pdf_bytes

import laceleaf
import laceleaf_tools


def _split_ref(unit_ref: str) -> tuple[str, int]:
    entity, sep, version = unit_ref.rpartition(".")
    assert sep == "." and version.isdigit(), f"unexpected unit_ref format: {unit_ref!r}"
    return entity, int(version)


def _bump_mtime(path: Path) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))


def test_read_pages_embedded_edit_reuses_entity_and_marks_downstream_out_of_date(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    pdf_a = make_pdf(folder / "a.pdf", ["Alpha contract version one"])
    make_pdf(folder / "b.pdf", ["Bravo contract version one"])

    b.sync_folder("files", folder)
    laceleaf_tools.read_pages(b, "files", ocr=None)

    assert "key" not in b["page_text"].columns
    emb_before = {r["file"]: r for r in b["page_text_embedded"].rows()}
    assert {r["key"] for r in emb_before.values()} == {"page"}
    a_ent_before, a_ver_before = _split_ref(emb_before["a.pdf"]["unit_ref"])
    b_ref_before = emb_before["b.pdf"]["unit_ref"]
    assert a_ver_before == 0

    @laceleaf.tool(columns={"word_count": int}, version=1)
    def v1(row: laceleaf.Row) -> dict[str, Any]:
        return {"word_count": len((row["text"] or "").split())}

    @laceleaf.tool(columns={"total_words": int}, input="selection", version=1)
    def v2(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"total_words": sum(len((r["text"] or "").split()) for r in sel.rows)}

    b.run(v1, over="page_text", into="v1")
    b.run(v2, over="page_text", group_by="file", into="v2")

    # Edit a.pdf on disk, sync, and re-run read_pages.
    make_pdf(pdf_a, ["Alpha contract version two with extra words"])
    _bump_mtime(pdf_a)
    b.sync_folder("files", folder)
    laceleaf_tools.read_pages(b, "files", ocr=None)

    emb_after = {r["file"]: r for r in b["page_text_embedded"].rows()}
    a_ref_after = emb_after["a.pdf"]["unit_ref"]
    b_ref_after = emb_after["b.pdf"]["unit_ref"]
    a_ent_after, a_ver_after = _split_ref(a_ref_after)

    # Entity prefix is reused with bumped version (not a new .0 entity); untouched b.pdf stays identical.
    assert a_ent_after == a_ent_before
    assert a_ver_after > a_ver_before
    assert b_ref_after == b_ref_before

    # Downstream per-row layer v1 shows 2 rows: 1 done (b.pdf) and 1 out_of_date (a.pdf's new ref).
    v1_status = b.status().filter("layer = 'v1'").rows()
    assert len(v1_status) == 2
    v1_by_ref = {r["unit_ref"]: r["state"] for r in v1_status}
    assert v1_by_ref == {
        b_ref_after: "done",
        a_ref_after: "out_of_date",
    }

    # Downstream grouped layer v2 also shows 1 done (b.pdf) and 1 out_of_date (a.pdf).
    v2_status = b.status().filter("layer = 'v2'").rows()
    assert len(v2_status) == 2
    assert {(r["state"], r["group_keys"]) for r in v2_status} == {
        ("done", '{"file":"b.pdf"}'),
        ("out_of_date", '{"file":"a.pdf"}'),
    }

    # Plan for v1 reports 1 input-changed rerun, 1 reuse, and 0 removals.
    plan = b.plan(v1, over="page_text", into="v1")
    assert (plan.to_run, plan.reused, plan.to_remove, plan.rerun) == (1, 1, 0, {"input changed": 1})

    # Re-running v1 updates a.pdf cleanly and restores 2 done rows.
    res = b.run(v1, over="page_text", into="v1")
    assert res.summary is not None
    assert (res.summary.processed, res.summary.reused) == (1, 1)
    v1_status_after = b.status().filter("layer = 'v1'").rows()
    assert len(v1_status_after) == 2
    assert {r["unit_ref"]: r["state"] for r in v1_status_after} == {
        b_ref_after: "done",
        a_ref_after: "done",
    }
    v1_counts = {r["file"]: r["word_count"] for r in b["v1"].rows()}
    assert v1_counts == {"a.pdf": 7, "b.pdf": 4}

    # Re-running grouped v2 also restores 2 done rows cleanly.
    b.run(v2, over="page_text", group_by="file", into="v2")
    v2_status_after = b.status().filter("layer = 'v2'").rows()
    assert len(v2_status_after) == 2
    assert all(r["state"] == "done" for r in v2_status_after)


def test_read_pages_ocr_edit_reuses_entity_and_marks_downstream_out_of_date(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    engine_name = "test_gap_13059_stub_ocr"
    call_count = 0

    def stub_ocr(_image: Any) -> list[dict[str, Any]]:
        nonlocal call_count
        call_count += 1
        return [{"text": f"SCANNED TEXT PASS {call_count}", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}]

    laceleaf_tools.register_ocr_engine(engine_name, stub_ocr, version="1")
    try:
        folder = tmp_path / "scans"
        folder.mkdir()
        scan_a = folder / "scan_a.pdf"
        scan_b = folder / "scan_b.pdf"
        scan_a.write_bytes(pdf_bytes([b"0.90 g 0 0 100 100 re f"]))
        scan_b.write_bytes(pdf_bytes([b"0.80 g 0 0 100 100 re f"]))

        b.sync_folder("files", folder)
        laceleaf_tools.read_pages(b, "files", ocr=engine_name)

        assert "key" not in b["page_text"].columns
        ocr_before = {r["file"]: r for r in b["page_text_ocr"].rows()}
        assert {r["key"] for r in ocr_before.values()} == {"page"}
        a_ent_before, a_ver_before = _split_ref(ocr_before["scan_a.pdf"]["unit_ref"])
        b_ref_before = ocr_before["scan_b.pdf"]["unit_ref"]
        assert a_ver_before == 0

        @laceleaf.tool(columns={"label": str}, version=1)
        def tag_scan(row: laceleaf.Row) -> dict[str, Any]:
            return {"label": row["text"]}

        b.run(tag_scan, over="page_text", into="v1")

        # Edit scan_a.pdf (different scanned bytes), sync, and re-run read_pages.
        scan_a.write_bytes(pdf_bytes([b"0.50 g 0 0 200 200 re f"]))
        _bump_mtime(scan_a)
        b.sync_folder("files", folder)
        laceleaf_tools.read_pages(b, "files", ocr=engine_name)

        ocr_after = {r["file"]: r for r in b["page_text_ocr"].rows()}
        a_ref_after = ocr_after["scan_a.pdf"]["unit_ref"]
        b_ref_after = ocr_after["scan_b.pdf"]["unit_ref"]
        a_ent_after, a_ver_after = _split_ref(a_ref_after)

        assert a_ent_after == a_ent_before
        assert a_ver_after > a_ver_before
        assert b_ref_after == b_ref_before

        v1_status = b.status().filter("layer = 'v1'").rows()
        assert len(v1_status) == 2
        assert {r["unit_ref"]: r["state"] for r in v1_status} == {
            b_ref_after: "done",
            a_ref_after: "out_of_date",
        }

        plan = b.plan(tag_scan, over="page_text", into="v1")
        assert (plan.to_run, plan.reused, plan.to_remove, plan.rerun) == (1, 1, 0, {"input changed": 1})

        b.run(tag_scan, over="page_text", into="v1")
        v1_status_after = b.status().filter("layer = 'v1'").rows()
        assert len(v1_status_after) == 2
        assert {r["unit_ref"]: r["state"] for r in v1_status_after} == {
            b_ref_after: "done",
            a_ref_after: "done",
        }
    finally:
        laceleaf_tools.unregister_ocr_engine(engine_name)
