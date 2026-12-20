"""Tests for `Citation.file` across direct, multi-hop, closed-bucket, table-only, and attached citations."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf
from read_spy import spy_reads

import laceleaf


def _scalar(b: laceleaf.Bucket, sql: str) -> str:
    row = b.sql(sql).fetchone()
    assert row is not None
    return str(row[0])


def _build_pdf_layers(tmp_path: Path) -> tuple[laceleaf.Bucket, Path]:
    b = laceleaf.open(tmp_path / "bucket", create=True)
    pdf = make_pdf(tmp_path / "report.pdf", ["Alpha Beta Gamma Delta", "Second Page Words"])
    b.add_files("docs", [pdf])

    @laceleaf.tool(columns={"body": str})
    def l1(page: laceleaf.Page) -> list[dict[str, Any]]:
        if page.number != 1:
            return []
        return [{"body": "Alpha Beta Gamma", "cite": page.cite("Alpha Beta Gamma")}]

    @laceleaf.tool(columns={"body": str})
    def l2(row: laceleaf.Row) -> dict[str, Any]:
        return {"body": "Alpha Beta", "cite": row.cite("Alpha Beta", field="body")}

    @laceleaf.tool(columns={"body": str})
    def l3(row: laceleaf.Row) -> dict[str, Any]:
        return {"body": "Alpha", "cite": row.cite("Alpha", field="body")}

    @laceleaf.tool(columns={"body": str})
    def l4(row: laceleaf.Row) -> dict[str, Any]:
        return {"body": "Alpha", "cite": row.cite("Alpha", field="body")}

    b.pages("docs").run(l1, into="l1", strict=True)
    b["l1"].run(l2, into="l2", strict=True)
    b["l2"].run(l3, into="l3", strict=True)
    b["l3"].run(l4, into="l4", strict=True)
    return b, pdf


def test_direct_file_citations_txt_and_pdf(b: laceleaf.Bucket, tmp_path: Path) -> None:
    txt = tmp_path / "doc.txt"
    txt.write_text("Hello world from plain text.", encoding="utf-8")
    nested_dir = tmp_path / "sub"
    nested_dir.mkdir()
    nested = nested_dir / "memo.txt"
    nested.write_text("Nested memo contents.", encoding="utf-8")
    pdf = make_pdf(tmp_path / "report.pdf", ["First page body", "Second page body"])

    b.add_files("files", [txt, nested, pdf], root=tmp_path)

    rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}
    txt_span = b.cite(rows["doc.txt"], "Hello world")
    txt_whole = b.cite(rows["doc.txt"])
    nested_span = b.cite(rows["sub/memo.txt"], "Nested memo")
    pdf_span = b.cite(rows["report.pdf"], "Second page", page=2)
    pdf_box = b.cite(rows["report.pdf"], page=1, bbox=(0.1, 0.1, 0.8, 0.3))
    pdf_whole = b.cite(rows["report.pdf"])

    assert txt_span.file == "doc.txt"
    assert txt_whole.file == "doc.txt"
    assert nested_span.file == "sub/memo.txt"
    assert pdf_span.file == "report.pdf"
    assert pdf_box.file == "report.pdf"
    assert pdf_whole.file == "report.pdf"

    # Synthetic whole-unit refs read back via b.read() also carry .file.
    assert b.read(f"unit:{rows['doc.txt']}").file == "doc.txt"
    assert b.read(f"unit:{rows['report.pdf'].replace('.', 'p2.')}").file == "report.pdf"


def test_single_and_multihop_layer_citations_zero_extra_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b, _ = _build_pdf_layers(tmp_path)
    try:
        reads = spy_reads(monkeypatch, b)

        for layer, expected_depth in (("l1", 1), ("l2", 2), ("l3", 3), ("l4", 4)):
            row = b[layer].rows()[0]
            ref = _scalar(b, f"SELECT cite[1] FROM {layer}")
            row_uref = str(row["unit_ref"])

            c_from_read = b.read(ref)
            c_from_cites = b[layer].citations()[0]
            c_from_rows = row["cite"][0]
            c_from_cite_span = b.cite(row_uref, "Alpha", field="body")
            c_from_cite_whole = b.cite(row_uref)

            reads.clear()
            assert c_from_read.file == "report.pdf"
            assert c_from_cites.file == "report.pdf"
            assert c_from_rows.file == "report.pdf"
            assert c_from_cite_span.file == "report.pdf"
            assert c_from_cite_whole.file == "report.pdf"
            assert reads.cursors == 0
            assert reads.queries("_laceleaf_citations") == []

            # Every intermediate ancestor in .chain() also has .file populated with 0 extra DB reads.
            chain = c_from_read.chain()
            assert len(chain) == expected_depth
            assert all(node.file == "report.pdf" for node in chain)
            assert reads.cursors == 0
            assert reads.queries("_laceleaf_citations") == []
    finally:
        b.close()


def test_file_property_works_after_bucket_close(tmp_path: Path) -> None:
    b, _ = _build_pdf_layers(tmp_path)
    ref = _scalar(b, "SELECT cite[1] FROM l4")
    row_uref = _scalar(b, "SELECT unit_ref FROM l4")

    # Do not touch `.file` before closing the bucket.
    c_read = b.read(ref)
    c_rel = b["l4"].citations()[0]
    c_row = b["l4"].rows()[0]["cite"][0]
    c_minted = b.cite(row_uref, "Alpha", field="body")
    chain_before_close = c_read.chain()
    b.close()

    assert c_read.file == "report.pdf"
    assert c_rel.file == "report.pdf"
    assert c_row.file == "report.pdf"
    assert c_minted.file == "report.pdf"
    assert [node.file for node in chain_before_close] == ["report.pdf"] * 4


def test_table_only_citations_return_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = laceleaf.open(tmp_path / "bucket", create=True)
    b.add_table("notes", pa.table({"id": [1], "body": ["Harbor Pumps won the contract"]}), key="id")

    @laceleaf.tool(columns={"who": str})
    def extract(row: laceleaf.Row) -> dict[str, Any]:
        return {"who": "Harbor Pumps", "cite": row.cite("Harbor Pumps", field="body")}

    @laceleaf.tool(columns={"summary": str})
    def relay(row: laceleaf.Row) -> dict[str, Any]:
        return {"summary": row["who"], "cite": row.cite(row["who"], field="who")}

    b.run(extract, over="notes", into="found", strict=True)
    b.run(relay, over="found", into="relayed", strict=True)

    note_uref = _scalar(b, "SELECT unit_ref FROM notes")
    relayed_uref = _scalar(b, "SELECT unit_ref FROM relayed")
    found_ref = _scalar(b, "SELECT cite[1] FROM found")
    relayed_ref = _scalar(b, "SELECT cite[1] FROM relayed")

    c_direct_table = b.cite(note_uref, "Harbor Pumps", field="body")
    c_found_read = b.read(found_ref)
    c_relayed_read = b.read(relayed_ref)
    c_relayed_cites = b["relayed"].citations()[0]
    c_relayed_row = b["relayed"].rows()[0]["cite"][0]
    c_relayed_minted = b.cite(relayed_uref, "Harbor Pumps", field="summary")

    reads = spy_reads(monkeypatch, b)
    for cite in (
        c_direct_table,
        c_found_read,
        c_relayed_read,
        c_relayed_cites,
        c_relayed_row,
        c_relayed_minted,
    ):
        assert cite.file is None
        assert cite.found_in in ("notes", "found", "relayed")
    assert all(node.file is None for node in c_relayed_read.chain())
    assert reads.cursors == 0

    b.close()
    assert c_direct_table.file is None
    assert c_found_read.file is None
    assert c_relayed_read.file is None
    assert c_relayed_cites.file is None
    assert c_relayed_row.file is None
    assert c_relayed_minted.file is None


def _publish_attached_desk(tmp_path: Path) -> str:
    """Create and publish a source bucket with both file-backed and table-only layers."""
    desk = laceleaf.open(tmp_path / "desk", create=True)
    desk.add_files("files", [make_pdf(tmp_path / "acme.pdf", ["Vendor Acme total 100"])])
    desk.add_table("ledger", pa.table({"id": [1], "vendor": ["Acme"], "note": ["Acme ledger entry"]}), key="id")

    @laceleaf.tool(columns={"vendor": str, "amount": int})
    def vendor_line(page: laceleaf.Page) -> dict[str, Any]:
        return {"vendor": "Acme", "amount": 100, "cite": page.cite("Acme total 100")}

    @laceleaf.tool(columns={"vendor": str, "summary": str})
    def vendor_layer2(row: laceleaf.Row) -> dict[str, Any]:
        return {"vendor": row["vendor"], "summary": "Acme", "cite": row.cite("Acme", field="vendor")}

    @laceleaf.tool(columns={"vendor": str})
    def ledger_hit(row: laceleaf.Row) -> dict[str, Any]:
        return {"vendor": row["vendor"], "cite": row.cite("Acme ledger", field="note")}

    desk.pages("files").run(vendor_line, into="vendors", strict=True)
    desk["vendors"].run(vendor_layer2, into="vendors_l2", strict=True)
    desk["ledger"].run(ledger_hit, into="table_hits", strict=True)
    url = (tmp_path / "remote").as_uri()
    desk.publish(url)
    desk.close()
    return url


def test_attached_edition_citations_expose_attached_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    url = _publish_attached_desk(tmp_path)

    beat = laceleaf.open(tmp_path / "beat", create=True)
    beat.add_table("targets", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
    beat.attach("docs", url)

    @laceleaf.tool(columns={"label_text": str})
    def pull_direct(row: laceleaf.Row) -> dict[str, Any]:
        cite = row.reference["docs.vendors"].project("cite").fetchone()[0]
        return {"label_text": "Acme direct", "cite": cite}

    @laceleaf.tool(columns={"label_text": str})
    def pull_chained(row: laceleaf.Row) -> dict[str, Any]:
        cite = row.reference["docs.vendors_l2"].project("cite").fetchone()[0]
        return {"label_text": "Acme chained", "cite": cite}

    @laceleaf.tool(columns={"label_text": str})
    def pull_table(row: laceleaf.Row) -> dict[str, Any]:
        cite = row.reference["docs.table_hits"].project("cite").fetchone()[0]
        return {"label_text": "Acme table", "cite": cite}

    @laceleaf.tool(columns={"note": str})
    def local_hop(row: laceleaf.Row) -> dict[str, Any]:
        return {"note": row["label_text"], "cite": row.cite(row["label_text"], field="label_text")}

    beat.run(pull_direct, over="targets", reference={"docs.vendors": "vendor"}, into="hit_direct", strict=True)
    beat.run(pull_chained, over="targets", reference={"docs.vendors_l2": "vendor"}, into="hit_chained", strict=True)
    beat.run(pull_table, over="targets", reference={"docs.table_hits": "vendor"}, into="hit_table", strict=True)
    beat.run(local_hop, over="hit_direct", into="local_over_direct", strict=True)
    beat.run(local_hop, over="hit_chained", into="local_over_chained", strict=True)
    beat.run(local_hop, over="hit_table", into="local_over_table", strict=True)

    c_direct = beat["hit_direct"].citations()[0]
    c_chained = beat["hit_chained"].citations()[0]
    c_local_direct = beat["local_over_direct"].citations()[0]
    c_local_chained = beat["local_over_chained"].citations()[0]
    c_table = beat["hit_table"].citations()[0]
    c_local_table = beat["local_over_table"].citations()[0]

    reads = spy_reads(monkeypatch, beat)
    assert [c.file for c in (c_direct, c_chained, c_local_direct, c_local_chained)] == ["acme.pdf"] * 4
    assert reads.cursors == 0
    assert (c_table.file, c_local_table.file) == (None, None)

    chain = c_local_chained.chain()
    assert len(chain) >= 2
    assert all(node.file == "acme.pdf" for node in chain)

    beat.close()
    assert [c.file for c in (c_direct, c_chained, c_local_direct, c_local_chained)] == ["acme.pdf"] * 4
    assert (c_table.file, c_local_table.file) == (None, None)


def test_unseeded_fallback_and_derived_document(tmp_path: Path) -> None:
    b, _ = _build_pdf_layers(tmp_path)
    try:
        # Unseeded citation (manually constructed with _file=None) falls back to walking chain().
        c_l2 = b["l2"].citations()[0]
        unseeded = dataclasses.replace(c_l2, _file=None)
        assert unseeded._file is None
        assert unseeded.file == "report.pdf"

        # Detached non-file citation with no bucket returns None.
        detached = laceleaf.Citation("t:1.0#body:0-4", "t:1.0", "t", laceleaf.TextSpan(0, 4, field="body"), quote="body")
        assert detached.file is None

        # Derived document (`split.doc`): first file citation in chain() wins.
        @laceleaf.tool(columns={"doc": laceleaf.Document})
        def split_doc(f: laceleaf.File) -> dict[str, Any]:
            return {"doc": f.pages(2, 2)}

        @laceleaf.tool(columns={"word": str})
        def cite_split(page: laceleaf.Page) -> dict[str, Any]:
            return {"word": "Second Page", "cite": page.cite("Second Page")}

        @laceleaf.tool(columns={"word": str})
        def over_split(row: laceleaf.Row) -> dict[str, Any]:
            return {"word": row["word"], "cite": row.cite(row["word"], field="word")}

        b["docs"].run(split_doc, into="split", strict=True)
        b.pages("split.doc").run(cite_split, into="split_hits", strict=True)
        b["split_hits"].run(over_split, into="split_l2", strict=True)

        c_split_l2 = b["split_l2"].citations()[0]
        chain = c_split_l2.chain()
        assert len(chain) == 3
        # chain[0] is split_l2 row -> lands on chain[1] (split.doc file); chain[2] is original report.pdf.
        assert chain[1].path is not None
        assert c_split_l2.file == chain[1].found_in
        assert chain[1].file == chain[1].found_in
        assert chain[2].file == "report.pdf"
    finally:
        b.close()


def test_located_offline_citation_file_and_legacy_none() -> None:
    """`Located` citations return their recorded logical filename, or None when absent (never the SHA256 blob key)."""
    from laceleaf.sources.attach import Located

    digest_blob = "a" * 64 + ".pdf"
    with_name = Located(
        ref="ed:abc/files:1p1.0#0-4",
        unit_ref="ed:abc/files:1p1.0#0-4",
        found_in=digest_blob,
        location=laceleaf.TextSpan(0, 4, page=1),
        quote="Acme",
        _text="Acme",
        _path=f"/tmp/blobs/{digest_blob}",
        _file="acme.pdf",
    )
    assert with_name.file == "acme.pdf"

    legacy_without_name = Located(
        ref="ed:abc/files:1p1.0#0-4",
        unit_ref="ed:abc/files:1p1.0#0-4",
        found_in=digest_blob,
        location=laceleaf.TextSpan(0, 4, page=1),
        quote="Acme",
        _text="Acme",
        _path=f"/tmp/blobs/{digest_blob}",
        _file=None,
    )
    assert legacy_without_name.file is None
