"""Call-counting and parity tests for batched `Relation.citations()` and text/HTML span caching."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, pdf_bytes
from read_spy import spy_reads

import laceleaf
from laceleaf import units
from laceleaf.errors import LaceleafError
from laceleaf.media import blobs
from laceleaf.media import byte_facts as cache
from laceleaf.media.byte_facts import BYTE_FACTS

SYNTHETIC_UNIT_PREFIX = "unit:"
# Each citation a read resolves is one lookup in the citation registry, the table behind the `citations` view.
REGISTRY_LOOKUP = "_laceleaf_citations"


def _spy_read_many(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record how many refs each citations.read_many call resolves: the batch, whatever SQL it runs."""
    from laceleaf import citations

    sizes: list[int] = []
    real = citations.read_many

    def counting(core: Any, refs: Any, *args: Any, **kwargs: Any) -> Any:
        refs = list(refs)
        sizes.append(len(refs))
        return real(core, refs, *args, **kwargs)

    monkeypatch.setattr(citations, "read_many", counting)
    return sizes


def _cite_tuple(c: laceleaf.Citation) -> tuple[Any, ...]:
    return (c.ref, c.unit_ref, c.found_in, c.location, c.quote, c.label, c.page, c.text, c.parent)


def _count_pdf_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    reads: list[tuple[str, int]] = []
    real = blobs.pdf_page_text

    def counting(path: str, number: int) -> str:
        reads.append((path, number))
        return real(path, number)

    monkeypatch.setattr(blobs, "pdf_page_text", counting)
    BYTE_FACTS.clear()   # count every extraction from here, including pages the run already read
    return reads


def test_relation_citations_batches_explicit_refs_and_pdf_page_reads(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p1 = " ".join(f"alpha{i:02d}" for i in range(45))
    p2 = " ".join(f"bravo{i:02d}" for i in range(45))
    pdf = make_pdf(tmp_path / "report.pdf", [p1, p2])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"seq": int})
    def emit_multi(page: laceleaf.Page) -> list[dict[str, Any]]:
        prefix = "alpha" if page.number == 1 else "bravo"
        base = 0 if page.number == 1 else 20
        rows = []
        for i in range(20):
            c1 = page.cite(f"{prefix}{2 * i:02d}", label="first")
            c2 = page.cite(f"{prefix}{2 * i + 1:02d}", label="second")
            rows.append({"seq": base + i, "cite": [c1, c2]})
        return rows

    b.pages("pdfs").run(emit_multi, into="findings", strict=True)

    # Capture reference citations via direct bucket.read() before counting.
    raw_ev_refs = [
        r[0]
        for r in b.sql(
            "SELECT e.cite FROM findings f JOIN findings_evidence e ON e.result_ref = f.unit_ref ORDER BY f.seq"
        ).fetchall()
    ]
    assert len(raw_ev_refs) == 80

    pdf_reads = _count_pdf_reads(monkeypatch)
    bucket_reads: list[str] = []
    real_bucket_read = laceleaf.Bucket.read

    def counting_bucket_read(self: laceleaf.Bucket, ref: str | laceleaf.Citation) -> laceleaf.Citation:
        bucket_reads.append(str(ref))
        return real_bucket_read(self, ref)

    monkeypatch.setattr(laceleaf.Bucket, "read", counting_bucket_read)

    reads = spy_reads(monkeypatch, b)
    batches = _spy_read_many(monkeypatch)

    cites = b["findings"].order("seq").citations()
    assert len(cites) == 80
    assert [c.ref for c in cites] == raw_ev_refs
    assert len(pdf_reads) == 2, f"expected 1 pdf_page_text per page (2), got {len(pdf_reads)}"
    assert len(set(pdf_reads)) == 2
    assert len(bucket_reads) == 0, f"expected 0 single-ref bucket.read calls, got {len(bucket_reads)}"
    assert reads.cursors == 1, f"expected 1 batched citations lookup for 40 rows, got {reads.cursors} read cursors"
    assert batches == [80], batches   # one batch for every distinct ref
    assert len(reads.queries(REGISTRY_LOOKUP)) <= 80   # at most one registry query per ref

    # Also verify .evidence.citations() batches explicit refs and reuses the page texts read above.
    pdf_reads.clear()
    bucket_reads.clear()
    reads.clear()
    ev_cites = b["findings"].evidence.citations()
    assert len(ev_cites) == 80
    assert pdf_reads == [], f"expected the cached page texts in .evidence.citations(), got {pdf_reads}"
    assert len(bucket_reads) == 0, f"expected 0 bucket.read calls in .evidence.citations(), got {len(bucket_reads)}"
    assert reads.cursors == 1


def test_relation_citations_parity_order_duplicates_mixed_fallback_and_multi_columns(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(
        tmp_path / "docket.pdf",
        ["Alpha one Bravo two Charlie three Delta four", "Echo five Foxtrot six Golf seven"],
    )
    b.add_files("pdfs", [pdf])

    # Layer 1: single explicit, uncited (no citation), multi-cite row, and duplicate ref across rows.
    # A layer gives `cite` one shape, a list here, so single citations are one-element lists.
    @laceleaf.tool(columns={"seq": int})
    def mixed(page: laceleaf.Page) -> list[dict[str, Any]]:
        if page.number == 1:
            return [
                {"seq": 1, "cite": [page.cite("Alpha one")]},
                {"seq": 2},  # uncited -> no citation
                {"seq": 3, "cite": [page.cite("Bravo two", label="b"), page.cite("Charlie three", label="c")]},
                {"seq": 4, "cite": [page.cite("Alpha one")]},  # duplicate ref matching seq=1
            ]
        return [
            {"seq": 5},  # uncited -> no citation
            {"seq": 6, "cite": [page.cite("Echo five")]},
        ]

    b.pages("pdfs").run(mixed, into="mixed_layer", strict=True)

    # Layer 2: multiple custom Citation columns on one row.
    @laceleaf.tool(columns={"seq": int, "primary_cite": laceleaf.Citation, "secondary_cite": laceleaf.Citation})
    def multi_col(page: laceleaf.Page) -> dict[str, Any]:
        if page.number == 1:
            return {
                "seq": 1,
                "primary_cite": page.cite("Alpha one"),
                "secondary_cite": page.cite("Delta four"),
            }
        return {
            "seq": 2,
            "primary_cite": page.cite("Echo five"),
            "secondary_cite": page.cite("Golf seven"),
        }

    b.pages("pdfs").run(multi_col, into="multi_col_layer", strict=True)

    pdf_reads = _count_pdf_reads(monkeypatch)
    cites = b["mixed_layer"].order("seq").citations()
    assert len(cites) == 5
    # Verify exact order and duplicate ref in place; uncited rows (seq 2 and 5) contribute nothing.
    assert cites[0].quote == "Alpha one"
    assert {cites[1].quote, cites[2].quote} == {"Bravo two", "Charlie three"}
    assert cites[3].quote == "Alpha one"
    assert cites[3].ref == cites[0].ref  # duplicate ref preserved in place
    assert cites[4].quote == "Echo five"
    assert not any(c.ref.startswith(SYNTHETIC_UNIT_PREFIX) for c in cites)
    # Citations over 2 PDF pages read each page only once.
    assert len(pdf_reads) == 2, f"expected 2 PDF page reads for mixed explicit+uncited rows, got {len(pdf_reads)}"
    # Exact parity with bucket.read() for every emitted citation.
    assert [_cite_tuple(c) for c in cites] == [_cite_tuple(b.read(c.ref)) for c in cites]

    # Duplicate rows (e.g. via SQL UNION ALL) preserve duplicate citations in exact order.
    pdf_reads.clear()
    dup_rel = b.sql(
        "SELECT unit_ref, input_unit_ref, seq FROM mixed_layer WHERE seq IN (1, 2) "
        "UNION ALL "
        "SELECT unit_ref, input_unit_ref, seq FROM mixed_layer WHERE seq IN (1, 2)"
    )
    dup_cites = dup_rel.citations()
    assert len(dup_cites) == 2   # seq 1 twice; uncited seq 2 has none
    assert [c.ref for c in dup_cites[:1]] == [c.ref for c in dup_cites[1:]] == [cites[0].ref]
    assert pdf_reads == [], f"expected the cached page 1 text for duplicate rows, got {pdf_reads}"

    # Multiple custom Citation columns per row preserve all columns and read each PDF page once.
    BYTE_FACTS.clear()
    pdf_reads.clear()
    multi_cites = b["multi_col_layer"].order("seq").citations()
    assert len(multi_cites) == 4
    assert {c.quote for c in multi_cites[:2]} == {"Alpha one", "Delta four"}
    assert {c.quote for c in multi_cites[2:]} == {"Echo five", "Golf seven"}
    assert len(pdf_reads) == 2, f"expected 2 PDF page reads for multi-column layer, got {len(pdf_reads)}"
    assert [_cite_tuple(c) for c in multi_cites] == [_cite_tuple(b.read(c.ref)) for c in multi_cites]


def test_uncited_pdf_page_fallback_shares_page_texts(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "minutes.pdf", ["Council agenda page one", "Budget vote page two"])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"seq": int})
    def uncited_rows(page: laceleaf.Page) -> list[dict[str, Any]]:
        base = 0 if page.number == 1 else 20
        return [{"seq": base + i} for i in range(20)]

    b.pages("pdfs").run(uncited_rows, into="uncited", strict=True)
    assert b.sql("SELECT count(*) FROM citations").fetchone() == (0,)

    pdf_reads = _count_pdf_reads(monkeypatch)
    assert b["uncited"].order("seq").citations() == []   # no fallback citation for uncited rows
    assert pdf_reads == []

    # Rows that cite their whole page share one text read per page.
    @laceleaf.tool(columns={"seq": int})
    def page_cited_rows(page: laceleaf.Page) -> list[dict[str, Any]]:
        base = 0 if page.number == 1 else 20
        return [{"seq": base + i, "cite": page.cite()} for i in range(20)]

    b.pages("pdfs").run(page_cited_rows, into="page_cited", strict=True)
    BYTE_FACTS.clear()
    pdf_reads.clear()
    cites = b["page_cited"].order("seq").citations()
    assert len(cites) == 40
    assert len({c.ref for c in cites}) == 2
    assert all(c.quote == "Council agenda page one" for c in cites[:20])
    assert all(c.quote == "Budget vote page two" for c in cites[20:])
    assert len(pdf_reads) == 2, f"expected 1 pdf_page_text per page (2), got {len(pdf_reads)}"
    assert len(set(pdf_reads)) == 2


def test_non_pdf_text_and_html_citations_read_file_once(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    html_path = tmp_path / "filing.html"
    body = "<html><body>" + " ".join(f"<p>item_{i:02d}_payload</p>" for i in range(25)) + "</body></html>"
    html_path.write_text(body, encoding="utf-8")
    b.add_files("web", [html_path])

    @laceleaf.tool(columns={"seq": int})
    def cite_html(f: laceleaf.File) -> list[dict[str, Any]]:
        return [{"seq": i, "cite": f.cite(f"item_{i:02d}_payload")} for i in range(20)]

    b["web"].run(cite_html, into="html_cites", strict=True)

    blob_rel = b.sql("SELECT blob FROM web").fetchone()[0]
    blob_path = str(b.store.root / "blobs" / str(blob_rel))

    read_bytes_calls: list[str] = []
    real_read_bytes = Path.read_bytes

    def counting_read_bytes(self: Path) -> bytes:
        if str(self) == blob_path:
            read_bytes_calls.append(str(self))
        return real_read_bytes(self)

    decode_calls: list[int] = []
    real_decode = cache.decode_text_bytes

    def counting_decode(raw: bytes) -> str:
        decode_calls.append(len(raw))
        return real_decode(raw)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    monkeypatch.setattr(cache, "decode_text_bytes", counting_decode)
    BYTE_FACTS.clear()

    # 1. Relation.rows() reads and decodes the HTML blob ONCE across all 20 citations.
    rows = b["html_cites"].order("seq").rows()
    assert len(rows) == 20
    assert [r["cite"][0].quote for r in rows] == [f"item_{i:02d}_payload" for i in range(20)]
    assert len(read_bytes_calls) == 1, f"rows() read HTML blob {len(read_bytes_calls)} times, expected 1"
    assert len(decode_calls) == 1, f"rows() decoded HTML blob {len(decode_calls)} times, expected 1"

    # 2. Relation.citations() reuses the decoded text: the HTML blob is read once per process.
    read_bytes_calls.clear()
    decode_calls.clear()
    cites = b["html_cites"].order("seq").citations()
    assert len(cites) == 20
    assert [c.quote for c in cites] == [f"item_{i:02d}_payload" for i in range(20)]
    assert read_bytes_calls == [] and decode_calls == []

    # 3. Relation.evidence.citations() as well.
    read_bytes_calls.clear()
    decode_calls.clear()
    ev_cites = b["html_cites"].evidence.citations()
    assert len(ev_cites) == 20
    assert read_bytes_calls == [] and decode_calls == []


def test_parent_page_fallback_shares_page_texts_and_invalid_ref_error_parity(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "packet.pdf", ["Cover page text", "Invoice page text"])
    b.add_files("packets", [pdf])

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def split_doc(f: laceleaf.File) -> dict[str, Any]:
        return {"doc": f.pages(2, 2)}

    b["packets"].run(split_doc, into="splits", strict=True)

    @laceleaf.tool(columns={"seq": int})
    def cite_packet(page: laceleaf.Page) -> dict[str, Any]:
        return {"seq": page.number, "cite": page.cite("Invoice" if page.number == 2 else "Cover")}

    b.pages("packets").run(cite_packet, into="packet_cites", strict=True)
    direct_p2_ref = b.sql("SELECT cite[1] FROM packet_cites WHERE seq = 2").fetchone()[0]

    @laceleaf.tool(columns={"seq": int})
    def cite_made(page: laceleaf.Page) -> dict[str, Any]:
        return {"seq": 1, "cite": page.cite("Invoice")}

    b.pages("splits.doc").run(cite_made, into="made_cites", strict=True)
    made_cite = b["made_cites"].citations()[0]
    parent_ref = made_cite.parent
    # The made document's page 1 points at the whole of packet page 2.
    page2_ref = b.pages("packets").filter("page = 2").project("unit_ref").fetchone()[0]
    assert parent_ref == f"{SYNTHETIC_UNIT_PREFIX}{page2_ref}"

    # Batch-resolving a normal citation on packet page 2 AND the made-doc parent-page ref
    # on that same packet page must share page_texts (1 PDF page read, not 2).
    b.add_table(
        "picked",
        [{"id": 1, "cite": direct_p2_ref}, {"id": 2, "cite": parent_ref}, {"id": 3, "cite": parent_ref}],
        key="id",
        types={"cite": laceleaf.Citation},
    )
    pdf_reads = _count_pdf_reads(monkeypatch)
    resolved = b["picked"].order("id").citations()
    assert len(resolved) == 3
    assert resolved[0].quote == "Invoice"
    assert resolved[1].quote == "Invoice page text"
    assert resolved[2].quote == "Invoice page text"
    assert len(pdf_reads) == 1, f"expected 1 PDF page read across normal + parent_page refs, got {len(pdf_reads)}"

    # An invalid ref is refused when written to a declared Citation column, and raises unknown_ref when read.
    with pytest.raises(LaceleafError) as add_exc:
        b.add_table("picked", [{"id": 4, "cite": "not-a-valid-ref"}], key="id", types={"cite": laceleaf.Citation})
    assert add_exc.value.code == "citation_mismatch"
    assert b.sql("SELECT count(*) FROM picked").fetchone() == (3,)
    with pytest.raises(LaceleafError) as exc:
        b.read("not-a-valid-ref")
    assert exc.value.code == "unknown_ref"


def test_duplicate_refs_have_independent_nested_meta_and_ordered_error_recovery(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    pdf = make_pdf(tmp_path / "memo.pdf", ["Public budget figure $12,345"])
    b.add_files("memos", [pdf])

    @laceleaf.tool(columns={"seq": int})
    def dup_meta_cite(f: laceleaf.File) -> list[dict[str, Any]]:
        c = f.cite("Public budget", page=1, meta={"tags": ["public"]})
        return [{"seq": 1, "cite": c}, {"seq": 2, "cite": c}]

    b["memos"].run(dup_meta_cite, into="dup_meta", strict=True)

    # 1. Duplicate refs returned via layer citations() expose read-only nested metadata.
    layer_cites = b["dup_meta"].order("seq").citations()
    assert len(layer_cites) == 2
    assert layer_cites[0].ref == layer_cites[1].ref
    assert layer_cites[0].meta == {"tags": ["public"]}
    assert layer_cites[1].meta == {"tags": ["public"]}
    with pytest.raises(TypeError):
        layer_cites[0].meta["tags"].append("reviewed")
    with pytest.raises(TypeError):
        layer_cites[0].meta["reviewed"] = True
    assert layer_cites[1].meta == {"tags": ["public"]}

    # Same read-only nested metadata through a table's declared Citation column holding the ref twice.
    dup_ref = layer_cites[0].ref
    b.add_table("dup_table", [{"id": 1, "cite": dup_ref}, {"id": 2, "cite": dup_ref}], key="id", types={"cite": laceleaf.Citation})
    table_cites = b["dup_table"].order("id").citations()
    assert len(table_cites) == 2
    assert table_cites[0].meta == {"tags": ["public"]}
    with pytest.raises(TypeError):
        table_cites[0].meta["tags"].append("table_reviewed")
    with pytest.raises(TypeError):
        table_cites[0].meta["table_reviewed"] = True
    assert table_cites[1].meta == {"tags": ["public"]}

    # 2. First-error ordering parity: ["bogus", missing_pdf_ref] must raise unknown_ref for "bogus"
    #    rather than FileNotFoundError for the later missing PDF blob.
    blob_rel = b.sql("SELECT blob FROM memos").fetchone()[0]
    blob_path = Path(b.path) / "blobs" / blob_rel
    assert blob_path.exists()
    blob_path.unlink()

    with pytest.raises(LaceleafError) as sql_exc:
        b.sql(
            "SELECT cite FROM (VALUES ('bogus'), ($1)) AS t(cite)",
            params=[dup_ref],
        ).citations()
    assert sql_exc.value.code == "unknown_ref"

    # Missing blob on layer citations() raises the same LaceleafError bucket.read() does: the cited file is gone.
    with pytest.raises(LaceleafError) as layer_exc:
        b["dup_meta"].order("seq").citations()
    with pytest.raises(LaceleafError) as read_exc:
        b.read(dup_ref)
    assert layer_exc.value.code == read_exc.value.code == "gone"


def test_relation_citations_unlimited_uses_large_chunks_while_limit_stays_bounded(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unlimited Relation.citations() avoids 256-row chunking while limit= keeps batches small and bounded."""
    b.add_table("items", [{"id": i, "body": f"Clause-{i:04d} body text"} for i in range(320)], key="id")

    @laceleaf.tool(columns={"seq": int})
    def cite_item(row: laceleaf.Row) -> dict[str, Any]:
        return {"seq": row["id"], "cite": row.cite(f"Clause-{row['id']:04d}", field="body")}

    b["items"].run(cite_item, into="many_cites", strict=True)

    reads = spy_reads(monkeypatch, b)
    batches = _spy_read_many(monkeypatch)

    all_cites = b["many_cites"].order("seq").citations()
    assert len(all_cites) == 320
    lookups = len(reads.queries(REGISTRY_LOOKUP))
    assert reads.cursors == 1 and batches == [320], (reads.cursors, batches)
    assert lookups <= 320, lookups

    reads.clear()
    batches.clear()
    top5 = b["many_cites"].order("seq").citations(limit=5)
    assert len(top5) == 5
    assert [c.quote for c in top5] == [f"Clause-{i:04d}" for i in range(5)]
    lookups = len(reads.queries(REGISTRY_LOOKUP))
    assert reads.cursors == 1 and batches == [5], (reads.cursors, batches)   # limit= bounds the batch
    assert lookups <= 5, lookups


def test_bucket_cite_and_read_reuse_warm_materialized_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated `b.cite()` and `b.read()` reuse `Bucket`'s warm materialized handle without opening
    `_read_cursor`, skip redundant `_is_cite_carried()` on row citations, and match cold `Core` parity."""
    import importlib

    from laceleaf.citations import CITATION_REGISTRY_NAME

    citations_read: Any = importlib.import_module("laceleaf.citations.read")

    files_dir = tmp_path / "docs"
    files_dir.mkdir()
    paths = []
    for i in range(12):
        p = files_dir / f"doc_{i:02d}.txt"
        p.write_text(f"Record {i:02d}: Vendor_{i:02d} approved invoice INV-{i:02d}.\n", encoding="utf-8")
        paths.append(p)

    root = tmp_path / "warm_bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_files("inbox", paths)

        @laceleaf.tool(columns={"summary": str})
        def summarize(f: laceleaf.File) -> dict[str, Any]:
            num = Path(f.file).stem.split("_")[1]
            return {"summary": f"Summary Vendor_{num}", "cite": f.cite(f"Vendor_{num}")}

        @laceleaf.tool(columns={"category": str, "evidence": laceleaf.Citation})
        def categorize(row: laceleaf.Row) -> dict[str, Any]:
            return {"category": f"cat_{row['summary'][-2:]}", "evidence": row.cite(row["summary"], field="summary")}

        b["inbox"].run(summarize, into="summaries", strict=True)
        b["summaries"].run(categorize, into="doc_categories", strict=True)

        rows = b.sql("SELECT unit_ref, category, evidence FROM doc_categories ORDER BY unit_ref").fetchall()
        assert len(rows) == 12

        # Warm connection should materialize both layer tables and `_laceleaf_citations`.
        assert b._warm_conn is not None and b._warm_conn.con is not None
        warm_con = b._warm_conn.con
        mat_tables = {
            str(name)[: -len("$mat")]
            for (name,) in warm_con.execute(
                "SELECT table_name FROM duckdb_tables() "
                "WHERE NOT internal AND NOT temporary AND database_name = current_database() "
                "AND schema_name = '_laceleaf' AND ends_with(table_name, '$mat')"
            ).fetchall()
        }
        assert {"summaries", "doc_categories", CITATION_REGISTRY_NAME} <= mat_tables

        reads = spy_reads(monkeypatch, b)
        carried_calls: list[str] = []
        orig_carried = citations_read._is_cite_carried

        def spy_carried(con: Any, rev: Any, ref_str: str, *, target_unit_ref: str) -> bool:
            carried_calls.append(ref_str)
            return bool(orig_carried(con, rev, ref_str, target_unit_ref=target_unit_ref))

        monkeypatch.setattr(citations_read, "_is_cite_carried", spy_carried)

        # Sequential b.cite() calls reuse the warm handle, open 0 `_read_cursor`s, and skip `_is_cite_carried`.
        warm_cites = [b.cite(uref, cat, field="category") for uref, cat, _ in rows]
        assert reads.cursors == 0
        assert carried_calls == []
        assert b._warm_conn is not None and b._warm_conn.con is warm_con
        assert all(len(c.chain()) == 3 for c in warm_cites)

        # Sequential b.read() calls reuse the same warm handle with 0 `_read_cursor`s and 1 carried check each.
        warm_reads = [b.read(ev) for _, _, ev in rows]
        assert reads.cursors == 0
        assert len(carried_calls) == len(rows)
        assert b._warm_conn is not None and b._warm_conn.con is warm_con

        # Exact parity with cold `Core.cite()` / `Core.read()` on a fresh bucket open.
        with laceleaf.open(root) as cold:
            cold_cites = [cold.core.cite(uref, cat, field="category") for uref, cat, _ in rows]
            cold_reads = [cold.core.read(ev) for _, _, ev in rows]
            assert [_cite_tuple(c) for c in warm_cites] == [_cite_tuple(c) for c in cold_cites]
            assert [_cite_tuple(c) for c in warm_reads] == [_cite_tuple(c) for c in cold_reads]


def test_bucket_cite_and_read_edge_cases_parity(tmp_path: Path) -> None:
    """Warm `b.cite()` / `b.read()` preserve exact behavior for unsaved citations, deleted/gone parent targets,
    read-only snapshot buckets, closed buckets, and attached citations."""
    root = tmp_path / "edge_bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table("src", [{"id": 1, "body": "origin text"}, {"id": 2, "body": "keep text"}], key="id")
        u1, u2 = [r[0] for r in b.sql("SELECT unit_ref FROM src ORDER BY id").fetchall()]

        # 1. Unsaved citation minted via `b.cite()` is immediately readable via warm `b.read()`.
        c_unsaved = b.cite(u1, "origin", field="body")
        assert c_unsaved.ref in b.core._unsaved_cites
        assert b.read(c_unsaved.ref).quote == "origin"

        # Persist citations and snapshot for read-only bucket check.
        c_keep = b.cite(u2, "keep", field="body")
        b.add_table(
            "carrier",
            [{"id": 1, "note": "row one", "cite": c_unsaved}, {"id": 2, "note": "row two", "cite": c_keep}],
            key="id",
            types={"cite": laceleaf.Citation},
        )
        b.snapshot("snap_ro")

        # 2. Deleted/gone parent target: `b.cite(carrier_ref)` still detects gone parent (chain truncates
        #    identically to cold `core.cite`) and `b.read(c_unsaved.ref)` raises `gone`.
        b.delete_rows("src", 1)
        carrier1_row = b.sql("SELECT unit_ref FROM carrier WHERE id = 1").fetchone()
        assert carrier1_row is not None
        carrier1_ref = str(carrier1_row[0])
        c_on_carrier = b.cite(carrier1_ref, "row one", field="note")
        c_on_carrier_cold = b.core.cite(carrier1_ref, "row one", field="note")
        assert _cite_tuple(c_on_carrier) == _cite_tuple(c_on_carrier_cold)
        assert [c.ref for c in c_on_carrier.chain()] == [c_on_carrier.ref]
        with pytest.raises(LaceleafError) as gone_exc:
            b.read(c_unsaved.ref)
        assert gone_exc.value.code == "gone"

        # 3. Attached citation read via warm handle.
        att_ref = "edition/ed1/docs:1.0#deadbeef00000001"
        b.core.register_attached_edition("ed1", carried_refs=[att_ref])
        b.add_table("att_tbl", [{"id": 1, "cite": att_ref}], key="id", types={"cite": laceleaf.Citation})
        att_cite = b.read(att_ref)
        assert att_cite.ref == att_ref
        assert att_cite.unit_ref == "docs:1.0"

    # 4. Read-only snapshot bucket supports both `b.cite()` and `b.read()`, and raises `closed` after close.
    b_ro = laceleaf.open(root, snapshot="snap_ro")
    try:
        ro_read = b_ro.read(c_unsaved.ref)
        assert ro_read.quote == "origin"
        ro_row = b_ro.sql("SELECT unit_ref FROM carrier WHERE id = 1").fetchone()
        assert ro_row is not None
        ro_carrier1 = str(ro_row[0])
        ro_cite = b_ro.cite(ro_carrier1, "row one", field="note")
        assert [c.quote for c in ro_cite.chain()] == ["row one", "origin"]
    finally:
        b_ro.close()

    with pytest.raises(LaceleafError) as closed_read:
        b_ro.read(c_unsaved.ref)
    assert closed_read.value.code == "closed"
    with pytest.raises(LaceleafError) as closed_cite:
        b_ro.cite(ro_carrier1, "row one", field="note")
    assert closed_cite.value.code == "closed"


def test_is_cite_carried_prioritizes_files_public_view_and_cited_relations(tmp_path: Path) -> None:
    """`_is_cite_carried` and `_find_carried_cites` prioritize relations citing or depending on a
    `_files__<name>` collection's public view (`inbox`) ahead of alphabetically earlier unrelated relations,
    while still scanning remaining relations as a fallback."""
    import dataclasses
    import importlib
    import types

    citations_read: Any = importlib.import_module("laceleaf.citations.read")

    txt = tmp_path / "memo.txt"
    txt.write_text("Contract awarded to Northstar Builders.\n", encoding="utf-8")

    with laceleaf.open(tmp_path / "prio_bucket", create=True) as b:
        b.add_files("inbox", [txt])
        b.add_table("misc", [{"id": 1, "body": "misc body"}], key="id")
        misc_row = b.sql("SELECT unit_ref FROM misc").fetchone()
        assert misc_row is not None
        b.add_table(
            "aaa_other",
            [{"id": 1, "cite": b.cite(str(misc_row[0]), "misc", field="body")}],
            key="id",
            types={"cite": laceleaf.Citation},
        )

        @laceleaf.tool(columns={"summary": str})
        def summarize(f: laceleaf.File) -> dict[str, Any]:
            return {"summary": "Northstar", "cite": f.cite("Northstar")}

        b["inbox"].run(summarize, into="zzz_summaries", strict=True)
        cite_row = b.sql("SELECT cite[1] FROM zzz_summaries").fetchone()
        unit_row = b.sql("SELECT unit_ref FROM inbox").fetchone()
        assert cite_row is not None and unit_row is not None
        inbox_cite_ref, inbox_unit_ref = str(cite_row[0]), str(unit_row[0])

        c_fallback = b.cite(inbox_unit_ref, "Builders")
        b.add_table("mmm_fallback", [{"id": 1, "cite": c_fallback}], key="id", types={"cite": laceleaf.Citation})

        cur, handle = b._cursor_with_handle()
        rev = handle.rev

        # 1. With normal metadata (`cited_relations` + `dependencies`), `zzz_summaries` comes ahead of `aaa_other`.
        ordered = [d.name for d in citations_read._prioritized_citing_relations(rev, (inbox_unit_ref,))]
        assert ordered.index("zzz_summaries") < ordered.index("aaa_other")
        assert ordered.index("mmm_fallback") < ordered.index("aaa_other")

        # 2. Even without `cited_relations`, `_files_public_view` maps `_files__inbox` -> `inbox` so
        #    `zzz_summaries` (which depends on `inbox`) is STILL prioritized before `aaa_other` and `mmm_fallback`.
        stripped_rels = {
            name: dataclasses.replace(desc, meta={k: v for k, v in desc.meta.items() if k != "cited_relations"})
            for name, desc in rev.relations.items()
        }
        stripped_rev: Any = types.SimpleNamespace(revision=rev.revision, relations=stripped_rels)
        ordered_no_meta = [d.name for d in citations_read._prioritized_citing_relations(stripped_rev, (inbox_unit_ref,))]
        assert ordered_no_meta[0] == "zzz_summaries"
        assert ordered_no_meta.index("zzz_summaries") < ordered_no_meta.index("aaa_other")

        # Verify `_is_cite_carried` queries only `zzz_summaries` (1 query, not `aaa_other`) when finding `inbox_cite_ref`.
        scanned: list[str] = []

        class _SpyCon:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def execute(self, sql: str, params: Any = None) -> Any:
                scanned.append(sql)
                return self._inner.execute(sql, params)

        spy = _SpyCon(cur.cursor())
        try:
            assert citations_read._is_cite_carried(spy, stripped_rev, inbox_cite_ref, target_unit_ref=inbox_unit_ref)
            assert len(scanned) == 1 and '"zzz_summaries"' in scanned[0]

            # 3. Fallback scan still finds `c_fallback` in `mmm_fallback` even without `cited_relations` or `inbox` dep.
            scanned.clear()
            assert citations_read._is_cite_carried(spy, stripped_rev, c_fallback.ref, target_unit_ref=inbox_unit_ref)
            assert any('"mmm_fallback"' in s for s in scanned)
            assert citations_read._find_carried_cites(
                spy, stripped_rev, {inbox_cite_ref: inbox_unit_ref, c_fallback.ref: inbox_unit_ref}
            ) == {inbox_cite_ref, c_fallback.ref}
        finally:
            spy._inner.close()


def test_file_cites_read_each_page_text_once_and_equal_a_fresh_extraction(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    words = [f"w{i:02d}" for i in range(12)]
    paths = []
    for tag in "abcd":
        # Each page wraps a phrase past a margin number, then lists the words.
        contents = [
            f"BT /F1 12 Tf 300 720 Td (exemption for {tag} political) Tj ET "
            f"BT /F1 10 Tf 40 706 Td (2{page}) Tj ET "
            f"BT /F1 12 Tf 100 706 Td (subdivision. All) Tj ET "
            f"BT /F1 12 Tf 72 680 Td ({' '.join(f'{tag}{page}{w}' for w in words)}) Tj ET".encode("latin-1")
            for page in (1, 2)
        ]
        paths.append(tmp_path / f"bill_{tag}.pdf")
        paths[-1].write_bytes(pdf_bytes(contents))
    b.add_files("bills", paths)

    page_text = blobs.pdf_page_text   # not counted
    reads = _count_pdf_reads(monkeypatch)
    made: list[tuple[str, str, str, int, dict[str, Any], laceleaf.Citation]] = []

    @laceleaf.tool(columns={"page": int})
    def cites(f: laceleaf.File) -> list[dict[str, Any]]:
        out = []
        for page in (1, 2):
            text = page_text(f.path, page)
            first, first_end = text.index("exemption"), text.index(" political") + len(" political")
            second = text.index("subdivision")
            args: list[dict[str, Any]] = [{"spans": [(first, first_end), (second, second + len("subdivision"))]}]
            for word in words:
                start = text.index(word)
                args.append({"start": start, "end": start + len(word), "label": word})
            for kwargs in args:
                cite = f.cite(page=page, **kwargs)
                made.append((f.ref, f.file, f.path, page, kwargs, cite))
                out.append({"page": page, "cite": cite})
        return out

    b.run(cites, over="bills", into="cites", strict=True, parallel=4)
    assert len(reads) == len(set(reads)) == 4 * 2   # once per (file, page), not once per citation
    assert len(made) == 4 * 2 * (1 + len(words))
    for ref, file, path, page, kwargs, cite in made:
        fresh = units._span_cite(
            units.page_ref(ref, page), file, page_text(path, page), None, page=page, path=path, **kwargs
        )
        want = (fresh.ref, fresh.quote, fresh.location, fresh.highlights())
        stored = b.read(cite.ref)
        assert (cite.ref, cite.quote, cite.location, cite.highlights()) == want and cite.text == fresh.text
        assert (stored.ref, stored.quote, stored.location, stored.highlights()) == want
        if "spans" in kwargs:
            assert len(cite.location.ranges) == 2 and cite.quote.endswith(" political subdivision")
