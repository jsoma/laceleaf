"""Parity, caching, PDFium reuse, and handle-cleanup tests for citation display (`chain()`, `highlights()`, `show()`)."""
from __future__ import annotations

import copy
import dataclasses
import gc
import os
import pickle
import weakref
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest
from conftest import make_pdf, pdf_bytes
from read_spy import ReadLog, spy_reads

import laceleaf
import laceleaf_tools
from laceleaf.errors import LaceleafError
from laceleaf.pdfs import ops as pdf_ops
from laceleaf.storage.shards import objects
from laceleaf.units import pdf_geometry

# Each citation a read resolves is one lookup in the citation registry, the table behind the `citations` view.
REGISTRY_LOOKUP = "_laceleaf_citations"

WRAPPED_STREAM = (
    b"BT /F1 12 Tf 300 720 Td (exemption for \\(name of the political) Tj ET "
    b"BT /F1 10 Tf 40 706 Td (23) Tj ET "
    b"BT /F1 12 Tf 100 706 Td (subdivision\\). All) Tj ET"
)


class _PdfDocTracker:
    """Wrap `pdfium.PdfDocument` to count opens, closes, and live handles."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.opened: list[str] = []
        self.closed: int = 0
        self.live: int = 0
        real_cls = pdfium.PdfDocument
        tracker = self

        class TrackedPdfDocument(real_cls):  # type: ignore[valid-type,misc]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._tracker_closed = False
                tracker.opened.append(str(args[0]) if args else "")
                tracker.live += 1

            def close(self) -> None:
                if not getattr(self, "_tracker_closed", False):
                    self._tracker_closed = True
                    tracker.closed += 1
                    tracker.live -= 1
                super().close()

        pdf_ops.close_pdf_docs()
        monkeypatch.setattr(pdfium, "PdfDocument", TrackedPdfDocument)


def _manual_chain(bucket: laceleaf.Bucket, start: laceleaf.Citation) -> tuple[laceleaf.Citation, ...]:
    """Reference step-by-step chain resolution via `bucket.read()`."""
    items = [start]
    seen = {start.ref}
    next_ref = start.parent
    while next_ref is not None and next_ref not in seen:
        seen.add(next_ref)
        try:
            parent = bucket.read(next_ref)
        except LaceleafError:
            break
        items.append(parent)
        next_ref = parent.parent
    return tuple(items)


def _chain_signature(chain: tuple[laceleaf.Citation, ...]) -> list[tuple[Any, ...]]:
    return [
        (c.ref, c.unit_ref, c.found_in, c.location, c.quote, c.parent, c.path, c.page, c.label, c.meta)
        for c in chain
    ]


def _build_depth3_bucket(tmp_path: Path) -> tuple[laceleaf.Bucket, Path]:
    b = laceleaf.open(tmp_path / "bucket", create=True)
    pdf = make_pdf(tmp_path / "doc.pdf", ["Alpha Beta Gamma Delta", "Page Two Text"])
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


class _CitationReads:
    """The citation-registry lookups a bucket's reads make: one per citation resolved from the database."""

    def __init__(self, log: ReadLog) -> None:
        self._log = log

    def __len__(self) -> int:
        return len(self._log.queries(REGISTRY_LOOKUP))

    def clear(self) -> None:
        self._log.clear()


def _spy_citation_reads(monkeypatch: pytest.MonkeyPatch, bucket: laceleaf.Bucket) -> _CitationReads:
    return _CitationReads(spy_reads(monkeypatch, bucket))


def test_chain_depth_1_2_3_and_made_doc_parity(tmp_path: Path) -> None:
    b, _ = _build_depth3_bucket(tmp_path)
    try:
        @laceleaf.tool(columns={"doc": laceleaf.Document})
        def split_doc(f: laceleaf.File) -> dict[str, Any]:
            return {"doc": f.pages(2, 2)}

        @laceleaf.tool(columns={"word": str})
        def cite_made(page: laceleaf.Page) -> dict[str, Any]:
            return {"word": "Page Two", "cite": page.cite("Page Two")}

        b["docs"].run(split_doc, into="split", strict=True)
        b.pages("split.doc").run(cite_made, into="made_hits", strict=True)

        for layer, expected_len in (("l1", 1), ("l2", 2), ("l3", 3), ("l4", 4), ("made_hits", 2)):
            cite_from_rel = b[layer].citations()[0]
            cite_from_read = b.read(cite_from_rel.ref)
            expected = _manual_chain(b, cite_from_read)
            assert len(expected) == expected_len
            assert _chain_signature(cite_from_rel.chain()) == _chain_signature(expected)
            assert _chain_signature(cite_from_read.chain()) == _chain_signature(expected)
            for link, exp_link in zip(cite_from_rel.chain(), expected, strict=True):
                assert link.page == exp_link.page
        # A citation on a made document keeps its own page number; its parent names the page it was cut from.
        made_chain = b["made_hits"].citations()[0].chain()
        assert [(c.page, c.quote) for c in made_chain] == [(1, "Page Two"), (2, "Page Two Text")]
        assert b.sql("SELECT count(*) FROM citations WHERE quote = 'Page Two'").fetchone() == (1,)
    finally:
        b.close()


def test_chain_caching_od_complexity_and_bucket_lifecycle_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b, pdf = _build_depth3_bucket(tmp_path)
    reads = _spy_citation_reads(monkeypatch, b)

    # Relation.citations() resolves a depth-3 chain as it reads: O(D) = 1 + 3 parent reads (not O(D^2)),
    # and the first chain() call is answered from that.
    fresh_d3 = b["l4"].citations()[0]
    assert len(reads) == 4, f"expected 1 + 3 O(D) parent reads, got {len(reads)}"
    reads.clear()
    ch1 = fresh_d3.chain()
    assert len(ch1) == 4
    assert len(reads) == 0

    # Repeated chain() on same citation AND on intermediate ancestors: 0 DB reads.
    reads.clear()
    assert fresh_d3.chain() == ch1
    assert ch1[1].chain() == ch1[1:]
    assert ch1[2].chain() == ch1[2:]
    assert len(reads) == 0

    # b.read(ref) already resolves parents for `_page` and seeds `_chain_cache`: 0 extra reads on .chain().
    reads.clear()
    from_read = b.read(fresh_d3.ref)
    assert len(reads) == 4
    reads.clear()
    assert len(from_read.chain()) == 4
    assert len(reads) == 0

    # Replacing source invalidates cached chain immediately (parent becomes gone).
    make_pdf(pdf, ["Completely Different Text", "Page Two Text"])
    b.add_files("docs", [pdf])
    assert fresh_d3.chain() == (fresh_d3,)

    # Re-run l1..l4 on a fresh layer citation, then verify close() and GC do not return stale parents or leak Bucket.
    b2, _ = _build_depth3_bucket(tmp_path / "b2")
    live_cite = b2["l4"].citations()[0]
    assert len(live_cite.chain()) == 4
    b2.close()
    assert live_cite.chain() == (live_cite,)

    b.close()
    b2_ref = weakref.ref(b2)
    del b2, ch1, from_read
    gc.collect()
    assert b2_ref() is None
    assert live_cite.chain() == (live_cite,)


def test_chain_deepcopy_replace_and_pickle_independence(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "memo.pdf", ["Alpha item and Beta item"])
    b.add_files("memos", [pdf])

    @laceleaf.tool(columns={"body": str})
    def s1(page: laceleaf.Page) -> list[dict[str, Any]]:
        return [
            {"key": "a", "body": "Alpha item", "cite": page.cite("Alpha item", meta={"k": "p1"})},
            {"key": "b", "body": "Beta item", "cite": page.cite("Beta item", meta={"k": "p2"})},
        ]

    @laceleaf.tool(columns={"body": str})
    def s2(row: laceleaf.Row) -> dict[str, Any]:
        return {"body": row["body"], "cite": row.cite(row["body"], field="body", meta={"k": "c1"})}

    b.pages("memos").run(s1, into="s1", strict=True)
    b["s1"].run(s2, into="s2", strict=True)

    c_alpha, c_beta = sorted(b["s2"].citations(), key=lambda c: c.quote or "")
    orig_chain = c_alpha.chain()
    assert len(orig_chain) == 2

    # deepcopy keeps independent self and cached parent instances.
    dc = copy.deepcopy(c_alpha)
    dc_chain = dc.chain()
    assert dc_chain[0] is dc and dc_chain[0] is not c_alpha
    assert dc_chain[1] is not orig_chain[1]
    assert _chain_signature(dc_chain) == _chain_signature(orig_chain)
    assert dc.meta is not None and dc_chain[1].meta is not None
    dc.meta["k"] = "mutated_self"
    dc_chain[1].meta["k"] = "mutated_parent"
    assert c_alpha.chain()[0].meta == {"k": "c1"}
    assert c_alpha.chain()[1].meta == {"k": "p1"}

    # dataclasses.replace resets `_chain_cache` (init=False), so changing parent resolves the new parent.
    replaced_parent = dataclasses.replace(c_alpha, parent=c_beta.parent)
    rep_chain = replaced_parent.chain()
    assert rep_chain[0] is replaced_parent and len(rep_chain) == 2
    assert rep_chain[1].ref == c_beta.parent and rep_chain[1].quote == "Beta item"
    assert c_alpha.chain()[1].quote == "Alpha item"

    # Detached Citation round-trips through pickle cleanly after chain().
    detached = laceleaf.Citation(
        "memos:0.0#0-5",
        "memos:0.0",
        "memo.pdf",
        laceleaf.TextSpan(0, 5, page=1),
        quote="Alpha",
        parent="memos:0.0#0-10",
    )
    assert detached.chain() == (detached,)
    roundtripped = pickle.loads(pickle.dumps(detached))
    assert roundtripped == detached and roundtripped.chain() == (roundtripped,)


def test_highlights_parity_direct_and_multipiece_wrapped_with_pdf_reuse(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    words_p1 = [f"p1w{i:02d}" for i in range(12)]
    words_p2 = [f"p2w{i:02d}" for i in range(8)]
    s1 = " ".join(f"BT /F1 10 Tf 72 {740 - i * 24} Td ({w}) Tj ET" for i, w in enumerate(words_p1)).encode("latin-1")
    s2 = " ".join(f"BT /F1 10 Tf 72 {740 - i * 24} Td ({w}) Tj ET" for i, w in enumerate(words_p2)).encode("latin-1")
    direct_pdf = tmp_path / "multi_page.pdf"
    direct_pdf.write_bytes(pdf_bytes([s1, s2]))
    b.add_files("direct_docs", [direct_pdf])

    @laceleaf.tool(columns={"seq": int})
    def emit_direct(page: laceleaf.Page) -> list[dict[str, Any]]:
        pool = words_p1 if page.number == 1 else words_p2
        base = 0 if page.number == 1 else len(words_p1)
        return [{"seq": base + i, "cite": page.cite(w)} for i, w in enumerate(pool)]

    b.pages("direct_docs").run(emit_direct, into="direct_hits", strict=True)
    direct_cites = b["direct_hits"].order("seq").citations()
    unscoped_direct = [c.highlights() for c in direct_cites]
    assert len(direct_cites) == 20 and all(len(boxes) == 1 for boxes in unscoped_direct)

    tracker = _PdfDocTracker(monkeypatch)
    scoped_direct = [c.highlights() for c in direct_cites]
    assert scoped_direct == unscoped_direct
    assert len(tracker.opened) == 1 and tracker.live == 1

    # Multi-piece wrapped PDF + derived row citations.
    wrapped_pdf = tmp_path / "wrapped.pdf"
    wrapped_pdf.write_bytes(pdf_bytes([WRAPPED_STREAM]))
    b.add_files("bills", [wrapped_pdf])

    @laceleaf.tool(columns={"text": str})
    def emit_wrapped(page: laceleaf.Page) -> dict[str, Any]:
        txt = page.text()
        p1 = (txt.index("(name"), txt.index("political") + len("political"))
        p2 = (txt.index("subdivision"), txt.index("subdivision)") + len("subdivision)"))
        cite = page.cite(spans=[p1, p2])
        return {"text": cite.quote or "", "cite": cite}

    @laceleaf.tool(columns={"tag": str})
    def emit_wrapped_sub(row: laceleaf.Row) -> list[dict[str, Any]]:
        txt = row["text"]
        name = (txt.index("name"), txt.index("name") + 4)
        sub = (txt.index("subdivision"), txt.index("subdivision") + len("subdivision"))
        return [
            {"key": "contig", "tag": "contig", "cite": row.cite("political subdivision", field="text")},
            {"key": "split", "tag": "split", "cite": row.cite(field="text", spans=[name, sub])},
        ]

    b.pages("bills").run(emit_wrapped, into="wrapped", strict=True)
    b["wrapped"].run(emit_wrapped_sub, into="wrapped_sub", strict=True)
    wrapped_cites = [*b["wrapped"].citations(), *b["wrapped_sub"].order("tag").citations()]
    unscoped_wrapped = [c.highlights() for c in wrapped_cites]
    assert all(len(boxes) >= 2 for boxes in unscoped_wrapped)

    tracker2 = _PdfDocTracker(monkeypatch)
    scoped_wrapped = [c.highlights() for c in wrapped_cites]
    assert scoped_wrapped == unscoped_wrapped
    assert len(tracker2.opened) == 1 and tracker2.live == 1


def test_highlights_parity_ocr_lines_and_guard(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan = make_pdf(tmp_path / "scan.pdf", [""])
    b.add_files("scans", [scan])

    def ocr_engine(_image: Any) -> list[dict[str, Any]]:
        return [
            {"text": "for (name of the political", "x0": 0.5, "y0": 0.10, "x1": 0.9, "y1": 0.15},
            {"text": "23", "x0": 0.05, "y0": 0.20, "x1": 0.08, "y1": 0.25},
            {"text": "subdivision). All", "x0": 0.15, "y0": 0.20, "x1": 0.5, "y1": 0.25},
        ]

    laceleaf_tools.register_ocr_engine("perf4_ocr_guard", ocr_engine, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="perf4_ocr_guard"), into="ocr", strict=True)
    finally:
        laceleaf_tools.unregister_ocr_engine("perf4_ocr_guard")

    @laceleaf.tool(columns={"tag": str})
    def emit_ocr(row: laceleaf.Row) -> list[dict[str, Any]]:
        txt = row["text"]
        first = (txt.index("(name"), txt.index("political") + len("political"))
        second = (txt.index("subdivision"), txt.index("subdivision)") + len("subdivision)"))
        name = (txt.index("name"), txt.index("name") + 4)
        pol = (txt.index("political"), txt.index("political") + len("political"))
        return [
            {"key": "1_line", "tag": "1_line", "cite": row.cite("subdivision). All", field="text")},
            {"key": "2_multi", "tag": "2_multi", "cite": row.cite(field="text", spans=[first, second])},
            {"key": "3_guard", "tag": "3_guard", "cite": row.cite(field="text", spans=[name, pol])},
        ]

    b["ocr"].run(emit_ocr, into="ocr_hits", strict=True)
    ocr_cites = b["ocr_hits"].order("tag").citations()
    unscoped_ocr = [c.highlights() for c in ocr_cites]
    assert len(unscoped_ocr[0]) == 1 and len(unscoped_ocr[1]) == 2 and unscoped_ocr[2] == ()

    tracker = _PdfDocTracker(monkeypatch)
    scoped_ocr = [c.highlights() for c in ocr_cites]
    assert scoped_ocr == unscoped_ocr
    assert tracker.live <= 1


def test_show_direct_pdf_reuses_handle_across_errors(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    words_p1 = [f"alpha{i:02d}" for i in range(10)]
    words_p2 = [f"bravo{i:02d}" for i in range(6)]
    s1 = " ".join(f"BT /F1 10 Tf 72 {740 - i * 24} Td ({w}) Tj ET" for i, w in enumerate(words_p1)).encode("latin-1")
    s2 = " ".join(f"BT /F1 10 Tf 72 {740 - i * 24} Td ({w}) Tj ET" for i, w in enumerate(words_p2)).encode("latin-1")
    pdf = tmp_path / "show_direct.pdf"
    pdf.write_bytes(pdf_bytes([s1, s2]))
    b.add_files("docs", [pdf])

    @laceleaf.tool(columns={"seq": int})
    def emit_direct(page: laceleaf.Page) -> list[dict[str, Any]]:
        pool = words_p1 if page.number == 1 else words_p2
        base = 0 if page.number == 1 else len(words_p1)
        return [{"seq": base + i, "cite": page.cite(w)} for i, w in enumerate(pool)]

    b.pages("docs").run(emit_direct, into="direct_hits", strict=True)
    direct_cites = b["direct_hits"].order("seq").citations()
    _ = direct_cites[0].page_image(dpi=100)
    _ = direct_cites[-1].page_image(dpi=100)

    tracker = _PdfDocTracker(monkeypatch)
    view = direct_cites.show(dpi=100)
    assert isinstance(view, laceleaf.DisplayView)
    assert view.html.count("data:image/png;base64,") == 2
    for w in (*words_p1, *words_p2):
        assert w in view.text and w in view.html
    assert len(tracker.opened) == 1 and tracker.live == 1

    # A mid-batch error leaves the cached document usable.
    real_range_boxes = pdf_geometry._range_boxes
    calls = 0

    def exploding_range_boxes(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("boom mid-batch")
        return real_range_boxes(*args, **kwargs)

    monkeypatch.setattr(pdf_geometry, "_range_boxes", exploding_range_boxes)
    tracker_err = _PdfDocTracker(monkeypatch)
    with pytest.raises(RuntimeError, match="boom mid-batch"):
        direct_cites.show(dpi=100)
    assert len(tracker_err.opened) == 1 and tracker_err.live == 1

    monkeypatch.setattr(pdf_geometry, "_range_boxes", real_range_boxes)
    assert [c.highlights() for c in direct_cites[:3]] == [c.highlights() for c in direct_cites[:3]]
    assert len(tracker_err.opened) == 1


def test_show_ocr_reuses_chain_cache_and_one_handle(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan = make_pdf(tmp_path / "scan_show.pdf", [""])
    b.add_files("scans", [scan])
    ocr_lines = [
        {"text": f"ITEM_{i:02d} VALUE {100 + i}", "x0": 0.1, "y0": 0.05 + i * 0.05, "x1": 0.9, "y1": 0.09 + i * 0.05}
        for i in range(15)
    ]

    def ocr_show_engine(_image: Any) -> list[dict[str, Any]]:
        return ocr_lines

    laceleaf_tools.register_ocr_engine("perf4_ocr_show", ocr_show_engine, version="1")
    try:
        b.pages("scans").run(laceleaf_tools.ocr_pages(engine="perf4_ocr_show"), into="ocr", strict=True)
    finally:
        laceleaf_tools.unregister_ocr_engine("perf4_ocr_show")

    @laceleaf.tool(columns={"seq": int})
    def emit_ocr(row: laceleaf.Row) -> list[dict[str, Any]]:
        return [{"seq": i, "cite": row.cite(f"ITEM_{i:02d} VALUE {100 + i}", field="text")} for i in range(15)]

    b["ocr"].run(emit_ocr, into="ocr_hits", strict=True)
    _ = b["ocr_hits"].order("seq").citations()[0].page_image(dpi=100)

    # Reading the citations resolves each one and their shared page parent at most once (15 + 1);
    # show() then draws from those chains with no further reads.
    read_calls = _spy_citation_reads(monkeypatch, b)
    ocr_fresh = b["ocr_hits"].order("seq").citations()
    assert [c.quote for c in ocr_fresh] == [f"ITEM_{i:02d} VALUE {100 + i}" for i in range(15)]
    assert 1 <= len(read_calls) <= 16   # batching sibling refs may lower this
    read_calls.clear()
    tracker = _PdfDocTracker(monkeypatch)
    ocr_view = ocr_fresh.show(dpi=100)
    assert ocr_view.html.count("data:image/png;base64,") == 1
    assert "ITEM_00 VALUE 100" in ocr_view.html and "ITEM_14 VALUE 114" in ocr_view.html
    assert len(read_calls) == 0
    assert tracker.live <= 1

    # Repeat show() on the same CitationList reuses each citation's cached chain: 0 DB reads.
    read_calls.clear()
    ocr_view2 = ocr_fresh.show(dpi=100)
    assert ocr_view2.html == ocr_view.html
    assert len(read_calls) == 0


def _build_made_doc_chain_bucket(tmp_path: Path) -> tuple[laceleaf.Bucket, Path]:
    b = laceleaf.open(tmp_path / "bucket", create=True)
    pdf = make_pdf(tmp_path / "doc.pdf", ["Alpha Beta Gamma Delta", "Page Two Text"])
    b.add_files("docs", [pdf])

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def split_doc(f: laceleaf.File) -> dict[str, Any]:
        return {"doc": f.pages(2, 2)}

    @laceleaf.tool(columns={"word": str})
    def cite_made(page: laceleaf.Page) -> dict[str, Any]:
        return {"word": "Page Two", "cite": page.cite("Page Two")}

    @laceleaf.tool(columns={"w": str})
    def row_made(row: laceleaf.Row) -> dict[str, Any]:
        return {"w": "Page", "cite": row.cite("Page", field="word")}

    @laceleaf.tool(columns={"w": str})
    def row_made2(row: laceleaf.Row) -> dict[str, Any]:
        return {"w": "Page", "cite": row.cite("Page", field="w")}

    b["docs"].run(split_doc, into="split", strict=True)
    b.pages("split.doc").run(cite_made, into="made_hits", strict=True)
    b["made_hits"].run(row_made, into="made_rows", strict=True)
    b["made_rows"].run(row_made2, into="made_rows2", strict=True)
    return b, pdf


@pytest.mark.parametrize("mode", ["corrupt", "perm", "missing"])
def test_chain_unreadable_root_blob_preserves_readable_ancestors(tmp_path: Path, mode: str) -> None:
    b, pdf = _build_made_doc_chain_bucket(tmp_path)
    c_d2_orig = b["made_rows"].citations()[0]
    c_d3_orig = b["made_rows2"].citations()[0]
    expected_hl_d2 = c_d2_orig.highlights()
    expected_hl_d3 = c_d3_orig.highlights()
    assert len(expected_hl_d2) == 1 and expected_hl_d3 == expected_hl_d2
    assert len(c_d2_orig.chain()) == 3 and len(c_d3_orig.chain()) == 4

    orig_blobs = [p for p in objects(tmp_path / "bucket" / "blobs") if p.read_bytes() == pdf.read_bytes()]
    assert len(orig_blobs) == 1
    root_blob = orig_blobs[0]
    backup = root_blob.with_suffix(".bak")
    try:
        if mode == "corrupt":
            root_blob.chmod(0o644)
            root_blob.write_bytes(b"%PDF-1.4 garbage" + b"\x00" * 64)
        elif mode == "perm":
            root_blob.chmod(0o000)
        else:
            root_blob.rename(backup)

        for orig_cite, expected_len, expected_hl in (
            (c_d2_orig, 2, expected_hl_d2),
            (c_d3_orig, 3, expected_hl_d3),
        ):
            fresh = dataclasses.replace(orig_cite)
            chain = fresh.chain()
            assert len(chain) == expected_len
            assert _chain_signature(chain) == _chain_signature(_manual_chain(b, fresh))
            assert fresh.page == 1 and all(link.page == 1 for link in chain)
            assert b.read(fresh.ref).page == 1
            assert fresh.highlights() == expected_hl
            assert fresh.page_image(dpi=72).exists()
            view = fresh.show(dpi=72)
            assert "data:image/png;base64," in view.html and "Page Two" in view.text

        if mode == "perm":
            # Restoring readability without mutating the bucket must not serve a poisoned cached truncation.
            c_reused = dataclasses.replace(c_d2_orig)
            assert len(c_reused.chain()) == 2
            root_blob.chmod(0o644)
            assert len(c_reused.chain()) == 3
    finally:
        if backup.exists() and not root_blob.exists():
            backup.rename(root_blob)
        if root_blob.exists():
            os.chmod(root_blob, 0o644)
        b.close()
