"""Tests for Perf #2 (batched unsaved reuse & string-cite passthrough) and Perf #3 (batch=None evidence prefetch)."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf import citations
from laceleaf.core import bind as core_bind
from laceleaf.errors import LaceleafError
from laceleaf.media import blobs
from laceleaf.media.byte_facts import BYTE_FACTS


def _cite_sig(c: laceleaf.Citation) -> tuple[Any, ...]:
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


def _count_bucket_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real = laceleaf.Bucket.read

    def counting(self: laceleaf.Bucket, ref: str | laceleaf.Citation) -> laceleaf.Citation:
        calls.append(str(ref))
        return real(self, ref)

    monkeypatch.setattr(laceleaf.Bucket, "read", counting)
    return calls


def _count_batch_resolves(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []
    real = citations.read_many

    def counting(core: Any, refs: Any, *args: Any, **kwargs: Any) -> dict[str, laceleaf.Citation]:
        calls.append(list(refs))
        return real(core, refs, *args, **kwargs)

    monkeypatch.setattr(citations, "read_many", counting)
    return calls


class _SpyCursor:
    def __init__(self, inner: Any, on_rows: Any) -> None:
        self._inner = inner
        self._on_rows = on_rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = self._inner.fetchall()
        self._on_rows(len(rows))
        return rows

    def fetchone(self) -> tuple[Any, ...] | None:
        row: tuple[Any, ...] | None = self._inner.fetchone()
        if row is not None:
            self._on_rows(1)
        return row

    def fetchmany(self, size: int = 1) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = self._inner.fetchmany(size)
        self._on_rows(len(rows))
        return rows

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _SpyLog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.queries: list[str] = []
        self.query_rows: list[tuple[str, int]] = []

    def record(self, query: str) -> int:
        with self._lock:
            self.queries.append(query)
            idx = len(self.query_rows)
            self.query_rows.append((query, 0))
            return idx

    def add_rows(self, idx: int, n: int) -> None:
        if not n:
            return
        with self._lock:
            q_str, prev = self.query_rows[idx]
            self.query_rows[idx] = (q_str, prev + n)

    def evidence_queries(self, layer: str) -> list[str]:
        needle = f"{layer}_evidence"
        with self._lock:
            return [q for q in self.queries if needle in q and not q.lstrip().upper().startswith(("CREATE", "DROP"))]

    def evidence_rows_fetched(self, layer: str) -> int:
        needle = f"{layer}_evidence"
        with self._lock:
            return sum(
                n
                for q, n in self.query_rows
                if needle in q and not q.lstrip().upper().startswith(("CREATE", "DROP"))
            )


class _SpyConnection:
    def __init__(self, inner: duckdb.DuckDBPyConnection, log: _SpyLog) -> None:
        self._inner = inner._inner if isinstance(inner, _SpyConnection) else inner
        self._log = log

    def execute(self, query: str, *args: Any, **kwargs: Any) -> Any:
        idx = self._log.record(query)
        res = self._inner.execute(query, *args, **kwargs)
        return _SpyCursor(res, lambda n: self._log.add_rows(idx, n))

    def sql(self, query: str, *args: Any, **kwargs: Any) -> Any:
        self._log.record(query)
        return self._inner.sql(query, *args, **kwargs)

    def cursor(self) -> _SpyConnection:
        return _SpyConnection(self._inner.cursor(), self._log)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _install_spy(b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> _SpyLog:
    log = _SpyLog()
    b._release_cached_handles(drop_warm_conn=True)
    real_bind = core_bind.bind_connection
    real_read_cursor = b.core._read_cursor

    def spied_bind(*args: Any, **kwargs: Any) -> Any:
        return _SpyConnection(real_bind(*args, **kwargs), log)

    @contextmanager
    def spied_read_cursor(*args: Any, **kwargs: Any) -> Any:
        with real_read_cursor(*args, **kwargs) as con:
            yield _SpyConnection(con, log)

    monkeypatch.setattr(core_bind, "bind_connection", spied_bind)
    monkeypatch.setattr(b.core, "_read_cursor", spied_read_cursor)
    return log


def _seed_multi_cite_upstream(b: laceleaf.Bucket, count: int) -> tuple[dict[str, list[str]], dict[str, str]]:
    b.add_table(
        "docs",
        [{"id": f"D-{i:03d}", "body": f"Alpha-{i:03d} and Beta-{i:03d}"} for i in range(count)],
        key="id",
    )

    @laceleaf.tool(columns={"doc_id": str})
    def extract_two(row: laceleaf.Row) -> dict[str, Any]:
        num = row["id"].split("-")[1]
        return {
            "doc_id": row["id"],
            "cite": [
                row.cite(f"Alpha-{num}", field="body", label="alpha"),
                row.cite(f"Beta-{num}", field="body", label="beta"),
            ],
        }

    s = b["docs"].run(extract_two, into="s1", strict=True).summary
    assert s.with_results == count
    cites_by_s1_ref: dict[str, list[str]] = {}
    for res_ref, cite in b.sql("SELECT result_ref, cite FROM s1_evidence ORDER BY result_ref, label").fetchall():
        cites_by_s1_ref.setdefault(str(res_ref), []).append(str(cite))
    doc_to_s1 = {
        str(src_ref): str(u_ref) for u_ref, src_ref in b.sql("SELECT unit_ref, input_unit_ref FROM s1").fetchall()
    }
    return cites_by_s1_ref, doc_to_s1


def test_unsaved_saved_layer_reuse_batches_citations_and_pdf_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Perf #2a: _load_saved_rows resolves all saved citations in one batch (default cite + explicit Citation cols)."""
    p1 = " ".join(f"alpha{i:02d}" for i in range(45))
    p2 = " ".join(f"bravo{i:02d}" for i in range(45))
    pdf = make_pdf(tmp_path / "report.pdf", [p1, p2])
    bdir = tmp_path / "bucket"

    @laceleaf.tool(columns={"seq": int})
    def emit_multi(page: laceleaf.Page) -> list[dict[str, Any]]:
        prefix = "alpha" if page.number == 1 else "bravo"
        base = 0 if page.number == 1 else 20
        rows: list[dict[str, Any]] = []
        for i in range(20):
            if i == 0:
                rows.append({"seq": base + i})  # uncited row -> cite stays None
            else:
                c1 = page.cite(f"{prefix}{2 * i:02d}", label="first")
                c2 = page.cite(f"{prefix}{2 * i + 1:02d}", label="second")
                rows.append({"seq": base + i, "cite": [c1, c2]})
        return rows

    @laceleaf.tool(columns={"seq": int, "c1": laceleaf.Citation, "c2": laceleaf.Citation})
    def emit_explicit(page: laceleaf.Page) -> list[dict[str, Any]]:
        prefix = "alpha" if page.number == 1 else "bravo"
        base = 0 if page.number == 1 else 10
        return [
            {
                "seq": base + i,
                "c1": page.cite(f"{prefix}{2 * i:02d}"),
                "c2": page.cite(f"{prefix}{2 * i + 1:02d}"),
            }
            for i in range(10)
        ]

    with laceleaf.open(bdir, create=True) as b:
        b.add_files("pdfs", [pdf])
        b.pages("pdfs").run(emit_multi, into="findings", strict=True)
        b.pages("pdfs").run(emit_explicit, into="explicit_findings", strict=True)

    # Fresh bucket handle guarantees empty session cache -> exercises _load_saved_rows directly.
    with laceleaf.open(bdir) as b:
        pdf_reads = _count_pdf_reads(monkeypatch)
        bucket_reads = _count_bucket_reads(monkeypatch)
        batch_calls = _count_batch_resolves(monkeypatch)

        res = b.pages("pdfs").run(emit_multi)
        assert res.reused == 2 and res.processed == 0 and len(res) == 40
        assert len(pdf_reads) == 2, f"expected 2 PDF page reads, got {len(pdf_reads)}"
        assert len(bucket_reads) == 0, f"expected 0 single bucket.read() calls, got {len(bucket_reads)}"
        assert len(batch_calls) == 1, f"expected 1 batched citation call, got {len(batch_calls)}"

        by_seq = {row["seq"]: row for row in res}
        assert by_seq[0]["cite"] is None
        assert by_seq[20]["cite"] is None
        assert isinstance(by_seq[1]["cite"], list) and len(by_seq[1]["cite"]) == 2
        assert {c.quote for c in by_seq[1]["cite"]} == {"alpha02", "alpha03"}
        assert [_cite_sig(c) for c in by_seq[1]["cite"]] == [_cite_sig(b.read(c.ref)) for c in by_seq[1]["cite"]]

        # Explicit Citation columns: 1 batched lookup, 0 single bucket.read(), 2 PDF page reads.
        BYTE_FACTS.clear()
        pdf_reads.clear()
        bucket_reads.clear()
        batch_calls.clear()
        spy = _install_spy(b, monkeypatch)

        res_exp = b.pages("pdfs").run(emit_explicit)
        assert res_exp.reused == 2 and res_exp.processed == 0 and len(res_exp) == 20
        assert len(pdf_reads) == 2
        assert len(bucket_reads) == 0
        assert len(batch_calls) == 1
        assert spy.evidence_queries("explicit_findings") == []
        assert all(isinstance(r["c1"], laceleaf.Citation) and isinstance(r["c2"], laceleaf.Citation) for r in res_exp)


def test_unsaved_saved_layer_reuse_meta_isolation_and_ordered_error_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Perf #2a parity: duplicate meta isolation + graceful fallback / ordered exception on missing blob."""
    pdf1 = make_pdf(tmp_path / "memo1.pdf", ["Public budget figure $12,345"])
    pdf2 = make_pdf(tmp_path / "memo2.pdf", ["Private audit figure $99,000"])
    bdir = tmp_path / "bucket"

    @laceleaf.tool(columns={"seq": int})
    def dup_meta(f: laceleaf.File) -> list[dict[str, Any]]:
        label = "Public budget" if f.file == "memo1.pdf" else "Private audit"
        c = f.cite(label, page=1, meta={"tags": ["public"]})
        base = 0 if f.file == "memo1.pdf" else 10
        return [{"seq": base + 1, "cite": c}, {"seq": base + 2, "cite": c}]

    with laceleaf.open(bdir, create=True) as b:
        b.add_files("memos", [pdf1, pdf2])
        b["memos"].run(dup_meta, into="dup_meta_layer", strict=True)

    # 1. Duplicate citations across rows in _load_saved_rows have independent nested meta.
    with laceleaf.open(bdir) as b:
        res = b["memos"].order("file").run(dup_meta)
        assert res.reused == 2 and len(res) == 4
        m1_rows = [r for r in res if r["seq"] in (1, 2)]
        assert m1_rows[0]["cite"][0].ref == m1_rows[1]["cite"][0].ref
        assert m1_rows[0]["cite"][0].meta == {"tags": ["public"]}
        assert m1_rows[1]["cite"][0].meta == {"tags": ["public"]}
        with pytest.raises(TypeError):
            m1_rows[0]["cite"][0].meta["tags"].append("reviewed")
        assert m1_rows[1]["cite"][0].meta == {"tags": ["public"]}

        # 2. Delete memo2's blob so batch read fails; ordered fallback still resolves memo1 and returns ref str for memo2.
        blob2 = b.sql("SELECT blob FROM memos WHERE file = 'memo2.pdf'").fetchone()
        assert blob2 is not None
        (bdir / "blobs" / str(blob2[0])).unlink()

    with laceleaf.open(bdir) as b:
        res_partial = b["memos"].order("file").run(dup_meta)
        assert res_partial.reused == 2 and len(res_partial) == 4
        by_seq = {r["seq"]: r for r in res_partial}
        assert isinstance(by_seq[1]["cite"][0], laceleaf.Citation)
        assert by_seq[1]["cite"][0].quote == "Public budget"
        assert isinstance(by_seq[11]["cite"][0], str)

        # 3. Non-LaceleafError raised by bucket.read() during ordered fallback raises on the exact first ref in row order.
        seen_order: list[str] = []

        def failing_read(self: laceleaf.Bucket, ref: str | laceleaf.Citation) -> laceleaf.Citation:
            seen_order.append(str(ref))
            raise RuntimeError(f"boom:{ref}")

        monkeypatch.setattr(laceleaf.Bucket, "read", failing_read)
        with pytest.raises(RuntimeError, match=r"^boom:"):
            b["memos"].order("file").run(dup_meta)
        assert len(seen_order) == 1
        assert seen_order[0] == by_seq[1]["cite"][0].ref


def test_unsaved_string_cite_passthrough_batches_across_units_and_reads_pdf_once(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Perf #2b: unsaved per-unit string-cite passthrough reads each PDF page once across units with citation parity."""
    p1 = " ".join(f"item{i:02d}" for i in range(40))
    p2 = " ".join(f"entry{i:02d}" for i in range(40))
    pdf = make_pdf(tmp_path / "filing.pdf", [p1, p2])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"seq": int})
    def stage1_single(page: laceleaf.Page) -> list[dict[str, Any]]:
        prefix = "item" if page.number == 1 else "entry"
        base = 0 if page.number == 1 else 20
        return [
            {
                "seq": base + i,
                "cite": page.cite(f"{prefix}{i:02d}", meta={"tags": [f"t{i}"]}),
            }
            for i in range(20)
        ]

    b.pages("pdfs").run(stage1_single, into="s1", strict=True)

    @laceleaf.tool(columns={"seq": int})
    def passthrough(row: laceleaf.Row) -> dict[str, Any]:
        return {"seq": row["seq"], "cite": row["cite"]}

    pdf_reads = _count_pdf_reads(monkeypatch)
    bucket_reads = _count_bucket_reads(monkeypatch)

    # Default strict=False resolves all 40 units with only 2 PDF page reads (1 per page).
    res = b["s1"].order("seq").run(passthrough, reuse=False)
    assert len(res) == 40 and res.processed == 40 and res.failures == []
    assert [r["seq"] for r in res] == list(range(40))
    assert all(isinstance(r["cite"][0], laceleaf.Citation) for r in res)
    assert res[0]["cite"][0].quote == "item00"
    assert res[0]["cite"][0].meta == {"tags": ["t0"]}
    assert res[20]["cite"][0].quote == "entry00"
    assert res[20]["cite"][0].meta == {"tags": ["t0"]}
    assert len(pdf_reads) == 2, f"expected 2 PDF page reads across 40 units, got {len(pdf_reads)}"
    assert len(bucket_reads) == 0, f"expected 0 single bucket.read() calls, got {len(bucket_reads)}"

    # strict=True matches every citation identically and still reads each PDF page at most once.
    BYTE_FACTS.clear()
    pdf_reads.clear()
    bucket_reads.clear()
    res_strict = b["s1"].order("seq").run(passthrough, reuse=False, strict=True)
    assert len(res_strict) == 40 and res_strict.processed == 40 and res_strict.failures == []
    assert [r["seq"] for r in res_strict] == list(range(40))
    assert [_cite_sig(r["cite"][0]) for r in res_strict] == [_cite_sig(r["cite"][0]) for r in res]
    assert len(pdf_reads) == 2, f"expected 2 PDF page reads in strict mode, got {len(pdf_reads)}"
    assert len(bucket_reads) == 0


def test_to_memory_rows_meta_isolation_and_ordered_error_recovery(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Perf #2b parity: duplicate string cites keep independent meta; invalid/failing refs preserve exact order."""
    pdf = make_pdf(tmp_path / "shared.pdf", ["Clause Alpha and Clause Beta"])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"seq": int})
    def seed(f: laceleaf.File) -> list[dict[str, Any]]:
        c = f.cite("Clause Alpha", page=1, meta={"tags": ["shared"]})
        return [{"seq": 1, "cite": c}, {"seq": 2, "cite": c}]

    b["pdfs"].run(seed, into="seeded", strict=True)

    # 1. Duplicate string cites passed across two units in an unsaved run have independent nested meta.
    @laceleaf.tool(columns={"seq": int})
    def pass_str(row: laceleaf.Row) -> dict[str, Any]:
        return {"seq": row["seq"], "cite": row["cite"]}

    res = b["seeded"].order("seq").run(pass_str, reuse=False, strict=True)
    assert len(res) == 2 and res[0]["cite"][0].ref == res[1]["cite"][0].ref
    assert res[0]["cite"][0].meta == {"tags": ["shared"]} and res[1]["cite"][0].meta == {"tags": ["shared"]}
    with pytest.raises(TypeError):
        res[0]["cite"][0].meta["tags"].append("edited")
    assert res[1]["cite"][0].meta == {"tags": ["shared"]}

    # Relation.rows() also returns read-only nested meta across duplicate refs.
    loaded = b["seeded"].order("seq").rows()
    assert len(loaded) == 2 and loaded[0]["cite"][0].meta == {"tags": ["shared"]}
    with pytest.raises(TypeError):
        loaded[0]["cite"][0].meta["tags"].append("rows_edit")
    assert loaded[1]["cite"][0].meta == {"tags": ["shared"]}

    # 2. Whole-source unit: citation resolution + unknown ref isolation in an unsaved run.
    page_row = b.pages("pdfs").project("unit_ref").fetchone()
    assert page_row is not None
    page_unit_ref = f"unit:{page_row[0]}"

    @laceleaf.tool(columns={"seq": int})
    def whole_page_cite(page: laceleaf.Page) -> dict[str, Any]:
        return {"seq": page.number, "cite": f"unit:{page.ref}"}

    res_page = b.pages("pdfs").run(whole_page_cite, reuse=False, strict=True)
    assert len(res_page) == 1 and isinstance(res_page[0]["cite"][0], laceleaf.Citation)
    assert res_page[0]["cite"][0].ref == page_unit_ref and res_page[0]["cite"][0].quote == "Clause Alpha and Clause Beta"

    @laceleaf.tool(columns={"seq": int})
    def valid_and_bogus(row: laceleaf.Row) -> dict[str, Any]:
        return {"seq": row["seq"], "cite": "bogus-ref" if row["seq"] == 2 else row["cite"]}

    res_mixed = b["seeded"].order("seq").run(valid_and_bogus, reuse=False, strict=False)
    assert len(res_mixed) == 1 and res_mixed[0]["seq"] == 1 and isinstance(res_mixed[0]["cite"][0], laceleaf.Citation)
    assert len(res_mixed.failures) == 1 and "citation_mismatch" in res_mixed.failures[0][1]

    # 3. Ordered error recovery when citation reading raises a non-LaceleafError: strict stops on the exact first ref,
    # and non-strict preserves exact row order in failures.
    seeded_refs = [str(r[0]) for r in b.sql("SELECT unit_ref FROM seeded ORDER BY seq").fetchall()]
    valid_ref = str(res[0]["cite"][0].ref)
    call_order: list[str] = []

    def ordered_boom(ref: str | laceleaf.Citation) -> laceleaf.Citation:
        call_order.append(str(ref))
        raise ValueError(f"failed_on:{ref}")

    monkeypatch.setattr(b.core, "read", ordered_boom)
    with pytest.raises(LaceleafError, match=r"ValueError: failed_on:") as exc:
        b["seeded"].order("seq").run(pass_str, reuse=False, strict=True)
    assert exc.value.code == "tool_error" and call_order == [valid_ref]

    call_order.clear()
    res_err = b["seeded"].order("seq").run(pass_str, reuse=False, strict=False)
    assert len(res_err) == 0 and [u for u, _ in res_err.failures] == seeded_refs
    assert all("ValueError: failed_on:" in msg for _, msg in res_err.failures) and call_order == [valid_ref, valid_ref]


def test_batch_none_multi_cite_evidence_validates_bounded_rows_across_modes(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    """batch=None multi-cite evidence runs (over, using, reference, unsaved, parallel) fetch O(requested) rows."""
    cites_by_s1_ref, doc_to_s1 = _seed_multi_cite_upstream(b, 50)

    @laceleaf.tool(columns={"doc_id": str})
    def forward_over(row: laceleaf.Row) -> dict[str, Any]:
        return {"doc_id": row["doc_id"], "cite": cites_by_s1_ref[row.ref]}

    @laceleaf.tool(columns={"doc_id": str})
    def forward_using(row: laceleaf.Row) -> dict[str, Any]:
        s1_ref = str(row.using["s1"][0]["unit_ref"])
        return {"doc_id": row["id"], "cite": cites_by_s1_ref[s1_ref]}

    @laceleaf.tool(columns={"doc_id": str})
    def forward_ref(row: laceleaf.Row) -> dict[str, Any]:
        s1_ref = doc_to_s1[row.ref]
        return {"doc_id": row["id"], "cite": cites_by_s1_ref[s1_ref]}

    # 1. Saved over="s1" with batch=None -> fetches exactly the 100 requested evidence rows.
    spy_over = _install_spy(b, monkeypatch)
    s_over = b["s1"].run(forward_over, into="out_over", strict=True).summary
    assert (s_over.with_results, s_over.failed) == (50, 0)
    assert b.sql("SELECT count(*) FROM out_over_evidence").fetchone() == (100,)
    assert spy_over.evidence_rows_fetched("s1") == 100

    # 2. Saved using=["s1"] with batch=None -> fetches exactly the 100 requested evidence rows.
    spy_using = _install_spy(b, monkeypatch)
    s_using = b["docs"].run(forward_using, into="out_using", using=["s1"], strict=True).summary
    assert (s_using.with_results, s_using.failed) == (50, 0)
    assert b.sql("SELECT count(*) FROM out_using_evidence").fetchone() == (100,)
    assert spy_using.evidence_rows_fetched("s1") == 100

    # 3. Saved reference=["s1"] with batch=None -> fetches exactly the 100 requested evidence rows.
    spy_ref = _install_spy(b, monkeypatch)
    s_ref = b["docs"].run(forward_ref, into="out_ref", reference=["s1"], strict=True).summary
    assert (s_ref.with_results, s_ref.failed) == (50, 0)
    assert b.sql("SELECT count(*) FROM out_ref_evidence").fetchone() == (100,)
    assert spy_ref.evidence_rows_fetched("s1") == 100

    # 4. Unsaved over="s1" with batch=None -> bounded evidence fetch + batched citation resolution.
    spy_unsaved = _install_spy(b, monkeypatch)
    bucket_reads = _count_bucket_reads(monkeypatch)
    mem = b["s1"].run(forward_over, reuse=False, strict=True)
    assert len(mem) == 50 and mem.failures == []
    assert all(isinstance(r["cite"], list) and len(r["cite"]) == 2 for r in mem)
    assert all(isinstance(c, laceleaf.Citation) for r in mem for c in r["cite"])
    assert spy_unsaved.evidence_rows_fetched("s1") == 100
    assert len(bucket_reads) == 0

    # 5. Parallel=4 with batch=None (reuse=False so units actually execute) -> exact results & bounded evidence fetch.
    spy_par = _install_spy(b, monkeypatch)
    s_par = b["s1"].run(forward_over, into="out_par", parallel=4, reuse=False, strict=True).summary
    assert (s_par.with_results, s_par.failed) == (50, 0)
    assert b.sql("SELECT count(*) FROM out_par_evidence").fetchone() == (100,)
    assert spy_par.evidence_rows_fetched("s1") == 100


def test_batch_none_evidence_high_fanout_fetches_only_requested_rows(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High-fanout batch=None validation fetches only O(requested) rows with zero prefetch cache or overflow."""
    words = " ".join(f"w{j:03d}" for j in range(100))
    b.add_table("docs", [{"id": i, "body": words} for i in range(50)], key="id")

    @laceleaf.tool(columns={"seq": int})
    def seed_high_fanout(r: laceleaf.Row) -> dict[str, Any]:
        return {"seq": r["id"], "cite": [r.cite(f"w{j:03d}", field="body") for j in range(100)]}

    b["docs"].run(seed_high_fanout, into="s1", strict=True)
    assert b.sql("SELECT count(*) FROM s1_evidence").fetchone() == (5000,)
    first_cite_by_s1 = {
        str(ref): str(cite)
        for ref, cite in b.sql("SELECT result_ref, min(cite) FROM s1_evidence GROUP BY result_ref").fetchall()
    }
    doc_to_s1 = {
        str(src): str(u_ref) for u_ref, src in b.sql("SELECT unit_ref, input_unit_ref FROM s1").fetchall()
    }
    ordered_s1_refs = [str(r[0]) for r in b.sql("SELECT unit_ref FROM s1 ORDER BY seq").fetchall()]
    ref0_cite = first_cite_by_s1[ordered_s1_refs[0]]

    @laceleaf.tool(columns={"seq": int})
    def pick_one(r: laceleaf.Row) -> dict[str, Any]:
        return {"seq": r["seq"], "cite": first_cite_by_s1[r.ref]}

    @laceleaf.tool(columns={"seq": int})
    def pick_one_ref(r: laceleaf.Row) -> dict[str, Any]:
        return {"seq": r["id"], "cite": first_cite_by_s1[doc_to_s1[r.ref]]}

    # 1. Sparse limit(2) over 100-link results fetches ONLY the 2 requested links (never 200).
    spy_sparse = _install_spy(b, monkeypatch)
    s_sparse = b["s1"].order("seq").limit(2).run(pick_one, into="sparse_two", strict=True).summary
    assert (s_sparse.with_results, s_sparse.failed) == (2, 0)
    assert spy_sparse.evidence_rows_fetched("s1") == 2

    # 2. Sparse limit(2) with reference=["s1"] fetches ONLY the 2 requested cites.
    spy_ref_sparse = _install_spy(b, monkeypatch)
    s_ref_sparse = b["docs"].order("id").limit(2).run(pick_one_ref, into="ref_sparse", reference=["s1"], strict=True).summary
    assert (s_ref_sparse.with_results, s_ref_sparse.failed) == (2, 0)
    assert spy_ref_sparse.evidence_rows_fetched("s1") == 2

    # 3. Dense 50-unit high-fanout over="s1" rejects swapped cites and fetches ONLY the 49 matching links.
    @laceleaf.tool(columns={"seq": int})
    def pick_one_with_swap(r: laceleaf.Row) -> dict[str, Any]:
        if r["seq"] == 1:
            return {"seq": r["seq"], "cite": ref0_cite}  # swapped from seq 0
        return {"seq": r["seq"], "cite": first_cite_by_s1[r.ref]}

    spy_dense = _install_spy(b, monkeypatch)
    s_dense = b["s1"].order("seq").run(pick_one_with_swap, into="dense_cap").summary
    assert (s_dense.with_results, s_dense.failed) == (49, 1)
    assert spy_dense.evidence_rows_fetched("s1") == 49

    # 4. Dense 10-unit reference=["s1"] over 5,000 distinct cites fetches ONLY the 10 matching links.
    spy_ref_dense = _install_spy(b, monkeypatch)
    s_ref_dense = b["docs"].order("id").limit(10).run(
        pick_one_ref, into="ref_dense_cap", reference=["s1"], strict=True
    ).summary
    assert (s_ref_dense.with_results, s_ref_dense.failed) == (10, 0)
    assert spy_ref_dense.evidence_rows_fetched("s1") == 10


