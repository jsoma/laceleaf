"""Tests for unified Tantivy FTS pipeline and deferred lazy `.search(q).limit(n)` execution."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
import tantivy

import laceleaf
import laceleaf.search.fts as fts_mod


def _make_varied_bridge_table(n: int = 50) -> pa.Table:
    """Build `n` rows matching 'bridge' with strictly distinct lengths/frequencies so scores differ."""
    ids = [f"d{i:03d}" for i in range(n)]
    texts = [
        f"bridge {'bridge ' * (1 if i < 10 else 0)}" + " ".join(f"filler{j}" for j in range(i * 2 + 1))
        for i in range(n)
    ]
    return pa.table({"id": ids, "text": texts})


def test_lazy_limit_requests_k_plus_1_and_limit_zero_skips_tantivy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """docs.search(q).limit(5) asks Tantivy for 6 hits (5+1), limit(0) makes 0 calls, and results match full retrieval."""
    bdir = tmp_path / "lazy_limit_bucket"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", _make_varied_bridge_table(50), key="id")

        # Warm index and capture full-retrieval baseline.
        full_rows = b["docs"].search("bridge").fetchall()
        assert len(full_rows) == 50

        search_limits: list[int] = []
        orig_search = tantivy.Searcher.search

        def spy_search(self: Any, query: Any, limit: int = 10, *args: Any, **kwargs: Any) -> Any:
            search_limits.append(int(limit))
            return orig_search(self, query, limit, *args, **kwargs)

        monkeypatch.setattr(tantivy.Searcher, "search", spy_search)

        # Constructing the lazy search relation and inspecting schema makes 0 Tantivy calls.
        rel = b["docs"].search("bridge")
        assert isinstance(rel, laceleaf.Relation)
        assert "score" in rel.columns
        assert len(rel.types) == len(rel.columns)
        assert search_limits == []

        # limit(0) makes 0 Tantivy calls and preserves typed empty schema.
        empty = rel.limit(0)
        assert empty.fetchall() == []
        assert list(empty.columns) == list(rel.columns)
        assert search_limits == []

        # Direct .limit(5) asks Tantivy once for 5 + 1 = 6 hits and matches full retrieval exactly.
        top5 = rel.limit(5).fetchall()
        assert search_limits == [6]
        assert top5 == full_rows[:5]

        # Direct .limit(5, offset=5) asks Tantivy once for 5 + 5 + 1 = 11 hits and matches page 2 exactly.
        search_limits.clear()
        page2 = rel.limit(5, offset=5).fetchall()
        assert search_limits == [11]
        assert page2 == full_rows[5:10]

        # Chained .limit(10).limit(3) narrows the Tantivy fetch to 3 + 1 = 4 hits.
        search_limits.clear()
        top3 = rel.limit(10).limit(3).fetchall()
        assert search_limits == [4]
        assert top3 == full_rows[:3]

        # limit(1).fetchone() uses the limit(1) fast path (1 + 1 = 2 hits) and repeats row 1 like plain Relation.
        search_limits.clear()
        top1_rel = rel.limit(1)
        first = top1_rel.fetchone()
        assert search_limits == [2]
        assert first == full_rows[0]
        assert top1_rel.fetchone() == full_rows[0]

        # Backwards-compatible explicit limit=5 returns identical rows/scores.
        search_limits.clear()
        explicit5 = b["docs"].search("bridge", limit=5).fetchall()
        assert search_limits == [6]
        assert explicit5 == full_rows[:5]


def test_tied_score_boundary_exact_parity_across_pages(tmp_path: Path) -> None:
    """10 equal-score documents spanning .limit(5) and .limit(5, offset=5) match full retrieval 100% by unit_ref."""
    bdir = tmp_path / "tie_bucket"
    # 10 docs with identical text -> identical BM25 score; plus 5 lower-scoring docs.
    ids = [f"t{i:02d}" for i in range(10)] + [f"low{i:02d}" for i in range(5)]
    filler = " ".join(f"background{j}" for j in range(25))
    texts = ["municipal bridge inspection"] * 10 + [f"municipal bridge inspection {filler}"] * 5

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", pa.table({"id": ids, "text": texts}), key="id")

        full = b["docs"].search("bridge").project("unit_ref, id, score").fetchall()
        assert len(full) == 15
        # Verify the first 10 documents truly share the exact same BM25 score.
        top10_scores = {row[2] for row in full[:10]}
        assert len(top10_scores) == 1
        assert float(full[10][2]) < float(full[9][2])

        page1 = b["docs"].search("bridge").limit(5).project("unit_ref, id, score").fetchall()
        page2 = b["docs"].search("bridge").limit(5, offset=5).project("unit_ref, id, score").fetchall()
        explicit_page1 = b["docs"].search("bridge", limit=5).project("unit_ref, id, score").fetchall()
        assert page1 == full[:5]
        assert page2 == full[5:10]
        assert explicit_page1 == full[:5]

        # Saved view (ephemeral path) also preserves exact tie-break parity across pages.
        b.save_view("docs_view", "SELECT unit_ref, id, text FROM docs")
        full_view = b["docs_view"].search("bridge").project("unit_ref, id, score").fetchall()
        assert b["docs_view"].search("bridge").limit(5).project("unit_ref, id, score").fetchall() == full_view[:5]
        assert (
            b["docs_view"].search("bridge").limit(5, offset=5).project("unit_ref, id, score").fetchall()
            == full_view[5:10]
        )

        # Cross-relation search also preserves exact tie-break parity across pages.
        b.add_table(
            "docs_b",
            pa.table({"id": [f"b{i:02d}" for i in range(6)], "text": ["municipal bridge inspection"] * 6}),
            key="id",
        )
        full_multi = b.search(["docs", "docs_b"], "bridge").project("found_in, unit_ref, score").fetchall()
        assert b.search(["docs", "docs_b"], "bridge").limit(5).project("found_in, unit_ref, score").fetchall() == full_multi[:5]
        assert (
            b.search(["docs", "docs_b"], "bridge").limit(5, offset=5).project("found_in, unit_ref, score").fetchall()
            == full_multi[5:10]
        )


def test_filter_order_and_limit_composition(tmp_path: Path) -> None:
    """Filter/order before limit materializes full search; limit before filter applies to top-K."""
    bdir = tmp_path / "filter_order_bucket"
    long_filler = " ".join(f"procedural record item {i}" for i in range(40))
    ids = [f"r{i:02d}" for i in range(20)]
    counties = ["Other"] * 10 + ["Adams"] * 10
    texts = ["bridge bridge bridge"] * 10 + [f"bridge {long_filler}"] * 10

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", pa.table({"id": ids, "county": counties, "text": texts}), key="id")

        # Global top 5 are all in 'Other' county.
        global_top5 = b["docs"].search("bridge").limit(5).project("county").fetchall()
        assert [r[0] for r in global_top5] == ["Other"] * 5

        # .filter(county).limit(5) finds 5 qualifying Adams County hits (not 0!).
        adams_hits = b["docs"].search("bridge").filter("county = 'Adams'").limit(5).project("id, county").fetchall()
        assert len(adams_hits) == 5
        assert all(county == "Adams" for _, county in adams_hits)

        # Parameterized .filter(expr, params=...).limit(5) also works cleanly.
        adams_param = (
            b["docs"].search("bridge").filter("county = ?", params=["Adams"]).limit(5).project("id, county").fetchall()
        )
        assert adams_param == adams_hits

        # .limit(5).filter(county) filters ONLY the global top 5 -> 0 Adams hits.
        limited_then_filtered = (
            b["docs"].search("bridge").limit(5).filter("county = 'Adams'").project("id, county").fetchall()
        )
        assert limited_then_filtered == []

        # .order("id DESC").limit(5) returns top 5 by id DESC across all matches.
        ordered_top5 = b["docs"].search("bridge").order("id DESC").limit(5).project("id").fetchall()
        assert [r[0] for r in ordered_top5] == ["r19", "r18", "r17", "r16", "r15"]


def test_snippet_laziness_and_snippet_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """snippets=True computes snippets only for final returned rows on .limit(k), and .filter('snippet ...') still works."""
    bdir = tmp_path / "snippet_lazy_bucket"
    ids = [f"s{i:02d}" for i in range(30)]
    texts = [
        (
            f"Inspection memo {i} about bridge target girder {' '.join(f'w{j}' for j in range(i + 1))}"
            if 15 <= i < 20
            else f"Inspection memo {i} about bridge deck {' '.join(f'w{j}' for j in range(i + 1))}"
        )
        for i in range(30)
    ]

    snippet_calls = 0
    orig_snippet = fts_mod._snippet_for_text

    def spy_snippet(*args: Any, **kwargs: Any) -> Any:
        nonlocal snippet_calls
        snippet_calls += 1
        return orig_snippet(*args, **kwargs)

    monkeypatch.setattr(fts_mod, "_snippet_for_text", spy_snippet)

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", pa.table({"id": ids, "text": texts}), key="id")

        # .limit(3) computes snippets ONLY 3 times on a 30-match corpus.
        snippet_calls = 0
        top3 = b["docs"].search("bridge", snippets=True).limit(3).fetchall()
        assert len(top3) == 3
        assert snippet_calls == 3

        # .limit(3, offset=2) computes snippets ONLY 3 times (never for offset-skipped rows).
        snippet_calls = 0
        page = b["docs"].search("bridge", snippets=True).limit(3, offset=2).fetchall()
        assert len(page) == 3
        assert snippet_calls == 3

        # .limit(0) computes 0 snippets.
        snippet_calls = 0
        assert b["docs"].search("bridge", snippets=True).limit(0).fetchall() == []
        assert snippet_calls == 0

        # Filtering on snippet column still materializes snippets before DuckDB filter.
        filtered = (
            b["docs"]
            .search("bridge", snippets=True)
            .filter("snippet LIKE '%target%'")
            .project("id, snippet")
            .fetchall()
        )
        assert sorted(r[0] for r in filtered) == ["s15", "s16", "s17", "s18", "s19"]
        assert all("target" in r[1] for r in filtered)


def test_unified_pipeline_large_join_without_in_pushdown(tmp_path: Path) -> None:
    """Unified FTS uses _FtsOptions and DuckDB Arrow join (no IN pushdown) across >300 hits on single & multi targets."""
    assert hasattr(fts_mod, "_FtsOptions")
    assert not hasattr(fts_mod, "_IN_FILTER_THRESHOLD")

    bdir = tmp_path / "large_join_bucket"
    n = 320
    with laceleaf.open(bdir, create=True) as b:
        b.add_table(
            "a",
            pa.table({"id": [f"a{i:03d}" for i in range(n)], "text": [f"bridge record {i}" for i in range(n)]}),
            key="id",
        )
        b.add_table(
            "b",
            pa.table({"id": [f"b{i:03d}" for i in range(50)], "text": [f"bridge note {i}" for i in range(50)]}),
            key="id",
        )

        assert len(b["a"].search("bridge").fetchall()) == n
        assert len(b.search(["a", "b"], "bridge").fetchall()) == n + 50
        assert len(b.search(["a", "b"], "bridge").limit(7).fetchall()) == 7


def test_lazy_search_right_hand_join_set_ops_and_sql_scans(tmp_path: Path) -> None:
    """Lazy search relations work as right-hand join/set-op inputs and SQL/replacement scans (no empty shell or deadlock)."""
    bdir = tmp_path / "join_scan_bucket"
    tbl = pa.table({
        "id": list(range(30)),
        "text": [f"bridge {'bridge ' * (1 if i < 5 else 0)}" + " ".join(f"w{j}" for j in range(i + 1)) for i in range(30)],
    })
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", tbl, key="id")

        h = b["docs"].search("bridge", column="text").limit(3)
        expected_ids = [r[0] for r in h.project("id").fetchall()]
        assert len(expected_ids) == 3

        # Joins in BOTH directions (right-hand and left-hand) plus chained right-hand join.
        right_join_ids = sorted(r[0] for r in b["docs"].join(h, "id").project("id").fetchall())
        left_join_ids = sorted(r[0] for r in h.join(b["docs"], "id").project("id").fetchall())
        chained_join_ids = sorted(
            r[0] for r in b["docs"].filter("id >= 0").join(b["docs"].project("id"), "id").join(h, "id").project("id").fetchall()
        )
        assert right_join_ids == sorted(expected_ids)
        assert left_join_ids == sorted(expected_ids)
        assert chained_join_ids == sorted(expected_ids)

        # Set operations with lazy relation on both right-hand and left-hand sides.
        assert sorted(r[0] for r in b["docs"].project("id").intersect(h.project("id")).fetchall()) == sorted(expected_ids)
        assert sorted(r[0] for r in h.project("id").intersect(b["docs"].project("id")).fetchall()) == sorted(expected_ids)
        assert sorted(
            r[0] for r in b["docs"].filter("id < 0").project("id").union(h.project("id")).fetchall()
        ) == sorted(expected_ids)
        assert len(b["docs"].project("id").except_(h.project("id")).fetchall()) == 27

        # Direct DuckDB Python-variable replacement scan on the bucket's query connection.
        repl_ids = [r[0] for r in b._queries.sql("SELECT id FROM h ORDER BY score DESC").fetchall()]
        assert repl_ids == expected_ids

        # Cold index + b.sql(..., tables=...) must materialize cleanly without rwlock deadlock.
        b.add_table("cold_docs", tbl, key="id")
        h_cold = b["cold_docs"].search("bridge", column="text").limit(3)
        sql_rows = b.sql("SELECT id FROM h ORDER BY score DESC", tables={"h": h_cold}).fetchall()
        assert [r[0] for r in sql_rows] == expected_ids


def test_snippets_through_ordinary_filter_order_project_limit(tmp_path: Path) -> None:
    """Snippets preserve exact correctness through filter/order/project/limit and snippet predicates/ordering."""
    bdir = tmp_path / "deferred_snippet_bucket"
    texts = [
        (
            f"Inspection {i} about bridge target truss {' '.join(f'w{j}' for j in range(i + 1))}"
            if 5 <= i <= 7
            else f"Inspection {i} about bridge span {' '.join(f'w{j}' for j in range(i + 1))}"
        )
        for i in range(30)
    ]

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", pa.table({"id": list(range(30)), "text": texts}), key="id")

        # filter('id < 10').limit(3) returns 3 matching rows with valid snippets.
        r1 = b["docs"].search("bridge", column="text", snippets=True).filter("id < 10").limit(3).fetchall()
        assert len(r1) == 3

        # filter + order + limit + project preserves ordering and snippets.
        r2 = (
            b["docs"]
            .search("bridge", column="text", snippets=True)
            .filter("id < 10")
            .order("id DESC")
            .limit(3)
            .project("id, snippet")
            .fetchall()
        )
        assert [row[0] for row in r2] == [9, 8, 7]
        assert all("bridge" in row[1] for row in r2)

        # filter + project('id, snippet') + limit(3) preserves snippets.
        r3 = (
            b["docs"]
            .search("bridge", column="text", snippets=True)
            .filter("id < 10")
            .project("id, snippet")
            .limit(3)
            .fetchall()
        )
        assert len(r3) == 3
        assert all("bridge" in row[1] for row in r3)

        # project dropping snippet columns returns projected columns cleanly.
        r4 = (
            b["docs"]
            .search("bridge", column="text", snippets=True)
            .filter("id < 10")
            .project("id, score")
            .limit(3)
            .fetchall()
        )
        assert len(r4) == 3

        # Filtering on snippet column evaluates snippets before DuckDB filter.
        filtered = (
            b["docs"]
            .search("bridge", column="text", snippets=True)
            .filter("snippet LIKE '%target%'")
            .project("id, snippet")
            .fetchall()
        )
        assert sorted(row[0] for row in filtered) == [5, 6, 7]

        # Ordering on snippet column evaluates snippets before DuckDB order/limit.
        full_by_snippet = (
            b["docs"].search("bridge", column="text", snippets=True).fetchall()
        )
        cols = list(b["docs"].search("bridge", column="text", snippets=True).columns)
        sn_idx = cols.index("snippet")
        expected_sn_top3 = sorted(full_by_snippet, key=lambda row: str(row[sn_idx]))[:3]
        got_sn_top3 = (
            b["docs"].search("bridge", column="text", snippets=True).order("snippet ASC").limit(3).fetchall()
        )
        assert [row[sn_idx] for row in got_sn_top3] == [row[sn_idx] for row in expected_sn_top3]


def test_project_then_positional_order_and_filter_preserve_projected_layout(tmp_path: Path) -> None:
    """Codex #4599: .project(...).order('1').limit(1) orders by the projected column layout for snippets=False and True."""
    bdir = tmp_path / "proj_order_bucket"
    tbl = pa.table({"id": [1, 2, 3], "text": ["bridge z", "bridge b", "bridge a"]})
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", tbl, key="id")

        assert b["docs"].search("bridge", column="text").project("text, id").order("1").limit(1).fetchall() == [
            ("bridge a", 3)
        ]
        assert (
            b["docs"]
            .search("bridge", column="text", snippets=True)
            .project("text, id")
            .order("1")
            .limit(1)
            .fetchall()
            == [("bridge a", 3)]
        )
        assert (
            b["docs"]
            .search("bridge", column="text")
            .project("text, id")
            .filter("id < 3")
            .order("1")
            .limit(1)
            .fetchall()
            == [("bridge b", 2)]
        )

        # Verify .filter('id < 10').project('id, snippet').limit(3) preserves results cleanly.
        b.add_table(
            "many",
            pa.table({"id": list(range(20)), "text": [f"bridge doc {i}" for i in range(20)]}),
            key="id",
        )
        rows = (
            b["many"]
            .search("bridge", column="text", snippets=True)
            .filter("id < 10")
            .project("id, snippet")
            .limit(3)
            .fetchall()
        )
        assert len(rows) == 3
        assert all("bridge" in row[1] for row in rows)


@pytest.mark.parametrize("key", [None, "id"])
def test_delta_after_reopen_and_file_filter(tmp_path, key, monkeypatch):
    from laceleaf.search import fts_index

    root = tmp_path / "delta"
    with laceleaf.open(root, create=True) as b:
        b.add_table("docs", [{"id": i, "text": "council meeting", "file": "one"} for i in range(100)], key=key)
        assert len(b["docs"].search("council").rows()) == 100
    counts = []
    original = fts_index._write_batches_to_index

    def capture(index, batches, fields):
        def record():
            for batch in batches:
                counts.append(len(batch))
                yield batch
        original(index, record(), fields)

    monkeypatch.setattr(fts_index, "_write_batches_to_index", capture)
    with laceleaf.open(root) as b:
        b.add_table("docs", [{"id": 100, "text": "council meeting", "file": "two"}], mode="append")
        row = b["docs"].search("council", files="two", limit=1).rows()[0]
        assert counts == [1]
        all_rows = b["docs"].search("council").rows()
        assert len(all_rows) == 101 and row == next(r for r in all_rows if r["id"] == 100)
        if key:
            b.add_table("docs", [{"id": 100, "text": "new budget", "file": "two"}], mode="append")
            assert len(b["docs"].search("council").rows()) == 100
            assert b["docs"].search("budget").rows()[0]["id"] == 100


def test_filtered_top_k_skips_other_files_and_sql_exclusions(tmp_path, monkeypatch):
    sizes = []
    original = tantivy.Searcher.search

    def search(self, query, limit=10, *args, **kwargs):
        sizes.append(limit)
        return original(self, query, limit, *args, **kwargs)

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("docs", [{"file": f"{i}.wav", "text": "motion", "n": i} for i in range(500)])
        monkeypatch.setattr(tantivy.Searcher, "search", search)
        assert b["docs"].search("motion", files="450.wav", limit=1).rows()[0]["n"] == 450
        assert b["docs"].search("motion", where="n = ?", params=[499], limit=1).rows()[0]["n"] == 499
        assert sizes == [2, 2]
