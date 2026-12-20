"""Wave 3 Search (Decision 2) regression tests for FTS limit-only wrapper and semantic cleanups."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
import tantivy

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search import fts as fts_mod
from laceleaf.search import semantic as semantic_mod


def test_project_expression_vs_quoted_column_matches_plain_relation(tmp_path: Path) -> None:
    """Codex #10924 item 2: search().project('a+b') evaluates a + b while project('\"a+b\"') reads literal column."""
    bdir = tmp_path / "proj_expr_bucket"
    tbl = pa.table({
        "id": [1, 2],
        "a": [10, 20],
        "b": [3, 5],
        "a+b": [999, 888],
        "text": ["bridge deck alpha", "bridge girder beta"],
    })
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("t", tbl, key="id")

        plain_expr = sorted(b["t"].project("id, a+b").fetchall())
        plain_lit = sorted(b["t"].project('id, "a+b"').fetchall())
        assert plain_expr == [(1, 13), (2, 25)]
        assert plain_lit == [(1, 999), (2, 888)]

        search_expr = sorted(b["t"].search("bridge").project("id, a+b").fetchall())
        search_lit = sorted(b["t"].search("bridge").project('id, "a+b"').fetchall())
        assert search_expr == plain_expr
        assert search_lit == plain_lit

        # Bare single-column expression and quoted literal also match plain Relation.
        assert sorted(b["t"].search("bridge").project("a+b").fetchall()) == sorted(b["t"].project("a+b").fetchall())
        assert sorted(b["t"].search("bridge").project('"a+b"').fetchall()) == sorted(b["t"].project('"a+b"').fetchall())


def test_cross_path_fetchone_repeats_first_row_and_pushes_limit_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex #10924 item 3 / #10930: fetchone() repeats row 1 identically across plain & search relations, pushing limit=1."""
    bdir = tmp_path / "fetchone_bucket"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table(
            "a",
            pa.table({
                "id": [f"a{i:02d}" for i in range(10)],
                "text": [f"bridge {'bridge ' * (1 if i == 0 else 0)}" + " ".join(f"w{j}" for j in range(i + 1)) for i in range(10)],
            }),
            key="id",
        )
        b.add_table(
            "b",
            pa.table({
                "id": [f"b{i:02d}" for i in range(5)],
                "text": [f"bridge note {' '.join(f'x{j}' for j in range(i + 2))}" for i in range(5)],
            }),
            key="id",
        )

        # Warm indexes before spying.
        _ = b["a"].search("bridge").fetchall()
        _ = b.search(["a", "b"], "bridge").fetchall()

        search_limits: list[int] = []
        orig_search = tantivy.Searcher.search

        def spy_search(self: Any, query: Any, limit: int = 10, *args: Any, **kwargs: Any) -> Any:
            search_limits.append(int(limit))
            return orig_search(self, query, limit, *args, **kwargs)

        monkeypatch.setattr(tantivy.Searcher, "search", spy_search)

        # Plain Relation
        plain = b["a"].order("id ASC")
        plain_first = plain.fetchall()[0]
        assert [plain.fetchone() for _ in range(4)] == [plain_first] * 4
        plain_empty = b["a"].filter("id = 'none'")
        assert [plain_empty.fetchone() for _ in range(4)] == [None] * 4

        # Single-relation search: rel.search("bridge") pushes limit=1 -> 2 Tantivy hits per fetchone()
        s_unbounded = b["a"].search("bridge")
        expected_first = b["a"].search("bridge").limit(1).fetchall()[0]
        search_limits.clear()
        assert [s_unbounded.fetchone() for _ in range(4)] == [expected_first] * 4
        assert search_limits == [2, 2, 2, 2]

        # rel.search("bridge").limit(1)
        s_lim1 = b["a"].search("bridge").limit(1)
        search_limits.clear()
        assert [s_lim1.fetchone() for _ in range(4)] == [expected_first] * 4
        assert search_limits == [2, 2, 2, 2]

        # rel.search("bridge").limit(2)
        s_lim2 = b["a"].search("bridge").limit(2)
        search_limits.clear()
        assert [s_lim2.fetchone() for _ in range(4)] == [expected_first] * 4
        assert search_limits == [2, 2, 2, 2]

        # Multi-relation search: b.search(["a", "b"], "bridge")
        s_multi = b.search(["a", "b"], "bridge")
        expected_multi_first = b.search(["a", "b"], "bridge").limit(1).fetchall()[0]
        search_limits.clear()
        assert [s_multi.fetchone() for _ in range(4)] == [expected_multi_first] * 4
        assert search_limits == [2, 2, 2, 2]

        # Empty search results return None four times across all paths.
        for empty_rel in (
            b["a"].search("nonexistent_term_xyz"),
            b["a"].search("nonexistent_term_xyz").limit(1),
            b["a"].search("bridge").limit(0),
            b.search(["a", "b"], "nonexistent_term_xyz"),
        ):
            assert [empty_rel.fetchone() for _ in range(4)] == [None] * 4


def test_search_filter_params_enforces_ast_validation(tmp_path: Path) -> None:
    """search().filter(expr, params=...) goes through Relation.filter AST check and rejects clause injection."""
    bdir = tmp_path / "filter_ast_bucket"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", pa.table({"id": [1, 2], "text": ["bridge a", "bridge b"]}), key="id")

        for bad_expr in (
            "1=1 ORDER BY id",
            "1=1 LIMIT 1",
            "1=1) UNION SELECT * FROM docs WHERE (1=1",
        ):
            with pytest.raises(LaceleafError) as plain_exc:
                b["docs"].filter(bad_expr, params=[])
            assert plain_exc.value.code == "invalid_sql"

            with pytest.raises(LaceleafError) as search_exc:
                b["docs"].search("bridge").filter(bad_expr, params=[])
            assert search_exc.value.code == "invalid_sql"

        # Valid parameterized predicate still works cleanly.
        assert b["docs"].search("bridge").filter("id = ?", params=[2]).project("id").fetchall() == [(2,)]


def test_deleted_deferred_engine_and_duplicate_helper_symbols_absent() -> None:
    """Obsolete deferred search engine and duplicate semantic helper symbols are removed."""
    for removed in (
        "_FilterOp",
        "_OrderOp",
        "_LimitOp",
        "_DeferredOp",
        "_DeferredSearch",
        "_DEFERRED_SEARCHES",
        "_ACTIVE_CURSORS",
        "_LAZY_RELATION_CLS",
        "_expr_may_reference_snippets",
        "_parse_simple_projection",
        "_hydrate_cols_for_deferred",
    ):
        assert not hasattr(fts_mod, removed), f"fts.{removed} should be deleted"

    assert not hasattr(semantic_mod, "_fresh_col"), "semantic._fresh_col should be deleted"

    assert hasattr(fts_mod, "materialize_if_lazy")


def test_pin_handle_and_rev_retry_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_pin_handle_and_rev raises LaceleafError('conflict') instead of looping forever when revisions keep racing."""
    bdir = tmp_path / "pin_retry_bucket"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", pa.table({"id": [1], "text": ["bridge"]}), key="id")

        attempts = 0

        class _StaleHandle:
            revision = -1
            _state = (None,)

        def fake_acquire() -> Any:
            nonlocal attempts
            attempts += 1
            return _StaleHandle()

        monkeypatch.setattr(b, "_acquire_handle", fake_acquire)
        with pytest.raises(LaceleafError) as exc:
            fts_mod._pin_handle_and_rev(b)
        assert exc.value.code == "conflict"
        assert 1 <= attempts <= 16


def test_hybrid_search_with_zero_bm25_hits_still_ranks_dense(tmp_path: Path) -> None:
    """Hybrid search with hydrate_cols handles zero BM25 hits cleanly without schema mismatch."""
    bdir = tmp_path / "hybrid_zero_bm25_bucket"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table(
            "docs",
            pa.table({
                "id": [1, 2],
                "text": ["alpha one", "beta two"],
                "vector": [[1.0, 0.0], [0.0, 1.0]],
            }),
            key="id",
        )
        rows = b["docs"].similar([1.0, 0.0], keywords="unmatched_keyword_xyz", limit=2).project("id, score").fetchall()
        assert [r[0] for r in rows] == [1, 2]
        assert rows[0][1] > rows[1][1]
