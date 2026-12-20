"""Tests for Perf #15c: live-DuckDB semantic.similar() optimizations and Codex #6574 regressions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pytest

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search import semantic
from laceleaf_tools import embed


def _spy_vector_queries(monkeypatch: pytest.MonkeyPatch, vec_col: str) -> list[str]:
    """Record SQL queries executed via DuckDBPyRelation.query that reference `vec_col`."""
    seen: list[str] = []
    orig = duckdb.DuckDBPyRelation.query

    def wrapped(self: duckdb.DuckDBPyRelation, virtual_table_name: str, sql_query: str) -> Any:
        if vec_col in sql_query:
            seen.append(sql_query)
        return orig(self, virtual_table_name, sql_query)

    monkeypatch.setattr(duckdb.DuckDBPyRelation, "query", wrapped)
    return seen


def _make_corpus_table(
    n: int,
    dim: int,
    *,
    dtype: Any = None,
    fixed_size: bool = False,
    seed: int = 17,
) -> tuple[pa.Table, np.ndarray[Any, Any]]:
    if dtype is None:
        dtype = pa.float64()
    rng = np.random.default_rng(seed)
    np_dtype = np.float32 if pa.types.is_float32(dtype) else np.float64
    vecs = rng.standard_normal((n, dim)).astype(np_dtype)
    flat = pa.array(vecs.ravel(), type=dtype)
    fsl = pa.FixedSizeListArray.from_arrays(flat, dim)
    vec_arr: pa.Array[Any] = fsl if fixed_size else fsl.cast(pa.list_(dtype))

    cfg = semantic.config("hash", None, dim, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)

    tbl = pa.table(
        {
            "id": pa.array(range(n), type=pa.int64()),
            "county": pa.array(["Adams" if i % 5 == 0 else "Other" for i in range(n)]),
            "text": pa.array(
                [
                    f"bridge {'bridge ' * (2 if i == 3 else 0)}report {i}"
                    if i % 2 == 0 or i == 3
                    else f"library memo {i}"
                    for i in range(n)
                ]
            ),
            "vector": vec_arr,
            "embedder": pa.array([cfg_json] * n),
            "embedding_model": pa.array([cfg_tag] * n),
        }
    )
    return tbl, vecs


def test_similar_persisted_dim_cache_and_fixed_array_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm persisted similar() runs 1 vector query (cached dim check), invalidates on mutation, and fixed-array mismatch skips vector scan."""
    tbl, vecs = _make_corpus_table(40, 32)
    qvec = vecs[7].astype(np.float64)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", tbl, key="id")
        rel = b["docs"]
        # Warm FTS index
        rel.search("bridge").limit(5).fetchall()

        # 1. Cold persisted dense: 1 dim-stats query + 1 live cosine query = 2
        seen = _spy_vector_queries(monkeypatch, "vector")
        top5 = rel.similar(qvec, limit=5).project("id, score").fetchall()
        assert len(top5) == 5 and top5[0][0] == 7
        assert len(seen) == 2

        # 2. Warm persisted dense (limit=5 and limit=None) & hybrid -> dim check cached, 1 vector query each
        seen.clear()
        top5_warm = rel.similar(qvec, limit=5).project("id, score").fetchall()
        assert top5_warm == top5
        assert len(seen) == 1

        seen.clear()
        adams = rel.similar(qvec).filter("county = 'Adams'").limit(3).project("id, score").fetchall()
        assert len(adams) == 3
        assert all(row[0] % 5 == 0 for row in adams)
        assert len(seen) == 1

        seen.clear()
        hyb = rel.similar(qvec, keywords="bridge", limit=5).project("id, score").fetchall()
        assert len(hyb) == 5
        assert len(seen) == 1

        # 3. Fixed-size FLOAT[N] mismatch rejects eagerly without scanning vector column
        fixed_rel = b.sql("SELECT id, vector::FLOAT[32] AS vec_fixed FROM docs")
        seen_fixed = _spy_vector_queries(monkeypatch, "vec_fixed")
        with pytest.raises(LaceleafError) as exc_fixed:
            fixed_rel.similar(np.array([1.0, 0.0], dtype=np.float64), vector_column="vec_fixed", limit=1)
        assert exc_fixed.value.code == "invalid_argument"
        assert len(seen_fixed) == 0

        # 4. Mutating persisted table invalidates dim cache immediately (catches bad-dim and NULL vectors). A held
        # relation stays on the revision it bound, so the mutation shows through a fresh b["docs"].
        b.add_table(
            "docs",
            [{"id": 999, "county": "Other", "text": "bad row", "vector": [1.0, 2.0], "embedder": "", "embedding_model": ""}],
            key="id",
        )
        assert rel.similar(qvec, limit=1).project("id").fetchall() == [(7,)]
        with pytest.raises(LaceleafError) as exc_mut:
            b["docs"].similar(qvec, limit=1)
        assert exc_mut.value.code == "invalid_argument"


def test_similar_preserves_hugeint_and_lazy_unused_column_pruning_dense_and_hybrid(tmp_path: Path) -> None:
    """Codex #6574 blocker 2: preserve exact DuckDB types (HUGEINT) and lazy projection pruning on dense and hybrid."""
    qvec = np.array([1.0, 0.0], dtype=np.float64)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": 1, "text": "bridge report", "vector": [1.0, 0.0]},
                {"id": 2, "text": "other memo", "vector": [0.0, 1.0]},
            ],
            key="id",
        )

        # 1. Exact HUGEINT type preserved (never narrowed to DECIMAL(38,0) via Arrow) on dense SQL selections, limit=2 & None
        r_wide = b.sql("SELECT *, id::HUGEINT AS wide FROM docs ORDER BY id")
        for lim in (2, None):
            s = r_wide.similar(qvec, limit=lim)
            type_map = dict(zip(s.columns, [str(t) for t in s.types], strict=True))
            assert type_map["wide"] == "HUGEINT"
            rows = s.project("id, score").fetchall()
            assert [r[0] for r in rows] == [1, 2]
            assert rows[0][1] == pytest.approx(1.0)
            assert rows[1][1] == pytest.approx(0.0)

        # 2. Lazy projection pruning on dense SQL selections: unused error('unused column') expression is never evaluated
        r_lazy = b.sql(
            "SELECT *, CASE WHEN id = 2 THEN error('unused column') ELSE 1 END AS ignored FROM docs ORDER BY id"
        )
        for lim in (2, None):
            s_lazy = r_lazy.similar(qvec, limit=lim)
            rows = s_lazy.project("id, score").fetchall()
            assert [r[0] for r in rows] == [1, 2]
            assert rows[0][1] == pytest.approx(1.0)
            assert rows[1][1] == pytest.approx(0.0)


def test_similar_exact_parity_across_paths_dtypes_limits_offsets_and_filters(tmp_path: Path) -> None:
    """Persisted Top-N, persisted join-hydrate (>256 / limit=None), and ephemeral paths match bit-for-bit."""
    n, dim = 300, 16
    tbl64, vecs64 = _make_corpus_table(n, dim, dtype=pa.float64())
    tbl32, _ = _make_corpus_table(n, dim, dtype=pa.float32())
    tbl_fsl, _ = _make_corpus_table(n, dim, dtype=pa.float32(), fixed_size=True)
    qvec = vecs64[12]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("d64", tbl64, key="id")
        b.add_table("d32", tbl32, key="id")
        b.add_table("fsl32", tbl_fsl, key="id")

        # Exact reference cosine scores in float64
        qnorm = float(np.linalg.norm(qvec))
        ref_cos = (vecs64 @ qvec) / (np.linalg.norm(vecs64, axis=1) * qnorm)
        ref_order = sorted(range(n), key=lambda i: (-float(ref_cos[i]), f"d64:{i}"))

        # 1. Top-N path (limit=10) == join-hydrate path (limit=None -> .limit(10)) == ephemeral filtered
        top10_arg = b["d64"].similar(qvec, limit=10).project("id, score").fetchall()
        top10_chain = b["d64"].similar(qvec).limit(10).project("id, score").fetchall()
        top10_filt = b["d64"].filter("id >= 0").similar(qvec, limit=10).project("id, score").fetchall()
        assert [r[0] for r in top10_arg] == ref_order[:10]
        assert [r[0] for r in top10_chain] == ref_order[:10]
        assert [r[0] for r in top10_filt] == ref_order[:10]
        for idx, (r1, r2, r3) in enumerate(zip(top10_arg, top10_chain, top10_filt, strict=True)):
            expected = float(ref_cos[ref_order[idx]])
            assert r1[1] == pytest.approx(expected, abs=1e-12)
            assert r2[1] == pytest.approx(expected, abs=1e-12)
            assert r3[1] == pytest.approx(expected, abs=1e-12)

        # 2. Large limit (> _DENSE_TOPK_MATERIALIZE_LIMIT = 256) uses persisted join-hydrate path cleanly
        top270 = b["d64"].similar(qvec, limit=270).project("id, score").fetchall()
        assert len(top270) == 270
        assert [r[0] for r in top270] == ref_order[:270]

        # 3. Chained min_score filter + limit/offset on persisted limit=None
        off_rows = b["d64"].similar(qvec).limit(5, offset=7).project("id, score").fetchall()
        assert [r[0] for r in off_rows] == ref_order[7:12]

        min_score_rows = b["d64"].similar(qvec).filter("score >= 0.25").project("id, score").fetchall()
        expected_min = [i for i in ref_order if ref_cos[i] >= 0.25]
        assert [r[0] for r in min_score_rows] == expected_min

        # 4. FLOAT[] and fixed-size FLOAT[dim] both work cleanly
        for name in ("d32", "fsl32"):
            got = b[name].similar(qvec, limit=5).project("id, score").fetchall()
            assert got[0][0] == 12
            assert got[0][1] == pytest.approx(1.0, abs=1e-6)
            got_hyb = b[name].similar(qvec, keywords="bridge", limit=5).project("id, score").fetchall()
            assert len(got_hyb) == 5

        # 5. Persisted hybrid == ephemeral hybrid (same input order by unit_ref) bit-for-bit
        pers_hyb = b["d64"].similar(qvec, keywords="bridge", limit=15, k=60).project("id, score").fetchall()
        eph_hyb = (
            b["d64"]
            .order("unit_ref ASC")
            .filter("id >= 0")
            .similar(qvec, keywords="bridge", limit=15, k=60)
            .project("id, score")
            .fetchall()
        )
        assert [r[0] for r in pers_hyb] == [r[0] for r in eph_hyb]
        for (_, s1), (_, s2) in zip(pers_hyb, eph_hyb, strict=True):
            assert s1 == pytest.approx(s2, abs=1e-12)


def test_similar_eager_bad_dim_and_null_vectors_on_last_row_all_paths(tmp_path: Path) -> None:
    """NULL, empty, or mismatched-dim vectors at the very last row raise eagerly before fetchall() even with limit=1."""
    qvec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    good_rows = [{"id": i, "text": f"bridge doc {i}", "vector": [1.0, 0.0, 0.0, 0.0]} for i in range(15)]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        for case_name, bad_vec in (
            ("short_last", [1.0, 2.0]),
            ("empty_last", []),
            ("null_last", None),
        ):
            rows = [*good_rows, {"id": 99, "text": "bridge bad", "vector": bad_vec}]
            b.add_table(case_name, rows, key="id")

            # Every path MUST raise LaceleafError("invalid_argument") eagerly without calling .fetchall()
            rel_tbl = b[case_name]
            rel_filt = rel_tbl.filter("id >= 0")
            for mode in ("pers_lim1", "pers_all", "pers_hyb", "filt_lim1", "filt_all", "filt_hyb"):
                with pytest.raises(LaceleafError) as exc:
                    if mode == "pers_lim1":
                        rel_tbl.similar(qvec, limit=1)
                    elif mode == "pers_all":
                        rel_tbl.similar(qvec)
                    elif mode == "pers_hyb":
                        rel_tbl.similar(qvec, keywords="bridge", limit=1)
                    elif mode == "filt_lim1":
                        rel_filt.similar(qvec, limit=1)
                    elif mode == "filt_all":
                        rel_filt.similar(qvec)
                    else:
                        rel_filt.similar(qvec, keywords="bridge", limit=1)
                assert exc.value.code == "invalid_argument"


def test_similar_empty_relations_explicit_embedder_special_cols_null_unit_ref_and_cite(tmp_path: Path) -> None:
    """Verify empty relations, special column names, NULL unit_ref tie-breaking, and cite_layer preservation."""
    embed_calls = 0

    def spy_embedder(item: Any) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [1.0, 0.0]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        # 1. Empty relation skips explicit embedder and returns typed empty relation (even with mismatched dim qvec)
        b.add_table("docs", [{"id": 1, "text": "bridge", "vector": [1.0, 0.0]}], key="id")
        empty_rel = b["docs"].filter("1 = 0")
        empty_emb = empty_rel.similar("bridge", embedder=spy_embedder, limit=5)
        assert embed_calls == 0
        assert empty_emb.columns == [*b["docs"].columns, "score"]
        assert empty_emb.fetchall() == []

        empty_vec = empty_rel.similar(np.array([1.0, 0.0, 0.0]), limit=5)
        assert empty_vec.fetchall() == []

        empty_hyb = empty_rel.similar(np.array([1.0, 0.0]), keywords="bridge", limit=5)
        assert empty_hyb.fetchall() == []

        # 2. Special column names (spaces, quotes, SQL keywords) + custom score_column
        b.add_table(
            "weird_cols",
            pa.table(
                {
                    "id": [1, 2],
                    "My Text": ["stone bridge", "library"],
                    'quote"col': ["a", "b"],
                    "select": [10, 20],
                    "my vec": [[1.0, 0.0], [0.0, 1.0]],
                }
            ),
            key="id",
        )
        q2 = np.array([1.0, 0.0])
        got_special = (
            b["weird_cols"]
            .similar(q2, vector_column="my vec", score_column="sim_score", limit=2)
            .project('"My Text", "quote""col", "select", sim_score')
            .fetchall()
        )
        assert got_special[0][:3] == ("stone bridge", "a", 10)
        assert got_special[0][3] == pytest.approx(1.0)

        got_special_hyb = (
            b["weird_cols"]
            .similar(q2, keywords="bridge", column="My Text", vector_column="my vec", score_column="sim_score")
            .project('"My Text", sim_score')
            .fetchall()
        )
        assert got_special_hyb[0][0] == "stone bridge"

        # 3. Non-persisted relation with NULL unit_ref values sorts NULLS LAST deterministically
        null_uref = b.sql(
            "SELECT * FROM (VALUES "
            "(NULL::VARCHAR, 'null_first', 'bridge', [1.0, 0.0]::DOUBLE[]), "
            "('b_ref', 'b_row', 'bridge', [1.0, 0.0]::DOUBLE[]), "
            "('a_ref', 'a_row', 'bridge', [1.0, 0.0]::DOUBLE[]), "
            "(NULL::VARCHAR, 'null_second', 'bridge', [1.0, 0.0]::DOUBLE[])"
            ") AS t(unit_ref, label, text, vec)"
        )
        dense_null_uref = null_uref.similar(q2).project("label").fetchall()
        assert [r[0] for r in dense_null_uref] == ["a_row", "b_row", "null_first", "null_second"]

        hyb_null_uref = null_uref.similar(q2, keywords="bridge", k=60).project("label").fetchall()
        assert len(hyb_null_uref) == 4
        assert {r[0] for r in hyb_null_uref} == {"a_row", "b_row", "null_first", "null_second"}

        # 4. Embedded layer preserves cite_layer on similar() (both Top-N and limit=None and hybrid)
        b.run(embed(dim=16), over="docs", into="vecs")
        for res in (
            b["vecs"].similar("bridge", limit=1),
            b["vecs"].similar("bridge"),
            b["vecs"].similar("bridge", keywords=True, limit=1),
        ):
            row = res.project("cite, score").fetchone()
            assert row is not None and row[1] > 0.0
            assert b.read(row[0]).found_in == "docs"


def test_ephemeral_hybrid_retained_snapshot_ignores_insertion_ahead(tmp_path: Path) -> None:
    """Inserting a row ahead of an ephemeral hybrid match must not shift row_number() onto the wrong row."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": 1, "text": "garden", "vector": [1.0, 0.0]},
                {"id": 2, "text": "needle", "vector": [1.0, 0.0]},
            ],
            key="id",
        )
        q = np.array([1.0, 0.0])
        retained = b.sql("SELECT id, text, vector FROM docs ORDER BY id").similar(
            q, keywords="needle", column="text"
        )
        before = retained.project("id, text, score").fetchall()
        assert before[0][0] == 2 and before[0][1] == "needle"
        assert before[0][2] > before[1][2]

        # Insert id=0 ahead of ids 1 and 2; retained ephemeral hybrid must keep both sides on the same snapshot.
        b.add_table("docs", [{"id": 0, "text": "unrelated", "vector": [1.0, 0.0]}], key="id")
        after = retained.project("id, text, score").fetchall()
        assert after == before

        # A fresh search sees all 3 rows and still ranks needle first.
        fresh = (
            b.sql("SELECT id, text, vector FROM docs ORDER BY id")
            .similar(q, keywords="needle", column="text")
            .project("id, text, score")
            .fetchall()
        )
        assert len(fresh) == 3
        assert fresh[0][0] == 2 and fresh[0][1] == "needle"
        assert fresh[0][2] > fresh[1][2]

