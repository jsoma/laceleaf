"""Tests for Wave 1 Lane L6: fast Arrow-to-NumPy vector search + bound-param / direct-join semantic search."""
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
from laceleaf.sources.splitters import text_chunks
from laceleaf_tools import Embedder, embed

# ---------------------------------------------------------------------------
# B3: vectors.py — Arrow-to-NumPy extraction, validation, and np.lexsort ties
# ---------------------------------------------------------------------------


def test_nearest_large_arrow_table_list_and_fixed_size_list() -> None:
    rng = np.random.default_rng(42)
    n_right, n_left, dim = 2000, 32, 128
    right_mat = rng.standard_normal((n_right, dim)).astype(np.float32)
    left_mat = rng.standard_normal((n_left, dim)).astype(np.float32)

    # Plant exact known matches for the first 4 queries so top-1 is unambiguous.
    for i in range(4):
        left_mat[i] = right_mat[100 * i + 7]

    right_keys = [f"R{i:04d}" for i in range(n_right)]
    left_keys = [f"L{i:02d}" for i in range(n_left)]

    # Expected exact cosine similarity reference
    r_norm = right_mat / np.linalg.norm(right_mat, axis=1, keepdims=True)
    l_norm = left_mat / np.linalg.norm(left_mat, axis=1, keepdims=True)
    expected_scores = l_norm @ r_norm.T

    # 1. Variable-size Arrow ListArray (float32)
    flat_right = pa.array(right_mat.ravel(), type=pa.float32())
    flat_left = pa.array(left_mat.ravel(), type=pa.float32())
    offsets_r = pa.array(np.arange(0, (n_right + 1) * dim, dim, dtype=np.int32))
    offsets_l = pa.array(np.arange(0, (n_left + 1) * dim, dim, dtype=np.int32))
    right_list_tbl = pa.table({"unit_ref": right_keys, "vec": pa.ListArray.from_arrays(offsets_r, flat_right)})
    left_list_tbl = pa.table({"unit_ref": left_keys, "vec": pa.ListArray.from_arrays(offsets_l, flat_left)})

    res_list = laceleaf.nearest(left_list_tbl, right_list_tbl, k=5, metric="cosine")
    assert res_list.backend == "numpy"
    assert res_list.left_count == n_left
    assert res_list.right_count == n_right
    assert len(res_list.matches) == n_left * 5

    for i in range(4):
        best = res_list.best_by_left()[f"L{i:02d}"]
        assert best.right_key == f"R{100 * i + 7:04d}"
        assert best.score == pytest.approx(1.0, abs=1e-5)

    # Verify top-5 order matches reference for every left row.
    for li in range(n_left):
        row_matches = res_list.matches[li * 5 : (li + 1) * 5]
        expected_top5 = np.argsort(-expected_scores[li])[:5]
        assert [m.right_key for m in row_matches] == [right_keys[int(j)] for j in expected_top5]
        assert [m.rank for m in row_matches] == [1, 2, 3, 4, 5]

    # 2. FixedSizeListArray (float64) with dot metric
    right_fsl = pa.FixedSizeListArray.from_arrays(pa.array(right_mat.astype(np.float64).ravel()), dim)
    left_fsl = pa.FixedSizeListArray.from_arrays(pa.array(left_mat.astype(np.float64).ravel()), dim)
    res_fsl = laceleaf.nearest(
        pa.table({"unit_ref": left_keys, "vec": left_fsl}),
        pa.table({"unit_ref": right_keys, "vec": right_fsl}),
        k=3,
        metric="dot",
    )
    dot_ref = left_mat @ right_mat.T
    for li in range(n_left):
        row_matches = res_fsl.matches[li * 3 : (li + 1) * 3]
        expected_top3 = np.argsort(-dot_ref[li])[:3]
        assert [m.right_key for m in row_matches] == [right_keys[int(j)] for j in expected_top3]


def test_nearest_tie_breaking_ascending_right_key_k1_and_topk() -> None:
    left = pa.table({"id": ["L1"], "vec": pa.array([[1.0, 0.0]], type=pa.list_(pa.float32()))})
    # Deliberately unsorted right_keys with identical vectors (all score == 1.0)
    # plus one lower-scoring vector so boundary ties across top-k are exercised.
    right = pa.table(
        {
            "id": ["r_e", "r_c", "r_a", "r_low", "r_d", "r_b"],
            "vec": pa.array(
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [1.0, 0.0],
                ],
                type=pa.list_(pa.float32()),
            ),
        }
    )

    res_k1 = laceleaf.nearest(left, right, left_key="id", right_key="id", k=1)
    assert [m.right_key for m in res_k1.matches] == ["r_a"]

    res_k3 = laceleaf.nearest(left, right, left_key="id", right_key="id", k=3)
    assert [m.right_key for m in res_k3.matches] == ["r_a", "r_b", "r_c"]
    assert [m.rank for m in res_k3.matches] == [1, 2, 3]

    res_all = laceleaf.nearest(left, right, left_key="id", right_key="id", k=6)
    assert [m.right_key for m in res_all.matches] == ["r_a", "r_b", "r_c", "r_d", "r_e", "r_low"]


def test_nearest_chunked_sliced_null_empty_zero_norm_and_error_cases() -> None:
    # Chunked + sliced Arrow table with outer NULL and empty list skipped cleanly + zero-norm vector
    c1 = pa.array([[1.0, 0.0], None, [0.0, 0.0]], type=pa.list_(pa.float32()))
    c2 = pa.array([[], [0.0, 1.0], [1.0, 1.0]], type=pa.list_(pa.float32()))
    chunked_vec = pa.chunked_array([c1, c2])
    chunked_keys = pa.chunked_array([pa.array(["R1", "R_null", "R_zero"]), pa.array(["R_empty", "R2", "R3"])])
    right_chunked = pa.table({"id": chunked_keys, "vec": chunked_vec})

    # Also test a sliced FixedSizeListArray (non-zero Arrow buffer offset)
    left_full = pa.table(
        {
            "id": ["L0", "L1", "L2", "L3"],
            "vec": pa.FixedSizeListArray.from_arrays(
                pa.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0], type=pa.float32()), 2
            ),
        }
    )
    left_sliced = left_full.slice(1, 2)  # L1=[1,0], L2=[0,1]

    res = laceleaf.nearest(left_sliced, right_chunked, left_key="id", right_key="id", k=4, metric="cosine")
    assert res.left_count == 2
    assert res.right_count == 4  # R_null and R_empty skipped; R1, R_zero, R2, R3 kept
    best = res.best_by_left()
    assert best["L1"].right_key == "R1"
    assert best["L1"].score == pytest.approx(1.0)
    assert best["L2"].right_key == "R2"
    assert best["L2"].score == pytest.approx(1.0)
    # Zero-norm vector gets finite 0.0 cosine score (never NaN)
    l1_scores = {m.right_key: m.score for m in res.matches if m.left_key == "L1"}
    assert l1_scores["R_zero"] == pytest.approx(0.0)

    # Ragged Arrow ListArray -> LaceleafError("invalid_argument")
    ragged = pa.table({"id": ["A", "B"], "vec": pa.array([[1.0, 2.0], [1.0, 2.0, 3.0]], type=pa.list_(pa.float32()))})
    with pytest.raises(LaceleafError) as exc_ragged:
        laceleaf.nearest(left_sliced, ragged, left_key="id", right_key="id")
    assert exc_ragged.value.code == "invalid_argument"

    # Inner NULL element inside Arrow vector -> LaceleafError("invalid_argument")
    inner_null = pa.table({"id": ["A"], "vec": pa.array([[1.0, None]], type=pa.list_(pa.float32()))})
    with pytest.raises(LaceleafError) as exc_inner_null:
        laceleaf.nearest(left_sliced, inner_null, left_key="id", right_key="id")
    assert exc_inner_null.value.code == "invalid_argument"

    # Inner NULL inside FixedSizeListArray -> LaceleafError("invalid_argument")
    fsl_inner_null = pa.table(
        {"id": ["A"], "vec": pa.FixedSizeListArray.from_arrays(pa.array([1.0, None], type=pa.float32()), 2)}
    )
    with pytest.raises(LaceleafError) as exc_fsl_null:
        laceleaf.nearest(left_sliced, fsl_inner_null, left_key="id", right_key="id")
    assert exc_fsl_null.value.code == "invalid_argument"

    # NaN / Inf in Arrow vector -> LaceleafError("invalid_argument")
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_tbl = pa.table({"id": ["A"], "vec": pa.array([[bad_val, 1.0]], type=pa.list_(pa.float32()))})
        with pytest.raises(LaceleafError) as exc_nonfinite:
            laceleaf.nearest(left_sliced, bad_tbl, left_key="id", right_key="id")
        assert exc_nonfinite.value.code == "invalid_argument"

    # NaN and inner None in Python dict sequence -> LaceleafError("invalid_argument")
    with pytest.raises(LaceleafError) as exc_py_nan:
        laceleaf.nearest([{"id": "L1", "vec": [float("nan"), 1.0]}], [{"id": "R1", "vec": [1.0, 0.0]}], left_key="id", right_key="id")
    assert exc_py_nan.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as exc_py_null:
        laceleaf.nearest([{"id": "L1", "vec": [1.0, None]}], [{"id": "R1", "vec": [1.0, 0.0]}], left_key="id", right_key="id")
    assert exc_py_null.value.code == "invalid_argument"

    # All-null Arrow table -> empty VectorSearchResult cleanly
    all_null = pa.table({"id": ["A", "B"], "vec": pa.array([None, None], type=pa.list_(pa.float32()))})
    empty_res = laceleaf.nearest(all_null, right_chunked, left_key="id", right_key="id")
    assert empty_res.matches == []
    assert empty_res.left_count == 0


# ---------------------------------------------------------------------------
# B4: semantic.py — bound params / Arrow relation + direct BM25 join
# ---------------------------------------------------------------------------


def test_hybrid_large_matches_special_chars_and_no_sql_splicing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = semantic.config("hash", None, 32, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)

    # 250 matching rows with unusual unit_ref characters (quotes, semicolons, backslashes, newlines, SQL comments)
    rows: list[dict[str, Any]] = []
    texts = [
        f"bridge repair contract parcel {i}" + (" bridge repair urgent" if i == 137 else "")
        for i in range(250)
    ]
    vecs = semantic.encode(cfg, texts)
    for i, (txt, vec) in enumerate(zip(texts, vecs, strict=True)):
        weird_key = f"row'{i}\";--\\n\t"
        rows.append(
            {
                "id": weird_key,
                "text": txt,
                "vec": vec,
                "embedder": cfg_json,
                "embedding_model": cfg_tag,
            }
        )

    captured_sql: list[str] = []
    orig_query = duckdb.DuckDBPyRelation.query

    def spy_query(self: duckdb.DuckDBPyRelation, virtual_table_name: str, sql_query: str) -> Any:
        captured_sql.append(sql_query)
        return orig_query(self, virtual_table_name, sql_query)

    monkeypatch.setattr(duckdb.DuckDBPyRelation, "query", spy_query)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", rows, key="id")

        # Pass limit=50 so BM25 fetches max(limit * 5, 50) = 250 matches (>200 rows)
        hits = b["docs"].similar("bridge repair urgent", keywords=True, limit=50).project("id, score").fetchall()
        assert len(hits) == 50
        assert hits[0][0] == "row'137\";--\\n\t"
        assert hits[0][1] > 0.0

        # Dense semantic search also must not splice the query float list into SQL
        dense_hits = b["docs"].similar("bridge repair urgent", limit=5).project("id, score").fetchall()
        assert len(dense_hits) == 5
        assert dense_hits[0][0] == "row'137\";--\\n\t"

    # Assert neither dense nor hybrid SQL spliced VALUES (...) or a query float array literal
    assert captured_sql
    for sql in captured_sql:
        assert "VALUES " not in sql
        assert "]::DOUBLE[]" not in sql


def test_project_scoped_semantic_and_hybrid_search(tmp_path: Path) -> None:
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "bridge.txt").write_text("Main Street bridge repair funding approved.\n", encoding="utf-8")
    (drop / "library.txt").write_text("Public library extends evening study hours.\n", encoding="utf-8")
    (drop / "outside.txt").write_text("Bridge repair memo outside project scope.\n", encoding="utf-8")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("files", drop, prefix="city")
        b.add_table(
            "beats",
            [{"id": 1, "file": "city/bridge.txt"}, {"id": 2, "file": "city/library.txt"}],
            key="id",
        )
        b.format_views()
        proj = b.project("city", files="SELECT file FROM beats")
        proj.define("chunks", text_chunks, over=b.chunks("files", chars=128))
        proj.define("vecs", embed(dim=32), over="chunks")
        b.refresh("city.vecs")

        # 1. proj["vecs"].similar(...) and proj["vecs"].similar(..., keywords=True)
        sem_hit = proj["vecs"].similar("bridge repair", limit=2).project("text, score").fetchall()
        assert len(sem_hit) == 2
        assert "bridge repair" in sem_hit[0][0]
        assert sem_hit[0][1] > sem_hit[1][1]
        assert all("outside project scope" not in row[0] for row in sem_hit)

        hyb_hit = proj["vecs"].similar("library evening hours", keywords=True, limit=2).project("text, score").fetchall()
        assert len(hyb_hit) == 2
        assert "library" in hyb_hit[0][0]
        assert hyb_hit[0][1] > hyb_hit[1][1]

        # 2. proj.sql("SELECT * FROM vecs").similar(...) and keywords=True (dedicated project cursor/search_path)
        sql_sem = proj.sql("SELECT * FROM vecs").similar("bridge repair", limit=2).project("text, score").fetchall()
        assert "bridge repair" in sql_sem[0][0]
        sql_hyb = proj.sql("SELECT * FROM vecs").similar("bridge repair", keywords=True, limit=2).project("text, score").fetchall()
        assert "bridge repair" in sql_hyb[0][0]

        # 3. Matching explicit Embedder works on project relation too
        emb = Embedder("hash", dim=32)
        assert proj["vecs"].similar("bridge repair", keywords=True, limit=1, embedder=emb).fetchone() is not None


def test_semantic_and_hybrid_empty_bm25_zero_norm_nan_inf_ordering(tmp_path: Path) -> None:
    cfg = semantic.config("hash", None, 4, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)
    qvec = semantic.encode(cfg, ["bridge"])[0]
    neg_qvec = [-x for x in qvec]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "synth",
            [
                {"id": 1, "text": "alpha document", "vec": qvec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 2, "text": "beta document", "vec": neg_qvec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 3, "text": "zero norm row", "vec": [0.0, 0.0, 0.0, 0.0], "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 4, "text": "nan row", "vec": [float("nan"), 0.0, 0.0, 0.0], "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 5, "text": "inf row", "vec": [float("inf"), 0.0, 0.0, 0.0], "embedder": cfg_json, "embedding_model": cfg_tag},
            ],
            key="id",
        )

        # Query "bridge" has ZERO lexical BM25 hits in synth -> tests empty BM25 relation join cleanly
        hyb_no_bm25 = b["synth"].similar("bridge", keywords=True, limit=5, k=60).project("id, score").fetchall()
        assert [r[0] for r in hyb_no_bm25[:2]] == [1, 2]
        assert hyb_no_bm25[0][1] == pytest.approx(1.0 / 61.0)
        assert hyb_no_bm25[1][1] == pytest.approx(1.0 / 62.0)
        # Invalid rows (3, 4, 5) strictly after finite rows and score 0.0 with no BM25 hits
        assert {r[0] for r in hyb_no_bm25[2:]} == {3, 4, 5}
        assert all(r[1] == 0.0 for r in hyb_no_bm25[2:])

        # Dense semantic search orders finite rows strictly before NULL (zero-norm, NaN, Inf)
        dense = b["synth"].similar("bridge", limit=5).project("id, score").fetchall()
        assert [r[0] for r in dense[:2]] == [1, 2]
        assert all(r[1] is None for r in dense[2:])


def test_hybrid_preserves_tied_bm25_ordinal_on_ordered_adhoc_relation(tmp_path: Path) -> None:
    cfg = semantic.config("hash", None, 4, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)
    vec = semantic.encode(cfg, ["bridge"])[0]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": 1, "text": "bridge", "vec": vec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 2, "text": "bridge", "vec": vec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 3, "text": "bridge", "vec": vec, "embedder": cfg_json, "embedding_model": cfg_tag},
            ],
            key="id",
        )
        rel = b.sql("SELECT * FROM docs ORDER BY unit_ref DESC")
        bm25_ids = [r[0] for r in rel.search("bridge", column="text").project("id").fetchall()]
        assert bm25_ids == [3, 2, 1]

        # Vector ranks are (1 -> vr=1, 2 -> vr=2, 3 -> vr=3); BM25 ordinals are (3 -> tr=1, 2 -> tr=2, 1 -> tr=3).
        # Because 1/61 + 1/63 > 1/62 + 1/62, hybrid RRF must rank [1, 3, 2] (parity with base).
        hyb_rows = rel.similar("bridge", keywords=True, limit=3, k=60).project("id, score").fetchall()
        assert [r[0] for r in hyb_rows] == [1, 3, 2]
        assert hyb_rows[0][1] == pytest.approx(1.0 / 61.0 + 1.0 / 63.0)
        assert hyb_rows[1][1] == pytest.approx(1.0 / 63.0 + 1.0 / 61.0)
        assert hyb_rows[2][1] == pytest.approx(2.0 / 62.0)
