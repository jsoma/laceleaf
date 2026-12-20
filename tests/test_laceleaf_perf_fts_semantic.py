"""Exact parity, edge-case, and freshness tests for Laceleaf Wave 3 P8 (warm FTS + hybrid similar)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search import semantic


def _make_wide_emb_table(
    n: int = 80,
    dim: int = 32,
    *,
    seed: int = 19,
    include_special_vecs: bool = True,
) -> tuple[pa.Table, np.ndarray[Any, Any], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    # Create explicit cosine ties on rows 2, 3, 4 and special invalid vectors at tail.
    vecs[3] = vecs[2]
    vecs[4] = vecs[2]
    if include_special_vecs and n >= 10:
        vecs[n - 3] = 0.0
        vecs[n - 2] = np.float32("nan")
        vecs[n - 1] = np.float32("inf")

    flat = pa.array(vecs.ravel(), type=pa.float32())
    vec_arr = pa.FixedSizeListArray.from_arrays(flat, dim).cast(pa.list_(pa.float32()))

    cfg = semantic.config("hash", None, dim, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)

    counties = ["Adams", "Baker", "Clark", "Davis"]
    texts: list[str | None] = []
    for i in range(n):
        if i in (7, 13):
            texts.append(None)
        elif i in (2, 3, 4, 5):
            # Identical text -> exact BM25 score tie across rows 2, 3, 4, 5.
            texts.append("municipal bridge girder inspection report")
        elif i % 3 == 0:
            filler = " ".join(f"pad{j}" for j in range((i % 9) + 1))
            texts.append(f"bridge {'bridge ' * (i % 3)}inspection {filler}")
        else:
            texts.append(f"culvert maintenance log entry {i}")

    tbl = pa.table({
        "id": pa.array(range(n), type=pa.int64()),
        "county": pa.array([counties[i % len(counties)] for i in range(n)], type=pa.string()),
        "flag": pa.array([i % 2 == 0 for i in range(n)], type=pa.bool_()),
        "weight": pa.array([float(i) * 0.5 for i in range(n)], type=pa.float64()),
        "tags": pa.array([[f"t{i % 3}", counties[i % len(counties)]] for i in range(n)], type=pa.list_(pa.string())),
        "text": pa.array(texts, type=pa.string()),
        "wide_payload": pa.array([f"payload_{i}_" + ("x" * 1024) for i in range(n)], type=pa.string()),
        "vector": vec_arr,
        "embedder": pa.array([cfg_json] * n, type=pa.string()),
        "embedding_model": pa.array([cfg_tag] * n, type=pa.string()),
    })
    return tbl, vecs, cfg


def _assert_relations_exact_parity(rel_a: laceleaf.Relation, rel_b: laceleaf.Relation) -> None:
    assert list(rel_a.columns) == list(rel_b.columns)
    assert [str(t) for t in rel_a.types] == [str(t) for t in rel_b.types]
    rows_a = rel_a.fetchall()
    rows_b = rel_b.fetchall()
    assert len(rows_a) == len(rows_b)
    for ra, rb in zip(rows_a, rows_b, strict=True):
        assert len(ra) == len(rb)
        for va, vb in zip(ra, rb, strict=True):
            if isinstance(va, float) and isinstance(vb, float):
                if math.isnan(va) and math.isnan(vb):
                    continue
                assert va == pytest.approx(vb, rel=1e-12, abs=1e-12)
            elif isinstance(va, list) and isinstance(vb, list) and va and isinstance(va[0], float):
                assert len(va) == len(vb)
                for xa, xb in zip(va, vb, strict=True):
                    if math.isnan(xa) and math.isnan(xb):
                        continue
                    assert xa == pytest.approx(xb, rel=1e-12, abs=1e-12)
            else:
                assert va == vb


def test_persisted_fts_live_hydration_exact_parity_types_order_and_ties(tmp_path: Path) -> None:
    """Persisted live FTS hydration matches full retrieval bit-for-bit on columns, types, order, ties, and joins."""
    n = 40
    # 10 rows with identical text -> exact BM25 ties, plus 20 varied-length matches, plus 10 non-matches / NULLs.
    ids = [f"d{i:02d}" for i in range(n)]
    counties = ["Adams" if i % 4 == 0 else "Other" for i in range(n)]
    texts: list[str | None] = []
    for i in range(n):
        if i < 10:
            texts.append("municipal bridge girder inspection")
        elif i < 30:
            filler = " ".join(f"word{j}" for j in range((i - 9) * 3))
            texts.append(f"municipal bridge inspection {filler}")
        elif i < 35:
            texts.append(None)
        else:
            texts.append(f"culvert drainage memo {i}")

    tbl = pa.table({
        "id": pa.array(ids, type=pa.string()),
        "county": pa.array(counties, type=pa.string()),
        "text": pa.array(texts, type=pa.string()),
        "wide_blob": pa.array([f"blob_{i}_" + ("z" * 1536) for i in range(n)], type=pa.string()),
    })

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", tbl, key="id")

        full_rel = b["docs"].search("bridge")
        full_cols = list(full_rel.columns)
        full_types = [str(t) for t in full_rel.types]
        full_rows = full_rel.fetchall()
        assert len(full_rows) == 30
        score_idx = full_cols.index("score")
        uref_idx = full_cols.index("unit_ref")
        county_idx = full_cols.index("county")

        # Verify first 10 rows truly tie on score and break ties deterministically by unit_ref ASC.
        assert len({r[score_idx] for r in full_rows[:10]}) == 1
        assert [r[uref_idx] for r in full_rows[:10]] == sorted(r[uref_idx] for r in full_rows[:10])
        assert full_rows[10][score_idx] < full_rows[9][score_idx]

        # 1. Paged .limit() and explicit limit= match full retrieval bit-for-bit (including schema & types).
        for rel_cand, expected in (
            (b["docs"].search("bridge").limit(5), full_rows[:5]),
            (b["docs"].search("bridge").limit(5, offset=5), full_rows[5:10]),
            (b["docs"].search("bridge", limit=7), full_rows[:7]),
        ):
            assert list(rel_cand.columns) == full_cols
            assert [str(t) for t in rel_cand.types] == full_types
            assert rel_cand.fetchall() == expected

        # 2. .search().filter().limit() (and parameterized filter + projection) matches post-filtered full retrieval.
        expected_adams = [r for r in full_rows if r[county_idx] == "Adams"]
        adams_lim5 = b["docs"].search("bridge").filter("county = 'Adams'").limit(5)
        assert list(adams_lim5.columns) == full_cols
        assert [str(t) for t in adams_lim5.types] == full_types
        assert adams_lim5.fetchall() == expected_adams[:5]

        adams_param = b["docs"].search("bridge").filter("county = ?", params=["Adams"]).limit(5)
        assert adams_param.fetchall() == expected_adams[:5]

        id_idx = full_cols.index("id")
        adams_proj = b["docs"].search("bridge").filter("county = 'Adams'").project("id, score").limit(5).fetchall()
        assert adams_proj == [(r[id_idx], r[score_idx]) for r in expected_adams[:5]]

        # 3. snippets=True keeps exact score/order parity on top-k.
        sn_rows = b["docs"].search("bridge", snippets=True).limit(5).project("id, score, snippet").fetchall()
        assert [(r[0], r[1]) for r in sn_rows] == [(r[id_idx], r[score_idx]) for r in full_rows[:5]]
        assert all("bridge" in r[2].lower() for r in sn_rows)

        # 4. Joining two live FTS search relations via SQL tables= isolates virtual table names cleanly.
        s1 = b["docs"].search("bridge").project("id AS id_a, score AS s_a")
        s2 = b["docs"].search("girder").project("id AS id_b, score AS s_b")
        joined = b.sql("SELECT a.id_a, a.s_a, b.s_b FROM a JOIN b ON a.id_a = b.id_b ORDER BY a.id_a", tables={"a": s1, "b": s2}).fetchall()
        assert [r[0] for r in joined] == [f"d{i:02d}" for i in range(10)]

        # 5. Custom score_column works cleanly on live hydration.
        b.add_table("plain", pa.table({"id": ["p1", "p2"], "text": ["bridge one", "bridge two"]}), key="id")
        custom_sc = b["plain"].search("bridge", score_column="bm25_rank").limit(2)
        assert "bm25_rank" in custom_sc.columns
        assert len(custom_sc.fetchall()) == 2

        # 6. Multi-relation live FTS hydration + post-filter + limit matches full retrieval exactly.
        b.add_table(
            "docs_b",
            pa.table({"id": [f"b{i:02d}" for i in range(8)], "text": ["municipal bridge girder inspection"] * 8}),
            key="id",
        )
        full_multi = b.search(["docs", "docs_b"], "bridge").fetchall()
        expected_b = [r for r in full_multi if r[0] == "docs_b"]
        filt_multi = b.search(["docs", "docs_b"], "bridge").filter("found_in = 'docs_b'").limit(4).fetchall()
        assert filt_multi == expected_b[:4]


def test_filter_then_search_preserves_filtered_bm25_idf_and_avgdl(tmp_path: Path) -> None:
    """CRITICAL INVARIANT: .filter().search() computes BM25 IDF/avgdl on the filtered subset, NOT parent index."""
    # Construct corpus where 'rare' appears in 1 Adams row and 40 Other rows (huge IDF shift when filtered),
    # and Other rows are much longer (shifting avgdl).
    rows: list[dict[str, Any]] = [
        {"id": "a1", "county": "Adams", "text": "rare bridge deck"},
        {"id": "a2", "county": "Adams", "text": "bridge deck"},
        {"id": "a3", "county": "Adams", "text": "culvert deck"},
        {"id": "a4", "county": "Adams", "text": "tunnel deck"},
    ]
    long_pad = " ".join(f"padding{j}" for j in range(60))
    for i in range(40):
        rows.append({"id": f"o{i:02d}", "county": "Other", "text": f"rare bridge {long_pad} item{i}"})

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", rows, key="id")
        b.add_table("adams_only", [r for r in rows if r["county"] == "Adams"], key="id")

        # Warm the parent table's persisted Tantivy index first!
        parent_filtered = (
            b["docs"].search("rare OR bridge").filter("county = 'Adams'").project("id, score").fetchall()
        )
        assert [r[0] for r in parent_filtered] == ["a1", "a2"]

        # .filter().search() MUST compute BM25 on the 4-row Adams subset (matching standalone adams_only table),
        # NOT reuse parent table's Tantivy index!
        filter_then_search = (
            b["docs"].filter("county = 'Adams'").search("rare OR bridge").project("id, score").fetchall()
        )
        standalone_adams = b["adams_only"].search("rare OR bridge").project("id, score").fetchall()

        assert [r[0] for r in filter_then_search] == [r[0] for r in standalone_adams]
        for (id1, s1), (id2, s2) in zip(filter_then_search, standalone_adams, strict=True):
            assert id1 == id2
            assert s1 == pytest.approx(s2, rel=1e-12, abs=1e-12)

        # Confirm the BM25 scores truly differ from parent-indexed .search().filter()!
        assert not math.isclose(filter_then_search[0][1], parent_filtered[0][1], rel_tol=1e-3)

        # Saved view and ad-hoc SQL derived relations preserve exact parity with standalone subset too.
        b.save_view("adams_view", "SELECT unit_ref, id, county, text FROM docs WHERE county = 'Adams'")
        view_res = b["adams_view"].search("rare OR bridge").project("id, score").fetchall()
        sql_res = b.sql("SELECT id, county, text FROM docs WHERE county = 'Adams'").search("rare OR bridge").project("id, score").fetchall()
        for cand in (view_res, sql_res):
            assert [r[0] for r in cand] == [r[0] for r in standalone_adams]
            for (_, sc), (_, se) in zip(cand, standalone_adams, strict=True):
                assert sc == pytest.approx(se, rel=1e-12, abs=1e-12)


def test_persisted_hybrid_and_dense_similar_exact_parity_and_edge_cases(tmp_path: Path) -> None:
    """Persisted narrow hybrid & dense similar() match ephemeral and independent Python RRF reference bit-for-bit."""
    n, dim = 60, 32
    tbl, vecs, cfg = _make_wide_emb_table(n=n, dim=dim, seed=23, include_special_vecs=True)
    q_text = "municipal bridge girder inspection"
    q_vec = np.asarray(semantic.encode(cfg, [q_text])[0], dtype=np.float64)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("emb", tbl, key="id")
        rel = b["emb"]
        ephem_same_order = rel.order("unit_ref ASC").filter("id >= 0")

        # 1. Hybrid similar(query_str, keywords=True, limit=k) across k < N, k == N, limit=None, and chained .limit().
        for lim in (1, 7, 20, n, None):
            pers_rel = rel.similar(q_text, keywords=True, limit=lim, k=60)
            eph_rel = ephem_same_order.similar(q_text, keywords=True, limit=lim, k=60)
            _assert_relations_exact_parity(pers_rel, eph_rel)

        _assert_relations_exact_parity(
            rel.similar(q_text, keywords=True).limit(12),
            ephem_same_order.similar(q_text, keywords=True).limit(12),
        )

        # 2. Verify against independent Python/NumPy RRF calculation (including ties, NULL text, zero/NaN/Inf vectors).
        bm25_urefs = [r[0] for r in rel.search(q_text, column="text", conjunctive=False).project("unit_ref").fetchall()]
        bm25_rank = {u: idx + 1 for idx, u in enumerate(bm25_urefs)}

        urefs = [r[0] for r in rel.project("unit_ref").fetchall()]
        vecs_f64 = vecs.astype(np.float64)
        qnorm = float(np.linalg.norm(q_vec))
        cos_by_u: dict[str, float | None] = {}
        for u, v in zip(urefs, vecs_f64, strict=True):
            if not np.all(np.isfinite(v)):
                cos_by_u[u] = None
                continue
            vnorm = float(np.linalg.norm(v))
            c = float(np.dot(v, q_vec) / (vnorm * qnorm)) if vnorm > 0.0 and qnorm > 0.0 else float("nan")
            cos_by_u[u] = None if (math.isnan(c) or math.isinf(c)) else c

        v_sorted = sorted(
            urefs,
            key=lambda u: (cos_by_u[u] is None, -(cos_by_u[u] or 0.0), u),
        )
        vr_map = {u: idx + 1 for idx, u in enumerate(v_sorted)}
        rrf_score = {
            u: (1.0 / (60 + vr_map[u]) if cos_by_u[u] is not None else 0.0)
            + (1.0 / (60 + bm25_rank[u]) if u in bm25_rank else 0.0)
            for u in urefs
        }
        ref_order = sorted(urefs, key=lambda u: (cos_by_u[u] is None, -rrf_score[u], u))

        got_all = rel.similar(q_text, keywords=True, k=60).project("unit_ref, score, id").fetchall()
        assert [u for u, _, _ in got_all] == ref_order
        for u, sc, _ in got_all:
            assert sc == pytest.approx(rrf_score[u], rel=1e-12, abs=1e-12)
        # Verify the 3 special invalid-vector rows sort strictly at the end.
        assert {doc_id for _, _, doc_id in got_all[-3:]} == {n - 3, n - 2, n - 1}

        # 3. Dense-only persisted similar(limit=k) matches ephemeral bit-for-bit across k < N and None.
        for lim in (1, 10, n, None):
            _assert_relations_exact_parity(rel.similar(q_text, limit=lim), ephem_same_order.similar(q_text, limit=lim))

        # 4. Post-filter after hybrid similar() (both limit=None and limit=k).
        _assert_relations_exact_parity(
            rel.similar(q_text, keywords=True).filter("county = 'Adams'").limit(5),
            ephem_same_order.similar(q_text, keywords=True).filter("county = 'Adams'").limit(5),
        )
        _assert_relations_exact_parity(
            rel.similar(q_text, keywords=True, limit=25).filter("county = 'Adams'"),
            ephem_same_order.similar(q_text, keywords=True, limit=25).filter("county = 'Adams'"),
        )

        # 5. limit=0 is rejected with invalid_argument; zero BM25 hits still ranks dense cleanly; empty table is empty.
        with pytest.raises(LaceleafError) as exc_lim0:
            rel.similar(q_text, keywords=True, limit=0)
        assert exc_lim0.value.code == "invalid_argument"

        _assert_relations_exact_parity(
            rel.similar(q_vec, keywords="zzzz_nonexistent_token_xyz", limit=10),
            ephem_same_order.similar(q_vec, keywords="zzzz_nonexistent_token_xyz", limit=10),
        )

        # Steering (positive/negative) + keywords on persisted relation.
        _assert_relations_exact_parity(
            rel.similar(positive=[vecs[2].astype(np.float64)], negative=[vecs[10].astype(np.float64)], keywords="bridge", limit=10),
            ephem_same_order.similar(positive=[vecs[2].astype(np.float64)], negative=[vecs[10].astype(np.float64)], keywords="bridge", limit=10),
        )

        # Empty persisted table returns typed empty relation with exact columns.
        empty_tbl = tbl.slice(0, 0)
        b.add_table("empty_emb", empty_tbl, key="id")
        empty_res = b["empty_emb"].similar(q_text, keywords=True, limit=5)
        assert list(empty_res.columns) == [*b["empty_emb"].columns, "score"]
        assert empty_res.fetchall() == []


def test_fts_and_hybrid_index_freshness_after_updates_appends_deletes(tmp_path: Path) -> None:
    """Mutations (append, update, schema evolution, delete, embedder mismatch) invalidate all P8 caches immediately."""
    dim = 16
    cfg = semantic.config("hash", None, dim, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)

    def make_row(doc_id: int, county: str, text: str | None, *, extra: str | None = None) -> dict[str, Any]:
        vec = semantic.encode(cfg, [text or ""])[0]
        row: dict[str, Any] = {
            "id": doc_id,
            "county": county,
            "text": text,
            "vector": vec,
            "embedder": cfg_json,
            "embedding_model": cfg_tag,
        }
        if extra is not None:
            row["extra_col"] = extra
        return row

    with laceleaf.open(tmp_path / "b", create=True) as b:
        initial = [
            make_row(1, "Adams", "bridge alpha girder"),
            make_row(2, "Adams", "bridge beta span"),
            make_row(3, "Baker", "culvert gamma pipe"),
            make_row(4, "Baker", "bridge delta pier"),
        ]
        b.add_table("emb", initial, key="id")

        # Hold pre-mutation relation handle to confirm snapshot isolation too.
        held_rev1 = b["emb"]

        # Warm FTS index + empty-schema cache + embedder metadata cache + dim cache.
        assert {r[0] for r in b["emb"].search("bridge").project("id").fetchall()} == {1, 2, 4}
        assert len(b["emb"].similar("bridge alpha", keywords=True, limit=3).fetchall()) == 3

        # 1. APPEND: new row with unique keyword 'zephyr' appears immediately in FTS and hybrid similar().
        b.add_table("emb", [make_row(5, "Adams", "zephyr bridge cable")], key="id")
        assert b["emb"].search("zephyr").limit(5).project("id").fetchall() == [(5,)]
        assert b["emb"].search("bridge").filter("county = 'Adams'").limit(5).project("id").fetchall()
        hyb_z = b["emb"].similar("zephyr bridge cable", keywords=True, limit=2).project("id").fetchall()
        assert hyb_z[0][0] == 5

        # 2. UPDATE: overwrite id=1 text to remove 'alpha'; verify zero stale/phantom hits.
        b.add_table("emb", [make_row(1, "Adams", "renamed lighthouse beacon")], key="id")
        assert b["emb"].search("alpha").fetchall() == []  # zero stale/phantom hits
        srch_v2 = b["emb"].search("lighthouse").limit(5)
        assert srch_v2.project("id").fetchall() == [(1,)]
        assert b["emb"].similar("lighthouse beacon", keywords=True, limit=1).project("id").fetchall() == [(1,)]

        # 3. DELETE: delete id=4 and id=5 -> zero phantom rows or stale keys in FTS or hybrid similar().
        b.delete_rows("emb", [4, 5])
        assert b["emb"].search("zephyr").fetchall() == []
        assert b["emb"].search("delta").fetchall() == []
        remaining_ids = {r[0] for r in b["emb"].search("bridge").project("id").fetchall()}
        assert remaining_ids == {2}
        hyb_after_del = b["emb"].similar("bridge", keywords=True, limit=10).project("id").fetchall()
        assert {r[0] for r in hyb_after_del} == {1, 2, 3}
        assert hyb_after_del[0][0] == 2

        # Held pre-mutation handle still sees rev 1 cleanly without error.
        assert {r[0] for r in held_rev1.search("alpha").project("id").fetchall()} == {1}

        # 4. SCHEMA EVOLUTION (replace table with new column) invalidates _EMPTY_BASE_CACHE immediately.
        b.add_table(
            "emb",
            [
                make_row(1, "Adams", "renamed lighthouse beacon", extra="v2"),
                make_row(2, "Adams", "bridge beta span", extra="v2"),
            ],
            key="id",
            mode="replace",
        )
        srch_v3 = b["emb"].search("lighthouse").limit(5)
        assert "extra_col" in srch_v3.columns
        assert srch_v3.project("id, extra_col").fetchall() == [(1, "v2")]

        # 5. STALE / MIXED EMBEDDER INVALIDATION: appending row with different embedding_model invalidates
        # _EMBEDDER_META_CACHE immediately.
        other_cfg = semantic.config("hash", None, dim + 4, None)
        b.add_table(
            "emb",
            [{
                "id": 99,
                "county": "Adams",
                "text": "mixed embedder row",
                "vector": semantic.encode(cfg, ["mixed"])[0],
                "embedder": semantic.canonical_config_json(other_cfg),
                "embedding_model": semantic.tag(other_cfg),
                "extra_col": "v2",
            }],
            key="id",
        )
        with pytest.raises(LaceleafError) as exc_mix:
            b["emb"].similar("bridge", keywords=True, limit=2)
        assert exc_mix.value.code == "invalid_argument"


def test_embedder_cache_still_detects_reregistered_stale_embedder(tmp_path: Path) -> None:
    """Warm _EMBEDDER_META_CACHE must still run live tag() validation so re-registered embedders raise stale_embeddings."""
    name = "p8_test_rereg_emb"
    try:
        semantic.register_embedder(name, version="1", encode=lambda items: [[1.0, 0.0] for _ in items])
        cfg = semantic.config(name, None, 2, None)
        rows = [{
            "id": 1,
            "text": "bridge report",
            "vector": [1.0, 0.0],
            "embedder": semantic.canonical_config_json(cfg),
            "embedding_model": semantic.tag(cfg),
        }]
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_table("emb", rows, key="id")
            # Warm _EMBEDDER_META_CACHE
            assert b["emb"].similar("bridge", keywords=True, limit=1).project("id").fetchall() == [(1,)]

            # Re-register same embedder with a bumped version -> cached metadata MUST still raise stale_embeddings!
            semantic.register_embedder(name, version="2", encode=lambda items: [[1.0, 0.0] for _ in items])
            with pytest.raises(LaceleafError) as exc_stale:
                b["emb"].similar("bridge", keywords=True, limit=1)
            assert exc_stale.value.code == "stale_embeddings"
    finally:
        semantic.unregister_embedder(name)
