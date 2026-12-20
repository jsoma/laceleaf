"""Wave 2 Lane D4 tests: consolidated search / similar / similar_each API."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search import semantic
from laceleaf.sources.splitters import text_chunks
from laceleaf.units import File, Row, Shape
from laceleaf_tools import embed, register_embedder, unregister_embedder


def _make_row(relation: str, ref: str, data: dict[str, Any]) -> Row:
    row = Row.__new__(Row)
    row.ref = ref
    row._shape = Shape(relation, list(data.keys()))
    row._values = tuple(data.values())
    return row


def _make_file(ref: str, name: str, path: Path, *, kind: str = "image", mime: str = "image/png") -> File:
    f = File.__new__(File)
    f.ref = ref
    f.file = name
    f.path = str(path)
    f.page_count = None
    f.duration = None
    f.added_at = None
    f.error = None
    f.kind = kind
    f.mime = mime
    return f


# ---------------------------------------------------------------------------
# 1. API surface consolidation: retired spellings removed, keyword search intact
# ---------------------------------------------------------------------------


def test_retired_spellings_removed_and_keyword_search_unchanged(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": 1, "text": "Main Street bridge repair funding approved"},
                {"id": 2, "text": "Public library extends evening study hours"},
            ],
            key="id",
        )
        b.add_table(
            "notes",
            [
                {"id": 1, "text": "Bridge inspection checklist for north span"},
                {"id": 2, "text": "Parks department summer schedule"},
            ],
            key="id",
        )
        b.run(embed(dim=32), over="docs", into="vecs")

        rel = b["vecs"]
        assert not hasattr(rel, "semantic")
        assert not hasattr(rel, "hybrid")
        assert not hasattr(b, "semantic_search")
        assert not hasattr(b, "hybrid_search")
        assert hasattr(rel, "search")
        assert hasattr(rel, "similar")
        assert hasattr(rel, "similar_each")

        # Keyword BM25 search on an embedding relation is unaffected by vectors and chains .limit()
        kw_hits = rel.search("bridge").limit(1).project("text, score").fetchall()
        assert len(kw_hits) == 1
        assert "bridge" in kw_hits[0][0].lower()
        assert kw_hits[0][1] > 0.0

        # Multi-relation keyword search on Bucket.search([rel1, rel2], q) stays intact
        multi = b.search([b["docs"], b["notes"]], "bridge", column="text").project("found_in, text").fetchall()
        assert {r[0] for r in multi} == {"docs", "notes"}
        assert all("bridge" in r[1].lower() for r in multi)


# ---------------------------------------------------------------------------
# 2. Plain scored relation by default (limit=None): filter BEFORE top-k
# ---------------------------------------------------------------------------


def test_similar_plain_scored_relation_filters_before_topk_and_without_unit_ref(tmp_path: Path) -> None:
    # 10 rows across two counties: 8 "Other" rows have very high similarity to [1, 0],
    # while 2 "Adams" rows are ranked 9th and 10th globally.
    rows: list[dict[str, Any]] = []
    for i in range(8):
        angle = 0.01 * (i + 1)
        rows.append({
            "id": i + 1,
            "county": "Other",
            "title": f"other-{i + 1}",
            "vector": [float(np.cos(angle)), float(np.sin(angle))],
        })
    rows.append({"id": 9, "county": "Adams", "title": "adams-best", "vector": [0.5, 0.866]})
    rows.append({"id": 10, "county": "Adams", "title": "adams-second", "vector": [0.2, 0.98]})

    qvec = np.array([1.0, 0.0], dtype=np.float64)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", rows, key="id")

        # Default limit=None scores ALL 10 rows so .filter("county = 'Adams'").limit(5) finds both Adams rows
        all_scored = b["docs"].similar(qvec)
        assert len(all_scored.fetchall()) == 10
        adams_hits = all_scored.filter("county = 'Adams'").limit(5).project("title, score").fetchall()
        assert [r[0] for r in adams_hits] == ["adams-best", "adams-second"]
        assert adams_hits[0][1] > adams_hits[1][1]

        # Calling .limit(5) equals explicit limit=5
        via_chain = b["docs"].similar(qvec).limit(5).project("id, score").fetchall()
        via_arg = b["docs"].similar(qvec, limit=5).project("id, score").fetchall()
        assert via_chain == via_arg
        assert len(via_chain) == 5

        # Relation without unit_ref ties broken by input row position
        no_uref = b.sql("SELECT id, title, vector FROM docs WHERE id IN (9, 10) ORDER BY id DESC")
        tied_q = np.array([0.0, 1.0], dtype=np.float64)
        # Put identical vectors without unit_ref to verify positional tie-break
        b.add_table(
            "ties",
            [
                {"id": 1, "label": "first", "vector": [1.0, 0.0]},
                {"id": 2, "label": "second", "vector": [1.0, 0.0]},
                {"id": 3, "label": "third", "vector": [1.0, 0.0]},
            ],
            key="id",
        )
        no_uref_ties = b.sql("SELECT label, vector FROM ties ORDER BY id DESC")
        got = no_uref_ties.similar(np.array([1.0, 0.0])).project("label").fetchall()
        assert [r[0] for r in got] == ["third", "second", "first"]
        assert tied_q is not None and no_uref is not None


# ---------------------------------------------------------------------------
# 3. Vector column auto-detection and validation
# ---------------------------------------------------------------------------


def test_vector_column_autodetect_and_validation(tmp_path: Path) -> None:
    qvec = np.array([1.0, 0.0], dtype=np.float32)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        # Prefers "vector" even when another float-list column exists
        b.add_table(
            "pref_vector",
            [
                {"id": 1, "vector": [1.0, 0.0], "other": [0.0, 1.0]},
                {"id": 2, "vector": [0.0, 1.0], "other": [1.0, 0.0]},
            ],
            key="id",
        )
        assert b["pref_vector"].similar(qvec, limit=1).project("id").fetchone() == (1,)
        assert b["pref_vector"].similar(qvec, limit=1, vector_column="other").project("id").fetchone() == (2,)

        # Single float-list column with arbitrary name auto-detected
        b.add_table(
            "single_emb",
            [{"id": 1, "emb": [1.0, 0.0]}, {"id": 2, "emb": [0.0, 1.0]}],
            key="id",
        )
        assert b["single_emb"].similar(qvec, limit=1).project("id").fetchone() == (1,)

        # Ambiguous multiple float-list columns without "vector" refused unless vector_column= passed
        b.add_table(
            "ambig",
            [{"id": 1, "emb_a": [1.0, 0.0], "emb_b": [0.0, 1.0]}],
            key="id",
        )
        with pytest.raises(LaceleafError) as exc_ambig:
            b["ambig"].similar(qvec)
        assert exc_ambig.value.code == "invalid_argument"
        assert b["ambig"].similar(qvec, vector_column="emb_a").project("id").fetchone() == (1,)

        # Non-float-list column or missing column refused
        b.add_table("no_vec", [{"id": 1, "text": "hello", "ints": [1, 2]}], key="id")
        with pytest.raises(LaceleafError) as exc_none:
            b["no_vec"].similar(qvec)
        assert exc_none.value.code == "invalid_argument"
        with pytest.raises(LaceleafError) as exc_bad_col:
            b["no_vec"].similar(qvec, vector_column="text")
        assert exc_bad_col.value.code == "invalid_argument"
        with pytest.raises(LaceleafError) as exc_missing:
            b["no_vec"].similar(qvec, vector_column="missing")
        assert exc_missing.value.code == "invalid_argument"


# ---------------------------------------------------------------------------
# 4. NumPy 1-D vector input (no embedder call) and validation
# ---------------------------------------------------------------------------


def test_similar_numpy_vector_no_embedder_call_and_validation(tmp_path: Path) -> None:
    calls = 0

    def counting_embed(items: Any) -> list[list[float]]:
        nonlocal calls
        calls += 1
        return [[1.0, 0.0, 0.0] if "alpha" in str(x) else [0.0, 1.0, 0.0] for x in items]

    register_embedder("d4_no_call", counting_embed, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_table("docs", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}], key="id")
            b.run(embed(engine="d4_no_call", dim=3), over="docs", into="vecs")
            calls = 0

            # float32 and float64 1-D ndarray must NOT invoke embedder
            hit32 = b["vecs"].similar(np.array([0.0, 1.0, 0.0], dtype=np.float32), limit=1).project("text, score").fetchone()
            assert hit32 is not None and hit32[0] == "beta" and hit32[1] == pytest.approx(1.0)
            hit64 = b["vecs"].similar(np.array([1.0, 0.0, 0.0], dtype=np.float64), limit=1).project("text, score").fetchone()
            assert hit64 is not None and hit64[0] == "alpha" and hit64[1] == pytest.approx(1.0)
            assert calls == 0

            # Invalid ndarray shapes / values / dims rejected
            bad_arrays = [
                np.array(1.0),  # 0-D
                np.array([[1.0, 0.0, 0.0]]),  # 2-D
                np.array([], dtype=np.float32),  # empty
                np.array([float("nan"), 0.0, 0.0]),  # NaN
                np.array([float("inf"), 0.0, 0.0]),  # Inf
                np.array([1.0, 0.0]),  # wrong dim
                np.array([True, False, True]),  # bool dtype
            ]
            for bad in bad_arrays:
                with pytest.raises(LaceleafError) as exc:
                    b["vecs"].similar(bad)
                assert exc.value.code == "invalid_argument"
    finally:
        unregister_embedder("d4_no_call")


# ---------------------------------------------------------------------------
# 5. Image / Path / File / Row single-item inputs
# ---------------------------------------------------------------------------


def test_similar_image_path_file_and_row_inputs(tmp_path: Path) -> None:
    red_path = tmp_path / "red.png"
    blue_path = tmp_path / "blue.png"
    Image.new("RGB", (4, 4), color=(255, 0, 0)).save(red_path)
    Image.new("RGB", (4, 4), color=(0, 0, 255)).save(blue_path)

    received_types: list[type[Any]] = []

    def color_embedder(item: Any) -> list[float]:
        received_types.append(type(item))
        if isinstance(item, Image.Image):
            r, g, b_ch = item.convert("RGB").getpixel((0, 0))
            return [float(r) / 255.0, float(g) / 255.0, float(b_ch) / 255.0]
        if isinstance(item, Path):
            with Image.open(item) as im:
                r, g, b_ch = im.convert("RGB").getpixel((0, 0))
                return [float(r) / 255.0, float(g) / 255.0, float(b_ch) / 255.0]
        if isinstance(item, File):
            with Image.open(item.path) as im:
                r, g, b_ch = im.convert("RGB").getpixel((0, 0))
                return [float(r) / 255.0, float(g) / 255.0, float(b_ch) / 255.0]
        raise AssertionError(f"unexpected item {item!r}")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "photos",
            [
                {"id": 1, "name": "red", "vector": [1.0, 0.0, 0.0]},
                {"id": 2, "name": "green", "vector": [0.0, 1.0, 0.0]},
                {"id": 3, "name": "blue", "vector": [0.0, 0.0, 1.0]},
            ],
            key="id",
        )

        # PIL.Image.Image via explicit embedder=
        img = Image.new("RGB", (4, 4), color=(255, 0, 0))
        hit_img = b["photos"].similar(img, limit=1, embedder=color_embedder).project("name, score").fetchone()
        assert hit_img is not None and hit_img[0] == "red" and hit_img[1] == pytest.approx(1.0)

        # pathlib.Path via explicit embedder=
        hit_path = b["photos"].similar(blue_path, limit=1, embedder=color_embedder).project("name, score").fetchone()
        assert hit_path is not None and hit_path[0] == "blue" and hit_path[1] == pytest.approx(1.0)

        # Laceleaf File via explicit embedder=
        f_unit = _make_file("files:1", "red.png", red_path)
        hit_file = b["photos"].similar(f_unit, limit=1, embedder=color_embedder).project("name, score").fetchone()
        assert hit_file is not None and hit_file[0] == "red" and hit_file[1] == pytest.approx(1.0)
        assert received_types == [Image.Image, type(blue_path), File]

        # Laceleaf Row carrying vector column uses vector directly without calling embedder
        received_types.clear()
        green_row = _make_row("photos", "photos:2", {"id": 2, "name": "green", "vector": [0.0, 1.0, 0.0]})
        hit_row = b["photos"].similar(green_row, limit=1).project("name, score").fetchone()
        assert hit_row is not None and hit_row[0] == "green" and hit_row[1] == pytest.approx(1.0)
        assert received_types == []

        # Built-in hash embedder cleanly refuses PIL.Image with invalid_argument
        b.add_table("docs", [{"id": 1, "text": "red bridge"}], key="id")
        b.run(embed(dim=16), over="docs", into="vecs")
        with pytest.raises(LaceleafError) as exc_hash_img:
            b["vecs"].similar(img)
        assert exc_hash_img.value.code == "invalid_argument"

        # Registered custom multimodal embedder stored on layer receives PIL.Image directly without embedder=
        def mm_embed(items: Any) -> list[list[float]]:
            return [
                color_embedder(x) if isinstance(x, (Image.Image, Path, File)) else [0.0, 1.0, 0.0]
                for x in items
            ]

        register_embedder("d4_mm_img", mm_embed, version="1")
        try:
            mm_cfg = semantic.config("d4_mm_img", None, 3, None)
            b.add_table(
                "mm_photos",
                [
                    {"id": 1, "name": "red", "vec": [1.0, 0.0, 0.0], "embedder": semantic.canonical_config_json(mm_cfg), "embedding_model": semantic.tag(mm_cfg)},
                    {"id": 2, "name": "blue", "vec": [0.0, 0.0, 1.0], "embedder": semantic.canonical_config_json(mm_cfg), "embedding_model": semantic.tag(mm_cfg)},
                ],
                key="id",
            )
            mm_hit = b["mm_photos"].similar(blue_path, limit=1).project("name, score").fetchone()
            assert mm_hit is not None and mm_hit[0] == "blue" and mm_hit[1] == pytest.approx(1.0)
        finally:
            unregister_embedder("d4_mm_img")


# ---------------------------------------------------------------------------
# 6. Codex's 10-photos test: bare list refused, positive=[...] -> 5 rows,
#    similar_each([...], limit=5) -> 50 rows
# ---------------------------------------------------------------------------


def test_codex_ten_photos_bare_list_positive_and_similar_each(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_gallery = 25
    dim = 16
    gallery = rng.standard_normal((n_gallery, dim)).astype(np.float32)
    photos_q = [gallery[i].copy() for i in range(10)]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "photos",
            [{"id": i, "label": f"photo-{i:02d}", "vector": gallery[i].tolist()} for i in range(n_gallery)],
            key="id",
        )

        # 1. Bare positional list / tuple MUST be refused with guidance to positive= and similar_each
        for bad_seq in (photos_q, tuple(photos_q)):
            with pytest.raises(LaceleafError) as exc:
                b["photos"].similar(bad_seq)
            assert exc.value.code == "invalid_argument"
            msg = str(exc.value)
            assert "positive=" in msg
            assert "similar_each" in msg

        # 2. photos.similar(positive=[p1..p10]).limit(5) -> 5 rows total (1 combined ranking)
        combined = b["photos"].similar(positive=photos_q).limit(5).project("id, score").fetchall()
        assert len(combined) == 5
        assert [r[1] for r in combined] == sorted([r[1] for r in combined], reverse=True)

        # 3. photos.similar_each([p1..p10], limit=5) -> 50 rows (5 per photo, query_id 0..9)
        each = b["photos"].similar_each(photos_q, limit=5)
        rows = each.project("query_id, id, score").fetchall()
        assert len(rows) == 50
        # Ordered by query_id ASC, score DESC
        qids = [r[0] for r in rows]
        assert qids == [q_i for q_i in range(10) for _ in range(5)]
        for q_i in range(10):
            group = rows[q_i * 5 : (q_i + 1) * 5]
            # Exact self-match is rank 1 with cosine score ~1.0
            assert group[0][1] == q_i
            assert group[0][2] == pytest.approx(1.0, abs=1e-5)
            scores = [r[2] for r in group]
            assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# 7. Positive / negative steering and validation
# ---------------------------------------------------------------------------


def test_positive_negative_steering_and_validation(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "items",
            [
                {"id": 1, "name": "pos_pure", "vector": [1.0, 0.0, 0.0]},
                {"id": 2, "name": "pos_neg_mix", "vector": [0.7071, 0.7071, 0.0]},
                {"id": 3, "name": "neg_pure", "vector": [0.0, 1.0, 0.0]},
                {"id": 4, "name": "steered_target", "vector": [0.8, -0.6, 0.0]},
            ],
            key="id",
        )

        pos = [np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])]  # different norms -> L2-normalized before mean
        neg = [np.array([0.0, 1.0, 0.0])]
        # pos_mean = [1, 0, 0], neg_mean = [0, 1, 0] -> qvec = [1, -1, 0]
        # Cosine to steered_target [0.8, -0.6, 0] = (0.8 + 0.6) / sqrt(2) = 0.9899 > pos_pure (0.7071)
        steered = b["items"].similar(positive=pos, negative=neg).project("name, score").fetchall()
        assert steered[0][0] == "steered_target"
        assert steered[1][0] == "pos_pure"
        assert steered[-1][0] == "neg_pure"
        assert steered[0][1] == pytest.approx(1.4 / np.sqrt(2.0), abs=1e-4)

        # Identical positive and negative -> zero query vector -> no NaN, scores become NULL
        cancelled = b["items"].similar(
            positive=[np.array([1.0, 0.0, 0.0])],
            negative=[np.array([1.0, 0.0, 0.0])],
        ).project("id, score").fetchall()
        assert len(cancelled) == 4
        assert all(r[1] is None for r in cancelled)

        # Empty negative=[] is treated as no negatives
        empty_neg = b["items"].similar(positive=[np.array([1.0, 0.0, 0.0])], negative=[]).project("name").fetchone()
        assert empty_neg == ("pos_pure",)

        # Validation errors
        for bad_kwargs in (
            {"query": np.array([1.0, 0.0, 0.0]), "positive": pos},
            {"query": np.array([1.0, 0.0, 0.0]), "negative": neg},
            {},
            {"negative": neg},
            {"positive": []},
            {"positive": "not-a-list"},
            {"positive": pos, "negative": "not-a-list"},
        ):
            with pytest.raises(LaceleafError) as exc:
                b["items"].similar(**bad_kwargs)  # type: ignore[arg-type]
            assert exc.value.code == "invalid_argument"


# ---------------------------------------------------------------------------
# 8. Hybrid RRF via explicit keywords= (True / str / vector + keywords / filter before top-k)
# ---------------------------------------------------------------------------


def test_similar_keywords_hybrid_rrf_modes_and_validation(tmp_path: Path) -> None:
    cfg = semantic.config("hash", None, 32, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": 1, "county": "Other", "text": "Main Street bridge repair funding approved"},
                {"id": 2, "county": "Other", "text": "Highway overpass bridge inspection report"},
                {"id": 3, "county": "Adams", "text": "Adams county bridge culvert maintenance"},
                {"id": 4, "county": "Adams", "text": "Public library extends evening study hours"},
            ],
            key="id",
        )
        b.run(embed(dim=32), over="docs", into="vecs")

        # 1. keywords=True with str query fuses vector + BM25 for query
        hyb_true = b["vecs"].similar("bridge repair", keywords=True, limit=2).project("text, score").fetchall()
        assert len(hyb_true) == 2
        assert "bridge repair" in hyb_true[0][0].lower()

        # 2. keywords="bridge" with a NumPy vector query AND with positive=[...]
        qvec = np.array(semantic.encode(cfg, ["evening study hours"])[0], dtype=np.float64)
        hyb_vec_kw = b["vecs"].similar(qvec, keywords="bridge").project("text, score").fetchall()
        assert len(hyb_vec_kw) == 4
        assert all(r[1] > 0.0 for r in hyb_vec_kw)

        hyb_pos_kw = b["vecs"].similar(positive=["library hours"], keywords="bridge", limit=4).project("text, score").fetchall()
        assert len(hyb_pos_kw) == 4

        # 3. Hybrid with limit=None supports .filter(...).limit(...) BEFORE top-k
        # Join county metadata back via SQL so we can filter on county
        joined = b.sql("SELECT v.*, d.county FROM vecs v JOIN docs d ON d.text = v.text")
        adams_hyb = joined.similar("bridge", keywords=True).filter("county = 'Adams'").limit(1).project("text").fetchone()
        assert adams_hyb is not None and "Adams county bridge" in adams_hyb[0]

        # 4. Tied BM25 ordinal parity on ordered ad-hoc relation
        vec = semantic.encode(cfg, ["bridge"])[0]
        b.add_table(
            "tied_docs",
            [
                {"id": 1, "text": "bridge", "vec": vec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 2, "text": "bridge", "vec": vec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 3, "text": "bridge", "vec": vec, "embedder": cfg_json, "embedding_model": cfg_tag},
            ],
            key="id",
        )
        ordered_rel = b.sql("SELECT * FROM tied_docs ORDER BY unit_ref DESC")
        hyb_tied = ordered_rel.similar("bridge", keywords=True, limit=3, k=60).project("id, score").fetchall()
        assert [r[0] for r in hyb_tied] == [1, 3, 2]
        assert hyb_tied[0][1] == pytest.approx(1.0 / 61.0 + 1.0 / 63.0)
        assert hyb_tied[1][1] == pytest.approx(1.0 / 63.0 + 1.0 / 61.0)
        assert hyb_tied[2][1] == pytest.approx(2.0 / 62.0)

        # 5. Validation errors for keywords=
        with pytest.raises(LaceleafError) as exc_kw_vec:
            b["vecs"].similar(qvec, keywords=True)
        assert exc_kw_vec.value.code == "invalid_argument"

        with pytest.raises(LaceleafError) as exc_kw_pos:
            b["vecs"].similar(positive=["bridge"], keywords=True)
        assert exc_kw_pos.value.code == "invalid_argument"

        for bad_kw in ("", "   ", 123):
            with pytest.raises(LaceleafError) as exc_bad_kw:
                b["vecs"].similar("bridge", keywords=bad_kw)  # type: ignore[arg-type]
            assert exc_bad_kw.value.code == "invalid_argument"


# ---------------------------------------------------------------------------
# 9. similar_each: Mapping keys, batch embedding, project/filtered scopes, errors
# ---------------------------------------------------------------------------


def test_similar_each_mapping_batch_embed_project_and_validation(tmp_path: Path) -> None:
    embed_calls: list[list[Any]] = []

    def batch_counting_embed(items: Any) -> list[list[float]]:
        embed_calls.append(list(items))
        out: list[list[float]] = []
        for item in items:
            s = str(item).lower()
            out.append([
                1.0 if "bridge" in s else 0.0,
                1.0 if "library" in s else 0.0,
                1.0 if "park" in s else 0.0,
                0.1,
            ])
        return out

    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "bridge.txt").write_text("Main Street bridge repair funding approved.\n", encoding="utf-8")
    (drop / "library.txt").write_text("Public library extends evening study hours.\n", encoding="utf-8")
    (drop / "park.txt").write_text("Central park playground renovation scheduled.\n", encoding="utf-8")
    (drop / "outside.txt").write_text("Bridge memo outside project scope.\n", encoding="utf-8")

    register_embedder("d4_batch_test", batch_counting_embed, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.sync_folder("files", drop, prefix="city")
            b.add_table(
                "beats",
                [
                    {"id": 1, "file": "city/bridge.txt"},
                    {"id": 2, "file": "city/library.txt"},
                    {"id": 3, "file": "city/park.txt"},
                ],
                key="id",
            )
            b.format_views()
            proj = b.project("city", files="SELECT file FROM beats")
            proj.define("chunks", text_chunks, over=b.chunks("files", chars=128))
            proj.define("vecs", embed(engine="d4_batch_test", dim=4), over="chunks")
            b.refresh("city.vecs")

            # 1. Mapping keys preserved, ordered by query_id ASC, score DESC, batch-embedded in 1 call!
            embed_calls.clear()
            res = proj["vecs"].similar_each(
                {"z_park": "park renovation", "a_bridge": "bridge funding", "m_lib": "library hours"},
                limit=2,
            )
            rows = res.project("query_id, text, score").fetchall()
            assert len(embed_calls) == 1
            assert len(embed_calls[0]) == 3
            assert len(rows) == 6
            assert [r[0] for r in rows] == ["a_bridge", "a_bridge", "m_lib", "m_lib", "z_park", "z_park"]
            assert "bridge" in rows[0][1].lower()
            assert "library" in rows[2][1].lower()
            assert "park" in rows[4][1].lower()
            assert all("outside project scope" not in r[1] for r in rows)

            # 2. Works on proj.sql(...) and filtered relations
            sql_rows = proj.sql("SELECT * FROM vecs").similar_each(["bridge", "library"], limit=1).project("query_id, text").fetchall()
            assert len(sql_rows) == 2
            assert sql_rows[0][0] == 0 and "bridge" in sql_rows[0][1].lower()
            assert sql_rows[1][0] == 1 and "library" in sql_rows[1][1].lower()

            filt_rows = (
                proj["vecs"]
                .filter("text NOT LIKE '%bridge%'")
                .similar_each(["bridge", "library"], limit=1)
                .project("query_id, text")
                .fetchall()
            )
            assert len(filt_rows) == 2
            assert all("bridge" not in r[1].lower() for r in filt_rows)
    finally:
        unregister_embedder("d4_batch_test")


def test_similar_each_validation_empty_and_no_unit_ref(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "items",
            [
                {"id": 1, "label": "east", "vector": [1.0, 0.0]},
                {"id": 2, "label": "north", "vector": [0.0, 1.0]},
            ],
            key="id",
        )

        # Custom query_id_column / score_column on relation without unit_ref
        no_uref = b.sql("SELECT label, vector FROM items ORDER BY id DESC")
        renamed = no_uref.similar_each(
            {"k1": np.array([1.0, 0.0]), "k2": np.array([0.0, 1.0])},
            limit=1,
            query_id_column="qid",
            score_column="sim",
        ).project("qid, label, sim").fetchall()
        assert renamed == [("k1", "east", pytest.approx(1.0)), ("k2", "north", pytest.approx(1.0))]

        # Validation errors
        for bad_examples in ("bridge", b"bridge", [], {}, np.array([1.0, 0.0]), 42):
            with pytest.raises(LaceleafError) as exc_ex:
                b["items"].similar_each(bad_examples, limit=1)  # type: ignore[arg-type]
            assert exc_ex.value.code == "invalid_argument"

        for bad_limit in (0, -2, True):
            with pytest.raises(LaceleafError) as exc_lim:
                b["items"].similar_each([np.array([1.0, 0.0])], limit=bad_limit)  # type: ignore[arg-type]
            assert exc_lim.value.code == "invalid_argument"

        # Empty filtered relation returns typed empty result
        empty = b["items"].filter("1 = 0").similar_each([np.array([1.0, 0.0])], limit=2)
        assert "query_id" in empty.columns and "score" in empty.columns
        assert empty.fetchall() == []


# ---------------------------------------------------------------------------
# 10. Hybrid limit parity (no pre-RRF BM25 truncation) & duplicate unit_refs
# ---------------------------------------------------------------------------


def test_hybrid_limit_kwarg_matches_chained_limit_no_pre_rrf_truncation(tmp_path: Path) -> None:
    """Codex #4626 blocker 1: similar(q, keywords=..., limit=1) must match similar(q, keywords=...).limit(1)."""
    rows = [
        {
            "id": i,
            "text": "bridge" if i < 60 else "else",
            "vec": [1.0, 0.0 if i == 59 else (1.0 if i >= 60 else 100.0)],
        }
        for i in range(300)
    ]
    q = np.array([1.0, 0.0], dtype=np.float64)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", rows, key="id")

        via_chain = b["docs"].similar(q, keywords="bridge").limit(1).project("id, score").fetchone()
        via_kwarg = b["docs"].similar(q, keywords="bridge", limit=1).project("id, score").fetchone()

        assert via_chain is not None and via_kwarg is not None
        assert via_chain[0] == 59
        assert via_kwarg[0] == 59
        assert via_kwarg[1] == pytest.approx(via_chain[1])


def test_duplicate_unit_refs_union_all_and_joined_text_attribution(tmp_path: Path) -> None:
    """Codex #4626 blocker 2: duplicate unit_refs must not Cartesian-multiply or misattribute BM25 boost."""
    q = np.array([1.0, 0.0], dtype=np.float64)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": 0, "text": "bridge", "vec": [1.0, 0.0]},
                {"id": 1, "text": "other", "vec": [1.0, 0.0]},
            ],
            key="id",
        )
        b.add_table(
            "notes",
            [
                {"nid": "A", "doc_id": 0, "note_text": "bridge"},
                {"nid": "B", "doc_id": 0, "note_text": "other"},
            ],
            key="nid",
        )

        # (a) Identical duplicate rows via UNION ALL
        dup = b.sql("SELECT * FROM docs WHERE id = 0 UNION ALL SELECT * FROM docs WHERE id = 0")
        hyb_dup = dup.similar(q, keywords="bridge").project("id, score").fetchall()
        assert len(hyb_dup) == 2

        each_dup = dup.similar_each([q], limit=5).project("query_id, id, score").fetchall()
        assert len(each_dup) == 2

        # (b) Shared unit_ref with DIFFERENT joined text: only row A gets BM25 boost
        joined = b.sql(
            "SELECT d.unit_ref, d.vec, n.nid, n.note_text AS text "
            "FROM docs d JOIN notes n ON n.doc_id = d.id ORDER BY n.nid"
        )
        hyb_joined = joined.similar(q, keywords="bridge", k=60).project("nid, score").fetchall()
        assert len(hyb_joined) == 2
        assert hyb_joined[0][0] == "A"
        assert hyb_joined[1][0] == "B"
        assert hyb_joined[0][1] > hyb_joined[1][1]
        assert hyb_joined[0][1] == pytest.approx(1.0 / 61.0 + 1.0 / 61.0)
        assert hyb_joined[1][1] == pytest.approx(1.0 / 62.0)

        # (c) Saved view with duplicate unit_refs still uses synthetic row_id path (2 rows, not 4)
        b.save_view("dup_v", "SELECT * FROM docs WHERE id = 0 UNION ALL SELECT * FROM docs WHERE id = 0")
        hyb_view_dup = b["dup_v"].similar(q, keywords="bridge").project("id, score").fetchall()
        assert len(hyb_view_dup) == 2


def test_named_table_hybrid_reuses_persisted_fts_index_and_lexical_rank_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex #4642 blocker: named tables/files/layers must reuse persisted FTS index and exact lexical ranks."""
    from laceleaf.search import fts_index

    rows = [
        {
            "id": i,
            "text": "bridge" if i < 60 else "else",
            "vec": [1.0, 0.0 if i == 59 else (1.0 if i >= 60 else 100.0)],
        }
        for i in range(300)
    ]
    q = np.array([1.0, 0.0], dtype=np.float64)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", rows, key="id")

        # 1. Warm the persisted Tantivy index and capture exact lexical rank of id=59
        lexical_ids = [r[0] for r in b["docs"].search("bridge", column="text").project("id").fetchall()]
        lex_rank_59 = lexical_ids.index(59) + 1
        assert lex_rank_59 == 57
        expected_score_59 = 1.0 / (60 + 1) + 1.0 / (60 + lex_rank_59)

        # 2. Spy on fts_index._write_batches_to_index: two identical hybrid calls must do 0 index rebuilds
        build_calls = 0
        orig_write = fts_index._write_batches_to_index

        def spy_write(*args: Any, **kwargs: Any) -> Any:
            nonlocal build_calls
            build_calls += 1
            return orig_write(*args, **kwargs)

        monkeypatch.setattr(fts_index, "_write_batches_to_index", spy_write)

        hit1 = b["docs"].similar(q, keywords="bridge", column="text", limit=1).project("id, score").fetchone()
        hit2 = b["docs"].similar(q, keywords="bridge", column="text").limit(1).project("id, score").fetchone()

        assert build_calls == 0
        assert hit1 is not None and hit2 is not None
        assert hit1[0] == 59 and hit2[0] == 59
        assert hit1[1] == pytest.approx(expected_score_59, abs=1e-12)
        assert hit2[1] == pytest.approx(expected_score_59, abs=1e-12)


# ---------------------------------------------------------------------------
# 11. Hydrated list[float] / tuple / list[int] vectors in similar() & similar_each()
# ---------------------------------------------------------------------------


def test_similar_accepts_hydrated_list_tuple_and_int_vectors_without_embedder_call(tmp_path: Path) -> None:
    calls = 0

    def counting_embed(items: Any) -> list[list[float]]:
        nonlocal calls
        calls += 1
        out: list[list[float]] = []
        for item in items:
            s = str(item).lower()
            out.append([
                1.0 if "bridge" in s else 0.0,
                1.0 if "library" in s else 0.0,
                1.0 if "park" in s else 0.0,
                0.25,
            ])
        return out

    register_embedder("d4_list_vec", counting_embed, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_table(
                "docs",
                [
                    {"id": 1, "text": "Main Street bridge repair funding approved"},
                    {"id": 2, "text": "Public library extends evening study hours"},
                    {"id": 3, "text": "Central park playground renovation scheduled"},
                ],
                key="id",
            )
            b.run(embed(field="text", engine="d4_list_vec", dim=4), over="docs", into="emb")
            calls = 0

            # Exact #8 repro: vec hydrated from Relation.rows() is a Python list[float]
            rows = b["emb"].order("id").rows()
            vec1 = rows[0]["vec"]
            vec2 = rows[1]["vec"]
            assert isinstance(vec1, list)
            assert isinstance(vec2, list)

            expected = b["emb"].similar(np.asarray(vec1, dtype=np.float64)).project("id, score").fetchall()
            from_list = b["emb"].similar(vec1).project("id, score").fetchall()
            from_tuple = b["emb"].similar(tuple(vec1)).project("id, score").fetchall()
            assert from_list == expected
            assert from_tuple == expected

            # list[int] vector matches np.ndarray identically
            int_vec = [1, 0, 0, 0]
            assert (
                b["emb"].similar(int_vec).project("id, score").fetchall()
                == b["emb"].similar(np.asarray(int_vec, dtype=np.float64)).project("id, score").fetchall()
            )

            # positive= / negative= steering with hydrated list[float] vectors
            steered_list = (
                b["emb"].similar(positive=[vec1], negative=[vec2]).project("id, score").fetchall()
            )
            steered_np = (
                b["emb"]
                .similar(positive=[np.asarray(vec1, dtype=np.float64)], negative=[np.asarray(vec2, dtype=np.float64)])
                .project("id, score")
                .fetchall()
            )
            assert steered_list == steered_np
            assert steered_list[0][0] == 1
            assert steered_list[-1][0] == 2

            # similar_each() with sequence and mapping of hydrated list[float] vectors
            each_list = b["emb"].similar_each([vec1, vec2], limit=2).project("query_id, id, score").fetchall()
            each_np = (
                b["emb"]
                .similar_each([np.asarray(vec1, dtype=np.float64), np.asarray(vec2, dtype=np.float64)], limit=2)
                .project("query_id, id, score")
                .fetchall()
            )
            assert each_list == each_np

            each_map_list = b["emb"].similar_each({"q1": vec1}, limit=2).project("query_id, id, score").fetchall()
            each_map_np = (
                b["emb"]
                .similar_each({"q1": np.asarray(vec1, dtype=np.float64)}, limit=2)
                .project("query_id, id, score")
                .fetchall()
            )
            assert each_map_list == each_map_np

            # Direct list/tuple/int vectors never invoke the embedder
            assert calls == 0
    finally:
        unregister_embedder("d4_list_vec")


def test_similar_list_vector_validation_and_batch_guards(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": 1, "text": "Main Street bridge repair funding approved"},
                {"id": 2, "text": "Public library extends evening study hours"},
            ],
            key="id",
        )
        b.run(embed(field="text", dim=4), over="docs", into="emb")

        # Default hash embedder also works end-to-end with Relation.rows()[0]["vec"]
        vec = b["emb"].order("id").rows()[0]["vec"]
        assert isinstance(vec, list)
        assert (
            b["emb"].similar(vec).project("id, score").fetchall()
            == b["emb"].similar(np.asarray(vec, dtype=np.float64)).project("id, score").fetchall()
        )

        # Batch / non-vector lists still raise invalid_argument with positive=/similar_each guidance
        for bad_batch in (
            ["a", "b"],
            [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]],
            [],
            [True, False, True, False],
            [0.1, "bad"],
        ):
            with pytest.raises(LaceleafError) as exc_batch:
                b["emb"].similar(bad_batch)
            assert exc_batch.value.code == "invalid_argument"
            msg = str(exc_batch.value)
            assert "positive=" in msg and "similar_each" in msg

        # Non-finite values in numeric list/tuple raise invalid_argument mentioning finite
        for bad_num in ([0.1, float("nan"), 0.0, 0.0], (0.1, float("inf"), 0.0, 0.0)):
            with pytest.raises(LaceleafError) as exc_nf:
                b["emb"].similar(bad_num)
            assert exc_nf.value.code == "invalid_argument"
            assert "finite" in str(exc_nf.value).lower()

        # Wrong-dimension list[float] raises invalid_argument dimension mismatch
        with pytest.raises(LaceleafError) as exc_dim:
            b["emb"].similar([0.1, 0.2])
        assert exc_dim.value.code == "invalid_argument"
        assert "dimension" in str(exc_dim.value).lower()

        # Passing a single flat numeric vector to similar_each() fails cleanly as invalid item type
        with pytest.raises(LaceleafError) as exc_flat:
            b["emb"].similar_each([0.1, 0.2, 0.3, 0.4], limit=2)
        assert exc_flat.value.code == "invalid_argument"

