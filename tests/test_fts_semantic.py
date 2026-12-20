"""Targeted tests for ported `laceleaf.search.fts` and `laceleaf.search.semantic` over `SQLiteCatalog` + `Core`."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search import fts as fts_mod
from laceleaf.search import fts_index as fts_index_mod
from laceleaf.search import semantic


def _vec_table(
    rows: list[dict[str, Any]],
    *,
    vec_col: str = "vector",
    extra_cols: dict[str, pa.DataType] | None = None,
) -> pa.Table:
    """Build an Arrow table with an explicit float64 list vector column for `add_table`."""
    cols: dict[str, pa.Array[Any]] = {}
    keys = list(rows[0].keys()) if rows else ["id", "text", vec_col]
    for k in keys:
        vals = [r.get(k) for r in rows]
        if k == vec_col:
            cols[k] = pa.array(vals, type=pa.list_(pa.float64()))
        elif extra_cols and k in extra_cols:
            cols[k] = pa.array(vals, type=extra_cols[k])
        else:
            cols[k] = pa.array(vals)
    return pa.table(cols)


def test_fts_table_persistence_reopen_invalidation_and_snippets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Table-backed FTS persists on disk, reopens with zero rebuild, invalidates on edit/delete, and computes UTF-8 snippets."""
    bdir = tmp_path / "fts_basic"
    text_utf8 = "José García reviewed 上海市李明路 bridge damages of $214,600."
    tbl = pa.table({
        "id": ["d1", "d2", "d3"],
        "title": ["Water Filing", "Bridge Memo", "Routine Notice"],
        "text": [
            text_utf8,
            "Zero pressure was recorded on municipal bridge valve 4.",
            "Annual park maintenance schedule approved.",
        ],
    })

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", tbl, key="id")

        hits = b["docs"].search('"zero pressure"').project("id, score").fetchall()
        assert len(hits) == 1 and hits[0][0] == "d2" and float(hits[0][1]) > 0.0

        # Bucket.search(name, query) and multi-column search with fields= selector.
        assert [r[0] for r in b.search("docs", "bridge").project("id").fetchall()] == ["d1", "d2"] or set(
            r[0] for r in b.search("docs", "bridge").project("id").fetchall()
        ) == {"d1", "d2"}
        assert [
            r[0] for r in b["docs"].search("Filing", columns=["title", "text"], fields="title").project("id").fetchall()
        ] == ["d1"]

        # Snippets + exact 0-based UTF-8 character offsets.
        sn_rel = b["docs"].search("李明", snippets=True, snippet_chars=120)
        sn_row = dict(zip(sn_rel.columns, sn_rel.fetchall()[0], strict=True))
        st, sn = sn_row["snippet_start"], sn_row["snippet"]
        assert text_utf8[st : st + len(sn)] == sn
        assert [text_utf8[s["start"] : s["end"]] for s in sn_row["match_spans"]] == ["李明"]

        idx_root = bdir / "indexes" / "fts"
        dirs = [p for p in idx_root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        assert len(dirs) >= 1 and all((d / "_ready").is_file() for d in dirs)

    # Reopen with on-disk builder disabled -> must reuse persisted index with zero rebuild.
    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("persisted Tantivy index must be reused on reopen")

    monkeypatch.setattr(fts_index_mod, "_build_tantivy_on_disk", _forbid)
    with laceleaf.open(bdir) as b2:
        assert [r[0] for r in b2["docs"].search('"zero pressure"').project("id").fetchall()] == ["d2"]

    monkeypatch.undo()
    # Mutate + delete -> invalidates fingerprint immediately and prunes old directory.
    with laceleaf.open(bdir) as b3:
        b3.add_table("docs", pa.table({"id": ["d2"], "title": ["Updated"], "text": ["steel girder bolt"]}), key="id")
        assert b3["docs"].search('"zero pressure"').fetchall() == []
        assert [r[0] for r in b3["docs"].search("girder").project("id").fetchall()] == ["d2"]
        b3.delete_rows("docs", ["d2"])
        assert b3["docs"].search("girder").fetchall() == []


def test_fts_multi_relation_and_prune_relation_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-relation search ranks jointly, reopens without rebuild, and prune_relation_indexes cleans single + multi dirs."""
    bdir = tmp_path / "fts_multi"
    long_filler = " ".join(f"background item {i}" for i in range(40))
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("reports", pa.table({"id": ["r1"], "text": [f"Hydrant notice. {long_filler}"]}), key="id")
        b.add_table("alerts", pa.table({"id": ["a1"], "text": ["Emergency hydrant failure."]}), key="id")

        # Warm single-relation and multi-relation persisted indexes.
        assert len(b["reports"].search("hydrant").fetchall()) == 1
        multi = b.search(["reports", "alerts"], "hydrant")
        assert list(multi.columns) == ["found_in", "unit_ref", "file", "page", "t0", "t1", "text", "cite", "score"]
        rows = multi.fetchall()
        assert [r[0] for r in rows] == ["alerts", "reports"]
        assert float(rows[0][8]) > float(rows[1][8])

        # Also accepts Relation handles directly.
        by_rel = b.search([b["reports"], b["alerts"]], "hydrant").fetchall()
        assert [r[0] for r in by_rel] == ["alerts", "reports"]

        # Mixed persisted + saved view uses ephemeral path cleanly.
        b.save_view("alerts_view", "SELECT unit_ref, text FROM alerts")
        mixed = b.search(["reports", "alerts_view"], "hydrant").fetchall()
        assert {r[0] for r in mixed} == {"reports", "alerts_view"}

        idx_root = bdir / "indexes" / "fts"
        multi_dirs = [p for p in idx_root.iterdir() if p.is_dir() and p.name.startswith("multi-")]
        assert len(multi_dirs) == 1 and (multi_dirs[0] / "_owners").is_file()

    # Reopen -> reuses multi-relation persisted index with zero rebuild.
    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("multi-relation index must be reused on reopen")

    monkeypatch.setattr(fts_index_mod, "_build_tantivy_on_disk", _forbid)
    monkeypatch.setattr(fts_index_mod, "_build_tantivy_in_memory", _forbid)
    with laceleaf.open(bdir) as b2:
        assert [r[0] for r in b2.search(["alerts", "reports"], "hydrant").fetchall()] == ["alerts", "reports"]

    monkeypatch.undo()
    with laceleaf.open(bdir) as b3:
        # b.drop() invokes fts.prune_relation_indexes(self, name) -> removes multi-* and alerts' dirs.
        b3.drop_view("alerts_view")
        b3.drop("alerts")
        idx_root = bdir / "indexes" / "fts"
        assert [p for p in idx_root.iterdir() if p.is_dir() and p.name.startswith("multi-")] == []
        # Calling prune_relation_indexes directly with Core also cleans reports' single-relation dir + cache.
        fts_mod.prune_relation_indexes(b3.core, "reports")
        assert [p for p in idx_root.iterdir() if p.is_dir() and not p.name.startswith(".")] == []


def test_fts_project_qualified_relations_and_views(tmp_path: Path) -> None:
    """Project-qualified tables and views work for single search, multi search, and drop pruning."""
    bdir = tmp_path / "fts_projects"
    with laceleaf.open(bdir, create=True) as b:
        b.project("alice")
        b.project("bob")
        b.add_table(
            "alice.docs",
            pa.table({"id": ["a1", "a2"], "text": ["municipal bridge inspection", "zoning hearing"]}),
            key="id",
        )
        b.add_table(
            "bob.docs",
            pa.table({"id": ["b1"], "text": ["bridge girder emergency"]}),
            key="id",
        )
        b.save_view("alice.bridge_view", "SELECT unit_ref, id, text FROM docs")

        # Single project-qualified table search via Relation.search and Bucket.search.
        assert [r[0] for r in b["alice.docs"].search("bridge").project("id").fetchall()] == ["a1"]
        assert [r[0] for r in b.search("alice.docs", "zoning").project("id").fetchall()] == ["a2"]

        # Multi-relation search across two projects.
        cross = b.search(["alice.docs", "bob.docs"], "bridge").fetchall()
        assert {r[0] for r in cross} == {"alice.docs", "bob.docs"}

        # Project-qualified saved view (ephemeral path).
        assert [r[0] for r in b["alice.bridge_view"].search("bridge").project("id").fetchall()] == ["a1"]

        # Pruning a project-qualified table cleans its persisted index cleanly.
        b.drop("bob.docs")
        idx_root = bdir / "indexes" / "fts"
        assert [p for p in idx_root.iterdir() if p.is_dir() and p.name.startswith("multi-")] == []


def test_fts_lazy_join_filter_and_live_semantics(tmp_path: Path) -> None:
    """Lazy search composes with same-handle join, b.sql tables=, parameterized filter, order, limit, and live writes."""
    bdir = tmp_path / "fts_lazy"
    tbl = pa.table({
        "id": list(range(20)),
        "county": ["Other"] * 10 + ["Adams"] * 10,
        "text": [
            f"bridge {'bridge ' * (2 if i < 5 else 0)}" + " ".join(f"w{j}" for j in range(i + 1))
            for i in range(20)
        ],
    })
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", tbl, key="id")
        docs = b["docs"]

        # Lazy filter + parameterized filter + limit composition.
        adams = docs.search("bridge").filter("county = ?", params=["Adams"]).limit(4).project("id, county").fetchall()
        assert len(adams) == 4 and all(c == "Adams" for _, c in adams)

        # Same-handle join in BOTH directions plus b.sql(..., tables=...).
        h = docs.search("bridge").limit(3)
        expected_ids = [r[0] for r in h.project("id").fetchall()]
        assert len(expected_ids) == 3
        assert sorted(r[0] for r in docs.join(h, "id").project("id").fetchall()) == sorted(expected_ids)
        assert sorted(r[0] for r in h.join(docs, "id").project("id").fetchall()) == sorted(expected_ids)
        sql_ids = [r[0] for r in b.sql("SELECT id FROM hits ORDER BY score DESC", tables={"hits": h}).fetchall()]
        assert sql_ids == expected_ids

        # Held lazy search relation stays pinned to its bound revision across later writes and drop+gc,
        # while a fresh b.search(...) sees the new write.
        held = b.search("docs", "titanium")
        held_bridge = b["docs"].search("bridge").limit(2)
        held_unwarmed = b.search("docs", "bridge", stemmer="none").limit(2)
        assert held.fetchall() == []
        b.add_table("docs", pa.table({"id": [99], "county": ["Adams"], "text": ["titanium bridge"]}), key="id")
        assert held.fetchall() == []
        assert [r[0] for r in b.search("docs", "titanium").project("id").fetchall()] == [99]

        # Held multi-target search stays pinned after a later write, while fresh multi-target search sees it.
        b.add_table("notes", pa.table({"id": [1], "text": ["concrete span"]}), key="id")
        held_multi = b.search(["docs", "notes"], "cobalt")
        assert held_multi.fetchall() == []
        b.add_table("notes", pa.table({"id": [2], "text": ["cobalt alloy girder"]}), key="id")
        assert held_multi.fetchall() == []
        fresh_multi = b.search(["docs", "notes"], "cobalt").fetchall()
        assert len(fresh_multi) == 1 and fresh_multi[0][0] == "notes"

        # Held searches (including an unwarmed lazy search) survive drop + gc of their source table.
        b.drop("docs")
        b.gc()
        assert held.fetchall() == []
        assert len(held_bridge.project("id").fetchall()) == 2
        assert len(held_unwarmed.project("id").fetchall()) == 2


def test_fts_and_semantic_snapshot_and_readonly_dir(tmp_path: Path) -> None:
    """Snapshot handles build Tantivy in memory without touching <root>/indexes/fts and support dense + hybrid similar()."""
    bdir = tmp_path / "fts_snap"
    tbl1 = _vec_table([
        {"id": 1, "text": "stone bridge inspection", "vector": [1.0, 0.0, 0.0]},
        {"id": 2, "text": "public library hours", "vector": [0.0, 1.0, 0.0]},
    ])
    tbl2 = _vec_table([
        {"id": 3, "text": "steel bridge collapse", "vector": [0.9, 0.1, 0.0]},
    ])

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", tbl1, key="id")
        b.snapshot("s1")
        b.add_table("docs", tbl2, key="id")

    idx_root = bdir / "indexes" / "fts"
    assert not idx_root.exists()

    # Open snapshot on a chmod 0500 read-only directory: FTS + dense similar + hybrid RRF all succeed without writing disk.
    os.chmod(bdir, 0o500)
    try:
        with laceleaf.open(bdir, snapshot="s1") as snap:
            assert [r[0] for r in snap["docs"].search("bridge").project("id").fetchall()] == [1]
            assert snap["docs"].search("collapse").fetchall() == []
            assert not idx_root.exists()

            qvec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            dense = snap["docs"].similar(qvec, limit=1).project("id, score").fetchall()
            assert dense[0][0] == 1 and dense[0][1] == pytest.approx(1.0)

            hyb = snap["docs"].similar(qvec, keywords="bridge", limit=1).project("id, score").fetchall()
            assert hyb[0][0] == 1 and hyb[0][1] > 0.0
            assert not idx_root.exists()
    finally:
        os.chmod(bdir, 0o700)

    # Live bucket sees all 3 rows and persists index on disk.
    with laceleaf.open(bdir) as b_live:
        assert sorted(r[0] for r in b_live["docs"].search("bridge").project("id").fetchall()) == [1, 3]
        assert idx_root.is_dir()


def test_semantic_similar_steering_hybrid_rrf_and_similar_each(tmp_path: Path) -> None:
    """Dense similar, steering, stored/explicit embedders, hybrid RRF, dim cache invalidation, project scope, and similar_each."""
    bdir = tmp_path / "sem_v2"
    cfg = semantic.config("hash", None, 16, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)

    texts = [
        "municipal bridge repair funding approved",
        "bridge girder inspection checklist",
        "public library summer reading schedule",
        "zero norm document",
    ]
    vecs = semantic.encode(cfg, texts[:3]) + [[0.0] * 16]
    tbl = _vec_table([
        {"id": i + 1, "text": texts[i], "vector": vecs[i], "embedder": cfg_json, "embedding_model": cfg_tag}
        for i in range(len(texts))
    ])

    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", tbl, key="id")

        # 1. Dense similar() using stored embedder config; zero-norm row gets NULL score and sorts last.
        res = b["docs"].similar("bridge repair").project("id, score").fetchall()
        assert len(res) == 4
        assert res[0][0] == 1 and res[0][1] > 0.0
        assert res[-1][0] == 4 and res[-1][1] is None

        # 2. Direct ndarray query + positive/negative steering.
        q_pos = np.asarray(vecs[0], dtype=np.float64)
        q_neg = np.asarray(vecs[2], dtype=np.float64)
        steered = b["docs"].similar(positive=[q_pos], negative=[q_neg], limit=2).project("id").fetchall()
        assert steered[0][0] == 1

        # 3. Hybrid RRF (keywords=True and explicit keywords=) + persisted vs ephemeral parity.
        hyb_true = b["docs"].similar("bridge repair", keywords=True, limit=3).project("id, score").fetchall()
        hyb_exp = b["docs"].similar("bridge repair", keywords="bridge repair", limit=3).project("id, score").fetchall()
        assert hyb_true == hyb_exp
        assert hyb_true[0][0] == 1

        hyb_eph = (
            b["docs"]
            .order("unit_ref ASC")
            .filter("id >= 1")
            .similar("bridge repair", keywords=True, limit=3)
            .project("id, score")
            .fetchall()
        )
        assert [r[0] for r in hyb_eph] == [r[0] for r in hyb_true]
        for (_, s1), (_, s2) in zip(hyb_true, hyb_eph, strict=True):
            assert s1 == pytest.approx(s2, abs=1e-12)

        # 4. Project-qualified similar + hybrid RRF.
        b.project("desk")
        b.add_table("desk.docs", tbl, key="id")
        proj_hyb = b["desk.docs"].similar("bridge repair", keywords=True, limit=2).project("id, score").fetchall()
        assert proj_hyb[0][0] == 1 and proj_hyb[0][1] > 0.0

        # 5. similar_each() with sequence, mapping, and Relation inputs.
        seq_rows = b["docs"].similar_each(["bridge repair", "library reading"], limit=1).project("query_id, id").fetchall()
        assert seq_rows == [(0, 1), (1, 3)]

        map_rows = (
            b["docs"]
            .similar_each({"infra": "bridge repair", "civic": "library reading"}, limit=1)
            .project("query_id, id")
            .fetchall()
        )
        assert map_rows == [("civic", 3), ("infra", 1)]

        ex_tbl = _vec_table([
            {"query_id": "q_bridge", "vector": vecs[0]},
            {"query_id": "q_lib", "vector": vecs[2]},
        ])
        b.add_table("queries", ex_tbl, key="query_id")
        rel_rows = b["docs"].similar_each(b["queries"], limit=1).project("query_id, id").fetchall()
        assert rel_rows == [("q_bridge", 1), ("q_lib", 3)]

        # 6. Held Relation and held similar() stay pinned across later writes, while fresh similar() sees the new write.
        held_docs = b["docs"]
        held_sim = b["docs"].similar(q_pos)
        held_hyb = b["docs"].similar("bridge repair", keywords=True)
        assert [r[0] for r in held_sim.project("id").fetchall()] == [1, 2, 3, 4]
        new_vec = semantic.encode(cfg, ["titanium viaduct inspection"])[0]
        b.add_table(
            "docs",
            _vec_table([{"id": 50, "text": "titanium viaduct inspection", "vector": new_vec, "embedder": cfg_json, "embedding_model": cfg_tag}]),
            key="id",
        )
        assert [r[0] for r in held_sim.project("id").fetchall()] == [1, 2, 3, 4]
        assert {r[0] for r in held_hyb.project("id").fetchall()} == {1, 2, 3, 4}
        assert [r[0] for r in held_docs.similar(q_pos).project("id").fetchall()] == [1, 2, 3, 4]
        assert {r[0] for r in held_docs.similar("bridge repair", keywords=True).project("id").fetchall()} == {1, 2, 3, 4}
        assert 50 in {r[0] for r in b["docs"].similar(q_pos).project("id").fetchall()}

        # Dim-stats cache invalidates immediately on a fresh handle when a bad-dim row is added, while held_docs stays pinned.
        b.add_table(
            "docs",
            _vec_table([{"id": 99, "text": "bad", "vector": [1.0, 2.0], "embedder": cfg_json, "embedding_model": cfg_tag}]),
            key="id",
        )
        assert held_docs.similar(q_pos, limit=1).project("id").fetchone() == (1,)
        with pytest.raises(LaceleafError) as exc_bad:
            b["docs"].similar(q_pos, limit=1)
        assert exc_bad.value.code == "invalid_argument"


def test_embedder_ref_fingerprint_is_stable_and_reuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An embedder's identity in tool settings stays stable, so a rerun reuses saved vectors."""
    import pickle

    import laceleaf
    import laceleaf_tools
    from laceleaf.core import spec as tools

    # `code_fp` hashes compiled code, so its value differs between Python versions.
    for make, name, version in (
        (lambda: laceleaf_tools.embed(engine="hash", dim=8), "hash", "2"),
        (lambda: laceleaf_tools.embed(engine="litellm", model="text-embedding-3-small"), "litellm", "1"),
    ):
        first, again = make(), make()
        sig = tools.Tool(first.fn, settings=first.settings).settings_sig
        assert sig == tools.Tool(again.fn, settings=again.settings).settings_sig
        (ref,) = [value for key, value in sig[1] if key == ["str", "'engine'"]]
        assert ref[0] == "laceleaf.search.embedders.EmbedderRef"
        code_fp = first.settings["engine"].code_fp
        assert code_fp
        assert ref[1][1] == [["str", f"'{name}'"], ["str", f"'{version}'"], ["str", repr(code_fp)]]
        assert pickle.loads(pickle.dumps(first.settings["engine"])) == first.settings["engine"]

    bucket_dir = tmp_path / "embed_fp_bucket"
    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_table("items", [{"id": 1, "text": "municipal paving contract"}], key="id")
        s1 = b.run(laceleaf_tools.embed(engine="hash", dim=8), over="items", into="vecs", strict=True).summary
        assert (s1.processed, s1.reused) == (1, 0)

    calls: list[int] = []
    orig_encode = semantic.encode

    def spy_encode(cfg: Any, items: Any, **kwargs: Any) -> Any:
        calls.append(len(items))
        return orig_encode(cfg, items, **kwargs)

    monkeypatch.setattr(semantic, "encode", spy_encode)
    with laceleaf.open(bucket_dir) as b:
        p_same = b.plan(laceleaf_tools.embed(engine="hash", dim=8), over="items", into="vecs")
        assert (p_same.to_run, p_same.reused) == (0, 1)
        s_same = b.run(laceleaf_tools.embed(engine="hash", dim=8), over="items", into="vecs", strict=True).summary
        assert (s_same.processed, s_same.reused) == (0, 1)
        assert calls == []

        p_diff = b.plan(laceleaf_tools.embed(engine="hash", dim=16), over="items", into="vecs")
        assert (p_diff.to_run, p_diff.reused) == (1, 0)
        s_diff = b.run(laceleaf_tools.embed(engine="hash", dim=16), over="items", into="vecs", strict=True).summary
        assert (s_diff.processed, s_diff.reused) == (1, 0)
        assert calls == [1]
