"""Semantic/hybrid search, embedders, zipcsv, the newsroom examples, and rerun acceptance."""
from __future__ import annotations

import importlib
import json
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search import semantic
from laceleaf_tools import (
    Embedder,
    ZipRow,
    embed,
    register_embedder,
    unregister_embedder,
    unzip_csv,
)


def test_embed_semantic_and_hybrid_search_unicode_fingerprints_and_custom_embedders(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b, laceleaf.open(tmp_path / "other", create=True) as other:
        b.add_table(
            "docs",
            [
                {"id": 1, "text": "Café zoning hearing on Main Street bridge repair"},
                {"id": 2, "text": "東京の橋梁補修契約について"},
                {"id": 3, "text": "Public library extends evening hours"},
            ],
            key="id",
        )
        other.add_table("docs", [{"id": 1, "text": "other bucket"}], key="id")

        emb = Embedder("hash", dims=64)
        assert emb.tag == semantic.tag(semantic.config("hash", None, 64, None))
        assert len(emb("bridge repair")) == 64

        b.run(emb.tool(), over="docs", into="vecs")
        other.run(emb.tool(), over="docs", into="vecs")

        # NFKC / accented Latin + CJK queries work offline
        top_en = b["vecs"].similar("cafe bridge repair", limit=1).project("text, score, cite").fetchone()
        assert top_en is not None and "bridge repair" in top_en[0] and top_en[1] > 0.0
        assert b.read(top_en[2]).found_in == "docs"

        top_ja = b["vecs"].similar("橋梁", limit=1).project("text, score").fetchone()
        assert top_ja is not None and "橋梁" in top_ja[0] and top_ja[1] > 0.0

        top_hybrid = b["vecs"].similar("library evening hours", keywords=True, limit=1).project("text, score").fetchone()
        assert top_hybrid is not None and "library" in top_hybrid[0] and top_hybrid[1] > 0.0

        # Explicit matching embedder works; mismatched dim/embedder refuses
        assert b["vecs"].similar("library", limit=1, embedder=emb).fetchone() is not None
        with pytest.raises(LaceleafError) as exc_mismatch:
            b["vecs"].similar("library", embedder=Embedder("hash", dim=32))
        assert exc_mismatch.value.code == "invalid_argument"

        # Retired Bucket.semantic_search / hybrid_search spellings are removed
        assert not hasattr(b, "semantic_search")
        assert not hasattr(b, "hybrid_search")
        assert other["vecs"].similar("other", limit=1).fetchone() is not None

        # Empty selection returns typed empty result with score column
        empty_hits = b["vecs"].filter("1 = 0").similar("bridge", limit=5)
        assert "score" in empty_hits.columns and empty_hits.fetchall() == []

        # Custom embedder preserves colon-tagged model, dim, api_base and detects version drift
        def custom_v1(texts: Any, *, dim: int | None = None) -> list[list[float]]:
            d = int(dim or 4)
            return [[float(len(t) + i + 1) for i in range(d)] for t in texts]

        register_embedder("local_test", custom_v1, version="1")
        try:
            c1 = semantic.config("local_test", "nomic-embed-text:latest", 4, "http://127.0.0.1:11434/v1")
            c2 = semantic.config("local_test", "nomic-embed-text:latest", 8, "http://127.0.0.1:11434/v1")
            c3 = semantic.config("local_test", "nomic-embed-text:latest", 4, "http://127.0.0.1:8080/v1")
            assert len({semantic.tag(c1), semantic.tag(c2), semantic.tag(c3)}) == 3

            b.run(
                embed(engine="local_test", model="nomic-embed-text:latest", dim=4, api_base="http://127.0.0.1:11434/v1"),
                over="docs",
                into="custom_vecs",
            )
            # The stored settings embed the query; embedder= is only an optional override
            assert b["custom_vecs"].similar("bridge", limit=2).fetchall()
            same_custom = Embedder("local_test", model="nomic-embed-text:latest", dim=4, api_base="http://127.0.0.1:11434/v1")
            assert b["custom_vecs"].similar("bridge", limit=2, embedder=same_custom).fetchall()

            # Mixed embedders in one relation refused
            mixed = b.sql("SELECT * FROM vecs UNION ALL SELECT * FROM custom_vecs")
            with pytest.raises(LaceleafError) as exc_mixed:
                mixed.similar("bridge")
            assert exc_mixed.value.code == "invalid_argument"

            # Version bump triggers stale_embeddings
            register_embedder("local_test", custom_v1, version="2")
            with pytest.raises(LaceleafError) as exc_stale:
                b["custom_vecs"].similar("bridge")
            assert exc_stale.value.code == "stale_embeddings"
        finally:
            unregister_embedder("local_test")

        # Built-in embedders cannot be unregistered
        for builtin in ("hash", "litellm"):
            with pytest.raises(LaceleafError):
                unregister_embedder(builtin)


def test_semantic_and_hybrid_validation_score_collision_and_zero_norm_nan_ordering(tmp_path: Path) -> None:
    cfg = semantic.config("hash", None, 4, None)
    cfg_json = semantic.canonical_config_json(cfg)
    cfg_tag = semantic.tag(cfg)
    qvec = semantic.encode(cfg, ["bridge"])[0]
    neg_qvec = [-x for x in qvec]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        # Synthetic embedding table with a matching vector, opposite vector, zero-norm vector, and NaN vector
        b.add_table(
            "synth",
            [
                {"id": 1, "text": "bridge repair", "vec": qvec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 2, "text": "unrelated note", "vec": neg_qvec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 3, "text": "bridge zero", "vec": [0.0, 0.0, 0.0, 0.0], "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 4, "text": "nan row", "vec": [float("nan"), 0.0, 0.0, 0.0], "embedder": cfg_json, "embedding_model": cfg_tag},
            ],
            key="id",
        )

        # Parameter validation (limit <= 0, k <= 0, empty query)
        for bad_limit in (0, -1, True):
            with pytest.raises(LaceleafError) as exc:
                b["synth"].similar("bridge", limit=bad_limit)  # type: ignore[arg-type]
            assert exc.value.code == "invalid_argument"
        for bad_k in (0, -5, False):
            with pytest.raises(LaceleafError) as exc:
                b["synth"].similar("bridge", keywords=True, k=bad_k)  # type: ignore[arg-type]
            assert exc.value.code == "invalid_argument"
        with pytest.raises(LaceleafError):
            b["synth"].similar("   ")

        # Dense semantic search: finite scores strictly above zero-norm and NaN (which become NULL and sort last)
        dense_rows = b["synth"].similar("bridge", limit=4).project("id, score").fetchall()
        assert [r[0] for r in dense_rows[:2]] == [1, 2]
        assert dense_rows[0][1] == pytest.approx(1.0)
        assert dense_rows[1][1] == pytest.approx(-1.0)
        assert dense_rows[2][1] is None and dense_rows[3][1] is None

        # Hybrid RRF finite-before-invalid contract (Codex PR 4 repro):
        # Even when an invalid (zero-norm) vector has a strong lexical hit ("bridge") and MULTIPLE finite
        # vectors have NO lexical hit, every finite vector MUST still outrank every invalid vector!
        b.add_table(
            "hybrid_contract",
            [
                {"id": 0, "text": "alpha document", "vec": qvec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 1, "text": "beta document", "vec": neg_qvec, "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 2, "text": "bridge bridge bridge", "vec": [0.0, 0.0, 0.0, 0.0], "embedder": cfg_json, "embedding_model": cfg_tag},
                {"id": 3, "text": "gamma document", "vec": [float("nan"), 0.0, 0.0, 0.0], "embedder": cfg_json, "embedding_model": cfg_tag},
            ],
            key="id",
        )
        contract_rows = b["hybrid_contract"].similar("bridge", keywords=True, limit=4, k=60).project("id, score").fetchall()
        assert [r[0] for r in contract_rows] == [0, 1, 2, 3]
        assert contract_rows[2][1] > 0.0 and contract_rows[3][1] == 0.0

        # Hybrid RRF on synth: finite rows (1, 2) strictly before invalid rows (3, 4)
        hybrid_rows = b["synth"].similar("bridge", keywords=True, limit=4, k=60).project("id, score").fetchall()
        assert [r[0] for r in hybrid_rows] == [1, 2, 3, 4]
        assert hybrid_rows[-1] == (4, 0.0)

        # Case-insensitive score / SCORE collision guard
        b.add_table(
            "with_upper_score",
            [{"id": 1, "SCORE": 99.0, "text": "bridge", "vec": qvec, "embedder": cfg_json, "embedding_model": cfg_tag}],
            key="id",
        )
        with pytest.raises(LaceleafError) as exc_sc:
            b["with_upper_score"].similar("bridge")
        assert exc_sc.value.code == "invalid_argument"
        with pytest.raises(LaceleafError) as exc_sc_h:
            b["with_upper_score"].similar("bridge", keywords=True)
        assert exc_sc_h.value.code == "invalid_argument"
        ok = b["with_upper_score"].similar("bridge", score_column="sim").project("SCORE, sim").fetchone()
        assert ok is not None and ok[0] == 99.0 and ok[1] == pytest.approx(1.0)

        # @_refusing() wraps driver errors cleanly (e.g., mismatched vector dimensions inside DuckDB)
        b.add_table(
            "bad_dim",
            [{"id": 1, "text": "bad", "vec": [1.0, 2.0], "embedder": cfg_json, "embedding_model": cfg_tag}],
            key="id",
        )
        with pytest.raises(LaceleafError):
            b["bad_dim"].similar("bridge").fetchall()


def test_zipcsv_unpack_leading_zeros_empty_corrupt_and_replacement(tmp_path: Path) -> None:
    drop = tmp_path / "drop"
    drop.mkdir()

    def make_zip(path: Path, members: dict[str, bytes | str]) -> None:
        with zipfile.ZipFile(path, "w") as zf:
            for member, body in members.items():
                zf.writestr(member, body)

    make_zip(
        drop / "filings.zip",
        {
            "dir/": b"",
            "readme.txt": "ignore non-csv",
            "contracts.csv": "code,vendor\n0042,Acme LLC\n0099,Beacon Co\n",
            "old.csv": "id\n7\n",
        },
    )
    make_zip(drop / "empty.zip", {"notes.txt": "no csv here"})
    (drop / "broken.zip").write_bytes(b"PK\x03\x04truncated")
    make_zip(drop / "bad_csv.zip", {"broken.csv": b'a,b\n"unterminated\n'})
    # Duplicate CSV member names in one ZIP (Codex PR 4 repro) must fail closed with corrupt_file, not silently drop
    with zipfile.ZipFile(drop / "dup_member.zip", "w") as zf:
        zf.writestr("a.csv", "val\nfirst\n")
        zf.writestr("a.csv", "val\nsecond\n")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("files", drop, prefix="foia")
        b.define("rows", unzip_csv, over="files", where="mime = 'application/zip'")
        b.refresh("rows")

        got = {
            (file, member, row): json.loads(vals)
            for file, member, row, vals in b.sql("SELECT file, member, row, values FROM rows").fetchall()
        }
        assert got == {
            ("foia/filings.zip", "contracts.csv", 1): {"code": "0042", "vendor": "Acme LLC"},
            ("foia/filings.zip", "contracts.csv", 2): {"code": "0099", "vendor": "Beacon Co"},
            ("foia/filings.zip", "old.csv", 1): {"id": "7"},
        }
        # ZipRow citation round-trips through b.read()
        old_cite = b.sql("SELECT cite FROM rows WHERE member = 'old.csv'").fetchone()[0]
        cit = b.read(old_cite)
        assert cit.location == ZipRow(member="old.csv", row=1)
        assert cit.label == "old.csv"

        # Empty/no-CSV ZIP succeeded with 0 rows; broken ZIP, bad CSV, and duplicate member ZIP failed with corrupt_file
        err_map = {
            b.sql(f"SELECT file FROM files WHERE unit_ref = {u!r}").fetchone()[0]: code
            for u, code in b.errors().filter("layer = 'rows'").project("unit_ref, code").fetchall()
        }
        assert err_map == {
            "foia/broken.zip": "corrupt_file",
            "foia/bad_csv.zip": "corrupt_file",
            "foia/dup_member.zip": "corrupt_file",
        }
        assert b.sql("SELECT count(*) FROM rows WHERE file = 'foia/dup_member.zip'").fetchone() == (0,)

        # Replace filings.zip: edit contracts.csv, remove old.csv, add extra.csv
        make_zip(
            drop / "filings.zip",
            {
                "contracts.csv": "code,vendor\n0042,Acme Corp\n",
                "extra.csv": "k\n100\n",
            },
        )
        b.sync_folder("files", drop, prefix="foia")
        b.refresh("rows")
        after = {
            (member, row): json.loads(vals)
            for member, row, vals in b.sql(
                "SELECT member, row, values FROM rows WHERE file = 'foia/filings.zip'"
            ).fetchall()
        }
        assert after == {
            ("contracts.csv", 1): {"code": "0042", "vendor": "Acme Corp"},
            ("extra.csv", 1): {"k": "100"},
        }
        with pytest.raises(LaceleafError) as exc_gone:
            b.read(old_cite)
        assert exc_gone.value.code == "gone"


def _assert_s1_mixed_drop(r1: dict[str, Any]) -> None:
    assert r1["ingest_calls"] == 0
    assert r1["extensionless_png_image"] == ".png"
    assert r1["tail_hits_before_trim"] > 0 and r1["tail_hits_after_trim"] == 0
    assert r1["empty_zip"] == ((0,), [])
    assert r1["broken_zip_errors"] == [("failed", "corrupt_file")]


def _assert_s2_overlapping_beats(r2: dict[str, Any]) -> None:
    assert r2["plan_calls"] == 0
    assert r2["night1_calls"] == {"surya": 3, "gpt-4": 2, "gpt-5": 2}
    assert r2["sql_join"] == [("company on page 2", "owner on page 2")]
    assert r2["only_a"] == [("company on page 1",)]
    assert r2["project_c_switched"] is True and r2["existing_pinned"] == [True, True]
    assert r2["newsroom_ocr_calls"] == 6
    assert r2["newsroom_ocr_sources"] == ["A.pdf", "B.pdf"]
    assert r2["project_cite_sources"] == ["A.pdf"]
    assert r2["night2_calls"] == 0


def _assert_s3_overnight_refresh(r3: dict[str, Any]) -> None:
    assert r3["calls_after_ingest_and_plan"] == 0
    assert r3["untouched_target"] is None
    assert r3["night2_plan_calls"] == 0
    assert r3["old_court_cite"] == "gone"
    assert [f for f, _ in r3["after_emptying_county"]] == [
        "county/courts/docket.pdf",
        "county/courts/ruling.pdf",
    ]
    assert r3["final_calls"] == 0


def _assert_s4_frames_chunks_search(r4: dict[str, Any]) -> None:
    assert r4["semantic_top"][4] is True
    assert "橋梁" in r4["japanese_top"][0]
    assert r4["old_text_gone"] is True
    assert "Pothole" in r4["after_edit"][0]


_NEWSROOM_BAKEOFF_SCENARIOS: tuple[tuple[str, str, Callable[[dict[str, Any]], None]], ...] = (
    ("s1", "s1_mixed_drop", _assert_s1_mixed_drop),
    ("s2", "s2_overlapping_beats", _assert_s2_overlapping_beats),
    ("s3", "s3_overnight_refresh", _assert_s3_overnight_refresh),
    ("s4", "s4_frames_chunks_search", _assert_s4_frames_chunks_search),
)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("subdir", "module_name", "check"),
    _NEWSROOM_BAKEOFF_SCENARIOS,
    ids=[module_name for _, module_name, _ in _NEWSROOM_BAKEOFF_SCENARIOS],
)
def test_newsroom_bakeoff_examples_run_cleanly(
    tmp_path: Path,
    subdir: str,
    module_name: str,
    check: Callable[[dict[str, Any]], None],
) -> None:
    examples_dir = str(Path(__file__).resolve().parents[1] / "examples" / "newsroom_bakeoff")
    had_examples_dir = examples_dir in sys.path
    if not had_examples_dir:
        sys.path.insert(0, examples_dir)
    try:
        mod = importlib.import_module(module_name)
        result = mod.run(tmp_path / subdir)
        check(result)
    finally:
        if not had_examples_dir:
            while examples_dir in sys.path:
                sys.path.remove(examples_dir)


def test_embed_nullable_text_and_invalid_fields(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        rows = b.add_table("docs", [
            {"id": 1, "body": "alpha"},
            {"id": 2, "body": None},
            {"id": 3, "body": "  "},
        ], key="id")
        result = rows.run(embed(field="body", dim=8), into="vectors", strict=True)
        assert result.project("id, text").fetchall() == [(1, "alpha")]
        assert b.sql("SELECT state FROM vectors_status ORDER BY state").fetchall() == [
            ("done",), ("nothing_found",), ("nothing_found",),
        ]
        for field in ("typo", "id"):
            failed = rows.run(embed(field=field, dim=8), into=f"bad_{field}")
            assert failed.summary.failed == 3
