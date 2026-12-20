"""Acceptance and edge-case tests for DuckDB FTS search (`Relation.search` and `Bucket.search`)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pytest
from conftest import make_pdf, make_wav

import laceleaf
import laceleaf_tools


def test_fts_search_layer_composition_and_multi_segment_transcript(tmp_path: Path) -> None:
    """Ranked BM25 search over layers composes with .citations()/.filter() and isolates per-segment transcript hits."""
    wav = make_wav(tmp_path / "council.wav", 12.0)
    pdf = make_pdf(
        tmp_path / "petition.pdf",
        [
            "Riverton Water Alliance filed a routine scheduling notice.",
            "Petition alleges trade-secret damages of $214,600 in RV-CV-2026-00502.",
        ],
    )

    def stub_asr(_path: str) -> list[dict[str, object]]:
        return [
            {"t0": 0.0, "t1": 4.4, "text": "Mayor opened the Washington Avenue zoning discussion."},
            {"t0": 4.5, "t1": 9.8, "text": "Committee reviewed school budget allocations for Riverton."},
        ]

    laceleaf_tools.register_transcriber("fts_test_asr", stub_asr, version="1")
    try:
        bdir = tmp_path / "fts_bucket"
        with laceleaf.open(bdir, create=True) as b:
            b.add_files("media", [wav, pdf], root=tmp_path)
            b.pages("media").run(laceleaf_tools.ocr_pages, into="page_text")
            b["media"].run(laceleaf_tools.transcribe_audio(engine="fts_test_asr"), into="transcript")

            # Default column="text" works on layers, returns score DESC, and composes with .citations() and .filter().
            hits = b["page_text"].search("trade-secret")
            rows = hits.fetchall()
            assert len(rows) == 1
            col_names = list(hits.columns)
            assert col_names[-1] == "score"
            page_idx = col_names.index("page")
            score_idx = col_names.index("score")
            assert rows[0][page_idx] == 2
            assert float(rows[0][score_idx]) > 0.0
            cites = hits.citations()
            assert len(cites) == 1 and cites[0].found_in == "petition.pdf" and cites[0].page == 2

            # Bucket.search convenience mirrors Relation.search.
            hits_via_bucket = b.search("page_text", "secret")
            assert len(hits_via_bucket.fetchall()) == 1

            # Multi-segment transcript: searching "school budget" returns ONLY segment 1 and its exact TimeRange cite.
            t_hits = b["transcript"].search("school budget", conjunctive=True)
            t_rows = t_hits.fetchall()
            assert len(t_rows) == 1
            seg_idx = list(t_hits.columns).index("segment")
            assert t_rows[0][seg_idx] == 1
            t_cites = t_hits.citations()
            assert len(t_cites) == 1
            assert isinstance(t_cites[0].location, laceleaf.TimeRange)
            assert t_cites[0].t0 == pytest.approx(4.5) and t_cites[0].t1 == pytest.approx(9.8)

            # Searching "Washington" returns ONLY segment 0.
            w_hits = b["transcript"].search("Washington")
            w_rows = w_hits.fetchall()
            assert len(w_rows) == 1 and w_rows[0][seg_idx] == 0
    finally:
        laceleaf_tools.unregister_transcriber("fts_test_asr")


def test_fts_unicode_currency_stopwords_conjunctive_and_multi_column(tmp_path: Path) -> None:
    """Unicode names, accents, currency tokens, conjunctive mode, stopwords='none', and multi-column search."""
    bdir = tmp_path / "unicode_bucket"
    tbl = pa.table({
        "doc_id": ["d1", "d2", "d3", "d4", "d5", "d6", "d7"],
        "title": ["Contract", "Profile", "Registry", "Memo", None, "Band", "NullDoc"],
        "body": [
            "Northstar Water Alliance filed RV-CV-2026-00502 for $214,600 in trade-secret damages.",
            "José García and O'Connor met Müller at the café about police oversight.",
            "Beijing filing lists 李明 and Иван Петров with شركة النور and देवनागरी plus Αθήνα.",
            "Budget 2026 routine water utility billing memo.",
            "Whistleblower disclosure located only in body column.",
            "The Who concert permit application.",
            None,
        ],
    })
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", tbl, key="doc_id")

        # Multi-column search finds hits across both columns even when one column is NULL.
        assert [r[0] for r in b["docs"].search("whistleblower", columns=["title", "body"]).project("doc_id").fetchall()] == ["d5"]
        assert [r[0] for r in b["docs"].search("Contract", columns=["title", "body"], fields="title").project("doc_id").fetchall()] == ["d1"]
        assert b["docs"].search("whistleblower", columns=["title", "body"], fields="title").fetchall() == []

        # Unicode names, accents, apostrophes, currency, and hyphenated terms.
        assert [r[0] for r in b["docs"].search("214,600", column="body").project("doc_id").fetchall()] == ["d1"]
        assert [r[0] for r in b["docs"].search("$214,600", column="body").project("doc_id").fetchall()] == ["d1"]
        assert [r[0] for r in b["docs"].search("Jose Garcia", column="body").project("doc_id").fetchall()] == ["d2"]
        assert [r[0] for r in b["docs"].search("Muller cafe", column="body").project("doc_id").fetchall()] == ["d2"]
        assert [r[0] for r in b["docs"].search("O'Connor", column="body").project("doc_id").fetchall()] == ["d2"]
        assert [r[0] for r in b["docs"].search("李明", column="body").project("doc_id").fetchall()] == ["d3"]
        assert [r[0] for r in b["docs"].search("Иван", column="body").project("doc_id").fetchall()] == ["d3"]
        assert [r[0] for r in b["docs"].search("النور", column="body").project("doc_id").fetchall()] == ["d3"]
        assert [r[0] for r in b["docs"].search("देवनागरी", column="body").project("doc_id").fetchall()] == ["d3"]
        assert [r[0] for r in b["docs"].search("Αθήνα", column="body").project("doc_id").fetchall()] == ["d3"]

        # Disjunctive vs conjunctive on multi-word queries and hyphenated docket numbers.
        disj_water = [r[0] for r in b["docs"].search("Water Alliance", column="body", conjunctive=False).project("doc_id").fetchall()]
        conj_water = [r[0] for r in b["docs"].search("Water Alliance", column="body", conjunctive=True).project("doc_id").fetchall()]
        assert "d1" in disj_water and "d4" in disj_water
        assert conj_water == ["d1"]
        assert [r[0] for r in b["docs"].search("RV-CV-2026-00502", column="body").project("doc_id").fetchall()] == ["d1"]

        # Stopword-only query returns empty under default English stopwords, and matches under stopwords="none".
        assert b["docs"].search("at the", column="body").fetchall() == []
        assert [
            r[0]
            for r in b["docs"].search("at the", column="body", stopwords="none", conjunctive=True).project("doc_id").fetchall()
        ] == ["d2"]

        # Empty, punctuation, SQL-injection-like queries, and limit=0 return empty cleanly.
        for q in ("", "   ", "---", "'; DROP TABLE main.docs; --"):
            empty_rel = b["docs"].search(q, column="body")
            assert empty_rel.fetchall() == []
            assert "score" in empty_rel.columns
        assert b["docs"].search("Water", column="body", limit=0).fetchall() == []
        assert len(b["docs"].search("Water", column="body", limit=1).fetchall()) == 1


def test_fts_writer_invalidation_between_build_and_read_retries_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex #3650: a writer mutating the source right after _ensure_tantivy_index returns leaves the in-flight
    search on the revision it bound, and the next search sees the write."""
    import laceleaf.search.fts_index as fts_index_mod

    bdir = tmp_path / "race_bucket"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("notes", pa.table({"id": ["n1"], "text": ["before race signal"]}), key="id")
        orig_ensure = fts_index_mod._ensure_tantivy_index
        triggered = False

        def _ensure_then_mutate(*args, **kwargs):
            nonlocal triggered
            handle = orig_ensure(*args, **kwargs)
            if not triggered:
                triggered = True
                b.add_table("notes", pa.table({"id": ["n1"], "text": ["after race signal"]}), key="id")
            return handle

        monkeypatch.setattr(fts_index_mod, "_ensure_tantivy_index", _ensure_then_mutate)
        rows = b["notes"].search("signal").project("id, text").fetchall()
        assert triggered
        assert rows == [("n1", "before race signal")]
        assert b["notes"].search("signal").project("id, text").fetchall() == [("n1", "after race signal")]


def test_fts_thread_safety_and_validation_errors(tmp_path: Path) -> None:
    """Concurrent threads building/querying FTS succeed cleanly; invalid arguments raise LaceleafError."""
    bdir = tmp_path / "concurrent_fts"
    rows = 100
    tbl = pa.table({
        "id": [f"r{i}" for i in range(rows)],
        "num": list(range(rows)),
        "text": [f"Record {i} municipal contract {'subpoena' if i % 10 == 0 else 'routine'}" for i in range(rows)],
    })
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("records", tbl, key="id")

        with pytest.raises(laceleaf.LaceleafError) as exc_both:
            b["records"].search("subpoena", column="text", columns=["text"])
        assert exc_both.value.code == "invalid_argument"

        with pytest.raises(laceleaf.LaceleafError) as exc_non_str:
            b["records"].search("subpoena", column="num")
        assert exc_non_str.value.code == "invalid_argument"

        with pytest.raises(laceleaf.LaceleafError) as exc_missing:
            b["records"].search("subpoena", column="nope")
        assert exc_missing.value.code == "invalid_argument"

        with pytest.raises(laceleaf.LaceleafError) as exc_stemmer:
            b["records"].search("subpoena", stemmer="bogus_stemmer")
        assert exc_stemmer.value.code == "invalid_argument"

        with pytest.raises(laceleaf.LaceleafError) as exc_limit:
            b["records"].search("subpoena", limit=-1)
        assert exc_limit.value.code == "invalid_argument"

        # Codex #3645: existing numeric `score` column must raise collision error by default and be preserved via score_column=.
        scored_tbl = pa.table({
            "id": ["s1", "s2"],
            "score": [720, 610],
            "text": ["approved municipal bond", "denied application"],
        })
        b.add_table("scored", scored_tbl, key="id")
        with pytest.raises(laceleaf.LaceleafError) as exc_collide:
            b["scored"].search("municipal")
        assert exc_collide.value.code == "invalid_argument"
        preserved = b["scored"].search("municipal", score_column="fts_score")
        p_cols = list(preserved.columns)
        p_rows = preserved.fetchall()
        assert "score" in p_cols and "fts_score" in p_cols
        assert len(p_rows) == 1
        assert p_rows[0][p_cols.index("score")] == 720
        assert float(p_rows[0][p_cols.index("fts_score")]) > 0.0

        # Codex #3645: ad-hoc join with duplicate unit_ref must NOT multiply results on hit join.
        tags_tbl = pa.table({"rec_id": ["r0", "r0"], "tag": ["urgent", "followup"]})
        b.add_table("tags", tags_tbl, key="tag")
        joined = b.sql(
            "SELECT r.unit_ref, r.id, r.text, t.tag FROM records r JOIN tags t ON r.id = t.rec_id"
        )
        assert len(joined.fetchall()) == 2
        joined_hits = joined.search("subpoena").fetchall()
        assert len(joined_hits) == 2

    # Reopen cold and hit .search() from 8 concurrent threads simultaneously.
    with laceleaf.open(bdir) as b2:
        def _worker(idx: int) -> int:
            q = "subpoena" if idx % 2 == 0 else "routine"
            return len(b2["records"].search(q).fetchall())

        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = list(pool.map(_worker, range(32)))
        assert counts == [10 if i % 2 == 0 else 90 for i in range(32)]


def test_multi_word_search_requires_every_word_by_default(tmp_path: Path) -> None:
    """Bare words are all required; OR, quoted phrases, -exclusion, column selectors and unspaced runs keep working."""
    tbl = pa.table({
        "id": ["d1", "d2", "d3", "d4", "d5", "d6"],
        "title": ["Water", "Budget", "Main street", "Notice", "Sewer", "寒い冬の朝"],
        "body": [
            "The water main replacement starts Monday.",
            "Replacement of the main water line is delayed.",
            "Water rates rise again.",
            "Main street closure notice.",
            "Sewer replacement only.",
            "今年は寒い冬になった。",
        ],
    })
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", tbl, key="id")
        docs = b["docs"]

        def ids(query: str, **kw: object) -> list[str]:
            return sorted(r["id"] for r in docs.search(query, **kw).rows())

        assert ids("water main replacement", column="body") == ["d1", "d2"]
        assert ids("water main replacement", column="body", conjunctive=False) == ["d1", "d2", "d3", "d4", "d5"]
        assert ids("water OR sewer", column="body") == ["d1", "d2", "d3", "d5"]
        assert ids('"water main"', column="body") == ["d1"]
        assert ids("-sewer replacement", column="body") == ["d1", "d2"]
        assert ids("title:water replacement", columns=["title", "body"]) == ["d1"]
        assert ids("寒い冬", column="body") == ["d6"]
        assert ids("寒い冬 朝", columns=["title", "body"]) == ["d6"]
        assert sorted(r["id"] for r in b.search("docs", "water main replacement", column="body").rows()) == ["d1", "d2"]
