"""Acceptance, persistence, invalidation, and edge-case tests for persistent Tantivy FTS."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pytest
from conftest import make_pdf, make_wav

import laceleaf
import laceleaf_tools


def test_tantivy_persists_on_disk_and_reopens_without_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First search writes index under <bucket>/indexes/fts/; reopen loads it from disk with zero rebuild."""
    import laceleaf.search.fts_index as fts_index_mod

    bdir = tmp_path / "persist_bucket"
    tbl = pa.table({
        "id": ["d1", "d2", "d3"],
        "text": [
            "Northstar Water Alliance filed RV-CV-2026-00502 for $214,600 in trade-secret damages.",
            "José García and O'Connor met Müller at the café. Zero pressure on valve 4.",
            "Pressure zero reading was ignored. Item 214 covers 600 requests.",
        ],
    })
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("docs", tbl, key="id")
        # Default backend is persistent Tantivy.
        phrase_hits = b["docs"].search('"zero pressure"').project("id").fetchall()
        assert phrase_hits == [("d2",)]
        amount_hits = b["docs"].search('"214,600"').project("id").fetchall()
        assert amount_hits == [("d1",)]

        idx_root = bdir / "indexes" / "fts"
        idx_dirs = [p for p in idx_root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        assert len(idx_dirs) == 1
        assert (idx_dirs[0] / "_ready").is_file()

    # Reopen in a fresh Bucket handle with Tantivy index builder disabled -> MUST load from disk!
    def _forbid_build(*args, **kwargs):
        raise AssertionError("Tantivy index must be reused from disk on reopen without rebuilding")

    monkeypatch.setattr(fts_index_mod, "_build_tantivy_on_disk", _forbid_build)
    with laceleaf.open(bdir) as b2:
        assert b2["docs"].search('"zero pressure"').project("id").fetchall() == [("d2",)]
        assert b2["docs"].search("trade-secret").project("id").fetchall() == [("d1",)]
        assert b2["docs"].search("Jose Garcia").project("id").fetchall() == [("d2",)]


def test_tantivy_invalidation_pruning_cross_process_and_corrupt_recovery(tmp_path: Path) -> None:
    """Edits, deletes, cross-process writes, and corrupt index files all stay fresh and clean."""
    bdir = tmp_path / "invalid_bucket"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("notes", pa.table({"id": ["n1", "n2"], "text": ["copper pipe leak", "lead valve"]}), key="id")
        assert [r[0] for r in b["notes"].search("copper").project("id").fetchall()] == ["n1"]

        idx_root = bdir / "indexes" / "fts"
        first_dirs = [p.name for p in idx_root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        assert len(first_dirs) == 1

        # Edit row -> rebuilds new snapshot dir and prunes old snapshot dir.
        b.add_table("notes", pa.table({"id": ["n1"], "text": ["steel girder inspection"]}), key="id")
        assert b["notes"].search("copper").fetchall() == []
        assert [r[0] for r in b["notes"].search("steel").project("id").fetchall()] == ["n1"]
        second_dirs = [p.name for p in idx_root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        assert len(second_dirs) == 1 and second_dirs != first_dirs

        # Delete row -> disappears immediately.
        b.delete_rows("notes", ["n1"])
        assert b["notes"].search("steel").fetchall() == []
        assert [r[0] for r in b["notes"].search("lead").project("id").fetchall()] == ["n2"]

        # Cross-process write while `b` stays open -> `b` picks up the new manifest and invalidates its index.
        writer_script = (
            f"import pyarrow as pa, laceleaf; "
            f"b = laceleaf.open({str(bdir)!r}); "
            f"b.add_table('notes', pa.table({{'id': ['n2'], 'text': ['titanium flange']}}), key='id'); "
            f"b.close()"
        )
        proc = subprocess.run([sys.executable, "-c", writer_script], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr

        assert b["notes"].search("lead").fetchall() == []
        assert [r[0] for r in b["notes"].search("titanium").project("id").fetchall()] == ["n2"]

    # Corrupt on-disk meta.json -> reopen recovers cleanly by rebuilding.
    cur_dir = next(p for p in (bdir / "indexes" / "fts").iterdir() if p.is_dir() and not p.name.startswith("."))
    (cur_dir / "meta.json").write_text("{corrupt", encoding="utf-8")
    with laceleaf.open(bdir) as b2:
        assert [r[0] for r in b2["notes"].search("titanium").project("id").fetchall()] == ["n2"]

    # Missing meta.json with directory + _ready marker left behind -> reopen repairs and rebuilds cleanly.
    cur_dir2 = next(p for p in (bdir / "indexes" / "fts").iterdir() if p.is_dir() and not p.name.startswith("."))
    (cur_dir2 / "meta.json").unlink()
    assert (cur_dir2 / "_ready").is_file()
    with laceleaf.open(bdir) as b3:
        assert [r[0] for r in b3["notes"].search("titanium").project("id").fetchall()] == ["n2"]


def test_cross_layer_persisted_search_shared_ranking_reopen_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """b.search([layer1, layer2], q) shares one persisted Tantivy corpus, ranks jointly, reopens without rebuild, and invalidates."""
    import laceleaf.search.fts_index as fts_index_mod

    wav = make_wav(tmp_path / "hearing.wav", 10.0)
    # Long PDF page mentioning "hydrant" once vs concise audio segment mentioning "hydrant" once.
    long_filler = " ".join(f"background procedural record item {i}" for i in range(45))
    pdf = make_pdf(
        tmp_path / "report.pdf",
        [f"Municipal hydrant inspection notice. {long_filler}."],
    )

    def stub_asr(_path: str) -> list[dict[str, object]]:
        return [
            {"t0": 0.0, "t1": 3.0, "text": "Emergency hydrant failure."},
            {"t0": 3.1, "t1": 7.0, "text": "Routine budget vote approved."},
        ]

    laceleaf_tools.register_transcriber("tv_cross_asr", stub_asr, version="1")
    try:
        bdir = tmp_path / "cross_bucket"
        with laceleaf.open(bdir, create=True) as b:
            b.add_files("media", [wav, pdf], root=tmp_path)
            b.pages("media").run(laceleaf_tools.ocr_pages, into="pdf_pages", strict=True)
            b["media"].run(laceleaf_tools.transcribe_audio(engine="tv_cross_asr"), into="audio_segments", strict=True)

            hits = b.search(["pdf_pages", "audio_segments"], "hydrant")
            assert list(hits.columns) == ["found_in", "unit_ref", "file", "page", "t0", "t1", "text", "cite", "score"]
            rows = hits.fetchall()
            assert len(rows) == 2
            # Under shared BM25 corpus statistics, the short audio segment outranks the long PDF page.
            assert rows[0][0] == "audio_segments"
            assert rows[0][3] is None and rows[0][4] == pytest.approx(0.0) and rows[0][5] == pytest.approx(3.0)
            assert rows[1][0] == "pdf_pages"
            assert rows[1][3] == 1 and rows[1][4] is None and rows[1][5] is None
            assert float(rows[0][8]) > float(rows[1][8])

            # Single-element list keeps the exact same uniform cross-layer schema.
            pdf_only = b.search(["pdf_pages"], "hydrant")
            assert list(pdf_only.columns) == ["found_in", "unit_ref", "file", "page", "t0", "t1", "text", "cite", "score"]
            assert [r[0] for r in pdf_only.fetchall()] == ["pdf_pages"]

            # Citations resolve cleanly across both PDF TextSpan and audio TimeRange hits.
            cites = hits.citations()
            assert len(cites) == 2
            assert any(isinstance(c.location, laceleaf.TimeRange) and c.t0 == pytest.approx(0.0) for c in cites)
            assert any(c.found_in == "report.pdf" and c.page == 1 for c in cites)

            idx_root = bdir / "indexes" / "fts"
            multi_dirs = [p for p in idx_root.iterdir() if p.is_dir() and p.name.startswith("multi-")]
            assert len(multi_dirs) == 1
            assert (multi_dirs[0] / "_ready").is_file()
            assert (multi_dirs[0] / "_owners").is_file()

        # Reopen fresh with BOTH Tantivy builders disabled -> MUST load persisted multi-layer index from disk.
        def _forbid(*args, **kwargs):
            raise AssertionError("persisted cross-layer Tantivy index must be reused on reopen without rebuilding")

        monkeypatch.setattr(fts_index_mod, "_build_tantivy_on_disk", _forbid)
        monkeypatch.setattr(fts_index_mod, "_build_tantivy_in_memory", _forbid)
        with laceleaf.open(bdir) as b2:
            reopen_rows = b2.search(["audio_segments", "pdf_pages"], "hydrant").fetchall()
            assert [r[0] for r in reopen_rows] == ["audio_segments", "pdf_pages"]

        # Restore builders, update one layer/table -> invalidates & prunes stale multi-* directory.
        monkeypatch.undo()
        with laceleaf.open(bdir) as b3:
            b3.add_table("notes", pa.table({"id": ["n1"], "text": ["hydrant pressure check"]}), key="id")
            combined = b3.search(["pdf_pages", "notes"], "hydrant").fetchall()
            assert {r[0] for r in combined} == {"pdf_pages", "notes"}
            before_dirs = {p.name for p in (bdir / "indexes" / "fts").iterdir() if p.is_dir() and p.name.startswith("multi-")}

            b3.add_table("notes", pa.table({"id": ["n1"], "text": ["unrelated memo"]}), key="id")
            after_rows = b3.search(["pdf_pages", "notes"], "hydrant").fetchall()
            assert [r[0] for r in after_rows] == ["pdf_pages"]
            after_dirs = {p.name for p in (bdir / "indexes" / "fts").iterdir() if p.is_dir() and p.name.startswith("multi-")}
            assert len(after_dirs) == len(before_dirs) and after_dirs != before_dirs

            # Dropping one owner prunes its multi-* persisted index dirs.
            b3.drop("notes")
            remaining_multi = [p for p in (bdir / "indexes" / "fts").iterdir() if p.is_dir() and p.name.startswith("multi-")]
            assert len(remaining_multi) == 1  # only the pdf_pages + audio_segments dir remains

            # External CSV saved view inside cross-layer search stays fresh across edits/reopen.
            ext_csv = tmp_path / "ext_cross.csv"
            ext_csv.write_text("unit_ref,text\next:1.0,copper hydrant\n", encoding="utf-8")
            b3.save_view("ext_view", f"SELECT * FROM read_csv({str(ext_csv)!r}, header=true)")
            assert {r[0] for r in b3.search(["pdf_pages", "ext_view"], "copper").fetchall()} == {"ext_view"}

        ext_csv.write_text("unit_ref,text\next:1.0,silver valve\n", encoding="utf-8")
        with laceleaf.open(bdir) as b4:
            assert b4.search(["pdf_pages", "ext_view"], "copper").fetchall() == []
            assert [r[0] for r in b4.search(["pdf_pages", "ext_view"], "silver").fetchall()] == ["ext_view"]

            # Validation errors: empty list, duplicate names, multi-column cross-layer search.
            for bad_targets in ([], ["pdf_pages", "pdf_pages"]):
                with pytest.raises(laceleaf.LaceleafError) as exc:
                    b4.search(bad_targets, "hydrant")
                assert exc.value.code == "invalid_argument"
            with pytest.raises(laceleaf.LaceleafError) as exc_multi_col:
                b4.search(["pdf_pages", "audio_segments"], "hydrant", columns=["text", "method"])
            assert exc_multi_col.value.code == "invalid_argument"
    finally:
        laceleaf_tools.unregister_transcriber("tv_cross_asr")


def test_search_snippets_and_unicode_char_offsets(tmp_path: Path) -> None:
    """snippets=True returns exact matched fragments and 0-based Python character offsets across ASCII and multibyte UTF-8."""
    bdir = tmp_path / "snippet_bucket"
    long_prefix = "Background sentence explaining municipal water billing schedules. " * 6
    long_suffix = " Further administrative appendix details follow in section four." * 4
    text_utf8 = "José García met Müller at the café in 上海市李明路 for $214,600 trade-secret damages."
    text_long = f"{long_prefix}Zero pressure on municipal valve 4 was logged.{long_suffix}"

    with laceleaf.open(bdir, create=True) as b:
        b.add_table(
            "docs",
            pa.table({"id": ["u1", "u2"], "text": [text_utf8, text_long]}),
            key="id",
        )
        b.add_table(
            "notes",
            pa.table({"id": ["n1"], "text": ["Valve 4 zero pressure alert."]}),
            key="id",
        )

        # Multibyte UTF-8: character offsets must slice Python strings accurately (NOT raw UTF-8 byte offsets).
        for query, expected_substrings in (
            ("李明", ["李明"]),  # unspaced-script chars merge into the query word
            ("Jose Garcia", ["José", "García"]),
            ("$214,600", ["214", "600"]),
        ):
            rel = b["docs"].search(query, snippets=True, snippet_chars=160)
            cols = list(rel.columns)
            assert cols[-4:] == ["score", "snippet", "snippet_start", "match_spans"]
            rows = rel.fetchall()
            assert len(rows) == 1
            row = dict(zip(cols, rows[0], strict=True))
            sn = row["snippet"]
            st = row["snippet_start"]
            spans = row["match_spans"]
            assert isinstance(sn, str) and isinstance(st, int) and st >= 0
            assert text_utf8[st : st + len(sn)] == sn
            assert len(spans) >= len(expected_substrings)
            matched_pieces = [text_utf8[s["start"] : s["end"]] for s in spans]
            for expected in expected_substrings:
                assert expected in matched_pieces
            for s in spans:
                assert st <= s["start"] < s["end"] <= st + len(sn)

        # Long document: snippet window is centered around match (snippet_start > 0) and exact-slices text_long.
        rel_long = b["docs"].search('"zero pressure"', snippets=True, snippet_chars=120)
        cols_long = list(rel_long.columns)
        row_long = dict(zip(cols_long, rel_long.fetchall()[0], strict=True))
        assert row_long["snippet_start"] > 0
        assert text_long[row_long["snippet_start"] : row_long["snippet_start"] + len(row_long["snippet"])] == row_long["snippet"]
        assert "Zero pressure" in row_long["snippet"]
        assert any(text_long[s["start"] : s["end"]].lower() == "zero" for s in row_long["match_spans"])

        # Cross-layer search with snippets=True returns uniform schema + snippets from both relations.
        cross = b.search(["docs", "notes"], '"zero pressure"', snippets=True, snippet_chars=120)
        assert list(cross.columns) == ["found_in", "unit_ref", "file", "page", "t0", "t1", "text", "cite", "score", "snippet", "snippet_start", "match_spans"]
        cross_rows = cross.fetchall()
        assert len(cross_rows) == 2
        assert cross_rows[0][0] == "notes"  # shorter doc outranks longer doc under shared BM25
        for r in cross_rows:
            full_text, sn, st, spans = r[6], r[9], r[10], r[11]
            assert full_text[st : st + len(sn)] == sn
            assert len(spans) >= 1

        # Empty result with snippets=True still preserves full typed schema.
        empty_sn = b["docs"].search("nonexistent_term_xyz", snippets=True)
        assert list(empty_sn.columns)[-4:] == ["score", "snippet", "snippet_start", "match_spans"]
        assert empty_sn.fetchall() == []

        # Validation: bad snippet_chars or column collision raises invalid_argument.
        with pytest.raises(laceleaf.LaceleafError) as exc_chars:
            b["docs"].search("pressure", snippets=True, snippet_chars=0)
        assert exc_chars.value.code == "invalid_argument"

        b.add_table("colliding", pa.table({"id": ["c1"], "text": ["hello world"], "snippet": ["x"]}), key="id")
        with pytest.raises(laceleaf.LaceleafError) as exc_col:
            b["colliding"].search("world", snippets=True)
        assert exc_col.value.code == "invalid_argument"
