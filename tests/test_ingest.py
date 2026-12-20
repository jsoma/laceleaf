"""Table/file ingestion, schema rules, drop_files, and drop."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import make_pdf, make_wav

import laceleaf


def test_add_table_append_replace_and_formats(b, tmp_path):
    s1 = b.add_table("items", pa.table({"id": [1, 2], "val": ["a", "b"]}), key="id").summary
    assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (2, 0, 0, 0)
    refs1 = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())

    # Append updates id=2 (bumps version) and keeps id=1 unchanged
    s2 = b.add_table("items", pa.table({"id": [1, 2, 3], "val": ["a", "b2", "c"]}), key="id").summary
    assert (s2.added, s2.changed, s2.unchanged, s2.removed) == (1, 1, 1, 0)
    refs2 = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())
    assert refs2[1] == refs1[1]
    assert refs2[2] != refs1[2] and refs2[2].rpartition(".")[0] == refs1[2].rpartition(".")[0]

    # Replace removes omitted keys; re-adding a removed key gets a fresh entity ID
    s3 = b.add_table("items", pa.table({"id": [1], "val": ["a"]}), key="id", mode="replace").summary
    assert (s3.added, s3.changed, s3.unchanged, s3.removed) == (0, 0, 1, 2)
    b.add_table("items", pa.table({"id": [3], "val": ["c"]}), key="id")
    new_ref3 = b.sql("SELECT unit_ref FROM items WHERE id = 3").fetchone()[0]
    assert new_ref3.rpartition(".")[0] != refs2[3].rpartition(".")[0]

    # CSV, Parquet, and JSONL paths all ingest cleanly
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text("k,v\n1,hello\n2,world\n")
    b.add_table("from_csv", csv_path, key="k")
    assert b.sql("SELECT count(*) FROM from_csv").fetchone()[0] == 2

    pq_path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"k": [1, 2], "n": [10, 20]}), pq_path)
    b.add_table("from_pq", pq_path, key="k")
    assert b.sql("SELECT sum(n) FROM from_pq").fetchone()[0] == 30

    jsonl_path = tmp_path / "rows.jsonl"
    jsonl_path.write_text("\n".join(json.dumps({"k": i, "v": f"x{i}"}) for i in (1, 2)) + "\n")
    b.add_table("from_jsonl", jsonl_path, key="k")
    assert b.sql("SELECT count(*) FROM from_jsonl").fetchone()[0] == 2


def test_add_table_schema_and_name_refusals(b):
    # Late-typed NULL column adopts type of first non-NULL batch
    b.add_table("t", pa.table({"id": [1], "note": pa.array([None], type=pa.null())}), key="id")
    b.add_table("t", pa.table({"id": [2], "note": ["hi"]}), key="id")
    assert b.sql("SELECT id, note FROM t ORDER BY id").fetchall() == [(1, None), (2, "hi")]

    with pytest.raises(laceleaf.LaceleafError) as e:
        b.add_table("t", pa.table({"id": [3], "note": [99]}), key="id")
    assert e.value.code == "type_mismatch"

    with pytest.raises(laceleaf.LaceleafError) as e:
        b.add_table("t", pa.table({"id": [3], "other": ["x"]}), key="id")
    assert e.value.code == "columns_differ"

    with pytest.raises(laceleaf.LaceleafError) as e:
        b.add_table("t", pa.table({"id": [3], "note": ["x"]}), key=["id", "note"])
    assert e.value.code == "key_differs"

    with pytest.raises(laceleaf.LaceleafError) as e:
        b.add_table("bad_col", pa.table({"unit_ref": [1]}), key="unit_ref")
    assert e.value.code == "invalid_argument"

    with pytest.raises(laceleaf.LaceleafError) as e:
        b.add_table("T", pa.table({"id": [1]}), key="id")
    assert e.value.code == "name_collision"


def test_add_files_identity_metadata_and_drop_files(b, tmp_path):
    p1 = make_pdf(tmp_path / "a.pdf", ["Page one", "Page two"])
    w1 = make_wav(tmp_path / "clip.wav", 1.5)
    s1 = b.add_files("docs", {"minutes/july.2026": p1, "audio/clip.wav": w1}).summary
    assert (s1.added, s1.changed, s1.unchanged) == (2, 0, 0)

    meta = dict(b.sql("SELECT file, (page_count, duration) FROM docs").fetchall())
    assert meta["minutes/july.2026"] == (2, None)
    assert meta["audio/clip.wav"][0] is None and abs(meta["audio/clip.wav"][1] - 1.5) < 0.05

    # Re-adding identical files is unchanged; replacing bytes bumps version
    s2 = b.add_files("docs", {"minutes/july.2026": p1}).summary
    assert (s2.added, s2.changed, s2.unchanged) == (0, 0, 1)

    old_ref = b.sql("SELECT unit_ref FROM docs WHERE file = 'minutes/july.2026'").fetchone()[0]
    make_pdf(p1, ["Updated page one"])
    s3 = b.add_files("docs", {"minutes/july.2026": p1}).summary
    assert (s3.added, s3.changed, s3.unchanged) == (0, 1, 0)
    new_ref = b.sql("SELECT unit_ref FROM docs WHERE file = 'minutes/july.2026'").fetchone()[0]
    assert new_ref != old_ref and new_ref.rpartition(".")[0] == old_ref.rpartition(".")[0]

    # Invalid logical paths refused
    for bad in ("", "/abs.pdf", "../escape.pdf", "dir/"):
        with pytest.raises(laceleaf.LaceleafError) as e:
            b.add_files("docs", {bad: p1})
        assert e.value.code == "invalid_argument"

    # drop_files removes file and never reissues its entity ID on re-add
    d = b.drop_files("docs", ["minutes/july.2026"])
    assert d.removed == 1
    assert b.sql("SELECT file FROM docs").fetchall() == [("audio/clip.wav",)]

    with pytest.raises(laceleaf.LaceleafError) as e:
        b.drop_files("docs", ["missing.pdf"])
    assert e.value.code == "invalid_argument"

    b.add_files("docs", {"minutes/july.2026": p1})
    readded = b.sql("SELECT unit_ref FROM docs WHERE file = 'minutes/july.2026'").fetchone()[0]
    assert readded.rpartition(".")[0] != new_ref.rpartition(".")[0]


def test_writing_draft_rollback_preserves_committed_manifest(b):
    b.add_table("items", pa.table({"id": [1], "val": ["a"]}), key="id")
    rev_before = b.catalog.head_revision()
    names_before = b.names()

    # Uncommitted transaction mutations are rolled back when transaction() exits via exception
    with pytest.raises(RuntimeError, match="boom"), b.core.transaction() as tx:
        b.core.save_view("ghost", "SELECT 1 AS n", _transaction=tx)
        tx.allocate_ids("row:items", 5)
        raise RuntimeError("boom")

    assert b.catalog.head_revision() == rev_before
    assert b.names() == names_before
    assert "ghost" not in b.names()
    assert b.sql("SELECT id, val FROM items").fetchall() == [(1, "a")]

    # Committed mutations survive; a subsequent failed transaction rolls back cleanly
    b.save_view("saved", "SELECT id FROM items")
    rev_saved = b.catalog.head_revision()
    assert rev_saved == rev_before + 1

    with pytest.raises(RuntimeError, match="after-commit"), b.core.transaction() as tx:
        b.core.save_view("uncommitted", "SELECT 2 AS n", _transaction=tx)
        raise RuntimeError("after-commit")

    assert b.catalog.head_revision() == rev_saved
    assert "saved" in b.names()
    assert "uncommitted" not in b.names()
    assert b.sql("SELECT id FROM saved").fetchall() == [(1,)]


def test_file_collection_origin_imported_and_made(b, tmp_path):
    p1 = make_pdf(tmp_path / "doc.pdf", ["Page one", "Page two"])
    b.add_files("docs", {"doc.pdf": p1})
    assert b.names("collection") == {"docs": "collection"}
    with b.catalog.read() as rev:
        assert rev.relations["docs"].meta.get("made_for") is None

    @laceleaf.tool(columns={"cut": laceleaf.Document})
    def split(f):
        return {"cut": f.pages(1, 1)}

    b.run(split, over="docs", into="cuts")
    assert b.names("collection") == {"cuts.cut": "collection", "docs": "collection"}
    with b.catalog.read() as rev:
        made_desc = rev.relations["cuts.cut"]
        assert made_desc.meta.get("made_for") == "cuts"
        assert made_desc.meta.get("made_col") == "cut"
        assert "sources" not in made_desc.meta

    assert b.sql('SELECT count(*) FROM "cuts.cut"').fetchone()[0] == 1
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.drop_files("cuts.cut", ["x"])
    assert e.value.code == "invalid_argument" and "cuts" in str(e.value)
    assert b.sql('SELECT count(*) FROM "cuts.cut"').fetchone()[0] == 1
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.drop("cuts.cut")
    assert e.value.code == "invalid_argument" and "cuts" in str(e.value)
    b.drop("cuts")
    assert "cuts" not in b.names()
    assert "cuts.cut" not in b.names()


def test_add_files_unchanged_skips_staging_and_replace_updates_metadata(b, tmp_path, monkeypatch):
    pdf_path = make_pdf(tmp_path / "minutes.pdf", ["Page one", "Page two"])
    wav_path = make_wav(tmp_path / "hearing.wav", 1.2)
    b.add_files("media", {"minutes.pdf": pdf_path, "hearing.wav": wav_path})

    # Unchanged reimport writes zero temporary bytes into stage/
    summary = b.add_files("media", {"minutes.pdf": pdf_path, "hearing.wav": wav_path}).summary
    assert (summary.added, summary.changed, summary.unchanged) == (0, 0, 2)

    # Replacing both files stages once each and records the new digests and metadata
    before = dict(b.sql("SELECT file, (sha256, page_count, duration) FROM media").fetchall())
    make_pdf(pdf_path, ["One", "Two", "Three"])
    make_wav(wav_path, 2.2)
    replaced = b.add_files("media", {"minutes.pdf": pdf_path, "hearing.wav": wav_path}).summary
    assert (replaced.added, replaced.changed, replaced.unchanged) == (0, 2, 0)

    after = dict(b.sql("SELECT file, (sha256, page_count, duration) FROM media").fetchall())
    assert after["minutes.pdf"][0] != before["minutes.pdf"][0]
    assert after["minutes.pdf"][1] == 3
    assert after["hearing.wav"][0] != before["hearing.wav"][0]
    assert abs(after["hearing.wav"][2] - 2.2) < 0.05

    # Byte-first classification: a ".wav" holding UTF-8 text is text (with a mismatch notice), and a ".wav"
    # holding undecodable binary is audio with an error; neither aborts the batch and stage/ is cleaned up.
    ok_txt = tmp_path / "note.txt"
    ok_txt.write_text("hello")
    text_wav = tmp_path / "broken.wav"
    text_wav.write_bytes(b"not a wav file")
    junk_wav = tmp_path / "junk.wav"
    junk_wav.write_bytes(bytes(range(256)) * 4)
    mixed = b.add_files("mixed", {"note.txt": ok_txt, "broken.wav": text_wav, "junk.wav": junk_wav})
    assert any("broken.wav" in n and "text/plain" in n for n in mixed.summary.notices)
    kinds = {f: (k, e is None) for f, k, e in b.sql("SELECT file, kind, error FROM mixed").fetchall()}
    assert kinds == {"note.txt": ("text", True), "broken.wav": ("text", True), "junk.wav": ("audio", False)}
