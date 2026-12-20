"""Runs over file collections and their splitters hand the tool a File, Page, Chunk, Clip or plugin unit, read at the
selection's own revision."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_pdf, make_wav

import laceleaf
from laceleaf.pipeline import plan as plans
from laceleaf.pipeline.unit_build import build_unit
from laceleaf.units import Chunk, Clip, File, Page, PluginUnit


@laceleaf.tool(columns={"n": str})
def _noop(unit):
    return []


def _collect(b, over, into, record):
    seen = []

    @laceleaf.tool(columns={"n": str})
    def look(unit):
        seen.append(unit)
        return {"n": record(unit)}

    b.run(look, over=over, into=into)
    return seen


def test_a_files_run_gets_a_file_with_its_blob_path_and_citation(b, tmp_path):
    (tmp_path / "t.txt").write_text("alpha beta gamma")
    b.add_files("docs", [tmp_path / "t.txt"])
    seen = _collect(b, "docs", "out", lambda u: u.text())
    assert len(seen) == 1
    (unit,) = seen
    assert type(unit) is File
    assert (unit.file, unit.kind, unit.mime, unit.error) == ("t.txt", "text", "text/plain", None)
    assert unit.added_at is not None
    assert Path(unit.path).read_text() == "alpha beta gamma"
    assert str(unit.cite()) == f"{unit.ref}#file"
    assert str(unit.cite("beta")).startswith(f"{unit.ref}#text:6-10")
    assert b.sql("SELECT n FROM out").fetchall() == [("alpha beta gamma",)]


def test_a_pages_run_gets_pages_whose_quotes_cite_the_page(b, tmp_path):
    make_pdf(tmp_path / "a.pdf", ["Hello world", "Second page text"])
    b.add_files("pdfs", [tmp_path / "a.pdf"])
    seen = _collect(b, b.pages("pdfs"), "page_text", lambda u: u.text().strip())
    assert len(seen) == 2
    assert all(type(u) is Page for u in seen)
    by_number = {u.number: u for u in seen}
    assert by_number[2].page_count == 2 and by_number[2].file == "a.pdf"
    assert "Second page" in by_number[2].text() and Path(by_number[2].path).read_bytes()[:5] == b"%PDF-"
    ref = str(by_number[2].cite("page text"))
    assert re.match(r"^_files__pdfs:1p2\.[0-9a-f]+#", ref), ref
    assert sorted(n for n, in b.sql("SELECT n FROM page_text").fetchall()) == ["Hello world", "Second page text"]


def test_a_chunks_run_over_text_files_gets_chunks_citing_the_parent(b, tmp_path):
    (tmp_path / "t.txt").write_text("some text file body here")
    b.add_files("docs", [tmp_path / "t.txt"])
    seen = _collect(b, b.chunks("docs", chars=10), "chunked", lambda u: u.text)
    assert len(seen) == 3
    assert all(type(u) is Chunk for u in seen)
    chunk = next(u for u in seen if u.char_start == 10)
    assert (chunk.text, chunk.char_end, chunk.field, chunk.source) == ("file body ", 20, "text", "t.txt")
    assert chunk.keys == {"file": "t.txt"} and Path(chunk.path).is_file()
    assert str(chunk.cite("body")) == f"{chunk.parent_ref}#text:15-19"
    # a chunk selected by its unit_ref alone is cut from its parent the same way
    (alone,) = _collect(b, f"SELECT '{chunk.ref}' AS unit_ref", "alone", lambda u: u.text)
    assert (alone.text, alone.source, alone.keys, alone.path) == (chunk.text, chunk.source, chunk.keys, chunk.path)


def test_a_chunks_run_over_a_table_gets_chunks_with_the_row_keys(b):
    b.add_table("notes", [{"id": 1, "body": "first note body"}, {"id": 2, "body": "second"}], key="id")
    seen = _collect(b, b.chunks("notes", chars=6, field="body"), "note_chunks", lambda u: u.text)
    assert all(type(u) is Chunk for u in seen)
    first = sorted((u for u in seen if u.keys == {"id": 1}), key=lambda u: u.char_start)
    assert [u.text for u in first] == ["first ", "note b", "ody"]
    assert first[0].source == "notes" and first[0].path is None


def test_a_clips_run_gets_clip_windows_of_the_media_file(b, tmp_path):
    make_wav(tmp_path / "a.wav", 2.5)
    b.add_files("audio", [tmp_path / "a.wav"])
    seen = _collect(b, b.clips("audio", seconds=1.0), "heard", lambda u: f"{u.t0}-{u.t1}")
    assert len(seen) == 3
    assert all(type(u) is Clip for u in seen)
    last = max(seen, key=lambda u: u.t0)
    assert (last.t0, last.t1, last.step, last.file_duration) == (2.0, 2.5, 1.0, 2.5)
    assert last.duration == pytest.approx(0.5) and Path(last.path).is_file()
    assert str(last.cite()).startswith(last._file_ref + "#t:")
    (first,) = _collect(b, b.clips("audio", seconds=1.0).filter("t0 = 0"), "first", lambda u: str(u.t0))
    assert (first.t0, first.t1) == (0.0, 1.0)


def test_a_plugin_units_run_gets_plugin_units_with_their_data(b, tmp_path):
    def lines(path):
        return [(f"l{i}", {"text": t}) for i, t in enumerate(Path(path).read_text().splitlines())]

    laceleaf.register_unit_adapter("test_line", suffixes=[".lines"], enumerate_file=lines)
    try:
        (tmp_path / "a.lines").write_text("one\ntwo\n")
        b.add_files("files", [tmp_path / "a.lines"])
        seen = _collect(b, b.parts("files", "test_line"), "said", lambda u: u["text"])
        assert len(seen) == 2
        assert all(type(u) is PluginUnit for u in seen)
        unit = next(u for u in seen if u.unit_id == "l1")
        assert (unit.kind, unit.data, unit.file) == ("test_line", {"text": "two"}, "a.lines")
        assert str(unit.cite()) == f"{unit.ref}#file"
        assert sorted(n for n, in b.sql("SELECT n FROM said").fetchall()) == ["one", "two"]
        (alone,) = _collect(b, f"SELECT '{unit.ref}' AS unit_ref", "alone", lambda u: u["text"])
        assert alone.data == {"text": "two"}
    finally:
        laceleaf.unregister_unit_adapter("test_line")


def test_a_held_selection_reads_its_own_bytes_after_the_file_changes(b, tmp_path):
    src = tmp_path / "t.txt"
    src.write_text("old bytes")
    b.add_files("docs", [src])
    held, held_chunks = b["docs"], b.chunks("docs", chars=100)
    src.write_text("new bytes, replaced")
    b.add_files("docs", [src])
    for i, selection in enumerate((held, held_chunks)):
        spec = plans.build_spec(b, _noop, plans.RunOptions(over=selection, into="out"))
        try:
            cur = spec.source.con.execute(f"SELECT * FROM ({spec.source.sql})")
            (row,) = cur.fetchall()
            unit = build_unit(spec, dict(zip([d[0] for d in cur.description], row, strict=True)), None)
        finally:
            plans.close_spec(spec)
        assert (unit.text() if i == 0 else unit.text) == "old bytes" and Path(unit.path).read_text() == "old bytes"
    (now,) = _collect(b, "docs", "current", lambda u: u.text())
    assert now.text() == "new bytes, replaced"


def test_a_held_selection_whose_bytes_are_gone_is_refused(b, tmp_path):
    (tmp_path / "t.txt").write_text("old bytes")
    b.add_files("docs", [tmp_path / "t.txt"])
    held = b["docs"]
    (b.path / "blobs" / b.sql("SELECT blob FROM docs").fetchone()[0]).unlink()
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.run(_noop, over=held, into="out", strict=True)
    assert exc.value.code == "gone"


_WITHOUT_PYPDF_SCRIPT = """
import json
import sys

sys.modules["pypdf"] = None

import laceleaf

pdf, folder = sys.argv[1], sys.argv[2]
with laceleaf.open(folder, create=True) as b:
    b.add_files("packets", [pdf])

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def split(file):
        yield {"key": "middle", "doc": file.pages(2, 3)}

    assert b.run(split, over="packets", into="parts", strict=True).summary.with_results == 1
    (count,), = b.sql('SELECT page_count FROM "parts.doc"').fetchall()

    @laceleaf.tool(columns={"num": int, "txt": str})
    def read_page(page):
        return {"num": page.number, "txt": page.text()}

    assert b.pages("parts.doc").run(read_page, into="page_texts", strict=True).summary.with_results == 2
    texts = [t for _, t in b.sql("SELECT num, txt FROM page_texts ORDER BY num").fetchall()]

    @laceleaf.tool(columns={"texts": str})
    def read_file(file):
        return {"texts": json.dumps([file.text(i) for i in range(1, file.page_count + 1)])}

    assert b["parts.doc"].run(read_file, into="file_texts", strict=True).summary.with_results == 1
    file_texts = json.loads(b.sql("SELECT texts FROM file_texts").fetchone()[0])
    print(json.dumps([count, texts, file_texts]))
"""


def test_pdf_reading_and_splitting_work_without_pypdf(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "packet.pdf", ["One", "Two", "Three"])
    script = tmp_path / "script.py"
    script.write_text(_WITHOUT_PYPDF_SCRIPT, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script), str(pdf), str(tmp_path / "bucket")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=dict(os.environ),
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [2, ["Two", "Three"], ["Two", "Three"]]
