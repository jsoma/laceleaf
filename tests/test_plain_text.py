"""`laceleaf_tools.plain_text` reads .txt/.md notes with the charset detection HTML gets, and `File.text()` agrees."""
from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf
import laceleaf_tools

JAPANESE = "港湾の浚渫工事は三月に始まる。港長への取材メモ。浚渫の許可証。"


@pytest.fixture
def notes(b: laceleaf.Bucket, tmp_path: Path) -> laceleaf.Bucket:
    src = tmp_path / "notes"
    src.mkdir()
    (src / "tip.txt").write_bytes(b"Tip line: dredging started early\r\nsecond line\r\n")
    (src / "sjis.txt").write_bytes(JAPANESE.encode("cp932"))
    (src / "odd.txt").write_bytes(b"caf\xe9 au lait \x81 dredging\r\n")  # cp1252 with one undefined byte
    (src / "plan.md").write_bytes(b"# Plan\n\nAsk the harbor master about dredging.\n")
    (src / "page.html").write_bytes(b"<p>dredging</p>")
    make_pdf(src / "memo.pdf", ["dredging memo"])
    b.add_files("files", str(src / "*"), root=str(src))
    return b


def test_plain_text_reads_notes_only(notes: laceleaf.Bucket) -> None:
    rel = notes.run(laceleaf_tools.plain_text, over="files", into="notes", strict=True)
    rows = {r["file"]: r for r in rel.rows()}
    assert set(rows) == {"tip.txt", "sjis.txt", "odd.txt", "plan.md"}
    assert {"file", "text", "unit_ref", "cite", "encoding"} <= set(rel.columns)
    assert rows["tip.txt"]["text"] == "Tip line: dredging started early\r\nsecond line\r\n"
    assert rows["sjis.txt"]["text"] == JAPANESE
    assert rows["sjis.txt"]["encoding"] == "cp932"
    assert rows["odd.txt"]["text"] == "café au lait � dredging\r\n"
    # a note's row cites its text as a span, like a page row, so a hit can be narrowed by match_spans offsets
    tip = next(r for r in rel.to_records() if r["file"] == "tip.txt")
    (cite,) = tip["cite"]
    assert cite["kind"] == "text_span"
    assert (cite["location"]["start"], cite["location"]["end"]) == (0, len(tip["text"]))


def test_plain_text_search_offsets_index_text(notes: laceleaf.Bucket) -> None:
    notes.run(laceleaf_tools.plain_text, over="files", into="notes", strict=True)
    hits = notes["notes"].search("dredging", snippets=True).rows()
    assert {h["file"] for h in hits} == {"tip.txt", "odd.txt", "plan.md"}
    for h in hits:
        for span in h["match_spans"]:
            assert h["text"][span["start"]:span["end"]].lower() == "dredging"
        cite = notes.cite(h["unit_ref"], quote=h["text"][h["match_spans"][0]["start"]:h["match_spans"][0]["end"]])
        assert cite.location.field == "text"
    (jp,) = notes["notes"].search("許可証", snippets=True).rows()
    assert jp["file"] == "sjis.txt"


def test_file_text_uses_the_same_decoding(notes: laceleaf.Bucket) -> None:
    notes.run(laceleaf_tools.plain_text, over="files", into="notes", strict=True)
    stored = {r["file"]: r["text"] for r in notes["notes"].rows()}
    seen: dict[str, str] = {}

    @laceleaf.tool(columns={"t": str})
    def read(f: laceleaf.File) -> dict[str, str]:
        seen[f.file] = f.text()
        return {"t": ""}

    notes.run(read, over="files", into="read", strict=True)
    for name, text in stored.items():
        assert seen[name] == text, name


def test_reserved_unit_ref_error_says_what_to_do(b: laceleaf.Bucket) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t", [{"unit_ref": "x", "v": 1}], key="v")
    msg = exc.value.message
    assert "rename" in msg and "row_id" in msg and "unit_ref" in msg
    assert "b['t']" in msg or "SELECT unit_ref" in msg
