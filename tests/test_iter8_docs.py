"""Tests for Iter-8 docs polish: runnable llms.txt quickstart, lazy submodules, and compact help."""
from __future__ import annotations

import dataclasses
import importlib
import json
import os
import pydoc
import re
import subprocess
import sys
import wave
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest
from conftest import pdf_bytes

import laceleaf
import laceleaf_tools

ROOT = Path(__file__).resolve().parents[1]
LLMS = ROOT / "src" / "laceleaf" / "llms.txt"


def _make_mixed_docs(folder: Path) -> Path:
    folder.mkdir(parents=True)
    page1 = (
        b"BT /F1 12 Tf 72 720 Td "
        b"(The council approved the harbor water main repair for $1,250,000.) Tj ET"
    )
    (folder / "minutes.pdf").write_bytes(pdf_bytes([page1]))
    (folder / "press.html").write_text(
        "<html><body><p>The harbor dredging starts Monday.</p></body></html>",
        encoding="utf-8",
    )
    (folder / "notes.txt").write_bytes("Harbor master notes.\r\n".encode("cp1252"))
    with wave.open(str(folder / "hearing.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    return folder


def test_llms_txt_quickstart_contains_all_core_pipelines_and_stays_compact() -> None:
    text = LLMS.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 50

    match = re.search(r"```python\n(.*?)```", text, flags=re.S)
    assert match is not None, "llms.txt must open with a runnable Python quickstart block"
    assert match.start() < text.index("## Bucket & Relation")

    code = match.group(1)
    for snippet in (
        'laceleaf.open("project.bucket", create=True)',
        'b.sync_folder("files", "docs")',
        'laceleaf_tools.read_pages(b, "files")',
        'laceleaf_tools.ocr(b, "files", engine="rapidocr:auto")',
        'b.run(laceleaf_tools.html_text, over="files", into="web_text")',
        'b.run(laceleaf_tools.plain_text, over="files", into="notes")',
        'b.run(laceleaf_tools.transcribe_audio, over="files", into="transcripts")',
        'b.search(["page_text", "web_text", "notes"], "harbor", snippets=True, highlights=True).rows()',
        "b.render_page(",
        "laceleaf_tools.extract(schema=Record, input=\"selection\", model=",
        'over=b["page_text"], group_by="file", into="records"',
        'b["records"].to_records()',
        "ui.handle_http(self, b)",
    ):
        assert snippet in code, f"{snippet!r} missing from llms.txt quickstart code block"


def test_llms_txt_quickstart_block_runs_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio_mod = importlib.import_module("laceleaf_tools.media.audio")
    extract_mod = importlib.import_module("laceleaf_tools.extraction.extract")

    def _fake_extract(_system_prompt: str, user_content: object, **_kw: object) -> str:
        if "water main repair" in str(user_content):
            return json.dumps(
                {
                    "found": [
                        {"field": "project", "value": "water main repair", "quote": "water main repair", "page": 1},
                        {"field": "amount", "value": "1250000", "quote": "$1,250,000", "page": 1},
                    ]
                }
            )
        return json.dumps({"found": []})

    def _fake_transcribe(_path: str, **_kw: object) -> list[dict[str, object]]:
        return [{"t0": 0.0, "t1": 1.0, "text": "Harbor repair hearing."}]

    monkeypatch.setitem(
        extract_mod._REGISTRY._entries,
        "litellm",
        dataclasses.replace(extract_mod._REGISTRY._entries["litellm"], fn=_fake_extract),
    )
    monkeypatch.setitem(
        audio_mod._REGISTRY._entries,
        "faster-whisper",
        dataclasses.replace(audio_mod._REGISTRY._entries["faster-whisper"], fn=_fake_transcribe),
    )

    _make_mixed_docs(tmp_path / "docs")
    monkeypatch.chdir(tmp_path)

    text = LLMS.read_text(encoding="utf-8")
    match = re.search(r"```python\n(.*?)```", text, flags=re.S)
    assert match is not None
    ns: dict[str, object] = {"__name__": "llms_txt_quickstart"}
    try:
        exec(compile(match.group(1), str(LLMS), "exec"), ns)  # noqa: S102
        hits = ns["hits"]
        assert isinstance(hits, list) and {h["file"] for h in hits} == {"minutes.pdf", "press.html", "notes.txt"}
        assert isinstance(ns["png"], Path) and ns["png"].is_file()
        records = ns["records"]
        assert isinstance(records, list) and any(r["project"] == "water main repair" for r in records)
        assert issubclass(ns["Handler"], BaseHTTPRequestHandler)  # type: ignore[arg-type]
    finally:
        bucket = ns.get("b")
        if bucket is not None and hasattr(bucket, "close"):
            bucket.close()


def test_laceleaf_lazy_submodules_and_compact_help() -> None:
    assert "pages" not in laceleaf.__all__ and "pages" not in dir(laceleaf)
    assert "ui" in laceleaf.__all__ and "ui" in dir(laceleaf)
    assert "tools" in laceleaf.__all__ and "tools" in dir(laceleaf)
    assert "example_app" not in laceleaf.__all__ and "example_app" not in dir(laceleaf)

    # Verify lazy loading in a fresh interpreter (no eager import on `import laceleaf`).
    repo_src = str(ROOT / "src")
    env = {**os.environ, "PYTHONPATH": repo_src}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import pydoc, sys, laceleaf; "
                "assert 'laceleaf.ui' not in sys.modules; "
                "assert 'laceleaf_tools' not in sys.modules; "
                "assert hasattr(laceleaf.ui, 'handle_http'); "
                "assert 'laceleaf.ui' in sys.modules; "
                "doc = pydoc.render_doc(laceleaf, renderer=pydoc.plaintext); "
                "assert 'ui.handle_http' in doc"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"


def test_laceleaf_help_stays_compact_and_points_to_ui() -> None:
    laceleaf_doc = laceleaf.__doc__ or ""
    assert len(laceleaf_doc.splitlines()) <= 50
    for token in ("ui.handle_http", "<laceleaf-page-viewer", "<laceleaf-player", "example_app.py"):
        assert token in laceleaf_doc, f"{token!r} missing from laceleaf.__doc__"


def test_help_laceleaf_lists_what_you_call_and_stays_short() -> None:

    text = pydoc.render_doc(laceleaf)
    assert len(text.splitlines()) < 450                      # 4,692 when every returned type was listed
    assert "class Relation" not in text and "class Page" not in text
    assert "help(laceleaf.Bucket), help(laceleaf.Relation)" in text
    for name in ("Bucket", "Relation", "Page", "File", "Row", "Citation", "Box", "Selection"):
        assert name not in laceleaf.__all__ and getattr(laceleaf, name).__name__ == name   # off the list, still importable


def test_help_laceleaf_tools_lists_the_tools_and_stays_short() -> None:

    text = pydoc.render_doc(laceleaf_tools)
    assert len(text.splitlines()) < 600                      # 1,897 when every returned type was listed
    assert "class Embedder" not in text and "register_embedder" not in laceleaf_tools.__all__
    assert {"read_pages", "ocr", "extract", "transcribe_audio", "html_text", "embed"} <= set(laceleaf_tools.__all__)
    for name in ("OcrEngineRef", "Embedder", "register_embedder", "register_ocr_engine"):
        assert getattr(laceleaf_tools, name).__name__ == name   # off the list, still importable


def test_dir_of_a_relation_lists_laceleaf_methods_not_duckdb(tmp_path) -> None:  # type: ignore[no-untyped-def]
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    b.add_table("notes", [{"k": 2, "v": "a"}, {"k": 1, "v": "b"}], key="k")
    names = dir(b["notes"])
    assert {"rows", "filter", "search", "order", "limit", "run", "to_records", "columns"} <= set(names)
    assert "bit_and" not in names and "cume_dist" not in names and len(names) < 50
    assert b["notes"].max("k").rows() == [{"max(k)": 2}]     # an unlisted DuckDB method still works


def test_help_laceleaf_tool_example_runs_and_reruns_only_what_changed(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import inspect
    import re
    import textwrap

    doc = inspect.getdoc(laceleaf.tool) or ""
    start = doc.rindex("\n", 0, doc.index("@laceleaf.tool(")) + 1
    example = textwrap.dedent(doc[start:doc.index("What this gets you")])
    assert "help(laceleaf.tool)" in (laceleaf.__doc__ or "") and "b.errors()" in doc and "viewer.show(" in doc

    mail = tmp_path / "mail"
    mail.mkdir()
    (mail / "one.eml").write_text("From: a@x.org\nSubject: Harbor bid\n\nThe bid was 48,500 dollars.\n")
    (mail / "two.eml").write_text("From: b@x.org\nSubject: Pier lease\n\nLease renewed for 12,000.\n")
    monkeypatch.chdir(tmp_path)
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    ns = {"laceleaf": laceleaf, "re": re, "b": b}
    exec(example, ns)  # the example as printed: declares the tool, runs it twice, searches the result
    assert [r["file"] for r in b["emails"].search("harbor", column="subject").rows()] == ["one.eml"]
    rows = {r["file"]: r for r in b["emails"].to_records()}
    assert {f: (r["sender"], r["amount"]) for f, r in rows.items()} == {
        "one.eml": ("a@x.org", 48500), "two.eml": ("b@x.org", 12000)}
    cite = rows["one.eml"]["cite"][0]
    assert (cite["quote"], cite["status"], cite["label"]) == ("48,500", "located", "amount")
    text = (mail / "one.eml").read_text()
    assert text[cite["location"]["start"]:cite["location"]["end"]] == "48,500" and cite["surface"] is None  # a text span

    calls: list[str] = []

    @laceleaf.tool(columns={"n": int})
    def count(f):  # type: ignore[no-untyped-def]
        calls.append(f.file)
        if f.file == "two.eml":
            raise ValueError("bad file")
        return {"n": len(f.text())}

    b.run(count, over="files", into="sizes")
    assert sorted(calls) == ["one.eml", "two.eml"] and [r["file"] for r in b["sizes"].rows()] == ["one.eml"]
    assert any("bad file" in str(e) for e in b.errors().rows())          # the failure is listed, the other file finished
    calls.clear()
    (mail / "three.eml").write_text("From: c@x.org\n\nCost 7,000.\n")
    b.sync_folder("files", "mail", suffixes="eml")
    b.run(count, over="files", into="sizes")
    assert "one.eml" not in calls and "three.eml" in calls              # the finished file is not run again


def test_tool_writing_pointer_is_near_the_top_of_both_entry_texts():
    import laceleaf

    assert laceleaf.__doc__.index("help(laceleaf.tool)") < 1500
    llms = (Path(laceleaf.__file__).parent / "llms.txt").read_text()
    assert "help(laceleaf.tool)" in "\n".join(llms.splitlines()[:5])
