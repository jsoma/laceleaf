"""Every Python line in `help(laceleaf)` runs as written, against a small folder of real files."""
from __future__ import annotations

import dataclasses
import importlib
import json
import logging
import textwrap
from pathlib import Path

import pytest
from pydantic import BaseModel
from test_agents_md import _make_docs

import laceleaf


def _python_lines() -> str:
    doc = laceleaf.__doc__ or ""
    head = doc.split("Web pages", 1)[0]
    lines = [ln for ln in head.splitlines() if ln.startswith("    ")]
    return textwrap.dedent("\n".join(lines))


@pytest.mark.slow
def test_help_laceleaf_python_lines_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio_mod = importlib.import_module("laceleaf_tools.media.audio")
    extract_mod = importlib.import_module("laceleaf_tools.extraction.extract")

    def _fake_extract(system_prompt: str, user_content: object, **_kw: object) -> str:
        if "water main repair" in str(user_content):
            found = [{"field": "project", "value": "water main repair", "quote": "water main repair", "page": 1}]
            return json.dumps({"found": found})
        return json.dumps({"found": []})

    def _fake_transcribe(path: str, **_kw: object) -> list[dict[str, object]]:
        return [{"t0": 0.0, "t1": 4.2, "text": "The council approved the harbor repair."}]

    for mod, name, fn in ((extract_mod, "litellm", _fake_extract), (audio_mod, "faster-whisper", _fake_transcribe)):
        monkeypatch.setitem(mod._REGISTRY._entries, name, dataclasses.replace(mod._REGISTRY._entries[name], fn=fn))

    class Record(BaseModel):
        project: str | None = None

    _make_docs(tmp_path / "docs")
    monkeypatch.chdir(tmp_path)
    ns: dict = {"Record": Record, "q": "harbor"}
    try:
        exec(compile(_python_lines(), "help(laceleaf)", "exec"), ns)  # noqa: S102
        b = ns["b"]
        assert ns["hits"] and ns["hits"][0]["highlights"] and ns["png"].is_file()
        assert {"page_text", "web_text", "records", "transcripts"} <= set(b.names())
        records = {r["file"]: r for r in b["records"].rows()}
        assert "minutes.pdf" in records and records["minutes.pdf"]["project"] == "water main repair"
        assert b["transcripts"].rows()[0]["t1"] == 4.2
    finally:
        logging.getLogger("RapidOCR").disabled = False
        if "b" in ns:
            ns["b"].close()


def test_help_laceleaf_points_at_the_ui_help_and_agents_md() -> None:
    doc = laceleaf.__doc__ or ""
    assert "help(laceleaf.ui)" in doc and "AGENTS.md next to this file" in doc
    assert len(doc.splitlines()) <= 50
