"""Tests for Iter-6 up-front polish: Bucket/Relation repr, UI/tool docstrings, AGENTS.md, and llms.txt."""
from __future__ import annotations

import pydoc
import re
from pathlib import Path

import laceleaf
import laceleaf_tools
from laceleaf_tools.pdfs.read_pages import _engine_tool

ROOT = Path(__file__).resolve().parents[1]
AGENTS_MD = ROOT / "src" / "laceleaf" / "AGENTS.md"
LLMS_TXT = ROOT / "src" / "laceleaf" / "llms.txt"


def _doc_text(obj: object) -> str:
    return pydoc.render_doc(obj, renderer=pydoc.plaintext)


def test_bucket_repr_open_populated_truncated_and_closed(tmp_path: Path) -> None:
    bucket_path = tmp_path / "proj.bucket"
    b = laceleaf.open(bucket_path, create=True)
    try:
        assert repr(b) == f"Bucket({str(bucket_path.resolve())!r}, names=[])"

        b.add_table("alpha", [{"id": 1, "v": "a"}], key="id")
        b.add_table("beta", [{"id": 1, "v": "b"}], key="id")
        assert repr(b) == f"Bucket({str(bucket_path.resolve())!r}, names=['alpha', 'beta'])"

        for idx in range(13):
            b.add_table(f"t{idx:02d}", [{"id": 1}], key="id")
        trunc = repr(b)
        assert trunc.startswith(f"Bucket({str(bucket_path.resolve())!r}, names=[")
        assert "+3 more" in trunc
    finally:
        b.close()

    assert repr(b) == f"Bucket({str(bucket_path.resolve())!r}, closed)"


def test_bucket_repr_catalog_error_never_raises(tmp_path: Path, monkeypatch) -> None:
    with laceleaf.open(tmp_path / "err.bucket", create=True) as b:
        def _boom(*_a: object, **_kw: object) -> object:
            raise RuntimeError("catalog offline")

        monkeypatch.setattr(b.core, "_read_rev", _boom)
        assert repr(b) == f"Bucket({str(b.path)!r}, closed)"


def test_relation_repr_named_query_wide_and_closed(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "rel.bucket", create=True)
    try:
        b.add_table("notes", [{"id": 1, "text": "harbor"}], key="id")
        named = b["notes"]
        assert repr(named) == f"Relation('notes', columns={list(named.columns)!r})"

        query_rel = b.sql("SELECT id, text FROM notes")
        assert repr(query_rel) == "Relation('<query>', columns=['id', 'text'])"

        wide_row = {"id": 1, **{f"c{i:02d}": i for i in range(14)}}
        b.add_table("wide", [wide_row], key="id")
        wide_repr = repr(b["wide"])
        assert wide_repr.startswith("Relation('wide', columns=[")
        assert "+4 more" in wide_repr
    finally:
        b.close()

    assert repr(named) == "Relation('notes', closed)"
    assert repr(query_rel) == "Relation('<query>', closed)"


def test_extract_docstring_has_example_row_and_review_wiring() -> None:
    doc = _doc_text(laceleaf_tools.extract)
    assert "laceleaf_tools.extract(schema=" in doc
    assert "'unit_ref': 'facts:1.0'" in doc
    assert 'b.add_table("fixes"' in doc


def test_transcribe_audio_docstring_has_example_search_and_player() -> None:
    doc = _doc_text(laceleaf_tools.transcribe_audio)
    assert 'b.run(laceleaf_tools.transcribe_audio, over="audio", into="transcripts")' in doc
    assert "'segment': 0" in doc
    assert "'t0': 0.0" in doc
    assert "'t1': 4.2" in doc
    assert 'b["transcripts"].search(q, snippets=True)' in doc
    assert "<laceleaf-player>" in doc
    assert "ui.handle_http" in doc
    assert "Range" in doc


def test_render_surface_docstring_has_page_viewer_snippet() -> None:
    doc = _doc_text(laceleaf.Bucket.render_surface)
    assert "<laceleaf-page-viewer" in doc
    assert "viewer.show(cite_dict)" in doc
    assert "viewer.src = url; viewer.highlights =" in doc
    assert "ui.page_url(" in doc and "/api/page-image" in doc


def test_ocr_docstring_shortcuts_all_supported() -> None:
    doc = _doc_text(laceleaf_tools.ocr)
    shortcuts = sorted(set(re.findall(r'"(rapidocr(?::[a-z0-9_-]+)?)"', doc)))
    assert "rapidocr" in shortcuts
    for expected in (
        "rapidocr:ar",
        "rapidocr:cyrillic",
        "rapidocr:devanagari",
        "rapidocr:el",
        "rapidocr:korean",
        "rapidocr:th",
    ):
        assert expected in shortcuts
    for shortcut in shortcuts:
        if shortcut == "rapidocr:auto":  # chosen per file by ocr(), not one model
            continue
        tool, label = _engine_tool(shortcut)
        assert tool is not None and label.startswith("rapidocr")


def test_llms_txt_and_agents_md_wire_iter6_components() -> None:
    llms = LLMS_TXT.read_text(encoding="utf-8")
    agents = AGENTS_MD.read_text(encoding="utf-8")

    for token in ("laceleaf.ui", "transcribe_audio", "file_url"):
        assert token in llms, f"{token!r} missing from llms.txt"
        assert token in agents, f"{token!r} missing from AGENTS.md"
    # AGENTS.md points to ui/ELEMENTS.md instead of listing every component (8121e4b); the pointer must lead to the player.
    assert "<laceleaf-player>" in llms
    assert "ui/ELEMENTS.md" in agents
    elements = (AGENTS_MD.parent / "ui" / "ELEMENTS.md").read_text(encoding="utf-8")
    assert "## `<laceleaf-player>`" in elements

    assert 'model="anthropic/claude-haiku-5-5"' in agents


def test_laceleaf_doc_has_copyable_uncommented_ui_snippet() -> None:
    doc = laceleaf.__doc__ or ""
    lines = doc.splitlines()
    assert len(lines) <= 50

    expected_uncommented = (
        '<link rel="stylesheet" href="/laceleaf/ui/laceleaf-ui.css">',
        '<script type="module" src="/laceleaf/ui/index.js"></script>',
        '<laceleaf-page-viewer id="viewer"></laceleaf-page-viewer>',
        "viewer.show(hit);",
    )
    for needle in expected_uncommented:
        matching = [ln.strip() for ln in lines if needle in ln]
        assert matching, f"{needle!r} missing from laceleaf.__doc__"
        assert any(
            not ln.startswith(("#", "<!--", "//")) for ln in matching
        ), f"{needle!r} must not be commented out in laceleaf.__doc__: {matching!r}"

    assert "viewer.src = url" in doc and "viewer.citation" in doc
    assert "ui.handle_http" in doc


def test_agents_md_uses_file_spanning_selection_extract() -> None:
    agents = AGENTS_MD.read_text(encoding="utf-8")
    sec4 = agents.split("## 4.", 1)[1].split("## 5.", 1)[0]
    assert 'input="selection"' in sec4
    assert 'group_by="file"' in sec4
    assert 'model="anthropic/claude-haiku-5-5"' in sec4
