"""Tests for task #13002: snapshot/drift/compare second-hop discovery docs and runtime check."""
from __future__ import annotations

import pydoc
from pathlib import Path

import laceleaf
from laceleaf import ui

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "laceleaf" / "ui" / "assets"
LLMS_TXT = ROOT / "src" / "laceleaf" / "llms.txt"


def _doc(obj: object) -> str:
    return pydoc.render_doc(obj, renderer=pydoc.plaintext)


def test_bucket_class_and_method_cross_links() -> None:
    bucket_doc = laceleaf.Bucket.__doc__ or ""
    for token in (
        "Drift & status:",
        "status()",
        "out_of_date",
        "sync_folder",
        "plan()",
        "refresh()",
        "define()",
        "accept_changes(layer)",
        "Snapshots:",
        "snapshot(name)",
        "snapshots()",
        "restore(name)",
        "drop_snapshot(name)",
        "laceleaf.open(path, snapshot=name)",
    ):
        assert token in bucket_doc, f"{token!r} missing from Bucket.__doc__"

    for method in (laceleaf.Bucket.snapshot, laceleaf.Bucket.snapshots, laceleaf.Bucket.restore):
        doc = method.__doc__ or ""
        for token in (
            "drop_snapshot(name)",
            "laceleaf.open(path, snapshot=name)",
            ".to_records()",
            "render_page",
        ):
            assert token in doc, f"{token!r} missing from {method.__qualname__}"
    assert "snapshots()" in (laceleaf.Bucket.snapshot.__doc__ or "")
    assert "restore(name)" in (laceleaf.Bucket.snapshot.__doc__ or "")
    assert "snapshot(name)" in (laceleaf.Bucket.snapshots.__doc__ or "")
    assert "restore(name)" in (laceleaf.Bucket.snapshots.__doc__ or "")
    assert "snapshot(name)" in (laceleaf.Bucket.restore.__doc__ or "")
    assert "snapshots()" in (laceleaf.Bucket.restore.__doc__ or "")

    sync_doc = laceleaf.Bucket.sync_folder.__doc__ or ""
    for token in ("out_of_date", "b.status()", "folder drift", "refresh()", "accept_changes(layer)"):
        assert token in sync_doc, f"{token!r} missing from Bucket.sync_folder"

    status_doc = laceleaf.Bucket.status.__doc__ or ""
    for token in (
        "sync_folder()",
        "state='out_of_date'",
        "group_keys",
        'group_by="file"',
        'b.status().filter("state = \'out_of_date\'").to_records()',
    ):
        assert token in status_doc, f"{token!r} missing from Bucket.status"

    refresh_doc = laceleaf.Bucket.refresh.__doc__ or ""
    for token in ("b.define()", "b.run()", "read_pages", "reuse=True", "b.status()", "b.accept_changes(layer)"):
        assert token in refresh_doc, f"{token!r} missing from Bucket.refresh"


def test_help_ui_and_laceleaf_line_ceilings() -> None:
    ui_doc = _doc(ui)
    ui_lines = ui_doc.splitlines()
    assert len(ui_lines) < 400, f"help(laceleaf.ui) exceeded 399 lines: {len(ui_lines)}"

    laceleaf_lines = _doc(laceleaf).splitlines()
    assert len(laceleaf_lines) < 450, f"help(laceleaf) grew too long: {len(laceleaf_lines)}"


def test_component_help_js_wiring_snippets_match_real_events() -> None:
    doc = _doc(ui.PageViewer)
    js_src = (ASSETS / "laceleaf-page-viewer.js").read_text(encoding="utf-8")
    for token in ("<laceleaf-page-viewer>", "highlights", "citation", "show(thing)"):
        assert token in doc, f"{token!r} missing from help(ui.PageViewer)"
    for ev in ("laceleaf-highlight-select", "laceleaf-page-error"):
        assert ev in doc, f"event {ev!r} missing from help(ui.PageViewer)"
        assert f'"{ev}"' in js_src, f"event {ev!r} not dispatched in laceleaf-page-viewer.js"


def test_llms_txt_mentions_drift_and_snapshots() -> None:
    text = LLMS_TXT.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 50
    for token in (
        "status()",
        "plan()",
        "refresh()",
        "accept_changes(layer)",
        "snapshot(name)",
        "snapshots()",
        "restore(name)",
        "drop_snapshot(name)",
        "open(path, snapshot=name)",
    ):
        assert token in text, f"{token!r} missing from llms.txt"
