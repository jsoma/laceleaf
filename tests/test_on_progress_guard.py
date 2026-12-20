"""Tests for defensive on_progress guards, read_pages docstring notes, and HTTP disconnect handling."""
from __future__ import annotations

import warnings
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf

import laceleaf
import laceleaf_tools
from laceleaf import RunProgress, ui

_TEST_OCR_ENGINE = "test_on_progress_guard_ocr"


@laceleaf.tool(columns={"val": int}, version=1)
def _double(row: laceleaf.Row) -> dict[str, int]:
    return {"val": int(row["id"]) * 2}


def test_run_on_progress_exception_warns_once_disables_and_commits_all(tmp_path: Path) -> None:
    cb_calls = 0

    def bad_cb(p: RunProgress) -> None:
        nonlocal cb_calls
        cb_calls += 1
        _ = p.message  # type: ignore[attr-defined]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 6)], key="id")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rel = b.run(_double, over="items", into="out", on_progress=bad_cb)

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        msg = str(user_warnings[0].message)
        assert "AttributeError" in msg
        for field_name in (".layer", ".done", ".total", ".failed", ".reused", ".elapsed_s", ".to_dict()"):
            assert field_name in msg
        assert cb_calls == 1
        assert rel.summary is not None and rel.summary.processed == 5
        assert len(b["out"].rows()) == 5


def test_refresh_on_progress_exception_warns_once_across_stages(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"s2": int}, version=1)
    def _stage2(row: laceleaf.Row) -> dict[str, int]:
        return {"s2": int(row.using["stage1"][0]["val"]) + 1}

    cb_calls = 0

    def bad_cb(p: RunProgress) -> None:
        nonlocal cb_calls
        cb_calls += 1
        _ = p.message  # type: ignore[attr-defined]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")
        b.define("stage1", _double, over="items")
        b.define("stage2", _stage2, over="items", using="stage1")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = b.refresh(on_progress=bad_cb)

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        assert "AttributeError" in str(user_warnings[0].message)
        assert cb_calls == 1
        assert len(res["stage1"].rows()) == 3
        assert len(res["stage2"].rows()) == 3


def test_run_on_progress_does_not_swallow_keyboard_interrupt(tmp_path: Path) -> None:
    def interrupt_at_two(p: RunProgress) -> None:
        if p.done >= 2:
            raise KeyboardInterrupt("user cancelled")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 6)], key="id")
        with pytest.raises(KeyboardInterrupt, match="user cancelled"):
            b.run(_double, over="items", into="out", on_progress=interrupt_at_two)
        # Finished work before the interrupt is cleanly committed and resumable.
        assert len(b["out"].rows()) == 2
        res = b.run(_double, over="items", into="out")
        assert (res.summary.reused, res.summary.processed) == (2, 3)


def test_read_pages_on_progress_exception_warns_once_across_embedded_and_ocr_passes(tmp_path: Path) -> None:
    def fake_ocr(_image: Any) -> list[dict[str, Any]]:
        return [{"text": "SCANNED HARBOR LEASE TERMS", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}]

    laceleaf_tools.register_ocr_engine(_TEST_OCR_ENGINE, fake_ocr, version="1")
    try:
        src = tmp_path / "docs"
        src.mkdir()
        make_pdf(src / "digital.pdf", ["Municipal water main bond approval"])
        make_pdf(src / "scan.pdf", [""])

        cb_calls = 0

        def bad_cb(p: RunProgress) -> None:
            nonlocal cb_calls
            cb_calls += 1
            _ = p.message  # type: ignore[attr-defined]

        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("files", str(src / "*.pdf"), root=str(src))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pages = laceleaf_tools.read_pages(b, "files", ocr=_TEST_OCR_ENGINE, on_progress=bad_cb)

            user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
            assert len(user_warnings) == 1
            msg = str(user_warnings[0].message)
            assert "AttributeError" in msg
            for field_name in (".done", ".total", ".to_dict()"):
                assert field_name in msg
            assert cb_calls == 1

            rows = sorted(pages.rows(), key=lambda r: r["file"])
            assert [(r["file"], r["method"]) for r in rows] == [
                ("digital.pdf", "embedded"),
                ("scan.pdf", f"ocr:{_TEST_OCR_ENGINE}"),
            ]
            assert {r["file"] for r in b["page_text"].search("water OR lease").rows()} == {
                "digital.pdf",
                "scan.pdf",
            }
    finally:
        laceleaf_tools.unregister_ocr_engine(_TEST_OCR_ENGINE)


@pytest.mark.parametrize("exc_cls", [BrokenPipeError, ConnectionResetError])
def test_handle_http_catches_client_disconnect_errors(
    tmp_path: Path, exc_cls: type[OSError]
) -> None:
    class _BrokenWfile:
        def write(self, _data: bytes) -> int:
            raise exc_cls("client disconnected")

    class _FakeHandler:
        def __init__(self, path: str) -> None:
            self.command = "GET"
            self.path = path
            self.headers = Message()
            self.wfile = _BrokenWfile()
            self.status: int | None = None
            self.sent_headers: list[tuple[str, str]] = []
            self.headers_ended = False

        def send_response(self, code: int) -> None:
            self.status = code

        def send_header(self, key: str, value: str) -> None:
            self.sent_headers.append((key, value))

        def end_headers(self) -> None:
            self.headers_ended = True

    src = tmp_path / "src"
    src.mkdir()
    pdf = make_pdf(src / "memo.pdf", ["Harbor budget summary"])

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [pdf], root=src)
        file_ref = b["files"].rows()[0]["unit_ref"]

        for path in (ui.ui_url("index.js"), ui.file_url(file_ref)):
            handler = _FakeHandler(path)
            handled = ui.handle_http(handler, b)  # type: ignore[arg-type]
            assert handled is True
            assert handler.status == 200
            assert handler.headers_ended is True


def test_read_pages_docstring_documents_run_progress_and_default_ocr() -> None:
    doc = laceleaf_tools.read_pages.__doc__ or ""
    for token in (
        "laceleaf.RunProgress",
        ".layer",
        ".done",
        ".total",
        ".failed",
        ".reused",
        ".elapsed_s",
        ".to_dict()",
        "<into>_embedded",
        "<into>_ocr",
        'engine="rapidocr:auto"',
    ):
        assert token in doc, f"{token!r} missing from read_pages.__doc__"
    assert "already OCRs scanned pages by default" in doc
