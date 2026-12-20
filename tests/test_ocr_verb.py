from __future__ import annotations

import importlib
import logging
import re
import warnings
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf

import laceleaf
import laceleaf_tools

ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")

ENGINE = "test_ocr_verb_engine"
OTHER = "test_ocr_verb_other"
LANGS = "test_ocr_verb_langs"

# `laceleaf_tools.read_pages` is the function; the module is reached through sys.modules.
read_pages_mod = importlib.import_module("laceleaf_tools.pdfs.read_pages")


@pytest.fixture
def calls():  # type: ignore[no-untyped-def]
    seen: list[str | None] = []

    def engine(_image: Any) -> list[dict[str, Any]]:
        seen.append(None)
        return [{"text": "ENGINE ONE TEXT", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}]

    def other(_image: Any) -> list[dict[str, Any]]:
        seen.append("other")
        return [{"text": "OTHER ENGINE TEXT", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    def langs(_image: Any, *, lang: str | None = None) -> list[dict[str, Any]]:
        seen.append(lang)
        return [{"text": f"READ IN {lang}", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    laceleaf_tools.register_ocr_engine(ENGINE, engine, version="1")
    laceleaf_tools.register_ocr_engine(OTHER, other, version="1")
    laceleaf_tools.register_ocr_engine(LANGS, langs, version="1")
    try:
        yield seen
    finally:
        for name in (ENGINE, OTHER, LANGS):
            laceleaf_tools.unregister_ocr_engine(name)


@pytest.fixture
def src(tmp_path: Path) -> Path:
    src = tmp_path / "drop"
    src.mkdir()
    make_pdf(src / "memo.pdf", ["Harbor Pumps invoice total 420"])
    make_pdf(src / "scan.pdf", [""])
    make_pdf(src / "scan2.pdf", [""])
    return src


@pytest.fixture
def read(b: laceleaf.Bucket, src: Path) -> laceleaf.Bucket:
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    result = laceleaf_tools.read_pages(b, ocr=None)
    assert result.summary.processed == 3
    return b


def _texts(b: laceleaf.Bucket) -> dict[str, tuple[str, str]]:
    return {r["file"]: (r["method"], r["text"]) for r in b["page_text"].rows()}


def _coverage(b: laceleaf.Bucket) -> dict[str, int]:
    (row,) = b["page_text_coverage"].rows()
    return dict(row)


def _ocr_rows(b: laceleaf.Bucket) -> int:
    (n,) = b.sql("SELECT count(*) FROM page_text_ocr").fetchone()
    return int(n)


def test_ocr_reads_the_flagged_pages_after_read_pages_without_ocr(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    assert _coverage(b) == {"pages": 3, "embedded": 1, "ocr_done": 0, "pending": 2}

    out = laceleaf_tools.ocr(b, engine=ENGINE)
    assert out.summary.processed == 2 and not out.summary.stopped

    assert {r["file"] for r in out.rows()} == {"memo.pdf", "scan.pdf", "scan2.pdf"}
    assert _texts(b) == {
        "memo.pdf": ("embedded", "Harbor Pumps invoice total 420"),
        "scan.pdf": (f"ocr:{ENGINE}", "ENGINE ONE TEXT"),
        "scan2.pdf": (f"ocr:{ENGINE}", "ENGINE ONE TEXT"),
    }
    assert b["page_text_pending"].rows() == []
    assert _coverage(b) == {"pages": 3, "embedded": 1, "ocr_done": 2, "pending": 0}
    assert len(calls) == 2


def test_same_settings_again_is_a_no_op(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    laceleaf_tools.ocr(b, engine=ENGINE)
    progress: list[laceleaf.RunProgress] = []

    laceleaf_tools.ocr(b, engine=ENGINE, on_progress=progress.append)

    assert len(calls) == 2
    assert [(p.total, p.processed) for p in progress if p.committed] == [(0, 0)]


def test_reuse_none_redoes_pages_with_the_same_settings(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    laceleaf_tools.ocr(b, engine=ENGINE)

    laceleaf_tools.ocr(b, engine=ENGINE, reuse=False)

    assert len(calls) == 4
    assert _ocr_rows(b) == 2


def test_another_engine_replaces_the_row(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    laceleaf_tools.ocr(b, engine=ENGINE)

    laceleaf_tools.ocr(b, engine=OTHER)

    assert _texts(b)["scan.pdf"] == (f"ocr:{OTHER}", "OTHER ENGINE TEXT")
    assert _ocr_rows(b) == 2
    assert _coverage(b) == {"pages": 3, "embedded": 1, "ocr_done": 2, "pending": 0}


def test_a_new_engine_version_replaces_the_row(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    laceleaf_tools.ocr(b, engine=ENGINE)
    laceleaf_tools.register_ocr_engine(
        ENGINE, lambda _image: [{"text": "VERSION TWO", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}], version="2"
    )

    laceleaf_tools.ocr(b, engine=ENGINE)

    assert _texts(b)["scan.pdf"] == (f"ocr:{ENGINE}", "VERSION TWO")
    assert _ocr_rows(b) == 2


def test_engine_lang_spec_passes_the_lang_and_names_it_in_method(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    laceleaf_tools.ocr(b, engine=f"{LANGS}:ar")

    assert calls == ["ar", "ar"]
    assert _texts(b)["scan.pdf"] == (f"ocr:{LANGS}:ar", "READ IN ar")

    laceleaf_tools.ocr(b, engine=f"{LANGS}:ru")

    assert _texts(b)["scan.pdf"] == (f"ocr:{LANGS}:ru", "READ IN ru")
    assert _ocr_rows(b) == 2


def test_engine_accepts_a_ref_and_a_configured_tool(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    laceleaf_tools.ocr(b, engine=laceleaf_tools.ocr_pages(engine=LANGS, lang="el"))
    assert _texts(b)["scan.pdf"] == (f"ocr:{LANGS}:el", "READ IN el")

    ref = laceleaf_tools.ocr_pages(engine=OTHER).settings["engine"]
    assert isinstance(ref, laceleaf_tools.OcrEngineRef)
    laceleaf_tools.ocr(b, engine=ref)
    assert _texts(b)["scan.pdf"] == (f"ocr:{OTHER}", "OTHER ENGINE TEXT")


def test_unknown_rapidocr_lang_lists_the_valid_ones(read: laceleaf.Bucket) -> None:
    with pytest.raises(laceleaf.LaceleafError, match=r"lang='klingon'.*supported: .*arabic"):
        laceleaf_tools.ocr(read, engine="rapidocr:klingon")


def test_rapidocr_method_names_the_lang() -> None:
    assert ocr_mod._ocr_method("rapidocr", None) == "ocr:rapidocr"
    assert ocr_mod._ocr_method("rapidocr", "ar") == "ocr:rapidocr:ar"


def test_ocr_before_read_pages_says_to_call_read_pages(b: laceleaf.Bucket, src: Path, calls: list[str | None]) -> None:
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    with pytest.raises(laceleaf.LaceleafError, match=r'laceleaf_tools\.read_pages\(b, "files"\)'):
        laceleaf_tools.ocr(b, engine=ENGINE)


def test_forced_ocr_reaches_page_text_and_search_on_a_gate_passed_page(
    read: laceleaf.Bucket, calls: list[str | None]
) -> None:
    b = read
    memo = b["page_text"].filter("file = 'memo.pdf'")

    laceleaf_tools.ocr(b, engine=OTHER, pages=memo)

    assert _texts(b)["memo.pdf"] == (f"ocr:{OTHER}", "OTHER ENGINE TEXT")
    assert {r["file"] for r in b["page_text"].search("other").rows()} == {"memo.pdf"}
    assert [(r["file"], r["page"]) for r in b["page_text"].rows() if r["file"] == "memo.pdf"] == [("memo.pdf", 1)]
    assert _coverage(b) == {"pages": 3, "embedded": 0, "ocr_done": 1, "pending": 2}
    assert len(calls) == 1

    # The default call keeps the forced row and OCRs only the flagged pages.
    laceleaf_tools.ocr(b, engine=OTHER)
    assert len(calls) == 3
    assert _coverage(b) == {"pages": 3, "embedded": 0, "ocr_done": 3, "pending": 0}


def test_forced_ocr_that_finds_no_text_falls_back_to_embedded_text(read: laceleaf.Bucket) -> None:
    b = read
    laceleaf_tools.register_ocr_engine("test_ocr_verb_blank", lambda _image: [], version="1")
    try:
        laceleaf_tools.ocr(b, engine="test_ocr_verb_blank", pages=b["files"].filter("file = 'memo.pdf'"))
    finally:
        laceleaf_tools.unregister_ocr_engine("test_ocr_verb_blank")

    assert _texts(b)["memo.pdf"] == ("embedded", "Harbor Pumps invoice total 420")
    assert _coverage(b) == {"pages": 3, "embedded": 1, "ocr_done": 0, "pending": 2}


def test_pages_scoped_to_one_file_leaves_other_ocr_rows_alone(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    laceleaf_tools.ocr(b, engine=ENGINE)

    laceleaf_tools.ocr(b, engine=OTHER, pages=b["files"].filter("file = 'scan.pdf'"))

    assert _texts(b)["scan.pdf"] == (f"ocr:{OTHER}", "OTHER ENGINE TEXT")
    assert _texts(b)["scan2.pdf"] == (f"ocr:{ENGINE}", "ENGINE ONE TEXT")
    assert _texts(b)["memo.pdf"] == ("embedded", "Harbor Pumps invoice total 420")
    assert calls == [None, None, "other"]


def test_pages_accepts_pending_and_search_results(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    pending = b["page_text_pending"].filter("file = 'scan2.pdf'")
    laceleaf_tools.ocr(b, engine=ENGINE, pages=pending)
    assert set(_texts(b)) == {"memo.pdf", "scan2.pdf"}

    hits = b["page_text"].search("harbor")
    laceleaf_tools.ocr(b, engine=OTHER, pages=hits)
    assert _texts(b)["memo.pdf"] == (f"ocr:{OTHER}", "OTHER ENGINE TEXT")
    assert _texts(b)["scan2.pdf"] == (f"ocr:{ENGINE}", "ENGINE ONE TEXT")
    assert len(calls) == 2


def test_multi_page_file_selects_all_its_pages(b: laceleaf.Bucket, tmp_path: Path, calls: list[str | None]) -> None:
    src = tmp_path / "multi"
    src.mkdir()
    make_pdf(src / "long.pdf", ["first page text", "second page text", ""])
    make_pdf(src / "short.pdf", ["short text"])
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    laceleaf_tools.read_pages(b, ocr=None)

    laceleaf_tools.ocr(b, engine=ENGINE, pages=b["files"].filter("file = 'long.pdf'"))

    methods = {(r["file"], r["page"]): r["method"] for r in b["page_text"].rows()}
    assert methods == {
        ("long.pdf", 1): f"ocr:{ENGINE}",
        ("long.pdf", 2): f"ocr:{ENGINE}",
        ("long.pdf", 3): f"ocr:{ENGINE}",
        ("short.pdf", 1): "embedded",
    }
    assert _coverage(b) == {"pages": 4, "embedded": 1, "ocr_done": 3, "pending": 0}


def test_ocr_logs_a_start_and_an_end_line(
    read: laceleaf.Bucket, calls: list[str | None], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.ocr(read, engine=f"{LANGS}:ar")

    lines = [r.getMessage() for r in caplog.records if r.name == "laceleaf"]
    assert lines[0] == f"ocr: 2 pages with {LANGS}:ar"
    assert re.fullmatch(r"ocr: 2 pages in \d+\.\d s \(2 read, 0 failed\)", lines[1])
    assert len(lines) == 2


def test_ocr_with_nothing_to_do_logs_nothing(
    read: laceleaf.Bucket, calls: list[str | None], caplog: pytest.LogCaptureFixture
) -> None:
    laceleaf_tools.ocr(read, engine=ENGINE)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.ocr(read, engine=ENGINE)
    assert [r for r in caplog.records if r.name == "laceleaf"] == []


def test_failed_pages_warn_and_count_in_the_end_line(read: laceleaf.Bucket, caplog: pytest.LogCaptureFixture) -> None:
    seen: list[int] = []

    def flaky(_image: Any) -> list[dict[str, Any]]:
        seen.append(1)
        if len(seen) == 1:
            raise RuntimeError("engine crashed")
        return [{"text": "OK TEXT", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    laceleaf_tools.register_ocr_engine("test_ocr_verb_flaky", flaky, version="1")
    try:
        with caplog.at_level(logging.INFO, logger="laceleaf"), pytest.warns(UserWarning, match=r"1 of 2 pages failed"):
            laceleaf_tools.ocr(read, engine="test_ocr_verb_flaky")
    finally:
        laceleaf_tools.unregister_ocr_engine("test_ocr_verb_flaky")

    assert re.fullmatch(r"ocr: 2 pages in \d+\.\d s \(1 read, 1 failed\)", caplog.records[-1].getMessage())
    assert _coverage(read)["pending"] == 1


def test_user_on_progress_is_called_and_can_stop(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    seen: list[laceleaf.RunProgress] = []

    def stop_after_first(p: laceleaf.RunProgress) -> None:
        seen.append(p)
        if p.done >= 1:
            raise laceleaf.Stop("enough")

    result = laceleaf_tools.ocr(read, engine=ENGINE, on_progress=stop_after_first)
    assert result.summary.stopped and result.summary.stop_reason == "enough"

    assert seen and seen[0].layer == "page_text_ocr"
    assert _coverage(read)["pending"] == 1


def test_read_pages_without_ocr_logs_how_to_ocr(
    b: laceleaf.Bucket, src: Path, caplog: pytest.LogCaptureFixture
) -> None:
    b.add_files("docs", str(src / "*.pdf"), root=str(src))
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.read_pages(b, "docs", ocr=None)

    assert [r.getMessage() for r in caplog.records if r.name == "laceleaf"] == [
        'read_pages: 2 of 3 pages have no usable text; laceleaf_tools.ocr(b, "docs") reads them'
    ]


def test_read_pages_without_ocr_and_no_flagged_pages_logs_nothing(
    b: laceleaf.Bucket, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    make_pdf(tmp_path / "memo.pdf", ["Harbor Pumps invoice total 420"])
    b.add_files("files", str(tmp_path / "memo.pdf"), root=str(tmp_path))
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.read_pages(b, ocr=None)
    assert [r for r in caplog.records if r.name == "laceleaf"] == []


def test_read_pages_ocr_goes_through_ocr(read: laceleaf.Bucket, calls: list[str | None]) -> None:
    b = read
    laceleaf_tools.read_pages(b, ocr=f"{LANGS}:th")
    assert _texts(b)["scan.pdf"] == (f"ocr:{LANGS}:th", "READ IN th")
    assert _coverage(b) == {"pages": 3, "embedded": 1, "ocr_done": 2, "pending": 0}


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _snap(done: int, total: int) -> laceleaf.RunProgress:
    return laceleaf.RunProgress(
        layer="page_text_ocr", total=total, done=done, processed=done, with_results=done, nothing_found=0,
        failed=0, reused=0, waiting=0, committed=False, elapsed_s=0.0,
    )


def test_progress_without_tqdm_logs_every_five_seconds(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(read_pages_mod, "_load_tqdm", lambda: None)
    clock = _Clock()
    user: list[int] = []
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        report = read_pages_mod._OcrProgress(12, lambda p: user.append(p.done), clock=clock)
        for done, t in ((1, 1.0), (3, 5.5), (4, 7.0), (7, 10.6), (12, 11.0)):
            clock.now = t
            report(_snap(done, 12))
        report.close()

    assert [r.getMessage() for r in caplog.records] == ["ocr: 3/12 pages", "ocr: 7/12 pages"]
    assert user == [1, 3, 4, 7, 12]


def test_progress_uses_tqdm_on_stderr_when_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[dict[str, Any]] = []

    class FakeBar:
        def __init__(self, **kwargs: Any) -> None:
            made.append(kwargs)
            self.n = 0
            self.closed = False

        def update(self, k: int) -> None:
            self.n += k

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(read_pages_mod, "_load_tqdm", lambda: FakeBar)
    report = read_pages_mod._OcrProgress(5, None)
    report(_snap(2, 5))
    report(_snap(5, 5))
    report.close()

    import sys

    (kwargs,) = made
    assert kwargs["total"] == 5 and kwargs["file"] is sys.stderr and kwargs["delay"] == pytest.approx(2.0)
    assert report._bar.n == 5 and report._bar.closed


def test_laceleaf_log_quiet_silences_progress(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("LACELEAF_LOG", "quiet")
    monkeypatch.setattr(read_pages_mod, "_load_tqdm", lambda: pytest.fail("tqdm loaded while quiet"))
    clock = _Clock()
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        report = read_pages_mod._OcrProgress(12, None, clock=clock)
        clock.now = 6.0
        report(_snap(3, 12))
        report.close()
    assert caplog.records == []


def test_non_latin_check_reads_sibling_page_text() -> None:
    check = read_pages_mod._script_hint
    assert check(["مرحبا بكم في المدينة " * 5]) == ("Arabic", "ar")
    assert check(["Привет из города " * 5]) == ("Cyrillic", "ru")
    assert check(["Harbor Pumps invoice total 420"]) is None
    assert check(["北京市人民政府 " * 5]) is None
    assert check([]) is None


def _fake_rapidocr(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Swap the built-in rapidocr entry for a fake for this test only; monkeypatch puts the real one back."""
    seen: list[str | None] = []

    def fake(_image: Any, *, lang: str | None = None) -> list[dict[str, Any]]:
        seen.append(lang)
        return [{"text": "FAKE RAPIDOCR", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    monkeypatch.setitem(ocr_mod._REGISTRY._entries, "rapidocr", ocr_mod._REGISTRY._entries["rapidocr"])
    laceleaf_tools.register_ocr_engine("rapidocr", fake, version="1")
    return seen


def _arabic_then_scan(path: Path) -> Path:
    from pypdf import PdfReader, PdfWriter
    from test_pdfium_text import unicode_pdf

    text = unicode_pdf(path.with_name("ar_text.pdf"), ["مرحبا بكم في مدينة الإسكندرية الجميلة"])
    scan = make_pdf(path.with_name("ar_scan.pdf"), [""])
    out = PdfWriter()
    for src in (text, scan):
        for page in PdfReader(src).pages:
            out.add_page(page)
    with path.open("wb") as fh:
        out.write(fh)
    text.unlink()
    scan.unlink()
    return path


def test_default_rapidocr_warns_when_sibling_pages_are_arabic(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "ar"
    src.mkdir()
    _arabic_then_scan(src / "letter.pdf")
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    laceleaf_tools.read_pages(b, ocr=None)
    assert [r["needs_ocr"] for r in b["page_text_embedded"].rows()] == [False, True]
    seen = _fake_rapidocr(monkeypatch)

    with pytest.warns(UserWarning, match=r'Arabic.*engine="rapidocr:ar"'):
        laceleaf_tools.ocr(b)
    assert seen == [None]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        laceleaf_tools.ocr(b, engine="rapidocr:ar")
    assert seen == [None, "ar"]


def test_latin_sibling_pages_do_not_warn(read: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_rapidocr(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        laceleaf_tools.ocr(read)
    assert _texts(read)["scan.pdf"] == ("ocr:rapidocr", "FAKE RAPIDOCR")


def test_one_page_is_logged_in_the_singular(
    read: laceleaf.Bucket, calls: list[str | None], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        laceleaf_tools.ocr(read, engine=ENGINE, pages=read["files"].filter("file = 'scan.pdf'"))
    lines = [r.getMessage() for r in caplog.records if r.name == "laceleaf"]
    assert lines[0] == f"ocr: 1 page with {ENGINE}"
    assert re.fullmatch(r"ocr: 1 page in \d+\.\d s \(1 read, 0 failed\)", lines[1])


def test_read_pages_propagates_ocr_stop(b, src):
    def halt(_image):
        raise laceleaf.Stop("no key")

    laceleaf_tools.register_ocr_engine("stop_engine", halt, version="1")
    try:
        b.add_files("files", str(src / "*.pdf"), root=str(src))
        rel = laceleaf_tools.read_pages(b, ocr="stop_engine")
        assert rel.summary.stopped and rel.summary.stop_reason == "no key"
        assert rel.summary.processed == 3
    finally:
        laceleaf_tools.unregister_ocr_engine("stop_engine")


def test_cancel_embedded_pass_skips_ocr(b, src, calls):
    b.add_files("files", str(src / "*.pdf"), root=str(src))

    def cancel(progress):
        if progress.done:
            raise laceleaf.Stop("cancelled")

    result = laceleaf_tools.read_pages(b, ocr=ENGINE, on_progress=cancel)
    assert result.summary.stopped and result.summary.stop_reason == "cancelled"
    assert not calls
