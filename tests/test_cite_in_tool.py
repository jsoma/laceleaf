"""A citation made from a row or page inside a running tool reports `page` and `highlights()` as `b.read` does after saving."""
from __future__ import annotations

import gc
import os
import threading
from pathlib import Path
from typing import Any

import pytest
from conftest import found_fields, make_pdf
from pydantic import BaseModel

import laceleaf
import laceleaf_tools

ENGINE = "test_cite_in_tool_ocr"


@pytest.fixture
def pages(b: laceleaf.Bucket, tmp_path: Path) -> laceleaf.Bucket:
    def engine(image: Any) -> list[dict[str, Any]]:
        return [{"text": "SCANNED CONTRACT BODY", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.25}]

    laceleaf_tools.register_ocr_engine(ENGINE, engine, version="1")
    src = tmp_path / "drop"
    src.mkdir()
    make_pdf(src / "memo.pdf", ["Cover page", "Harbor Pumps invoice total 420"])
    make_pdf(src / "scan.pdf", [""])
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    laceleaf_tools.read_pages(b, ocr=ENGINE)
    b.pages(b["page_text_pending"]).run(laceleaf_tools.ocr_pages(engine=ENGINE), into="page_text_ocr")
    try:
        yield b
    finally:
        laceleaf_tools.unregister_ocr_engine(ENGINE)


def _finder(seen: dict[str, tuple[int | None, tuple[Any, ...]]]) -> laceleaf.Tool:
    lock = threading.Lock()

    @laceleaf.tool(columns={"word": str})
    def find(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        for word in ("CONTRACT", "Pumps"):
            if word in row["text"]:
                c = row.cite(word, field="text")
                with lock:
                    seen[c.ref] = (c.page, c.highlights())
                yield {"word": word, "cite": c}

    return find


@pytest.mark.parametrize("parallel", [1, 4])
def test_row_cite_in_a_saved_run_matches_read(pages: laceleaf.Bucket, parallel: int) -> None:
    b = pages
    seen: dict[str, tuple[int | None, tuple[Any, ...]]] = {}
    b.run(_finder(seen), over="page_text", into="hits", parallel=parallel)

    stored = {r["word"]: str(r["cite"][0]) for r in b["hits"].rows()}
    assert set(stored) == {"CONTRACT", "Pumps"} and set(seen) == set(stored.values())
    expected_pages = {"CONTRACT": 1, "Pumps": 2}
    for word, ref in stored.items():
        read = b.read(ref)
        assert read.page == expected_pages[word] and read.highlights() != ()
        assert seen[ref] == (read.page, read.highlights())


@pytest.mark.parametrize("parallel", [1, 4])
def test_row_cite_in_a_preview_run_matches_read_after_saving(pages: laceleaf.Bucket, parallel: int) -> None:
    b = pages
    seen: dict[str, tuple[int | None, tuple[Any, ...]]] = {}
    preview = b.run(_finder(seen), over="page_text", parallel=parallel)
    assert len(preview.rows) == 2
    assert {page for page, _ in seen.values()} == {1, 2}

    saved: dict[str, tuple[int | None, tuple[Any, ...]]] = {}
    b.run(_finder(saved), over="page_text", into="hits", parallel=parallel, reuse=False)
    assert seen == saved
    for ref, (page, boxes) in seen.items():
        read = b.read(ref)
        assert (page, boxes) == (read.page, read.highlights())
        assert boxes != ()


@pytest.mark.parametrize("parallel", [1, 4])
def test_whole_page_cite_matches_in_preview_saved_and_read(pages: laceleaf.Bucket, parallel: int) -> None:
    b = pages
    seen: dict[str, tuple[int | None, tuple[Any, ...]]] = {}
    lock = threading.Lock()

    @laceleaf.tool(columns={"n": int})
    def whole(page: laceleaf.Page):  # type: ignore[no-untyped-def]
        c = page.cite(location=laceleaf.WholeFile())
        with lock:
            seen[c.ref] = (c.page, c.highlights())
        return {"n": page.number, "cite": c}

    preview = b.pages("files").run(whole, parallel=parallel)
    from_preview = {str(r["cite"][0]): (r["cite"][0].page, r["cite"][0].highlights()) for r in preview.rows}
    assert sorted(page for page, _ in from_preview.values()) == [1, 1, 2]
    assert from_preview == seen

    seen.clear()
    b.pages("files").run(whole, into="whole", parallel=parallel, reuse=False)
    stored = {str(r["cite"][0]): (r["cite"][0].page, r["cite"][0].highlights()) for r in b["whole"].rows()}
    read = {ref: (b.read(ref).page, b.read(ref).highlights()) for ref in stored}
    assert seen == stored == read == from_preview


def test_in_tool_resolution_leaves_citation_identity_alone(pages: laceleaf.Bucket) -> None:
    b = pages
    made: list[laceleaf.Citation] = []

    @laceleaf.tool(columns={"n": int})
    def keep(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        c = row.cite(row["text"].split()[0], field="text")
        assert c.page is not None
        made.append(c)
        return {"n": 1, "cite": c}

    b.run(keep, over="page_text", into="kept")
    stored = sorted(str(r["cite"][0]) for r in b["kept"].rows())
    assert len(stored) == 3 and sorted(c.ref for c in made) == stored
    for c in made:
        read = b.read(c.ref)
        assert c == read and hash(c) == hash(read) and c.record() == read.record()


class _AmountOnly(BaseModel):
    amount: str | None


@pytest.mark.parametrize("into", [None, "follow"])
def test_row_cite_on_a_page_only_parent_reports_the_page_inside_the_tool(
    b: laceleaf.Bucket, tmp_path: Path, into: str | None
) -> None:
    pdf = make_pdf(tmp_path / "memo.pdf", ["Cover page", "Second page text"])
    b.add_files("docs", [pdf])

    def fake(system_prompt: str, user_content: Any, *, input_mode: str) -> dict[str, Any]:
        return found_fields({"amount": {"value": "unlisted", "quote": "a quote not on the page", "page": 2}})

    laceleaf_tools.register_extractor("test_cite_in_tool_ext", fake, version="1")
    try:
        b["docs"].run(laceleaf_tools.extract(schema=_AmountOnly, engine="test_cite_in_tool_ext"), into="memo")
        seen: list[tuple[str, int | None, tuple[Any, ...]]] = []

        @laceleaf.tool(columns={"amount": str})
        def follow(row: laceleaf.Row):  # type: ignore[no-untyped-def]
            c = row.cite("unlisted", field="amount")
            seen.append((c.ref, c.page, c.highlights()))
            return {"amount": row["amount"], "cite": c}

        b.run(follow, over="memo", into=into)
        ((ref, page, boxes),) = seen
        assert (page, boxes) == (2, ())
        if into is not None:
            assert str(b[into].rows()[0]["cite"][0]) == ref
        read = b.read(ref)
        assert (read.page, read.highlights()) == (page, boxes)
    finally:
        laceleaf_tools.unregister_extractor("test_cite_in_tool_ext")


@pytest.mark.parametrize("parallel", [1, 4])
def test_preview_rows_keep_page_and_highlights_after_the_run(pages: laceleaf.Bucket, parallel: int) -> None:
    b = pages
    preview = b.run(_finder({}), over="page_text", parallel=parallel)
    after = {r["word"]: r["cite"][0] for r in preview.rows}

    b.run(_finder({}), over="page_text", into="hits", parallel=parallel, reuse=False)
    stored = {r["word"]: str(r["cite"][0]) for r in b["hits"].rows()}
    assert set(after) == set(stored) == {"CONTRACT", "Pumps"}
    for word, c in after.items():
        read = b.read(stored[word])
        assert c.ref == read.ref and c == read
        assert (c.page, c.highlights()) == (read.page, read.highlights())
        assert c.highlights() != ()
    assert {w: c.page for w, c in after.items()} == {"CONTRACT": 1, "Pumps": 2}


def test_preview_rows_reused_from_an_earlier_preview_resolve_too(pages: laceleaf.Bucket) -> None:
    b = pages
    first = b.run(_finder({}), over="page_text")
    second = b.run(_finder({}), over="page_text")
    assert second.reused == 3 and second.processed == 0
    del first
    assert sorted(r["cite"][0].page for r in second.rows) == [1, 2]


def _pin_files(b: laceleaf.Bucket) -> list[Path]:
    pins = b.core.catalog.pins
    return list(pins.iterdir()) if pins.exists() else []


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="counts open file descriptors through /proc")
def test_previews_without_citations_hold_no_pin(pages: laceleaf.Bucket) -> None:
    b = pages

    @laceleaf.tool(columns={"n": int})
    def count(row: laceleaf.Row):  # type: ignore[no-untyped-def]
        return {"n": len(row["text"])}

    b.run(count, over="page_text", reuse=False)   # warm the bucket's read pools
    gc.collect()
    fds = _open_fds()
    previews = [b.run(count, over="page_text", reuse=False) for _ in range(6)]
    assert all(len(p.rows) == 3 for p in previews)
    assert _pin_files(b) == []
    assert _open_fds() == fds

    with_cites = b.run(_finder({}), over="page_text")
    assert len(_pin_files(b)) == 1
    assert sorted(r["cite"][0].page for r in with_cites.rows) == [1, 2]
    del with_cites
    gc.collect()
    assert _pin_files(b) == []
