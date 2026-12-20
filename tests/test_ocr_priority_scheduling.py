"""Tests for per-layer concurrent saved runs and priority scheduling (#10577)."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError

SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_cross_layer_saved_run_with_citations_completes_during_background_run_shared_handle(
    tmp_path: Path,
) -> None:
    """#11330: while a background saved run holds `into='ocr'` open on a shared Bucket handle,
    an independent short saved run into `into='notes'` (producing citations) completes and becomes
    readable via `b.sql(...)` BEFORE the background run finishes."""
    with laceleaf.open(tmp_path / "bucket", create=True, lock_timeout=0.0) as b:
        b.add_table("pages", [{"id": i, "text": f"page body {i}"} for i in range(1, 5)], key="id")
        b.add_table("docs", [{"id": 1, "body": "important finding alpha"}], key="id")

        bg_entered = threading.Event()
        bg_release = threading.Event()

        @laceleaf.tool(columns={"ocr_text": str})
        def slow_ocr(row: laceleaf.Row) -> dict[str, Any]:
            if row["id"] == 1:
                bg_entered.set()
                assert bg_release.wait(timeout=10.0)
            return {"ocr_text": f"ocr:{row['text']}", "cite": row.cite(quote=row["text"])}

        @laceleaf.tool(columns={"note": str})
        def quick_note(row: laceleaf.Row) -> dict[str, Any]:
            return {"note": f"note:{row['body']}", "cite": row.cite(quote="important finding")}

        with ThreadPoolExecutor(max_workers=2) as pool:
            bg = pool.submit(b.run, slow_ocr, over="pages", into="ocr", strict=True)
            assert bg_entered.wait(timeout=5.0)
            try:
                notes_rel = b.run(quick_note, over="docs", into="notes", strict=True)
                assert notes_rel.summary.processed == 1
                assert b.sql("SELECT note FROM notes").fetchall() == [("note:important finding alpha",)]
                cite_refs = b.sql("SELECT cite FROM notes").fetchone()[0]
                assert cite_refs and b.read(cite_refs[0]).quote == "important finding"
            finally:
                bg_release.set()
            bg_rel = bg.result(timeout=10.0)
            assert bg_rel.summary.processed == 4

        assert sorted(b.sql("SELECT id, ocr_text FROM ocr").fetchall()) == [
            (i, f"ocr:page body {i}") for i in range(1, 5)
        ]
        assert b.sql("SELECT note FROM notes").fetchall() == [("note:important finding alpha",)]


def test_cross_layer_saved_run_completes_during_background_subprocess(tmp_path: Path) -> None:
    """Cross-process: background subprocess holds `into='ocr'` open; another process completes
    a saved run into `into='notes'` before the background process is released."""
    bucket_dir = tmp_path / "bucket"
    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_table("pages", [{"id": 1, "text": "p1"}, {"id": 2, "text": "p2"}], key="id")
        b.add_table("docs", [{"id": 1, "body": "quick memo"}], key="id")

    ready_file = tmp_path / "bg_ready"
    release_file = tmp_path / "bg_release"
    script = tmp_path / "bg_worker.py"
    script.write_text(
        textwrap.dedent(
            """
            import sys, time
            from pathlib import Path
            import laceleaf

            bucket_dir, ready_path, release_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

            @laceleaf.tool(columns={"ocr_text": str})
            def slow_ocr(row):
                if row["id"] == 1:
                    ready_path.write_text("ready")
                    deadline = time.monotonic() + 15.0
                    while not release_path.exists():
                        if time.monotonic() > deadline:
                            raise TimeoutError("release file not created")
                        time.sleep(0.02)
                return {"ocr_text": f"ocr:{row['text']}"}

            with laceleaf.open(bucket_dir) as b:
                s = b.run(slow_ocr, over="pages", into="ocr", strict=True).summary
                print(f"DONE {s.processed}", flush=True)
            """
        )
    )
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen(
        [sys.executable, str(script), str(bucket_dir), str(ready_file), str(release_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        import time

        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, "background worker never entered unit 1"
            time.sleep(0.02)

        @laceleaf.tool(columns={"note": str})
        def quick_note(row: laceleaf.Row) -> dict[str, Any]:
            return {"note": f"note:{row['body']}"}

        with laceleaf.open(bucket_dir, lock_timeout=0.0) as b:
            rel = b.run(quick_note, over="docs", into="notes", strict=True)
            assert rel.summary.processed == 1
            assert b.sql("SELECT note FROM notes").fetchall() == [("note:quick memo",)]

            # Same-layer non-priority contender with lock_timeout=0 must still fail with bucket_busy.
            with pytest.raises(LaceleafError) as busy:
                b.run(quick_note, over="docs", into="ocr", strict=True)
            assert busy.value.code == "bucket_busy"
    finally:
        release_file.write_text("go")
        out, err = proc.communicate(timeout=15)
    assert proc.returncode == 0, (out, err)
    assert "DONE 2" in out

    with laceleaf.open(bucket_dir) as b:
        assert sorted(b.sql("SELECT id, ocr_text FROM ocr").fetchall()) == [(1, "ocr:p1"), (2, "ocr:p2")]
        assert b.sql("SELECT note FROM notes").fetchall() == [("note:quick memo",)]


def test_accept_changes_on_other_layer_and_whole_bucket_lock_semantics(tmp_path: Path) -> None:
    """`accept_changes('other')` succeeds while `ocr` layer lock is held, same-layer fails with
    `bucket_busy`, and whole-bucket `catalog.worker_lock()` still blocks every layer."""
    with laceleaf.open(tmp_path / "bucket", create=True, lock_timeout=0.0) as b:
        b.add_table("items", [{"id": 1, "val": "v1"}], key="id")

        @laceleaf.tool(columns={"out": str})
        def tag(row: laceleaf.Row) -> dict[str, Any]:
            return {"out": f"tag:{row['val']}"}

        b.run(tag, over="items", into="other", strict=True)
        # Bump source version so `other` has an out-of-date unit eligible for accept_changes.
        b.add_table("items", [{"id": 1, "val": "v2"}], key="id")

        # Holding per-layer lock on `ocr` allows `accept_changes('other')`, but blocks `ocr` (case-insensitively).
        with b.catalog.worker_lock(layer="ocr"):
            with pytest.raises(LaceleafError) as same_busy, b.catalog.worker_lock(layer="OCR", timeout=0.0):
                pass
            assert same_busy.value.code == "bucket_busy"

            summary = b.accept_changes("other")
            assert summary.accepted == 1

            # Whole-bucket lock is blocked while any per-layer lock is held.
            with pytest.raises(LaceleafError) as whole_busy, b.catalog.worker_lock(timeout=0.0):
                pass
            assert whole_busy.value.code == "bucket_busy"

        # Whole-bucket lock blocks any per-layer lock and any saved run.
        with b.catalog.worker_lock():
            with pytest.raises(LaceleafError) as layer_busy, b.catalog.worker_lock(layer="other", timeout=0.0):
                pass
            assert layer_busy.value.code == "bucket_busy"

            with pytest.raises(LaceleafError) as run_busy:
                b.run(tag, over="items", into="third", strict=True)
            assert run_busy.value.code == "bucket_busy"


def _wait_until(predicate: Any, *, timeout: float = 10.0, msg: str = "condition timed out") -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, msg
        time.sleep(0.01)


def _page_ref_map(b: laceleaf.Bucket, collection: str = "pdfs") -> dict[int, str]:
    rows = b.pages(collection).project("page, unit_ref").fetchall()
    return {int(p): str(r) for p, r in rows}


@pytest.mark.parametrize("parallel", [1, 2])
def test_same_layer_priority_preemption_in_process(tmp_path: Path, parallel: int) -> None:
    """Foreground `priority=True` on pages [8, 9] preempts an active background OCR run
    at the next unit boundary (both `parallel=1` and `parallel=2`), flushes immediately so
    pages 8-9 are readable BEFORE pages 3..7 run, and makes 0 duplicate tool calls."""
    pdf_path = make_pdf(tmp_path / "doc.pdf", [f"Body of page {i}" for i in range(1, 11)])
    with laceleaf.open(tmp_path / "bucket", create=True, lock_timeout=0.0) as b:
        b.add_files("pdfs", [pdf_path])
        ref_by_page = _page_ref_map(b)

        call_order: list[int] = []
        order_lock = threading.Lock()
        initial_started = threading.Barrier(parallel) if parallel > 1 else None
        bg_entered = threading.Event()
        bg_release = threading.Event()
        bg_continue = threading.Event()

        @laceleaf.tool(columns={"ocr_text": str}, name="fake_ocr")
        def fake_ocr(page: laceleaf.Page) -> dict[str, Any]:
            p = int(page.number)
            with order_lock:
                call_order.append(p)
            if p <= parallel:
                if initial_started is not None:
                    initial_started.wait(timeout=10.0)
                bg_entered.set()
                assert bg_release.wait(timeout=10.0)
            elif p not in (8, 9):
                assert bg_continue.wait(timeout=10.0)
            return {"ocr_text": f"ocr:{page.text()}"}

        with ThreadPoolExecutor(max_workers=2) as pool:
            bg = pool.submit(
                b.pages("pdfs").order("page").run, fake_ocr, into="page_text_ocr", parallel=parallel, strict=True
            )
            assert bg_entered.wait(timeout=5.0)
            try:
                fg = pool.submit(
                    b.pages("pdfs").filter("page IN (8, 9)").order("page").run,
                    fake_ocr,
                    into="page_text_ocr",
                    priority=True,
                    strict=True,
                )
                _wait_until(
                    lambda: set(b.catalog.list_priority_units("page_text_ocr")) == {ref_by_page[8], ref_by_page[9]},
                    msg="foreground priority units never queued",
                )
                bg_release.set()
                fg_rel = fg.result(timeout=10.0)
                assert fg_rel.summary.processed == 0
                assert fg_rel.summary.reused == 2

                # Pages 8 and 9 must already be committed and readable BEFORE pages 3..7 are allowed to run.
                readable = dict(b.sql("SELECT page, ocr_text FROM page_text_ocr").fetchall())
                assert readable[8] == "ocr:Body of page 8"
                assert readable[9] == "ocr:Body of page 9"
                for later in range(3, 8):
                    assert later not in readable
            finally:
                bg_release.set()
                bg_continue.set()
            bg_rel = bg.result(timeout=10.0)
            assert bg_rel.summary.processed == 10

        assert len(call_order) == 10
        assert sorted(call_order) == list(range(1, 11))
        assert set(call_order[:parallel]) == set(range(1, parallel + 1))
        if parallel == 1:
            assert call_order[1:3] == [8, 9]
        else:
            assert set(call_order[parallel : parallel + 2]) == {8, 9}
        assert b.catalog.list_priority_units("page_text_ocr") == []


def test_same_layer_priority_preemption_cross_process(tmp_path: Path) -> None:
    """Cross-process priority preemption: foreground process prioritizes pages [8, 9] while a
    background subprocess is running OCR into `page_text_ocr`, reads them before pages 3..7 finish,
    and executes 0 duplicate calls."""
    bucket_dir = tmp_path / "bucket"
    pdf_path = make_pdf(tmp_path / "doc.pdf", [f"CrossProc page {i}" for i in range(1, 11)])
    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_files("pdfs", [pdf_path])
        ref_by_page = _page_ref_map(b)

    ready_file = tmp_path / "ready"
    release_file = tmp_path / "release"
    continue_file = tmp_path / "continue"
    order_log = tmp_path / "order.log"
    script = tmp_path / "bg_ocr.py"
    script.write_text(
        textwrap.dedent(
            """
            import sys, time
            from pathlib import Path
            import laceleaf

            bucket_dir = Path(sys.argv[1])
            ready_p, release_p, cont_p, log_p = [Path(a) for a in sys.argv[2:6]]

            def wait_file(p: Path) -> None:
                deadline = time.monotonic() + 20.0
                while not p.exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"timed out waiting for {p}")
                    time.sleep(0.01)

            @laceleaf.tool(columns={"ocr_text": str}, name="xproc_ocr", version="1")
            def xproc_ocr(page: laceleaf.Page):
                p = int(page.number)
                with log_p.open("a", encoding="utf-8") as fh:
                    fh.write(f"{p}\\n")
                if p == 1:
                    ready_p.write_text("ready")
                    wait_file(release_p)
                elif p not in (8, 9):
                    wait_file(cont_p)
                return {"ocr_text": f"ocr:{page.text()}"}

            with laceleaf.open(bucket_dir) as b:
                s = b.pages("pdfs").order("page").run(xproc_ocr, into="page_text_ocr", strict=True).summary
                print(f"BG_DONE {s.processed}", flush=True)
            """
        )
    )
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen(
        [sys.executable, str(script), str(bucket_dir), str(ready_file), str(release_file), str(continue_file), str(order_log)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        _wait_until(lambda: ready_file.exists(), msg="subprocess never reached page 1")

        @laceleaf.tool(columns={"ocr_text": str}, name="xproc_ocr", version="1")
        def xproc_ocr(page: laceleaf.Page) -> dict[str, Any]:
            return {"ocr_text": f"ocr:{page.text()}"}

        with laceleaf.open(bucket_dir, lock_timeout=0.0) as b, ThreadPoolExecutor(max_workers=1) as pool:
            fg = pool.submit(
                b.pages("pdfs").filter("page IN (8, 9)").order("page").run,
                xproc_ocr,
                into="page_text_ocr",
                priority=True,
                strict=True,
            )
            _wait_until(
                lambda: set(b.catalog.list_priority_units("page_text_ocr")) == {ref_by_page[8], ref_by_page[9]},
                msg="cross-process priority queue not populated",
            )
            release_file.write_text("go")
            fg_rel = fg.result(timeout=15.0)
            assert fg_rel.summary.processed == 0
            assert fg_rel.summary.reused == 2

            readable = dict(b.sql("SELECT page, ocr_text FROM page_text_ocr").fetchall())
            assert readable[8] == "ocr:CrossProc page 8"
            assert readable[9] == "ocr:CrossProc page 9"
            for later in range(3, 8):
                assert later not in readable
    finally:
        release_file.write_text("go")
        continue_file.write_text("go")
        out, err = proc.communicate(timeout=20)

    assert proc.returncode == 0, (out, err)
    assert "BG_DONE 10" in out
    logged_order = [int(line) for line in order_log.read_text().splitlines() if line.strip()]
    assert len(logged_order) == 10
    assert logged_order[:3] == [1, 8, 9]
    assert sorted(logged_order) == list(range(1, 11))


def test_priority_overlap_with_already_completed_background_page(tmp_path: Path) -> None:
    """When background already finished page 2 (still buffered before flush) and pauses on page 3,
    foreground prioritizing [2, 8] triggers 0 duplicate calls and receives both pages immediately."""
    pdf_path = make_pdf(tmp_path / "doc.pdf", [f"Overlap page {i}" for i in range(1, 11)])
    with laceleaf.open(tmp_path / "bucket", create=True, lock_timeout=0.0) as b:
        b.add_files("pdfs", [pdf_path])
        ref_by_page = _page_ref_map(b)

        calls: list[int] = []
        paused_on_3 = threading.Event()
        release_3 = threading.Event()
        release_rest = threading.Event()

        @laceleaf.tool(columns={"ocr_text": str}, name="overlap_ocr")
        def overlap_ocr(page: laceleaf.Page) -> dict[str, Any]:
            p = int(page.number)
            calls.append(p)
            if p == 3:
                paused_on_3.set()
                assert release_3.wait(timeout=10.0)
            elif p > 3 and p != 8:
                assert release_rest.wait(timeout=10.0)
            return {"ocr_text": f"ocr:{page.text()}"}

        with ThreadPoolExecutor(max_workers=2) as pool:
            bg = pool.submit(b.pages("pdfs").order("page").run, overlap_ocr, into="page_text_ocr", strict=True)
            assert paused_on_3.wait(timeout=5.0)
            try:
                fg = pool.submit(
                    b.pages("pdfs").filter("page IN (2, 8)").order("page").run,
                    overlap_ocr,
                    into="page_text_ocr",
                    priority=True,
                    strict=True,
                )
                _wait_until(
                    lambda: ref_by_page[8] in b.catalog.list_priority_units("page_text_ocr"),
                    msg="priority ref for page 8 not queued",
                )
                release_3.set()
                fg_rel = fg.result(timeout=10.0)
                assert fg_rel.summary.processed == 0
                assert fg_rel.summary.reused == 2

                readable = dict(b.sql("SELECT page, ocr_text FROM page_text_ocr").fetchall())
                assert readable[2] == "ocr:Overlap page 2"
                assert readable[8] == "ocr:Overlap page 8"
            finally:
                release_3.set()
                release_rest.set()
            bg_rel = bg.result(timeout=10.0)
            assert bg_rel.summary.processed == 10

        assert len(calls) == 10
        assert calls[:4] == [1, 2, 3, 8]
        assert sorted(calls) == list(range(1, 11))


def test_source_pdf_replacement_while_page_is_waiting(tmp_path: Path) -> None:
    """#10581: Replacing `b.pdf` via `sync_folder` while background OCR is running on the prior
    revision drops stale pre-replacement `b.pdf` results cleanly, preserves unchanged `a.pdf` pages,
    and lets foreground `priority=True` publish the replacement `b.pdf` pages without corruption."""
    folder = tmp_path / "docs"
    folder.mkdir()
    make_pdf(folder / "a.pdf", ["A old p1", "A old p2"])
    make_pdf(folder / "b.pdf", ["B old p1", "B old p2"])

    with laceleaf.open(tmp_path / "bucket", create=True, lock_timeout=0.0) as b:
        b.sync_folder("pdfs", folder)

        bg_entered = threading.Event()
        bg_release = threading.Event()

        @laceleaf.tool(columns={"ocr_text": str}, name="replace_ocr")
        def replace_ocr(page: laceleaf.Page) -> dict[str, Any]:
            if page.file == "a.pdf" and int(page.number) == 1:
                bg_entered.set()
                assert bg_release.wait(timeout=10.0)
            return {"ocr_text": f"ocr:{page.text()}"}

        with ThreadPoolExecutor(max_workers=2) as pool:
            bg = pool.submit(b.pages("pdfs").run, replace_ocr, into="page_text_ocr", strict=True)
            assert bg_entered.wait(timeout=5.0)
            try:
                # Replace b.pdf while background OCR is paused on a.pdf page 1.
                make_pdf(folder / "b.pdf", ["B NEW p1", "B NEW p2"])
                sync_summary = b.sync_folder("pdfs", folder).summary
                assert sync_summary.changed == 1

                fg = pool.submit(
                    b.pages("pdfs").filter("file = 'b.pdf'").run,
                    replace_ocr,
                    into="page_text_ocr",
                    priority=True,
                    strict=True,
                )
                _wait_until(
                    lambda: len(b.catalog.list_priority_units("page_text_ocr")) == 2,
                    msg="new b.pdf page refs not queued",
                )
                bg_release.set()
                bg_rel = bg.result(timeout=10.0)
                fg_rel = fg.result(timeout=10.0)
            finally:
                bg_release.set()

        # Background dropped stale pre-replacement b.pdf pages and kept unchanged a.pdf pages.
        assert bg_rel.summary.dropped == 2
        assert fg_rel.summary.processed == 2

        rows = sorted(b.sql("SELECT file, page, ocr_text FROM page_text_ocr").fetchall())
        assert rows == [
            ("a.pdf", 1, "ocr:A old p1"),
            ("a.pdf", 2, "ocr:A old p2"),
            ("b.pdf", 1, "ocr:B NEW p1"),
            ("b.pdf", 2, "ocr:B NEW p2"),
        ]
        assert b.catalog.list_priority_units("page_text_ocr") == []


def test_priority_timeout_cleans_up_queue_and_validates_arguments(tmp_path: Path) -> None:
    """When foreground `priority=True` times out (`lock_timeout`), its `priority_queue` entries are
    removed cleanly, background continues in normal order, whole-bucket lock still raises `bucket_busy`,
    and non-boolean `priority` raises `invalid_argument`."""
    pdf_path = make_pdf(tmp_path / "doc.pdf", [f"Timeout page {i}" for i in range(1, 7)])
    bucket_dir = tmp_path / "bucket"
    with laceleaf.open(bucket_dir, create=True, lock_timeout=0.0) as b:
        b.add_files("pdfs", [pdf_path])

        @laceleaf.tool(columns={"ocr_text": str}, name="timeout_ocr")
        def timeout_ocr(page: laceleaf.Page) -> dict[str, Any]:
            return {"ocr_text": f"ocr:{page.text()}"}

        with pytest.raises(LaceleafError) as bad_arg:
            b.pages("pdfs").run(timeout_ocr, into="page_text_ocr", priority="yes")  # type: ignore[arg-type]
        assert bad_arg.value.code == "invalid_argument"

        # Whole-bucket worker_lock still blocks priority=True with bucket_busy when lock_timeout=0.
        with b.catalog.worker_lock():
            with pytest.raises(LaceleafError) as whole_busy:
                b.pages("pdfs").run(timeout_ocr, into="page_text_ocr", priority=True)
            assert whole_busy.value.code == "bucket_busy"

        bg_entered = threading.Event()
        bg_release = threading.Event()
        calls: list[int] = []

        @laceleaf.tool(columns={"ocr_text": str}, name="timeout_ocr")
        def slow_first(page: laceleaf.Page) -> dict[str, Any]:
            p = int(page.number)
            calls.append(p)
            if p == 1:
                bg_entered.set()
                assert bg_release.wait(timeout=10.0)
            return {"ocr_text": f"ocr:{page.text()}"}

        with ThreadPoolExecutor(max_workers=1) as pool:
            bg = pool.submit(b.pages("pdfs").run, slow_first, into="page_text_ocr", strict=True)
            assert bg_entered.wait(timeout=5.0)
            try:
                with laceleaf.open(bucket_dir, lock_timeout=0.15) as b_fg:
                    t0 = time.monotonic()
                    with pytest.raises(LaceleafError) as timed_out:
                        b_fg.pages("pdfs").filter("page IN (5, 6)").run(
                            timeout_ocr, into="page_text_ocr", priority=True, strict=True
                        )
                    assert timed_out.value.code == "bucket_busy"
                    assert time.monotonic() - t0 >= 0.15
                # Priority entries must have been cleaned up on timeout before background resumes.
                assert b.catalog.list_priority_units("page_text_ocr") == []
            finally:
                bg_release.set()
            bg_rel = bg.result(timeout=10.0)
            assert bg_rel.summary.processed == 6

        assert calls == [1, 2, 3, 4, 5, 6]


def test_parallel_priority_dispatches_and_publishes_while_head_is_held(tmp_path: Path) -> None:
    """With `parallel=2`, holding page 1 while releasing only page 2 must still let worker 2
    dispatch, finish, and publish prioritized pages `[8, 9]` before page 1 is released."""
    pdf_path = make_pdf(tmp_path / "doc.pdf", [f"Parallel head page {i}" for i in range(1, 10)])
    with laceleaf.open(tmp_path / "bucket", create=True, lock_timeout=0.0) as b:
        b.add_files("pdfs", [pdf_path])

        page1_entered = threading.Event()
        page2_entered = threading.Event()
        release_page1 = threading.Event()
        release_page2 = threading.Event()
        call_order: list[int] = []
        order_lock = threading.Lock()

        @laceleaf.tool(columns={"ocr_text": str}, name="parallel_head_ocr")
        def parallel_head_ocr(page: laceleaf.Page) -> dict[str, Any]:
            p = int(page.number)
            with order_lock:
                call_order.append(p)
            if p == 1:
                page1_entered.set()
                assert release_page1.wait(timeout=10.0)
            elif p == 2:
                page2_entered.set()
                assert release_page2.wait(timeout=10.0)
            return {"ocr_text": f"ocr:{page.text()}"}

        with ThreadPoolExecutor(max_workers=2) as pool:
            bg = pool.submit(
                b.pages("pdfs").run,
                parallel_head_ocr,
                into="page_text_ocr",
                parallel=2,
                strict=True,
            )
            assert page1_entered.wait(timeout=5.0)
            assert page2_entered.wait(timeout=5.0)
            try:
                fg = pool.submit(
                    b.pages("pdfs").filter("page IN (8, 9)").run,
                    parallel_head_ocr,
                    into="page_text_ocr",
                    priority=True,
                    strict=True,
                )
                _wait_until(
                    lambda: len(b.catalog.list_priority_units("page_text_ocr")) == 2,
                    msg="priority pages not enqueued",
                )
                # Release ONLY page 2; page 1 remains held while worker 2 runs and publishes [8, 9].
                release_page2.set()
                fg_rel = fg.result(timeout=5.0)
                assert fg_rel.summary.processed == 0
                assert fg_rel.summary.reused == 2
                rows_while_head_held = sorted(
                    b.sql("SELECT page, ocr_text FROM page_text_ocr WHERE page IN (8, 9)").fetchall()
                )
                assert rows_while_head_held == [
                    (8, "ocr:Parallel head page 8"),
                    (9, "ocr:Parallel head page 9"),
                ]
                assert not release_page1.is_set()
                assert not bg.done()
            finally:
                release_page2.set()
                release_page1.set()
            bg_rel = bg.result(timeout=10.0)
            assert bg_rel.summary.processed == 9

        assert len(call_order) == 9
        assert sorted(call_order) == list(range(1, 10))
        assert set(call_order[:2]) == {1, 2}
        assert call_order[2:4] == [8, 9]


def test_parallel_slow_head_does_not_stall_idle_worker(tmp_path: Path) -> None:
    """In an ordinary `parallel=2` run, holding page 1 must not stall worker 2: worker 2 keeps
    executing pages 2..6 up to the `4 * parallel` buffer before page 1 is released."""
    pdf_path = make_pdf(tmp_path / "doc.pdf", [f"Slow head page {i}" for i in range(1, 7)])
    with laceleaf.open(tmp_path / "bucket", create=True, lock_timeout=0.0) as b:
        b.add_files("pdfs", [pdf_path])

        page1_entered = threading.Event()
        release_page1 = threading.Event()
        finished: set[int] = set()
        fin_lock = threading.Lock()

        @laceleaf.tool(columns={"ocr_text": str}, name="slow_head_ocr")
        def slow_head_ocr(page: laceleaf.Page) -> dict[str, Any]:
            p = int(page.number)
            if p == 1:
                page1_entered.set()
                assert release_page1.wait(timeout=10.0)
            with fin_lock:
                finished.add(p)
            return {"ocr_text": f"ocr:{page.text()}"}

        with ThreadPoolExecutor(max_workers=1) as pool:
            bg = pool.submit(
                b.pages("pdfs").run,
                slow_head_ocr,
                into="page_text_ocr",
                parallel=2,
                strict=True,
            )
            assert page1_entered.wait(timeout=5.0)
            try:
                _wait_until(
                    lambda: {2, 3, 4, 5, 6}.issubset(finished),
                    timeout=5.0,
                    msg="worker 2 stalled behind slow page 1",
                )
                assert 1 not in finished
            finally:
                release_page1.set()
            bg_rel = bg.result(timeout=10.0)
            assert bg_rel.summary.processed == 6


def test_parallel_priority_wakes_idle_worker_under_backpressure(tmp_path: Path) -> None:
    """Even after a slow page 1 lets worker 2 fill the `4 * parallel` buffer (pages 2..8),
    a newly enqueued priority request for pages `[9, 10]` wakes worker 2 and publishes before
    page 1 finishes."""
    pdf_path = make_pdf(tmp_path / "doc.pdf", [f"Backpressure page {i}" for i in range(1, 11)])
    with laceleaf.open(tmp_path / "bucket", create=True, lock_timeout=0.0) as b:
        b.add_files("pdfs", [pdf_path])

        page1_entered = threading.Event()
        release_page1 = threading.Event()
        finished: set[int] = set()
        fin_lock = threading.Lock()

        @laceleaf.tool(columns={"ocr_text": str}, name="bp_ocr")
        def bp_ocr(page: laceleaf.Page) -> dict[str, Any]:
            p = int(page.number)
            if p == 1:
                page1_entered.set()
                assert release_page1.wait(timeout=10.0)
            with fin_lock:
                finished.add(p)
            return {"ocr_text": f"ocr:{page.text()}"}

        with ThreadPoolExecutor(max_workers=2) as pool:
            bg = pool.submit(
                b.pages("pdfs").run,
                bp_ocr,
                into="page_text_ocr",
                parallel=2,
                strict=True,
            )
            assert page1_entered.wait(timeout=5.0)
            try:
                # Wait until worker 2 fills the 4*parallel=8 queue (1 held + 7 completed = 8).
                _wait_until(
                    lambda: len(finished) == 7,
                    timeout=5.0,
                    msg="worker 2 did not fill backpressure buffer",
                )
                remaining = sorted(set(range(2, 11)) - finished)
                assert len(remaining) == 2

                fg = pool.submit(
                    b.pages("pdfs").filter(f"page IN ({remaining[0]}, {remaining[1]})").run,
                    bp_ocr,
                    into="page_text_ocr",
                    priority=True,
                    strict=True,
                )
                fg_rel = fg.result(timeout=5.0)
                assert fg_rel.summary.processed == 0
                assert fg_rel.summary.reused == 2
                rows = sorted(
                    b.sql(
                        f"SELECT page, ocr_text FROM page_text_ocr WHERE page IN ({remaining[0]}, {remaining[1]})"
                    ).fetchall()
                )
                assert rows == [
                    (remaining[0], f"ocr:Backpressure page {remaining[0]}"),
                    (remaining[1], f"ocr:Backpressure page {remaining[1]}"),
                ]
                assert not release_page1.is_set()
            finally:
                release_page1.set()
            bg_rel = bg.result(timeout=10.0)
            assert bg_rel.summary.processed == 10
