"""Calls at the same time and their order: `parallel=N`, Stop, two runs writing one layer, and a priority request."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError

WAIT = 5.0


def test_parallel_parity_across_batch_using_reference_pages_and_documents(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", [f"Page {i} text" for i in range(1, 7)])

    def run_all(path, parallel):
        with laceleaf.open(path, create=True) as b:
            b.add_table("items", pa.table({"id": list(range(1, 9)), "label": [f"item-{i}" for i in range(1, 9)]}), key="id")
            b.add_table("mult", pa.table({"k": [1], "m": [10]}), key="k")
            b.add_files("pdfs", [pdf])

            @laceleaf.tool(columns={"base": int})
            def stage1(row):
                return {"base": row["id"], "cite": row.cite(row["label"], field="label")}

            @laceleaf.tool(columns={"scaled": int})
            def stage2(batch):
                m = batch.reference["mult"].project("m").fetchall()[0][0]
                return [u.result(scaled=u.using["s1"][0]["base"] * m, cite=u.using["s1"][0]["cite"]) for u in batch]

            @laceleaf.tool(columns={"txt": str, "doc": laceleaf.Document})
            def read_pages(page):
                return {"txt": page.text(), "doc": page.new_document(b"\x89PNG\r\n\x1a\n" + page.text().encode(), name=f"p{page.number}.png")}

            s1 = b.run(stage1, over="items", into="s1", parallel=parallel).summary
            assert s1.with_results == 8 and s1.failed == 0
            s2 = b.run(stage2, over="items", into="s2", using=["s1"], reference=["mult"], batch=3, parallel=parallel).summary
            assert s2.with_results == 8 and s2.failed == 0
            sp = b.run(read_pages, over=b.pages("pdfs"), into="pgs", parallel=parallel).summary
            assert sp.with_results == 6 and sp.failed == 0

            return (
                b.sql("SELECT input_unit_ref, unit_ref, scaled, cite FROM s2 ORDER BY input_unit_ref").fetchall(),
                b.sql("SELECT input_unit_ref, unit_ref, txt, doc FROM pgs ORDER BY input_unit_ref").fetchall(),
                b.sql("SELECT unit_ref, state FROM s2_status ORDER BY unit_ref").fetchall(),
            )

    serial, par = run_all(tmp_path / "serial", 1), run_all(tmp_path / "par", 4)
    assert serial == par and len(serial[0]) == 8 and len(serial[1]) == 6


def test_parallel_bounded_overlap_and_stop_drains_inflight(b):
    b.add_table("t", pa.table({"id": list(range(1, 13))}), key="id")
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "started": 0}
    barrier = threading.Barrier(3, timeout=WAIT)
    stopping = threading.Event()

    @laceleaf.tool(columns={"v": int})
    def tool(row):
        with lock:
            state["started"] += 1
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            nth = state["started"]
        try:
            if nth <= 3:
                barrier.wait()
            if nth == 1:
                stopping.set()
                raise laceleaf.Stop("quota")
            assert stopping.wait(WAIT)
            time.sleep(0.1)  # let Stop close admission before siblings return
            return {"v": row["id"]}
        finally:
            with lock:
                state["active"] -= 1

    s = b.run(tool, over="t", into="out", parallel=3).summary
    assert state["peak"] == 3 and state["active"] == 0
    assert state["started"] == 3  # Stop closed admission before any replacement started
    assert s.processed == 2 and any("quota" in n for n in s.notices)
    assert b.sql("SELECT count(*) FROM out").fetchone()[0] == 2


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2"])
def test_invalid_parallel_refused(b, bad):
    b.add_table("t", pa.table({"id": [1]}), key="id")
    for call in (b.plan, b.run):
        with pytest.raises(laceleaf.LaceleafError) as e:
            call(lambda r: {"v": 1}, over="t", into="out", columns={"v": int}, parallel=bad)
        assert e.value.code == "invalid_argument"
    whole = laceleaf.tool(columns={"v": int}, input="selection")(lambda sel: [{"v": len(sel)}])
    with pytest.raises(laceleaf.LaceleafError) as e:   # a selection tool takes everything in its call: no batch=
        b.run(whole, over="t", into="out", batch=2)
    assert e.value.code == "invalid_argument"


def test_shared_handle_writer_lock_timeout_and_unblock_on_release(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "shared", create=True, lock_timeout=0.2) as b:
        b.add_table("seed", [{"id": 1}], key="id")
        entered = threading.Event()
        release = threading.Event()

        @laceleaf.tool(columns={"v": int})
        def hold_writer(row: laceleaf.Row) -> dict[str, Any]:
            entered.set()
            assert release.wait(timeout=5.0)
            return {"v": row["id"]}

        @laceleaf.tool(columns={"v": int})
        def quick_writer(row: laceleaf.Row) -> dict[str, Any]:
            return {"v": row["id"] * 10}

        with ThreadPoolExecutor(max_workers=2) as pool:
            # 1. While thread 1 holds the per-layer lock past lock_timeout, a contender on the SAME layer
            # gets bucket_busy after >= 0.2s, while an independent layer completes concurrently.
            holder = pool.submit(b.run, hold_writer, over="seed", into="held1", strict=True)
            assert entered.wait(timeout=3.0)
            try:
                other = pool.submit(b.run, quick_writer, over="seed", into="contender1", strict=True).result(timeout=3.0)
                assert other.summary.processed == 1
                assert b.sql("SELECT v FROM contender1").fetchall() == [(10,)]

                start = time.monotonic()
                with pytest.raises(LaceleafError) as busy:
                    pool.submit(b.run, quick_writer, over="seed", into="held1", strict=True).result(timeout=3.0)
                assert busy.value.code == "bucket_busy"
                assert time.monotonic() - start >= 0.2
            finally:
                release.set()
                holder.result(timeout=3.0)

    # 2. When thread 1 releases the layer lock before lock_timeout expires, a waiting same-layer
    # contender unblocks and succeeds.
    with laceleaf.open(tmp_path / "shared", lock_timeout=5.0) as b, ThreadPoolExecutor(max_workers=2) as pool:
        entered.clear()
        release.clear()
        holder2 = pool.submit(b.run, hold_writer, over="seed", into="held2", strict=True)
        assert entered.wait(timeout=3.0)
        pending = pool.submit(b.run, quick_writer, over="seed", into="held2", strict=True)
        with pytest.raises(TimeoutError):
            pending.result(timeout=0.04)
        release.set()
        holder2.result(timeout=3.0)
        pending.result(timeout=3.0)
        assert b.sql("SELECT v FROM held2").fetchall() == [(10,)]


def test_priority_queued_during_a_call_runs_next(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("items", [{"id": i} for i in (1, 2, 3, 4)], key="id")
        ref_by_id = {int(i): str(r) for i, r in b.sql("SELECT id, unit_ref FROM items").fetchall()}
        call_order: list[int] = []

        @laceleaf.tool(columns={"v": int}, name="ordered")
        def ordered(row: dict[str, Any]) -> dict[str, Any]:
            call_order.append(int(row["id"]))
            if row["id"] == 1:
                # A foreground caller queues row 4 while row 1 runs; row 1 then returns at once.
                b.catalog.prioritize_units("out", [ref_by_id[4]])
            return {"v": int(row["id"])}

        summary = b.run(ordered, over="items", into="out", parallel=1).summary

        assert summary.processed == 4
        assert call_order == [1, 4, 2, 3]
        assert b.catalog.list_priority_units("out") == []


def test_priority_list_sees_every_writer_after_it_is_reused(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b, laceleaf.open(tmp_path / "b") as other:
        assert b.catalog.list_priority_units("out") == []
        assert b.catalog.list_priority_units("out") == []   # reused: nothing committed in between
        other.catalog.prioritize_units("out", ["items:2.0"])
        assert b.catalog.list_priority_units("out") == ["items:2.0"]
        b.catalog.prioritize_units("out", ["items:1.0"])
        assert b.catalog.list_priority_units("out") == ["items:2.0", "items:1.0"]
        other.catalog.clear_priority_units("out", ["items:2.0"])
        assert b.catalog.list_priority_units("out") == ["items:1.0"]
        assert other.catalog.list_priority_units("OUT") == ["items:1.0"]
