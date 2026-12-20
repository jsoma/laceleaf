"""Wave 3 Build 3: Recursive batch bisection on failed `batch=` calls."""
from __future__ import annotations

import threading
from typing import Any

import pyarrow as pa
import pytest

import laceleaf
from laceleaf.errors import LaceleafError


def _make_items(b: laceleaf.Bucket, n: int = 8) -> dict[int, str]:
    b.add_table(
        "items",
        pa.table({"id": list(range(n)), "label": [f"item-{i}" for i in range(n)]}),
        key="id",
    )
    return {int(row_id): str(ref) for row_id, ref in b.sql("SELECT id, unit_ref FROM items ORDER BY id").fetchall()}


def test_single_poison_unit_in_batch_of_8_bisects_and_rerun_reuses_healthy(b: laceleaf.Bucket) -> None:
    refs = _make_items(b, 8)
    call_sizes: list[int] = []

    @laceleaf.tool(columns={"val": int})
    def process(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        call_sizes.append(len(batch))
        if any(u["id"] == 5 for u in batch):
            raise ValueError("poison row 5")
        return [u.result(val=u["id"] * 10) for u in batch]

    s1 = b["items"].order("id").run(process, into="out", batch=8).summary
    assert call_sizes == [8, 4, 4, 2, 1, 1, 2]
    assert (s1.processed, s1.with_results, s1.nothing_found, s1.failed) == (8, 7, 0, 1)
    assert len(s1.failures) == 1
    assert s1.failures[0][0] == refs[5]
    assert "poison row 5" in s1.failures[0][1]

    rows = b.sql("SELECT id, val FROM out ORDER BY id").fetchall()
    assert rows == [(i, i * 10) for i in range(8) if i != 5]

    status = dict(b.sql("SELECT unit_ref, (state, message) FROM out_status").fetchall())
    assert status[refs[5]][0] == "failed"
    assert "poison row 5" in str(status[refs[5]][1])
    for i in range(8):
        if i != 5:
            assert status[refs[i]][0] == "done"

    # Rerun reuses all 7 healthy units and only retries row 5.
    call_sizes.clear()
    s2 = b["items"].order("id").run(process, into="out", batch=8).summary
    assert call_sizes == [1]
    assert (s2.reused, s2.processed, s2.with_results, s2.failed) == (7, 1, 0, 1)


def test_two_poison_units_in_different_halves_isolated_cleanly(b: laceleaf.Bucket) -> None:
    refs = _make_items(b, 8)

    @laceleaf.tool(columns={"val": int})
    def process(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        for bad in (1, 6):
            if any(u["id"] == bad for u in batch):
                raise ValueError(f"poison-{bad}")
        return [u.result(val=u["id"] + 1) for u in batch]

    s = b["items"].order("id").run(process, into="out", batch=8).summary
    assert (s.processed, s.with_results, s.failed) == (8, 6, 2)
    failed_refs = {ref: msg for ref, msg in s.failures}
    assert set(failed_refs) == {refs[1], refs[6]}
    assert "poison-1" in failed_refs[refs[1]]
    assert "poison-6" in failed_refs[refs[6]]
    assert b.sql("SELECT id, val FROM out ORDER BY id").fetchall() == [
        (i, i + 1) for i in range(8) if i not in (1, 6)
    ]


def test_batch_size_limit_bisects_until_all_units_succeed(b: laceleaf.Bucket) -> None:
    _make_items(b, 8)
    call_sizes: list[int] = []

    @laceleaf.tool(columns={"val": int})
    def size_limited(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        call_sizes.append(len(batch))
        if len(batch) > 2:
            raise RuntimeError("payload too large")
        return [u.result(val=u["id"] * 3) for u in batch]

    s = b["items"].order("id").run(size_limited, into="out", batch=8).summary
    assert call_sizes == [8, 4, 2, 2, 4, 2, 2]
    assert (s.processed, s.with_results, s.failed) == (8, 8, 0)
    assert b.sql("SELECT id, val FROM out ORDER BY id").fetchall() == [(i, i * 3) for i in range(8)]


def test_parallel_saved_batch_split_with_reference_is_thread_safe(b: laceleaf.Bucket) -> None:
    refs = _make_items(b, 16)
    b.add_table("mult", pa.table({"k": [1], "factor": [10]}), key="k")
    lock = threading.Lock()
    seen_threads: set[int] = set()

    @laceleaf.tool(columns={"scaled": int})
    def scale_batch(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        with lock:
            seen_threads.add(threading.get_ident())
        factor = batch.reference["mult"].project("factor").fetchall()[0][0]
        if any(u["id"] in (3, 13) for u in batch):
            raise ValueError("bad batch member")
        return [u.result(scaled=u["id"] * factor) for u in batch]

    s = b["items"].order("id").run(scale_batch, into="scaled", reference=["mult"], batch=8, parallel=2).summary
    assert (s.processed, s.with_results, s.failed) == (16, 14, 2)
    assert {ref for ref, _ in s.failures} == {refs[3], refs[13]}
    assert b.sql("SELECT id, scaled FROM scaled ORDER BY id").fetchall() == [
        (i, i * 10) for i in range(16) if i not in (3, 13)
    ]

    # Rerun reuses all 14 healthy units.
    s2 = b["items"].order("id").run(scale_batch, into="scaled", reference=["mult"], batch=8, parallel=2).summary
    assert (s2.reused, s2.processed, s2.failed) == (14, 2, 2)


@pytest.mark.parametrize("parallel", [1, 2])
def test_unsaved_batch_split_returns_healthy_rows_and_reuses_cache(b: laceleaf.Bucket, parallel: int) -> None:
    refs = _make_items(b, 8)
    calls: list[list[int]] = []
    lock = threading.Lock()

    @laceleaf.tool(columns={"val": int})
    def process(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        ids = [u["id"] for u in batch]
        with lock:
            calls.append(ids)
        if 5 in ids:
            raise ValueError("unsaved poison")
        return [u.result(val=u["id"] * 2) for u in batch]

    res = b["items"].order("id").run(process, batch=8, parallel=parallel)
    assert (res.summary.processed, res.summary.with_results, res.summary.failed) == (8, 7, 1)
    assert len(res.failures) == 1
    assert res.failures[0][0] == refs[5]
    assert "unsaved poison" in res.failures[0][1]
    assert [(r["id"], r["val"]) for r in res] == [(i, i * 2) for i in range(8) if i != 5]

    # Second unsaved run reuses the 7 healthy units from the session cache.
    calls.clear()
    res2 = b["items"].order("id").run(process, batch=8, parallel=parallel)
    assert (res2.summary.reused, res2.summary.processed, res2.summary.failed) == (7, 1, 1)
    assert calls == [[5]]
    assert [(r["id"], r["val"]) for r in res2] == [(i, i * 2) for i in range(8) if i != 5]


@pytest.mark.parametrize("parallel", [1, 2])
@pytest.mark.parametrize("saved", [True, False])
def test_stop_inside_root_batch_never_bisects(b: laceleaf.Bucket, parallel: int, saved: bool) -> None:
    _make_items(b, 8)
    calls: list[list[int]] = []

    @laceleaf.tool(columns={"val": int})
    def stop_root(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        calls.append([u["id"] for u in batch])
        raise laceleaf.Stop("quota hit")

    into = "out_stop_root" if saved else None
    res = b["items"].order("id").run(stop_root, into=into, batch=8, parallel=parallel)
    assert calls == [list(range(8))]
    assert (res.summary.processed, res.summary.with_results, res.summary.failed) == (0, 0, 0)
    assert any("quota hit" in n for n in res.summary.notices)


@pytest.mark.parametrize("parallel", [1, 2])
@pytest.mark.parametrize("saved", [True, False])
def test_stop_inside_left_half_of_bisected_batch_skips_right_half(
    b: laceleaf.Bucket, parallel: int, saved: bool
) -> None:
    _make_items(b, 8)
    calls: list[list[int]] = []

    @laceleaf.tool(columns={"val": int})
    def stop_left(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        ids = [u["id"] for u in batch]
        calls.append(ids)
        if len(ids) == 8:
            raise ValueError("trigger split")
        if ids == [0, 1, 2, 3]:
            raise laceleaf.Stop("stop in left half")
        return [u.result(val=u["id"]) for u in batch]

    into = "out_stop_left" if saved else None
    res = b["items"].order("id").run(stop_left, into=into, batch=8, parallel=parallel)
    assert calls == [list(range(8)), [0, 1, 2, 3]]
    assert (res.summary.processed, res.summary.with_results, res.summary.failed) == (0, 0, 0)
    assert any("stop in left half" in n for n in res.summary.notices)


@pytest.mark.parametrize("parallel", [1, 2])
def test_strict_mode_isolates_exact_failing_unit_and_stops_early(b: laceleaf.Bucket, parallel: int) -> None:
    refs = _make_items(b, 8)
    calls_saved: list[list[int]] = []

    @laceleaf.tool(columns={"val": int})
    def fail_row_5(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        ids = [u["id"] for u in batch]
        calls_saved.append(ids)
        if 5 in ids:
            raise ValueError("strict poison 5")
        return [u.result(val=u["id"] * 10) for u in batch]

    with pytest.raises(LaceleafError) as exc_s:
        b["items"].order("id").run(fail_row_5, into="strict_out", batch=8, parallel=parallel, strict=True)
    assert refs[5] in str(exc_s.value)
    assert refs[0] not in str(exc_s.value)
    assert "strict poison 5" in str(exc_s.value)
    # Right sibling [6, 7] must NOT run after index 5 fails in strict mode.
    assert [6, 7] not in calls_saved
    assert b.sql("SELECT id, val FROM strict_out ORDER BY id").fetchall() == [(i, i * 10) for i in range(5)]

    # Same behavior for unsaved strict run.
    calls_unsaved: list[list[int]] = []

    @laceleaf.tool(columns={"val": int})
    def fail_row_5_mem(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        ids = [u["id"] for u in batch]
        calls_unsaved.append(ids)
        if 5 in ids:
            raise ValueError("strict mem poison 5")
        return [u.result(val=u["id"] * 10) for u in batch]

    with pytest.raises(LaceleafError) as exc_m:
        b["items"].order("id").run(fail_row_5_mem, batch=8, parallel=parallel, strict=True)
    assert refs[5] in str(exc_m.value)
    assert refs[0] not in str(exc_m.value)
    assert "strict mem poison 5" in str(exc_m.value)
    assert [6, 7] not in calls_unsaved
    # Completed rows 0..4 survive in the unsaved session cache.
    calls_unsaved.clear()
    reused_mem = b["items"].filter("id < 5").order("id").run(fail_row_5_mem, batch=8, parallel=parallel, strict=True)
    assert (reused_mem.summary.reused, reused_mem.summary.processed) == (5, 0)
    assert calls_unsaved == []


@pytest.mark.parametrize("parallel", [1, 2])
def test_interrupt_in_right_half_preserves_left_half_saved(b: laceleaf.Bucket, parallel: int) -> None:
    _make_items(b, 8)
    calls: list[list[int]] = []
    state = {"interrupt_right": True}

    @laceleaf.tool(columns={"val": int})
    def split_then_interrupt(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        ids = [u["id"] for u in batch]
        calls.append(ids)
        if state["interrupt_right"]:
            if len(ids) == 8:
                raise ValueError("trigger split")
            if ids == [4, 5, 6, 7]:
                raise KeyboardInterrupt("ctrl-c in right half")
        return [u.result(val=u["id"] * 10) for u in batch]

    with pytest.raises(KeyboardInterrupt):
        b["items"].order("id").run(split_then_interrupt, into="out_kb", batch=8, parallel=parallel)

    assert calls == [list(range(8)), [0, 1, 2, 3], [4, 5, 6, 7]]
    assert b.sql("SELECT id, val FROM out_kb ORDER BY id").fetchall() == [(i, i * 10) for i in range(4)]

    # Rerun skips 0..3 and only executes 4..7.
    state["interrupt_right"] = False
    calls.clear()
    s2 = b["items"].order("id").run(split_then_interrupt, into="out_kb", batch=8, parallel=parallel).summary
    assert calls == [[4, 5, 6, 7]]
    assert (s2.reused, s2.processed, s2.with_results, s2.failed) == (4, 4, 4, 0)
    assert b.sql("SELECT id, val FROM out_kb ORDER BY id").fetchall() == [(i, i * 10) for i in range(8)]


@pytest.mark.parametrize("parallel", [1, 2])
def test_interrupt_in_right_half_preserves_left_half_unsaved_cache(b: laceleaf.Bucket, parallel: int) -> None:
    _make_items(b, 8)
    calls: list[list[int]] = []
    state = {"interrupt_right": True}

    @laceleaf.tool(columns={"val": int})
    def split_then_interrupt_mem(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        ids = [u["id"] for u in batch]
        calls.append(ids)
        if state["interrupt_right"]:
            if len(ids) == 8:
                raise ValueError("trigger split")
            if ids == [4, 5, 6, 7]:
                raise KeyboardInterrupt("ctrl-c in right half")
        return [u.result(val=u["id"] * 10) for u in batch]

    with pytest.raises(KeyboardInterrupt):
        b["items"].order("id").run(split_then_interrupt_mem, batch=8, parallel=parallel)

    assert calls == [list(range(8)), [0, 1, 2, 3], [4, 5, 6, 7]]

    # Rerun reuses 0..3 from session cache without re-invoking them.
    state["interrupt_right"] = False
    calls.clear()
    res2 = b["items"].order("id").run(split_then_interrupt_mem, batch=8, parallel=parallel)
    assert calls == [[4, 5, 6, 7]]
    assert (res2.summary.reused, res2.summary.processed, res2.summary.with_results, res2.summary.failed) == (4, 4, 4, 0)
    assert [(r["id"], r["val"]) for r in res2] == [(i, i * 10) for i in range(8)]


@pytest.mark.parametrize("parallel", [1, 2])
@pytest.mark.parametrize("saved", [True, False])
def test_stop_in_right_half_preserves_left_half_saved_and_unsaved(
    b: laceleaf.Bucket, parallel: int, saved: bool
) -> None:
    _make_items(b, 8)
    calls: list[list[int]] = []
    state = {"stop_right": True}

    @laceleaf.tool(columns={"val": int})
    def split_then_stop(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        ids = [u["id"] for u in batch]
        calls.append(ids)
        if state["stop_right"]:
            if len(ids) == 8:
                raise ValueError("trigger split")
            if ids == [4, 5, 6, 7]:
                raise laceleaf.Stop("stop in right half")
        return [u.result(val=u["id"] * 10) for u in batch]

    into = "out_stop_right" if saved else None
    r1 = b["items"].order("id").run(split_then_stop, into=into, batch=8, parallel=parallel)
    assert calls == [list(range(8)), [0, 1, 2, 3], [4, 5, 6, 7]]
    assert (r1.summary.processed, r1.summary.with_results, r1.summary.failed) == (4, 4, 0)
    assert any("stop in right half" in n for n in r1.summary.notices)

    state["stop_right"] = False
    calls.clear()
    r2 = b["items"].order("id").run(split_then_stop, into=into, batch=8, parallel=parallel)
    assert calls == [[4, 5, 6, 7]]
    assert (r2.summary.reused, r2.summary.processed, r2.summary.with_results, r2.summary.failed) == (4, 4, 4, 0)


def test_healthy_batch_makes_strictly_one_call(b: laceleaf.Bucket) -> None:
    _make_items(b, 8)
    calls = 0

    @laceleaf.tool(columns={"val": int})
    def healthy(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        return [u.result(val=u["id"]) for u in batch]

    s = b["items"].order("id").run(healthy, into="out", batch=8).summary
    assert calls == 1
    assert (s.processed, s.with_results, s.failed) == (8, 8, 0)


def test_batch_split_preserves_nothing_found_and_isolates_group_by_unit_error(b: laceleaf.Bucket) -> None:
    refs = _make_items(b, 8)

    @laceleaf.tool(columns={"val": int})
    def sparse_with_bad_item(batch: laceleaf.Batch) -> list[Any]:
        out: list[Any] = []
        for u in batch:
            if u["id"] == 5:
                out.append("not-a-dict")   # triggers group_by_unit invalid_result
            elif u["id"] % 2 == 0:
                out.append(u.result(val=u["id"]))
        return out

    s = b["items"].order("id").run(sparse_with_bad_item, into="sparse_out", batch=8).summary
    assert (s.processed, s.with_results, s.nothing_found, s.failed) == (8, 4, 3, 1)
    assert s.failures[0][0] == refs[5]
    assert b.sql("SELECT id, val FROM sparse_out ORDER BY id").fetchall() == [(0, 0), (2, 2), (4, 4), (6, 6)]

    # Rerun reuses both with_results (4) and nothing_found (3).
    s2 = b["items"].order("id").run(sparse_with_bad_item, into="sparse_out", batch=8).summary
    assert (s2.reused, s2.processed, s2.failed) == (7, 1, 1)
