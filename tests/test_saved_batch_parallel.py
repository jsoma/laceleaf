"""Saved `batch=` and `parallel=` runs: one call per batch, a failed batch split down to its bad unit, Stop and
strict, results saved per unit in selection order, reuse, side inputs, and grouped selection tools."""
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pytest

import laceleaf

WAIT = 5.0


def _items(b, n):
    b.add_table("items", pa.table({"id": list(range(n)), "label": [f"item-{i}" for i in range(n)]}), key="id")
    return dict(b.sql("SELECT id, unit_ref FROM items").fetchall())


def test_batch_of_three_over_seven_units_makes_three_calls_and_saves_each_units_rows(b):
    _items(b, 7)
    sizes = []

    @laceleaf.tool(columns={"val": int})
    def double(batch):
        sizes.append(len(batch))
        return [u.result(val=u["id"] * 2) for u in batch if u["id"] != 3]

    s = b["items"].order("id").run(double, into="out", batch=3).summary
    assert sizes == [3, 3, 1]
    assert (s.with_results, s.nothing_found, s.failed) == (6, 1, 0)
    assert b.sql("SELECT id, val FROM out ORDER BY id").fetchall() == [(i, i * 2) for i in range(7) if i != 3]
    states = dict(b.sql("SELECT i.id, s.state FROM out_status s JOIN items i ON i.unit_ref = s.unit_ref").fetchall())
    assert states == {i: ("nothing_found" if i == 3 else "done") for i in range(7)}


def test_a_failing_unit_is_split_out_of_its_batch_and_fails_alone(b):
    refs = _items(b, 6)
    sizes = []

    @laceleaf.tool(columns={"val": int})
    def picky(batch):
        sizes.append(len(batch))
        if any(u["id"] == 4 for u in batch):
            raise ValueError("bad unit 4")
        return [u.result(val=u["id"]) for u in batch]

    s = b["items"].order("id").run(picky, into="out", batch=6).summary
    assert sizes == [6, 3, 3, 1, 2, 1, 1]
    assert (s.with_results, s.failed) == (5, 1)
    assert [ref for ref, _ in s.failures] == [refs[4]]
    assert b.sql("SELECT id FROM out ORDER BY id").fetchall() == [(i,) for i in (0, 1, 2, 3, 5)]
    state, message = b.sql("SELECT state, message FROM out_status WHERE unit_ref = ?", [refs[4]]).fetchone()
    assert state == "failed" and "bad unit 4" in message


@pytest.mark.parametrize("parallel", [1, 2])
def test_stop_ends_the_run_and_keeps_finished_batches(b, parallel):
    _items(b, 6)
    calls = []
    lock = threading.Lock()
    stopping = threading.Event()

    @laceleaf.tool(columns={"val": int})
    def quota(batch):
        ids = [u["id"] for u in batch]
        with lock:
            calls.append(ids)
        if ids[0] != 0:
            stopping.set()
            raise laceleaf.Stop("quota hit")
        if parallel > 1:   # finish after the Stop has closed admission, so no call replaces this one
            assert stopping.wait(WAIT)
            time.sleep(0.2)
        return [u.result(val=u["id"]) for u in batch]

    s = b["items"].order("id").run(quota, into="out", batch=2, parallel=parallel).summary
    assert any("quota hit" in n for n in s.notices)
    assert [0, 1] in calls and [4, 5] not in calls
    assert b.sql("SELECT id FROM out ORDER BY id").fetchall() == [(0,), (1,)]
    assert s.failed == 0


@pytest.mark.parametrize("parallel", [1, 3])
def test_strict_raises_at_the_first_failure_naming_its_unit(b, parallel):
    refs = _items(b, 6)

    @laceleaf.tool(columns={"val": int})
    def strict_tool(batch):
        if any(u["id"] == 3 for u in batch):
            raise ValueError("strict poison")
        return [u.result(val=u["id"]) for u in batch]

    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["items"].order("id").run(strict_tool, into="out", batch=2, parallel=parallel, strict=True)
    assert refs[3] in str(exc.value) and "strict poison" in str(exc.value)
    saved = {i for i, in b.sql("SELECT id FROM out").fetchall()} if "out" in b.names() else set()
    # Nothing at or after the failing unit is saved. Serially, the earlier batch always ran; in parallel, a batch
    # whose call had not started when the failure closed the gate is skipped, which is how strict stops paid calls.
    assert saved <= {0, 1, 2}
    if parallel == 1:
        assert {0, 1} <= saved


def test_parallel_calls_finishing_out_of_order_are_saved_in_selection_order(b):
    _items(b, 6)
    finished = {i: threading.Event() for i in range(6)}
    order = []
    lock = threading.Lock()

    @laceleaf.tool(columns={"val": int})
    def backwards(row):
        i = row["id"]
        if i in (0, 1):   # the first two wait for the third: the last of the first window finishes first
            assert finished[i + 1].wait(WAIT)
        with lock:
            order.append(i)
        finished[i].set()
        return {"val": i * 10} if i != 5 else []

    s = b["items"].order("id").run(backwards, into="out", parallel=3).summary
    assert order.index(2) < order.index(1) < order.index(0)
    assert (s.processed, s.with_results, s.nothing_found, s.failed, s.reused) == (6, 5, 1, 0, 0)
    saved = b.sql("SELECT id, val FROM out ORDER BY CAST(regexp_extract(unit_ref, ':(\\d+)', 1) AS BIGINT)").fetchall()
    assert saved == [(i, i * 10) for i in range(5)]


@pytest.mark.parametrize(("batch", "parallel"), [(3, 1), (None, 3), (2, 2)])
def test_a_rerun_reuses_every_unit_and_makes_no_call(b, batch, parallel):
    _items(b, 7)
    calls = []

    @laceleaf.tool(columns={"val": int})
    def tool_fn(arg):
        calls.append(1)
        units = arg if batch else [arg]
        out = [u.result(val=u["id"]) for u in units]
        return out if batch else out[0]

    first = b["items"].run(tool_fn, into="out", batch=batch, parallel=parallel).summary
    assert first.with_results == 7
    calls.clear()
    again = b["items"].run(tool_fn, into="out", batch=batch, parallel=parallel).summary
    assert calls == []
    assert (again.reused, again.processed, again.failed) == (7, 0, 0)


def test_using_and_reference_reach_each_unit_of_a_batch(b):
    _items(b, 5)
    b.add_table("mult", pa.table({"k": [1], "m": [10]}), key="k")
    b.add_table("names", pa.table({"nid": list(range(5)), "name": [f"n{i}" for i in range(5)]}), key="nid")

    @laceleaf.tool(columns={"base": int})
    def stage1(row):
        return {"base": row["id"] + 1, "cite": row.cite(row["label"], field="label")}

    @laceleaf.tool(columns={"scaled": int, "name": str})
    def stage2(batch, names):
        m = batch.reference["mult"].project("m").fetchall()[0][0]
        out = []
        for u, rows in zip(batch, names, strict=True):
            (name,) = rows
            used = u.using["s1"][0]
            out.append(u.result(scaled=used["base"] * m, name=name["name"], cite=[used["cite"], name.cite(field="name")]))
        return out

    assert b.run(stage1, over="items", into="s1").summary.with_results == 5
    s = b.run(stage2, over="items", into="s2", using=["s1"], reference={"mult": None, "names": ("id", "nid")},
              batch=2).summary
    assert (s.with_results, s.failed) == (5, 0)
    assert b.sql("SELECT i.id, s.scaled, s.name FROM s2 s JOIN items i ON i.unit_ref = s.input_unit_ref "
                 "ORDER BY i.id").fetchall() == [(i, (i + 1) * 10, f"n{i}") for i in range(5)]
    quotes = sorted(b.read(c).quote for c, in b.sql("SELECT cite FROM s2_evidence").fetchall())
    assert quotes == sorted([f"item-{i}" for i in range(5)] + [f"n{i}" for i in range(5)])


def test_a_grouped_selection_tool_runs_its_groups_in_parallel(b):
    b.add_table("people", pa.table({"id": [1, 2, 3, 4, 5], "region": ["NY", "TX", "NY", "WA", "TX"]}), key="id")
    threads = set()
    lock = threading.Lock()

    @laceleaf.tool(input="selection", columns={"n": int})
    def count(group):
        with lock:
            threads.add(threading.get_ident())
        if group.keys["region"] == "WA":
            raise ValueError("no WA")
        return {"n": len(group)}

    s = b["people"].per("region").run(count, into="counts", parallel=3).summary
    assert (s.with_results, s.failed) == (2, 1)
    assert b.sql("SELECT region, n FROM counts ORDER BY region").fetchall() == [("NY", 2), ("TX", 2)]
    assert b.sql("SELECT region FROM counts_status WHERE state = 'failed'").fetchall() != []
    again = b["people"].per("region").run(count, into="counts", parallel=3).summary
    assert (again.reused, again.failed) == (2, 1)


# Codex review #8524: a main-thread Ctrl-C while three calls are in flight keeps all three results.
def test_ctrl_c_during_parallel_calls(b):
    b.add_table("items", [{"id": n} for n in range(8)], key="id")
    started = []
    gate = threading.Barrier(4, timeout=6)
    release = threading.Event()
    def interrupt():
        gate.wait()
        os.kill(os.getpid(), signal.SIGINT)
        release.set()
    def tool(row):
        started.append(row["id"])
        gate.wait()
        assert release.wait(6)
        return {"v": row["id"]}
    helper = threading.Thread(target=interrupt)
    helper.start()
    with pytest.raises(KeyboardInterrupt):
        b.run(tool, over="items", into="out", columns={"v":int}, parallel=3)
    helper.join(6)
    with laceleaf.open(b.path) as reopened:
        assert sorted(started) == sorted(x for x, in reopened.sql("SELECT v FROM out").fetchall())
    assert len(started) == 3


# Codex review #8535: an interrupt between starting a call and queueing it keeps every finished call.
def test_interrupt_after_submission_keeps_returned_results(b, monkeypatch):
    b.add_table("items", [{"id": n} for n in range(6)], key="id")
    finished = []
    release = threading.Event()
    real_submit = ThreadPoolExecutor.submit
    submitted = []
    def submit(pool, fn, *args, **kwargs):
        future = real_submit(pool, fn, *args, **kwargs)
        submitted.append(future)
        if len(submitted) == 3:
            release.set()
            for f in submitted:
                f.result(timeout=5)
            raise KeyboardInterrupt
        return future
    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit)
    def tool(row):
        assert release.wait(5)
        finished.append(row["id"])
        return {"v": row["id"]}
    with pytest.raises(KeyboardInterrupt):
        b.run(tool, over="items", into="out", columns={"v":int}, parallel=3)
    saved = [v for v, in b.sql("SELECT v FROM out").fetchall()]
    assert sorted(saved) == sorted(finished)


# Codex review #8535: a side-input run that stops at once reports no reruns, only units that ran count.
def test_saved_side_rerun_counts_after_stop(b):
    b.add_table("items", [{"id": i} for i in range(6)], key="id")
    b.add_table("rates", [{"k":1}], key="k")
    @laceleaf.tool(columns={"v": int}, name="calc", version=1)
    def calc(row):
        return {"v": row["id"]}
    @laceleaf.tool(columns={"v": int}, name="calc", version=2)
    def stop(row):
        raise laceleaf.Stop("end")
    kw = dict(over="items", into="out", reference=["rates"], batch=None, parallel=2)
    assert b.run(calc, **kw).summary.processed == 6
    result = b.run(stop, **kw).summary
    assert result.processed == 0
    assert sum(result.rerun.values()) == 0, result.rerun


def test_run_core_batch_bisect_shared_stop_and_parallel_token_usage(tmp_path):
    from laceleaf.core.engine import Core
    from laceleaf.pipeline.calls import run as run_core_run
    from laceleaf.storage.sqlite import SQLiteCatalog
    from laceleaf.units import Unit

    core = Core(SQLiteCatalog(tmp_path / "catalog"), tmp_path)
    core.write_keyed("items", [{"id": 1}, {"id": 2}, {"id": 3}], keys=["id"])

    def _unit_handle(ref: str) -> Unit:
        u = Unit.__new__(Unit)
        u.ref = ref
        return u

    @laceleaf.tool(columns={"v": int}, version=1)
    def dummy(row):
        return {"v": row["id"]}

    # 1. Batch tool with per-unit usage (including a nothing_found unit) + shared/unattributed usage.
    def invoke_per_unit(rows, sides):
        laceleaf.report_usage("embed/shared", tokens_in=5)
        out = []
        for r in rows:
            laceleaf.report_usage("llm/a", tokens_in=r["id"] * 10, tokens_out=r["id"], unit=_unit_handle(r["unit_ref"]))
            out.append([] if r["id"] == 2 else [{"v": r["id"] * 2}])
        return out

    s1 = run_core_run(core, dummy, over="items", into="batched_usage", batch=3, invoke_batch=invoke_per_unit)
    assert (s1.with_results, s1.nothing_found, s1.failed) == (2, 1, 0)
    assert s1.usage == {
        "embed/shared": {"tokens_in": 5},
        "llm/a": {"tokens_in": 60, "tokens_out": 6},
    }
    status1 = sorted(
        (r["tokens_in"], r["tokens_out"], r["model"])
        for r in core.query_rows("SELECT tokens_in, tokens_out, model FROM batched_usage_status")
    )
    assert status1 == [(10, 1, "llm/a"), (20, 2, "llm/a"), (30, 3, "llm/a")]

    # 2. Batch tool with ONLY shared/unattributed usage: run total only, status rows remain NULL.
    def invoke_shared_only(rows, sides):
        laceleaf.report_usage("embed/only", tokens_in=11, tokens_out=1)
        return [[{"v": r["id"]}] for r in rows]

    s2 = run_core_run(core, dummy, over="items", into="shared_only", batch=3, invoke_batch=invoke_shared_only)
    assert s2.usage == {"embed/only": {"tokens_in": 11, "tokens_out": 1}}
    assert {
        (r["tokens_in"], r["tokens_out"], r["model"])
        for r in core.query_rows("SELECT tokens_in, tokens_out, model FROM shared_only_status")
    } == {(None, None, None)}

    # 3. Bisected batch keeps usage from failed batch call + retried sub-batches (both succeeded and failed leaves).
    core.write_keyed("pair", [{"id": 1}, {"id": 2}], keys=["id"])
    pair_refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM pair")}
    calls: list[int] = []

    def invoke_bisect(rows, sides):
        calls.append(len(rows))
        laceleaf.report_usage("shared/bisect", tokens_in=3)
        for r in rows:
            laceleaf.report_usage("llm/bisect", tokens_in=10, tokens_out=2, unit=_unit_handle(r["unit_ref"]))
        if len(rows) > 1 or rows[0]["id"] == 2:
            raise RuntimeError("split or poison")
        return [[{"v": rows[0]["id"]}]]

    s3 = run_core_run(core, dummy, over="pair", into="bisected", batch=2, strict=False, invoke_batch=invoke_bisect)
    assert calls == [2, 1, 1]
    assert (s3.with_results, s3.failed) == (1, 1)
    assert s3.usage == {
        "shared/bisect": {"tokens_in": 9},
        "llm/bisect": {"tokens_in": 40, "tokens_out": 8},
    }
    bisect_status = {
        r["unit_ref"]: (r["state"], r["tokens_in"], r["tokens_out"], r["model"])
        for r in core.query_rows("SELECT unit_ref, state, tokens_in, tokens_out, model FROM bisected_status")
    }
    assert bisect_status == {
        pair_refs[1]: ("done", 20, 4, "llm/bisect"),
        pair_refs[2]: ("failed", 20, 4, "llm/bisect"),
    }

    # 4. Stop in a batch counts shared + per-unit usage once and writes 0 status rows.
    def invoke_stop(rows, sides):
        laceleaf.report_usage("demo/stop", tokens_in=100)
        for r in rows:
            laceleaf.report_usage("demo/stop", tokens_in=1, unit=_unit_handle(r["unit_ref"]))
        raise laceleaf.Stop("quota")

    s4 = run_core_run(core, dummy, over="pair", into="stopped_batch", batch=2, strict=False, invoke_batch=invoke_stop)
    assert s4.processed == 0
    assert s4.usage == {"demo/stop": {"tokens_in": 102}}
    assert core.query_rows("SELECT * FROM stopped_batch_status") == []

    # 5. Parallel single-unit calls aggregate usage across worker threads cleanly.
    @laceleaf.tool(columns={"v": int}, version=1)
    def par_usage(row):
        laceleaf.report_usage("llm/par", tokens_in=row["id"] * 5, tokens_out=1)
        return {"v": row["id"]}

    s5 = run_core_run(core, par_usage, over="items", into="par_usage_out", parallel=3)
    assert s5.processed == 3
    assert s5.usage == {"llm/par": {"tokens_in": 30, "tokens_out": 3}}
    par_status = sorted(
        (r["tokens_in"], r["tokens_out"], r["model"])
        for r in core.query_rows("SELECT tokens_in, tokens_out, model FROM par_usage_out_status")
    )
    assert par_status == [(5, 1, "llm/par"), (10, 1, "llm/par"), (15, 1, "llm/par")]
