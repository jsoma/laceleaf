"""Failed units: what `strict=True` stops and keeps, how summaries report failures, and values a column cannot hold."""
from __future__ import annotations

import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

import laceleaf
from laceleaf.errors import LaceleafError


def test_saved_and_unsaved_summaries_report_failures_alike(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("items", [{"id": "1"}, {"id": "2"}], key="id")

    @laceleaf.tool(columns={"v": str})
    def maybe_fail(row: laceleaf.Row) -> dict[str, Any]:
        if row["id"] == "2":
            raise ValueError("boom on 2")
        return {"v": "ok"}

    saved = b["items"].run(maybe_fail, into="out")
    mem = b["items"].run(maybe_fail, reuse=False)   # both run 2 units: neither reuses the other's results

    # Both saved Relation and unsaved Preview expose `.summary` with identical core fields.
    for obj in (mem, saved):
        s = obj.summary
        assert s.processed == 2
        assert s.with_results == 1
        assert s.failed == 1
        assert len(s.failures) == 1
        assert "boom on 2" in s.failures[0][1]
        with pytest.raises(LaceleafError) as exc_rf:
            s.raise_for_failures()
        assert "boom on 2" in str(exc_rf.value)
    b.close()


def test_strict_serial_preserves_completed_and_stops_new_work(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("items", [{"id": str(i)} for i in range(1, 5)], key="id")

    # Saved strict run: unit 1 succeeds and survives in bucket; unit 2 fails; units 3 & 4 never start.
    called_saved: list[str] = []

    @laceleaf.tool(columns={"v": str})
    def fail_on_2(row: laceleaf.Row) -> dict[str, Any]:
        called_saved.append(row["id"])
        if row["id"] == "2":
            raise ValueError("bad row 2")
        return {"v": f"ok-{row['id']}"}

    with pytest.raises(LaceleafError) as exc_s:
        b["items"].order("id").run(fail_on_2, into="saved_strict", strict=True)
    assert "bad row 2" in str(exc_s.value)
    assert called_saved == ["1", "2"]
    assert b.sql("SELECT id, v FROM saved_strict").fetchall() == [("1", "ok-1")]
    states = dict(b.sql("SELECT unit_ref, state FROM saved_strict_status").fetchall())
    assert list(states.values()).count("done") == 1
    assert list(states.values()).count("failed") == 1
    assert len(states) == 2

    # Unsaved strict run: unit 1 survives in session cache; units 3 & 4 never start.
    called_unsaved: list[str] = []

    @laceleaf.tool(columns={"v": str})
    def fail_on_2_mem(row: laceleaf.Row) -> dict[str, Any]:
        called_unsaved.append(row["id"])
        if row["id"] == "2":
            raise ValueError("mem boom 2")
        return {"v": f"ok-{row['id']}"}

    with pytest.raises(LaceleafError) as exc_m:
        b["items"].order("id").run(fail_on_2_mem, strict=True)
    assert "mem boom 2" in str(exc_m.value)
    assert called_unsaved == ["1", "2"]

    # Re-running unsaved on unit 1 alone reuses the cached result from the partial strict run.
    called_unsaved.clear()
    res1 = b["items"].filter("id = '1'").run(fail_on_2_mem, strict=True)
    assert res1.summary.reused == 1
    assert res1.summary.processed == 0
    assert called_unsaved == []
    b.close()


def test_strict_parallel_stops_submitting_and_keeps_completed(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("items", [{"id": str(i)} for i in range(1, 7)], key="id")

    lock = threading.Lock()
    started: list[str] = []
    both_in_flight = threading.Barrier(2, timeout=5.0)

    @laceleaf.tool(columns={"v": str})
    def par_fail(row: laceleaf.Row) -> dict[str, Any]:
        with lock:
            started.append(row["id"])
        if row["id"] in ("1", "2"):
            both_in_flight.wait()
        if row["id"] == "2":
            raise RuntimeError("fast failure")
        time.sleep(0.05)
        return {"v": row["id"]}

    with pytest.raises(LaceleafError) as exc_p:
        b["items"].order("id").run(par_fail, into="par_out", parallel=2, strict=True)
    assert "fast failure" in str(exc_p.value)
    # With parallel=2 and units 1 & 2 in flight when unit 2 fails, units 3..6 must not start.
    assert sorted(started) == ["1", "2"]
    # Unit 1 completed while in flight and survives in the saved layer.
    done_rows = b.sql("SELECT id FROM par_out").fetchall()
    assert done_rows == [("1",)]
    b.close()


def test_a_strict_selection_tool_raises_saved_and_unsaved(b: laceleaf.Bucket) -> None:
    b.add_table("payments", [{"id": "P-1"}], key="id")

    @laceleaf.tool(input="selection", columns={"v": str})
    def whole_boom(sel: laceleaf.Selection) -> list[dict[str, Any]]:
        raise ValueError("whole set failure")

    for into in ({"into": "out"}, {}):
        with pytest.raises(LaceleafError, match="whole set failure") as exc:
            b["payments"].run(whole_boom, strict=True, **into)
        assert exc.value.code == "tool_error"


def test_unsaved_strict_halts_on_unit0_read_error_and_nonstrict_preserves_error_order(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table(
        "docs",
        [{"id": i, "body": f"alpha{i:02d} beta{i:02d}"} for i in range(3)],
        key="id",
    )

    @laceleaf.tool(columns={"seq": int})
    def seed(r: laceleaf.Row) -> dict[str, Any]:
        return {
            "seq": r["id"],
            "cite": [
                r.cite(f"alpha{r['id']:02d}", field="body"),
                r.cite(f"beta{r['id']:02d}", field="body"),
            ],
        }

    b["docs"].run(seed, into="s1", strict=True)
    refs_by_seq: dict[int, tuple[str, str]] = {
        int(seq): (str(u_ref), str(cite))
        for seq, u_ref, cite in b.sql(
            "SELECT s.seq, e.result_ref, min(e.cite) "
            "FROM s1 s JOIN s1_evidence e ON e.result_ref = s.unit_ref "
            "GROUP BY s.seq, e.result_ref"
        ).fetchall()
    }
    cite_by_ref = {u_ref: cite for u_ref, cite in refs_by_seq.values()}
    (seq0_ref, seq0_cite), (seq1_ref, _) = refs_by_seq[0], refs_by_seq[1]
    real_core_read = b.core.read

    def fail_on_seq0_only(ref: str, *args: Any, **kwargs: Any) -> Any:
        if str(ref) == seq0_cite:
            raise RuntimeError("first-read")
        return real_core_read(ref, *args, **kwargs)

    called: list[int] = []
    unit0_done = threading.Event()

    @laceleaf.tool(columns={"seq": int})
    def reader(r: laceleaf.Row) -> dict[str, Any]:
        called.append(int(r["seq"]))
        if r["seq"] == 1:
            raise ValueError("second-tool")
        return {"seq": r["seq"], "cite": cite_by_ref[r.ref]}

    @laceleaf.tool(columns={"seq": int})
    def reader_par(r: laceleaf.Row) -> dict[str, Any]:
        called.append(int(r["seq"]))
        if r["seq"] == 0:
            unit0_done.set()
            return {"seq": r["seq"], "cite": cite_by_ref[r.ref]}
        if r["seq"] == 1:
            unit0_done.wait(timeout=2.0)
            time.sleep(0.02)
            raise ValueError("second-tool")
        return {"seq": r["seq"], "cite": cite_by_ref[r.ref]}

    monkeypatch.setattr(b.core, "read", fail_on_seq0_only)

    # 1. strict=True, parallel=1: unit 0 citation read failure halts before unit 1 is ever invoked.
    with pytest.raises(LaceleafError, match=r"RuntimeError: first-read") as exc:
        b["s1"].order("seq").run(reader, strict=True, reuse=False)
    assert exc.value.code == "tool_error"
    assert called == [0]

    # 2. strict=True, parallel=2: unit 0 read failure still becomes the raised strict error.
    called.clear()
    unit0_done.clear()
    with pytest.raises(LaceleafError, match=r"RuntimeError: first-read") as exc_par:
        b["s1"].order("seq").run(reader_par, strict=True, parallel=2, reuse=False)
    assert exc_par.value.code == "tool_error"
    assert 0 in called

    # 3. strict=False, parallel=1: unit 0 read failure is recorded BEFORE unit 1 tool exception; unit 2 still succeeds.
    called.clear()
    res = b["s1"].order("seq").run(reader, strict=False, reuse=False)
    assert called == [0, 1, 2]
    assert res.processed == 3 and res.with_results == 1 and len(res) == 1
    assert res[0]["seq"] == 2 and isinstance(res[0]["cite"][0], laceleaf.Citation)
    assert [ref for ref, _ in res.failures] == [seq0_ref, seq1_ref]
    assert "RuntimeError: first-read" in res.failures[0][1]
    assert "ValueError: second-tool" in res.failures[1][1]

    # 4. strict=False, parallel=1: unit 0 read failure is recorded BEFORE unit 1 normalize() failure.
    @laceleaf.tool(columns={"seq": int})
    def reader_bad_norm(r: laceleaf.Row) -> dict[str, Any]:
        if r["seq"] == 1:
            return {"seq": r["seq"], "cite": "forged:not-a-cite"}
        return {"seq": r["seq"], "cite": cite_by_ref[r.ref]}

    res_norm = b["s1"].order("seq").run(reader_bad_norm, strict=False, reuse=False)
    assert res_norm.processed == 3 and res_norm.with_results == 1 and len(res_norm) == 1
    assert [ref for ref, _ in res_norm.failures] == [seq0_ref, seq1_ref]
    assert "RuntimeError: first-read" in res_norm.failures[0][1]
    assert "LaceleafError" in res_norm.failures[1][1]


def test_an_invalid_value_fails_only_its_unit_and_the_rest_are_saved(b):
    b.add_table("items", pa.table({"id": [1, 2, 3]}), key="id")

    @laceleaf.tool(columns={"n": int})
    def mixed(row):
        return {"n": "1.0" if row["id"] == 2 else row["id"] * 10}

    summary = b.run(mixed, over="items", into="out").summary
    assert (summary.with_results, summary.failed) == (2, 1)
    assert sorted(r["n"] for r in b["out"].rows()) == [10, 30]
    failed = b.sql("SELECT unit_ref, message FROM out_status WHERE state = 'failed'").fetchall()
    assert len(failed) == 1 and failed[0][0] == "items:2.0" and "cannot hold '1.0'" in failed[0][1]


def test_saved_and_preview_runs_agree_on_a_value_that_would_be_truncated(b):
    b.add_table("items", pa.table({"id": [1]}), key="id")

    @laceleaf.tool(columns={"n": int})
    def truncating(row):
        return {"n": Decimal("2.5")}

    preview = b.run(truncating, over="items")
    saved = b.run(truncating, over="items", into="out").summary
    assert len(preview.failures) == 1 and saved.failed == 1
    assert b["out"].rows() == []
