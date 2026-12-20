"""A long run's commits rewrite each row a bounded number of times and keep every part list short."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

import laceleaf
from laceleaf.core.engine import MAX_PARTS, Core
from laceleaf.pipeline import calls as run_core

N = 2400
FLUSH = 4   # 600 commits: the old writer compacted the whole layer every 65 of them


def _tool(stop_at: int | None = None) -> Any:
    @laceleaf.tool(name="scaled", columns={"v": int, "doc": laceleaf.Document})
    def scaled(row: laceleaf.Row) -> dict[str, Any]:
        i = int(row["id"])
        if i == stop_at:
            raise laceleaf.Stop("budget cap")
        out: dict[str, Any] = {"v": i * 2, "cite": row.cite(str(row["label"]), field="label")}
        if i % 100 == 0:
            out["doc"] = row.new_document(b"\x89PNG\r\n\x1a\n" + str(i).encode(), name=f"d{i}.png")
        return out

    return scaled


def _lists(core: Core) -> dict[str, list[str]]:
    with core._read_rev() as rev:
        rel = rev.relations
        if "out" not in rel:
            return {}
        lists: dict[str, list[str]] = {"results": list(rel["out"].parts)}
        if "_status__out" in rel:
            lists["status"] = list(rel["_status__out"].parts)
        if "_laceleaf_citations" in rel:
            lists["cites"] = list(rel["_laceleaf_citations"].parts)
        if "_files__out.doc" in rel:
            lists["docs"] = list(rel["_files__out.doc"].parts)
        return lists


def _run(path: Path, monkeypatch: pytest.MonkeyPatch | None, stop_at: int | None = None) -> dict[str, Any]:
    """Run the tool over N rows. With `monkeypatch`, commit every FLUSH units and count what is written."""
    stats: dict[str, Any] = {"written": 0, "most_parts": 0}
    tracked_rels = {"out", "_status__out", "_laceleaf_citations", "_files__out.doc"}
    with laceleaf.open(path, create=True) as b:
        b.add_table("items", pa.table({"id": list(range(1, N + 1)), "label": [f"l{i}" for i in range(1, N + 1)]}), key="id")
        if monkeypatch is not None:
            real_run = run_core.run
            real_stage = Core._stage_and_promote
            real_tx = Core.transaction

            def small_flush_run(*args: Any, **kwargs: Any) -> Any:
                kwargs["flush_units"] = FLUSH
                return real_run(*args, **kwargs)

            def stage_and_promote(core: Core, rel_name: str, table: pa.Table) -> str:
                if rel_name in tracked_rels:
                    stats["written"] += table.num_rows
                return real_stage(core, rel_name, table)

            @contextmanager
            def counting_tx(core: Core) -> Any:
                with real_tx(core) as tx:
                    yield tx
                most = max((len(v) for v in _lists(core).values()), default=0)
                stats["most_parts"] = max(stats["most_parts"], most)

            monkeypatch.setattr(run_core, "run", small_flush_run)
            monkeypatch.setattr(Core, "_stage_and_promote", stage_and_promote)
            monkeypatch.setattr(Core, "transaction", counting_tx)
        try:
            b["items"].order("id").run(_tool(stop_at), into="out")
        finally:
            if monkeypatch is not None:
                monkeypatch.undo()
    with laceleaf.open(path) as b:
        stats["rows"] = sorted(b.sql("SELECT input_unit_ref, unit_ref, v, cite FROM out").fetchall())
        stats["evidence"] = sorted(b.sql("SELECT * FROM out_evidence").fetchall())
        stats["docs"] = sorted(b.sql('SELECT unit_ref, file, blob FROM "out.doc"').fetchall())
        stats["status"] = sorted(b.sql("SELECT unit_ref, state FROM out_status").fetchall())
        stats["quotes"] = [b.read(c).quote for _, _, _, c in stats["rows"][:: N // 12]]
        cites_row = b.sql("SELECT count(*) FROM citations").fetchone()
        cites = int(cites_row[0]) if cites_row is not None else 0
        stats["layer_rows"] = sum(len(stats[k]) for k in ("rows", "docs", "status")) + cites
        stats["final_parts"] = {k: len(v) for k, v in _lists(b.core).items()}
    return stats


@pytest.mark.slow
def test_long_run_rewrites_rows_linearly_and_keeps_parts_few(tmp_path, monkeypatch):
    small = _run(tmp_path / "small", monkeypatch)
    plain = _run(tmp_path / "plain", None)
    # Every unit and its result, citation and status row is written once by its flush, once by a mid-run merge
    # at most, and once by the compaction at the end: about three times the layer, never growing with N.
    assert small["written"] <= 3.5 * small["layer_rows"], (small["written"], small["layer_rows"])
    assert small["most_parts"] <= 2 * MAX_PARTS + 1, small["most_parts"]
    for key in ("rows", "evidence", "docs", "status", "quotes"):
        assert small[key] == plain[key], key
    assert len(small["rows"]) == N and len(small["docs"]) == N // 100


@pytest.mark.slow
def test_stopped_long_run_keeps_parts_few_and_reads_correctly(tmp_path, monkeypatch):
    stopped = _run(tmp_path / "stopped", monkeypatch, stop_at=N // 2 + 1)
    assert stopped["most_parts"] <= 2 * MAX_PARTS + 1, stopped["most_parts"]
    assert max(stopped["final_parts"].values()) <= MAX_PARTS, stopped["final_parts"]
    assert len(stopped["rows"]) == N // 2
    assert stopped["quotes"] == [f"l{int(v) // 2}" for _, _, v, _ in stopped["rows"][:: N // 12]]
