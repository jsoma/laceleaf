"""Tests for `RunProgress` and `on_progress=` callbacks across run and refresh entry points."""
from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf import LaceleafError, RunProgress, Stop
from laceleaf.pipeline import calls


@pytest.fixture
def commit_every_128(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests watch rows become visible mid-run, so they need commits smaller than the 135-row tables."""
    monkeypatch.setattr(calls, "FLUSH_UNITS", 128)


@laceleaf.tool(columns={"val": int}, version=1)
def double_id(row: laceleaf.Row) -> dict[str, int]:
    return {"val": int(row["id"]) * 2}


@laceleaf.tool(columns={"val": int}, version=1)
def double_id_slow_tiny(row: laceleaf.Row) -> dict[str, int]:
    time.sleep(0.001)
    return {"val": int(row["id"]) * 2}


@laceleaf.tool(columns={"val": str}, version=1)
def batch_upper(batch: laceleaf.Batch) -> list[laceleaf.Result]:
    out: list[laceleaf.Result] = []
    for u in batch:
        assert isinstance(u, laceleaf.Row)
        out.append(u.result(val=str(u["text"]).upper()))
    return out


@laceleaf.tool(columns={"joined": str, "n": int}, input="selection", version=1)
def join_group(sel: laceleaf.Selection) -> dict[str, Any]:
    texts = sorted(str(r["text"]) for r in sel if isinstance(r, laceleaf.Row))
    return {"joined": ",".join(texts), "n": len(sel)}


@pytest.mark.usefixtures("commit_every_128")
def test_saved_run_mid_run_live_reads_and_exact_flush_dedup(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 136)], key="id")
        events: list[RunProgress] = []
        mid_reads: list[tuple[int, int, int, int, int]] = []

        def on_progress(p: RunProgress) -> None:
            events.append(p)
            if p.committed:
                same_rows = len(b[p.layer].rows())  # type: ignore[index]
                same_sql = b.sql(f"SELECT count(*) FROM {p.layer}").fetchone()
                same_status = b.sql(f"SELECT count(*) FROM {p.layer}_status").fetchone()
                with laceleaf.open(root) as b2:
                    other_rows = len(b2[p.layer].rows())  # type: ignore[index]
                    other_status = b2.sql(f"SELECT count(*) FROM {p.layer}_status").fetchone()
                assert same_sql is not None and same_status is not None and other_status is not None
                mid_reads.append((p.done, same_rows, int(same_sql[0]), other_rows, int(other_status[0])))
                assert same_rows == p.with_results == p.done
                assert int(same_sql[0]) == p.with_results
                assert other_rows == p.with_results
                assert int(same_status[0]) == p.done
                assert int(other_status[0]) == p.done

        rel = b.run(double_id, over="items", into="out", on_progress=on_progress)
        assert rel.summary.processed == 135
        assert events, "expected progress events"
        with pytest.raises(dataclasses.FrozenInstanceError):
            events[0].done = 999  # type: ignore[misc]

        # At least one mid-run committed event (commits every 128 here) BEFORE run returns.
        mid_committed = [p for p in events if p.committed and 0 < p.done < p.total]
        assert mid_committed, "expected a mid-run committed=True callback for 135 rows"
        assert any(done == 128 and same == 128 and other == 128 for done, same, _, other, _ in mid_reads)

        # No duplicate back-to-back (done, committed) snapshots.
        keys = [(p.done, p.committed) for p in events]
        assert all(keys[i] != keys[i - 1] for i in range(1, len(keys)))

        # Elapsed time is non-negative and layer matches target.
        assert all(p.layer == "out" and p.elapsed_s >= 0.0 and p.total == 135 for p in events)

        final = events[-1]
        assert (
            final.layer,
            final.total,
            final.done,
            final.processed,
            final.with_results,
            final.nothing_found,
            final.failed,
            final.reused,
            final.waiting,
            final.committed,
        ) == ("out", 135, 135, 135, 135, 0, 0, 0, 0, True)

        # Exact multiple of the 128-unit commit does not double-emit (128, True).
        b.add_table("exact128", [{"id": i} for i in range(1, 129)], key="id")
        exact_events: list[RunProgress] = []
        b.run(double_id, over="exact128", into="out128", on_progress=exact_events.append)
        exact_keys = [(p.done, p.committed) for p in exact_events]
        assert exact_keys[-1] == (128, True)
        assert exact_keys.count((128, True)) == 1


@pytest.mark.usefixtures("commit_every_128")
def test_parallel_run_progress_calling_thread_and_live_reads(tmp_path: Path) -> None:
    root = tmp_path / "b"
    main_tid = threading.get_ident()
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 141)], key="id")
        seen_tids: set[int] = set()
        events: list[RunProgress] = []
        committed_counts: list[tuple[int, int, int]] = []

        def on_progress(p: RunProgress) -> None:
            seen_tids.add(threading.get_ident())
            events.append(p)
            if p.committed:
                c1 = b.sql("SELECT count(*) FROM par_out").fetchone()
                with laceleaf.open(root) as b2:
                    c2 = b2.sql("SELECT count(*) FROM par_out").fetchone()
                assert c1 is not None and c2 is not None
                committed_counts.append((p.done, int(c1[0]), int(c2[0])))

        b.run(double_id_slow_tiny, over="items", into="par_out", parallel=4, on_progress=on_progress)

        assert seen_tids == {main_tid}
        dones = [p.done for p in events]
        assert dones == sorted(dones)
        assert events[-1].done == 140 and events[-1].total == 140 and events[-1].committed is True
        assert any(0 < done < 140 and c1 == done and c2 == done for done, c1, c2 in committed_counts)
        assert committed_counts[-1] == (140, 140, 140)


def test_reuse_partial_rerun_empty_and_session_promotion(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 6)], key="id")
        b.run(double_id, over="items", into="out")

        # 0-change rerun emits once with total=0, done=0, reused=5, committed=True.
        reused_events: list[RunProgress] = []
        live_rows_in_cb: list[int] = []

        def check_reused(p: RunProgress) -> None:
            reused_events.append(p)
            if p.committed:
                live_rows_in_cb.append(len(b["out"].rows()))

        b.run(double_id, over="items", into="out", on_progress=check_reused)
        assert len(reused_events) == 1
        r0 = reused_events[0]
        assert (r0.layer, r0.total, r0.done, r0.processed, r0.reused, r0.waiting, r0.committed) == (
            "out", 0, 0, 0, 5, 0, True
        )
        assert live_rows_in_cb == [5]

        # Adding 3 new rows emits total=3, reused=5, done climbing 1 -> 2 -> 3, final committed=True.
        b.add_table("items", [{"id": 6}, {"id": 7}, {"id": 8}], key="id")
        inc_events: list[RunProgress] = []
        inc_final_rows: list[int] = []

        def check_inc(p: RunProgress) -> None:
            inc_events.append(p)
            if p.committed:
                inc_final_rows.append(len(b["out"].rows()))

        b.run(double_id, over="items", into="out", on_progress=check_inc)
        assert all(p.total == 3 and p.reused == 5 for p in inc_events)
        assert sorted(set(p.done for p in inc_events)) == [1, 2, 3]
        assert inc_events[-1].done == 3 and inc_events[-1].committed is True
        assert inc_final_rows[-1] == 8

        # Empty selection emits once with total=0, done=0, reused=0, committed=True.
        empty_events: list[RunProgress] = []
        b.sql("SELECT * FROM items WHERE id < 0").run(double_id, into="empty_out", on_progress=empty_events.append)
        assert len(empty_events) == 1
        assert (empty_events[0].total, empty_events[0].done, empty_events[0].reused, empty_events[0].committed) == (
            0, 0, 0, True
        )

        # Session cache promotion counts preview hits in reused and runs only remaining units.
        b.add_table("promo", [{"id": 1}, {"id": 2}], key="id")
        b["promo"].run(double_id)
        b.add_table("promo", [{"id": 3}, {"id": 4}], key="id")
        promo_events: list[RunProgress] = []
        b.run(double_id, over="promo", into="promo_out", on_progress=promo_events.append)
        assert all(p.total == 2 and p.reused == 2 for p in promo_events)
        assert sorted(set(p.done for p in promo_events)) == [1, 2]
        assert promo_events[-1].committed is True
        assert len(b["promo_out"].rows()) == 4


def test_failures_nothing_found_and_waiting_progress(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"val": int}, version=1)
    def mixed(row: laceleaf.Row) -> Any:
        if row["id"] == 2:
            return []
        if row["id"] == 3:
            raise RuntimeError("bad row 3")
        return {"val": int(row["id"]) * 10}

    @laceleaf.tool(columns={"tag": str}, version=1)
    def downstream(row: laceleaf.Row) -> dict[str, str]:
        up = row.using["stage_a"]
        return {"tag": f"count={len(up)}"}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")
        events: list[RunProgress] = []
        status_states_at_commit: list[dict[str, int]] = []

        def on_stage_a(p: RunProgress) -> None:
            events.append(p)
            if p.committed:
                rows = b.sql("SELECT state, count(*) FROM stage_a_status GROUP BY state").fetchall()
                status_states_at_commit.append({str(s): int(c) for s, c in rows})

        b.run(mixed, over="items", into="stage_a", strict=False, on_progress=on_stage_a)
        final = events[-1]
        assert (
            final.total,
            final.done,
            final.processed,
            final.with_results,
            final.nothing_found,
            final.failed,
            final.committed,
        ) == (3, 3, 2, 1, 1, 1, True)
        assert status_states_at_commit[-1] == {"done": 1, "nothing_found": 1, "failed": 1}

        # Downstream with using="stage_a" has 2 ready units and 1 waiting unit (row 3 failed upstream).
        down_events: list[RunProgress] = []
        b.run(downstream, over="items", into="stage_b", using="stage_a", on_progress=down_events.append)
        assert all(p.waiting == 1 and p.total == 2 for p in down_events)
        assert down_events[-1].done == 2 and down_events[-1].processed == 2 and down_events[-1].committed is True


@pytest.mark.usefixtures("commit_every_128")
def test_batched_run_commits_between_calls_not_inside_one(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i, "text": f"t{i}"} for i in range(1, 301)], key="id")
        committed: list[tuple[int, int]] = []

        def on_progress(p: RunProgress) -> None:
            if p.committed:
                committed.append((p.done, len(b["out"].rows())))

        b["items"].run(batch_upper, into="out", batch=150, on_progress=on_progress)
        assert committed[0] == (150, 150)
        assert committed[-1] == (300, 300)
        assert all(done % 150 == 0 for done, _ in committed)


def test_interrupted_first_call_saves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 6)], key="id")
        events: list[RunProgress] = []
        real_monotonic = calls.monotonic

        @laceleaf.tool(columns={"id2": "int"})
        def interrupted(row: dict[str, Any]) -> dict[str, Any]:
            monkeypatch.setattr(calls, "monotonic", lambda: real_monotonic() + 5)   # past the commit timer
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            b.run(interrupted, over="items", into="out", on_progress=events.append)
        assert "out" not in b.names()
        assert not any(p.committed for p in events)


def test_saved_run_of_previewed_rows_reports_all_rows_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calls, "FLUSH_SECONDS", 0.0)   # every call reaches the commit timer
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 6)], key="id")
        b["items"].run(double_id)   # preview: the saved run reuses all five answers
        seen: list[int] = []
        b.run(double_id, over="items", into="out",
              on_progress=lambda p: seen.append(len(b["out"].rows())) if p.committed else None)
        assert seen[-1] == 5


def test_batched_grouped_relation_and_groups_run_progress(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "items",
            [{"id": i, "grp": f"g{i % 3}", "text": f"t{i}"} for i in range(1, 11)],
            key="id",
        )

        # Relation.run with batch=4
        batch_events: list[RunProgress] = []
        batch_live_counts: list[int] = []

        def on_batch(p: RunProgress) -> None:
            batch_events.append(p)
            if p.committed:
                batch_live_counts.append(len(b["batched_out"].rows()))

        b["items"].run(batch_upper, into="batched_out", batch=4, on_progress=on_batch)
        assert all(p.layer == "batched_out" and p.total == 10 for p in batch_events)
        assert batch_events[-1].done == 10 and batch_events[-1].committed is True
        assert batch_live_counts[-1] == 10

        # Groups.run via rel.per("grp").run(...)
        grp_events: list[RunProgress] = []
        grp_live_counts: list[int] = []

        def on_grp(p: RunProgress) -> None:
            grp_events.append(p)
            if p.committed:
                grp_live_counts.append(len(b["grp_out"].rows()))

        b["items"].per("grp").run(join_group, into="grp_out", on_progress=on_grp)
        assert all(p.layer == "grp_out" and p.total == 3 for p in grp_events)
        assert sorted(set(p.done for p in grp_events)) == [1, 2, 3]
        assert grp_events[-1].done == 3 and grp_events[-1].committed is True
        assert grp_live_counts[-1] == 3

        # Bucket.run with group_by="grp"
        grp2_events: list[RunProgress] = []
        b.run(join_group, over="items", into="grp_out2", group_by="grp", on_progress=grp2_events.append)
        assert all(p.layer == "grp_out2" and p.total == 3 for p in grp2_events)
        assert grp2_events[-1].done == 3 and grp2_events[-1].committed is True


def test_unsaved_run_progress(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"val": int}, version=1)
    def maybe_fail(row: laceleaf.Row) -> Any:
        if row["id"] == 3:
            raise ValueError("fail 3")
        return {"val": int(row["id"])}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")

        events: list[RunProgress] = []
        preview = b.run(double_id, over="items", on_progress=events.append)
        assert len(preview) == 3
        assert len(events) == 3
        assert [p.done for p in events] == [1, 2, 3]
        assert all(p.layer is None and p.committed is False and p.total == 3 for p in events)

        # Second unsaved run reuses all 3 from session cache: emits single total=0, reused=3, committed=False.
        reused_events: list[RunProgress] = []
        preview2 = b["items"].run(double_id, on_progress=reused_events.append)
        assert preview2.reused == 3
        assert len(reused_events) == 1
        assert (
            reused_events[0].layer,
            reused_events[0].total,
            reused_events[0].done,
            reused_events[0].reused,
            reused_events[0].committed,
        ) == (None, 0, 0, 3, False)

        # Unsaved run with failure (strict=False).
        fail_events: list[RunProgress] = []
        b["items"].run(maybe_fail, strict=False, on_progress=fail_events.append)
        assert fail_events[-1].done == 3
        assert fail_events[-1].processed == 2
        assert fail_events[-1].failed == 1
        assert fail_events[-1].committed is False
        assert fail_events[-1].layer is None


@pytest.mark.usefixtures("commit_every_128")
def test_refresh_chained_recipes_and_project_refresh_progress(tmp_path: Path) -> None:
    root = tmp_path / "b"

    @laceleaf.tool(columns={"s1": int}, version=1)
    def step1(row: laceleaf.Row) -> dict[str, int]:
        return {"s1": int(row["id"]) + 100}

    @laceleaf.tool(columns={"s2": int}, version=1)
    def step2(row: laceleaf.Row) -> dict[str, int]:
        return {"s2": int(row.using["stage1"][0]["s1"]) * 2}

    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 136)], key="id")
        b.define("stage1", step1, over="items")
        b.define("stage2", step2, over="items", using="stage1")

        events: list[RunProgress] = []
        live_stage_counts: list[tuple[str | None, int, int, int]] = []

        def on_progress(p: RunProgress) -> None:
            events.append(p)
            if p.committed:
                assert p.layer is not None
                c1 = len(b[p.layer].rows())
                with laceleaf.open(root) as b2:
                    c2 = len(b2[p.layer].rows())
                live_stage_counts.append((p.layer, p.done, c1, c2))

        b.refresh(on_progress=on_progress)

        stage_order: list[str | None] = []
        for p in events:
            if not stage_order or stage_order[-1] != p.layer:
                stage_order.append(p.layer)
        assert stage_order == ["stage1", "stage2"]

        # Both stages had mid-run committed live reads (128) and final committed live reads (135).
        assert ("stage1", 128, 128, 128) in live_stage_counts
        assert ("stage1", 135, 135, 135) in live_stage_counts
        assert ("stage2", 128, 128, 128) in live_stage_counts
        assert ("stage2", 135, 135, 135) in live_stage_counts

        # Second refresh reuses both stages cleanly.
        reused_events: list[RunProgress] = []
        b.refresh(on_progress=reused_events.append)
        assert [(p.layer, p.total, p.done, p.reused, p.committed) for p in reused_events] == [
            ("stage1", 0, 0, 135, True),
            ("stage2", 0, 0, 135, True),
        ]

        # Relation.refresh forwards on_progress.
        rel_events: list[RunProgress] = []
        b["stage2"].refresh(on_progress=rel_events.append)
        assert [p.layer for p in rel_events] == ["stage1", "stage2"]

        # Project.refresh forwards on_progress with project-qualified stage names.
        proj = b.project("inbox")
        proj.define("p1", step1, over="items")
        proj_events: list[RunProgress] = []
        proj_live: list[int] = []

        def on_proj(p: RunProgress) -> None:
            proj_events.append(p)
            if p.committed and p.layer is not None:
                proj_live.append(len(b[p.layer].rows()))

        proj.refresh(on_progress=on_proj)
        assert all(p.layer == "inbox.p1" for p in proj_events)
        assert proj_events[-1].done == 135 and proj_events[-1].committed is True
        assert proj_live[-1] == 135


def test_validation_stop_and_callback_exception_cleanup(tmp_path: Path) -> None:
    calls: list[int] = []

    @laceleaf.tool(columns={"val": int}, version=1)
    def track(row: laceleaf.Row) -> dict[str, int]:
        calls.append(int(row["id"]))
        return {"val": int(row["id"])}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 7)], key="id")

        # Non-callable on_progress raises LaceleafError("invalid_argument") on run, unsaved run, refresh, Project.refresh.
        with pytest.raises(LaceleafError) as exc:
            b.run(track, over="items", into="out", on_progress="not_callable")  # type: ignore[call-overload]
        assert exc.value.code == "invalid_argument"

        with pytest.raises(LaceleafError) as exc:
            b.run(track, over="items", on_progress=123)  # type: ignore[call-overload]
        assert exc.value.code == "invalid_argument"

        # Eager validation on refresh() even when zero recipes exist.
        with pytest.raises(LaceleafError) as exc:
            b.refresh(on_progress=123)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"

        empty_proj = b.project("empty_proj")
        with pytest.raises(LaceleafError) as exc:
            empty_proj.refresh(on_progress=123)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"

        assert calls == []

        # Raising laceleaf.Stop("halt") from on_progress stops cleanly and commits finished units.
        def stop_at_two(p: RunProgress) -> None:
            if p.done >= 2:
                raise Stop("halt")

        res1 = b.run(track, over="items", into="out", on_progress=stop_at_two)
        assert res1.summary.processed == 2
        assert calls == [1, 2]
        assert any("halt" in n for n in res1.summary.notices)
        assert len(b["out"].rows()) == 2

        # Resuming reuses the 2 committed units and processes the remaining 4.
        calls.clear()
        res2 = b.run(track, over="items", into="out")
        assert (res2.summary.reused, res2.summary.processed) == (2, 4)
        assert calls == [3, 4, 5, 6]
        assert len(b["out"].rows()) == 6

        # Raising Stop from on_progress on an unsaved run also stops cleanly without raising.
        calls.clear()
        prev = b.run(track, over="items", reuse=False, on_progress=stop_at_two)
        assert prev.processed == 2
        assert calls == [1, 2]
        assert any("halt" in n for n in prev.notices)

        # Raising a non-Stop Exception from on_progress warns once, disables further callbacks, and finishes the run.
        calls.clear()
        boom_calls: list[int] = []

        def boom_at_two(p: RunProgress) -> None:
            boom_calls.append(p.done)
            if p.done >= 2:
                raise ValueError("ui crashed")

        with pytest.warns(UserWarning, match=r"ValueError: ui crashed") as caught:
            res_boom = b.run(track, over="items", into="out_boom", reuse=False, on_progress=boom_at_two)

        assert len(caught) == 1
        assert ".to_dict()" in str(caught[0].message)
        assert boom_calls == [1, 2]
        assert res_boom.summary.processed == 6
        assert len(b["out_boom"].rows()) == 6


@pytest.mark.usefixtures("commit_every_128")
def test_redefined_recipe_committed_visibility_single_and_multi_row(tmp_path: Path) -> None:
    root = tmp_path / "b"

    @laceleaf.tool(columns={"v": int}, version=1)
    def emit_v1(row: laceleaf.Row) -> dict[str, int]:
        return {"v": 1}

    @laceleaf.tool(columns={"v": int}, version=1)
    def emit_v2(row: laceleaf.Row) -> dict[str, int]:
        return {"v": 2}

    with laceleaf.open(root, create=True) as b:
        # 1-row redefinition: committed=True must only fire once b[p.layer] serves v=2.
        b.add_table("one", [{"id": 1}], key="id")
        b.define("stage", emit_v1, over="one")
        b.refresh()
        assert [r["v"] for r in b["stage"].rows()] == [1]

        b.define("stage", emit_v2, over="one")
        one_events: list[RunProgress] = []
        committed_reads: list[tuple[list[int], list[int]]] = []

        def on_one(p: RunProgress) -> None:
            one_events.append(p)
            if p.committed:
                assert p.layer == "stage"
                same = [int(r["v"]) for r in b[p.layer].rows()]
                with laceleaf.open(root) as b2:
                    other = [int(r["v"]) for r in b2[p.layer].rows()]
                committed_reads.append((same, other))

        b.refresh(on_progress=on_one)
        assert len(committed_reads) == 1
        assert committed_reads == [([2], [2])]
        assert [r["v"] for r in b["stage"].rows()] == [2]
        assert [(p.done, p.committed) for p in one_events] == [(1, False), (1, True)]

        # 135-row redefinition: mid-run flush at 128 stays committed=False while v=1 remains visible;
        # the single committed=True fires only after publication when all 135 v=2 rows are live.
        b.add_table("many", [{"id": i} for i in range(1, 136)], key="id")
        b.define("many_stage", emit_v1, over="many")
        b.refresh()
        assert len(b["many_stage"].rows()) == 135
        assert {r["v"] for r in b["many_stage"].rows()} == {1}

        b.define("many_stage", emit_v2, over="many")
        many_events: list[RunProgress] = []
        mid_128_seen: list[tuple[bool, set[int]]] = []
        many_committed_reads: list[tuple[int, int, set[int], int, set[int]]] = []

        def on_many(p: RunProgress) -> None:
            many_events.append(p)
            if p.layer == "many_stage" and p.done in (128, 129):
                rows_now = b["many_stage"].rows()
                mid_128_seen.append((p.committed, {int(r["v"]) for r in rows_now}))
            if p.layer == "many_stage" and p.committed:
                rows_same = b["many_stage"].rows()
                with laceleaf.open(root) as b2:
                    rows_other = b2["many_stage"].rows()
                many_committed_reads.append(
                    (
                        p.done,
                        len(rows_same),
                        {int(r["v"]) for r in rows_same},
                        len(rows_other),
                        {int(r["v"]) for r in rows_other},
                    )
                )

        b.refresh("many_stage", on_progress=on_many)
        assert mid_128_seen == [(False, {1}), (False, {1})]
        assert many_committed_reads == [(135, 135, {2}, 135, {2})]
        keys = [(p.done, p.committed) for p in many_events]
        assert all(keys[i] != keys[i - 1] for i in range(1, len(keys)))
        assert keys[-1] == (135, True)


def test_redefined_recipe_failed_preserves_old_without_false_commit(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"v": int}, version=1)
    def emit_v1(row: laceleaf.Row) -> dict[str, int]:
        return {"v": 1}

    @laceleaf.tool(columns={"v": int}, version=1)
    def emit_v2_fail_3(row: laceleaf.Row) -> dict[str, int]:
        if int(row["id"]) == 3:
            raise RuntimeError("boom on 3")
        return {"v": 2}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")
        b.define("stage", emit_v1, over="items")
        b.refresh()
        assert [r["v"] for r in b["stage"].rows()] == [1, 1, 1]

        b.define("stage", emit_v2_fail_3, over="items")
        events: list[RunProgress] = []
        b.refresh(strict=False, on_progress=events.append)

        assert all(p.committed is False for p in events)
        assert events[-1].done == 3
        assert events[-1].processed == 2
        assert events[-1].failed == 1
        assert [r["v"] for r in b["stage"].rows()] == [1, 1, 1]


def test_refresh_stop_from_on_progress_halts_downstream_and_returns_started_stages(tmp_path: Path) -> None:
    stage1_calls: list[int] = []
    stage2_calls: list[int] = []

    @laceleaf.tool(columns={"v": int}, version=1)
    def s1_v1(row: laceleaf.Row) -> dict[str, int]:
        stage1_calls.append(int(row["id"]))
        return {"v": 1}

    @laceleaf.tool(columns={"out": int}, version=1)
    def s2_tool(row: laceleaf.Row) -> dict[str, int]:
        stage2_calls.append(int(row["id"]))
        return {"out": int(row.using["stage1"][0]["v"]) * 10}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 41)], key="id")
        b.define("stage1", s1_v1, over="items")
        b.define("stage2", s2_tool, over="items", using="stage1")

        events: list[RunProgress] = []
        stopped = False

        def stop_at_five(p: RunProgress) -> None:
            nonlocal stopped
            assert not stopped, "no progress callbacks should fire after Stop"
            events.append(p)
            if p.layer == "stage1" and p.done >= 5:
                stopped = True
                raise Stop("halt")

        res = b.refresh("stage2", on_progress=stop_at_five)
        assert list(res.keys()) == ["stage1"]
        assert "stage2" not in res
        assert res["stage1"].summary.processed == 5
        assert any("halt" in n for n in res["stage1"].summary.notices)
        assert len(res["stage1"].rows()) == 5
        assert len(b["stage1"].rows()) == 5
        assert len(stage1_calls) == 5
        assert stage2_calls == []
        assert all(p.layer == "stage1" for p in events)
        assert len(b["stage2"].rows()) == 0

        # Resuming finishes the remaining 35 stage1 rows and all 40 stage2 rows.
        stage1_calls.clear()
        res_full = b.refresh("stage2")
        assert list(res_full.keys()) == ["stage1", "stage2"]
        assert (res_full["stage1"].summary.reused, res_full["stage1"].summary.processed) == (5, 35)
        assert res_full["stage2"].summary.processed == 40
        assert len(stage2_calls) == 40


def test_refresh_stop_on_redefined_stage_preserves_publication_and_halts_downstream(tmp_path: Path) -> None:
    stage2_calls: list[int] = []

    @laceleaf.tool(columns={"v": int}, version=1)
    def s1_v1(row: laceleaf.Row) -> dict[str, int]:
        return {"v": 1}

    @laceleaf.tool(columns={"v": int}, version=1)
    def s1_v2(row: laceleaf.Row) -> dict[str, int]:
        return {"v": 2}

    @laceleaf.tool(columns={"out": int}, version=1)
    def s2_tool(row: laceleaf.Row) -> dict[str, int]:
        stage2_calls.append(int(row["id"]))
        return {"out": int(row.using["stage1"][0]["v"]) * 10}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(1, 21)], key="id")
        b.define("stage1", s1_v1, over="items")
        b.define("stage2", s2_tool, over="items", using="stage1")
        b.refresh("stage2")

        # Stopping mid-run on redefined stage1 keeps v=1 published and skips stage2.
        b.define("stage1", s1_v2, over="items")
        stage2_calls.clear()
        redef_events: list[RunProgress] = []
        stopped = False

        def stop_redef_at_five(p: RunProgress) -> None:
            nonlocal stopped
            assert not stopped
            redef_events.append(p)
            if p.layer == "stage1" and p.done >= 5:
                stopped = True
                raise Stop("halt_redef")

        res_redef = b.refresh("stage2", on_progress=stop_redef_at_five)
        assert list(res_redef.keys()) == ["stage1"]
        assert "stage2" not in res_redef
        assert res_redef["stage1"].summary.processed == 5
        assert stage2_calls == []
        assert all(p.layer == "stage1" and p.committed is False for p in redef_events)
        assert {int(r["v"]) for r in b["stage1"].rows()} == {1}

        # Stopping on the post-publish committed=True event keeps v=2 live and skips stage2.
        post_events: list[RunProgress] = []
        seen_v_at_commit: list[set[int]] = []
        stopped = False

        def stop_on_post_publish(p: RunProgress) -> None:
            nonlocal stopped
            assert not stopped
            post_events.append(p)
            if p.layer == "stage1" and p.committed:
                seen_v_at_commit.append({int(r["v"]) for r in b["stage1"].rows()})
                stopped = True
                raise Stop("halt_after_publish")

        res_post = b.refresh("stage2", on_progress=stop_on_post_publish)
        assert list(res_post.keys()) == ["stage1"]
        assert "stage2" not in res_post
        assert (res_post["stage1"].summary.reused, res_post["stage1"].summary.processed) == (5, 15)
        assert any("halt_after_publish" in n for n in res_post["stage1"].summary.notices)
        assert seen_v_at_commit == [{2}]
        assert {int(r["v"]) for r in b["stage1"].rows()} == {2}
        assert stage2_calls == []
        assert all(p.layer == "stage1" for p in post_events)


def test_saved_run_without_on_progress_skips_session_hits_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from laceleaf.pipeline.context import SessionCache

    orig_contains = SessionCache.__contains__
    contains_calls = 0

    def spy_contains(self: SessionCache, key: object) -> bool:
        nonlocal contains_calls
        contains_calls += 1
        return orig_contains(self, key)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
        b["items"].run(double_id)
        b.add_table("items", [{"id": 3}, {"id": 4}], key="id")

        monkeypatch.setattr(SessionCache, "__contains__", spy_contains)
        rel = b.run(double_id, over="items", into="out_plain")
        assert contains_calls == 0
        assert (rel.summary.reused_from_preview, rel.summary.processed) == (2, 2)
        assert len(b["out_plain"].rows()) == 4

        events: list[RunProgress] = []
        rel_prog = b.run(double_id, over="items", into="out_prog", on_progress=events.append)
        assert contains_calls == 4
        assert (rel_prog.summary.reused_from_preview, rel_prog.summary.processed) == (2, 2)
        assert all(p.total == 2 and p.reused == 2 for p in events)


@pytest.mark.usefixtures("commit_every_128")
def test_second_handle_visibility_on_redefined_recipe_refresh(tmp_path: Path) -> None:
    root = tmp_path / "b"

    @laceleaf.tool(columns={"v": int}, version=1)
    def emit_v1(row: laceleaf.Row) -> dict[str, int]:
        return {"v": 1}

    @laceleaf.tool(columns={"v": int}, version=1)
    def emit_v2(row: laceleaf.Row) -> dict[str, int]:
        return {"v": 2}

    with laceleaf.open(root, create=True) as b:
        # Single-row redefined recipe stage: second handle sees v=1 while committed=False,
        # and immediately sees v=2 the moment committed=True fires.
        b.add_table("one", [{"id": 1}], key="id")
        b.define("stage", emit_v1, over="one")
        b.refresh("stage")
        with laceleaf.open(root) as b2:
            assert [int(r["v"]) for r in b2["stage"].rows()] == [1]

        b.define("stage", emit_v2, over="one")
        one_observations: list[tuple[int, bool, list[int], list[int]]] = []

        def on_one(ev: RunProgress) -> None:
            assert ev.layer == "stage"
            with laceleaf.open(root) as b2:
                via_rows = [int(r["v"]) for r in b2["stage"].rows()]
                via_sql = [int(r[0]) for r in b2.sql("SELECT v FROM stage").fetchall()]
            expected = [2] if ev.committed else [1]
            assert via_rows == expected and via_sql == expected
            one_observations.append((ev.done, ev.committed, via_rows, via_sql))

        b.refresh("stage", on_progress=on_one)
        assert one_observations == [
            (1, False, [1], [1]),
            (1, True, [2], [2]),
        ]

        # Multi-row / multi-batch redefined recipe stage crossing flush_units=128:
        # second handle keeps seeing all 135 v=1 rows across committed=False checkpoints
        # (including mid-run flush at 128 and pre-publish 135), then immediately sees all 135 v=2 rows
        # on the single committed=True event after recipes.publish() commits.
        b.add_table("many", [{"id": i} for i in range(1, 136)], key="id")
        b.define("many_stage", emit_v1, over="many")
        b.refresh("many_stage")

        b.define("many_stage", emit_v2, over="many")
        many_uncommitted: list[tuple[int, int, set[int]]] = []
        many_committed: list[tuple[int, int, set[int], set[int]]] = []

        def on_many(ev: RunProgress) -> None:
            assert ev.layer == "many_stage"
            if not ev.committed and ev.done in (1, 128, 129, 135):
                with laceleaf.open(root) as b2:
                    rows = b2["many_stage"].rows()
                vals = {int(r["v"]) for r in rows}
                assert len(rows) == 135 and vals == {1}
                many_uncommitted.append((ev.done, len(rows), vals))
            elif ev.committed:
                with laceleaf.open(root) as b2:
                    rows = b2["many_stage"].rows()
                    sql_vals = {int(r[0]) for r in b2.sql("SELECT DISTINCT v FROM many_stage").fetchall()}
                vals = {int(r["v"]) for r in rows}
                assert len(rows) == 135 and vals == {2} and sql_vals == {2}
                many_committed.append((ev.done, len(rows), vals, sql_vals))

        b.refresh("many_stage", on_progress=on_many)
        assert many_uncommitted == [(1, 135, {1}), (128, 135, {1}), (129, 135, {1}), (135, 135, {1})]
        assert many_committed == [(135, 135, {2}, {2})]


@pytest.mark.usefixtures("commit_every_128")
def test_second_handle_visibility_on_saved_run(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with laceleaf.open(root, create=True) as b:
        b.add_table("many", [{"id": i} for i in range(1, 136)], key="id")
        saved_uncommitted: list[tuple[int, int]] = []
        saved_committed: list[tuple[int, int, int, int]] = []

        def on_saved(ev: RunProgress) -> None:
            assert ev.layer == "saved_out"
            if not ev.committed and ev.done in (1, 129):
                with laceleaf.open(root) as b2:
                    visible = len(b2["saved_out"].rows()) if "saved_out" in b2.names() else 0
                saved_uncommitted.append((ev.done, visible))
            elif ev.committed:
                with laceleaf.open(root) as b2:
                    rows = b2["saved_out"].rows()
                    sql_cnt = b2.sql("SELECT count(*) FROM saved_out").fetchone()
                    status_cnt = b2.sql("SELECT count(*) FROM saved_out_status").fetchone()
                assert sql_cnt is not None and status_cnt is not None
                assert len(rows) == ev.done == int(sql_cnt[0]) == int(status_cnt[0])
                assert all(int(r["val"]) == int(r["id"]) * 2 for r in rows)
                saved_committed.append((ev.done, len(rows), int(sql_cnt[0]), int(status_cnt[0])))

        b.run(double_id, over="many", into="saved_out", on_progress=on_saved)
        assert saved_uncommitted == [(1, 0), (129, 128)]
        assert saved_committed == [(128, 128, 128, 128), (135, 135, 135, 135)]

        # Single-batch saved run: hidden on committed=False, immediately visible on committed=True.
        b.add_table("small", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")
        small_seen: list[tuple[int, bool, list[int]]] = []

        def on_small(ev: RunProgress) -> None:
            assert ev.layer == "saved_small"
            with laceleaf.open(root) as b2:
                vals = sorted(int(r["val"]) for r in b2["saved_small"].rows()) if "saved_small" in b2.names() else []
            assert vals == ([2, 4, 6] if ev.committed else [])
            small_seen.append((ev.done, ev.committed, vals))

        b.run(double_id, over="small", into="saved_small", on_progress=on_small)
        assert small_seen == [
            (1, False, []),
            (2, False, []),
            (3, False, []),
            (3, True, [2, 4, 6]),
        ]
