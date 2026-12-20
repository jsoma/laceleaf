"""Crash marker: a call that killed the process is named by the next plan and run, and is retried normally."""
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

import laceleaf
from laceleaf import cli
from laceleaf.errors import LaceleafError

SRC = str(Path(__file__).resolve().parents[1] / "src")

SCRIPT = textwrap.dedent(
    """
    import ctypes, os, sys, threading, time
    import pyarrow as pa
    import laceleaf

    path, parallel, mode, crash_id = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    batch = int(sys.argv[5]) or None
    gate = threading.Barrier(parallel) if parallel > 1 else None

    def crash():
        if mode == "segv":
            ctypes.string_at(0)
        os.abort()

    fresh = not os.path.exists(path)
    with laceleaf.open(path, create=fresh) as b:
        if fresh:
            b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")

        @laceleaf.tool(columns={"v": int}, name="ocr")
        def ocr(row):
            if gate is not None and row["id"] <= parallel:
                gate.wait(timeout=10)   # the first `parallel` calls are all in flight together
                if row["id"] != crash_id:
                    time.sleep(10)
            if row["id"] == crash_id:
                crash()
            return {"v": row["id"] * 2}

        @laceleaf.tool(columns={"v": int}, name="ocr")
        def ocr_batch(units):
            ids = [u["id"] for u in units]
            if crash_id in ids:
                if len(ids) > 1:
                    raise ValueError("poison in batch")   # bisect toward the crashing unit
                crash()
            return [u.result(v=u["id"] * 2) for u in units]

        s = b.run(ocr_batch if batch else ocr, over="t", into="ocr", parallel=parallel, batch=batch).summary
        print("SUMMARY", s.processed, flush=True)
    """
)


def _crash_run(tmp_path: Path, *, parallel: int = 1, mode: str = "segv", crash_id: int = 5, batch: int = 0) -> None:
    script = tmp_path / "crash_run.py"
    script.write_text(SCRIPT)
    env = {**os.environ, "PYTHONPATH": SRC}
    res = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "bucket"), str(parallel), mode, str(crash_id), str(batch)],
        capture_output=True, text=True, env=env, timeout=120, check=False,
    )
    assert res.returncode < 0, (res.returncode, res.stdout, res.stderr)   # killed by a signal
    assert "SUMMARY" not in res.stdout


@laceleaf.tool(columns={"v": int}, name="ocr")
def ocr(row):
    return {"v": row["id"] * 2}


def _refs(b: laceleaf.Bucket) -> dict[int, str]:
    return {int(i): str(r) for i, r in b.sql("SELECT id, unit_ref FROM t ORDER BY id").fetchall()}


def _interrupted(notices: list[str]) -> list[str]:
    return [n for n in notices if "interrupted last time" in n]


def _journal(tmp_path: Path) -> Path:
    return tmp_path / "bucket" / "journal" / "ocr.log"


@pytest.mark.parametrize("mode", ["segv", "abort"])
def test_crash_at_parallel_1_is_named_next_time_and_retried(tmp_path: Path, mode: str) -> None:
    _crash_run(tmp_path, mode=mode, crash_id=5)
    with laceleaf.open(tmp_path / "bucket") as b:
        refs = _refs(b)
        plan = b.plan(ocr, over="t", into="ocr")
        [notice] = _interrupted(plan.notices)
        assert notice == f"1 call was interrupted last time (crash or kill): {refs[5]}"
        assert plan.to_run >= 1

        summary = b.run(ocr, over="t", into="ocr").summary
        assert _interrupted(summary.notices) == [notice]
        status = dict(b.sql("SELECT unit_ref, state FROM ocr_status").fetchall())
        assert status[refs[5]] == "done"
        assert len(status) == 8

        assert _interrupted(b.plan(ocr, over="t", into="ocr").notices) == []
    assert not _journal(tmp_path).exists() or _journal(tmp_path).read_text() == ""


def test_crash_at_parallel_4_lists_every_call_in_flight(tmp_path: Path) -> None:
    _crash_run(tmp_path, parallel=4, crash_id=3)
    with laceleaf.open(tmp_path / "bucket") as b:
        refs = _refs(b)
        [notice] = _interrupted(b.plan(ocr, over="t", into="ocr").notices)
        assert notice.startswith("4 calls were interrupted last time (crash or kill): ")
        listed = notice.split(": ", 1)[1].split(", ")
        assert sorted(listed) == sorted(refs[i] for i in (1, 2, 3, 4))
        summary = b.run(ocr, over="t", into="ocr", parallel=4).summary
        assert _interrupted(summary.notices) == [notice]
        assert b.sql("SELECT count(*) FROM ocr_status WHERE state = 'done'").fetchone() == (8,)


def test_crash_in_a_split_batch_names_only_the_crashing_sub_batch(tmp_path: Path) -> None:
    _crash_run(tmp_path, crash_id=3, batch=8)
    with laceleaf.open(tmp_path / "bucket") as b:
        refs = _refs(b)
        [notice] = _interrupted(b.plan(ocr, over="t", into="ocr").notices)
        assert notice == f"1 call was interrupted last time (crash or kill): {refs[3]}"
        lines = _journal(tmp_path).read_text().splitlines()
        assert f"start {refs[3]}" in lines


def test_keyboard_interrupt_is_reported_and_rerun_processes_it(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    refs = _refs(b)

    stop_at = [4]

    @laceleaf.tool(columns={"v": int}, name="ocr")
    def stopping(row):
        if row["id"] in stop_at:
            raise KeyboardInterrupt
        return {"v": row["id"] * 2}

    with pytest.raises(KeyboardInterrupt):
        b.run(stopping, over="t", into="ocr")
    stop_at.clear()
    [notice] = _interrupted(b.plan(ocr, over="t", into="ocr").notices)
    assert notice == f"1 call was interrupted last time (crash or kill): {refs[4]}"

    summary = b.run(stopping, over="t", into="ocr").summary
    assert _interrupted(summary.notices) == [notice]
    assert summary.processed == 5   # 1..3 were committed by the interrupted run
    assert b.sql("SELECT state FROM ocr_status WHERE unit_ref = ?", [refs[4]]).fetchone() == ("done",)
    assert _interrupted(b.plan(ocr, over="t", into="ocr").notices) == []


def test_clean_run_has_no_notice_and_empty_journal(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    assert _interrupted(b.plan(ocr, over="t", into="ocr").notices) == []
    summary = b.run(ocr, over="t", into="ocr", parallel=4).summary
    assert summary.processed == 8
    assert _interrupted(summary.notices) == []
    assert not _journal(tmp_path).exists() or _journal(tmp_path).read_text() == ""


def test_cli_enables_faulthandler_and_plan_names_the_crash(tmp_path: Path) -> None:
    tool = tmp_path / "crashy.py"
    tool.write_text(textwrap.dedent(
        """
        import ctypes
        import laceleaf

        @laceleaf.tool(columns={"v": int}, name="ocr")
        def ocr(row):
            if row["id"] == 2:
                ctypes.string_at(0)
            return {"v": row["id"]}
        """
    ))
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("t", pa.table({"id": [1, 2, 3]}), key="id")
        refs = _refs(b)
    env = {**os.environ, "PYTHONPATH": SRC}
    env.pop("PYTHONFAULTHANDLER", None)
    cmd = [sys.executable, "-m", "laceleaf.cli"]
    args = [f"{tool}:ocr", "--over", "t", "--into", "ocr"]
    res = subprocess.run([*cmd, "run", str(tmp_path / "bucket"), *args],
                         capture_output=True, text=True, env=env, timeout=120, check=False)
    assert res.returncode < 0
    assert "Fatal Python error: Segmentation fault" in res.stderr
    assert f'File "{tool}", line 8 in ocr' in res.stderr

    res = subprocess.run([*cmd, "plan", str(tmp_path / "bucket"), *args],
                         capture_output=True, text=True, env=env, timeout=120, check=False)
    assert res.returncode == 0, res.stderr
    assert f"notice: 1 call was interrupted last time (crash or kill): {refs[2]}" in res.stdout


def test_a_second_interrupted_run_reports_only_its_own_open_call(b: laceleaf.Bucket) -> None:
    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    refs = _refs(b)

    @laceleaf.tool(columns={"v": int}, name="ocr")
    def stopping(row):
        if row["id"] in (2, 5):
            raise KeyboardInterrupt
        return {"v": row["id"] * 2}

    with pytest.raises(KeyboardInterrupt):
        b["t"].filter("id = 2").run(stopping, into="ocr")
    with pytest.raises(KeyboardInterrupt):
        b["t"].filter("id = 5").run(stopping, into="ocr")
    assert _interrupted(b.plan(stopping, over="t", into="ocr").notices) == [
        f"1 call was interrupted last time (crash or kill): {refs[5]}"
    ]


def test_a_finishing_run_keeps_the_journal_of_the_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from laceleaf.pipeline.journal import Journal

    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as setup:
        setup.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
        refs = _refs(setup)
    b_started, a_closed = threading.Event(), threading.Event()
    b_outcome: list[BaseException] = []

    @laceleaf.tool(columns={"v": int}, name="ocr")
    def tool(row):
        if row["id"] == 3:
            b_started.set()
            a_closed.wait(10)
            raise KeyboardInterrupt
        return {"v": row["id"] * 2}

    def run_b() -> None:
        with laceleaf.open(path, lock_timeout=30) as bb:
            try:
                bb["t"].filter("id = 3").run(tool, into="ocr")
            except BaseException as e:   # the KeyboardInterrupt B's tool raises
                b_outcome.append(e)

    real_close = Journal.close
    threads: list[threading.Thread] = []

    def close(self: Journal, **kwargs: Any) -> None:
        if not threads:   # A finishing: B starts and its call begins before A's close, if it can
            threads.append(threading.Thread(target=run_b))
            threads[0].start()
            b_started.wait(2)
            real_close(self, **kwargs)
            a_closed.set()
            return
        real_close(self, **kwargs)

    monkeypatch.setattr(Journal, "close", close)
    with laceleaf.open(path) as a:
        a["t"].filter("id = 1").run(tool, into="ocr")
    threads[0].join(30)
    assert [type(e) for e in b_outcome] == [KeyboardInterrupt]
    with laceleaf.open(path) as after:
        assert _interrupted(after.plan(tool, over="t", into="ocr").notices) == [
            f"1 call was interrupted last time (crash or kill): {refs[3]}"
        ]


def _stopping_tool(stop_at: list[int]) -> Any:
    @laceleaf.tool(columns={"v": int}, name="ocr")
    def stopping(row):
        if row["id"] in stop_at:
            raise KeyboardInterrupt
        return {"v": row["id"] * 2}

    return stopping


def test_drop_removes_the_layers_journal(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    with pytest.raises(KeyboardInterrupt):
        b.run(_stopping_tool([2]), over="t", into="ocr")
    assert _journal(tmp_path).exists()
    b.drop("ocr")
    assert not _journal(tmp_path).exists()
    assert _interrupted(b.plan(ocr, over="t", into="ocr").notices) == []


def test_a_torn_journal_never_breaks_plan_or_run(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    refs = _refs(b)
    _journal(tmp_path).parent.mkdir()
    _journal(tmp_path).write_bytes(b"start\n\nstart " + refs[2].encode() + b"\nend\ngarbage\nstart t:\xff\xfe\nstart t:9")
    [notice] = _interrupted(b.plan(ocr, over="t", into="ocr").notices)
    assert notice == f"2 calls were interrupted last time (crash or kill): {refs[2]}, t:\ufffd\ufffd"
    summary = b.run(ocr, over="t", into="ocr").summary
    assert summary.processed == 8 and _interrupted(summary.notices) == [notice]
    assert not _journal(tmp_path).exists()


def test_a_strict_failure_removes_the_journal(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")

    @laceleaf.tool(columns={"v": int}, name="ocr")
    def failing(row):
        if row["id"] == 3:
            raise ValueError("bad row")
        return {"v": row["id"]}

    with pytest.raises(LaceleafError):
        b.run(failing, over="t", into="ocr", strict=True)
    assert not _journal(tmp_path).exists()


def test_a_short_write_still_journals_the_whole_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from laceleaf.pipeline import journal

    j = journal.Journal(tmp_path, "ocr")
    j.open()
    real_write = os.write
    with monkeypatch.context() as m:
        m.setattr(journal.os, "write", lambda fd, data: real_write(fd, bytes(data)[:3]))   # a prefix, its real count
        with j.call(["t:1.0", "t:2.0"]):
            pass
        with pytest.raises(KeyboardInterrupt), j.call(["t:3.0"]):
            raise KeyboardInterrupt
    j.close()
    lines = (tmp_path / "journal" / "ocr.log").read_text().split("\n")
    assert lines[1:] == ["start t:1.0 t:2.0", "end t:1.0 t:2.0", "start t:3.0", "closed", ""]


@pytest.mark.parametrize("enabled", [True, False])
def test_cli_faulthandler_setup_never_breaks_a_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], enabled: bool
) -> None:
    import faulthandler

    calls: list[tuple[Any, ...]] = []

    def enable(*args: Any) -> None:
        calls.append(args)
        raise OSError("no usable stderr")

    monkeypatch.setattr(faulthandler, "is_enabled", lambda: enabled)
    monkeypatch.setattr(faulthandler, "enable", enable)
    assert cli.main(["init", str(tmp_path / "fresh")]) == 0
    assert calls == ([] if enabled else [(2,)])


def _journal_with(tmp_path: Path, text: str) -> list[str]:
    from laceleaf.pipeline.journal import Journal

    j = Journal(tmp_path, "ocr")
    j.path.parent.mkdir()
    j.path.write_text(text)
    return j.interrupted()


def test_a_torn_final_end_does_not_close_another_call(tmp_path: Path) -> None:
    # `end t:1.1` is a prefix of `end t:1.10\n`: the crash cut that line, so it ends nothing.
    assert _journal_with(tmp_path, "start t:1.1\nstart t:1.10\nend t:1.1") == ["t:1.1", "t:1.10"]


def test_a_torn_final_start_is_dropped(tmp_path: Path) -> None:
    # `start t:1.1` is a prefix of `start t:1.10\n`: a torn record names no call.
    assert _journal_with(tmp_path, "start t:1.10\nend t:1.10\nstart t:1.1") == []


def test_a_journal_cleanup_failure_keeps_a_finished_runs_rows(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.parent.name == "journal":
            raise OSError("journal cannot be removed")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert b.run(ocr, over="t", into="ocr").summary.processed == 8
    assert b.sql("SELECT count(*) FROM ocr").fetchone() == (8,)


def test_a_journal_close_failure_keeps_the_interrupt_and_the_rows(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    from laceleaf.pipeline.journal import Journal

    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")

    def close(self: Journal) -> None:
        raise OSError("journal cannot be closed")

    monkeypatch.setattr(Journal, "close", close)
    with pytest.raises(KeyboardInterrupt):
        b.run(_stopping_tool([4]), over="t", into="ocr")
    assert b.sql("SELECT id FROM ocr ORDER BY id").fetchall() == [(1,), (2,), (3,)]


LIVE_SCRIPT = textwrap.dedent(
    """
    import sys
    import laceleaf

    with laceleaf.open(sys.argv[1]) as b:
        @laceleaf.tool(columns={"v": int}, name="ocr")
        def ocr(row):
            if row["id"] == 3:
                print("IN_CALL", flush=True)
                sys.stdin.readline()   # held open until the parent says so or kills us
            return {"v": row["id"] * 2}

        b.run(ocr, over="t", into=sys.argv[2])
        print("SUMMARY", flush=True)
    """
)


def _live_run(path: Path, script: Path, into: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, str(script), str(path), into], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": SRC},
    )


def test_plan_during_a_live_run_says_it_is_in_progress_and_names_the_call_after_a_kill(tmp_path: Path) -> None:
    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as setup:
        setup.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
        refs = _refs(setup)
    script = tmp_path / "live_run.py"
    script.write_text(LIVE_SCRIPT)
    proc = _live_run(path, script, "ocr")
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline() == "IN_CALL\n", proc.stderr.read() if proc.stderr else ""
        with laceleaf.open(path) as b:
            notices = b.plan(ocr, over="t", into="ocr").notices
        assert _interrupted(notices) == []
        assert "a run into ocr is in progress in another process; counts may change" in notices
    finally:
        proc.kill()
        proc.communicate(timeout=60)
    assert proc.returncode == -9
    with laceleaf.open(path) as b:
        notices = b.plan(ocr, over="t", into="ocr").notices
    assert _interrupted(notices) == [f"1 call was interrupted last time (crash or kill): {refs[3]}"]
    assert not [n for n in notices if "in progress" in n]


PLAN_LOOP_SCRIPT = textwrap.dedent(
    """
    import sys, threading, time
    import filelock
    import laceleaf

    real_release = filelock.FileLock.release

    def slow_release(self, *args, **kwargs):   # a lock the planner took is held long enough for the writer to meet it
        time.sleep(0.05)
        return real_release(self, *args, **kwargs)

    filelock.FileLock.release = slow_release

    @laceleaf.tool(columns={"v": int}, name="ocr")
    def ocr(row):
        return {"v": row["id"] * 2}

    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.read(), stop.set()), daemon=True).start()
    with laceleaf.open(sys.argv[1]) as b:
        print("PLANNING", flush=True)
        while not stop.is_set():
            b.plan(ocr, over="t", into="ocr")
    """
)


def test_plan_never_makes_a_concurrent_writer_busy(tmp_path: Path) -> None:
    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as setup:
        setup.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
        with pytest.raises(KeyboardInterrupt):   # leaves an open journal for the planner to look at
            setup.run(_stopping_tool([2]), over="t", into="ocr")
    script = tmp_path / "plan_loop.py"
    script.write_text(PLAN_LOOP_SCRIPT)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": SRC},
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline() == "PLANNING\n"
        with laceleaf.open(path, lock_timeout=0) as b:
            for i in range(40):
                b.add_table("w", pa.table({"id": [i]}), key="id")
    finally:
        _, err = proc.communicate("", timeout=60)
    assert proc.returncode == 0, err


def test_a_live_run_into_another_layer_does_not_hide_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as setup:
        setup.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
        refs = _refs(setup)
        with pytest.raises(KeyboardInterrupt):
            setup.run(_stopping_tool([2]), over="t", into="ocr")
    script = tmp_path / "live_run.py"
    script.write_text(LIVE_SCRIPT)
    proc = _live_run(path, script, "other")
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline() == "IN_CALL\n", proc.stderr.read() if proc.stderr else ""
        with laceleaf.open(path) as b:
            notices = b.plan(ocr, over="t", into="ocr").notices
    finally:
        proc.kill()
        proc.communicate(timeout=60)
    assert _interrupted(notices) == [f"1 call was interrupted last time (crash or kill): {refs[2]}"]
    assert not [n for n in notices if "in progress" in n]


def test_plan_from_inside_a_live_run_says_it_is_in_progress_in_this_process(tmp_path: Path) -> None:
    path = tmp_path / "bucket"
    seen: list[list[str]] = []

    @laceleaf.tool(columns={"v": int}, name="ocr")
    def planning(row):
        if row["id"] == 3:
            with laceleaf.open(path) as other:
                seen.append(other.plan(ocr, over="t", into="ocr").notices)
        return {"v": row["id"] * 2}

    with laceleaf.open(path, create=True) as b:
        b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
        b.run(planning, over="t", into="ocr")
    [notices] = seen
    assert _interrupted(notices) == []
    assert "a run into ocr is in progress in this process; counts may change" in notices


def _write_journal(tmp_path: Path, owner: str, refs: list[str]) -> None:
    _journal(tmp_path).parent.mkdir(exist_ok=True)
    _journal(tmp_path).write_text(f"owner {owner}\n" + "".join(f"start {r}\n" for r in refs))


def test_plan_reads_the_journal_once_so_a_run_starting_meanwhile_is_not_called_interrupted(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from laceleaf.pipeline.journal import Journal

    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    refs = _refs(b)
    _write_journal(tmp_path, "1 another-host", [refs[2]])   # a crash, judged by the snapshot plan reads
    real_open = Path.open
    reads: list[int] = []
    started: list[Any] = []

    def open_(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == _journal(tmp_path) and "r" in mode and not started:
            reads.append(1)
            if len(reads) == 2:   # a new run opens the journal and starts row 3 between plan's reads
                j = Journal(tmp_path / "bucket", "ocr")
                started.append(j)
                j.open()
                started.append(j.call([refs[3]]))
                started[-1].__enter__()
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)
    notices = b.plan(ocr, over="t", into="ocr").notices
    monkeypatch.undo()
    assert refs[3] not in " ".join(notices)
    assert _interrupted(notices) == [f"1 call was interrupted last time (crash or kill): {refs[2]}"]


@pytest.mark.parametrize("pid", ["999999999999999999999", "0"])
def test_a_malformed_owner_pid_falls_back_to_the_interrupted_notice(b: laceleaf.Bucket, tmp_path: Path, pid: str) -> None:
    import socket

    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    refs = _refs(b)
    _write_journal(tmp_path, f"{pid} {socket.gethostname()}", [refs[2]])
    notices = b.plan(ocr, over="t", into="ocr").notices
    assert _interrupted(notices) == [f"1 call was interrupted last time (crash or kill): {refs[2]}"]
    assert not [n for n in notices if "in progress" in n]


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_a_killed_owner_not_yet_reaped_is_gone(b: laceleaf.Bucket, tmp_path: Path) -> None:
    import signal
    import socket

    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    refs = _refs(b)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        _write_journal(tmp_path, f"{proc.pid} {socket.gethostname()}", [refs[2]])
        os.kill(proc.pid, signal.SIGKILL)
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)   # exited, left a zombie
        notices = b.plan(ocr, over="t", into="ocr").notices
    finally:
        proc.kill()
        proc.wait()
    assert _interrupted(notices) == [f"1 call was interrupted last time (crash or kill): {refs[2]}"]
    assert not [n for n in notices if "in progress" in n]


def test_an_owner_whose_state_cannot_be_read_gets_an_uncertain_notice(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    refs = _refs(b)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    real_read_text = Path.read_text

    def read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == Path(f"/proc/{proc.pid}/stat"):
            raise PermissionError("hidden")
        return real_read_text(self, *args, **kwargs)

    try:
        _write_journal(tmp_path, f"{proc.pid} {socket.gethostname()}", [refs[2]])
        monkeypatch.setattr(Path, "read_text", read_text)
        notices = b.plan(ocr, over="t", into="ocr").notices
    finally:
        proc.kill()
        proc.wait()
    assert _interrupted(notices) == []   # an owner that may be alive is never called crashed
    assert f"1 unfinished call: {refs[2]}. The run into ocr may still be in progress in another process; counts may change" in notices
