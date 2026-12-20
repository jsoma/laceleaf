"""The call journal of a layer: it names the calls a crash or a kill interrupted, for the next run of that layer.

`<bucket>/journal/<layer>.log` gets `start <unit_ref> ...` before each tool call and the same line with `end` once
the call returns or raises. A process that dies keeps what it appended, since the OS holds the written bytes, so
no fsync is needed. A `start` without its `end` is a call that never finished. Its units are not marked: they
stay eligible and run again like any unit without a result.

The first line, `owner <pid> <host>`, names the writing process, and `closed` is appended when the run ends. A journal
with no `closed` line whose owner is still alive on this host belongs to a run in progress, not to a crash.
"""
from __future__ import annotations

import contextlib
import os
import re
import socket
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

SHOWN = 20


class Journal:
    def __init__(self, root: Path, layer: str) -> None:
        self.path = root / "journal" / f"{layer}.log"
        self._fd: int | None = None
        self._lock = threading.Lock()

    def _lines(self) -> list[str]:
        try:
            # Only newline-terminated records count: a crash can cut the last one to a prefix of another ref.
            return self.path.read_text(encoding="utf-8", errors="replace").split("\n")[:-1]
        except FileNotFoundError:
            return []

    def interrupted(self) -> list[str]:
        """The calls that started and never ended, as their `start` payloads, oldest first. A torn or malformed
        line is skipped or read as best it can be: the journal is a diagnostic and never stops a run."""
        return _pending(self._lines())

    def notices(self) -> list[str]:
        return _interrupted_notice(self.interrupted())

    def plan_notices(self, layer: str) -> list[str]:
        """What a plan says about this journal, from one read of it: a live writer's open calls are in progress,
        a gone writer's were interrupted, and a writer whose liveness cannot be told gets one uncertain notice naming
        its unfinished calls, never the word interrupted."""
        lines = self._lines()
        writer = _writer(lines)
        if writer == "gone":
            return _interrupted_notice(_pending(lines))
        if writer == "unknown":
            pending = _pending(lines)
            if not pending:
                return [f"a run into {layer} may still be in progress in another process; counts may change"]
            refs = [r for call in pending for r in call.split(" ")]
            shown = ", ".join(refs[:SHOWN]) + (f" and {len(refs) - SHOWN} more" if len(refs) > SHOWN else "")
            noun = "unfinished call" if len(pending) == 1 else "unfinished calls"
            return [f"{len(pending)} {noun}: {shown}. The run into {layer} may still be in progress in another "
                    "process; counts may change"]
        return [f"a run into {layer} is in progress in {writer}; counts may change"]

    def open(self) -> list[str]:
        """Start journaling a run on an empty journal, and return the notice naming the calls the last run left open.
        Called and closed under the bucket's writer lock, so one run never clears another's journal."""
        notices = self.notices()
        self.path.parent.mkdir(exist_ok=True)
        self._fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_TRUNC, 0o644)
        self._write(f"owner {os.getpid()} {socket.gethostname()}\n")
        return notices

    def close(self) -> None:
        """Stop journaling, and remove the journal when every call ended. Called under the writer lock."""
        fd = self._fd
        if fd is None:
            return
        try:
            self._write("closed\n")
        finally:
            self._fd = None
            os.close(fd)
        if not self.interrupted():
            self.path.unlink(missing_ok=True)

    @contextlib.contextmanager
    def call(self, refs: Sequence[str]) -> Iterator[None]:
        """Journal one tool call. A KeyboardInterrupt or SystemExit leaves it open, as a crash would."""
        payload = " ".join(refs)
        self._write(f"start {payload}\n")
        try:
            yield
        except Exception:
            self._write(f"end {payload}\n")
            raise
        self._write(f"end {payload}\n")

    def _write(self, line: str) -> None:
        data = memoryview(line.encode("utf-8"))
        with self._lock:   # a short write is continued before another thread's line goes in
            while data and self._fd is not None:
                data = data[os.write(self._fd, data):]


def _pending(lines: list[str]) -> list[str]:
    pending: dict[str, int] = {}
    for line in lines:
        kind, _, refs = line.partition(" ")
        if not refs.strip():
            continue
        if kind == "start":
            pending[refs] = pending.get(refs, 0) + 1
        elif kind == "end" and refs in pending:
            pending[refs] -= 1
            if not pending[refs]:
                del pending[refs]
    return [refs for refs, n in pending.items() for _ in range(n)]


def _interrupted_notice(calls: list[str]) -> list[str]:
    if not calls:
        return []
    refs = [r for call in calls for r in call.split(" ")]
    shown = ", ".join(refs[:SHOWN]) + (f" and {len(refs) - SHOWN} more" if len(refs) > SHOWN else "")
    verb = "call was" if len(calls) == 1 else "calls were"
    return [f"{len(calls)} {verb} interrupted last time (crash or kill): {shown}"]


def _proc_writer_state(pid: int) -> str:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except FileNotFoundError:
        return "gone" if Path("/proc/self/stat").exists() else "unknown"
    except OSError:
        return "unknown"
    state = stat.rpartition(")")[2].split()[:1]   # `pid (comm) state ...`; comm may hold spaces and parens
    if not state:
        return "unknown"
    return "gone" if state[0] in ("Z", "X") else "another process"


def _writer(lines: list[str]) -> str:
    """`"this process"` or `"another process"` while the journal's writer runs; `"gone"` once it ended, or when it
    cannot be checked at all (no owner line, a malformed pid, another host, Windows, where signal 0 is no probe);
    `"unknown"` when the process exists but whether it exited cannot be read."""
    if not lines or "closed" in lines or os.name == "nt":
        return "gone"
    owner = re.fullmatch(r"owner ([1-9][0-9]{0,9}) (.+)", lines[0])
    if owner is None or owner[2] != socket.gethostname():
        return "gone"
    pid = int(owner[1])
    if pid == os.getpid():
        return "this process"
    try:
        os.kill(pid, 0)
    except PermissionError:
        pass   # exists, owned by another user
    except (OSError, OverflowError, ValueError):
        return "gone"
    return _proc_writer_state(pid)
