"""Dispatch tool calls and settle their outcomes."""
from __future__ import annotations

import contextvars
import datetime
import inspect
import math
import random
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from ..core.spec import Tool
from ..errors import LaceleafError, Stop
from ..units import File, Result, Unit
from . import usage
from .inputs import RowData, copy_row


def _corrupt_file_error(unit: Unit) -> LaceleafError | None:
    if isinstance(unit, File) and unit.error is not None:
        return LaceleafError("corrupt_file", f"{unit.file}: {unit.error}")
    return None


@dataclass(slots=True)
class _Pending:
    """A unit the run calls the tool for: its source row, side rows, and what its status records."""

    ref: str
    row: RowData
    sides: dict[str, list[RowData]]
    sig: str
    using_sig: str
    carried: dict[str, Any]
    file: str | None
    page: int | None = None
    reason: str | None = None   # why it reruns, counted once its call settles
    source_sig: str | None = None
    usage: usage.Usage | None = None
    from_session: bool = False   # its result came from a preview run of the same tool, without a call
    cached: Any = None   # that preview's result
    ran_at: datetime.datetime | None = None   # when that preview called the tool
    previously_failed: bool = False   # set when settling a saved failure against its prior status
    priority: bool = False   # dispatched ahead of normal order for a foreground priority request


@dataclass(slots=True)
class _Outcome:
    """What one call (a unit, or a batch and the halves it split into) gave, leaf by leaf in unit order.
    A leaf is `(units, results, None)`, one result per unit, or `(units, None, error)`."""

    leaves: list[tuple[list[_Pending], list[Any] | None, Exception | None]] = field(default_factory=list)
    stop: Stop | None = None
    interrupt: BaseException | None = None


class _RateGate:
    """A single token shared by all workers, including retries, scoped to one run."""

    def __init__(self, calls_per_second: float):
        self.interval = 1.0 / calls_per_second
        self.next_start = 0.0
        self.lock = threading.Lock()

    def acquire(self, closed: threading.Event) -> bool:
        with self.lock:
            delay = self.next_start - time.monotonic()
            if delay > 0 and closed.wait(delay):
                return False
            self.next_start = time.monotonic() + self.interval
            return not closed.is_set()


def _wait_for_retry(closed: threading.Event, error: Exception, attempt: int) -> bool:
    backoff = min(60.0, 2 ** attempt + random.random())
    raw = getattr(error, "retry_after", None)
    delay = 0.0
    if raw is not None and not isinstance(raw, bool):
        try:
            parsed = float(raw)
        except (TypeError, ValueError, OverflowError):
            parsed = 0.0
        if math.isfinite(parsed) and 0 < parsed <= threading.TIMEOUT_MAX:
            delay = parsed
    return closed.wait(max(backoff, delay))


def _failed_item(raw: Any) -> bool:
    records = raw if isinstance(raw, list) else [raw]
    return any(isinstance(record, Result) and hasattr(record, "failure_message") for record in records)


def _attempt_call(
    call: Callable[[list[_Pending]], list[Any]], units: list[_Pending],
    gate: _RateGate | None, closed: threading.Event, *, retries: int = 2,
) -> list[Any] | None:
    attempt = 0
    while not closed.is_set() and (gate is None or gate.acquire(closed)):
        try:
            return call(units)
        except (TimeoutError, ConnectionError) as exc:
            if attempt == retries or getattr(exc, "retries_exhausted", False):
                raise
            if _wait_for_retry(closed, exc, attempt):
                break
            attempt += 1
    return None


def _call_split(
    call: Callable[[list[_Pending]], list[Any]],
    units: list[_Pending],
    *,
    split: bool | None,
    strict: bool,
    closed: threading.Event,
    gate: _RateGate | None = None,
) -> _Outcome:
    """Call the tool for `units`. A failed batch is split in halves down to single units, so a bad unit fails
    alone. `Stop`, a strict failure, a cost limit, or an interrupt closes the gate: no further call starts."""
    out = _Outcome()

    def go(sub: list[_Pending]) -> bool:
        try:
            raws = _attempt_call(call, sub, gate, closed, retries=2 if sub is units else 0)
            if raws is None:
                return True
        except Stop as stop:
            closed.set()
            out.stop = stop
            return True
        except Exception as err:
            bisect = split if split is not None else not isinstance(err, (TimeoutError, ConnectionError))
            if bisect and len(sub) > 1 and not closed.is_set():
                mid = len(sub) // 2
                return go(sub[:mid]) or go(sub[mid:])
            out.leaves.append((sub, None, err))
            if strict:
                closed.set()
                return True
            return closed.is_set()
        if strict and any(map(_failed_item, raws)):
            # Commit successful siblings before the first returned failure raises.
            closed.set()
            pairs = sorted(zip(sub, raws, strict=True), key=lambda pair: _failed_item(pair[1]))
            sub, raws = [u for u, _ in pairs], [r for _, r in pairs]
        out.leaves.append((sub, raws, None))
        return closed.is_set()

    try:
        go(units)
    except BaseException as exc:
        closed.set()
        out.interrupt = exc
    return out


@contextmanager
def _sigint_held() -> Iterator[None]:
    """Hold a Ctrl-C for the length of a step that must not stop halfway (starting a call and queueing it,
    recording a call's results), then raise it. Only the main thread receives signals; elsewhere this does nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    caught: list[tuple[int, Any]] = []
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: caught.append((signum, frame)))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if caught and callable(previous):
            previous(*caught[0])
        elif caught and previous == signal.SIG_DFL:
            signal.raise_signal(signal.SIGINT)


class _Calls:
    """The outcomes of the run's calls in selection order. With `parallel` > 1, up to that many calls run at once
    on worker threads, which only call the tool; the caller settles each outcome on its own thread."""

    def __init__(
        self,
        groups: Iterator[list[_Pending]],
        run_one: Callable[[list[_Pending]], _Outcome],
        parallel: int,
        closed: threading.Event,
        *,
        live_priority_refs: Callable[[], Collection[str]] | None = None,
        has_pending_priority: Callable[[], bool] | None = None,
    ) -> None:
        self.groups, self.run_one, self.parallel, self.closed = groups, run_one, parallel, closed
        self._live_priority_refs = live_priority_refs
        self._has_pending_priority = has_pending_priority
        self.queue: deque[tuple[int, Future[_Outcome], bool, tuple[str, ...]]] = deque()
        self.pool: ThreadPoolExecutor | None = None
        # Each call files its outcome here under its number when it finishes, so drain() finds every finished
        # call even if the caller stopped between starting it and queueing its future.
        self.finished: dict[int, _Outcome] = {}
        self.started = 0
        self.lock = threading.Lock()

    def _numbered(self, n: int, units: list[_Pending]) -> _Outcome:
        outcome = self.run_one(units)
        with self.lock:
            self.finished[n] = outcome
        return outcome

    def _can_submit(self, exhausted: bool) -> bool:
        # Keep up to `4 * parallel` calls buffered so a slow head call never starves idle workers,
        # while only submitting when a worker thread is free so newly prioritized units dispatch next.
        # If backpressure is full with an idle worker and a priority request arrives, still dispatch it.
        if exhausted or self.closed.is_set():
            return False
        if sum(not f.done() for _, f, _, _ in self.queue) >= self.parallel:
            return False
        return len(self.queue) < 4 * self.parallel or (
            self._has_pending_priority is not None and self._has_pending_priority()
        )

    def _fill_queue(self, exhausted: bool) -> bool:
        assert self.pool is not None
        while self._can_submit(exhausted):
            units = next(self.groups, None)
            if units is None:
                return True
            if self.closed.is_set():
                return False
            is_priority = any(u.priority for u in units)
            unit_refs = tuple(u.ref for u in units)
            with _sigint_held():
                n, self.started = self.started, self.started + 1
                ctx = contextvars.copy_context()
                self.queue.append((n, self.pool.submit(ctx.run, self._numbered, n, units), is_priority, unit_refs))
        return exhausted

    def _find_ready_priority(self) -> tuple[int | None, bool]:
        # Settle completed prioritized calls immediately even while a slow head call is still running,
        # so foreground readers see prioritized pages without waiting for head-of-line completion.
        ready_prio_idx = next(
            (idx for idx, (_, fut, is_prio, _) in enumerate(self.queue) if is_prio and fut.done()),
            None,
        )
        if ready_prio_idx is not None or self._live_priority_refs is None:
            return ready_prio_idx, False
        done_non_head = [
            (idx, refs)
            for idx, (_, fut, _, refs) in enumerate(self.queue)
            if idx > 0 and fut.done()
        ]
        if not done_non_head:
            return None, False
        live_prio = self._live_priority_refs()
        if live_prio:
            ready_prio_idx = next(
                (idx for idx, refs in done_non_head if any(r in live_prio for r in refs)),
                None,
            )
        return ready_prio_idx, True

    def _wait_for_progress(self, exhausted: bool, has_done_non_head: bool) -> None:
        running = [f for _, f, _, _ in self.queue if not f.done()]
        if not running:
            return
        # Poll briefly only when a slow head is blocking an already-finished non-head call or
        # an idle worker under backpressure, so newly enqueued priority requests wake promptly.
        can_wake_for_prio = has_done_non_head or (
            self._has_pending_priority is not None
            and not exhausted
            and len(self.queue) >= 4 * self.parallel
            and len(running) < self.parallel
        )
        wait(running, timeout=(0.05 if can_wake_for_prio else None), return_when=FIRST_COMPLETED)

    def __iter__(self) -> Iterator[_Outcome]:
        if self.parallel == 1:
            for units in self.groups:
                if self.closed.is_set():
                    return
                yield self.run_one(units)
            return
        self.pool = ThreadPoolExecutor(self.parallel, thread_name_prefix="laceleaf-call")
        exhausted = False
        while True:
            exhausted = self._fill_queue(exhausted)
            if not self.queue:
                return
            n, head, _, _ = self.queue[0]
            if head.done():
                # The call leaves the queue only once the caller has settled it, so an interrupt that lands while
                # it is handed over still finds it in drain().
                yield head.result()
                self.queue.popleft()
                with self.lock:   # settled: drain() no longer needs it
                    self.finished.pop(n, None)
                continue
            ready_prio_idx, has_done_non_head = self._find_ready_priority()
            if ready_prio_idx is not None:
                prio_n, prio_fut, _, _ = self.queue[ready_prio_idx]
                yield prio_fut.result()
                del self.queue[ready_prio_idx]
                with self.lock:
                    self.finished.pop(prio_n, None)
                continue
            self._wait_for_progress(exhausted, has_done_non_head)

    def drain(self) -> list[_Outcome]:
        """After an interrupt: start nothing more, wait for started calls, and give what they found, in order."""
        self.close()
        self.queue.clear()
        with self.lock:   # settle() skips units the caller already settled
            return [self.finished[n] for n in sorted(self.finished)]

    def close(self) -> None:
        self.closed.set()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)


class _Settler:
    """Settles each unit of the run's call outcomes exactly once: a unit whose call gave results goes to `accept`
    with its result, a unit whose call raised goes to `fail` with the error. Idempotent per unit: after an
    interrupt, `drain()` can hand back the call that was being settled."""

    def __init__(
        self,
        accept: Callable[[_Pending, Any], None],
        fail: Callable[[_Pending, Exception], None],
        notices: list[str],
        *,
        after_settle: Callable[[], None] | None = None,
    ) -> None:
        self.accept, self.fail, self.notices = accept, fail, notices
        self.after_settle = after_settle
        self.settled_refs: set[str] = set()
        self.stop_reason: str | None = None

    def settle(self, outcome: _Outcome) -> None:
        for units, raws, err in outcome.leaves:
            for i, unit in enumerate(units):
                if unit.ref in self.settled_refs:
                    continue
                self.settled_refs.add(unit.ref)
                if err is None:
                    assert raws is not None
                    self.accept(unit, raws[i])
                else:
                    self.fail(unit, err)

    def run(self, calls: _Calls) -> None:
        """Settle every call in selection order, each with Ctrl-C held. A call's interrupt is raised after its
        finished units are settled; the tool's first `Stop` closes the gate and is noted."""
        outages = 0
        for outcome in calls:
            with _sigint_held():
                self.settle(outcome)
                if self.after_settle is not None:
                    self.after_settle()
            if outcome.interrupt is not None:
                raise outcome.interrupt
            if outcome.stop is not None and self.stop_reason is None:
                self.stop_reason = str(outcome.stop)
                calls.closed.set()
                self.notices.append(f"stopped by the tool: {outcome.stop}")
            if calls.closed.is_set() or not outcome.leaves:
                continue
            # Count whole calls, not individual rows from one failed batch.
            unreachable = all(isinstance(err, (TimeoutError, ConnectionError)) for _, _, err in outcome.leaves)
            # Two bad rows must not strand the untried tail on every rerun.
            if unreachable and all(unit.previously_failed for units, _, _ in outcome.leaves for unit in units):
                continue
            outages = outages + 1 if unreachable else 0
            if outages >= 2:
                calls.closed.set()
                self.stop_reason = "Provider unreachable after two consecutive transport failures. Check the endpoint and rerun."
                self.notices.append(self.stop_reason)

    def drain(self, calls: _Calls) -> None:
        """After an interrupt: settle the calls that had already finished."""
        for outcome in calls.drain():
            self.settle(outcome)


def _strict_error(ref: str | None, error: Exception) -> LaceleafError:
    """The first failure of a `strict=True` run, naming its unit and keeping a LaceleafError's code."""
    if isinstance(error, LaceleafError):
        msg = f"{ref}: {error.message}" if ref is not None else error.message
        return LaceleafError(error.code, msg)
    msg = f"{ref}: {type(error).__name__}: {error}" if ref is not None else f"{type(error).__name__}: {error}"
    return LaceleafError("tool_error", msg)


def call_units(
    units: list[_Pending],
    tool: Tool,
    *,
    invoke: Callable[[RowData, dict[str, list[RowData]]], Any] | None,
    invoke_batch: Callable[[list[RowData], list[dict[str, list[RowData]]]], Sequence[Any]] | None,
    batch: int | None,
    journal: Any | None,
    token_usage: usage.Totals,
) -> list[Any]:
    """One tool call for `units`, run on a worker thread when `parallel` > 1: one result per unit."""
    with usage.collecting(frozenset(u.ref for u in units), token_usage) as used:
        try:
            with journal.call([u.ref for u in units]) if journal is not None else nullcontext():
                if batch is not None:
                    assert invoke_batch is not None
                    raws = list(invoke_batch([copy_row(u.row) for u in units], [u.sides for u in units]))
                    if len(raws) != len(units):
                        raise LaceleafError("invalid_result", "a batch call must give one result per unit")
                elif invoke is not None:   # side rows `invoke` adds (a selection's members) may be cited
                    raws = [invoke(copy_row(units[0].row), units[0].sides)]
                else:
                    raws = [tool.fn(copy_row(units[0].row), **deepcopy(units[0].sides), **tool.settings)]
                return [list(raw) if inspect.isgenerator(raw) else raw for raw in raws]
        finally:
            unnamed = None if batch is not None else used.get(None)
            for u in units:
                u.usage = usage.merge(u.usage, unnamed, used.get(u.ref))
