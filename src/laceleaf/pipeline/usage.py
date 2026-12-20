"""Token and provider-reported cost usage that tools report for their calls, collected per unit while a tool call runs."""
from __future__ import annotations

import contextlib
import contextvars
import math
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from ..errors import LaceleafError


@dataclass(slots=True)
class _ModelUsage:
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost: Decimal | None = None


# model -> per-model token counts and provider-reported cost; each stays None until some call reports it
type Usage = dict[str, _ModelUsage]


class _Collector:
    __slots__ = ("by_unit", "refs", "totals")

    def __init__(self, refs: frozenset[str], totals: Totals | None = None) -> None:
        self.refs = refs   # the units of the running call
        self.by_unit: dict[str | None, Usage] = {}
        self.totals = totals


_ACTIVE: contextvars.ContextVar[_Collector | None] = contextvars.ContextVar("laceleaf_usage", default=None)


def _count(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise LaceleafError("invalid_argument", f"{name} must be a non-negative int or None, not {value!r}")
    return value


def check_cost(value: Any, name: str = "cost") -> Decimal | None:
    """Validate a finite non-negative USD cost (int or float, never bool) and return its exact Decimal, or None."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise LaceleafError("invalid_argument", f"{name} must be a finite non-negative number or None, not {value!r}")
    return Decimal("0") if value == 0 else Decimal(str(float(value)))


def _add(
    usage: Usage,
    model: str,
    tokens_in: int | None,
    tokens_out: int | None,
    cost: Decimal | None = None,
) -> None:
    entry = usage.get(model)
    if entry is None:
        entry = _ModelUsage()
        usage[model] = entry
    if tokens_in is not None:
        entry.tokens_in = (entry.tokens_in or 0) + tokens_in
    if tokens_out is not None:
        entry.tokens_out = (entry.tokens_out or 0) + tokens_out
    if cost is not None:
        entry.cost = cost if entry.cost is None else entry.cost + cost


def report_usage(
    model: str,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    *,
    cost: float | None = None,
    unit: Any = None,
) -> None:
    """Record the prompt (`tokens_in`), completion (`tokens_out`), and provider-reported `cost` (USD) of one call made
    by the running tool.

    Each unit's totals are stored on its row in `<layer>_status` and summed by model in the run's `summary.usage`
    (with the run total in `summary.cost`). Pass only values the provider actually returned; never estimate from a
    local price table. In a `batch=` call, `unit=` names the unit the call was for; without it the usage counts in the
    run's total but on no unit's row. Outside a tool call this does nothing.
    """
    from ..units import Unit

    if not isinstance(model, str) or not model.strip():
        raise LaceleafError("invalid_argument", f"model must be a non-empty str, not {model!r}")
    tokens_in, tokens_out = _count(tokens_in, "tokens_in"), _count(tokens_out, "tokens_out")
    cost_dec = check_cost(cost, "cost")
    if unit is not None and not isinstance(unit, Unit):
        raise LaceleafError("invalid_argument", f"unit= must be a laceleaf unit, not {type(unit).__name__}")
    collector = _ACTIVE.get()
    if collector is None:
        return
    if unit is not None and unit.ref not in collector.refs:
        raise LaceleafError("invalid_argument", f"unit= {unit.ref!r} is not a unit of the running call")
    if tokens_in is None and tokens_out is None and cost_dec is None:
        return
    _add(collector.by_unit.setdefault(None if unit is None else unit.ref, {}), model, tokens_in, tokens_out, cost_dec)
    if collector.totals is not None:
        collector.totals.record(model, tokens_in, tokens_out, cost_dec)


@contextlib.contextmanager
def collecting(refs: frozenset[str], totals: Totals | None = None) -> Iterator[dict[str | None, Usage]]:
    """Collect what `report_usage` reports in this thread for a call on these units, by unit_ref (None: no unit
    named). When `totals` is given, each report is also recorded on it immediately."""
    collector = _Collector(refs, totals)
    token = _ACTIVE.set(collector)
    try:
        yield collector.by_unit
    finally:
        _ACTIVE.reset(token)


def merge(*usages: Usage | None) -> Usage | None:
    out: Usage = {}
    for usage in usages:
        for model, counts in (usage or {}).items():
            _add(out, model, counts.tokens_in, counts.tokens_out, counts.cost)
    return out or None


class Totals:
    """A run's tokens and provider-reported cost per model, updated from any worker thread as usage is reported."""

    __slots__ = ("_by_model", "_cost_limit_reached", "_lock", "_max_cost", "_on_cost_limit")

    def __init__(
        self,
        *,
        max_cost: Decimal | None = None,
        on_cost_limit: Callable[[], None] | None = None,
    ) -> None:
        self._by_model: Usage = {}
        self._lock = threading.Lock()
        self._max_cost = max_cost
        self._on_cost_limit = on_cost_limit
        self._cost_limit_reached = False

    def _total_cost_locked(self) -> Decimal | None:
        total: Decimal | None = None
        for counts in self._by_model.values():
            if counts.cost is not None:
                total = counts.cost if total is None else total + counts.cost
        return total

    def _check_cost_limit_locked(self) -> bool:
        if self._max_cost is not None and not self._cost_limit_reached:
            total = self._total_cost_locked()
            if total is not None and total >= self._max_cost:
                self._cost_limit_reached = True
                return True
        return False

    def record(
        self,
        model: str,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        cost: Decimal | None = None,
    ) -> None:
        hit = False
        with self._lock:
            _add(self._by_model, model, tokens_in, tokens_out, cost)
            hit = self._check_cost_limit_locked()
        if hit and self._on_cost_limit is not None:
            self._on_cost_limit()

    @property
    def cost_limit_reached(self) -> bool:
        with self._lock:
            return self._cost_limit_reached

    def total_cost(self) -> float | None:
        """Sum of provider-reported costs across all calls in this run, or None when no call reported a cost."""
        with self._lock:
            total = self._total_cost_locked()
            return None if total is None else float(total)

    def as_dict(self) -> dict[str, dict[str, int | float]]:
        """`{model: {"tokens_in": n, "tokens_out": m, "cost": c}}`, with only the values some call reported."""
        with self._lock:
            out: dict[str, dict[str, int | float]] = {}
            for model, counts in self._by_model.items():
                rec: dict[str, int | float] = {}
                if counts.tokens_in is not None:
                    rec["tokens_in"] = counts.tokens_in
                if counts.tokens_out is not None:
                    rec["tokens_out"] = counts.tokens_out
                if counts.cost is not None:
                    rec["cost"] = float(counts.cost)
                out[model] = rec
            return out


def columns(usage: Usage | None) -> tuple[int | None, int | None, float | None, str | None]:
    """`(tokens_in, tokens_out, cost, model)` for a status row: NULL where nothing was reported."""
    if not usage:
        return None, None, None, None
    total: Usage = {}
    for counts in usage.values():
        _add(total, "", counts.tokens_in, counts.tokens_out, counts.cost)
    agg = total[""]
    return agg.tokens_in, agg.tokens_out, (None if agg.cost is None else float(agg.cost)), ", ".join(usage)


def format_cost(value: float) -> str:
    """Format a USD cost for human-readable summaries (never rounding a non-zero micro-cost to $0.00)."""
    if value == 0:
        return "$0.00"
    if value >= 0.01:
        rendered = f"{value:,.4f}"
        head, dot, frac = rendered.partition(".")
        frac = frac.rstrip("0")
        if len(frac) < 2:
            frac = frac.ljust(2, "0")
        return f"${head}{dot}{frac}"
    rendered = f"{value:.6f}".rstrip("0")
    if rendered in ("0.", "0"):
        return f"${value:g}"
    return f"${rendered}"


def text(totals: Mapping[str, Mapping[str, int | float]]) -> str:
    """`tokens: 12,340 in, 1,020 out (openai/gpt-4.1-mini)`, one model after another; empty string if no tokens."""
    parts = []
    for model, counts in totals.items():
        nums = [f"{int(counts[k]):,} {label}" for k, label in (("tokens_in", "in"), ("tokens_out", "out")) if k in counts]
        if nums:
            parts.append(f"{', '.join(nums)} ({model})")
    return f"tokens: {'; '.join(parts)}" if parts else ""
