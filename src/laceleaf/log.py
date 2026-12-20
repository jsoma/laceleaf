"""Stdlib logging setup for laceleaf with a non-intrusive default stderr handler.

Call `logging.getLogger("laceleaf")` (or `laceleaf.log.get_logger(...)`) to emit INFO summaries.
When neither the `"laceleaf"` logger nor the root logger has an application-configured handler,
a lightweight stderr handler prints INFO+ messages unless `LACELEAF_LOG=quiet` is set.
As soon as an application configures logging (`logging.basicConfig(...)`, a root handler, or
a handler on `"laceleaf"`), the fallback handler steps aside so records are never duplicated.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator

LOGGER_NAME = "laceleaf"
ENV_LACELEAF_LOG = "LACELEAF_LOG"
_QUIET_VALUES = frozenset({"quiet", "off", "0", "false", "none"})
_LEVEL_NAMES = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "warn": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def _has_external_handler(logger: logging.Logger) -> bool:
    """Return True if `logger` or any ancestor has a non-Null, non-fallback handler."""
    cur: logging.Logger | None = logger
    while cur is not None:
        for h in cur.handlers:
            if not isinstance(h, (logging.NullHandler, _DefaultStderrHandler)):
                return True
        if not cur.propagate:
            break
        cur = cur.parent
    return False


def _env_blocks_level(level: int) -> bool:
    raw_env = os.environ.get(ENV_LACELEAF_LOG, "").strip().lower()
    if raw_env in _QUIET_VALUES:
        return True
    env_level = _LEVEL_NAMES.get(raw_env)
    return env_level is not None and level < env_level


def _should_start_heartbeat(logger: logging.Logger) -> bool:
    if not logger.isEnabledFor(logging.INFO):
        return False
    if _has_external_handler(logger):
        return True
    return not _env_blocks_level(logging.INFO)


class _DefaultStderrHandler(logging.Handler):
    """Fallback stderr handler that steps aside whenever app logging or `LACELEAF_LOG=quiet` is active."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        if _env_blocks_level(record.levelno):
            return
        laceleaf_logger = logging.getLogger(LOGGER_NAME)
        if _has_external_handler(laceleaf_logger):
            return
        try:
            msg = self.format(record)
            stream = sys.stderr
            if stream is not None:
                stream.write(msg + "\n")
                stream.flush()
        except Exception:
            self.handleError(record)


def _install_default_handler() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)
    if not any(isinstance(h, _DefaultStderrHandler) for h in logger.handlers):
        logger.addHandler(_DefaultStderrHandler())
    return logger


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """Return a stdlib logger under the `laceleaf` namespace with the default stderr fallback installed."""
    _install_default_handler()
    return logging.getLogger(name)


class Heartbeat:
    """Handle yielded by `heartbeat(...)` so callers can reset the silence timer when they log progress."""

    __slots__ = ("_lock", "_started", "_last_activity")

    def __init__(self, started: float) -> None:
        self._lock = threading.Lock()
        self._started = started
        self._last_activity = started

    @property
    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self._started)

    def touch(self, now: float | None = None) -> None:
        """Record progress activity so the next heartbeat waits a full interval from `now`."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._last_activity = max(self._last_activity, ts)

    def claim(self, interval_s: float, now: float | None = None) -> bool:
        """Return True and advance the activity timestamp when at least `interval_s` has passed since last activity."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if ts - self._last_activity < interval_s:
                return False
            self._last_activity = ts
            return True


def _format_heartbeat_message(message: str | Callable[[float], str], elapsed: float) -> str:
    if callable(message):
        return message(elapsed)
    try:
        return message % elapsed
    except TypeError:
        return message


@contextlib.contextmanager
def heartbeat(
    logger: logging.Logger,
    message: str | Callable[[float], str],
    *,
    interval_s: float = 5.0,
) -> Iterator[Heartbeat]:
    """Emit periodic INFO heartbeat lines while a blocking operation stays silent for `interval_s`."""
    started = time.monotonic()
    handle = Heartbeat(started)
    if interval_s <= 0.0 or not _should_start_heartbeat(logger):
        yield handle
        return
    stop = threading.Event()

    def _run() -> None:
        wait_s = interval_s
        while not stop.wait(wait_s):
            now = time.monotonic()
            with handle._lock:
                remaining = (handle._last_activity + interval_s) - now
                if remaining > 0.0:
                    wait_s = remaining
                    continue
                handle._last_activity = now
            if stop.is_set():
                return
            elapsed = max(0.0, now - started)
            with contextlib.suppress(Exception):
                logger.info("%s", _format_heartbeat_message(message, elapsed))
            wait_s = interval_s

    thread = threading.Thread(target=_run, name="laceleaf-heartbeat", daemon=True)
    thread.start()
    try:
        yield handle
    finally:
        stop.set()
        thread.join(timeout=1.0)


_install_default_handler()
