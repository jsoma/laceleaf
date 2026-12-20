"""Record DuckDB queries issued through a bucket's scoped and warm read cursors."""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

import laceleaf


class ReadLog:
    """Each SQL statement executed on a read cursor, with the rows fetched from its result."""

    def __init__(self) -> None:
        self.entries: list[list[Any]] = []   # [sql, rows fetched]
        self.cursors = 0  # Scoped Core._read_cursor checkouts. Warm reads reuse a handle.
        self._lock = threading.Lock()

    def _add(self, sql: str) -> int:
        with self._lock:
            self.entries.append([sql, 0])
            return len(self.entries) - 1

    def _rows(self, idx: int, n: int) -> None:
        with self._lock:
            self.entries[idx][1] += n

    def clear(self) -> None:
        with self._lock:
            self.entries.clear()
            self.cursors = 0

    def queries(self, needle: str) -> list[str]:
        """Statements naming `needle`, ignoring DDL that only (re)binds views."""
        return [s for s, _ in self.entries if needle in s and not s.lstrip().upper().startswith(("CREATE", "DROP"))]

    def rows(self, needle: str) -> int:
        return sum(n for s, n in self.entries if needle in s and not s.lstrip().upper().startswith(("CREATE", "DROP")))


class _Result:
    def __init__(self, inner: Any, log: ReadLog, idx: int) -> None:
        self._inner = inner
        self._log = log
        self._idx = idx

    def fetchall(self) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = self._inner.fetchall()
        self._log._rows(self._idx, len(rows))
        return rows

    def fetchone(self) -> tuple[Any, ...] | None:
        row: tuple[Any, ...] | None = self._inner.fetchone()
        if row is not None:
            self._log._rows(self._idx, 1)
        return row

    def fetchmany(self, *args: Any) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = self._inner.fetchmany(*args)
        self._log._rows(self._idx, len(rows))
        return rows

    def fetch_arrow_table(self) -> Any:
        tbl = self._inner.fetch_arrow_table()
        self._log._rows(self._idx, tbl.num_rows)
        return tbl

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _Cursor:
    def __init__(self, inner: Any, log: ReadLog) -> None:
        self._inner = inner
        self._log = log

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        idx = self._log._add(sql)
        return _Result(self._inner.execute(sql, *args, **kwargs), self._log, idx)

    def sql(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        self._log._add(sql)   # a lazy relation: its rows are not counted
        return self._inner.sql(sql, *args, **kwargs)

    def cursor(self) -> _Cursor:
        return _Cursor(self._inner.cursor(), self._log)

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def spy_reads(monkeypatch: pytest.MonkeyPatch, bucket: laceleaf.Bucket) -> ReadLog:
    """Record every statement `bucket` runs on a read cursor until the monkeypatch is undone."""
    log = ReadLog()
    core = bucket.core
    real = core._read_cursor

    @contextmanager
    def spy(rev: Any, **kwargs: Any) -> Iterator[Any]:
        with log._lock:
            log.cursors += 1
        with real(rev, **kwargs) as con:
            yield _Cursor(con, log)

    monkeypatch.setattr(core, "_read_cursor", spy)
    warm_cursor = bucket._cursor_with_handle

    def spy_warm(**kwargs: Any) -> tuple[_Cursor, Any]:
        cur, handle = warm_cursor(**kwargs)
        return _Cursor(cur, log), handle

    monkeypatch.setattr(bucket, "_cursor_with_handle", spy_warm)
    return log
