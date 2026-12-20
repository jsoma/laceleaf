"""Tests for laceleaf.duck.connect thread capping and LACELEAF_DUCKDB_THREADS handling."""
from __future__ import annotations

import threading
from pathlib import Path

import duckdb
import pytest

from laceleaf import duck, schema


def _threads(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute("SELECT current_setting('threads')").fetchone()
    assert row is not None
    return int(row[0])


def test_connect_default_matches_duckdb_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(duck.ENV_THREADS, raising=False)
    with duckdb.connect(":memory:") as bare, duck.connect() as wrapped:
        assert _threads(wrapped) == _threads(bare)


def test_connect_explicit_threads_overrides_env_and_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(duck.ENV_THREADS, "3")
    caller_cfg = {"threads": "4"}
    with duck.connect(threads=1, config=caller_cfg) as con:
        assert _threads(con) == 1
    assert caller_cfg == {"threads": "4"}


@pytest.mark.parametrize("bad", [0, -1, True, False])
def test_connect_rejects_invalid_explicit_threads(bad: int | bool) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        duck.connect(threads=bad)


@pytest.mark.parametrize(("raw", "expected"), [("1", 1), ("2", 2), (" 2 ", 2), ("01", 1)])
def test_connect_respects_valid_env_threads(monkeypatch: pytest.MonkeyPatch, raw: str, expected: int) -> None:
    monkeypatch.setenv(duck.ENV_THREADS, raw)
    with duck.connect() as con:
        assert _threads(con) == expected


@pytest.mark.parametrize("raw", ["", "   ", "0", "-1", "abc", "1.5", "²"])
def test_connect_ignores_invalid_env_threads(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv(duck.ENV_THREADS, raw)
    with duckdb.connect(":memory:") as bare, duck.connect() as wrapped:
        assert _threads(wrapped) == _threads(bare)


def test_connect_preserves_caller_config_threads_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(duck.ENV_THREADS, "1")
    caller_cfg = {"threads": "2"}
    with duck.connect(config=caller_cfg) as con:
        assert _threads(con) == 2
    assert caller_cfg == {"threads": "2"}


def test_connect_path_and_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(duck.ENV_THREADS, "1")
    db = tmp_path / "sample.duckdb"
    with duck.connect(db) as con:
        con.execute("CREATE TABLE t(x INT)")
        con.execute("INSERT INTO t VALUES (42)")
    with duck.connect(db, read_only=True) as rcon:
        assert _threads(rcon) == 1
        assert rcon.execute("SELECT x FROM t").fetchone() == (42,)


def test_schema_type_con_uses_single_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(duck.ENV_THREADS, raising=False)
    seen: list[int] = []

    def _check() -> None:
        con = schema._type_con()
        try:
            seen.append(_threads(con))
        finally:
            con.close()
            delattr(schema._TYPE_LOCAL, "con")

    t = threading.Thread(target=_check)
    t.start()
    t.join()
    assert seen == [1]


def test_bucket_sql_and_table_import_follow_env_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import laceleaf

    monkeypatch.setenv(duck.ENV_THREADS, "1")
    with laceleaf.open(tmp_path / "b1.bucket", create=True) as b:
        assert int(b.sql("SELECT current_setting('threads')").fetchone()[0]) == 1

    monkeypatch.delenv(duck.ENV_THREADS, raising=False)
    with duckdb.connect(":memory:") as probe:
        default_threads = _threads(probe)
    with laceleaf.open(tmp_path / "b2.bucket", create=True) as b:
        assert int(b.sql("SELECT current_setting('threads')").fetchone()[0]) == default_threads
        csv_path = tmp_path / "items.csv"
        csv_path.write_text("id,name\n1,a\n2,b\n", encoding="utf-8")
        observed: list[int] = []
        orig_connect = duck.connect

        def spy_connect(*args: object, **kwargs: object) -> duckdb.DuckDBPyConnection:
            con = orig_connect(*args, **kwargs)  # type: ignore[arg-type]
            observed.append(int(con.cursor().execute("SELECT current_setting('threads')").fetchall()[0][0]))
            return con

        monkeypatch.setattr(duck, "connect", spy_connect)
        b.add_table("items", csv_path, key="id")
        assert observed and observed[0] == default_threads
