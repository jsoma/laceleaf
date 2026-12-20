"""DuckDB connection helper with optional thread-count capping and offline lockdown."""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from . import offline as offline_mod

ENV_THREADS = "LACELEAF_DUCKDB_THREADS"


def _env_threads() -> str | None:
    raw = os.environ.get(ENV_THREADS, "").strip()
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    value = int(raw)
    return str(value) if value >= 1 else None


def _sql_lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _unique_resolved(paths: Sequence[str | Path]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in paths:
        resolved = str(Path(raw).resolve())
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def lock_external_access(
    con: duckdb.DuckDBPyConnection,
    *,
    allowed_directories: Sequence[str | Path] = (),
    allowed_paths: Sequence[str | Path] = (),
) -> None:
    """Restrict DuckDB filesystem access to explicit local paths and ratchet `enable_external_access = false`."""
    dirs = _unique_resolved(allowed_directories)
    files = _unique_resolved(allowed_paths)
    if dirs:
        items = ", ".join(_sql_lit(d) for d in dirs)
        con.execute(f"SET allowed_directories = [{items}]")
    if files:
        items = ", ".join(_sql_lit(f) for f in files)
        con.execute(f"SET allowed_paths = [{items}]")
    con.execute("SET enable_external_access = false")


def connect(
    database: str | Path = ":memory:",
    *,
    read_only: bool = False,
    threads: int | None = None,
    config: Mapping[str, Any] | None = None,
    offline: bool | None = None,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection, applying thread caps and offline extension lockdown when enabled."""
    cfg: dict[str, Any] = dict(config) if config is not None else {}
    if threads is not None:
        if isinstance(threads, bool) or threads < 1:
            raise ValueError(f"threads must be a positive integer, got {threads!r}")
        cfg["threads"] = str(threads)
    elif "threads" not in cfg:
        env_val = _env_threads()
        if env_val is not None:
            cfg["threads"] = env_val
    eff_offline = offline_mod.is_offline() if offline is None else offline
    if eff_offline:
        cfg.setdefault("autoinstall_known_extensions", False)
        cfg.setdefault("autoload_known_extensions", False)
        cfg.setdefault("allow_community_extensions", False)
    db = str(database)
    if cfg:
        return duckdb.connect(db, read_only=read_only, config=cfg)
    return duckdb.connect(db, read_only=read_only)
