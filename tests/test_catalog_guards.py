"""Tests for SQLite catalog format version fail-closed guards and forward-compatible descriptor reading."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.storage.sqlite import SQLiteCatalog


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_future_bucket(bucket_path: Path, *, wal: bool) -> Path:
    with laceleaf.open(bucket_path, create=True) as b:
        b.add_table("notes", [{"id": 1, "body": "alpha"}], key="id")
        b.snapshot("v1")
    db_path = bucket_path / "catalog.sqlite3"
    con = sqlite3.connect(db_path)
    try:
        if wal:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        else:
            con.execute("PRAGMA journal_mode=DELETE")
        con.execute("PRAGMA user_version=99")
        con.commit()
    finally:
        con.close()
    return db_path


def test_user_version_guard_fails_closed_rw_and_ro_without_writing(tmp_path: Path) -> None:
    bucket_path = tmp_path / "future.bucket"
    db_path = _make_future_bucket(bucket_path, wal=False)
    assert not (bucket_path / "catalog.sqlite3-wal").exists()
    before_digest = _sha256(db_path)

    for opener in (
        lambda: laceleaf.open(bucket_path),
        lambda: SQLiteCatalog(bucket_path, read_only=False),
        lambda: SQLiteCatalog(bucket_path, read_only=True),
        lambda: laceleaf.open(bucket_path, snapshot="v1"),
    ):
        with pytest.raises(LaceleafError) as exc:
            opener()
        assert exc.value.code == "unsupported_version"
        assert "99" in exc.value.message
        assert _sha256(db_path) == before_digest

    check_con = sqlite3.connect(db_path)
    try:
        assert int(check_con.execute("PRAGMA user_version").fetchone()[0]) == 99
    finally:
        check_con.close()


def test_user_version_guard_fails_closed_on_readonly_dir_immutable_fallback(tmp_path: Path) -> None:
    bucket_path = tmp_path / "future_ro.bucket"
    db_path = _make_future_bucket(bucket_path, wal=True)
    wal_path = bucket_path / "catalog.sqlite3-wal"
    assert not wal_path.exists() or wal_path.stat().st_size == 0
    before_digest = _sha256(db_path)

    pins_dir = bucket_path / "pins"
    orig_bucket_mode = bucket_path.stat().st_mode
    orig_pins_mode = pins_dir.stat().st_mode
    try:
        pins_dir.chmod(0o555)
        bucket_path.chmod(0o555)
        with pytest.raises(LaceleafError) as exc_cat:
            SQLiteCatalog(bucket_path, read_only=True)
        assert exc_cat.value.code == "unsupported_version"

        with pytest.raises(LaceleafError) as exc_snap:
            laceleaf.open(bucket_path, snapshot="v1")
        assert exc_snap.value.code == "unsupported_version"
    finally:
        bucket_path.chmod(orig_bucket_mode)
        pins_dir.chmod(orig_pins_mode)

    assert _sha256(db_path) == before_digest


def test_descriptor_tolerates_unknown_additive_keys(tmp_path: Path) -> None:
    bucket_path = tmp_path / "additive.bucket"
    with laceleaf.open(bucket_path, create=True) as b:
        b.add_table("items", [{"id": 1, "label": "one"}, {"id": 2, "label": "two"}], key="id")
        b.snapshot("snap1")

    db_path = bucket_path / "catalog.sqlite3"
    con = sqlite3.connect(db_path)
    try:
        raw_desc = con.execute("SELECT descriptor FROM relations WHERE name = 'items'").fetchone()[0]
        desc_obj = json.loads(raw_desc)
        desc_obj["future_key"] = {"x": 1}
        desc_obj["future_flag"] = True
        con.execute("UPDATE relations SET descriptor = ? WHERE name = 'items'", (json.dumps(desc_obj),))

        raw_snap = con.execute("SELECT descriptors FROM snapshots WHERE name = 'snap1'").fetchone()[0]
        snap_objs = json.loads(raw_snap)
        for obj in snap_objs:
            obj["future_key"] = {"x": 2}
        con.execute("UPDATE snapshots SET descriptors = ? WHERE name = 'snap1'", (json.dumps(snap_objs),))
        con.commit()
    finally:
        con.close()

    with laceleaf.open(bucket_path) as b:
        assert b.sql("SELECT id, label FROM items ORDER BY id").fetchall() == [(1, "one"), (2, "two")]

    with laceleaf.open(bucket_path, snapshot="snap1") as b_snap:
        assert b_snap.sql("SELECT id, label FROM items ORDER BY id").fetchall() == [(1, "one"), (2, "two")]
