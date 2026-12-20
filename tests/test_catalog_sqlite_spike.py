"""Catalog-level behavioral oracle using real Parquet files and independent processes."""
from __future__ import annotations

import errno
import json
import multiprocessing
import os
import sqlite3
import time
from dataclasses import asdict, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from laceleaf.errors import LaceleafError
from laceleaf.storage.catalog import RelationDescriptor
from laceleaf.storage.sqlite import SQLiteCatalog


def part(root, name, rows):
    path = root / name
    pq.write_table(pa.Table.from_pylist(rows), path)
    with path.open("rb") as data:
        os.fsync(data.fileno())
    fd = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return name


def descriptor(name, parts):
    return RelationDescriptor(name=name, policy="keyed", schema=(("id", "int"), ("value", "str")),
                              keys=("id",), parts=tuple(parts))


def rows(root, desc):
    return [row for p in desc.parts for row in pq.read_table(root / p).to_pylist()]


def _compute(root, entered, resume):
    cat = SQLiteCatalog(root)
    with cat.worker_lock(), cat.read() as pinned:
        inputs = {n: rows(root, pinned.relations[n]) for n in ("awards", "refs")}
        entered.set()
        assert resume.wait(20)
        with cat.write() as tx:
            current = {n: rows(root, tx.relations[n]) for n in inputs}
            answers = []
            for i, award in enumerate(inputs["awards"]):
                if all(current[n][i] == inputs[n][i] for n in inputs):
                    answers.append({"id": award["id"], "value": award["value"] + inputs["refs"][i]["value"]})
            tx.set_relation(descriptor("answers", [part(root, "answers.parquet", answers)]))


@pytest.mark.parametrize("edit", ["awards", "refs", "decisions"])
def test_interleaved_edit(tmp_path, edit):
    cat = SQLiteCatalog(tmp_path)
    pair = [{"id": i, "value": "original"} for i in (1, 2)]
    ctx = multiprocessing.get_context("spawn")
    with cat.write() as tx:
        for n in ("awards", "refs"):
            tx.set_relation(descriptor(n, [part(tmp_path, n + ".parquet", pair)]))
        tx.snapshot("before")
    entered, resume = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_compute, args=(tmp_path, entered, resume))
    proc.start()
    try:
        assert entered.wait(15)
        with pytest.raises(LaceleafError) as busy, cat.worker_lock():
            pass
        assert busy.value.code == "bucket_busy"
        with cat.write() as tx:
            tx.set_relation(descriptor(edit, [part(tmp_path, "edit.parquet",
                                                    [{"id": 1, "value": "new"}, pair[1]])]))
        with cat.read("before") as old:
            # Export only this pinned snapshot, including the exact pre-edit award part.
            exported = json.loads(json.dumps({n: asdict(d) for n, d in old.relations.items()}))
        assert exported["awards"]["parts"] == ["awards.parquet"]
    finally:
        resume.set()
        proc.join(20)
        if proc.is_alive():
            proc.kill()
            proc.join()
    assert proc.exitcode == 0
    cat.reclaim(["awards.parquet", "refs.parquet"], unlink=lambda p: (tmp_path / p).unlink())
    assert pq.read_table(tmp_path / exported["awards"]["parts"][0]).to_pylist()[0] == pair[0]
    with SQLiteCatalog(tmp_path).read() as now:
        assert rows(tmp_path, now.relations[edit])[0]["value"] == "new"
        assert [r["id"] for r in rows(tmp_path, now.relations["answers"])] == (
            [1, 2] if edit == "decisions" else [2])


def _crash(root, ack, entered):
    cat = SQLiteCatalog(root)
    with cat.worker_lock(), cat.read():
        with cat.write() as tx:
            tx.set_relation(descriptor("changed", [part(root, "new.parquet", [{"id": 1}])]))
            if not ack:
                entered.set()
                time.sleep(60)
        entered.set()
        time.sleep(60)


@pytest.mark.parametrize("ack", [False, True])
def test_kill(tmp_path, ack):
    cat = SQLiteCatalog(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    entered = ctx.Event()
    proc = ctx.Process(target=_crash, args=(tmp_path, ack, entered))
    proc.start()
    try:
        assert entered.wait(15)
    finally:
        proc.kill()
        proc.join()
    with cat.worker_lock(), cat.read() as r:
        assert ("changed" in r.relations) == ack
    cat.reclaim(["new.parquet"], unlink=lambda p: (tmp_path / p).unlink())
    assert (tmp_path / "new.parquet").exists() == ack


def test_sqlite_full_and_recovery(tmp_path, monkeypatch):
    cat = SQLiteCatalog(tmp_path)
    original = cat._connect

    def constrained():
        db = original()
        limit = db.execute("PRAGMA page_count").fetchone()[0] + 1
        db.execute(f"PRAGMA max_page_count={limit}")
        return db

    with cat.write() as tx:
        tx.set_relation(descriptor("kept", ()))
    with monkeypatch.context() as mp:
        mp.setattr(cat, "_connect", constrained)
        with pytest.raises(sqlite3.OperationalError) as failure, cat.write() as tx:
            tx.drop_relation("kept")
            tx.set_relation(replace(descriptor("too_big", ()), meta={"value": "x" * 500_000}))
        assert failure.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    with SQLiteCatalog(tmp_path).write() as tx:
        assert set(tx.relations) == {"kept"}
        tx.set_relation(descriptor("next", ()))
    with cat.read() as r:
        assert set(r.relations) == {"kept", "next"}


def test_pins_restore_and_counter(tmp_path):
    cat = SQLiteCatalog(tmp_path)
    with cat.write() as tx:
        assert list(tx.allocate_ids("awards", 2)) == [1, 2]
        tx.set_relation(descriptor("awards", ["old"]))
        tx.snapshot("s")
    with cat.read() as r:
        with cat.write() as tx:
            tx.set_relation(descriptor("awards", ["new"]))
            assert list(tx.allocate_ids("awards", 1)) == [3]
        assert r.relations["awards"].parts == ("old",)
        with cat.write() as tx:
            tx.restore("s")
            tx.drop_snapshot("s")
            tx.drop_relation("awards")
        deleted = []
        cat.reclaim(["old"], unlink=deleted.append)
        assert deleted == []
    cat.reclaim(["old"], unlink=deleted.append)
    assert deleted == ["old"]
    with pytest.raises(ValueError), cat.write() as tx:
        assert list(tx.allocate_ids("awards", 1)) == [4]
        raise ValueError("abort")
    with cat.write() as tx:
        assert list(tx.allocate_ids("awards", 1)) == [4]


def test_failure_at_commit_rolls_back_whole_transaction(tmp_path, monkeypatch):
    cat = SQLiteCatalog(tmp_path)
    original = cat._connect

    def refuse_commit():
        db = original()

        def authorize(action, name, arg, database, trigger):
            if action == sqlite3.SQLITE_TRANSACTION and name == "COMMIT":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorize)
        return db

    with monkeypatch.context() as mp:
        mp.setattr(cat, "_connect", refuse_commit)
        with pytest.raises(sqlite3.DatabaseError), cat.write() as tx:
            tx.allocate_ids("ids", 5)
            tx.set_relation(descriptor("aborted", ()))
            tx.snapshot("aborted")
    with cat.write() as tx:
        assert tx.revision == 0 and not tx.relations
        assert list(tx.allocate_ids("ids", 1)) == [1]


def test_snapshot_in_mid_transaction_has_distinct_revision(tmp_path):
    cat = SQLiteCatalog(tmp_path)
    with cat.write() as tx:
        tx.set_relation(descriptor("first", ()))
        tx.snapshot("partial")
        tx.set_relation(descriptor("second", ()))
    with cat.read("partial") as snapshot, cat.read() as head:
        assert snapshot.revision < head.revision
        assert set(snapshot.relations) == {"first"}
        assert set(head.relations) == {"first", "second"}


def test_reader_pins_only_its_own_parts(tmp_path):
    cat = SQLiteCatalog(tmp_path)
    with cat.write() as tx:
        tx.set_relation(descriptor("awards", ["a"]))
    removed = []
    with cat.read():
        for version in ("b", "c"):
            with cat.write() as tx:
                tx.set_relation(descriptor("awards", [version]))
        cat.reclaim(["a", "b", "c"], unlink=removed.append)
        assert removed == ["b"]
    cat.reclaim(["a", "c"], unlink=removed.append)
    assert removed == ["b", "a"]


def test_failed_pin_setup_releases_files(tmp_path, monkeypatch):
    from laceleaf.storage import sqlite as catalog_sqlite

    cat = SQLiteCatalog(tmp_path)

    def fail(stream, payload_json):
        stream.write("[")
        stream.flush()
        raise OSError(errno.ENOSPC, "pin storage full")

    with monkeypatch.context() as mp:
        mp.setattr(catalog_sqlite, "_write_pin_payload", fail)
        with pytest.raises(OSError, match="pin storage full"), cat.read():
            pass
    assert list((tmp_path / "pins").iterdir()) == []
    removed = []
    cat.reclaim(["orphan"], unlink=removed.append)
    assert removed == ["orphan"]


def test_lost_ack_after_commit_leaves_committed_state(tmp_path, monkeypatch):
    cat = SQLiteCatalog(tmp_path)
    connect = sqlite3.connect

    class LostAckConnection(sqlite3.Connection):
        def execute(self, sql, *args):
            cursor = super().execute(sql, *args)
            if sql == "COMMIT":
                raise ConnectionError("acknowledgement lost")
            return cursor

    with monkeypatch.context() as mp:
        mp.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **kw, factory=LostAckConnection))
        with pytest.raises(ConnectionError, match="acknowledgement lost"), cat.write() as tx:
            tx.set_relation(descriptor("awards", ["a"]))
            assert tx.allocate_ids("awards", 1) == range(1, 2)

    reopened = SQLiteCatalog(tmp_path)
    with reopened.read() as r:
        assert r.relations["awards"].parts == ("a",)
    with reopened.write() as tx:
        assert tx.allocate_ids("awards", 1) == range(2, 3)


def test_catalog_bulk_metadata_stays_lazy_and_survives_snapshot_restore_and_gc(tmp_path):
    cat = SQLiteCatalog(tmp_path)
    sources = {f"source:{i}": f"/books/{i}" for i in range(10_000)}
    desc = descriptor("books", [])
    with cat.write() as tx:
        tx.set_relation(replace(desc, meta={"root": "/books", **sources}))
        tx.snapshot("first")
    # Opening the catalog and checking unrelated keys must not inflate the source map.
    with cat.read("first") as rev:
        old = rev.relations["books"]
        assert old.meta["root"] == "/books"
        assert old.meta.get("accepted_sources") is None
        assert "bulk" not in vars(old.meta)

    with cat.write() as tx:
        tx.set_relation(replace(desc, meta={"scopes": {"x": {"units": ["a"]}}, "stat_cache": {"b": [1, 2, 3]},
                                            "accepted_sources": {"c": {"file": "c"}}}))
    cat.reclaim([], unlink=lambda _: None)
    with sqlite3.connect(tmp_path / "catalog.sqlite3") as db:
        assert db.execute("SELECT length(descriptors) FROM snapshots").fetchone()[0] < 1000
        assert db.execute("SELECT count(*) FROM relation_meta").fetchone()[0] == 2
    with cat.write() as tx:
        assert tx.relations["books"].meta["stat_cache"]["b"] == [1, 2, 3]
        tx.restore("first")
        assert tx.relations["books"].meta["source:9999"] == "/books/9999"
        tx.drop_snapshot("first")
        tx.drop_relation("books")
    cat.reclaim([], unlink=lambda _: None)
    with sqlite3.connect(tmp_path / "catalog.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM relation_meta").fetchone()[0] == 0
    assert asdict(old)["meta"] == {"root": "/books", **sources}
