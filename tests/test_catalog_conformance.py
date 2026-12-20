"""Backend-neutral conformance checks for the catalog protocol in `laceleaf.storage.catalog`.

Each backend is one `BACKENDS` entry: a factory `(root: Path) -> Catalog` (a module-level callable, or its
"module:attr" name so a missing backend fails at fixture setup), plus a context manager that makes the next
catalog commit fail.
The common part layout below (staging outside the reclaim scan, promotion inside the transaction)
stands in for the shared layer; backends only see part identifiers.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import multiprocessing
import os
import shutil
import signal
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from laceleaf.errors import LaceleafError
from laceleaf.storage.catalog import RelationDescriptor

SPAWN = multiprocessing.get_context("spawn")
WAIT = 20.0


# ---- backends ----------------------------------------------------------------------------


@contextmanager
def _fail_sqlite_commit(catalog_dir: Path):
    from laceleaf.storage.sqlite import SQLiteCatalog

    connect = SQLiteCatalog._connect

    def failing_connect(catalog):
        db = connect(catalog)
        if catalog.root == catalog_dir:
            def authorize(action, operation, *_):
                if action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            db.set_authorizer(authorize)
        return db

    with patch.object(SQLiteCatalog, "_connect", failing_connect):
        yield


@dataclass(frozen=True)
class Backend:
    factory: object  # (root: Path) -> Catalog, or "module:attr" naming one; must pickle for spawn
    fail_commit: object  # (catalog_dir: Path) -> context manager


BACKENDS = {
    "sqlite": Backend("laceleaf.storage.sqlite:SQLiteCatalog", _fail_sqlite_commit),
}


def load_factory(spec):
    if callable(spec):
        return spec
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr)


@dataclass
class Bucket:
    root: Path
    backend: Backend

    @property
    def catalog_dir(self) -> Path:
        return self.root / "catalog"

    def open(self):
        return load_factory(self.backend.factory)(self.catalog_dir)


@pytest.fixture(params=sorted(BACKENDS))
def bucket(request, tmp_path) -> Bucket:
    b = Bucket(tmp_path / "bucket", BACKENDS[request.param])
    b.root.mkdir()
    load_factory(b.backend.factory)  # a missing backend errors here, before any test logic
    return b


# ---- shared part helpers (the common layer's job, not the backend's) ------------------------


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stage_part(root: Path, rows: list[dict]) -> Path:
    """Write an immutable Parquet part under staging/, outside the reclaim scan, and make it durable."""
    staging = root / "staging"
    staging.mkdir(exist_ok=True)
    path = staging / f"{uuid.uuid4().hex}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    with open(path, "rb+") as f:
        os.fsync(f.fileno())
    return path


def promote(root: Path, staged: Path) -> str:
    """Inside a write transaction: move a staged part to its final name and make the entry durable."""
    parts = root / "parts"
    parts.mkdir(exist_ok=True)
    os.rename(staged, parts / staged.name)
    _fsync_dir(parts)
    return staged.stem


def part_path(root: Path, part: str) -> Path:
    return root / "parts" / f"{part}.parquet"


def read_part(root: Path, part: str) -> list[dict]:
    return pq.read_table(part_path(root, part)).to_pylist()


def part_ids(root: Path) -> list[str]:
    return sorted(p.stem for p in (root / "parts").glob("*.parquet"))


def reclaim_all(catalog, root: Path) -> list[str]:
    unlinked = []

    def unlink(part):
        part_path(root, part).unlink()
        unlinked.append(part)

    catalog.reclaim(part_ids(root), unlink=unlink)
    return sorted(unlinked)


def desc(name: str, parts, **extra) -> RelationDescriptor:
    return RelationDescriptor(name=name, schema=(("id", "BIGINT"), ("award", "VARCHAR")),
                              policy="keyed", parts=tuple(parts), keys=("id",), **extra)


def install(bucket: Bucket, catalog, name: str, rows: list[dict]) -> str:
    """One short reporter edit: stage, then promote and install under the write transaction."""
    staged = stage_part(bucket.root, rows)
    with catalog.write() as tx:
        part = promote(bucket.root, staged)
        tx.set_relation(desc(name, [part]))
    return part


def head(catalog) -> tuple[int, dict[str, RelationDescriptor]]:
    with catalog.read() as rev:
        return rev.revision, dict(rev.relations)


def export_static_manifest(rev, root: Path, out: Path) -> dict:
    """The shared static export: descriptors plus copies of every part, from one pinned revision."""
    (out / "parts").mkdir(parents=True)
    relations = {}
    for name, d in sorted(rev.relations.items()):
        for part in d.parts:
            shutil.copyfile(part_path(root, part), part_path(out, part))
        relations[name] = {"schema": [list(c) for c in d.schema], "policy": d.policy,
                           "parts": list(d.parts), "dependencies": list(d.dependencies)}
    manifest = {"revision": rev.revision, "relations": relations}
    (out / "manifest.json").write_text(json.dumps(manifest))
    return manifest


# ---- child processes (spawned, so module-level and argument-picklable) -----------------------


def _wait_for(path: Path, proc=None) -> None:
    deadline = time.monotonic() + WAIT
    while not path.exists():
        if proc is not None and not proc.is_alive():
            raise AssertionError(f"child exited with {proc.exitcode} before {path.name}")
        assert time.monotonic() < deadline, f"timed out waiting for {path.name}"
        time.sleep(0.01)


def _child_open(factory, root):
    return load_factory(factory)(Path(root) / "catalog")


def child_stage_then_hang(factory, root, gate):
    catalog, root, gate = _child_open(factory, root), Path(root), Path(gate)
    staged = stage_part(root, [{"id": 1, "award": "uncommitted"}])
    with catalog.write() as tx:
        part = promote(root, staged)
        tx.set_relation(desc("awards", [part]))
        tx.set_relation(desc("extra", [part]))
        (gate / "staged").write_text(part)
        time.sleep(WAIT * 3)


def child_commit_then_hang(factory, root, gate):
    catalog, root, gate = _child_open(factory, root), Path(root), Path(gate)
    staged = stage_part(root, [{"id": 1, "award": "new"}, {"id": 2, "award": "added"}])
    with catalog.write() as tx:
        part = promote(root, staged)
        tx.set_relation(desc("awards", [part]))
        tx.set_relation(desc("decisions", [part]))
        ids = tx.allocate_ids("rows", 2)
    (gate / "committed").write_text(json.dumps([part, ids.start]))
    time.sleep(WAIT * 3)


def child_pin(factory, root, gate):
    catalog, gate = _child_open(factory, root), Path(gate)
    with catalog.read() as rev:
        (gate / "pinned").write_text(json.dumps(list(rev.relations["awards"].parts)))
        _wait_for(gate / "release")
    (gate / "released").touch()
    time.sleep(WAIT * 3)


def child_hold_worker_lock(factory, root, gate):
    catalog, gate = _child_open(factory, root), Path(gate)
    with catalog.worker_lock():
        (gate / "locked").touch()
        time.sleep(WAIT * 3)


def child_writes(factory, root, gate, prefix, n):
    catalog, root, gate = _child_open(factory, root), Path(root), Path(gate)
    _wait_for(gate / "go")
    for k in range(n):
        with catalog.write() as tx:
            current = tx.relations.get(f"{prefix}_log")
            tx.set_relation(desc(f"{prefix}_{k}", []))
            tx.set_relation(desc(f"{prefix}_log", [*(current.parts if current else ()), f"{prefix}-{k}"]))


def spawn(target, *args):
    proc = SPAWN.Process(target=target, args=args, daemon=True)
    proc.start()
    return proc


def kill(proc) -> None:
    os.kill(proc.pid, signal.SIGKILL)
    proc.join(WAIT)
    assert proc.exitcode == -signal.SIGKILL


@pytest.fixture
def gate(tmp_path) -> Path:
    path = tmp_path / "gate"
    path.mkdir()
    return path


# ---- 1. killed before commit -----------------------------------------------------------------


def test_killed_before_commit_keeps_previous_head(bucket, gate):
    catalog = bucket.open()
    old = install(bucket, catalog, "awards", [{"id": 1, "award": "old"}])
    before = head(catalog)

    proc = spawn(child_stage_then_hang, bucket.backend.factory, bucket.root, gate)
    _wait_for(gate / "staged", proc)
    staged = (gate / "staged").read_text()
    kill(proc)

    reopened = bucket.open()
    assert head(reopened) == before
    with reopened.read() as rev:
        assert set(rev.relations) == {"awards"}
        assert rev.relations["awards"].parts == (old,)
        assert read_part(bucket.root, old) == [{"id": 1, "award": "old"}]
    # The writer died holding the write; the next write proceeds and the orphan is collectible.
    install(bucket, reopened, "later", [{"id": 9, "award": "x"}])
    assert staged in reclaim_all(reopened, bucket.root)
    assert read_part(bucket.root, old) == [{"id": 1, "award": "old"}]


# ---- 2. killed after commit ------------------------------------------------------------------


def test_killed_after_acknowledged_commit_keeps_new_state(bucket, gate):
    catalog = bucket.open()
    install(bucket, catalog, "awards", [{"id": 1, "award": "old"}])
    old_revision = head(catalog)[0]

    proc = spawn(child_commit_then_hang, bucket.backend.factory, bucket.root, gate)
    _wait_for(gate / "committed", proc)
    part, first_id = json.loads((gate / "committed").read_text())
    kill(proc)

    reopened = bucket.open()
    with reopened.read() as rev:
        assert rev.revision > old_revision
        assert set(rev.relations) == {"awards", "decisions"}
        assert rev.relations["awards"].parts == rev.relations["decisions"].parts == (part,)
        assert read_part(bucket.root, part) == [{"id": 1, "award": "new"}, {"id": 2, "award": "added"}]
    assert first_id == 1
    with reopened.write() as tx:
        assert tx.allocate_ids("rows", 1) == range(3, 4)


# ---- 3. commit failure -----------------------------------------------------------------------


def test_commit_failure_keeps_prior_state_and_next_write_works(bucket):
    catalog = bucket.open()
    old = install(bucket, catalog, "awards", [{"id": 1, "award": "old"}])
    with catalog.write() as tx:
        tx.allocate_ids("rows", 1)
    before = head(catalog)

    staged = stage_part(bucket.root, [{"id": 1, "award": "lost"}])
    with pytest.raises(Exception):  # the protocol does not fix the error type
        with bucket.backend.fail_commit(bucket.catalog_dir):
            with catalog.write() as tx:
                tx.set_relation(desc("awards", [promote(bucket.root, staged)]))
                tx.set_relation(desc("decisions", []))
                tx.allocate_ids("rows", 5)

    assert head(catalog) == before
    assert head(bucket.open()) == before
    assert read_part(bucket.root, old) == [{"id": 1, "award": "old"}]

    new = install(bucket, catalog, "awards", [{"id": 1, "award": "new"}])
    with catalog.write() as tx:
        assert tx.allocate_ids("rows", 1) == range(2, 3)
    revision, relations = head(bucket.open())
    assert revision > before[0]
    assert set(relations) == {"awards"} and relations["awards"].parts == (new,)
    assert staged.stem in reclaim_all(catalog, bucket.root)


# ---- 4. pinned reader across an edit and reclaim ----------------------------------------------


@pytest.mark.parametrize("end", ["release", "sigkill"])
def test_pinned_reader_keeps_parts_until_released(bucket, gate, end):
    catalog = bucket.open()
    old = install(bucket, catalog, "awards", [{"id": 1, "award": "old"}])

    proc = spawn(child_pin, bucket.backend.factory, bucket.root, gate)
    try:
        _wait_for(gate / "pinned", proc)
        assert json.loads((gate / "pinned").read_text()) == [old]

        new = install(bucket, catalog, "awards", [{"id": 1, "award": "new"}])
        assert reclaim_all(catalog, bucket.root) == []
        assert read_part(bucket.root, old) == [{"id": 1, "award": "old"}]

        if end == "release":
            (gate / "release").touch()
            _wait_for(gate / "released", proc)
        else:
            kill(proc)
        # No pins remain anywhere (a backend may defer all reclamation while any pin exists).
        assert reclaim_all(catalog, bucket.root) == [old]
        assert not part_path(bucket.root, old).exists()
        assert read_part(bucket.root, new) == [{"id": 1, "award": "new"}]
    finally:
        if proc.is_alive():
            kill(proc)


def test_named_snapshot_retains_parts_until_dropped(bucket):
    catalog = bucket.open()
    old = install(bucket, catalog, "awards", [{"id": 1, "award": "old"}])
    with catalog.write() as tx:
        tx.snapshot("edition-1")
    install(bucket, catalog, "awards", [{"id": 1, "award": "new"}])

    assert reclaim_all(catalog, bucket.root) == []
    with catalog.read(snapshot="edition-1") as rev:
        assert rev.relations["awards"].parts == (old,)
    with catalog.write() as tx:
        tx.drop_snapshot("edition-1")
    assert reclaim_all(catalog, bucket.root) == [old]


# ---- 5. publish from a pinned older revision ----------------------------------------------------


def test_export_from_pinned_revision_while_newer_head_exists(bucket, tmp_path):
    catalog = bucket.open()
    old = install(bucket, catalog, "awards", [{"id": 1, "award": "old"}])
    with catalog.read() as pinned:
        pinned_revision = pinned.revision
        new = install(bucket, catalog, "awards", [{"id": 1, "award": "new"}])
        install(bucket, catalog, "decisions", [{"id": 2, "award": "later"}])
        assert reclaim_all(catalog, bucket.root) == []
        assert head(catalog)[0] > pinned_revision
        manifest = export_static_manifest(pinned, bucket.root, tmp_path / "edition")

    assert manifest["revision"] == pinned_revision
    assert set(manifest["relations"]) == {"awards"}
    assert manifest["relations"]["awards"]["parts"] == [old]
    reclaim_all(catalog, bucket.root)
    assert read_part(tmp_path / "edition", old) == [{"id": 1, "award": "old"}]
    assert head(catalog)[1]["awards"].parts == (new,)


# ---- 6. allocate_ids ---------------------------------------------------------------------------


def test_allocate_ids_never_rewinds(bucket):
    catalog = bucket.open()
    with catalog.write() as tx:
        first = tx.allocate_ids("rows", 3)
        second = tx.allocate_ids("rows", 2)
        other = tx.allocate_ids("files", 1)
    assert (first, second, other) == (range(1, 4), range(4, 6), range(1, 2))

    with catalog.write() as tx:
        tx.snapshot("before")
        tx.set_relation(desc("awards", []))
    with catalog.write() as tx:
        assert tx.allocate_ids("rows", 1) == range(6, 7)
    with catalog.write() as tx:
        tx.restore("before")
        assert tx.allocate_ids("rows", 1) == range(7, 8)
    with catalog.write() as tx:
        assert "awards" not in tx.relations
        tx.set_relation(desc("awards", []))
    with catalog.write() as tx:
        tx.drop_relation("awards")
        assert tx.allocate_ids("rows", 1) == range(8, 9)

    with pytest.raises(RuntimeError):
        with catalog.write() as tx:
            assert tx.allocate_ids("rows", 10) == range(9, 19)
            raise RuntimeError("abort")
    with bucket.open().write() as tx:
        assert tx.allocate_ids("rows", 1) == range(9, 10)


# ---- 7. worker_lock -----------------------------------------------------------------------------


def test_worker_lock_refuses_second_process_until_holder_dies(bucket, gate):
    catalog = bucket.open()
    proc = spawn(child_hold_worker_lock, bucket.backend.factory, bucket.root, gate)
    try:
        _wait_for(gate / "locked", proc)
        started = time.monotonic()
        with pytest.raises(LaceleafError) as busy:
            with catalog.worker_lock(timeout=0):
                pass
        assert busy.value.code == "bucket_busy"
        assert time.monotonic() - started < 1.0
        install(bucket, catalog, "awards", [{"id": 1, "award": "reporter"}])  # reporter writes still work
    finally:
        kill(proc)
    with catalog.worker_lock(timeout=0):
        assert head(catalog)[1]["awards"]
    with catalog.worker_lock(timeout=0):
        pass


# ---- 8. concurrent writers ----------------------------------------------------------------------


def test_concurrent_writers_lose_nothing(bucket, gate):
    n = 40
    procs = [spawn(child_writes, bucket.backend.factory, bucket.root, gate, prefix, n) for prefix in ("a", "b")]
    (gate / "go").touch()
    for proc in procs:
        proc.join(WAIT * 3)
        assert proc.exitcode == 0
    revision, relations = head(bucket.open())
    for prefix in ("a", "b"):
        assert {f"{prefix}_{k}" for k in range(n)} <= set(relations)
        assert relations[f"{prefix}_log"].parts == tuple(f"{prefix}-{k}" for k in range(n))
    assert len(relations) == 2 * n + 2


# ---- descriptor isolation ------------------------------------------------------------------------


def test_returned_descriptors_are_isolated_from_stored_state(bucket):
    catalog = bucket.open()
    meta = {"nested": {"k": [1]}}
    with catalog.write() as tx:
        tx.set_relation(desc("awards", [], meta=meta))
        meta["nested"]["k"].append(2)
        with pytest.raises(TypeError):
            tx.relations["awards"].meta["nested"]["k"].append(3)
        with pytest.raises(TypeError):
            tx.relations["awards"].meta["nested"]["x"] = 3
    with catalog.read() as rev:
        with pytest.raises(TypeError):
            rev.relations["awards"].meta["nested"]["k"].append(4)
        with pytest.raises(TypeError):
            rev.relations["awards"].meta["mutated"] = True
    with catalog.read() as rev:
        assert rev.relations["awards"].meta == {"nested": {"k": [1]}}
