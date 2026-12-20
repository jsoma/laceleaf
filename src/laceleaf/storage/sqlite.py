"""SQLite WAL catalog spike. Bulk data remains in immutable files."""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import weakref
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO
from urllib.parse import quote as url_quote
from uuid import uuid4

from ..errors import LaceleafError
from .catalog import RelationDescriptor, SnapshotInfo, StoredMeta, freeze_json

_FORMAT_VERSION = 2
_DESCRIPTOR_FIELDS = frozenset(f.name for f in fields(RelationDescriptor))
_SNAPSHOT_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _check_user_version(db: sqlite3.Connection, root: Path) -> int:
    uv = int(db.execute("PRAGMA user_version").fetchone()[0])
    if uv > _FORMAT_VERSION:
        raise LaceleafError(
            "unsupported_version",
            f"bucket {root} uses catalog format version {uv}, newer than supported version {_FORMAT_VERSION}; upgrade laceleaf",
        )
    return uv


_CREATE_PRIORITY_QUEUE_SQL = """
    CREATE TABLE IF NOT EXISTS priority_queue (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        layer TEXT NOT NULL,
        unit_ref TEXT NOT NULL,
        request_id TEXT NOT NULL DEFAULT '',
        UNIQUE(layer, unit_ref, request_id)
    )
"""


def _read_lock_holder(path: Path) -> str:
    pid: int | None = None
    with suppress(OSError):
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        for token in raw.split():
            if token.startswith("pid=") and token[4:].isdigit():
                pid = int(token[4:])
                break
    if pid is None:
        return "another process"
    if pid == os.getpid():
        return f"pid {pid} (this process)"
    return f"pid {pid} (another process)"


def _format_busy_message(busy_msg: str, lock_path: Path) -> str:
    holder = _read_lock_holder(lock_path)
    return (
        f"{busy_msg} (held by {holder}). "
        "Close the other handle or stop the other server, open a read-only snapshot "
        "with laceleaf.open(path, snapshot=...), or pass lock_timeout=30 to laceleaf.open() to wait."
    )


def _flock_acquire(
    path: Path,
    mode: int,
    deadline: float | None,
    *,
    busy_msg: str,
    poll_interval: float = 0.02,
) -> BinaryIO:
    """Acquire an `fcntl.flock` lock on a fresh open file description until `deadline`."""
    fh = path.open("a+b")
    try:
        while True:
            try:
                fcntl.flock(fh, mode | fcntl.LOCK_NB)
                if mode == fcntl.LOCK_EX:
                    with suppress(OSError):
                        fh.seek(0)
                        fh.truncate(0)
                        fh.write(f"pid={os.getpid()}\n".encode("ascii"))
                        fh.flush()
                return fh
            except BlockingIOError:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise LaceleafError("bucket_busy", _format_busy_message(busy_msg, path)) from None
                    time.sleep(min(poll_interval, remaining))
                else:
                    time.sleep(poll_interval)
    except BaseException:
        fh.close()
        raise


def _flock_is_held(path: Path, *, mode: int = fcntl.LOCK_EX) -> bool:
    """Non-blocking probe returning True if `path` is currently locked in a conflicting mode."""
    if not path.is_file():
        return False
    try:
        fh = path.open("rb")
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fh, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        with suppress(OSError):
            fcntl.flock(fh, fcntl.LOCK_UN)
        return False
    finally:
        fh.close()


def _flock_release(fh: BinaryIO, *, exclusive: bool = False) -> None:
    try:
        if exclusive:
            with suppress(OSError):
                fh.seek(0)
                fh.truncate(0)
                fh.flush()
        with suppress(OSError):
            fcntl.flock(fh, fcntl.LOCK_UN)
    finally:
        fh.close()


def _write_pin_payload(stream: Any, payload_json: str) -> None:
    stream.write(payload_json)
    stream.flush()


def _close_ro_conn(box: list[sqlite3.Connection | None], lock: threading.Lock) -> None:
    with lock:
        db = box[0]
        box[0] = None
    if db is not None:
        with suppress(Exception):
            db.close()


def _check_snapshot_name(name: object) -> str:
    if not isinstance(name, str) or not _SNAPSHOT_NAME_RE.fullmatch(name):
        raise LaceleafError(
            "invalid_argument",
            f"a snapshot name is 1-128 letters, digits, '.', '_' or '-', starting with a letter or digit, not {name!r}",
        )
    return name


def _json_default(value: Any) -> Any:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _group(key: str) -> str | None:
    if key.startswith("source:"):
        return "source:"
    return key if key in ("stat_cache", "scopes", "accepted_sources") else None


class _PackedMeta(StoredMeta):
    """Keep the compressed bytes with the revision so reads outlive connections and GC."""

    # A mapping, not a dataclass: asdict(RelationDescriptor) must export the original keys.
    def __init__(self, inline: Mapping[str, Any], payload: bytes, groups: tuple[str, ...]):
        object.__setattr__(self, "inline", inline)
        object.__setattr__(self, "payload", payload)
        object.__setattr__(self, "groups", groups)

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("immutable catalog metadata")

    def __bool__(self) -> bool:
        return True  # Only nonempty metadata is packed.

    @cached_property
    def bulk(self) -> Mapping[str, Any]:
        return freeze_json(json.loads(zlib.decompress(self.payload)))

    def __getitem__(self, key: str) -> Any:
        return (self.bulk if _group(key) in self.groups else self.inline)[key]

    def __iter__(self) -> Iterator[str]:
        yield from self.inline
        yield from self.bulk

    def __len__(self) -> int:
        return len(self.inline) + len(self.bulk)


def _encode(db: sqlite3.Connection, desc: RelationDescriptor) -> str:
    data = {f.name: getattr(desc, f.name) for f in fields(desc) if f.name != "meta"}
    meta = desc.meta
    if isinstance(meta, _PackedMeta):
        data["meta"] = meta.inline
        payload = meta.payload
        data["meta_groups"] = meta.groups
    else:
        data["meta"] = {k: v for k, v in meta.items() if not _group(k)}
        if len(data["meta"]) == len(meta):
            return json.dumps(data, default=_json_default)
        bulk = {k: v for k, v in meta.items() if _group(k)}
        data["meta_groups"] = sorted({_group(k) for k in bulk})
        payload = zlib.compress(json.dumps(bulk, default=_json_default, sort_keys=True).encode(), level=1)
    digest = hashlib.sha256(payload).hexdigest()
    db.execute("INSERT OR IGNORE INTO relation_meta VALUES (?, ?)", (digest, payload))
    data["meta_id"] = digest
    return json.dumps(data, default=_json_default)


def _stored(db: sqlite3.Connection, data: dict[str, Any]) -> RelationDescriptor:
    if "meta_id" in data:
        data = data.copy()
        digest = data.pop("meta_id")
        row = db.execute("SELECT payload FROM relation_meta WHERE digest=?", (digest,)).fetchone()
        if not row or hashlib.sha256(row[0]).hexdigest() != digest:
            raise LaceleafError("internal_error", f"Missing or corrupt metadata for {data['name']!r}")
        data["meta"] = _PackedMeta(freeze_json(data["meta"]), row[0], tuple(data.pop("meta_groups")))
    return _descriptor(data)


def _descriptor(data: dict[str, Any]) -> RelationDescriptor:
    known = {k: v for k, v in data.items() if k in _DESCRIPTOR_FIELDS}
    return RelationDescriptor(**{
        **known,
        "schema": tuple(tuple(col) for col in data["schema"]),
        **{key: tuple(data[key]) for key in ("parts", "dependencies", "keys", "cite_columns")},
        "meta": data.get("meta") or {},
    })


@dataclass
class _Read:
    revision: int
    relations: Mapping[str, RelationDescriptor]


def _snapshot(db: sqlite3.Connection, name: str, *, expected_id: str | None = None) -> tuple[int, list[dict]]:
    row = db.execute("SELECT revision, descriptors, id FROM snapshots WHERE name=?", (name,)).fetchone()
    if row is None:
        if expected_id is not None:
            raise LaceleafError("gone", f"snapshot {name!r} was dropped")
        raise LaceleafError("unknown_name", f"unknown snapshot {name!r}")
    if expected_id is not None and row[2] != expected_id:
        raise LaceleafError("gone", f"snapshot {name!r} was dropped or replaced")
    try:
        parsed = json.loads(row[1])
        if not isinstance(parsed, list):
            raise TypeError("snapshot descriptors must be a list")
        for item in parsed:
            _stored(db, item)
    except (ValueError, TypeError, KeyError) as exc:
        raise LaceleafError("internal_error", f"snapshot {name!r} is corrupt: {exc}") from None
    return row[0], parsed


class _Write:
    def __init__(
        self,
        db: sqlite3.Connection,
        *,
        cached_head: tuple[int, Mapping[str, RelationDescriptor]] | None = None,
    ) -> None:
        self.db = db
        self.revision = int(db.execute("SELECT revision FROM head").fetchone()[0])
        self.retired: set[str] = set()
        self._mutated = False
        self._snapshot_at_head = False
        self._relations_data: Mapping[str, RelationDescriptor] | None = (
            cached_head[1] if cached_head is not None and cached_head[0] == self.revision else None
        )

    @property
    def relations(self) -> Mapping[str, RelationDescriptor]:
        if self._relations_data is None:
            self._relations_data = MappingProxyType({
                name: _stored(self.db, json.loads(data))
                for name, data in self.db.execute("SELECT * FROM relations")
            })
        return self._relations_data

    def set_relation(self, descriptor: RelationDescriptor) -> None:
        self._mutated = True
        self._snapshot_at_head = False
        previous = self.relations.get(descriptor.name)
        if previous is not None:
            self.retired.update(set(previous.parts).difference(descriptor.parts))
        encoded = _encode(self.db, descriptor)
        self.db.execute("INSERT OR REPLACE INTO relations VALUES (?,?)", (descriptor.name, encoded))
        if self._relations_data is not None:
            self._relations_data = MappingProxyType({
                **self._relations_data,
                descriptor.name: _stored(self.db, json.loads(encoded)),
            })

    def drop_relation(self, name: str) -> None:
        previous = self.relations.get(name)
        if previous is not None:
            self.retired.update(previous.parts)
        if not self.db.execute("DELETE FROM relations WHERE name=?", (name,)).rowcount:
            raise LaceleafError("unknown_name", f"unknown relation {name!r}")
        self._mutated = True
        self._snapshot_at_head = False
        if self._relations_data is not None:
            updated = dict(self._relations_data)
            updated.pop(name, None)
            self._relations_data = MappingProxyType(updated)

    def allocate_ids(self, counter: str, count: int) -> range:
        if type(count) is not int or count < 1:
            raise LaceleafError("invalid_argument", "count must be a positive integer")
        self._mutated = True
        self._snapshot_at_head = False
        end = self.db.execute(
            "INSERT INTO counters VALUES (?,?) ON CONFLICT(name) DO UPDATE SET top=top+excluded.top RETURNING top",
            (counter, count)).fetchone()[0]
        return range(end - count + 1, end + 1)

    def snapshot(self, name: str) -> None:
        _check_snapshot_name(name)
        data = [json.loads(row[0]) for row in self.db.execute("SELECT descriptor FROM relations ORDER BY name")]
        prior = self.db.execute("SELECT descriptors FROM snapshots WHERE name=?", (name,)).fetchone()
        if prior:
            _, prior_data = _snapshot(self.db, name)
            if prior_data != data:
                raise LaceleafError("name_collision", f"snapshot {name!r} already exists")
            if not self._mutated:
                self._snapshot_at_head = True
            return
        clash = self.db.execute("SELECT name FROM snapshots WHERE lower(name)=lower(?) AND name!=?", (name, name)).fetchone()
        if clash:
            raise LaceleafError("name_collision", f"snapshot {name!r} collides with {clash[0]!r}")
        # A transaction can take a snapshot and then change more relations. Its
        # intermediate snapshot and final head must have distinct revision IDs.
        version = self.db.execute("UPDATE head SET revision=revision+1 RETURNING revision").fetchone()[0]
        created = datetime.now(UTC).isoformat()
        snap_id = uuid4().hex
        self.db.execute(
            "INSERT INTO snapshots (name, revision, descriptors, created, id) VALUES (?,?,?,?,?)",
            (name, version, json.dumps(data), created, snap_id),
        )
        self._snapshot_at_head = True
        self._mutated = False

    def restore(self, name: str) -> None:
        _, data = _snapshot(self.db, name)
        self.retired.update(p for d in self.relations.values() for p in d.parts)
        self.db.execute("DELETE FROM relations")
        self.db.executemany("INSERT INTO relations VALUES (?,?)", [(d["name"], json.dumps(d)) for d in data])
        self._mutated = True
        self._snapshot_at_head = False
        self._relations_data = None

    def drop_snapshot(self, name: str) -> None:
        row = self.db.execute("DELETE FROM snapshots WHERE name=? RETURNING descriptors", (name,)).fetchone()
        if row is None:
            raise LaceleafError("unknown_name", f"unknown snapshot {name!r}")
        # A corrupt snapshot must still be droppable. Full GC can recover its parts.
        with suppress(ValueError, KeyError, TypeError):
            self.retired.update({p for d in json.loads(row[0]) for p in d["parts"]})
        self._mutated = True
        self._snapshot_at_head = False


def _unlink_parts(parts: set[str], unlink: Callable[[str], None], *, automatic: bool) -> set[str]:
    failed = set()
    for part in parts:
        try:
            unlink(part)
        except OSError:
            if not automatic:
                raise
            failed.add(part)
    return failed


def _still_pinned(path: Path) -> bool:
    try:
        with path.open() as pin:
            fcntl.flock(pin, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def _begin_write(db: sqlite3.Connection) -> None:
    try:
        db.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", 0) & 255 not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise
        raise LaceleafError("bucket_busy", "another writer holds the catalog lock; retry the write") from exc


class SQLiteCatalog:
    def __init__(self, root: Path, *, read_only: bool = False, lock_timeout: float = 0.0) -> None:
        self.root = Path(root)
        self.read_only = read_only
        self._lock_timeout = float(lock_timeout)
        self.pins = self.root / "pins"
        self._blocking_pins: tuple[Path, ...] = ()
        self._ro_lock = threading.Lock()
        self._ro_box: list[sqlite3.Connection | None] = [None]
        # layer -> (read connection, its data_version, queued refs): reused until any other connection commits
        self._priority_cache: dict[str, tuple[sqlite3.Connection, int, list[str]]] = {}
        self._ro_finalizer = weakref.finalize(self, _close_ro_conn, self._ro_box, self._ro_lock)
        self._head_cache: tuple[int, Mapping[str, RelationDescriptor], tuple[str, ...], str] | None = None
        if read_only:
            if (self.root / "catalog.sqlite3").exists():
                db = self._connect_ro()
                with self._ro_lock:
                    self._ro_box[0] = db
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self.pins.mkdir(exist_ok=True)
        (self.root / "reader.lock").touch(exist_ok=True)
        with closing(self._connect()) as db:
            uv = _check_user_version(db, self.root)
            db.execute("PRAGMA journal_mode=WAL")
            if uv == 0:
                db.executescript(f"""
                    BEGIN IMMEDIATE;
                    CREATE TABLE IF NOT EXISTS head (revision INTEGER NOT NULL);
                    INSERT INTO head SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM head);
                    CREATE TABLE IF NOT EXISTS relations (name TEXT PRIMARY KEY, descriptor TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, top INTEGER NOT NULL);
                    CREATE TABLE IF NOT EXISTS snapshots (
                        name TEXT PRIMARY KEY,
                        revision INTEGER,
                        descriptors TEXT,
                        created TEXT NOT NULL,
                        id TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS priority_queue (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        layer TEXT NOT NULL,
                        unit_ref TEXT NOT NULL,
                        request_id TEXT NOT NULL DEFAULT '',
                        UNIQUE(layer, unit_ref, request_id)
                    );
                    PRAGMA user_version={_FORMAT_VERSION};
                    COMMIT;
                """)

            db.execute("CREATE TABLE IF NOT EXISTS pending_reclaim (part TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS relation_meta (digest TEXT PRIMARY KEY, payload BLOB NOT NULL)")

    def close(self) -> None:
        _close_ro_conn(self._ro_box, self._ro_lock)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.root / "catalog.sqlite3", isolation_level=None, timeout=30)
        db.execute("PRAGMA synchronous=FULL")
        return db

    def _connect_ro(self) -> sqlite3.Connection:
        db_path = (self.root / "catalog.sqlite3").resolve()
        encoded = url_quote(str(db_path), safe="/:")
        db: sqlite3.Connection | None = None
        try:
            db = sqlite3.connect(
                f"file:{encoded}?mode=ro",
                uri=True,
                isolation_level=None,
                timeout=30,
                check_same_thread=False,
            )
            _check_user_version(db, self.root)
            db.execute("SELECT revision FROM head").fetchone()
            return db
        except sqlite3.OperationalError:
            if db is not None:
                db.close()
        except BaseException:
            if db is not None:
                db.close()
            raise
        wal_path = self.root / "catalog.sqlite3-wal"
        if wal_path.exists() and wal_path.stat().st_size > 0:
            raise LaceleafError(
                "read_only",
                f"cannot safely read uncheckpointed WAL catalog in read-only directory {self.root}",
            ) from None
        # Only use immutable=1 when no nonempty WAL exists, so the main DB file holds the complete catalog.
        imm = sqlite3.connect(
            f"file:{encoded}?mode=ro&immutable=1",
            uri=True,
            isolation_level=None,
            timeout=30,
            check_same_thread=False,
        )
        try:
            _check_user_version(imm, self.root)
        except BaseException:
            imm.close()
            raise
        return imm

    def _open_read(self) -> sqlite3.Connection:
        if self.read_only:
            return self._connect_ro()
        db = sqlite3.connect(
            self.root / "catalog.sqlite3",
            isolation_level=None,
            timeout=30,
            check_same_thread=False,
        )
        try:
            _check_user_version(db, self.root)
            db.execute("PRAGMA query_only=ON")
        except BaseException:
            db.close()
            raise
        return db

    @contextmanager
    def _ro_conn(self) -> Iterator[sqlite3.Connection]:
        with self._ro_lock:
            db = self._ro_box[0]
            if db is None:
                db = self._open_read()
                self._ro_box[0] = db
            try:
                yield db
            except sqlite3.Error:
                self._ro_box[0] = None
                with suppress(Exception):
                    db.close()
                raise
            finally:
                if self._ro_box[0] is db and db.in_transaction:
                    try:
                        db.execute("ROLLBACK")
                    except sqlite3.Error:
                        self._ro_box[0] = None
                        with suppress(Exception):
                            db.close()

    def counter_top(self, counter: str) -> int:
        with self._ro_conn() as db:
            row = db.execute("SELECT top FROM counters WHERE name=?", (counter,)).fetchone()
            return int(row[0]) if row else 0

    def head_revision(self) -> int:
        with self._ro_conn() as db:
            return int(db.execute("SELECT revision FROM head").fetchone()[0])

    def validate_snapshot(self, name: str, *, expected_id: str | None = None) -> None:
        with self._ro_conn() as db:
            _snapshot(db, name, expected_id=expected_id)

    def list_snapshots(self) -> list[SnapshotInfo]:
        with self._ro_conn() as db:
            rows = db.execute("SELECT name, revision, created, id FROM snapshots").fetchall()
        infos = [
            SnapshotInfo(
                name=str(name),
                revision=int(rev),
                created=datetime.fromisoformat(str(created)),
                id=str(snap_id),
            )
            for name, rev, created, snap_id in rows
        ]
        return sorted(infos, key=lambda s: (s.created, s.name))

    def _load_revision(
        self, snapshot: str | None, expected_id: str | None,
    ) -> tuple[_Read, tuple[str, ...], str]:
        with self._ro_conn() as db:
            db.execute("BEGIN")
            if snapshot is None:
                rev = int(db.execute("SELECT revision FROM head").fetchone()[0])
                cached = self._head_cache
                if cached is not None and cached[0] == rev:
                    _, rels, parts_tuple, parts_json = cached
                else:
                    rels = MappingProxyType({
                        name: _stored(db, json.loads(data))
                        for name, data in db.execute("SELECT * FROM relations")
                    })
                    parts_tuple = tuple(sorted({p for d in rels.values() for p in d.parts}))
                    parts_json = json.dumps(list(parts_tuple))
                    self._head_cache = (rev, rels, parts_tuple, parts_json)
                return _Read(rev, rels), parts_tuple, parts_json
            version, data = _snapshot(db, snapshot, expected_id=expected_id)
            rels = MappingProxyType({d["name"]: _stored(db, d) for d in data})
            parts_tuple = tuple(sorted({p for d in rels.values() for p in d.parts}))
            parts_json = json.dumps(list(parts_tuple))
            return _Read(version, rels), parts_tuple, parts_json

    @contextmanager
    def read(self, snapshot: str | None = None, *, expected_id: str | None = None) -> Iterator[_Read]:
        lock_path = self.root / "reader.lock"
        try:
            gate = lock_path.open("rb") if self.read_only else lock_path.open("a+b")
        except OSError as exc:
            if self.read_only:
                raise LaceleafError(
                    "read_only",
                    f"cannot coordinate read lock on read-only bucket {self.root}: {exc.strerror or exc}",
                ) from None
            raise

        pin_path: Path | None = None
        pin_fh = None
        try:
            fcntl.flock(gate, fcntl.LOCK_SH)
            revision, parts_tuple, parts_json = self._load_revision(snapshot, expected_id)

            # Promote to a per-reader pin file when writable so reclaim() can still collect other parts;
            # on read-only paths (EACCES/EPERM/EROFS), keep LOCK_SH on reader.lock for the revision lifetime.
            try:
                self.pins.mkdir(exist_ok=True)
                pin_path = self.pins / uuid4().hex
                pin_fh = pin_path.open("x", encoding="utf-8")
                _write_pin_payload(pin_fh, parts_json)
                fcntl.flock(pin_fh, fcntl.LOCK_EX)
                fcntl.flock(gate, fcntl.LOCK_UN)
                gate.close()
                gate = None
            except OSError as exc:
                if pin_fh is not None:
                    pin_fh.close()
                    pin_fh = None
                if pin_path is not None:
                    pin_path.unlink(missing_ok=True)
                    pin_path = None
                if not self.read_only or exc.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                    raise

            yield revision
        finally:
            if pin_fh is not None:
                pin_fh.close()
            if pin_path is not None:
                pin_path.unlink(missing_ok=True)
            if gate is not None:
                gate.close()

    @contextmanager
    def write(self) -> Iterator[_Write]:
        if self.read_only:
            raise LaceleafError("read_only", "cannot write to a read-only bucket")
        with closing(self._connect()) as db:
            _begin_write(db)
            with self._ro_lock:
                cached = self._head_cache
            tx = _Write(db, cached_head=(cached[0], cached[1]) if cached is not None else None)
            yield tx
            new_rev: int | None = None
            if not tx._snapshot_at_head:
                new_rev = int(db.execute("UPDATE head SET revision=revision+1 RETURNING revision").fetchone()[0])
            elif tx._relations_data is not None:
                new_rev = int(db.execute("SELECT revision FROM head").fetchone()[0])
            # Persist candidates with the publish. A crash or a busy reader gate
            # leaves them for the next writer, even across process restarts.
            db.executemany("INSERT OR IGNORE INTO pending_reclaim VALUES (?)", ((p,) for p in tx.retired))
            pending = db.execute("SELECT 1 FROM pending_reclaim LIMIT 1").fetchone()
            db.execute("COMMIT")
            if new_rev is not None and tx._relations_data is not None:
                parts_tuple = tuple(sorted({p for d in tx._relations_data.values() for p in d.parts}))
                parts_json = json.dumps(list(parts_tuple))
                with self._ro_lock:
                    if self._head_cache is None or self._head_cache[0] < new_rev:
                        self._head_cache = (new_rev, tx._relations_data, parts_tuple, parts_json)

        if pending:
            # Maintenance failure must not turn a committed write into a failed one.
            with suppress(OSError, sqlite3.Error, LaceleafError, ValueError, KeyError, TypeError):
                pins = self._blocking_pins
                if tx.retired or not pins or not all(_still_pinned(path) for path in pins):
                    self.reclaim(None, unlink=self._unlink_retired)

    def _unlink_retired(self, part: str) -> None:
        # Automatic cleanup only owns Laceleaf's generated immutable parts.
        path = Path(part)
        if len(path.parts) != 2 or path.is_absolute() or path.parts[0] == "..":
            return
        target = self.root / "data" / path
        if target.parent.is_symlink() or target.parent.parent.is_symlink():
            return
        if re.fullmatch(r"part-[0-9a-f]{32}\.parquet", path.name):
            target.unlink(missing_ok=True)

    def _layer_lock_path(self, layer: str, *, create_dir: bool = True) -> Path:
        locks_dir = self.root / "locks"
        if create_dir:
            locks_dir.mkdir(exist_ok=True)
        key = hashlib.sha256(layer.lower().encode("utf-8")).hexdigest()[:16]
        return locks_dir / f"layer-{key}.lock"

    def is_busy(self, *, layer: str | None = None) -> bool:
        """Return True if a worker currently holds the bucket lock or the given layer's lock."""
        worker_path = self.root / "worker.lock"
        if layer is None:
            return _flock_is_held(worker_path, mode=fcntl.LOCK_EX)
        if not isinstance(layer, str) or not layer.strip():
            raise LaceleafError("invalid_argument", f"layer must be a non-empty string or None, not {layer!r}")
        if _flock_is_held(worker_path, mode=fcntl.LOCK_SH):
            return True
        return _flock_is_held(self._layer_lock_path(layer, create_dir=False), mode=fcntl.LOCK_EX)

    def is_whole_bucket_locked(self) -> bool:
        """Return True if another worker currently holds an exclusive whole-bucket lock."""
        if self.read_only:
            return False
        worker_path = self.root / "worker.lock"
        if not worker_path.exists():
            return False
        fh = worker_path.open("a+b")
        try:
            try:
                fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            with suppress(OSError):
                fcntl.flock(fh, fcntl.LOCK_UN)
            return False
        finally:
            fh.close()

    def prioritize_units(
        self,
        layer: str,
        unit_refs: Sequence[str],
        *,
        request_id: str | None = None,
    ) -> None:
        """Record `unit_refs` as high-priority for the active background worker on `layer`."""
        if self.read_only:
            raise LaceleafError("read_only", "cannot prioritize units on a read-only bucket")
        refs = list(dict.fromkeys(str(r) for r in unit_refs if r))
        if not refs:
            return
        layer_key = layer.lower()
        req = request_id or ""
        with closing(self._connect()) as db:
            _begin_write(db)
            db.execute(_CREATE_PRIORITY_QUEUE_SQL)
            db.executemany(
                "INSERT OR IGNORE INTO priority_queue (layer, unit_ref, request_id) VALUES (?, ?, ?)",
                [(layer_key, ref, req) for ref in refs],
            )
            db.execute("COMMIT")

    def list_priority_units(self, layer: str) -> list[str]:
        """Return distinct queued priority `unit_refs` for `layer`, ordered oldest-first."""
        layer_key = layer.lower()
        with self._ro_conn() as db:
            version = int(db.execute("PRAGMA data_version").fetchone()[0])
            cached = self._priority_cache.get(layer_key)
            if cached is not None and cached[0] is db and cached[1] == version:
                return list(cached[2])
            try:
                rows = db.execute(
                    "SELECT unit_ref FROM priority_queue WHERE layer = ? GROUP BY unit_ref ORDER BY MIN(seq)",
                    (layer_key,),
                ).fetchall()
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc).lower():
                    raise
                rows = []
            refs = [str(row[0]) for row in rows]
            self._priority_cache[layer_key] = (db, version, refs)
        return list(refs)

    def clear_priority_units(
        self,
        layer: str,
        unit_refs: Sequence[str],
        *,
        request_id: str | None = None,
    ) -> None:
        """Remove `unit_refs` from `priority_queue` for `layer` (optionally scoped to `request_id`)."""
        if self.read_only:
            raise LaceleafError("read_only", "cannot clear priority units on a read-only bucket")
        refs = list(dict.fromkeys(str(r) for r in unit_refs if r))
        if not refs:
            return
        layer_key = layer.lower()
        with closing(self._connect()) as db:
            _begin_write(db)
            db.execute(_CREATE_PRIORITY_QUEUE_SQL)
            if request_id is not None:
                db.executemany(
                    "DELETE FROM priority_queue WHERE layer = ? AND unit_ref = ? AND request_id = ?",
                    [(layer_key, ref, request_id) for ref in refs],
                )
            else:
                db.executemany(
                    "DELETE FROM priority_queue WHERE layer = ? AND unit_ref = ?",
                    [(layer_key, ref) for ref in refs],
                )
            db.execute("COMMIT")

    def busy_message(self, *, layer: str | None = None) -> str:
        """Format an actionable `bucket_busy` error message naming the current lock holder."""
        if layer is None:
            return _format_busy_message("another worker owns this bucket", self.root / "worker.lock")
        return _format_busy_message(f"another worker owns layer {layer!r}", self._layer_lock_path(layer))

    @contextmanager
    def worker_lock(
        self,
        timeout: float | None = None,
        *,
        layer: str | None = None,
    ) -> Iterator[None]:
        if self.read_only:
            raise LaceleafError("read_only", "cannot acquire worker lock on a read-only bucket")
        eff_timeout = self._lock_timeout if timeout is None else float(timeout)
        deadline = None if eff_timeout < 0 else time.monotonic() + eff_timeout
        worker_path = self.root / "worker.lock"
        if layer is None:
            worker_fh = _flock_acquire(
                worker_path,
                fcntl.LOCK_EX,
                deadline,
                busy_msg="another worker owns this bucket",
            )
            try:
                yield
            finally:
                _flock_release(worker_fh, exclusive=True)
            return

        worker_fh = _flock_acquire(
            worker_path,
            fcntl.LOCK_SH,
            deadline,
            busy_msg="another worker owns this bucket",
        )
        layer_fh: BinaryIO | None = None
        try:
            layer_fh = _flock_acquire(
                self._layer_lock_path(layer),
                fcntl.LOCK_EX,
                deadline,
                busy_msg=f"another worker owns layer {layer!r}",
            )
            yield
        finally:
            if layer_fh is not None:
                _flock_release(layer_fh, exclusive=True)
            _flock_release(worker_fh)

    def reclaim(
        self,
        candidates: Iterable[str] | None,
        *,
        unlink: Callable[[str], None],
        on_kept: Callable[[set[str], Mapping[str, RelationDescriptor], list[Mapping[str, RelationDescriptor]]], None] | None = None,
    ) -> None:
        if self.read_only:
            raise LaceleafError("read_only", "cannot reclaim a read-only bucket")
        with closing(self._connect()) as db:
            _begin_write(db)
            with (self.root / "reader.lock").open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return  # A reader is still registering its pin.
                head = [json.loads(raw) for raw, in db.execute("SELECT descriptor FROM relations")]
                snapshots = [json.loads(raw) for raw, in db.execute("SELECT descriptors FROM snapshots")]
                kept = {p for group in (head, *snapshots) for d in group for p in d["parts"]}
                # A later drop/replace queues durable references again. Only
                # transient reader pins need a retry on the next publication.
                pending = {p for p, in db.execute("SELECT part FROM pending_reclaim")}
                durable = pending & kept
                blockers = []
                for path in self.pins.iterdir():
                    try:
                        pin = path.open(encoding="utf-8")
                    except FileNotFoundError:
                        continue  # The reader released its pin after directory listing.
                    with pin:
                        try:
                            fcntl.flock(pin, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            pinned = json.load(pin)
                            if not pending.isdisjoint(pinned):
                                blockers.append(path)
                            kept.update(pinned)
                        else:
                            path.unlink(missing_ok=True)  # Its owner exited.
                removed = (pending if candidates is None else set(candidates)) - kept
                failed = _unlink_parts(removed, unlink, automatic=candidates is None)
                removed -= failed
                db.executemany("DELETE FROM pending_reclaim WHERE part=?", ((p,) for p in durable | (pending & removed)))
                if on_kept is not None:
                    snap_rels_list: list[Mapping[str, RelationDescriptor]] = [
                        MappingProxyType({d["name"]: _stored(db, d) for d in group}) for group in snapshots
                    ]
                    on_kept(kept, _Write(db).relations, snap_rels_list)
                if candidates is not None:
                    live_meta = {d.get("meta_id") for group in (head, *snapshots) for d in group}
                    unused = [row for row in db.execute("SELECT digest FROM relation_meta") if row[0] not in live_meta]
                    db.executemany("DELETE FROM relation_meta WHERE digest=?", unused)
                db.commit()
                if candidates is None:
                    self._blocking_pins = () if failed else tuple(blockers)
