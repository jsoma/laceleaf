"""Focused tests for SQLiteCatalog caching, persistent RO connection, and schema.arrow_to_duck."""
from __future__ import annotations

import threading
from collections.abc import Mapping

import duckdb
import pyarrow as pa
import pytest

import laceleaf.schema as sc
import laceleaf.storage.sqlite as cs
from laceleaf.errors import LaceleafError
from laceleaf.storage.catalog import RelationDescriptor
from laceleaf.storage.sqlite import SQLiteCatalog


def _desc(name: str, parts: tuple[str, ...] = (), meta: dict | None = None) -> RelationDescriptor:
    return RelationDescriptor(
        name=name,
        schema=(("id", "BIGINT"), ("text", "VARCHAR")),
        policy="keyed",
        parts=parts,
        keys=("id",),
        meta=meta or {},
    )


def test_write_relations_cache_and_copy_on_write(tmp_path, monkeypatch):
    cat = SQLiteCatalog(tmp_path)
    with cat.write() as tx:
        tx.set_relation(_desc("a", ("a1.parquet",)))
        tx.set_relation(_desc("b", ("b1.parquet",)))
        tx.snapshot("snap1")

    calls = 0
    orig_desc = cs._descriptor

    def count_desc(data):
        nonlocal calls
        calls += 1
        return orig_desc(data)

    monkeypatch.setattr(cs, "_descriptor", count_desc)

    # Fresh catalog so _Write loads from SQLite once (2 relations)
    cat2 = SQLiteCatalog(tmp_path)
    try:
        with cat2.write() as tx:
            r1 = tx.relations
            r2 = tx.relations
            assert r1 is r2
            assert r1 == r2
            assert r1["a"] is r1["a"] and r1.get("a") is r1["a"]
            assert r1["a"] is r2["a"]
            assert isinstance(r1, Mapping)
            assert calls == 2
            with pytest.raises(TypeError):
                r1["x"] = _desc("x")  # type: ignore[index]

            # set_relation updates cache without mutating captured snapshot r1,
            # normalizes JSON-roundtripped meta (tuple -> list), and freezes nested meta
            tx.set_relation(_desc("c", ("c1.parquet",), meta={"stage": ("main", "c"), "nested": {"k": [1]}}))  # type: ignore[dict-item]
            assert "c" not in r1
            r3 = tx.relations
            assert set(r3) == {"a", "b", "c"}
            assert r3["c"].meta["stage"] == ["main", "c"]
            assert isinstance(r3["c"].meta["stage"], list)
            with pytest.raises(TypeError):
                r3["c"].meta["mutated"] = True  # type: ignore[index]
            with pytest.raises(TypeError):
                r3["c"].meta["nested"]["k"].append(99)  # type: ignore[index,union-attr]
            with pytest.raises(TypeError):
                r3["c"].meta["nested"]["x"] = 1  # type: ignore[index]
            assert tx.relations["c"].meta["nested"] == {"k": [1]}

            # drop_relation updates cache without mutating r3
            tx.drop_relation("b")
            assert "b" in r3
            assert set(tx.relations) == {"a", "c"}

            # restore invalidates cache so subsequent access sees restored relations
            tx.restore("snap1")
            restored = tx.relations
            assert set(restored) == {"a", "b"}
    finally:
        cat.close()
        cat2.close()


def test_isolated_relations_identity_within_revision_and_isolation_across_reads(tmp_path):
    cat = SQLiteCatalog(tmp_path)
    try:
        with cat.write() as tx:
            tx.set_relation(_desc("a", ("p1.parquet",), meta={"nested": {"tags": ["x"]}}))
        with cat.read() as r1:
            a1 = r1.relations["a"]
            assert r1.relations["a"] is a1
            assert r1.relations.get("a") is a1
            with pytest.raises(TypeError):
                a1.meta["mutated"] = True  # type: ignore[index]
            with pytest.raises(TypeError):
                a1.meta["nested"]["tags"].append("y")  # type: ignore[index,union-attr]
        with cat.read() as r2:
            assert r2.relations is r1.relations
            assert r2.relations["a"] is a1
            assert r2.relations["a"].meta == {"nested": {"tags": ["x"]}}
    finally:
        cat.close()


def test_descriptor_and_citation_meta_are_read_only():
    import json
    from types import MappingProxyType

    from laceleaf.units import Citation, WholeUnit, plugins

    desc = _desc("r", meta=MappingProxyType({"k": {"nums": [1, 2]}}))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        desc.meta["x"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        desc.meta["k"]["nums"].append(3)  # type: ignore[index,union-attr]
    assert json.loads(json.dumps(desc.meta)) == {"k": {"nums": [1, 2]}}

    cite = Citation(
        ref="r:1.0#unit~abcd",
        unit_ref="r:1.0",
        found_in="r",
        location=WholeUnit(),
        meta=MappingProxyType({"tags": ["a"], "nested": {"v": 1}}),
    )
    assert cite.meta == {"tags": ["a"], "nested": {"v": 1}}
    with pytest.raises(TypeError):
        cite.meta["x"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        cite.meta["tags"].append("b")  # type: ignore[index]
    with pytest.raises(TypeError):
        cite.meta["nested"]["v"] = 2  # type: ignore[index]
    assert json.loads(plugins.canonical_json(cite.meta, "meta")) == {"tags": ["a"], "nested": {"v": 1}}
    assert json.loads(json.dumps(cite.meta)) == {"tags": ["a"], "nested": {"v": 1}}


def test_freeze_json_detaches_container_subclasses():
    import json

    from laceleaf.storage.catalog import FrozenDict, FrozenList, freeze_json
    from laceleaf.units import Citation, WholeUnit

    class Tags(list):
        pass

    class MetaDict(dict):
        pass

    class MetaTuple(tuple):
        pass

    class SubFrozenDict(FrozenDict):
        pass

    class SubFrozenList(FrozenList):
        pass

    tags = Tags(["draft"])
    inner_meta = MetaDict({"items": MetaTuple([tags])})
    caller_meta = MetaDict({"tags": tags, "inner": inner_meta})

    desc = _desc("r", meta=caller_meta)
    cite = Citation("unit:t:1", "t:1", "t", WholeUnit(), meta=caller_meta)

    tags.append("changed")
    inner_meta["injected"] = True
    caller_meta["extra"] = "bad"

    expected = {"tags": ["draft"], "inner": {"items": [["draft"]]}}
    for frozen in (desc.meta, cite.meta):
        assert type(frozen) is FrozenDict
        assert type(frozen["tags"]) is FrozenList
        assert isinstance(frozen["tags"], list)
        assert type(frozen["inner"]) is FrozenDict
        assert type(frozen["inner"]["items"]) is FrozenList
        assert type(frozen["inner"]["items"][0]) is FrozenList
        assert frozen == expected
        assert json.loads(json.dumps(frozen)) == expected
        with pytest.raises(TypeError):
            frozen["mutated"] = 1  # type: ignore[index]
        with pytest.raises(TypeError):
            frozen["tags"].append("mutated")  # type: ignore[index]
        with pytest.raises(TypeError):
            frozen["inner"]["items"][0].append("mutated")  # type: ignore[index]
        with pytest.raises(TypeError):
            frozen["inner"]["x"] = 1  # type: ignore[index]

    # Exact FrozenDict/FrozenList instances are returned directly; subclasses are detached into base frozen types.
    assert freeze_json(desc.meta) is desc.meta
    assert freeze_json(desc.meta["tags"]) is desc.meta["tags"]
    sub_dict = SubFrozenDict({"k": SubFrozenList([1, 2])})
    detached = freeze_json(sub_dict)
    assert type(detached) is FrozenDict
    assert type(detached["k"]) is FrozenList
    assert detached == {"k": [1, 2]}


def test_read_revision_cache_external_writer_and_aborted_write(tmp_path, monkeypatch):
    cat = SQLiteCatalog(tmp_path)
    other = SQLiteCatalog(tmp_path)
    try:
        with cat.write() as tx:
            tx.set_relation(_desc("a", ("p1.parquet",)))

        calls = 0
        open_read_calls = 0
        orig_desc = cs._descriptor
        orig_open_read = SQLiteCatalog._open_read

        def count_desc(data):
            nonlocal calls
            calls += 1
            return orig_desc(data)

        def count_open_read(self):
            nonlocal open_read_calls
            open_read_calls += 1
            return orig_open_read(self)

        monkeypatch.setattr(cs, "_descriptor", count_desc)
        monkeypatch.setattr(SQLiteCatalog, "_open_read", count_open_read)

        # First read populates cache and opens 1 persistent RO connection
        with cat.read() as r1:
            assert set(r1.relations) == {"a"}
        assert open_read_calls == 1
        first_calls = calls

        # Subsequent reads at same revision hit cache: 0 new _descriptor calls, 0 new RO conns, zero cloning
        for _ in range(5):
            with cat.read() as r:
                assert r.revision == r1.revision
                assert r.relations is r1.relations
                assert r.relations == r1.relations
        assert calls == first_calls
        assert open_read_calls == 1
        assert cat.head_revision() == r1.revision
        assert open_read_calls == 1

        # Aborted write must not corrupt cache
        with pytest.raises(RuntimeError, match="abort"), cat.write() as tx:
            _ = tx.relations
            tx.set_relation(_desc("aborted", ("bad.parquet",)))
            raise RuntimeError("abort")
        with cat.read() as r_after_abort:
            assert set(r_after_abort.relations) == {"a"}
            assert r_after_abort.revision == r1.revision

        # External writer bumps revision -> cat detects and reloads
        with other.write() as tx:
            tx.set_relation(_desc("b", ("p2.parquet",)))
        with cat.read() as r2:
            assert r2.revision > r1.revision
            assert set(r2.relations) == {"a", "b"}
        assert open_read_calls == 1
    finally:
        cat.close()
        other.close()


def test_ro_conn_close_checkpoints_wal_for_readonly_reopen_and_recovers(tmp_path):
    cat = SQLiteCatalog(tmp_path)
    with cat.write() as tx:
        tx.set_relation(_desc("a", ("p1.parquet",)))
        tx.snapshot("v1")
    with cat.read() as r:
        assert set(r.relations) == {"a"}
    # Write again while persistent RO conn is open (leaves WAL active until close)
    with cat.write() as tx:
        tx.set_relation(_desc("b", ("p2.parquet",)))

    # Closing catalog closes persistent RO conn -> SQLite checkpoints & removes WAL/SHM
    cat.close()
    assert not (tmp_path / "catalog.sqlite3-wal").exists() or (tmp_path / "catalog.sqlite3-wal").stat().st_size == 0

    # Directory can be chmodded 0500 and read via read_only=True catalog
    pins_dir = tmp_path / "pins"
    orig_root_mode = tmp_path.stat().st_mode
    orig_pins_mode = pins_dir.stat().st_mode
    try:
        pins_dir.chmod(0o500)
        tmp_path.chmod(0o500)
        ro = SQLiteCatalog(tmp_path, read_only=True)
        try:
            with ro.read("v1") as snap:
                assert set(snap.relations) == {"a"}
            with ro.read() as head:
                assert set(head.relations) == {"a", "b"}
        finally:
            ro.close()
    finally:
        tmp_path.chmod(orig_root_mode)
        pins_dir.chmod(orig_pins_mode)

    # Calling read() after close() transparently reopens the RO connection
    with cat.read() as reopened:
        assert set(reopened.relations) == {"a", "b"}

    # Failed snapshot read leaves persistent RO conn healthy (no stuck transaction)
    with pytest.raises(LaceleafError) as exc, cat.read("no_such_snapshot"):
        pass
    assert exc.value.code == "unknown_name"
    assert cat._ro_box[0] is not None
    assert not cat._ro_box[0].in_transaction
    cat.close()


def test_ro_conn_multithreaded_reads(tmp_path):
    cat = SQLiteCatalog(tmp_path)
    try:
        with cat.write() as tx:
            tx.set_relation(_desc("a", ("p1.parquet",)))
        errors: list[Exception] = []

        def worker():
            try:
                for _ in range(10):
                    with cat.read() as r:
                        assert set(r.relations) == {"a"}
                    assert cat.head_revision() >= 1
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
    finally:
        cat.close()


def test_arrow_to_duck_parity_fast_path_and_cache(monkeypatch):
    con = duckdb.connect(":memory:")
    all_types = [
        *sc._ARROW_TO_DUCK_FAST.keys(),
        pa.timestamp("us", tz="America/New_York"),
        pa.decimal128(10, 2),
        pa.decimal128(38, 10),
        pa.large_list(pa.string()),
        pa.list_(pa.string(), 3),
        pa.list_(pa.list_(pa.int64())),
        pa.struct([("a", pa.int64()), ("b", pa.string()), ("c", pa.list_(pa.float64()))]),
        pa.map_(pa.string(), pa.int64()),
        pa.dictionary(pa.int32(), pa.string()),
    ]
    for arrow_type in all_types:
        expected = str(con.from_arrow(pa.schema([("x", arrow_type)]).empty_table()).types[0])
        assert sc.arrow_to_duck(arrow_type) == expected

    # Fast-path types never touch _type_con
    tc_calls = 0
    orig_tc = sc._type_con

    def count_tc():
        nonlocal tc_calls
        tc_calls += 1
        return orig_tc()

    monkeypatch.setattr(sc, "_type_con", count_tc)

    for arrow_type in sc._ARROW_TO_DUCK_FAST:
        sc.arrow_to_duck(arrow_type)
    assert tc_calls == 0

    # Non-fast-path types delegate directly to DuckDB (no unbounded LRU cache)
    dec_t = pa.decimal128(10, 2)
    assert sc.arrow_to_duck(dec_t) == "DECIMAL(10,2)"
    assert tc_calls == 1

    # Nested and dictionary-wrapped types with child field metadata bypass fast path in both lookup orders
    child_plain = pa.field("item", pa.string())
    child_json = pa.field(
        "item", pa.string(), metadata={b"ARROW:extension:name": b"arrow.json", b"ARROW:extension:metadata": b""}
    )
    for plain_t, tagged_t in [
        (pa.list_(child_plain), pa.list_(child_json)),
        (pa.struct([child_plain]), pa.struct([child_json])),
        (pa.dictionary(pa.int32(), pa.list_(child_plain)), pa.dictionary(pa.int32(), pa.list_(child_json))),
        (pa.dictionary(pa.int32(), pa.struct([child_plain])), pa.dictionary(pa.int32(), pa.struct([child_json]))),
    ]:
        exp_plain = str(con.from_arrow(pa.schema([("x", plain_t)]).empty_table()).types[0])
        exp_tagged = str(con.from_arrow(pa.schema([("x", tagged_t)]).empty_table()).types[0])
        assert exp_plain != exp_tagged
        assert sc.arrow_to_duck(plain_t) == exp_plain
        assert sc.arrow_to_duck(tagged_t) == exp_tagged
        assert sc.arrow_to_duck(tagged_t) == exp_tagged
        assert sc.arrow_to_duck(plain_t) == exp_plain
        assert f"NULL::{exp_plain}" in sc.empty_select(pa.schema([pa.field("c", plain_t)]))
        assert f"NULL::{exp_tagged}" in sc.empty_select(pa.schema([pa.field("c", tagged_t)]))
        assert f"NULL::{exp_tagged}" in sc.empty_select(pa.schema([pa.field("c", tagged_t)]))
        assert f"NULL::{exp_plain}" in sc.empty_select(pa.schema([pa.field("c", plain_t)]))

    # Unsupported and non-DataType inputs raise invalid_argument
    for bad in [pa.float16(), "VARCHAR", [], None, 123]:
        with pytest.raises(LaceleafError) as exc:
            sc.arrow_to_duck(bad)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"

    # empty_select parity on built-in schemas without touching _type_con
    before_tc = tc_calls
    for schema in (sc.FILES, sc.STATUS, sc.DOCS):
        duck_types = con.from_arrow(schema.empty_table()).types
        expected_sql = (
            "SELECT "
            + ", ".join(f"NULL::{dt} AS {sc.q(f.name)}" for f, dt in zip(schema, duck_types, strict=True))
            + " WHERE false"
        )
        assert sc.empty_select(schema) == expected_sql
    assert tc_calls == before_tc

    # Unhashable pa.ExtensionType subclasses bypass hash caches and match DuckDB inference
    class Money(pa.ExtensionType):
        def __init__(self) -> None:
            super().__init__(pa.int64(), "laceleaf.test.money")

        def __arrow_ext_serialize__(self) -> bytes:
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type: pa.DataType, serialized: bytes) -> Money:
            return cls()

    money = Money()
    expected_money = str(con.from_arrow(pa.schema([("x", money)]).empty_table()).types[0])
    assert sc.arrow_to_duck(money) == expected_money == "BIGINT"

    # empty_select preserves field metadata (e.g. arrow.json, arrow.uuid) via whole-schema inference
    meta_schema = pa.schema(
        [
            pa.field("payload", pa.string(), metadata={b"ARROW:extension:name": b"arrow.json", b"ARROW:extension:metadata": b""}),
            pa.field("uid", pa.binary(16), metadata={b"ARROW:extension:name": b"arrow.uuid", b"ARROW:extension:metadata": b""}),
            pa.field("plain", pa.int64()),
        ]
    )
    meta_duck_types = con.from_arrow(meta_schema.empty_table()).types
    expected_meta_sql = (
        "SELECT "
        + ", ".join(f"NULL::{dt} AS {sc.q(f.name)}" for f, dt in zip(meta_schema, meta_duck_types, strict=True))
        + " WHERE false"
    )
    assert sc.empty_select(meta_schema) == expected_meta_sql
    assert "JSON" in expected_meta_sql and "UUID" in expected_meta_sql
    con.close()
