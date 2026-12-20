"""Small relations are copied into memory (`_laceleaf."<name>$mat"`) on a warm connection: when the copy is made, kept,
refreshed and evicted, and how its size is estimated from Parquet footers."""
from __future__ import annotations

import gc
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import laceleaf
from laceleaf import bucket as bucket_mod
from laceleaf import relation
from laceleaf.citations import CITATION_REGISTRY_NAME
from laceleaf.core import bind as core_bind
from laceleaf.core import pool as core_pool


def _mat_tables(con: Any) -> set[str]:
    rows = con.execute(
        "SELECT table_name FROM duckdb_tables() "
        "WHERE NOT internal AND NOT temporary AND database_name = current_database() "
        "AND schema_name = '_laceleaf' AND ends_with(table_name, '$mat')"
    ).fetchall()
    return {str(name)[: -len("$mat")] for (name,) in rows}


def _spy_materialize(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    orig = bucket_mod._materialize_warm_conn

    def wrapped(core: Any, rev: Any, con: Any) -> None:
        calls.append(rev.revision)
        orig(core, rev, con)

    monkeypatch.setattr(bucket_mod, "_materialize_warm_conn", wrapped)
    return calls


def test_write_return_relations_defer_mat_until_queried_and_warm_subsequent_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`add_files`, `sync_folder`, `add_table`, and `run(..., into=...)` defer `$mat` materialization
    until a query actually executes; lazy chaining stays deferred and first execution warms `$mat`."""
    src = tmp_path / "src"
    src.mkdir()
    for i in range(6):
        (src / f"doc_{i:02d}.txt").write_text(f"Body line {i} alpha.\n", encoding="utf-8")

    @laceleaf.tool(columns={"tag": str})
    def tagger(f: laceleaf.File) -> dict[str, Any]:
        return {"tag": f"tag_{Path(f.file).stem}"}

    root = tmp_path / "bucket"
    with laceleaf.open(root, create=True) as b:
        mat_calls = _spy_materialize(monkeypatch)

        # 1. Write-only sequence across all four write-return APIs must not invoke `_materialize_warm_conn`.
        r_files = b.add_files("files", sorted(src.glob("*.txt"))[:3], copy=False)
        assert r_files.name == "files"
        assert r_files.summary.added == 3
        assert mat_calls == []
        assert b._warm_conn is None

        r_more = b.add_files("files", sorted(src.glob("*.txt"))[3:5], copy=False)
        assert r_more.summary.added == 2 and mat_calls == [] and b._warm_conn is None

        r_sync = b.sync_folder("synced", src, copy=False)
        assert r_sync.name == "synced"
        assert r_sync.summary.added == 6
        assert mat_calls == []
        assert b._warm_conn is None

        r_tbl = b.add_table("notes", [{"id": i, "v": f"n{i}"} for i in range(5)], key="id")
        assert r_tbl.name == "notes"
        assert r_tbl.summary.added == 5
        assert mat_calls == []
        assert b._warm_conn is None

        r_run = r_sync.run(tagger, into="tagged", strict=True)
        assert r_run.name == "tagged"
        assert r_run.summary.processed == 6
        assert mat_calls == []
        assert b._warm_conn is None

        # 2. Lazy relation builders on write-return Relations must not trigger `$mat` before execution.
        lazy_chain = r_run.filter("tag IS NOT NULL").project("tag").limit(10)
        assert mat_calls == []
        assert b._warm_conn is None

        # 3. Executing the chained query materializes `$mat` ONCE and promotes `b._warm_conn`.
        rows_first = sorted(lazy_chain.fetchall())
        assert len(rows_first) == 6
        assert len(mat_calls) == 1
        assert b._warm_conn is not None and b._warm_conn.con is not None
        warm_con = b._warm_conn.con
        assert {"files", "synced", "notes", "tagged"} <= _mat_tables(warm_con)

        # 4. Subsequent reads via the write-return Relation, `b[...]`, and `b.sql(...)` reuse `warm_con`
        #    with 0 additional `_materialize_warm_conn` calls.
        assert sorted(r_run.project("tag").fetchall()) == rows_first
        assert sorted(b["tagged"].project("tag").fetchall()) == rows_first
        assert b.sql("SELECT count(*) FROM tagged").fetchone() == (6,)
        assert len(mat_calls) == 1
        assert b._warm_conn is not None and b._warm_conn.con is warm_con

    # 5. Exact parity with a fresh cold bucket open.
    with laceleaf.open(root) as cold:
        assert sorted(cold["tagged"].project("tag").fetchall()) == rows_first
        assert len(cold["files"].fetchall()) == 5
        assert len(cold["synced"].fetchall()) == 6
        assert len(cold["notes"].fetchall()) == 5


def test_held_write_return_relation_preserves_pinned_revision_after_later_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unqueried write-return Relation held across a subsequent write stays pinned to its old revision
    when queried later and does not clobber `b._warm_conn` or `shared_warm` for the newer head revision."""
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        mat_calls = _spy_materialize(monkeypatch)

        rel_v1 = b.add_table("items", [{"id": 1, "v": "v1"}], key="id")
        rel_v2 = b.add_table("items", [{"id": 2, "v": "v2"}], key="id")
        assert mat_calls == []

        # Querying stale `rel_v1` reads exact rev-1 snapshot without materializing or overwriting head.
        assert rel_v1.project("id, v").fetchall() == [(1, "v1")]
        assert mat_calls == []
        assert b._warm_conn is None

        # Querying head `rel_v2` materializes rev-2 and promotes `b._warm_conn`.
        assert sorted(rel_v2.project("id, v").fetchall()) == [(1, "v1"), (2, "v2")]
        assert len(mat_calls) == 1
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert "items" in _mat_tables(b._warm_conn.con)
        reg = core_pool._bind_registry(b.core)
        assert reg.shared_warm is not None and reg.shared_warm.con is b._warm_conn.con

        # `rel_v1` still reads its pinned rev-1 snapshot after rev-2 is materialized.
        assert rel_v1.project("id, v").fetchall() == [(1, "v1")]


def test_concurrent_queries_on_deferred_write_return_relation_are_thread_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent readers querying a deferred write-return Relation and `b[...]` / `b.sql(...)`
    serialize lazy materialization cleanly with zero errors and exact row parity."""
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        mat_calls = _spy_materialize(monkeypatch)
        rel = b.add_table("items", [{"id": i, "v": f"v{i}"} for i in range(40)], key="id")
        assert mat_calls == []

        n_threads = 6
        barrier = threading.Barrier(n_threads)
        errors: list[BaseException] = []
        counts: list[int] = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            try:
                barrier.wait(timeout=10.0)
                if idx == 0:
                    n = len(rel.fetchall())
                elif idx % 2 == 1:
                    n = len(b["items"].fetchall())
                else:
                    row = b.sql("SELECT count(*) FROM items").fetchone()
                    assert row is not None
                    n = int(row[0])
                with lock:
                    counts.append(n)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive()

        assert errors == []
        assert counts == [40] * n_threads
        assert len(mat_calls) == 1
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert "items" in _mat_tables(b._warm_conn.con)


def test_deferred_mat_exception_safety_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If lazy `_materialize_warm_conn` raises on first query of a write-return Relation,
    bucket state stays clean and subsequent reads recover without leaking checked-out binds."""
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        rel = b.add_table("items", [{"id": 1, "v": "ok"}], key="id")
        orig_mat = bucket_mod._materialize_warm_conn

        def boom_mat(core: Any, rev: Any, con: Any) -> None:
            raise RuntimeError("injected lazy mat failure")

        monkeypatch.setattr(bucket_mod, "_materialize_warm_conn", boom_mat)
        with pytest.raises(RuntimeError, match="injected lazy mat failure"):
            rel.fetchall()

        reg = core_pool._bind_registry(b.core)
        assert b._warm_conn is None
        assert reg.shared_warm is None
        assert reg.checked_out == {}
        assert all(not e.closed and not e.poisoned for e in b.core._idle_binds)

        monkeypatch.setattr(bucket_mod, "_materialize_warm_conn", orig_mat)
        assert b["items"].project("id, v").fetchall() == [(1, "ok")]
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert "items" in _mat_tables(b._warm_conn.con)


def test_a_released_connection_is_taken_back_at_the_same_revision_with_its_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Releasing a connection keeps its in-memory copies, and the next read at that revision binds and copies nothing."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("alpha", [{"id": i, "v": f"a{i}"} for i in range(5)], key="id").fetchall()
        b._release_cached_handles(drop_warm_conn=True)
        (idle,) = b.core._idle_binds
        mat_names = set(idle.state.mat_names)
        assert "alpha" in mat_names & idle.state.bound_names and "alpha" in _mat_tables(idle.con)

        rebound: list[str] = []
        orig_bind = core_bind._bind_relation_view

        def spy_bind(core: Any, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
            rebound.append(name)
            return orig_bind(core, con, rev, name, *args, **kwargs)

        monkeypatch.setattr(core_bind, "_bind_relation_view", spy_bind)
        estimated = _spy_estimates(monkeypatch)
        assert b.sql("SELECT count(*) FROM alpha").fetchone() == (5,)
        assert rebound == [] and estimated == []
        assert b._warm_conn is not None and b._warm_conn.con is idle.con
        assert idle.state.mat_names == mat_names <= _mat_tables(idle.con)


def test_modify_drop_upstream_change_and_restore_refresh_mat_without_stale_reads(tmp_path: Path) -> None:
    """Modifying, dropping, updating upstream dependencies, or restoring a materialized relation drops its `$mat`."""

    @laceleaf.tool(columns={"out": str}, version=1)
    def tag(row: laceleaf.Row) -> dict[str, str]:
        return {"out": f"v:{row['text']}"}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}], key="id")
        b["items"].run(tag, into="tagged")
        assert sorted(b.sql("SELECT id, out FROM tagged").fetchall()) == [(1, "v:one"), (2, "v:two")]
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert {"items", "tagged"} <= _mat_tables(b._warm_conn.con)

        b.snapshot("snap1")

        # 1. Modify `items` (and remove id=2): both `items$mat` and downstream derived `tagged$mat` refresh cleanly.
        b._release_cached_handles(drop_warm_conn=True)
        b.add_table("items", [{"id": 1, "text": "one_v2"}], key="id", mode="replace")
        assert b.sql("SELECT id, text FROM items").fetchall() == [(1, "one_v2")]
        # Derived layer `tagged` must not serve stale row 2 from an old `$mat` copy.
        assert b.sql("SELECT id, out FROM tagged").fetchall() == []

        # 2. Drop a cited table and recreate it without citations: no stale `$mat` or `_evidence` view.
        b.add_table("claims", [{"id": 1, "cite": None}], key="id", types={"cite": laceleaf.Citation})
        assert b.sql("SELECT * FROM claims_evidence").fetchall() == []
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert "claims" in _mat_tables(b._warm_conn.con)
        b._release_cached_handles(drop_warm_conn=True)
        b.drop("claims")
        assert b.sql("SELECT count(*) FROM items").fetchone() == (1,)
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert "claims" not in _mat_tables(b._warm_conn.con)
        b.add_table("claims", [{"id": 9, "cite": "plain"}], key="id")
        assert b.sql("SELECT id, cite FROM claims").fetchall() == [(9, "plain")]
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.sql("SELECT * FROM claims_evidence").fetchall()
        assert exc.value.code == "invalid_sql"

        # 3. Restore snapshot `snap1`: idle binds are drained and all relations read exact snap1 state.
        b.restore("snap1")
        assert b.core._idle_binds == []
        assert sorted(b.sql("SELECT id, text FROM items").fetchall()) == [(1, "one"), (2, "two")]
        assert sorted(b.sql("SELECT id, out FROM tagged").fetchall()) == [(1, "v:one"), (2, "v:two")]


def _cold_read_tagged(root: Path) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    with laceleaf.open(root) as cold:
        return (
            sorted(cold.sql("SELECT id, out FROM tagged").fetchall()),
            sorted(cold.sql("SELECT id, out FROM v_after").fetchall()),
        )


def test_upstream_data_only_edit_invalidates_downstream_retained_mat_and_keeps_view_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An upstream data-only `parts` edit drops downstream retained `$mat` tables (even through ordinary views)
    so warm reads match cold reads, while non-materialized downstream views keep the no-rebind fast path."""

    @laceleaf.tool(columns={"out": str}, version=1)
    def tag(row: laceleaf.Row) -> dict[str, str]:
        return {"out": f"v:{row['text']}"}

    root = tmp_path / "b_mat_data_only"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}], key="id")
        b.save_view("v_items", "SELECT unit_ref, id, text FROM items")
        b["v_items"].run(tag, into="tagged")
        b.save_view("v_after", "SELECT id, out FROM tagged")

        assert sorted(b.sql("SELECT id, out FROM tagged").fetchall()) == [(1, "v:one"), (2, "v:two")]
        assert sorted(b.sql("SELECT id, out FROM v_after").fetchall()) == [(1, "v:one"), (2, "v:two")]
        assert b._warm_conn is not None and b._warm_conn.con is not None
        parked_con = b._warm_conn.con
        assert {"items", "tagged"} <= _mat_tables(parked_con)
        assert parked_con.execute('SELECT count(*) FROM _laceleaf."tagged$mat"').fetchone() == (2,)

        # Park the warm connection in `_idle_binds` so the next read syncs it in place.
        b._release_cached_handles(drop_warm_conn=True)
        parked_entries = [e for e in b.core._idle_binds if e.con is parked_con]
        assert len(parked_entries) == 1 and {"items", "tagged"} <= parked_entries[0].state.mat_names

        rebound: list[str] = []
        orig_bind = core_bind._bind_relation_view

        def spy_bind(core: Any, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
            rebound.append(name)
            return orig_bind(core, con, rev, name, *args, **kwargs)

        monkeypatch.setattr(core_bind, "_bind_relation_view", spy_bind)

        # Data-only edit on `items` (same schema/keys, only `parts` changes): remove id=2, add id=3, keep id=1.
        b.add_table("items", [{"id": 1, "text": "one"}, {"id": 3, "text": "three"}], key="id", mode="replace")
        warm_res = (
            sorted(b.sql("SELECT id, out FROM tagged").fetchall()),
            sorted(b.sql("SELECT id, out FROM v_after").fetchall()),
        )
        warm_rebound = list(rebound)
        assert warm_res == _cold_read_tagged(root) == ([(1, "v:one")], [(1, "v:one")])
        assert {"items", "tagged"} <= set(warm_rebound)
        assert "v_items" not in warm_rebound and "v_after" not in warm_rebound
        assert b._warm_conn is not None and b._warm_conn.con is parked_con
        assert "tagged" in _mat_tables(parked_con)
        assert parked_con.execute('SELECT count(*) FROM _laceleaf."tagged$mat"').fetchone() == (1,)

        # Second data-only update (modifying id=1's text via upsert): `tagged$mat` drops again and matches cold read.
        rebound.clear()
        b._release_cached_handles(drop_warm_conn=True)
        b.add_table("items", [{"id": 1, "text": "one_v2"}], key="id")
        warm_res_2 = (
            sorted(b.sql("SELECT id, out FROM tagged").fetchall()),
            sorted(b.sql("SELECT id, out FROM v_after").fetchall()),
        )
        warm_rebound_2 = list(rebound)
        assert warm_res_2 == _cold_read_tagged(root) == ([], [])
        assert "tagged" in warm_rebound_2
        assert "v_items" not in warm_rebound_2 and "v_after" not in warm_rebound_2
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert b._warm_conn.con.execute('SELECT count(*) FROM _laceleaf."tagged$mat"').fetchone() == (0,)


def _spy_estimates(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    estimated: list[str] = []
    orig_est = relation._estimate_relation_bytes

    def spy_est(core: Any, rev: Any, name: str) -> int | None:
        estimated.append(name)
        return orig_est(core, rev, name)

    monkeypatch.setattr(relation, "_estimate_relation_bytes", spy_est)
    return estimated


def test_citation_registry_mat_retained_across_unrelated_writes_and_invalidated_on_new_citation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_laceleaf_citations$mat` survives check-in and unrelated writes, and is invalidated on new citation writes
    so warm reads immediately see newly saved citations (warm-vs-cold parity)."""
    root = tmp_path / "b_reg_mat"
    with laceleaf.open(root, create=True) as b:
        b.add_table("docs", [{"id": 1, "body": "alpha signal"}, {"id": 2, "body": "beta signal"}], key="id")
        u1, u2 = [r[0] for r in b.sql("SELECT unit_ref FROM docs ORDER BY id").fetchall()]
        c1 = b.cite(u1, "alpha", field="body")
        b.add_table("claims", [{"id": 1, "cite": c1}], key="id", types={"cite": laceleaf.Citation})

        assert b.read(c1.ref).quote == "alpha"
        assert b._warm_conn is not None and b._warm_conn.con is not None
        parked_con = b._warm_conn.con
        assert CITATION_REGISTRY_NAME in _mat_tables(parked_con)
        b.snapshot("with_c1")

        # 1. `_laceleaf_citations$mat` survives check-in into `_idle_binds` and an unrelated write.
        b._release_cached_handles(drop_warm_conn=True)
        parked = [e for e in b.core._idle_binds if e.con is parked_con]
        assert len(parked) == 1 and CITATION_REGISTRY_NAME in (parked[0].state.mat_names & parked[0].state.bound_names)
        assert CITATION_REGISTRY_NAME in _mat_tables(parked_con)

        estimated = _spy_estimates(monkeypatch)
        b.core.write_keyed("unrelated", [{"id": 1, "v": "ok"}], keys=["id"])
        assert b.read(c1.ref).quote == "alpha"
        assert b._warm_conn is not None and b._warm_conn.con is parked_con
        assert CITATION_REGISTRY_NAME not in estimated and CITATION_REGISTRY_NAME in _mat_tables(parked_con)

        # 2. Park again, write `c2`, then read `c2` immediately on the synced connection (zero stale `$mat` rows).
        estimated.clear()
        b._release_cached_handles(drop_warm_conn=True)
        c2 = b.core.cite(u2, "beta", field="body")
        b.core.write_keyed("claims", [{"id": 2, "cite": c2}], keys=["id"], mode="append")
        assert c2.ref not in b.core._unsaved_cites and b.read(c2.ref).quote == "beta"
        assert b._warm_conn is not None and b._warm_conn.con is parked_con
        assert CITATION_REGISTRY_NAME in estimated and CITATION_REGISTRY_NAME in _mat_tables(parked_con)

        # 3. Write `c3` WITHOUT releasing handles first and read immediately on same `b`; verify cold parity.
        c3 = b.cite(u2, "signal", field="body")
        b.add_table("claims", [{"id": 3, "cite": c3}], key="id", mode="append")
        assert c3.ref not in b.core._unsaved_cites and b.read(c3.ref).quote == "signal"
        with laceleaf.open(root) as cold:
            assert [cold.read(c.ref).quote for c in (c1, c2, c3)] == ["alpha", "beta", "signal"]

        # 4. Restoring `with_c1` drains idle binds and rejects `c2` (no stale `$mat` rows).
        b.restore("with_c1")
        assert b.read(c1.ref).quote == "alpha"
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.read(c2.ref)
        assert exc.value.code == "gone"


def test_mat_total_limit_respected_across_revisions_with_retained_mat_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retained `$mat` memory counts toward `_MAT_TOTAL_LIMIT` on later revisions, and dropping frees budget."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        payload = "x" * 1024
        b.add_table("t1", [{"id": i, "body": f"{payload}-{i}"} for i in range(60)], key="id").fetchall()
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert "t1" in _mat_tables(b._warm_conn.con)
        t1_mem = relation._in_memory_table_bytes(b._warm_conn.con)
        assert t1_mem > 0

        # Cap total memory right above `t1`'s actual footprint so `t2` cannot also be materialized.
        monkeypatch.setattr(relation, "_MAT_TOTAL_LIMIT", t1_mem + 1024)
        b._release_cached_handles(drop_warm_conn=True)
        b.core.write_keyed("t2", [{"id": i, "body": f"{payload}-{i}"} for i in range(60)], keys=["id"])
        assert b.sql("SELECT count(*) FROM t2").fetchone() == (60,)
        assert b._warm_conn is not None and b._warm_conn.con is not None
        mats = _mat_tables(b._warm_conn.con)
        assert "t1" in mats
        assert "t2" not in mats
        assert relation._in_memory_table_bytes(b._warm_conn.con) <= t1_mem + 1024

        # Dropping `t1` drops `_laceleaf."t1$mat"` and frees memory so `t2` can now materialize.
        b._release_cached_handles(drop_warm_conn=True)
        b.core.drop("t1")
        assert b.sql("SELECT count(*) FROM t2").fetchone() == (60,)
        assert b._warm_conn is not None and b._warm_conn.con is not None
        mats_after = _mat_tables(b._warm_conn.con)
        assert "t1" not in mats_after
        assert "t2" in mats_after


def _checkout_two_distinct_binds(
    b: laceleaf.Bucket, rev: Any
) -> tuple[
    tuple[duckdb.DuckDBPyConnection, Any],
    tuple[duckdb.DuckDBPyConnection, Any],
]:
    """Checkout two distinct full-catalog bound connections at `rev` before either is published."""
    con1, rel1 = core_pool.checkout_bound(b.core, rev)
    con2, rel2 = core_pool.checkout_bound(b.core, rev)
    assert rel1 is not None and rel2 is not None
    assert con1 is not con2
    return (con1, rel1), (con2, rel2)


def test_bucket_mat_budget_keeps_two_idle_binds_when_under_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two checked-in `$mat` binds whose combined footprint stays under `_BUCKET_MAT_TOTAL_LIMIT` both stay idle
    and pay no extra `duckdb_memory()` query on steady-state check-in."""
    with laceleaf.open(tmp_path / "b_under_cap", create=True) as b:
        payload = "x" * 1024
        b.add_table("docs", [{"id": i, "body": f"{payload}-{i}"} for i in range(60)], key="id")
        b._release_cached_handles(drop_warm_conn=True)

        with b.core.catalog.read() as rev:
            (con1, rel1), (con2, rel2) = _checkout_two_distinct_binds(b, rev)
            relation._materialize_warm_conn(b.core, rev, con1)
            relation._materialize_warm_conn(b.core, rev, con2)

        m1 = relation._in_memory_table_bytes(con1)
        m2 = relation._in_memory_table_bytes(con2)
        assert m1 > 0 and m2 > 0
        monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", m1 + m2 + 1024)

        checkin_mem_queries: list[Any] = []
        orig_mem_bytes = core_pool._in_memory_table_bytes

        def spy_mem_bytes(con: duckdb.DuckDBPyConnection) -> int:
            checkin_mem_queries.append(con)
            return orig_mem_bytes(con)

        monkeypatch.setattr(core_pool, "_in_memory_table_bytes", spy_mem_bytes)

        rel1(con1)
        rel2(con2)

        assert checkin_mem_queries == []
        assert len(b.core._idle_binds) == 2
        idle_cons = [e.con for e in b.core._idle_binds]
        assert idle_cons == [con1, con2]
        assert [e.mat_bytes for e in b.core._idle_binds] == [m1, m2]
        assert con1.execute("SELECT count(*) FROM docs").fetchone() == (60,)
        assert con2.execute("SELECT count(*) FROM docs").fetchone() == (60,)


def test_bucket_mat_budget_evicts_oldest_idle_bind_on_checkin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When two checked-in binds exceed `_BUCKET_MAT_TOTAL_LIMIT`, the oldest idle `$mat` bind is evicted and closed,
    and an active warm bind can also cause a newly checking-in excess bind to be closed instead of exceeding budget."""
    with laceleaf.open(tmp_path / "b_evict_checkin", create=True) as b:
        payload = "x" * 1024
        b.add_table("docs", [{"id": i, "body": f"{payload}-{i}"} for i in range(60)], key="id")
        b._release_cached_handles(drop_warm_conn=True)

        with b.core.catalog.read() as rev:
            (con1, rel1), (con2, rel2) = _checkout_two_distinct_binds(b, rev)
            relation._materialize_warm_conn(b.core, rev, con1)
            relation._materialize_warm_conn(b.core, rev, con2)

        m1 = relation._in_memory_table_bytes(con1)
        m2 = relation._in_memory_table_bytes(con2)
        assert m1 > 0 and m2 > 0

        # Park con1 under the default generous limit, then cap the bucket so con1 + con2 exceeds the limit.
        rel1(con1)
        assert len(b.core._idle_binds) == 1 and b.core._idle_binds[0].con is con1

        limit = max(m1, m2) + (min(m1, m2) // 2)
        assert max(m1, m2) <= limit < m1 + m2
        monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", limit)

        # Checking in con2 puts [con1, con2] over limit: oldest idle bind (con1) is evicted and closed.
        rel2(con2)
        assert len(b.core._idle_binds) == 1
        assert b.core._idle_binds[0].con is con2
        assert b.core._idle_binds[0].mat_bytes == m2
        assert b.core._idle_binds[0].mat_bytes <= limit
        with pytest.raises(duckdb.ConnectionException):
            con1.execute("SELECT 1").fetchall()
        assert con2.execute("SELECT count(*) FROM docs").fetchone() == (60,)

        # Edge case: when an active checked-out warm bind already uses ~limit and another `$mat` bind checks in,
        # the checking-in bind itself is evicted so active + idle never exceeds `_BUCKET_MAT_TOTAL_LIMIT`.
        monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", 64 * 1024 * 1024)
        with b.core.catalog.read() as rev:
            (active_con, active_rel), (extra_con, extra_rel) = _checkout_two_distinct_binds(b, rev)
            relation._materialize_warm_conn(b.core, rev, active_con)
            relation._materialize_warm_conn(b.core, rev, extra_con)

        monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", limit)
        extra_rel(extra_con)
        assert b.core._idle_binds == []
        with pytest.raises(duckdb.ConnectionException):
            extra_con.execute("SELECT 1").fetchall()
        assert active_con.execute("SELECT count(*) FROM docs").fetchone() == (60,)
        active_rel(active_con)
        assert len(b.core._idle_binds) == 1
        assert b.core._idle_binds[0].con is active_con


def test_bucket_mat_budget_evicts_idle_binds_immediately_on_warm_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publishing a warm bind whose `$mat` bytes push active + idle over `_BUCKET_MAT_TOTAL_LIMIT` immediately evicts
    and closes excess idle `$mat` binds while keeping the active checked-out connection readable."""
    with laceleaf.open(tmp_path / "b_evict_publish", create=True) as b:
        payload = "x" * 1024
        b.add_table("docs", [{"id": i, "body": f"{payload}-{i}"} for i in range(60)], key="id")
        b._release_cached_handles(drop_warm_conn=True)

        with b.core.catalog.read() as rev:
            (idle_con, idle_rel), (warm_con, warm_rel) = _checkout_two_distinct_binds(b, rev)
            relation._materialize_warm_conn(b.core, rev, idle_con)
            m_idle = relation._in_memory_table_bytes(idle_con)
            assert m_idle > 0
            idle_rel(idle_con)
            assert len(b.core._idle_binds) == 1 and b.core._idle_binds[0].con is idle_con

            limit = m_idle + (m_idle // 2)
            monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", limit)

            # Publishing warm_con pushes active + idle over `limit` and evicts idle_con right away.
            relation._materialize_warm_conn(b.core, rev, warm_con)

        assert b.core._idle_binds == []
        with pytest.raises(duckdb.ConnectionException):
            idle_con.execute("SELECT 1").fetchall()
        assert warm_con.execute("SELECT count(*) FROM docs").fetchone() == (60,)
        reg = b.core.__dict__["_bind_registry"]
        active_bytes = sum(e.mat_bytes for e in reg.checked_out.values())
        assert 0 < active_bytes <= limit

        warm_rel(warm_con)
        assert len(b.core._idle_binds) == 1 and b.core._idle_binds[0].con is warm_con


def test_invalidated_mat_resets_mat_bytes_to_zero_without_spurious_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `$mat` is invalidated and dropped via sync or scratch cleanup, `mat_bytes` resets to `0` on check-in
    and does not spuriously evict another idle `$mat` bind."""
    with laceleaf.open(tmp_path / "b_reset_bytes", create=True) as b:
        payload = "x" * 1024
        b.add_table("docs", [{"id": i, "body": f"{payload}-{i}"} for i in range(60)], key="id")
        b._release_cached_handles(drop_warm_conn=True)

        # Create two materialized idle binds (`con_keep` and `con_sync`).
        with b.core.catalog.read() as rev1:
            (con_keep, rel_keep), (con_sync, rel_sync) = _checkout_two_distinct_binds(b, rev1)
            relation._materialize_warm_conn(b.core, rev1, con_keep)
            relation._materialize_warm_conn(b.core, rev1, con_sync)
        m_keep = relation._in_memory_table_bytes(con_keep)
        assert m_keep > 0
        rel_keep(con_keep)
        rel_sync(con_sync)
        assert [e.con for e in b.core._idle_binds] == [con_keep, con_sync]

        # Drop `docs`, then check out the newest idle bind (`con_sync`) so `sync_connection` drops `docs$mat`.
        b.core.drop("docs")
        with b.core.catalog.read() as rev2:
            synced_con, synced_rel = core_pool.checkout_bound(b.core, rev2)
        assert synced_rel is not None and synced_con is con_sync
        assert _mat_tables(synced_con) == set()
        assert len(b.core._idle_binds) == 1 and b.core._idle_binds[0].con is con_keep

        # Tight budget that fits `con_keep` alone: checking in `synced_con` must reset its `mat_bytes` to 0
        # and leave `con_keep` intact.
        monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", m_keep + 1024)
        synced_rel(synced_con)

        assert len(b.core._idle_binds) == 2
        by_con = {e.con: e for e in b.core._idle_binds}
        assert by_con[con_keep].mat_bytes == m_keep
        assert by_con[con_sync].mat_bytes == 0
        assert con_keep.execute("SELECT count(*) FROM docs").fetchone() == (60,)

        # Also cover `_cleanup_scratch` dropping a `$mat` table after unbinding (and backward-compat publish without `mat_bytes`).
        monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", 64 * 1024 * 1024)
        b.core.write_keyed("fresh", [{"id": i, "body": f"{payload}-{i}"} for i in range(60)], keys=["id"])
        with b.core.catalog.read() as rev3:
            scratch_con, scratch_rel = core_pool.checkout_bound(b.core, rev3)
            assert scratch_rel is not None
            relation._materialize_warm_conn(b.core, rev3, scratch_con)
            # Backward-compatible 3-arg `publish_warm_bind` call still succeeds.
            core_pool.publish_warm_bind(b.core, scratch_con, {"fresh"})
        entry = b.core.__dict__["_checked_out_binds"][id(scratch_con)]
        assert entry.mat_bytes > 0
        # Simulate an unbound `$mat` table so `_cleanup_scratch` drops it on check-in under the tight cap.
        entry.state.bound_names.discard("fresh")
        monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", m_keep + 1024)
        scratch_rel(scratch_con)

        assert any(e.con is scratch_con and e.mat_bytes == 0 for e in b.core._idle_binds)
        assert any(e.con is con_keep and e.mat_bytes == m_keep for e in b.core._idle_binds)
        assert con_keep.execute("SELECT count(*) FROM docs").fetchone() == (60,)


def test_bucket_mat_budget_accounts_for_held_relations_across_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Holding two public Relations across an ordinary write does not materialize a second copy over the bucket cap;
    both readers stay usable (the second via its ordinary bound view) and budget recovers after releasing the first."""
    with laceleaf.open(tmp_path / "b_held_two_rels", create=True) as b:
        b.add_table("items", [{"id": i, "value": f"word{i}"} for i in range(1000)], key="id")
        first = b["items"]
        rows_first = first.fetchall()
        assert len(rows_first) == 1000

        reg = b.core.__dict__["_bind_registry"]
        assert len(reg.checked_out) == 1
        first_entry = next(iter(reg.checked_out.values()))
        first_bytes = first_entry.mat_bytes
        assert first_bytes > 0
        assert "items" in first_entry.state.mat_names

        limit = first_bytes + 1024
        monkeypatch.setattr(relation, "_MAT_TOTAL_LIMIT", limit)
        monkeypatch.setattr(core_pool, "_BUCKET_MAT_TOTAL_LIMIT", limit)

        # Advance the revision with an unrelated write while `first` remains pinned, then open `second`.
        b.add_table("other", [{"id": 1}], key="id")
        second = b["items"]
        rows_second = second.fetchall()

        assert rows_second == rows_first
        assert first.fetchall() == rows_first
        assert len(reg.checked_out) == 2
        second_entries = [e for e in reg.checked_out.values() if e is not first_entry]
        assert len(second_entries) == 1
        second_entry = second_entries[0]
        assert "items" not in second_entry.state.mat_names
        assert "items" not in _mat_tables(second_entry.con)
        assert second_entry.mat_bytes == 0

        total_bytes = sum(e.mat_bytes for e in reg.checked_out.values()) + sum(
            e.mat_bytes for e in b.core._idle_binds
        )
        assert total_bytes == first_bytes <= limit

        # Dropping `first` (and releasing cached handles) frees active budget so a later Relation can materialize
        # while evicting the stale idle copy to stay within `limit`.
        del first
        del second
        gc.collect()
        b._release_cached_handles(drop_warm_conn=True)

        third = b["items"]
        assert third.fetchall() == rows_first
        assert len(reg.checked_out) == 1
        third_entry = next(iter(reg.checked_out.values()))
        assert "items" in third_entry.state.mat_names
        assert third_entry.mat_bytes > 0
        total_after = sum(e.mat_bytes for e in reg.checked_out.values()) + sum(
            e.mat_bytes for e in b.core._idle_binds
        )
        assert total_after <= limit


def test_estimate_relation_bytes_caches_per_part_and_detects_missing_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated estimates read each Parquet footer once, and unlinking a cached part returns None."""
    calls = 0
    orig_file = pq.ParquetFile

    def counted_file(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_file(*args, **kwargs)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.core.write_keyed("items", [{"id": i, "text": f"row {i}"} for i in range(5)], keys=["id"])
        b.core.write_keyed("items", [{"id": i, "text": f"row {i}"} for i in range(5, 10)], keys=["id"], mode="append")

        monkeypatch.setattr(pq, "ParquetFile", counted_file)
        with b.core.catalog.read() as rev:
            parts = rev.relations["items"].parts
            assert len(parts) == 2

            size1 = relation._estimate_relation_bytes(b.core, rev, "items")
            size2 = relation._estimate_relation_bytes(b.core, rev, "items")
            assert size1 is not None and size1 > 0
            assert size2 == size1
            assert calls == len(parts)

            # Removing a previously cached part on disk must return None (never a stale cached size).
            (b.core.data_dir / parts[0]).unlink()
            assert relation._estimate_relation_bytes(b.core, rev, "items") is None
            assert calls == len(parts)


def test_estimate_relation_bytes_detects_overwritten_and_replaced_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both in-place overwrites and atomic inode replacements invalidate the cached size and re-read metadata."""
    calls = 0
    orig_file = pq.ParquetFile

    def counted_file(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_file(*args, **kwargs)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.core.write_keyed("items", [{"id": 1, "text": "short"}], keys=["id"])

        monkeypatch.setattr(pq, "ParquetFile", counted_file)
        with b.core.catalog.read() as rev:
            part_path = b.core.data_dir / rev.relations["items"].parts[0]
            size1 = relation._estimate_relation_bytes(b.core, rev, "items")
            assert size1 is not None and size1 > 0
            assert calls == 1

            # 1. In-place overwrite with larger content changes size/mtime and triggers a fresh footer read.
            big_tbl = pa.table({"id": list(range(100)), "text": [f"longer payload {i}" * 4 for i in range(100)]})
            pq.write_table(big_tbl, part_path)
            size2 = relation._estimate_relation_bytes(b.core, rev, "items")
            assert size2 is not None and size2 > size1
            assert calls == 2

            # Subsequent lookup on the overwritten part hits cache.
            assert relation._estimate_relation_bytes(b.core, rev, "items") == size2
            assert calls == 2

            # 2. Atomic replacement (new inode) even with identical mtime triggers a fresh footer read.
            orig_stat = os.stat(part_path)
            staged = part_path.with_suffix(".parquet.tmp")
            small_tbl = pa.table({"id": [1], "text": ["tiny"]})
            pq.write_table(small_tbl, staged)
            os.utime(staged, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
            os.replace(staged, part_path)
            size3 = relation._estimate_relation_bytes(b.core, rev, "items")
            assert size3 is not None and size3 < size2
            assert calls == 3


def test_estimate_relation_bytes_corrupt_or_transient_failure_does_not_poison_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupt files and transient ParquetFile errors return None without caching a bad entry."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.core.write_keyed("items", [{"id": 1, "text": "alpha"}], keys=["id"])
        with b.core.catalog.read() as rev:
            part_path = b.core.data_dir / rev.relations["items"].parts[0]
            good_bytes = part_path.read_bytes()

            # Transient error on the first read must not poison the cache for the same stat key.
            calls = 0
            orig_file = pq.ParquetFile

            def fail_once(*args: Any, **kwargs: Any) -> Any:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise OSError("transient read failure")
                return orig_file(*args, **kwargs)

            monkeypatch.setattr(pq, "ParquetFile", fail_once)
            assert relation._estimate_relation_bytes(b.core, rev, "items") is None
            recovered = relation._estimate_relation_bytes(b.core, rev, "items")
            assert recovered is not None and recovered > 0
            assert calls == 2
            assert relation._estimate_relation_bytes(b.core, rev, "items") == recovered
            assert calls == 2

            # Corrupt bytes on disk return None, and restoring valid Parquet bytes recovers cleanly.
            monkeypatch.setattr(pq, "ParquetFile", orig_file)
            part_path.write_bytes(b"not a parquet file")
            assert relation._estimate_relation_bytes(b.core, rev, "items") is None

            # Equal-length in-place overwrite that restores exact mtime must still invalidate via st_ctime_ns.
            orig_st = part_path.stat()
            assert len(good_bytes) >= 4
            corrupt_same_len = good_bytes[:-4] + b"oops"
            with part_path.open("r+b") as fh:
                fh.seek(0)
                fh.write(corrupt_same_len)
                fh.flush()
            os.utime(part_path, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            assert relation._estimate_relation_bytes(b.core, rev, "items") is None

            part_path.write_bytes(good_bytes)
            assert relation._estimate_relation_bytes(b.core, rev, "items") == recovered


def test_part_bytes_cache_is_bounded_lru(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The part-size cache enforces its max-entry cap via LRU eviction."""
    small_cache: OrderedDict[tuple[str, int, int, int, int, int], int] = OrderedDict()
    monkeypatch.setattr(relation, "_PART_BYTES_CACHE", small_cache)
    monkeypatch.setattr(relation, "_PART_BYTES_CACHE_MAX", 2)

    paths: list[Path] = []
    for i in range(3):
        p = tmp_path / f"part_{i}.parquet"
        pq.write_table(pa.table({"x": [i, i + 1]}), p)
        paths.append(p)

    calls = 0
    orig_file = pq.ParquetFile

    def counted_file(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_file(*args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", counted_file)

    s0 = relation._part_uncompressed_bytes(paths[0])
    s1 = relation._part_uncompressed_bytes(paths[1])
    assert s0 is not None and s1 is not None
    assert len(small_cache) == 2
    assert calls == 2

    # Touch part 0 so part 1 becomes LRU, then insert part 2 -> part 1 should be evicted.
    assert relation._part_uncompressed_bytes(paths[0]) == s0
    assert calls == 2
    s2 = relation._part_uncompressed_bytes(paths[2])
    assert s2 is not None
    assert len(small_cache) == 2
    assert calls == 3

    # Part 0 is still cached; part 1 was evicted and requires a re-read.
    assert relation._part_uncompressed_bytes(paths[0]) == s0
    assert calls == 3
    assert relation._part_uncompressed_bytes(paths[1]) == s1
    assert calls == 4
    assert len(small_cache) == 2
