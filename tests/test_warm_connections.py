"""A released connection is kept and reused: who may borrow it, when it is handed back, and when it must be closed."""
from __future__ import annotations

import gc
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import duckdb
import pr3_fakes as fakes
import pytest

import laceleaf
from laceleaf import LaceleafError, relation
from laceleaf import bucket as bucket_mod
from laceleaf.core import bind as core_bind
from laceleaf.core import pool as core_pool
from laceleaf.core.engine import Core
from laceleaf.pipeline import plan as planning
from laceleaf.pipeline import run as runs
from laceleaf.storage.handles import _BoundConn, _meta


def _mat_tables(con: Any) -> set[str]:
    rows = con.execute(
        "SELECT table_name FROM duckdb_tables() "
        "WHERE NOT internal AND NOT temporary AND database_name = current_database() "
        "AND schema_name = '_laceleaf' AND ends_with(table_name, '$mat')"
    ).fetchall()
    return {str(name)[: -len("$mat")] for (name,) in rows}


def _scratch_tables(con: Any) -> set[str]:
    rows = con.execute(
        "SELECT table_name FROM duckdb_tables() "
        "WHERE NOT internal AND NOT temporary AND database_name = current_database() "
        "AND schema_name = '_laceleaf' AND NOT ends_with(table_name, '$mat')"
    ).fetchall()
    return {str(name) for (name,) in rows}


def _wrap_bound_release(bound: _BoundConn) -> list[Any]:
    release_calls: list[Any] = []
    orig_release = bound._state[3]
    assert orig_release is not None

    def counting_release(con: Any) -> None:
        release_calls.append(con)
        orig_release(con)

    bound._state[3] = counting_release
    return release_calls


def test_refreshes_after_writes_reuse_the_idle_connection_and_see_each_write(tmp_path, monkeypatch):
    cold = []
    real_bind = core_bind.bind_connection

    def counting_bind(self, rev, **kw):
        if kw.get("targets") is None and kw.get("project") is None:
            cold.append(rev.revision)
        return real_bind(self, rev, **kw)

    ran = []
    real_run = runs.run

    def spy(bucket, fn, options):
        summary = real_run(bucket, fn, options)
        ran.append((options.into, summary.processed))
        return summary

    monkeypatch.setattr(core_bind, "bind_connection", counting_bind)
    monkeypatch.setattr(runs, "run", spy)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "text": "t1"}], key="id")
        b.define("short", fakes.summarize(model="m"), over="docs")
        b.define("longer", fakes.summarize(model="n", field="summary"), over="SELECT * FROM short")
        b.refresh()
        assert [n for _, n in ran] == [1, 1]
        warm_up = len(cold)
        for i in range(2, 5):
            ran.clear()
            b.add_table("docs", [{"id": j, "text": f"t{j}"} for j in range(1, i + 1)], key="id")
            b.refresh()
            assert [n for _, n in ran] == [1, 1]   # only the new doc runs, in each stage
            assert sorted(b["longer"].project("summary").fetchall()) == [(f"t{j}",) for j in range(1, i + 1)]
        assert len(cold) == warm_up   # every later pin synced an idle connection


def test_cross_handle_unrelated_edit_reuses_warm_conn_without_cold_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unrelated edit from a second handle returns unused `old_warm` before `checkout_bound()`,
    so the same DuckDB connection is reused with no cold bind, and unchanged tables keep their in-memory copy."""
    root = tmp_path / "bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table("alpha", [{"id": i, "v": f"a{i}"} for i in range(5)], key="id")
        b.add_table("beta", [{"id": i, "v": f"b{i}"} for i in range(6)], key="id")

    with laceleaf.open(root) as b_read, laceleaf.open(root) as b_write:
        assert len(b_read["beta"]) == 6
        assert b_read._warm_conn is not None and b_read._warm_conn.con is not None
        warm_con = b_read._warm_conn.con
        mats_before = _mat_tables(warm_con)
        assert {"alpha", "beta"} <= mats_before

        cold_binds: list[int] = []
        orig_bind_fn = core_bind.bind_connection

        def spy_bind_fn(core: Core, rev: Any, *args: Any, **kwargs: Any) -> Any:
            if core is b_read.core:
                cold_binds.append(rev.revision)
            return orig_bind_fn(core, rev, *args, **kwargs)

        rebound: list[str] = []
        orig_view = core_bind._bind_relation_view

        def spy_view(core: Core, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
            if core is b_read.core:
                rebound.append(name)
            return orig_view(core, con, rev, name, *args, **kwargs)

        estimated: list[str] = []
        orig_est = relation._estimate_relation_bytes

        def spy_est(core: Core, rev: Any, name: str) -> int | None:
            if core is b_read.core:
                estimated.append(name)
            return orig_est(core, rev, name)

        monkeypatch.setattr(core_bind, "bind_connection", spy_bind_fn)
        monkeypatch.setattr(core_bind, "_bind_relation_view", spy_view)
        monkeypatch.setattr(relation, "_estimate_relation_bytes", spy_est)

        b_write.add_table("notes", [{"id": 1, "note": "v1"}], key="id")

        assert len(b_read["beta"]) == 6
        assert cold_binds == []
        assert b_read._warm_conn is not None and b_read._warm_conn.con is warm_con
        assert mats_before <= _mat_tables(warm_con)
        assert "notes" in _mat_tables(warm_con)
        assert not ({"alpha", "beta"} & set(estimated))
        assert "notes" in estimated
        assert rebound == ["notes"]
        assert b_read["notes"].project("id, note").fetchall() == [(1, "v1")]


def test_scoped_first_query_expands_cleanly_for_different_view_and_sibling_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second query on the same revision/handle reading another view or sibling project sees newly required views."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "one"}, {"id": 2, "v": "two"}], key="id")
        b.save_view("v_a", "SELECT id, v FROM items WHERE id = 1")
        b.save_view("v_b", "SELECT id, v FROM items WHERE id = 2")
        b.project("alice")
        b.project("bob")
        b.core.save_view("alice.only_alice", "SELECT id, v FROM items WHERE id = 1")
        b.core.save_view("bob.only_bob", "SELECT id, v FROM items WHERE id = 2")

        # Start from a cold warm slot so the first bind is strictly narrow (`targets=["v_a"]`).
        b.core.close()
        b.core._closed = False

        cold_binds = 0
        orig_bind = core_bind.bind_connection

        def _count_bind(*args: Any, **kwargs: Any) -> Any:
            nonlocal cold_binds
            cold_binds += 1
            return orig_bind(*args, **kwargs)

        monkeypatch.setattr(core_bind, "bind_connection", _count_bind)

        with b.core._read_rev() as rev:
            # Query 1: narrow closure binds only v_a + items.
            with b.core._read_cursor(rev, targets=["v_a"]) as con1:
                assert con1.execute("SELECT id, v FROM v_a").fetchall() == [(1, "one")]
            assert len(b.core._idle_binds) == 1
            warm = b.core._idle_binds[-1]
            assert "v_a" in warm.state.bound_names and "v_b" not in warm.state.bound_names
            assert "alice.only_alice" not in warm.state.bound_names
            assert "bob.only_bob" not in warm.state.bound_names
            assert cold_binds == 1

            # Query 2 (same rev): requesting v_b expands the idle warm connection in-place (zero cold binds).
            with b.core._read_cursor(rev, targets=["v_b"]) as con2:
                assert con2.execute("SELECT id, v FROM v_b").fetchall() == [(2, "two")]
                assert con2.execute("SELECT id, v FROM v_a").fetchall() == [(1, "one")]
            assert b.core._idle_binds[-1] is warm
            assert {"v_a", "v_b"} <= warm.state.bound_names
            assert cold_binds == 1

            # Query 3 (same rev): sibling project alice, then bob, both bind cleanly on demand.
            with b.core._read_cursor(rev, project="alice", targets=["alice.only_alice"]) as con3:
                assert con3.execute("SELECT id, v FROM only_alice").fetchall() == [(1, "one")]
            with b.core._read_cursor(rev, project="bob", targets=["bob.only_bob"]) as con4:
                assert con4.execute("SELECT id, v FROM only_bob").fetchall() == [(2, "two")]
            assert {"alice.only_alice", "bob.only_bob"} <= warm.state.bound_names
            assert cold_binds == 1

            # Query 4 (same rev): while con5 holds active warm connection on narrow set, another query for
            # an unbound view (`main.citations` via `targets=None`) gets its views via standalone fallback.
            reg = core_pool._bind_registry(b.core)
            with b.core._read_cursor(rev, targets=["v_a"]) as con5:
                assert reg.checked_out.get(id(warm.con)) is warm
                with b.core._read_cursor(rev, targets=None) as con6:
                    assert con6.execute("SELECT count(*) FROM citations").fetchone() == (0,)
                    assert con6.execute("SELECT id FROM v_b").fetchall() == [(2,)]
                assert con5.execute("SELECT id FROM v_a").fetchall() == [(1,)]
            assert cold_binds == 2


def test_a_file_collection_keeps_its_rows_across_reused_connections(tmp_path):
    """A collection is a view with no parts; its copy must be rebound from its own SQL."""
    folder = tmp_path / "docs_dir"
    folder.mkdir()
    (folder / "a.txt").write_text("alpha\n", encoding="utf-8")
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("docs", folder)
        assert len(b["docs"].fetchall()) == 1
        b.add_table("x", [{"id": 1}], key="id")
        b.add_table("y", [{"id": 1}], key="id")
        assert len(b["docs"].fetchall()) == 1


def test_an_attached_table_named_like_a_local_view_reads_right_after_a_release(tmp_path, monkeypatch):
    """Cleaning a released connection leaves attached databases alone (it used to try `DROP TABLE
    main.docs` for the attached `_ed_*.main.docs`, fail on the local view, and close the connection)."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    url = (tmp_path / "remote").as_uri()
    with laceleaf.open(tmp_path / "src", create=True) as src:
        src.add_table("docs", [{"id": 1}], key="id")
        src.publish(url)
    with laceleaf.open(tmp_path / "consumer", create=True) as b:
        b.add_table("docs", [{"id": 2}], key="id")
        b.attach("ext", url)
        assert b.sql("SELECT id FROM ext.docs").fetchall() == [(1,)]
        b.add_table("z", [{"id": 1}], key="id")   # retires the warm connection
        assert b.sql("SELECT id FROM docs").fetchall() == [(2,)]
        assert b.sql("SELECT id FROM ext.docs").fetchall() == [(1,)]


def test_held_reader_preserves_original_revision_across_concurrent_write_and_new_reader(
    tmp_path: Path,
) -> None:
    """A held reader keeps its exact original revision while a writer commits and another reader sees the new rev."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "v1"}, {"id": 2, "v": "v1"}], key="id")
        b.save_view("summary", "SELECT count(*) AS n, min(v) AS mv FROM items")

        # Hold both a Bucket Relation handle and a direct `_read_cursor` at rev1.
        held_rel = b.sql("SELECT id, v FROM items ORDER BY id")
        reg = core_pool._bind_registry(b.core)
        with b.core._read_rev() as rev1, b.core._read_cursor(rev1, targets=["summary"]) as held_cur:
            warm_rev1 = reg.shared_warm
            assert warm_rev1 is not None and warm_rev1.borrowers == 1
            assert held_cur.execute("SELECT n, mv FROM summary").fetchall() == [(2, "v1")]

            # Writer commits rev2 (row update + insert) while readers hold rev1.
            b.add_table("items", [{"id": 1, "v": "v2"}, {"id": 3, "v": "v2"}], key="id", mode="append")

            # New reader on rev2 sees updated rows without mutating rev1's warm connection.
            with b.core._read_rev() as rev2, b.core._read_cursor(rev2, targets=["summary"]) as cur2:
                assert reg.checked_out.get(id(warm_rev1.con)) is warm_rev1 and warm_rev1.borrowers == 1
                assert cur2.execute("SELECT n, mv FROM summary").fetchall() == [(3, "v1")]
                assert cur2.execute("SELECT id, v FROM items ORDER BY id").fetchall() == [
                    (1, "v2"),
                    (2, "v1"),
                    (3, "v2"),
                ]

            # Held readers still see exact rev1 data.
            assert held_cur.execute("SELECT n, mv FROM summary").fetchall() == [(2, "v1")]
            assert held_rel.fetchall() == [(1, "v1"), (2, "v1")]

        # Once held cursor exits, next read incrementally syncs the idle warm connection to rev2.
        assert b.sql("SELECT count(*) FROM items").fetchone() == (3,)
        assert b.sql("SELECT id, v FROM items ORDER BY id").fetchall() == [
            (1, "v2"),
            (2, "v1"),
            (3, "v2"),
        ]


def test_displaced_warm_conn_with_held_relation_releases_deterministically_without_gc(
    tmp_path: Path,
) -> None:
    """When a held `Relation` spans a cross-handle revision bump, the displaced `_BoundConn` stays checked out
    until the held handle closes, then immediately returns to `_idle_binds` exactly once without needing `gc.collect()`."""
    root = tmp_path / "bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 1, "v": "old_1"}, {"id": 2, "v": "old_2"}], key="id")

    with laceleaf.open(root) as b_read, laceleaf.open(root) as b_write:
        rel = b_read["items"]
        assert sorted(rel.project("id, v").fetchall()) == [(1, "old_1"), (2, "old_2")]
        old_bound = b_read._warm_conn
        assert old_bound is not None and old_bound.con is not None
        old_con = old_bound.con
        reg = b_read.core.__dict__["_bind_registry"]
        assert old_bound.refcount == 1 and old_bound.displaced is False
        assert id(old_con) in reg.checked_out
        checkin_calls = _wrap_bound_release(old_bound)

        b_write.add_table(
            "items",
            [{"id": 1, "v": "new_1"}, {"id": 2, "v": "new_2"}, {"id": 3, "v": "new_3"}],
            key="id",
            mode="replace",
        )

        assert sorted(b_read["items"].project("id, v").fetchall()) == [
            (1, "new_1"),
            (2, "new_2"),
            (3, "new_3"),
        ]
        assert b_read._warm_conn is not None and b_read._warm_conn is not old_bound
        assert old_bound.displaced is True and old_bound.refcount == 1
        assert id(old_con) in reg.checked_out and checkin_calls == []
        assert all(e.con is not old_con for e in b_read.core._idle_binds)
        assert sorted(rel.project("id, v").fetchall()) == [(1, "old_1"), (2, "old_2")]

        # Deterministically release `rel`'s handle WITHOUT calling `gc.collect()`.
        rev_handle = _meta(rel).rev_handle
        assert rev_handle is not None
        rev_handle.close()

        assert old_bound.refcount == 0 and old_bound.con is None
        assert checkin_calls == [old_con] and id(old_con) not in reg.checked_out
        assert sum(1 for e in b_read.core._idle_binds if e.con is old_con) == 1

        # Subsequent closes and GC must NOT double-checkin or corrupt `_idle_binds`.
        rev_handle.close()
        old_bound.close()
        del rel
        gc.collect()
        assert checkin_calls == [old_con]
        assert sum(1 for e in b_read.core._idle_binds if e.con is old_con) == 1

        # Returned connection is immediately reusable on the next revision sync.
        b_write.add_table("extra", [{"id": 1}], key="id")
        with b_read.core._read_rev() as rev:
            reused_con, reused_rel = core_pool.checkout_bound(b_read.core, rev)
        assert reused_con is old_con and reused_rel is not None
        reused_rel(reused_con)


def test_same_handle_drop_warm_conn_with_held_relation_releases_immediately_on_close(
    tmp_path: Path,
) -> None:
    """Same-handle write calling `_release_cached_handles(drop_warm_conn=True)` while a `Relation` is held
    keeps the old relation readable and immediately returns its displaced connection to `_idle_binds` once on close."""
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}], key="id")
        rel = b["items"]
        assert sorted(rel.project("id, v").fetchall()) == [(1, "a"), (2, "b")]
        old_bound = b._warm_conn
        assert old_bound is not None and old_bound.con is not None
        old_con = old_bound.con
        reg = b.core.__dict__["_bind_registry"]
        release_calls = _wrap_bound_release(old_bound)

        # `delete_rows` writes and calls `_release_cached_handles(drop_warm_conn=True)`.
        b.delete_rows("items", [2])
        assert b._warm_conn is None
        assert old_bound.displaced is True and old_bound.refcount == 1
        assert id(old_con) in reg.checked_out and release_calls == []
        assert all(e.con is not old_con for e in b.core._idle_binds)

        # Held `rel` still reads old rows, while new read on `b` sees updated rows on a new warm connection.
        assert sorted(rel.project("id, v").fetchall()) == [(1, "a"), (2, "b")]
        assert b["items"].project("id, v").fetchall() == [(1, "a")]
        assert b._warm_conn is not None and b._warm_conn.con is not old_con

        # Deterministically close `rel`'s handle without `gc.collect()`.
        rev_handle = _meta(rel).rev_handle
        assert rev_handle is not None
        rev_handle.close()

        assert old_bound.refcount == 0 and old_bound.con is None
        assert release_calls == [old_con] and id(old_con) not in reg.checked_out
        assert sum(1 for e in b.core._idle_binds if e.con is old_con) == 1


def test_exception_safety_when_checkout_or_materialize_raises_after_old_warm_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If `checkout_bound` or `_materialize_warm_conn` raises after unused `old_warm` was returned,
    the bucket stays usable and `_idle_binds` / `_bind_registry` stay healthy."""
    root = tmp_path / "bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 1, "v": "v1"}], key="id")

    with laceleaf.open(root) as b_read, laceleaf.open(root) as b_write:
        assert b_read["items"].project("id, v").fetchall() == [(1, "v1")]
        assert b_read._warm_conn is not None and b_read._warm_conn.con is not None
        old_con = b_read._warm_conn.con
        reg = b_read.core.__dict__["_bind_registry"]

        # Subcase 1: `checkout_bound` fails after `old_warm` was returned to `_idle_binds`.
        b_write.add_table("items", [{"id": 2, "v": "v2"}], key="id")
        orig_checkout = core_pool.checkout_bound

        def boom_checkout(core: Core, rev: Any) -> Any:
            if core is b_read.core:
                raise RuntimeError("injected checkout failure")
            return orig_checkout(core, rev)

        monkeypatch.setattr(bucket_mod, "checkout_bound", boom_checkout)
        with pytest.raises(RuntimeError, match="injected checkout failure"):
            b_read._acquire_handle()

        assert b_read._warm_conn is None
        assert len(reg.checked_out) == 0
        assert sum(1 for e in b_read.core._idle_binds if e.con is old_con) == 1

        # Recovery: unpatch `checkout_bound`; `b_read` reuses `old_con` from `_idle_binds` and reads new data.
        monkeypatch.setattr(bucket_mod, "checkout_bound", orig_checkout)
        assert sorted(b_read["items"].project("id, v").fetchall()) == [(1, "v1"), (2, "v2")]
        assert b_read._warm_conn is not None and b_read._warm_conn.con is old_con

        # Subcase 2: `_materialize_warm_conn` raises after `checkout_bound` succeeded.
        b_write.add_table("items", [{"id": 3, "v": "v3"}], key="id")
        orig_mat = relation._materialize_warm_conn

        def boom_mat(core: Core, rev: Any, con: Any) -> None:
            if core is b_read.core:
                raise RuntimeError("injected materialize failure")
            orig_mat(core, rev, con)

        monkeypatch.setattr(bucket_mod, "_materialize_warm_conn", boom_mat)
        with pytest.raises(RuntimeError, match="injected materialize failure"):
            b_read._acquire_handle()

        assert b_read._warm_conn is None
        assert len(reg.checked_out) == 0
        assert reg.shared_warm is None
        assert all(not e.closed and not e.poisoned for e in b_read.core._idle_binds)

        # Recovery: unpatch `_materialize_warm_conn`; `b_read` recovers cleanly.
        monkeypatch.setattr(bucket_mod, "_materialize_warm_conn", orig_mat)
        assert sorted(b_read["items"].project("id, v").fetchall()) == [(1, "v1"), (2, "v2"), (3, "v3")]
        assert b_read._warm_conn is not None and b_read._warm_conn.con is not None


def _run_concurrent_reader(
    tid: int,
    b_read: laceleaf.Bucket,
    start: threading.Barrier,
    stop_readers: threading.Event,
    obs_lock: threading.Lock,
    observed_counts: list[int],
    errors: list[BaseException],
) -> None:
    try:
        start.wait(timeout=10.0)
        held: list[Any] = []
        iters = 0
        while not stop_readers.is_set() or iters < 20:
            iters += 1
            rel = b_read["items"]
            rows = sorted(rel.project("id, v").fetchall())
            assert rows == [(i, i) for i in range(len(rows))], f"reader {tid} saw non-snapshot rows: {rows}"
            with obs_lock:
                observed_counts.append(len(rows))
            if iters % 3 == 0:
                held.append(rel)
                if len(held) > 2:
                    held.pop(0)
            else:
                del rel
            with b_read.core._read_lock:
                idle_ids = [id(e) for e in b_read.core._idle_binds]
                assert len(idle_ids) == len(set(idle_ids)), "duplicate entry in _idle_binds"
        held.clear()
    except BaseException as exc:  # pragma: no cover - surfaced in test assertion
        errors.append(exc)


def test_concurrent_acquire_handle_across_revision_bumps_is_thread_safe(tmp_path: Path) -> None:
    """Concurrent readers calling `_acquire_handle()` across revision bumps never deadlock,
    never double-checkin connections into `_idle_binds`, and always read exact monotonic row snapshots."""
    root = tmp_path / "bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 0, "v": 0}], key="id")

    n_readers = 6
    n_writes = 15
    start = threading.Barrier(n_readers + 1)
    stop_readers = threading.Event()
    errors: list[BaseException] = []
    observed_counts: list[int] = []
    obs_lock = threading.Lock()

    with laceleaf.open(root, lock_timeout=5.0) as b_read, laceleaf.open(root, lock_timeout=5.0) as b_write:
        def writer() -> None:
            try:
                start.wait(timeout=10.0)
                for i in range(1, n_writes + 1):
                    b_write.add_table("items", [{"id": i, "v": i}], key="id")
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)
            finally:
                stop_readers.set()

        threads = [
            threading.Thread(
                target=_run_concurrent_reader,
                args=(i, b_read, start, stop_readers, obs_lock, observed_counts, errors),
            )
            for i in range(n_readers)
        ]
        w_thread = threading.Thread(target=writer)
        for t in threads:
            t.start()
        w_thread.start()

        w_thread.join(timeout=30.0)
        assert not w_thread.is_alive(), "writer thread deadlocked"
        for t in threads:
            t.join(timeout=30.0)
            assert not t.is_alive(), "reader thread deadlocked"

        assert errors == [], f"concurrent errors: {errors!r}"
        assert max(observed_counts) >= 1
        assert sorted(b_read["items"].project("id, v").fetchall()) == [(i, i) for i in range(n_writes + 1)]

    reg = b_read.core.__dict__["_bind_registry"]
    assert len(reg.checked_out) == 0
    assert len(reg.pending_releases) == 0
    assert b_read.core._idle_binds == []


def test_bucket_close_synchronously_closes_displaced_held_connections(tmp_path: Path) -> None:
    """`Bucket.close()` closes both the current warm connection and any displaced connections still held by Relations."""
    root = tmp_path / "bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 1, "v": "v1"}], key="id")

    b_read = laceleaf.open(root)
    b_write = laceleaf.open(root)
    try:
        rel1 = b_read["items"]
        bound1 = b_read._warm_conn
        assert bound1 is not None and bound1.con is not None
        con1 = bound1.con

        b_write.add_table("items", [{"id": 2, "v": "v2"}], key="id")
        rel2 = b_read["items"]
        bound2 = b_read._warm_conn
        assert bound2 is not None and bound2 is not bound1 and bound2.con is not None
        con2 = bound2.con

        b_read.close()
        assert bound1.con is None and bound2.con is None
        reg = b_read.core.__dict__["_bind_registry"]
        assert len(reg.checked_out) == 0
        assert len(reg.pending_releases) == 0
        assert b_read.core._idle_binds == []
        for con in (con1, con2):
            with pytest.raises(duckdb.ConnectionException):
                con.execute("SELECT 1").fetchall()
        # Keep `rel1` / `rel2` alive until after assertions to prove GC wasn't relied on.
        assert rel1 is not None and rel2 is not None
    finally:
        b_read.close()
        b_write.close()


def test_stale_release_callback_cannot_evict_subsequent_checkout(tmp_path: Path) -> None:
    """Each pool checkout returns a single-use release callback; re-invoking owner A's
    callback after owner B reuses the same connection must leave B active in `checked_out`."""
    root = tmp_path / "bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 1, "v": "a"}], key="id")

    with laceleaf.open(root) as b:
        core: Any = b.core
        with core._read_rev() as rev:
            con_a, release_a = core_pool.checkout_bound(core, rev)
            assert release_a is not None
            reg = core.__dict__["_bind_registry"]
            assert id(con_a) in reg.checked_out

            release_a(con_a)
            assert id(con_a) not in reg.checked_out
            assert len(core._idle_binds) == 1

            con_b, release_b = core_pool.checkout_bound(core, rev)
            assert con_b is con_a
            assert release_b is not None
            assert id(con_b) in reg.checked_out
            assert len(core._idle_binds) == 0

            # Stale invocation of owner A's callback must be a no-op for active owner B.
            release_a(con_a)
            assert id(con_b) in reg.checked_out
            assert len(core._idle_binds) == 0
            assert con_b.execute("SELECT v FROM items").fetchall() == [("a",)]

            # Owner B releases cleanly, and a second call on B is also a no-op.
            release_b(con_b)
            assert id(con_b) not in reg.checked_out
            assert len(core._idle_binds) == 1
            release_b(con_b)
            assert len(core._idle_binds) == 1


def test_concurrent_readonly_read_cursors_borrow_shared_warm_with_independent_search_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent read-only `Core._read_cursor` threads borrow `shared_warm` simultaneously with 0 cold binds
    and independent per-cursor `search_path` for distinct projects."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}], key="id")
        b.project("alice")
        b.project("bob")
        b.core.save_view("alice.only_alice", "SELECT id, v FROM items WHERE id = 1")
        b.core.save_view("bob.only_bob", "SELECT id, v FROM items WHERE id = 2")

        # Publish `shared_warm` at head revision.
        assert len(b["items"].fetchall()) == 2
        reg = core_pool._bind_registry(b.core)
        shared = reg.shared_warm
        assert shared is not None and shared.borrowers == 0 and not shared.mutating_borrower

        cold_binds = 0
        orig_bind = core_bind.bind_connection

        def spy_bind(*args: Any, **kwargs: Any) -> Any:
            nonlocal cold_binds
            cold_binds += 1
            return orig_bind(*args, **kwargs)

        monkeypatch.setattr(core_bind, "bind_connection", spy_bind)

        n_threads = 6
        entered = threading.Barrier(n_threads)
        checked = threading.Barrier(n_threads)
        results: list[tuple[str, list[tuple[Any, ...]]]] = []
        observed_borrowers: list[int] = []
        obs_lock = threading.Lock()
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            proj = "alice" if idx % 2 == 0 else "bob"
            view_name = "only_alice" if proj == "alice" else "only_bob"
            try:
                with b.core.catalog.read() as rev, b.core._read_cursor(rev, project=proj) as cur:
                    entered.wait(timeout=10.0)
                    with shared.lock:
                        bor, mut = shared.borrowers, shared.mutating_borrower
                    assert not mut
                    rows = cur.execute(f"SELECT id, v FROM {view_name}").fetchall()
                    checked.wait(timeout=10.0)
                    with obs_lock:
                        observed_borrowers.append(bor)
                        results.append((proj, rows))
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive()

        assert errors == [], f"concurrent reader errors: {errors!r}"
        assert cold_binds == 0 and max(observed_borrowers) == n_threads
        assert sorted(results) == sorted([("alice", [(1, "a")])] * 3 + [("bob", [(2, "b")])] * 3)
        assert shared.borrowers == 0 and not shared.mutating_borrower and reg.shared_warm is shared


def test_core_read_and_cite_borrow_shared_warm_with_zero_cold_binds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Core.read()` and `Core.cite()` borrow a bucket's published `shared_warm` with 0 cold binds."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "body": "alpha signal"}], key="id")
        row = b.sql("SELECT unit_ref FROM docs WHERE id = 1").fetchone()
        assert row is not None
        u1 = row[0]
        c1 = b.cite(u1, "alpha", field="body")
        b.add_table("claims", [{"id": 1, "cite": c1}], key="id", types={"cite": laceleaf.Citation})

        # Warm the bucket handle so `shared_warm` is published at the latest revision.
        assert b["docs"].fetchall()
        reg = core_pool._bind_registry(b.core)
        shared = reg.shared_warm
        assert shared is not None and shared.borrowers == 0
        assert b.core._idle_binds == []

        cold_binds = 0
        orig_bind = core_bind.bind_connection

        def spy_bind(*args: Any, **kwargs: Any) -> Any:
            nonlocal cold_binds
            cold_binds += 1
            return orig_bind(*args, **kwargs)

        monkeypatch.setattr(core_bind, "bind_connection", spy_bind)

        assert b.core.read(c1.ref).quote == "alpha"
        c2 = b.core.cite(u1, "signal", field="body")
        assert c2.quote == "signal"
        assert b.core.query_rows("SELECT id FROM docs") == [{"id": 1}]
        assert cold_binds == 0
        assert reg.shared_warm is shared and shared.borrowers == 0
        assert b.core._idle_binds == []


def test_uncommitted_tx_rollback_preserves_shared_warm_and_idle_mat_tables(tmp_path: Path) -> None:
    """An uncommitted write `Transaction` that rolls back does not poison `shared_warm` or evict/drop
    committed `$mat` tables from `_idle_binds`."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "body": "alpha"}, {"id": 2, "body": "beta"}], key="id")
        b.add_table("notes", [{"id": 1, "note": "keep"}], key="id")
        b._release_cached_handles(drop_warm_conn=True)
        core_pool._drain_idle_binds(b.core._idle_binds, b.core._read_lock, b.core._idle_epoch)

        # Park two committed `$mat` entries in `_idle_binds` (filling `_IDLE_BINDS_MAX == 2`).
        with b.core.catalog.read() as rev:
            con1, rel1 = core_pool.checkout_bound(b.core, rev)
            con2, rel2 = core_pool.checkout_bound(b.core, rev)
            assert rel1 is not None and rel2 is not None
            relation._materialize_warm_conn(b.core, rev, con1)
            relation._materialize_warm_conn(b.core, rev, con2)
        rel1(con1)
        rel2(con2)
        assert len(b.core._idle_binds) == 2
        parked_entries = list(b.core._idle_binds)
        for entry in parked_entries:
            assert {"docs", "notes"} <= entry.state.mat_names
            assert {"docs", "notes"} <= _mat_tables(entry.con)

        # Mutate `docs` inside an uncommitted write transaction, read through `_read_cursor(tx, ...)`, then roll back.
        with pytest.raises(RuntimeError, match="abort tx"), b.core.catalog.write() as tx:
            docs_desc = tx.relations["docs"]
            tx.set_relation(replace(docs_desc, parts=()))
            with b.core._read_cursor(tx, targets=["docs"]) as con:
                assert con.execute("SELECT count(*) FROM docs").fetchone() == (0,)
            raise RuntimeError("abort tx")

        # Both committed `$mat` entries in `_idle_binds` must remain intact and un-evicted.
        assert b.core._idle_binds == parked_entries
        for entry in parked_entries:
            assert not entry.closed and not entry.poisoned
            assert {"docs", "notes"} <= entry.state.mat_names
            assert {"docs", "notes"} <= _mat_tables(entry.con)
            assert entry.con.execute("SELECT count(*) FROM docs").fetchone() == (2,)

        # Also test a failed `save_view` rollback (uses `_RevSnapshot(tx.revision, relations, uncommitted=True)`).
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.core.save_view("bad_view", "SELECT rowid FROM docs")
        assert exc.value.code == "invalid_sql"
        assert b.core._idle_binds == parked_entries
        for entry in parked_entries:
            assert {"docs", "notes"} <= entry.state.mat_names
            assert {"docs", "notes"} <= _mat_tables(entry.con)

        # Now publish `shared_warm` and repeat an uncommitted write transaction rollback.
        assert sorted(b["docs"].project("id, body").fetchall()) == [(1, "alpha"), (2, "beta")]
        reg = core_pool._bind_registry(b.core)
        shared = reg.shared_warm
        assert shared is not None and "docs" in shared.state.mat_names

        with pytest.raises(RuntimeError, match="abort tx 2"), b.core.catalog.write() as tx:
            docs_desc = tx.relations["docs"]
            tx.set_relation(replace(docs_desc, parts=()))
            with b.core._read_cursor(tx, targets=["docs"]) as con:
                assert con.execute("SELECT count(*) FROM docs").fetchone() == (0,)
            raise RuntimeError("abort tx 2")

        assert reg.shared_warm is shared
        assert not shared.poisoned and not shared.closed and shared.borrowers == 0
        assert "docs" in _mat_tables(shared.con)
        assert sorted(b["docs"].project("id, body").fetchall()) == [(1, "alpha"), (2, "beta")]


def test_mutating_borrower_does_not_race_with_active_readonly_borrow_on_shared_warm(
    tmp_path: Path,
) -> None:
    """`checkout_scoped_bound` (`mutating_borrower`) and read-only `Core._read_cursor` borrows on `shared_warm`
    are mutually exclusive so scratch-table cleanup never races with concurrent readers."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "one"}, {"id": 2, "v": "two"}], key="id")
        assert len(b["items"].fetchall()) == 2
        reg = core_pool._bind_registry(b.core)
        shared = reg.shared_warm
        assert shared is not None

        # Direction 1: active read-only borrow prevents `checkout_scoped_bound` / `plan.pin` from mutating `shared_warm`.
        with b.core.catalog.read() as rev, b.core._read_cursor(rev, targets=["items"]) as ro_cur:
            assert shared.borrowers == 1 and not shared.mutating_borrower
            mut_con, mut_release, _ = core_pool.checkout_scoped_bound(b.core, rev, targets=["items"])
            assert mut_release is not None
            try:
                assert shared.borrowers == 1 and not shared.mutating_borrower
                mut_con.execute("CREATE TABLE _laceleaf.test_scratch_isolated AS SELECT 1 AS n")
                assert ro_cur.execute("SELECT count(*) FROM items").fetchone() == (2,)
                # Scratch table created by mutating checkout is isolated from `shared_warm`.
                scratch_on_shared = ro_cur.execute(
                    "SELECT table_name FROM duckdb_tables() "
                    "WHERE schema_name = '_laceleaf' AND table_name = 'test_scratch_isolated'"
                ).fetchall()
                assert scratch_on_shared == []
            finally:
                mut_release(mut_con)
            assert ro_cur.execute("SELECT count(*) FROM items").fetchone() == (2,)
        assert shared.borrowers == 0 and not shared.mutating_borrower

        # Direction 2: active mutating borrow (`plan.pin`) prevents read-only `_read_cursor` from sharing `shared_warm`.
        pin = planning.pin(b)
        try:
            assert shared.borrowers == 1 and shared.mutating_borrower
            with b.core.catalog.read() as rev, b.core._read_cursor(rev, targets=["items"]) as ro_cur2:
                assert shared.borrowers == 1 and shared.mutating_borrower
                assert ro_cur2.execute("SELECT count(*) FROM items").fetchone() == (2,)
        finally:
            pin.close()
        assert shared.borrowers == 0 and not shared.mutating_borrower

        # Once mutating borrow exits, read-only `_read_cursor` borrows `shared_warm` again.
        with b.core.catalog.read() as rev, b.core._read_cursor(rev, targets=["items"]) as ro_cur3:
            assert shared.borrowers == 1 and not shared.mutating_borrower
            assert ro_cur3.execute("SELECT count(*) FROM items").fetchone() == (2,)
        assert shared.borrowers == 0


def test_borrowed_warm_pin_cleans_scratch_defers_owner_release_and_isolates_concurrent_pins(
    tmp_path: Path,
) -> None:
    """Same-revision `plan.pin` borrows from the published warm connection cleanly without leaking scratch tables
    or breaking when the owner releases or a second pin runs concurrently."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}], key="id").fetchall()
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert "items" in _mat_tables(b._warm_conn.con)

        # Pin 1 borrows from the published warm connection, writes a scratch table in `_laceleaf`, and isolates Pin 2.
        pin1 = planning.pin(b)
        try:
            cur1 = pin1.cursor()
            cur1.execute("CREATE TABLE _laceleaf.test_scratch_pin1 AS SELECT 42 AS n")
            assert cur1.execute("SELECT n FROM _laceleaf.test_scratch_pin1").fetchall() == [(42,)]

            # Concurrent Pin 2 gets its own isolated connection (cannot conflict with Pin 1's scratch tables).
            pin2 = planning.pin(b)
            try:
                assert pin2.cursor().execute("SELECT count(*) FROM items").fetchone() == (2,)
                assert "test_scratch_pin1" not in _scratch_tables(pin2.cursor())
            finally:
                pin2.close()

            # Owner releases warm conn while Pin 1 is still active: Pin 1 stays readable until closed.
            b._release_cached_handles(drop_warm_conn=True)
            assert cur1.execute("SELECT count(*) FROM items").fetchone() == (2,)
            assert cur1.execute("SELECT n FROM _laceleaf.test_scratch_pin1").fetchall() == [(42,)]
        finally:
            pin1.close()

        # Once Pin 1 closes, deferred checkin runs: scratch table is gone, `$mat` is preserved, bucket reads cleanly.
        assert b.sql("SELECT count(*) FROM items").fetchone() == (2,)
        assert b._warm_conn is not None and b._warm_conn.con is not None
        assert "items" in _mat_tables(b._warm_conn.con)
        assert "test_scratch_pin1" not in _scratch_tables(b._warm_conn.con)


def test_contended_read_lock_release_closes_connections_and_drains_checked_out_binds(tmp_path: Path) -> None:
    """Nonblocking release under `_read_lock` contention closes unborrowed connections immediately and never leaks
    `_checked_out_binds` across repeated releases or `Bucket.close()`."""
    released_cons: list[duckdb.DuckDBPyConnection] = []
    b = laceleaf.open(tmp_path / "b_contend", create=True)
    try:
        b.add_table("docs", [{"id": 1, "body": "alpha"}, {"id": 2, "body": "beta"}], key="id")
        for _ in range(3):
            assert b.sql("SELECT count(*) FROM docs").fetchone() == (2,)
            assert b._warm_conn is not None and b._warm_conn.con is not None
            con = b._warm_conn.con
            assert "docs" in _mat_tables(con)
            assert len(b.core.__dict__["_checked_out_binds"]) == 1
            released_cons.append(con)
            with b.core._read_lock:
                b._release_cached_handles(drop_warm_conn=True)
            with pytest.raises(duckdb.ConnectionException):
                con.execute("SELECT 1").fetchall()
    finally:
        b.close()

    assert len(b.core.__dict__["_checked_out_binds"]) == 0
    assert len(b.core.__dict__["_pending_bind_releases"]) == 0
    for con in released_cons:
        with pytest.raises(duckdb.ConnectionException):
            con.execute("SELECT 1").fetchall()


@pytest.mark.parametrize("contend_borrower_exit", [False, True])
def test_contended_owner_release_defers_close_until_active_borrower_exits(
    tmp_path: Path, contend_borrower_exit: bool
) -> None:
    """An active borrowed pin survives a contended owner release and closes the underlying connection on exit."""
    b = laceleaf.open(tmp_path / f"b_borrow_{int(contend_borrower_exit)}", create=True)
    try:
        b.add_table("docs", [{"id": 1, "body": "alpha"}, {"id": 2, "body": "beta"}], key="id")
        assert b.sql("SELECT count(*) FROM docs").fetchone() == (2,)
        assert b._warm_conn is not None and b._warm_conn.con is not None
        owner_con = b._warm_conn.con
        entry = b.core.__dict__["_checked_out_binds"][id(owner_con)]

        pin = planning.pin(b)
        try:
            assert entry.borrowers == 1
            with b.core._read_lock:
                b._release_cached_handles(drop_warm_conn=True)
            assert pin.cursor().execute("SELECT count(*) FROM docs").fetchone() == (2,)
        finally:
            if contend_borrower_exit:
                with b.core._read_lock:
                    pin.close()
            else:
                pin.close()

        with pytest.raises(duckdb.ConnectionException):
            owner_con.execute("SELECT 1").fetchall()
        if not contend_borrower_exit:
            assert len(b.core.__dict__["_checked_out_binds"]) == 0
    finally:
        b.close()

    assert len(b.core.__dict__["_checked_out_binds"]) == 0
    assert len(b.core.__dict__["_pending_bind_releases"]) == 0
    with pytest.raises(duckdb.ConnectionException):
        owner_con.execute("SELECT 1").fetchall()


def test_query_rows_refuses_ddl_so_warm_connection_cannot_be_poisoned(tmp_path: Path) -> None:
    """Core.query_rows rejects DDL while continuing to allow SELECT and DESCRIBE."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1}], key="id")
        assert b.core.query_rows("SELECT id FROM items") == [{"id": 1}]
        assert any(r["column_name"] == "id" for r in b.core.query_rows("DESCRIBE SELECT id FROM items"))

        with pytest.raises(LaceleafError) as exc:
            b.core.query_rows("CREATE OR REPLACE VIEW main.items AS SELECT 999 AS id")
        assert exc.value.code == "read_only"

        b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
        assert b.core.query_rows("SELECT id FROM items ORDER BY id") == [{"id": 1}, {"id": 2}]
